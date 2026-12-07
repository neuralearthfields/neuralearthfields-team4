"""Repair the margins of a narrow field directly on its packed integer lattice."""

import argparse
import json
import os
import signal
import subprocess
from pathlib import Path

import torch
from nef.data import load_worldcover
from nef.int8_refine import refine_readout, update_codes
from nef.models.hash_grid import HashConfig
from nef.refine import class_margin, margins
from nef.runs_log import RunLog
from nef.sparse_table import IntegerRows

from nef.train import interrupt

from .narrow_hash import PackedChannels, SharedWeights, score_model


@torch.no_grad()
def count_margins(gap, required):
    return int((gap <= 0).sum()), int((gap < required).sum())


def repair(model, coords, labels, support, args, log):
    table = model[0].table
    best = (len(labels) + 1, len(labels) + 1)
    best_codes = table.codes.clone()
    stale = 0
    for step in range(args.sweeps + 1):
        gap = margins(model, coords, labels, 16384)
        quality = count_margins(gap, args.margin)
        errors, low = quality
        log.log({"train/errors_or_ties": errors, "train/low_margin": low}, step)
        if quality < best:
            best = quality
            best_codes.copy_(table.codes)
            stale = 0
        else:
            stale += 1
        if not low or step == args.sweeps or stale >= 10:
            break
        failed = (gap < args.margin).nonzero().flatten()
        if len(failed) > args.limit:
            failed = gap.topk(args.limit, largest=False).indices
        failed = failed[torch.randperm(len(failed), device=coords.device)]
        for rows in failed.split(args.batch):
            with torch.no_grad():
                active = class_margin(model(coords[rows]), labels[rows]) < args.margin
                rows = rows[active]
            if not len(rows):
                continue
            update_codes(model, coords[rows], labels[rows], 1.4 * args.margin)
            if args.keep_support:
                keys, _ = model[0].stencil(coords[rows])
                removed = keys[~support[keys]].unique()
                table.codes[removed] = 0
    table.codes.copy_(best_codes)
    if 0 < best[0] <= args.readout_threshold:
        decoder = {
            name: value.detach().clone()
            for name, value in model[1].state_dict().items()
        }
        end = refine_readout(
            model,
            coords,
            labels,
            step,
            step + args.readout_updates,
            16384,
            args.margin,
            log,
        )
        quality = count_margins(margins(model, coords, labels, 16384), args.margin)
        if quality > best:
            model[1].load_state_dict(decoder)
        step = end
    return step


def fit(args, config, log):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    root = Path(config["data"])
    train, test = load_worldcover(root, "train"), load_worldcover(root, "test")
    model = HashConfig(**config["model_settings"]).build().to(device)
    state = torch.load(args.source / "best.pt", map_location=device, weights_only=True)
    support = state["0.table.active"]
    levels, _, _ = state["0.table.scale"].shape
    count = int((state["0.table.limits"] == 7).sum())
    model[0].table = SharedWeights(model[0].table, support, levels, count)
    model.load_state_dict(state)
    previous = model[0].table
    table = IntegerRows(previous.int8(), previous.scale)
    table.register_buffer("limits", previous.limits)
    model[0].table = table
    model.eval().requires_grad_(False)
    step = repair(
        model, train.coords.to(device), train.targets.to(device), support, args, log
    )
    codes = table.codes.cpu()
    packed = PackedChannels(codes, table.scale.cpu(), count).to(device)
    for keys in torch.arange(len(codes), device=device).split(131072):
        if not torch.equal(packed.rows(keys).to(torch.int8), table.codes[keys]):
            raise ValueError("Packed channel weights differ from the repaired weights")
    model[0].table = packed
    score_model(model, train, test, config, log, step)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--sweeps", type=int, default=130)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--limit", type=int, default=65536)
    parser.add_argument("--margin", type=float, default=0.03)
    parser.add_argument("--keep-support", action="store_true")
    parser.add_argument("--readout-threshold", type=int, default=512)
    parser.add_argument("--readout-updates", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    if (
        config.get("weight_format") != "narrow-packed-channels"
        or not (args.source / "best.pt").is_file()
    ):
        parser.error("Provide a completed narrow mixed-precision fit")
    config.update(
        source_run=args.source.name,
        source_code_revision=config["code_revision"],
        code_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        reference_revision=subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
        ).strip(),
        data=str(Path(os.environ["NEF_DATA_DIR"]).resolve()),
        polish={key: value for key, value in vars(args).items() if key != "source"},
    )
    signal.signal(signal.SIGTERM, interrupt)
    prefix = (
        f"overfitter-hash-polished-c{config['model_settings']['features']}-s{args.seed}"
    )
    log = RunLog(
        Path(os.environ["NEF_RUN_DIR"]),
        prefix,
        config,
        "final/S",
        args.sweeps + args.readout_updates,
        upload=False,
    )
    outcome = "failed"
    try:
        fit(args, config, log)
        outcome = "completed"
    finally:
        log.finish(outcome)
