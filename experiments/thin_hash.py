"""Delete shared learned weights only where zero-error recovery accepts the change."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import onnx
import torch
from nef.data import load_worldcover
from nef.export import export_model
from nef.int8_refine import refine_readout
from nef.models.hash_grid import HashConfig
from nef.product_weights import ProductTable
from nef.prune import restore_keys
from nef.refine import class_margin, margins
from nef.runs_log import RunLog
from nef.score import predict, scores
from nef.subvector_weights import SubvectorTable, restore_groups
from torch import nn

from nef.train import interrupt

from .implicit_overfitter import SIZE_LIMIT, verify
from .residual_codebooks import read_product_weights


def thin(model, coords, labels, args, log):
    table = model[0].table
    levels, _, width = table.scale.shape
    group = args.group if args.granularity == "group" else width
    per_level = table.codes.unflatten(0, (levels, -1)).unflatten(-1, (-1, group))
    source_gap = margins(model, coords, labels, 16384)
    if (source_gap <= 0).any():
        raise ValueError("The exact source must have positive class margins")
    target = (0.8 * source_gap).clamp(0.001, args.margin)
    step = 0
    for cycle in range(args.cycles):
        removed = 0
        for level in reversed(range(levels)):
            previous = table.codes.clone()
            values = per_level[level].flatten(0, 1)
            occupied = values.ne(0).any(1).nonzero().flatten()
            count = int(len(occupied) * args.fraction)
            if not count:
                continue
            proposed = occupied[
                torch.randperm(len(occupied), device=coords.device)[:count]
            ]
            values[proposed] = 0
            for attempt in range(args.recovery + 1):
                gap = margins(model, coords, labels, 16384)
                low = (gap < target).nonzero().flatten()
                dropped = int(values[proposed].eq(0).all(dim=1).sum())
                log.log(
                    {
                        "train/errors_or_ties": int((gap <= 0).sum()),
                        "train/remaining_units": int(per_level.ne(0).any(-1).sum()),
                        "train/provisionally_removed": dropped,
                        "train/level": level,
                        "train/cycle": cycle,
                    },
                    step,
                )
                step += 1
                if not len(low):
                    removed += dropped
                    break
                if attempt == args.recovery:
                    table.codes.copy_(previous)
                    break
                for indices in low.split(args.batch):
                    if attempt < args.recovery - 1:
                        active = (
                            class_margin(model(coords[indices]), labels[indices])
                            < target[indices]
                        )
                        indices = indices[active]
                    if not len(indices):
                        continue
                    exhaustive = attempt >= args.recovery - 2
                    if args.granularity == "group":
                        restore_groups(
                            model,
                            previous,
                            coords[indices],
                            labels[indices],
                            exhaustive,
                            group,
                        )
                    else:
                        restore_keys(
                            model,
                            previous,
                            coords[indices],
                            labels[indices],
                            exhaustive,
                        )
        if not removed:
            break
    return step


def fit(args, config, log):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    root = Path(config["data"])
    train, test = load_worldcover(root, "train"), load_worldcover(root, "test")
    model = HashConfig(**config["model_settings"]).build()
    table, books, ids, precise = read_product_weights(
        model, args.source / "model.onnx", config, include_encoding=True
    )
    model.to(device).eval().requires_grad_(False)
    coords, targets = train.coords.to(device), train.targets.to(device)
    step = thin(model, coords, targets, args, log) if args.cycles else 0
    if args.readout_updates:
        previous = {
            name: value.detach().clone()
            for name, value in model[1][-1].state_dict().items()
        }
        step = refine_readout(
            model, coords, targets, step, step + args.readout_updates,
            16384, args.margin, log,
        )
        if (margins(model, coords, targets, 16384) <= 0).any():
            model[1][-1].load_state_dict(previous)
    codes = table.codes.cpu()
    if args.granularity == "group":
        empty = codes.unflatten(-1, (-1, args.group)).eq(0).all(-1)
        ids[empty] = 0
        precise = precise[:, None].expand_as(ids)
        table_class = SubvectorTable
    else:
        table_class = ProductTable
    packed = table_class(codes, table.scale.cpu(), books, ids, precise, args.stride).to(
        device
    )
    for keys in torch.arange(len(codes), device=device).split(131072):
        actual = packed.rows(keys.reshape(-1, 1, 1)).reshape(len(keys), -1)
        if not torch.equal(actual.to(torch.int8), table.codes[keys]):
            raise ValueError("Sparse product packing changed fitted weights")
    model[0].table = packed
    probabilities = nn.Sequential(model, nn.Softmax(dim=1))
    sample = torch.cat((train.coords[:: len(train) // 129][:129], test.coords[:16]))
    session = export_model(probabilities, log.directory, sample, device, 4, False)
    path = log.directory / "model.onnx"
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"git_commit": config["code_revision"]})
    onnx.save(graph, path)
    archive = log.directory / "submission.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=9) as package:
        package.write(path, path.name)
    metrics = scores(
        log.directory, predict(session, train.coords, 8192), train.targets, None
    )
    verification = (
        verify(archive, train, 8192, require_exact=False)
        if metrics["final/E"] == 0
        else {}
    )
    log.save_json(
        "scores.json",
        {
            "metrics": metrics,
            "verification": verification,
            "code_revision": config["code_revision"],
            "verified_exact_fit_below_limit": len(verification) == 2
            and not any(verification.values())
            and archive.stat().st_size < SIZE_LIMIT,
        },
    )
    log.log(metrics, step)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--granularity", choices=("row", "group"), default="row")
    parser.add_argument("--fraction", type=float, default=0.65)
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument("--readout-updates", type=int, default=0)
    parser.add_argument("--recovery", type=int, default=7)
    parser.add_argument("--margin", type=float, default=0.004)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--stride", choices=(1, 2, 4, 8, 16), type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    source_scores = json.loads((args.source / "scores.json").read_text())["metrics"]
    product = config.get("product_quantization", {})
    if (
        source_scores["final/E"]
        or product.get("bits") != 8
        or product.get("subvector_precision")
    ):
        parser.error("Provide a verified exact eight-bit row-product field")
    if (
        not 0 < args.fraction < 1
        or args.cycles < 0
        or args.readout_updates < 0
        or (not args.cycles and not args.readout_updates)
        or args.recovery < 3
        or args.margin < 0.001
    ):
        parser.error("Invalid thinning budget or margin")
    args.group = product["group"]
    config.update(
        source_run=args.source.name,
        source_code_revision=config["code_revision"],
        code_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        reference_revision=subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=hashlib.sha256(
            (args.source / "model.onnx").read_bytes()
        ).hexdigest(),
        data=str(Path(os.environ["NEF_DATA_DIR"]).resolve()),
        weight_format="thinned-product",
        thinning={key: value for key, value in vars(args).items() if key != "source"},
    )
    signal.signal(signal.SIGTERM, interrupt)
    prefix = f"overfitter-hash-thin-{args.granularity}-s{args.seed}"
    log = RunLog(
        Path(os.environ["NEF_RUN_DIR"]),
        prefix,
        config,
        "final/S",
        args.cycles * 8 * (args.recovery + 1) + args.readout_updates,
        upload=False,
    )
    outcome = "failed"
    try:
        fit(args, config, log)
        outcome = "completed"
    finally:
        log.finish(outcome)
