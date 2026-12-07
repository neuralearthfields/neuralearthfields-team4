"""Transfer an exact hash field into fewer channels through verified margin steps."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
import torch.nn.functional as F
from nef.data import load_worldcover
from nef.models.hash_grid import HashConfig
from nef.product_weights import read_bitmap_weights
from nef.refine import class_margin, margins
from nef.runs_log import RunLog
from nef.sparse_table import SparseTable

from nef.train import interrupt

from .narrow_hash import PackedChannels, SharedWeights, project, score_model
from .residual_codebooks import read_product_weights


class GatedWeights(SharedWeights):
    def __init__(self, embedding, active, levels, low_channels, target_channels):
        super().__init__(embedding, active, levels, low_channels)
        self.target_channels = target_channels
        self.drop = 0.0
        self.quantization = 0.0

    def forward(self, keys):
        values = F.embedding(keys, self.weight, sparse=True) * self.active[keys, None]
        if self.quantization:
            rounded = self.codes(values) * self.scale
            values = values + self.quantization * (rounded - values).detach()
        return torch.cat(
            (
                values[..., : self.target_channels],
                values[..., self.target_channels :] * (1 - self.drop),
            ),
            dim=-1,
        )


def anneal(model, coords, labels, args, log, scratch):
    grid, readout = model
    optimizer = torch.optim.SparseAdam([grid.table.weight], lr=args.weight_lr)
    head_optimizer = torch.optim.AdamW(
        readout.parameters(), lr=args.readout_lr, weight_decay=0
    )
    best = None
    gate_step = args.compression_step
    depth = 0
    started = monotonic()
    initial = margins(model, coords, labels, 16384)
    reference = (0.8 * initial).clamp(0.001, args.margin)
    if (initial <= 0).any():
        raise ValueError(
            "The initialized field does not reproduce the zero-error anchor"
        )
    for step in range(args.steps + 1):
        finished = step == args.steps or monotonic() - started >= args.fit_minutes * 60
        if step % args.scan_every == 0 or finished:
            gap = margins(model, coords, labels, 16384)
            errors = int((gap <= 0).sum())
            low = (gap < reference).nonzero().flatten()
            level = (grid.table.drop, grid.table.quantization)
            log.log(
                {
                    "train/errors_or_ties": errors,
                    "train/low_margin": len(low),
                    "train/channel_removal": level[0],
                    "train/quantization": level[1],
                },
                step,
            )
            if not errors:
                depth = 0
                if best is None or level > best:
                    best = level
                    torch.save(model.state_dict(), scratch)
                if finished or level == (1, 1):
                    break
                if grid.table.drop < 1:
                    grid.table.drop = min(1.0, grid.table.drop + gate_step)
                else:
                    if not grid.table.quantization:
                        grid.table.prepare_quantization()
                    grid.table.quantization = min(
                        1.0, grid.table.quantization + gate_step
                    )
                gap = margins(model, coords, labels, 16384)
                low = (gap < reference).nonzero().flatten()
            else:
                depth += 1
                if (
                    depth == 8
                    and best is not None
                    and gate_step > 0.02
                    and not finished
                ):
                    model.load_state_dict(torch.load(scratch, weights_only=True))
                    grid.table.drop, grid.table.quantization = best
                    gate_step *= 0.5
                    depth = 0
        if finished:
            break
        count = args.batch_size // 2 if len(low) else 0
        batch = torch.randint(
            len(labels), (args.batch_size - count,), device=coords.device
        )
        if count:
            batch = torch.cat(
                (batch, low[torch.randint(len(low), (count,), device=coords.device)])
            )
        optimizer.zero_grad(set_to_none=True)
        head_optimizer.zero_grad(set_to_none=True)
        prediction = model(coords[batch])
        deficit = F.relu(reference[batch] - class_margin(prediction, labels[batch]))
        deficit.square().mean().backward()
        optimizer.step()
        head_optimizer.step()
    if best is None:
        raise RuntimeError("The annealing loop never verified an exact stage")
    model.load_state_dict(torch.load(scratch, weights_only=True))
    grid.table.drop, grid.table.quantization = best
    return step


@torch.no_grad()
def pack_stage(model, config):
    fitted = model[0].table
    width = fitted.target_channels if fitted.drop == 1 else fitted.weight.shape[1]
    target_settings = config["model_settings"] | {"features": width}
    target = HashConfig(**target_settings).build()
    original_width = fitted.weight.shape[1]
    old_input = model[1][0].weight.unflatten(-1, (fitted.levels, original_width))
    target[1][0].weight.copy_(old_input[..., :width].reshape_as(target[1][0].weight))
    target[1][0].bias.copy_(model[1][0].bias)
    target[1][1:].load_state_dict(model[1][1:].state_dict())
    if fitted.quantization == 1:
        codes = fitted.int8()[:, :width].cpu()
        target[0].table = PackedChannels(
            codes, fitted.scale[..., :width].cpu(), fitted.low_channels
        )
    else:
        values = (fitted.weight * fitted.active[:, None]).unflatten(
            0, (fitted.levels, -1)
        )
        if fitted.quantization:
            rounded = fitted.codes(values) * fitted.scale
            values = values.lerp(rounded, fitted.quantization)
        values[..., fitted.target_channels :] *= 1 - fitted.drop
        values = values.flatten(0, 1)[:, :width].cpu()
        target[0].table = SparseTable(
            values,
            torch.ones_like(fitted.scale[..., :width]).cpu(),
            bitmap=True,
            stride=4,
        )
    return target.to(fitted.weight.device), target_settings


def fit(args, config, log):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    root = Path(config["data"])
    train, test = load_worldcover(root, "train"), load_worldcover(root, "test")
    source = HashConfig(**config["model_settings"]).build()
    path = args.source / "model.onnx"
    if config["weight_format"] == "mixed-product":
        table = read_product_weights(source, path, config)
    else:
        table = read_bitmap_weights(source, path)
    model = HashConfig(**config["model_settings"]).build()
    source.to(device).eval().requires_grad_(False)
    model.to(device)
    project(source, model, table)
    active = table.codes.ne(0).any(1)
    model[0].table = GatedWeights(
        model[0].table, active, len(table.scale), args.low_channels, args.features
    )
    del source, table
    with TemporaryDirectory(prefix="nef-exact-stage-") as directory:
        step = anneal(
            model,
            train.coords.to(device),
            train.targets.to(device),
            args,
            log,
            Path(directory) / "best.pt",
        )
    packed, settings = pack_stage(model, config)
    config.update(
        model_settings=settings,
        channel_removal=model[0].table.drop,
        quantization=model[0].table.quantization,
    )
    log.save_json("config.json", config)
    score_model(packed, train, test, config, log, step)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--features", type=int, required=True)
    parser.add_argument("--low-channels", type=int, default=2)
    parser.add_argument("--compression-step", type=float, default=0.1)
    parser.add_argument("--weight-lr", type=float, default=0.0005)
    parser.add_argument("--readout-lr", type=float, default=0.00005)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--fit-minutes", type=float, default=65)
    parser.add_argument("--scan-every", type=int, default=250)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    result = json.loads((args.source / "scores.json").read_text())["metrics"]
    if result["final/E"]:
        parser.error("Provide a verified zero-error source")
    if (
        not 0
        <= args.low_channels
        <= args.features
        < config["model_settings"]["features"]
    ):
        parser.error("Choose fewer learned channels than the source")
    if not 0 < args.compression_step <= 1 or args.margin < 0.001:
        parser.error("Invalid annealing step or margin")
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
        compression={
            key: value for key, value in vars(args).items() if key != "source"
        },
    )
    signal.signal(signal.SIGTERM, interrupt)
    prefix = (
        f"overfitter-hash-anneal-c{args.features}-q{args.low_channels}-s{args.seed}"
    )
    log = RunLog(
        Path(os.environ["NEF_RUN_DIR"]),
        prefix,
        config,
        "final/S",
        args.steps,
        upload=False,
    )
    outcome = "failed"
    try:
        fit(args, config, log)
        outcome = "completed"
    finally:
        log.finish(outcome)
