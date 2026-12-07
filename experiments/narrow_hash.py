"""Warm-start a narrower learned hash field and fit its packed weights."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import onnx
import torch
import torch.nn.functional as F
from nef.data import load_worldcover
from nef.export import export_model
from nef.models.hash_grid import HashConfig
from nef.product_weights import read_bitmap_weights
from nef.refine import class_margin, margins
from nef.runs_log import RunLog
from nef.score import predict, scores
from nef.sparse_table import SparseTable
from torch import nn

from nef.train import interrupt

from .implicit_overfitter import SIZE_LIMIT, verify
from .residual_codebooks import read_product_weights


@torch.no_grad()
def project(source, target, table):
    """Keep the leading components of each level's contributions to the first layer."""
    _, old_readout = source
    new_grid, new_readout = target
    levels, _, old_width = table.scale.shape
    width = new_grid.table.embedding_dim
    old_weights = table.codes.unflatten(0, (levels, -1)).float() * table.scale
    visible = old_readout[0].weight.unflatten(-1, (levels, old_width))
    projected = new_grid.table.weight.unflatten(0, (levels, -1))
    new_input = new_readout[0].weight.unflatten(-1, (levels, width))
    for level in range(levels):
        values = old_weights[level]
        variance, axes = torch.linalg.eigh(values.T @ values)
        roots = variance.clamp_min(variance.max() * 1e-6).sqrt()
        root = (axes * roots) @ axes.T
        inverse = (axes / roots) @ axes.T
        _, _, vectors = torch.linalg.svd(visible[:, level] @ root, full_matrices=False)
        retained = vectors[:width].T
        embedding = values @ inverse @ retained
        scale = embedding.abs().amax(dim=0).clamp_min(1e-8)
        projected[level].copy_(embedding / scale)
        new_input[:, level].copy_((visible[:, level] @ root @ retained) * scale)
    new_readout[0].bias.copy_(old_readout[0].bias)
    new_readout[1:].load_state_dict(old_readout[1:].state_dict())


class SharedWeights(nn.Module):
    def __init__(self, embedding, active, levels, low_channels):
        super().__init__()
        self.weight = embedding.weight
        self.quantized = False
        self.quantization_fraction = 1.0
        self.low_channels = low_channels
        self.levels = levels
        self.register_buffer("active", active)
        limits = torch.full((self.weight.shape[1],), 127, device=self.weight.device)
        limits[:low_channels] = 7
        self.register_buffer("limits", limits)
        self.register_buffer(
            "scale", self.weight.new_ones((levels, 1, self.weight.shape[1]))
        )

    @torch.no_grad()
    def prepare_quantization(self):
        values = self.weight.unflatten(0, (self.levels, -1))
        support = self.active.unflatten(0, (self.levels, -1))
        for level, rows in enumerate(values):
            used = rows[support[level]].abs()
            high = used.amax(0)
            if self.low_channels:
                high[: self.low_channels] = torch.quantile(
                    used[:, : self.low_channels], 0.997, dim=0
                )
            self.scale[level, 0].copy_(high.clamp_min(1e-8) / self.limits)
        self.quantized = True

    def codes(self, weights):
        return (weights / self.scale).round().clamp(-self.limits, self.limits)

    def forward(self, keys):
        weights = F.embedding(keys, self.weight, sparse=True) * self.active[keys, None]
        if self.quantized:
            quantized = self.codes(weights) * self.scale
            weights = (
                weights + (quantized - weights).detach() * self.quantization_fraction
            )
        return weights

    @torch.no_grad()
    def int8(self):
        values = (self.weight * self.active[:, None]).unflatten(0, (self.levels, -1))
        return self.codes(values).flatten(0, 1).to(torch.int8)


class PackedChannels(nn.Module):
    def __init__(self, codes, scale, low_channels):
        super().__init__()
        self.low_channels = low_channels
        self.high_channels = codes.shape[1] - low_channels
        self.address = SparseTable(codes, scale, bitmap=True, stride=4)
        if low_channels:
            digits = self.address.values[:, :low_channels].int() + 7
            pairs = F.pad(digits, (0, low_channels % 2), value=7).unflatten(-1, (-1, 2))
            self.register_buffer("low", (pairs[..., 0] + 16 * pairs[..., 1]).byte())
            self.register_buffer("radix", torch.tensor([1, 16], dtype=torch.int32))
            self.address.values = self.address.values[:, low_channels:]

    def rows(self, keys):
        index = self.address.index(keys)
        if not self.low_channels:
            return self.address.values[index]
        digits = (self.low[index].int().unsqueeze(-1) // self.radix) % 16
        low = digits.flatten(-2)[..., : self.low_channels] - 7
        if not self.high_channels:
            return low
        return torch.cat((low, self.address.values[index].int()), dim=-1)

    def forward(self, keys):
        return self.rows(keys).float() * self.address.scale


@torch.no_grad()
def choose_low_precision_channels(model):
    grid, readout = model
    table = grid.table
    width = table.weight.shape[1]
    weights = table.weight.unflatten(0, (table.levels, -1))
    support = table.active.unflatten(0, (table.levels, -1))
    readout_columns = readout[0].weight.unflatten(-1, (table.levels, width))
    orders = []
    for level, values in enumerate(weights):
        used = values[support[level]]
        scale = torch.quantile(used.abs(), 0.997, dim=0).clamp_min(1e-8) / 7
        rounded = (used / scale).round().clamp(-7, 7) * scale
        impact = (rounded - used).square().mean(0) * readout_columns[
            :, level
        ].square().sum(0)
        order = impact.argsort()
        values.copy_(values.index_select(1, order))
        readout_columns[:, level].copy_(
            readout_columns[:, level].index_select(1, order)
        )
        orders.append(order.tolist())
    return orders


def train_field(model, coords, labels, args, log, checkpoint):
    grid, readout = model
    weight_optimizer = torch.optim.SparseAdam(
        [grid.table.weight], lr=0.0015 if grid.table.quantized else 0.004
    )
    head_optimizer = torch.optim.AdamW(
        readout.parameters(), lr=0.00015 if grid.table.quantized else 0.0005, fused=True
    )
    ramp_minutes = getattr(args, "quantization_ramp", 0)
    rate_weight = getattr(args, "rate_weight", 0)
    margin_only = getattr(args, "margin_only", False)
    started = monotonic()
    best = (len(labels) + 1, len(labels) + 1, float("inf"))
    for step in range(args.steps + 1):
        elapsed = (monotonic() - started) / 60
        finished = step == args.steps or elapsed >= args.fit_minutes
        if not grid.table.quantized and (elapsed >= args.float_minutes or finished):
            if checkpoint.exists():
                model.load_state_dict(torch.load(checkpoint, weights_only=True))
                if getattr(args, "save_float", False):
                    shutil.copyfile(checkpoint, checkpoint.with_name("float.pt"))
                    log.config["float_checkpoint_errors_or_ties"] = best[0]
            if 0 < args.low_channels < args.features:
                orders = choose_low_precision_channels(model)
                log.config["low_precision_channels_by_level"] = [
                    order[: args.low_channels] for order in orders
                ]
            grid.table.prepare_quantization()
            weight_optimizer.state.clear()
            head_optimizer.state.clear()
            weight_optimizer.param_groups[0]["lr"] = 0.0015
            head_optimizer.param_groups[0]["lr"] = 0.00015
            best = (len(labels) + 1, len(labels) + 1, float("inf"))
        fraction = (
            min(1.0, max(0.0, (elapsed - args.float_minutes) / ramp_minutes))
            if grid.table.quantized and ramp_minutes and not finished
            else 1.0
        )
        grid.table.quantization_fraction = fraction
        if step % args.scan_every == 0 or finished:
            gap = margins(model, coords, labels, 16384)
            errors = int((gap <= 0).sum())
            hard = (gap < args.margin).nonzero().flatten()
            exact = grid.table.quantized and fraction == 1.0 and not len(hard)
            rows = 0
            if exact and rate_weight:
                rows = int(grid.table.int8().ne(0).any(1).sum())
                log.log({"train/active_quantized_rows": rows}, step)
            log.log(
                {
                    "train/errors_or_ties": errors,
                    "train/low_margin": len(hard),
                    "train/quantized": int(grid.table.quantized),
                    "train/quantization_fraction": (
                        fraction if grid.table.quantized else 0.0
                    ),
                },
                step,
            )
            quality = (errors, len(hard), rows)
            if fraction == 1.0 and quality < best:
                best = quality
                torch.save(model.state_dict(), checkpoint)
            if exact and not rate_weight:
                break
        if finished:
            break
        count = args.batch_size // 2 if len(hard) else 0
        idx = torch.randint(
            len(labels), (args.batch_size - count,), device=coords.device
        )
        if count:
            idx = torch.cat(
                (idx, hard[torch.randint(len(hard), (count,), device=coords.device)])
            )
        weight_optimizer.zero_grad(set_to_none=True)
        head_optimizer.zero_grad(set_to_none=True)
        inputs = coords[idx]
        if rate_weight and grid.table.quantized:
            features, rate = grid.regularized_features(inputs)
            logits = readout(features)
        else:
            logits = model(inputs)
        target = labels[idx]
        if margin_only:
            loss = F.relu(args.margin - class_margin(logits, target)).mean()
        else:
            loss = F.cross_entropy(logits, target)
        if grid.table.quantized and not margin_only:
            loss = (
                0.1 * loss + F.relu(args.margin - class_margin(logits, target)).mean()
            )
            if rate_weight:
                loss = loss + rate_weight * rate
        loss.backward()
        weight_optimizer.step()
        head_optimizer.step()
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    return step


def fit(args, config, log):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    root = Path(config["data"])
    train, test = load_worldcover(root, "train"), load_worldcover(root, "test")
    source = HashConfig(**config["source_model_settings"]).build()
    path = args.source / "model.onnx"
    if config["source_weight_format"] == "mixed-product":
        table = read_product_weights(
            source, path, config | {"model_settings": config["source_model_settings"]}
        )
    else:
        table = read_bitmap_weights(source, path)
    target = HashConfig(**config["model_settings"]).build()
    source.to(device).eval().requires_grad_(False)
    target.to(device)
    project(source, target, table)
    active = table.codes.ne(0).any(1)
    target[0].table = SharedWeights(
        target[0].table, active, len(table.scale), args.low_channels
    )
    del source, table
    if args.resume_training:
        state = torch.load(args.resume_training, map_location=device, weights_only=True)
        del state["0.table.limits"], state["0.table.scale"]
        missing, unexpected = target.load_state_dict(state, strict=False)
        if set(missing) != {"0.table.limits", "0.table.scale"} or unexpected:
            raise ValueError(
                "The continuation checkpoint does not match the narrowed field"
            )
    with TemporaryDirectory(prefix="nef-narrow-") as directory:
        checkpoint = Path(directory) / "best.pt"
        step = train_field(
            target,
            train.coords.to(device),
            train.targets.to(device),
            args,
            log,
            checkpoint,
        )
        shutil.copyfile(checkpoint, log.directory / "best.pt")
    log.save_json("config.json", config)
    fitted = target[0].table
    codes = fitted.int8().cpu()
    packed = PackedChannels(codes, fitted.scale.cpu(), args.low_channels).to(device)
    for indices in torch.arange(len(codes)).split(131072):
        if not torch.equal(
            packed.rows(indices.to(device)).cpu().to(torch.int8), codes[indices]
        ):
            raise ValueError("Packed channel weights differ from the fitted weights")
    target[0].table = packed
    score_model(target, train, test, config, log, step)


def score_model(target, train, test, config, log, step):
    device = torch.device("cuda")
    target = nn.Sequential(target, nn.Softmax(dim=1))
    sample = torch.cat((train.coords[:: len(train) // 129][:129], test.coords[:16]))
    session = export_model(target, log.directory, sample, device, 4, False)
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
    provider = session.get_providers()[0]
    verified = {provider: metrics["final/E"]}
    result = {
        "metrics": metrics,
        "code_revision": config["code_revision"],
        "verification": verified,
        "verified_exact_fit_below_limit": False,
    }
    log.save_json("scores.json", result)
    if metrics["final/E"] == 0 and archive.stat().st_size < SIZE_LIMIT:
        other = (
            "CPUExecutionProvider"
            if provider == "CUDAExecutionProvider"
            else "CUDAExecutionProvider"
        )
        verified.update(
            verify(archive, train, 8192, require_exact=False, providers=(other,))
        )
        result["verified_exact_fit_below_limit"] = len(verified) == 2 and not any(
            verified.values()
        )
        log.save_json("scores.json", result)
    log.log(metrics, step)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--features", type=int, required=True)
    parser.add_argument("--low-channels", type=int, default=2)
    parser.add_argument("--margin", type=float, default=0.08)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--fit-minutes", type=float, default=50)
    parser.add_argument("--float-minutes", type=float, default=15)
    parser.add_argument("--scan-every", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--resume-training", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    source_scores = json.loads((args.source / "scores.json").read_text())["metrics"]
    if source_scores["final/E"] != 0:
        parser.error("Provide a verified zero-error source")
    if (
        not 0
        <= args.low_channels
        <= args.features
        < config["model_settings"]["features"]
    ):
        parser.error("The destination must have fewer features than the source")
    if not 0 < args.float_minutes < args.fit_minutes:
        parser.error("Allow time for both floating-point and quantized fitting")
    config.update(
        source_run=args.source.name,
        source_code_revision=config["code_revision"],
        source_model_settings=config["model_settings"],
        source_weight_format=config["weight_format"],
        model_settings=config["model_settings"] | {"features": args.features},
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
        weight_format="narrow-packed-channels",
        compression={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "source"
        },
    )
    signal.signal(signal.SIGTERM, interrupt)
    prefix = (
        f"overfitter-hash-narrow-c{args.features}-q{args.low_channels}-s{args.seed}"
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
