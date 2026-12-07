"""Fit a sparse learned residual grid around a frozen quantized field."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from nef.data import load_worldcover
from nef.models import decoder
from nef.runs_log import RunLog
from nef.sparse_table import IntegerRows
from nef.train import interrupt
from torch import nn

from .instant_grid import InstantGrid, MixedLevelRows
from .narrow_hash import PackedChannels, score_model, train_field


class ResidualField(nn.Module):
    def __init__(self, base, grid, readout):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.grid = grid
        self.readout = readout

    def __iter__(self):
        return iter((self.grid, self.readout))

    def forward(self, coords):
        return self.base(coords) + self.readout(self.grid(coords))


def load_base(source, saved, device):
    settings = {
        "fine_levels": 0,
        "fine_table_bits": None,
        "coarse_int8": 0,
    } | saved
    args = SimpleNamespace(**settings)
    grid = InstantGrid(args, device).to(device)
    head = decoder(grid.out_features, args.width, args.depth)
    base = nn.Sequential(grid, head).to(device)
    state = torch.load(source / "best.pt", map_location=device, weights_only=True)
    limits = state["0.table.limits"].expand_as(grid.table.limits)
    if not torch.equal(limits, grid.table.limits):
        raise ValueError("The checkpoint's per-level limits differ from its configuration")
    state["0.table.limits"] = limits
    base.load_state_dict(state)
    codes = grid.table.int8()
    grid.table = IntegerRows(codes, grid.table.scale)
    return base


def pack(grid, codes, bits, coarse, device):
    scale = grid.table.scale.cpu()
    codes = codes.cpu()
    if bits == 3 or coarse:
        boundary = int(grid.offsets.flatten()[coarse])
        packed = MixedLevelRows(codes, scale, boundary, bits)
    else:
        width = codes.shape[1] if bits == 4 else 0
        packed = PackedChannels(codes, scale, width)
    packed.to(device)
    for keys in torch.arange(len(codes)).split(131072):
        stored = packed.rows(keys.to(device)).to(torch.int8).cpu()
        if not torch.equal(stored, codes[keys]):
            raise ValueError("Packed residual export changed fitted weight values")
    grid.table = packed


def fit(args, config, saved, log):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    train = load_worldcover(args.data, "train")
    test = load_worldcover(args.data, "test")
    base = load_base(args.source, saved, device)
    grid = InstantGrid(args, device).to(device)
    readout = nn.Linear(grid.out_features, 11, bias=False).to(device)
    model = ResidualField(base, grid, readout)
    with TemporaryDirectory(prefix="nef-instant-residual-") as directory:
        step = train_field(
            model, train.coords.to(device), train.targets.to(device),
            args, log, Path(directory) / "best.pt",
        )
    codes = grid.table.int8()
    log.log({"train/residual_nonzero_rows": int(codes.ne(0).any(1).sum())}, step)
    pack(grid, codes, args.bits, 0, device)
    pack(base[0], base[0].table.codes, saved["bits"], saved.get("coarse_int8", 0), device)
    score_model(model, train, test, config, log, step)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--track", choices=("overfitter",), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--space", choices=("lonlat", "equalarea", "xyz"), default="lonlat")
    parser.add_argument("--table-bits", type=int, default=19)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--features", type=int, default=4)
    parser.add_argument("--bits", type=int, choices=(3, 4, 8), default=4)
    parser.add_argument("--min-resolution", type=int, default=512)
    parser.add_argument("--max-resolution", type=int, default=8192)
    parser.add_argument("--interpolation", choices=("linear", "smoothstep"), default="linear")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--fit-minutes", type=float, default=27)
    parser.add_argument("--float-minutes", type=float, default=10)
    parser.add_argument("--quantization-ramp", type=float, default=4)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--scan-every", type=int, default=500)
    parser.add_argument("--margin", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not (args.source / "best.pt").is_file() or not (args.source / "config.json").is_file():
        parser.error("Provide a completed quantized grid checkpoint directory")
    saved = json.loads((args.source / "config.json").read_text())
    if saved.get("weight_format") != "instant-packed-channels" or not saved.get(
        "checkpoint_quantized", True
    ) or Path(saved["data"]).resolve() != args.data.resolve():
        parser.error("Choose a quantized Instant-NGP checkpoint trained on the same data")
    if not (
        0 < args.float_minutes
        and 0 <= args.quantization_ramp
        and args.float_minutes + args.quantization_ramp < args.fit_minutes
        and 1 < args.levels
        and 1 <= args.table_bits <= 23
        and 1 < args.min_resolution <= args.max_resolution
        and 0 < args.features
    ):
        parser.error("Use a valid grid and allow time for floating-point and quantized fits")
    args.low_channels = args.features if args.bits < 8 else 0
    args.aspect = 2
    args.fine_levels = args.coarse_int8 = 0
    args.fine_table_bits = None
    args.coordinate_skip = False
    args.margin_only = True
    with (args.source / "best.pt").open("rb") as checkpoint:
        checksum = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    config = vars(args) | {
        "source": str(args.source.resolve()),
        "data": str(args.data.resolve()),
        "split": "full grid",
        "source_code_revision": saved["code_revision"],
        "source_sha256": checksum,
        "weight_format": "instant-additive-grid",
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "reference_revision": subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    signal.signal(signal.SIGTERM, interrupt)
    log = RunLog(
        Path(os.environ["NEF_RUN_DIR"]),
        f"overfitter-hashgrid-additive-t{args.table_bits}-q{args.bits}-s{args.seed}",
        config, "final/S", args.steps, upload=False,
    )
    outcome = "failed"
    try:
        fit(args, config, saved, log)
        outcome = "completed"
    finally:
        log.finish(outcome)
