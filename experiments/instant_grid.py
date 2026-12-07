"""Fit learned multiresolution grids with dense coarse levels and hashed fine levels."""

import argparse
import math
import os
import shutil
import signal
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from nef.data import load_worldcover
from nef.models import decoder
from nef.runs_log import RunLog
from torch import nn

from nef.train import interrupt

from .implicit_overfitter import sphere_coordinates
from .narrow_hash import PackedChannels, SharedWeights, score_model, train_field


class InstantWeights(SharedWeights):
    def __init__(self, embedding, dimensions, low_channels):
        support = torch.ones(
            len(embedding.weight), dtype=torch.bool, device=embedding.weight.device
        )
        super().__init__(embedding, support, len(dimensions), low_channels)
        self.dimensions = dimensions

    @torch.no_grad()
    def prepare_quantization(self):
        for index, values in enumerate(self.weight.split(self.dimensions)):
            used = values[values.ne(0).any(1)].abs()
            if not len(used):
                continue
            bounds = used.amax(0)
            if self.low_channels:
                bounds[: self.low_channels] = torch.quantile(
                    used[:, : self.low_channels], 0.997, dim=0
                )
            self.scale[index, 0].copy_(bounds.clamp_min(1e-8) / self.limits)
        self.quantized = True

    @torch.no_grad()
    def int8(self):
        return torch.cat(
            [
                (rows / self.scale[index])
                .round()
                .clamp(-self.limits, self.limits)
                .to(torch.int8)
                for index, rows in enumerate(self.weight.split(self.dimensions))
            ]
        )


class InstantGrid(nn.Module):
    """Interpolate learned weights at grid vertices and concatenate the levels."""

    def __init__(self, args, device):
        super().__init__()
        self.space = args.space
        self.coordinate_skip = args.coordinate_skip
        self.interpolation = args.interpolation
        planar = self.space != "xyz"
        axes = 2 if planar else 3
        cap = 1 << args.table_bits
        levels = [
            math.floor(
                args.min_resolution
                * (args.max_resolution / args.min_resolution) ** (i / (args.levels - 1))
            )
            for i in range(args.levels)
        ]
        resolutions = (
            [(level, max(2, level // args.aspect)) for level in levels]
            if planar
            else [(level,) * axes for level in levels]
        )
        bounds = [
            tuple(n + int(not planar or axis > 0) for axis, n in enumerate(row))
            for row in resolutions
        ]
        counts = [math.prod(size) for size in bounds]
        slots = tuple(min(cap, count) for count in counts)
        strides = [
            tuple(math.prod(size[:axis]) for axis in range(axes)) for size in bounds
        ]
        self.register_buffer(
            "resolutions", torch.tensor(resolutions).view(1, args.levels, 1, axes)
        )
        self.register_buffer(
            "bounds", torch.tensor(bounds).view(1, args.levels, 1, axes)
        )
        self.register_buffer(
            "strides", torch.tensor(strides).view(1, args.levels, 1, axes)
        )
        self.register_buffer("slots", torch.tensor(slots).view(1, args.levels, 1))
        lengths = self.slots.flatten()
        self.register_buffer(
            "offsets", (lengths.cumsum(0) - lengths).view_as(self.slots)
        )
        self.register_buffer(
            "dense", (lengths == torch.tensor(counts)).view_as(self.slots)
        )
        self.register_buffer(
            "corners", torch.tensor(list(product((0, 1), repeat=axes)))
        )
        self.register_buffer("primes", torch.tensor((1, 2654435761, 805459861)[:axes]))
        self.out_features = args.levels * args.features + 3 * self.coordinate_skip
        embedding = nn.Embedding(sum(slots), args.features, device=device)
        nn.init.zeros_(embedding.weight)
        self.table = InstantWeights(embedding, slots, args.low_channels)

    def linear_index(self, vertices):
        components = (vertices * self.strides).unbind(dim=-1)
        index = components[0] + components[1]
        if self.space == "xyz":
            index = index + components[2]
        return index

    def stencil(self, coords):
        if self.space == "xyz":
            position = (sphere_coordinates(coords) + 1) * 0.5
        else:
            lon, lat = coords.unbind(dim=-1)
            longitude = ((lon + 180) / 360).remainder(1)
            latitude = (
                (lat + 90) / 180
                if self.space == "lonlat"
                else (lat.deg2rad().sin() + 1) * 0.5
            )
            position = torch.stack((longitude, latitude), dim=-1)
        grid = position[:, None, None, :].clamp(0, 1) * self.resolutions
        lower = grid.floor()
        fraction = grid - lower
        if self.interpolation == "smoothstep":
            fraction = fraction.square() * (3 - 2 * fraction)
        vertices = lower.long() + self.corners
        if self.space != "xyz":
            x = vertices[..., 0].remainder(self.bounds[..., 0])
            vertices = torch.stack((x, vertices[..., 1]), dim=-1)
        vertices = torch.minimum(vertices, self.bounds - 1)
        factors = (vertices * self.primes).unbind(dim=-1)
        encoded = factors[0] ^ factors[1]
        if self.space == "xyz":
            encoded = encoded ^ factors[2]
        key = torch.where(
            self.dense, self.linear_index(vertices), encoded.remainder(self.slots)
        )
        interpolation = torch.where(self.corners.bool(), fraction, 1 - fraction).prod(
            dim=-1
        )
        return key + self.offsets, interpolation.unsqueeze(-1)

    def forward(self, coords):
        keys, weights = self.stencil(coords)
        features = (self.table(keys) * weights).sum(dim=2).flatten(1)
        if self.coordinate_skip:
            features = torch.cat((features, sphere_coordinates(coords)), dim=1)
        return features


def fit(args, config, log):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    root = Path(config["data"])
    train, test = load_worldcover(root, "train"), load_worldcover(root, "test")
    grid = InstantGrid(args, device).to(device)
    model = nn.Sequential(grid, decoder(grid.out_features, args.width, args.depth)).to(
        device
    )
    print(f"Learned rows per level: {grid.table.dimensions}", flush=True)
    with TemporaryDirectory(prefix="nef-instant-grid-") as directory:
        checkpoint = Path(directory) / "best.pt"
        step = train_field(
            model,
            train.coords.to(device),
            train.targets.to(device),
            args,
            log,
            checkpoint,
        )
        shutil.copyfile(checkpoint, log.directory / "best.pt")
    codes = grid.table.int8().cpu()
    active = int(codes.ne(0).any(1).sum())
    log.log({"train/packed_nonzero_rows": active}, step)
    packed = PackedChannels(codes, grid.table.scale.cpu(), args.low_channels).to(device)
    for keys in torch.arange(len(codes)).split(131072):
        if not torch.equal(
            packed.rows(keys.to(device)).cpu().to(torch.int8), codes[keys]
        ):
            raise ValueError("Packed grid weights differ from the trained weights")
    grid.table = packed
    score_model(model, train, test, config, log, step)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("overfitter",), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--table-bits", type=int, default=20)
    parser.add_argument("--levels", type=int, default=16)
    parser.add_argument("--features", type=int, default=2)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--space", choices=("xyz", "lonlat", "equalarea"), default="xyz"
    )
    parser.add_argument("--aspect", type=int, default=2)
    parser.add_argument(
        "--interpolation", choices=("linear", "smoothstep"), default="linear"
    )
    parser.add_argument("--min-resolution", type=int, default=16)
    parser.add_argument("--max-resolution", type=int, default=2048)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--coordinate-skip", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--fit-minutes", type=float, default=36)
    parser.add_argument("--float-minutes", type=float, default=16)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--scan-every", type=int, default=2000)
    parser.add_argument("--margin", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not (
        1 < args.levels
        and 1 < args.min_resolution <= args.max_resolution
        and args.aspect >= 1
    ):
        parser.error("Use increasing resolutions and at least two levels")
    if not (0 < args.float_minutes < args.fit_minutes):
        parser.error("Allocate time for floating-point and quantized fitting")
    args.low_channels = args.features if args.bits == 4 else 0
    config = {
        **vars(args),
        "data": str(args.data.resolve()),
        "split": "full grid",
        "weight_format": "instant-packed-channels",
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "reference_revision": subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    signal.signal(signal.SIGTERM, interrupt)
    prefix = f"overfitter-hashgrid-{args.space}-t{args.table_bits}-l{args.levels}-f{args.features}-q{args.bits}-s{args.seed}"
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
