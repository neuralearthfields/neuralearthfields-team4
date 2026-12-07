"""Fit learned multiresolution grids with dense coarse levels and hashed fine levels."""

import argparse
import hashlib
import json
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
from nef.sparse_table import SparseTable
from torch import nn

from nef.train import interrupt

from .implicit_overfitter import sphere_coordinates
from .instant_recovery import polish, recover_precision
from .narrow_hash import PackedChannels, SharedWeights, score_model, train_field


GRID_SETTINGS = (
    "space",
    "table_bits",
    "fine_table_bits",
    "fine_levels",
    "levels",
    "features",
    "aspect",
    "interpolation",
    "min_resolution",
    "max_resolution",
    "width",
    "depth",
    "coordinate_skip",
)


class InstantWeights(SharedWeights):
    def __init__(self, embedding, dimensions, low_channels, coarse_int8, bits):
        support = torch.ones(
            len(embedding.weight), dtype=torch.bool, device=embedding.weight.device
        )
        super().__init__(embedding, support, len(dimensions), low_channels)
        self.dimensions = dimensions
        self.coarse_int8 = coarse_int8
        limits = self.limits[None, None, :].repeat(len(dimensions), 1, 1)
        limits[..., :low_channels] = (1 << (bits - 1)) - 1
        limits[:coarse_int8] = 127
        self.limits = limits

    @torch.no_grad()
    def prepare_quantization(self):
        for index, values in enumerate(self.weight.split(self.dimensions)):
            used = values[values.ne(0).any(1)].abs()
            if not len(used):
                continue
            bounds = used.amax(0)
            if self.low_channels and index >= self.coarse_int8:
                bounds[: self.low_channels] = torch.quantile(
                    used[:, : self.low_channels], 0.997, dim=0
                )
            self.scale[index, 0].copy_(bounds.clamp_min(1e-8) / self.limits[index, 0])
        self.quantized = True

    @torch.no_grad()
    def int8(self):
        return torch.cat(
            [
                (rows / self.scale[index])
                .round()
                .clamp(-self.limits[index], self.limits[index])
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
        caps = (1 << args.table_bits,) * (args.levels - args.fine_levels)
        caps += (1 << (args.fine_table_bits or args.table_bits),) * args.fine_levels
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
        slots = tuple(min(cap, count) for cap, count in zip(caps, counts, strict=True))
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
        self.table = InstantWeights(
            embedding, slots, args.low_channels, args.coarse_int8, args.bits
        )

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

    def interpolate(self, coords, rows, weights):
        features = (rows * weights).sum(dim=2).flatten(1)
        if self.coordinate_skip:
            features = torch.cat((features, sphere_coordinates(coords)), dim=1)
        return features

    def forward(self, coords):
        keys, weights = self.stencil(coords)
        return self.interpolate(coords, self.table(keys), weights)

    def regularized_features(self, coords):
        keys, weights = self.stencil(coords)
        rows = self.table(keys)
        # A fixed heavy-tailed prior favors zero and smaller quantized symbols.
        magnitude = (rows / self.table.scale).abs().log1p().mean()
        return self.interpolate(coords, rows, weights), magnitude


class MixedLevelRows(nn.Module):
    """Keep 8-bit coarse levels and packed fine levels in one row index."""

    def __init__(self, codes, scale, boundary, bits=4):
        super().__init__()
        self.boundary = boundary
        self.bits = bits
        self.width = codes.shape[1]
        self.address = SparseTable(codes, scale, bitmap=True, stride=4)
        self.coarse_rows = int(codes[:boundary].ne(0).any(1).sum())
        values = self.address.values
        self.register_buffer("coarse", values[: self.coarse_rows + 1])
        retained = torch.cat((values[:1], values[self.coarse_rows + 1 :]))
        self.fine_rows = len(retained)
        if bits == 3:
            self.pack_three_bits(retained)
            return
        digits = torch.nn.functional.pad(
            retained.int() + 7, (0, self.width % 2), value=7
        )
        pairs = digits.unflatten(-1, (-1, 2))
        self.register_buffer("fine", (pairs[..., 0] + 16 * pairs[..., 1]).byte())
        self.register_buffer("divisors", torch.tensor([1, 16], dtype=torch.int32))

    def pack_three_bits(self, retained):
        digits = retained.flatten().int() + 3
        digits = torch.nn.functional.pad(digits, (0, -len(digits) % 8))
        offsets = 1 << (3 * torch.arange(8, dtype=torch.int32))
        words = (digits.unflatten(0, (-1, 8)) * offsets).sum(1).int()
        octets = (words[:, None] // torch.tensor([1, 256, 65536])) % 256
        self.register_buffer("fine", torch.nn.functional.pad(octets.byte().flatten(), (0, 1)))
        self.register_buffer("channels", torch.arange(self.width, dtype=torch.int32))
        self.register_buffer("shifts", 1 << torch.arange(8, dtype=torch.int32))

    def fine_codes(self, index):
        if self.bits == 3:
            bit = (index.unsqueeze(-1) * self.width + self.channels) * 3
            offset = bit // 8
            pair = self.fine[offset].int() + 256 * self.fine[offset + 1].int()
            return (pair // self.shifts[bit % 8]) % 8 - 3
        packed = self.fine[index].int().unsqueeze(-1)
        digits = (packed // self.divisors) % 16
        return digits.flatten(-2)[..., : self.width] - 7

    def rows(self, keys):
        index = self.address.index(keys)
        high = self.coarse[index.clamp_max(self.coarse_rows)].int()
        low = self.fine_codes((index - self.coarse_rows).clamp(0, self.fine_rows - 1))
        return torch.where((keys < self.boundary).unsqueeze(-1), high, low)

    def forward(self, keys):
        return self.rows(keys).float() * self.address.scale


class ResidualRows(nn.Module):
    """Store low-bit features with sparse corrections on the same integer lattice."""

    def __init__(self, base, residual, scale, boundary, bits, factor):
        super().__init__()
        self.base = MixedLevelRows(base, scale, boundary, bits)
        self.correction = SparseTable(residual, scale, bitmap=True, stride=4)
        self.boundary = boundary
        self.factor = factor

    def rows(self, keys):
        multiplier = 1 + (keys >= self.boundary).int() * (self.factor - 1)
        return self.base.rows(keys) * multiplier.unsqueeze(-1) + self.correction.rows(keys)

    def forward(self, keys):
        return self.rows(keys).float() * self.correction.scale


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
    if args.resume_grid:
        state = torch.load(
            args.resume_grid / "best.pt", map_location=device, weights_only=True
        )
        saved = args.resume_config
        previous_precision = (saved["bits"], saved.get("coarse_int8", 0))
        resume_quantized = (
            saved.get("checkpoint_quantized", True)
            and previous_precision == (args.bits, args.coarse_int8)
            and not args.float_minutes
        )
        if resume_quantized:
            model.load_state_dict(state)
            grid.table.quantized = True
        else:
            for name in ("0.table.limits", "0.table.scale"):
                state[name] = model.state_dict()[name]
            model.load_state_dict(state)
    print(f"Learned rows per level: {grid.table.dimensions}", flush=True)
    coords, labels = train.coords.to(device), train.targets.to(device)
    with TemporaryDirectory(prefix="nef-instant-grid-") as directory:
        checkpoint = Path(directory) / "best.pt"
        step = train_field(
            model,
            coords,
            labels,
            args,
            log,
            checkpoint,
        )
        shutil.copyfile(checkpoint, log.directory / "best.pt")
        if checkpoint.with_name("float.pt").exists():
            floating = log.directory / "floating"
            floating.mkdir()
            shutil.copyfile(checkpoint.with_name("float.pt"), floating / "best.pt")
            log.save_json("floating/config.json", config | {"checkpoint_quantized": False})
    log.save_json("config.json", config)
    if args.polish_sweeps:
        codes, step = polish(model, coords, labels, args, log, step)
    else:
        codes = grid.table.int8()
    scale = grid.table.scale.cpu()
    residual = None
    if args.residual_bits:
        boundary = int(grid.offsets.flatten()[args.residual_coarse_int8])
        residual, step = recover_precision(
            model, codes, coords, labels, boundary, args, log, step
        )
        if residual is None:
            print("Source still has errors. Exporting the measured INT8 fit.", flush=True)
    active = int(codes.ne(0).any(1).sum())
    log.log({"train/packed_nonzero_rows": active}, step)
    codes = codes.cpu()
    if residual is not None:
        base, correction, codes, factor = residual
        codes = codes.cpu()
        packed = ResidualRows(
            base.cpu(), correction.cpu(), scale, boundary, args.residual_bits, factor
        ).to(device)
    elif args.coarse_int8 or args.bits == 3:
        boundary = int(grid.offsets.flatten()[args.coarse_int8])
        packed = MixedLevelRows(codes, scale, boundary, args.bits).to(device)
    else:
        packed = PackedChannels(codes, scale, args.low_channels).to(device)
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
    parser.add_argument("--fine-table-bits", type=int)
    parser.add_argument("--fine-levels", type=int, default=0)
    parser.add_argument("--levels", type=int, default=16)
    parser.add_argument("--features", type=int, default=2)
    parser.add_argument("--bits", type=int, choices=(3, 4, 8), default=4)
    parser.add_argument("--coarse-int8", type=int, default=0)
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
    parser.add_argument("--quantization-ramp", type=float, default=0)
    parser.add_argument("--rate-weight", type=float, default=0)
    parser.add_argument("--resume-grid", type=Path)
    parser.add_argument("--save-float", action="store_true")
    parser.add_argument("--polish-sweeps", type=int, default=0)
    parser.add_argument("--polish-limit", type=int, default=65536)
    parser.add_argument("--residual-bits", type=int, choices=(3, 4))
    parser.add_argument("--residual-rounds", type=int, default=30)
    parser.add_argument("--residual-coarse-int8", type=int)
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
    if not 1 <= args.table_bits <= 23 or not 0 <= args.fine_levels < args.levels:
        parser.error("Use table capacities of 2**1 to 2**23 and retain a coarser level")
    if (args.fine_table_bits is None) != (args.fine_levels == 0) or (
        args.fine_table_bits is not None
        and not 1 <= args.fine_table_bits <= 23
    ):
        parser.error("Specify both a valid fine table capacity and a fine level count")
    if not (
        0 <= args.float_minutes
        and 0 <= args.quantization_ramp
        and args.float_minutes + args.quantization_ramp < args.fit_minutes
    ) or (not args.float_minutes and not args.resume_grid):
        parser.error("Allocate time for quantized fitting and warm up new grids")
    if not math.isfinite(args.rate_weight) or args.rate_weight < 0:
        parser.error("Use a finite nonnegative rate weight")
    if args.polish_sweeps < 0 or args.polish_limit < 1:
        parser.error("Use a nonnegative recovery budget and a positive batch limit")
    if args.residual_coarse_int8 is None:
        args.residual_coarse_int8 = min(6, args.levels - 1)
    if args.residual_bits and (
        args.bits != 8
        or args.residual_rounds < 2
        or not 0 <= args.residual_coarse_int8 < args.levels
    ):
        parser.error("Selective precision recovery starts from an INT8 grid")
    if not 0 <= args.coarse_int8 < args.levels or (args.bits == 8 and args.coarse_int8):
        parser.error(
            "Reserve a proper subset of coarse levels at INT8 on a sub-byte grid"
        )
    args.low_channels = args.features if args.bits < 8 else 0
    config = {
        **vars(args),
        "data": str(args.data.resolve()),
        "resume_grid": str(args.resume_grid.resolve()) if args.resume_grid else None,
        "split": "full grid",
        "weight_format": "instant-packed-channels",
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "reference_revision": subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    if args.resume_grid:
        source = args.resume_grid
        if not (source / "config.json").is_file() or not (source / "best.pt").is_file():
            parser.error("Provide an Instant-NGP run directory with its saved weights")
        args.resume_config = json.loads((source / "config.json").read_text())
        saved = {"fine_levels": 0, "fine_table_bits": None} | args.resume_config
        if saved.get("weight_format") != "instant-packed-channels" or any(
            saved.get(name) != getattr(args, name) for name in GRID_SETTINGS
        ):
            parser.error("Resume with the source grid geometry and decoder dimensions")
        if Path(saved["data"]).resolve() != args.data.resolve():
            parser.error("Resume using the same benchmark training data")
        with (source / "best.pt").open("rb") as checkpoint:
            value = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        config.update(source_code_revision=saved["code_revision"], source_sha256=value)
    signal.signal(signal.SIGTERM, interrupt)
    table_sizes = f"t{args.table_bits}"
    if args.fine_levels:
        table_sizes += f"-t{args.fine_table_bits}x{args.fine_levels}"
    prefix = (
        f"overfitter-hashgrid-{args.space}-{table_sizes}"
        f"-l{args.levels}-f{args.features}-q{args.bits}-s{args.seed}"
    )
    log = RunLog(
        Path(os.environ["NEF_RUN_DIR"]),
        prefix,
        config,
        "final/S",
        args.steps + args.polish_sweeps + (args.residual_rounds if args.residual_bits else 0),
        upload=False,
    )
    outcome = "failed"
    try:
        fit(args, config, log)
        outcome = "completed"
    finally:
        log.finish(outcome)
