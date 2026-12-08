# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.11.0", "onnx==1.23.2", "onnxscript==0.7.2", "numpy>=2,<3", "pyarrow>=19,<30", "onnxruntime-gpu==1.22.0"]
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Train the joint-pruned WorldCover hash field, export ONNX and score the full grid.

Run with Python 3.12 on a CUDA machine with pigz, e.g.
    uv run experiments/best_efficiency.py --data data --output outputs/best_efficiency
The historical base fit used wall-clock budgets. Refit scores vary with hardware.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import subprocess
import urllib.request
import zlib
from fcntl import LOCK_EX, flock
from itertools import product
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

WORLDCOVER = {
    10: ("Tree cover", "#006400"),
    20: ("Shrubland", "#ffbb22"),
    30: ("Grassland", "#ffff4c"),
    40: ("Cropland", "#f096ff"),
    50: ("Built-up", "#fa0000"),
    60: ("Bare / sparse", "#b4b4b4"),
    70: ("Snow / ice", "#f0f0f0"),
    80: ("Water", "#0064c8"),
    90: ("Herbaceous wetland", "#0096a0"),
    95: ("Mangroves", "#00cf75"),
    100: ("Moss / lichen", "#fae6a0"),
}


DRIVE_IDS = {  # Google Drive file ids
    "worldcover_train.parquet": "1cJYy7f52VWs19yz3fgNGJWWvh5hzZgb_",
    "worldcover_test.parquet": "1IwcpjBHjRiXJq0ennAErxP5hMbNk8wT-",
}


class WorldCoverDataset(Dataset):
    """(lon, lat) points with WorldCover class indices."""

    class_codes = np.array(list(WORLDCOVER), dtype="uint8")

    def __init__(self, path):
        self.path = Path(path)
        self.download()
        table = pq.read_table(self.path, columns=["worldcover", "geometry"])
        lon = pc.struct_field(table["geometry"], "x").to_numpy()
        lat = pc.struct_field(table["geometry"], "y").to_numpy()
        codes = table["worldcover"].to_numpy()
        self.coords = torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))
        self.targets = torch.from_numpy(np.searchsorted(self.class_codes, codes))

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.coords[index], self.targets[index]

    def download(self):
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {self.path.name}")
        url = (
            "https://drive.usercontent.google.com/download"
            f"?id={DRIVE_IDS[self.path.name]}&export=download&confirm=t"
        )
        partial = self.path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        with partial.open("rb") as stream:
            signature = stream.read(4)
        if signature != b"PAR1":  # e.g. a Google sign-in page
            partial.unlink()
            raise RuntimeError(f"{url} did not return a parquet file; is it shared?")
        partial.rename(self.path)


def export_onnx(model, output, external_weights):
    cfg = SimpleNamespace(output=output, external_weights=external_weights)
    program = torch.onnx.export(
        copy.deepcopy(model).cpu().eval(),
        (torch.zeros(2, 2),),
        input_names=["coords"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        dynamo=True,
        external_data=cfg.external_weights,
    )
    program.save(cfg.output / "model.onnx", external_data=cfg.external_weights)
    if not cfg.external_weights:  # drop weights left over from an earlier run
        (cfg.output / "model.onnx.data").unlink(missing_ok=True)


def load_worldcover(directory: Path, split: str) -> WorldCoverDataset:
    """Use the starter loader and serialize its download across jobs."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"worldcover_{split}.parquet"
    with path.with_suffix(".lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if not path.exists():
            # Run the original downloader before releasing the lock.
            dataset = WorldCoverDataset(path)
            return dataset
    return WorldCoverDataset(path)


CLASSES = len(WORLDCOVER)


def decoder(inputs: int, width: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    layers.append(nn.Linear(inputs, CLASSES))
    return nn.Sequential(*layers)


def load_session(
    path: Path, device: torch.device, threads: int
) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    providers: list[str | tuple[str, dict[str, str]]] = ["CPUExecutionProvider"]
    if device.type == "cuda":
        ort.preload_dlls(msvc=False)
        providers.insert(0, ("CUDAExecutionProvider", {"use_tf32": "0"}))
    session = ort.InferenceSession(str(path), options, providers=providers)
    return session


def predict(
    session: ort.InferenceSession, coords: torch.Tensor, batch_size: int
) -> torch.Tensor:
    """Get the class index with the highest logit for every point."""
    return torch.cat(
        [
            torch.from_numpy(
                session.run(["logits"], {"coords": batch.numpy()})[0].argmax(1)
            )
            for batch in coords.split(batch_size)
        ]
    )


def stored_values(path):
    """Numbers stored in an ONNX file: weight tensors plus constant tensors in nodes."""
    graph = onnx.load(path, load_external_data=False).graph
    tensors = list(graph.initializer) + [
        a.t
        for n in graph.node
        for a in n.attribute
        if a.type == onnx.AttributeProto.TENSOR
    ]
    return sum(math.prod(t.dims) for t in tensors)


def scores(
    output: Path,
    predicted: torch.Tensor,
    target: torch.Tensor,
    heldout: torch.Tensor | None,
) -> dict[str, float | int]:
    """Use the starter's stored-value count and report the live size score too."""
    parameters = stored_values(output / "model.onnx")
    errors = int((predicted != target).sum())
    size_mb = (output / "submission.zip").stat().st_size / 1_000_000
    result: dict[str, float | int] = {
        "final/P": parameters,
        "final/E": errors,
        "final/S": parameters + errors**2,
        "final/acc_full": 1 - errors / len(target),
        "final/size_mb": size_mb,
        "final/S_space_zip": size_mb + errors**2,
    }
    if heldout is not None:
        errors_heldout = int((predicted[heldout] != target[heldout]).sum())
        result["final/acc_heldout"] = 1 - errors_heldout / len(heldout)
    return result


def class_margin(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Subtract the best competing logit from the correct class logit."""
    target = target[:, None]
    correct = logits.gather(1, target)
    competing = logits.scatter(1, target, -torch.inf).amax(1, keepdim=True)
    return (correct - competing).flatten()


@torch.no_grad()
def margins(
    model: nn.Module, coords: torch.Tensor, target: torch.Tensor, batch: int
) -> torch.Tensor:
    return torch.cat(
        [
            class_margin(model(points), labels)
            for points, labels in zip(
                coords.split(batch), target.split(batch), strict=True
            )
        ]
    )


class IntegerRows(nn.Module):
    """Dequantize the learned table values at the requested hash keys."""

    def __init__(self, codes: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        return self.codes[keys].float() * self.scale


def sphere_coordinates(coords):
    lon, lat = (coords * (torch.pi / 180)).unbind(dim=1)
    radius = lat.cos()
    return torch.stack((radius * lon.cos(), radius * lon.sin(), lat.sin()), dim=1)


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
                lim = int(self.limits[index, 0, 0].item())
                q = 0.80 if lim == 1 else (0.96 if lim == 3 else 0.997)
                bounds[: self.low_channels] = torch.quantile(
                    used[:, : self.low_channels], q, dim=0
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
        if getattr(args, "level_weighted_rate", False):
            w = torch.tensor(slots, dtype=torch.float32, device=device)
            w = (w / w.mean()).view(1, args.levels, 1, 1)
            self.register_buffer("level_rate_weights", w)
        else:
            self.level_rate_weights = None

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
        norm = (rows / self.table.scale).abs().log1p()
        if self.level_rate_weights is not None:
            magnitude = (norm * self.level_rate_weights).mean()
        else:
            magnitude = norm.mean()
        return self.interpolate(coords, rows, weights), magnitude


class ZeroStartSparseTable(nn.Module):
    """Bitmap-indexed sparse table with ZERO stored prefix-sum (`start` / `before`) tables.

    Computes per-page cumulative popcounts on the fly from the 1-bit `mask` using a
    tiny dynamic zero offset so torch.onnx.export never constant-folds `start` back
    into a giant int32 initializer inside model.onnx.
    """

    def __init__(
        self, codes: torch.Tensor, scale: torch.Tensor, stride: int = 8
    ) -> None:
        super().__init__()
        if stride not in (1, 2, 4, 8, 16):
            raise ValueError("stride must be one of 1, 2, 4, 8, 16")
        self.stride = stride
        self.page_size = 8 * stride
        occupied = codes.ne(0).any(1)
        padded = F.pad(occupied, (0, -len(codes) % self.page_size))
        groups = padded.reshape(-1, 8)
        bits = torch.tensor([1 << bit for bit in range(8)], dtype=torch.int32)
        mask = (groups.int() * bits).sum(1).byte()
        self.register_buffer("mask", mask)
        values = torch.cat((torch.zeros_like(codes[:1]), codes[occupied]))
        self.register_buffer("values", values)
        self.register_buffer("scale", scale)

        present = torch.arange(256)[:, None].bitwise_and(bits) > 0
        inclusive = present.cumsum(1)
        self.register_buffer("rank", (inclusive * present).flatten().byte())
        self.register_buffer("inclusive", inclusive.flatten().byte())
        self.register_buffer("ones", inclusive[:, -1].byte())
        if stride > 1:
            self.register_buffer("prior", torch.arange(stride - 1, dtype=torch.int64))

    def _start_table(self, keys: torch.Tensor) -> torch.Tensor:
        # Depend trivially on keys[0] so torch.onnx optimizer cannot constant-fold start_table.
        zero = (keys.reshape(-1)[0] * 0).long()
        mask_idx = self.mask.long() + zero
        counts = self.ones[mask_idx].int().reshape(-1, self.stride).sum(1)
        return counts.cumsum(0) - counts

    def bitmap_slot(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        start_table = self._start_table(keys)
        group = keys // 8
        page = group // self.stride
        start = start_table[page]
        if self.stride > 1:
            first = page * self.stride
            masks = self.mask[first.unsqueeze(-1) + self.prior].long()
            previous = self.prior < (group - first).unsqueeze(-1)
            start = start + (self.ones[masks].int() * previous.int()).sum(-1).int()
        return start, self.mask[group].long() * 8 + (keys % 8).long()

    def rank_and_presence(
        self, keys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start, slot = self.bitmap_slot(keys)
        return (start + self.inclusive[slot].int()).long(), self.rank[slot] > 0

    def index(self, keys: torch.Tensor) -> torch.Tensor:
        start, slot = self.bitmap_slot(keys)
        rank = self.rank[slot].int()
        return torch.where(rank > 0, start + rank, 0).long()

    def rows(self, keys: torch.Tensor) -> torch.Tensor:
        return self.values[self.index(keys)]

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        return self.rows(keys).float() * self.scale


def _zlib_size(tensor: torch.Tensor) -> int:
    return len(zlib.compress(tensor.detach().cpu().contiguous().numpy().tobytes(), 6))


def _pack_fine_tensor(arr: torch.Tensor, bits: int, mode: str) -> torch.Tensor:
    width = arr.shape[1]
    if bits == 2:
        digits = arr.flatten().int().remainder(3)
        k = 5 if mode == "r3_5" else 4
        digits = F.pad(digits, (0, -len(digits) % k), value=0)
        powers = torch.tensor([3**i for i in range(k)], dtype=torch.int32)
        return (digits.unflatten(0, (-1, k)) * powers).sum(1).byte()
    if bits == 3:
        if width == 1:
            flat = arr.flatten().int().remainder(7)
            flat = F.pad(flat, (0, len(flat) % 2), value=0)
            pairs = flat.unflatten(0, (-1, 2))
            return (pairs[:, 0] + 7 * pairs[:, 1]).byte()
        # Byte-aligned base-7: 2 symbols per uint8 byte (7^2 = 49 < 256), (0,0) -> 0x00.
        digits = F.pad(arr.int().remainder(7), (0, width % 2), value=0)
        pairs = digits.unflatten(-1, (-1, 2))
        return (pairs[..., 0] + 7 * pairs[..., 1]).byte()
    if bits == 4:
        if width == 1:
            flat = arr.flatten().int().remainder(15)
            flat = F.pad(flat, (0, len(flat) % 2), value=0)
            pairs = flat.unflatten(0, (-1, 2))
            return (pairs[:, 0] + 15 * pairs[:, 1]).byte()
        # Byte-aligned base-15: 2 symbols per uint8 byte (15^2 = 225 < 256), (0,0) -> 0x00.
        digits = F.pad(arr.int().remainder(15), (0, width % 2), value=0)
        pairs = digits.unflatten(-1, (-1, 2))
        return (pairs[..., 0] + 15 * pairs[..., 1]).byte()
    return arr.to(torch.int8)


class CompactMixedLevelRows(nn.Module):
    """Entropy-optimal packed table for mixed INT8 coarse + low-bit fine hash levels.

    - Dense INT8 storage for coarse levels (`keys < boundary`) with zero bitmap overhead.
    - Byte-aligned base-7 (`bits=3`), base-15 (`bits=4`), or radix-3 4/5-trit (`bits=2`)
      for fine levels (`keys >= boundary`).
    - Automatically picks dense vs ZeroStartSparseTable (and r3_4 vs r3_5 for bits=2)
      by directly measuring compressed bytes!
    """

    def __init__(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        boundary: int,
        bits: int = 3,
        stride: int = 8,
        auto_dense: bool = True,
    ) -> None:
        super().__init__()
        self.boundary = int(boundary)
        self.bits = int(bits)
        self.width = int(codes.shape[1])
        self.register_buffer("scale", scale)

        if self.boundary > 0:
            self.register_buffer("coarse", codes[: self.boundary].to(torch.int8))
        else:
            self.coarse = None

        fine_codes = codes[self.boundary :].to(torch.int8)
        self.fine_len = len(fine_codes)

        # Evaluate candidate (sparse: bool, mode: str) encodings by measured compressed bytes.
        modes = ("r3_5", "r3_4") if self.bits == 2 else ("default",)
        sparse_opts = (False, True) if auto_dense else (True,)
        best_cost = None
        best_choice = None

        occupied = fine_codes.ne(0).any(1)
        sparse_rows = torch.cat(
            (fine_codes.new_zeros(1, self.width), fine_codes[occupied])
        )
        dummy_table = ZeroStartSparseTable(
            occupied.to(torch.int8).unsqueeze(-1), torch.empty(0), stride=stride
        )
        mask_cost = _zlib_size(dummy_table.mask)

        for use_sparse in sparse_opts:
            src = sparse_rows if use_sparse else fine_codes
            for mode in modes:
                packed = _pack_fine_tensor(src, self.bits, mode)
                cost = _zlib_size(packed) + (mask_cost if use_sparse else 0)
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_choice = (use_sparse, mode, packed)

        self.use_sparse, self.pack_mode, packed = best_choice
        print(
            f"CompactMixedLevelRows(bits={self.bits}, boundary={self.boundary}, "
            f"fine={self.fine_len}): selected sparse={self.use_sparse}, "
            f"mode={self.pack_mode}, est_fine_zlib={best_cost / 1024:.1f} KB",
            flush=True,
        )

        if self.use_sparse:
            dummy_table.values = packed
            self.address = dummy_table
            self.fine = None
        else:
            self.address = None
            self.register_buffer("fine", packed)

        if self.bits == 2:
            k = 5 if self.pack_mode == "r3_5" else 4
            self.k = k
            self.register_buffer(
                "channels", torch.arange(self.width, dtype=torch.int32)
            )
            self.register_buffer(
                "divisors", torch.tensor([3**i for i in range(k)], dtype=torch.int32)
            )
        elif self.bits == 3:
            self.register_buffer("divisors", torch.tensor([1, 7], dtype=torch.int32))
        elif self.bits == 4:
            self.register_buffer("divisors", torch.tensor([1, 15], dtype=torch.int32))

    def _decode_fine(self, index: torch.Tensor) -> torch.Tensor:
        packed = self.address.values if self.use_sparse else self.fine
        if self.bits == 2:
            flat = index.long().unsqueeze(-1) * self.width + self.channels.long()
            d = (packed[flat // self.k].int() // self.divisors[flat % self.k]) % 3
            return torch.where(d == 2, -1, d)
        if self.bits == 3:
            if self.width == 1:
                idx = index.long()
                raw = packed[idx // 2].int()
                d = (raw // self.divisors[idx % 2]) % 7
                return torch.where(d > 3, d - 7, d).unsqueeze(-1)
            raw = packed[index.long()].int().unsqueeze(-1)
            d = (raw // self.divisors) % 7
            d = d.flatten(-2)[..., : self.width]
            return torch.where(d > 3, d - 7, d)
        if self.bits == 4:
            if self.width == 1:
                idx = index.long()
                raw = packed[idx // 2].int()
                d = (raw // self.divisors[idx % 2]) % 15
                return torch.where(d > 7, d - 15, d).unsqueeze(-1)
            raw = packed[index.long()].int().unsqueeze(-1)
            d = (raw // self.divisors) % 15
            d = d.flatten(-2)[..., : self.width]
            return torch.where(d > 7, d - 15, d)
        return packed[index.long()].int()

    def rows(self, keys: torch.Tensor) -> torch.Tensor:
        if self.boundary > 0:
            fine_keys = (keys - self.boundary).clamp(0, self.fine_len - 1)
            fine_idx = self.address.index(fine_keys) if self.use_sparse else fine_keys
            low = self._decode_fine(fine_idx)
            high = self.coarse[keys.clamp(0, self.boundary - 1)].int()
            return torch.where((keys < self.boundary).unsqueeze(-1), high, low)
        fine_idx = self.address.index(keys) if self.use_sparse else keys
        return self._decode_fine(fine_idx)

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        return self.rows(keys).float() * self.scale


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


def quantize_step_int8(codes, step):
    if step <= 1:
        return codes.clone()
    limit = 127 // step
    return (
        (codes.float() / step).round().clamp(-limit, limit).to(torch.int16) * step
    ).to(torch.int8)


def dequantize_per_level(codes, scale, dimensions):
    parts = codes.split(dimensions)
    return torch.cat([p.float() * scale[i, 0] for i, p in enumerate(parts)])


def quantize_exact_int8(exact, dimensions):
    scales = []
    coded = []
    dequant = []
    for part in exact.split(dimensions):
        used = part[part.ne(0).any(1)].abs()
        bound = (
            used.amax(0).clamp_min(1e-8)
            if len(used)
            else torch.ones(part.shape[1], device=part.device)
        )
        s = bound / 127.0
        q = (part / s).round().clamp(-127, 127).to(torch.int8)
        scales.append(s)
        coded.append(q)
        dequant.append(q.float() * s)
    return (
        torch.cat(coded),
        torch.cat(dequant),
        torch.stack(scales)[:, None, :],
    )


def load_base(source, saved, device):
    settings = {
        "fine_levels": 0,
        "fine_table_bits": None,
        "coarse_int8": 0,
        "level_weighted_rate": False,
    } | saved
    args = SimpleNamespace(**settings)
    grid = InstantGrid(args, device).to(device)
    head = decoder(grid.out_features, args.width, args.depth)
    base = nn.Sequential(grid, head).to(device)
    state = torch.load(source / "best.pt", map_location=device, weights_only=True)
    limits = state["0.table.limits"].expand_as(grid.table.limits)
    if not torch.equal(limits, grid.table.limits):
        raise ValueError(
            "The checkpoint's per-level limits differ from its configuration"
        )
    state["0.table.limits"] = limits
    base.load_state_dict(state)
    codes = grid.table.int8()
    grid.table = IntegerRows(codes, grid.table.scale)
    return base


def compute_margins_with_fixed(
    grid, head, coords, labels, fixed_logits, batch_size=16384
):
    """Compute exact full-grid margins for `head(grid(coords)) + fixed_logits`."""
    out = torch.empty(len(labels), dtype=torch.float32, device=coords.device)
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            end = start + batch_size
            logits = head(grid(coords[start:end])) + fixed_logits[start:end]
            out[start:end] = class_margin(logits, labels[start:end])
    return out


def precompute_logits(module, coords, batch_size=16384):
    chunks = []
    with torch.no_grad():
        for start in range(0, len(coords), batch_size):
            chunks.append(module(coords[start : start + batch_size]))
    return torch.cat(chunks, dim=0)


def restore_with_fixed(
    grid,
    head,
    exact_target,
    coords,
    labels,
    fixed_logits,
    exhaustive: bool,
    allowed_end: int | None = None,
    per_channel: bool = False,
) -> int:
    """Restore highest-gain eligible rows (or individual channels) toward `exact_target`."""
    keys, weights = grid.stencil(coords)
    table = grid.table
    if exhaustive:
        eligible = table.codes[keys].ne(exact_target[keys]).any(-1)
        if allowed_end is not None:
            eligible = eligible & (keys < allowed_end)
        chosen = keys[eligible].unique()
        if len(chosen):
            table.codes[chosen] = exact_target[chosen]
        return len(chosen)
    rows = table.codes[keys].float().requires_grad_()
    delta = exact_target[keys].float() - rows.detach()
    features = grid.interpolate(coords, rows * table.scale, weights)
    logits = head(features) + fixed_logits
    loss = class_margin(logits, labels).sum()
    (gradient,) = torch.autograd.grad(loss, rows)
    if per_channel:
        eligible = delta.ne(0)
        if allowed_end is not None:
            eligible = eligible & (keys < allowed_end).unsqueeze(-1)
        gain = (gradient * delta).masked_fill(~eligible, -torch.inf)
        has_any = eligible.flatten(1).any(1)
        if not has_any.any():
            return 0
        best_flat = gain.flatten(1)[has_any].argmax(1)
        channels = rows.shape[-1]
        best_pos = best_flat // channels
        best_ch = best_flat % channels
        best_key = keys[has_any].flatten(1).gather(1, best_pos.unsqueeze(1)).squeeze(1)
        pair_id = best_key * channels + best_ch
        uniq = pair_id.unique()
        u_key = uniq // channels
        u_ch = uniq % channels
        table.codes[u_key, u_ch] = exact_target[u_key, u_ch]
        return len(uniq)
    eligible = delta.ne(0).any(-1)
    if allowed_end is not None:
        eligible = eligible & (keys < allowed_end)
    gain = (gradient * delta).sum(-1).masked_fill(~eligible, -torch.inf)
    best = keys.flatten(1).gather(1, gain.flatten(1).argmax(1, keepdim=True))
    chosen = best[eligible.flatten(1).any(1)].unique()
    if len(chosen):
        table.codes[chosen] = exact_target[chosen]
    return len(chosen)


def coarsen_base_codes(
    codes: torch.Tensor, step: int, keep_boundary: int, limit: int = 7
) -> torch.Tensor:
    if step <= 1:
        return codes.clone()
    out = codes.clone()
    fine = out[keep_boundary:].float()
    max_q = (limit // step) * step
    coarsened = ((fine / step).round() * step).clamp(-max_q, max_q).to(torch.int8)
    out[keep_boundary:] = coarsened
    return out


def est_base15_kb(codes: torch.Tensor) -> tuple[float, float, int]:
    c = codes.detach().cpu()
    nz_mask = c.ne(0).any(1)
    nz = int(nz_mask.sum())
    dn = (c[:, 0].int().remainder(15) + 15 * c[:, 1].int().remainder(15)).byte()
    z_dn = len(zlib.compress(dn.numpy().tobytes(), 6)) / 1024
    sp = dn[nz_mask]
    bmp = np.packbits(nz_mask.numpy())
    z_sp = (
        len(zlib.compress(sp.numpy().tobytes(), 6))
        + len(zlib.compress(bmp.tobytes(), 6))
    ) / 1024
    return z_dn, z_sp, nz


@torch.no_grad()
def trim_frozen_table(
    grid, head, coords, labels, fixed, minimum, groups, passes, first_row=0
):
    """Try deleting groups of weights and roll back changes touching a lost margin."""
    codes = grid.table.codes
    for sweep in range(passes):
        # Try deleting whole rows first, then single channels on the remaining rows.
        rows = sweep % 2 == 0
        shape = (len(codes), 1 if rows else codes.shape[1])
        assignment = torch.randint(groups, shape, device=codes.device)
        assignment[:first_row] = -1
        before = codes.count_nonzero().item()
        for group in range(groups):
            active = (assignment == group) & codes.ne(0)
            previous = codes.clone()
            codes.masked_fill_(active, 0)
            for attempt in range(8):
                margins = compute_margins_with_fixed(grid, head, coords, labels, fixed)
                low = (margins < minimum).nonzero().flatten()
                if not len(low):
                    break
                for indices in low.split(8192):
                    keys = grid.stencil(coords[indices])[0].reshape(-1).unique()
                    codes[keys] = torch.where(active[keys], previous[keys], codes[keys])
            else:
                codes.copy_(previous)
        print(
            f"Trim sweep {sweep + 1}: {before:,} -> {codes.count_nonzero().item():,} coefficients",
            flush=True,
        )


def prune_and_pack(args, config, saved, log):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    train = load_worldcover(args.data, "train")
    test = load_worldcover(args.data, "test")
    coords, labels = train.coords.to(device), train.targets.to(device)

    # 1. Load frozen base and floating residual checkpoint.
    base = load_base(args.source, saved, device)
    base_grid, base_head = base[0], base[1]
    base_exact = base_grid.table.codes.clone()
    base_scale = base_grid.table.scale
    base_offsets = base_grid.offsets.flatten().tolist()
    base_dims = list(base_grid.slots.flatten().tolist())
    base_limit = (1 << (saved["bits"] - 1)) - 1

    res_grid = InstantGrid(args, device).to(device)
    res_head = nn.Linear(res_grid.out_features, 11, bias=False).to(device)
    model = ResidualField(base, res_grid, res_head)

    state = torch.load(
        args.resume_residual / "best.pt", map_location=device, weights_only=True
    )
    for name, value in base.state_dict().items():
        if not torch.equal(value, state[f"base.{name}"]):
            raise ValueError("Residual checkpoint uses a different frozen base field")
    res_head.load_state_dict(
        {
            k.removeprefix("readout."): v
            for k, v in state.items()
            if k.startswith("readout.")
        }
    )
    gstate = {
        k.removeprefix("grid."): v for k, v in state.items() if k.startswith("grid.")
    }
    current = res_grid.state_dict()
    for name in ("table.limits", "table.scale"):
        gstate[name] = current[name]
    res_grid.load_state_dict(gstate)

    res_dims = list(res_grid.table.dimensions)
    res_float = res_grid.table.weight.detach().clone()
    res_exact_codes, res_exact_deq, res_precise_scale = quantize_exact_int8(
        res_float, res_dims
    )
    res_grid.table = IntegerRows(
        res_exact_deq.clone(), torch.ones_like(res_precise_scale)
    )
    model.eval().requires_grad_(False)

    # Verify exactness of initial (base_exact, res_exact_deq) pair.
    res_logits = precompute_logits(nn.Sequential(res_grid, res_head), coords)
    source_gap = compute_margins_with_fixed(
        base_grid, base_head, coords, labels, res_logits
    )
    if (source_gap <= 0).any():
        raise ValueError(
            f"Initial (base + INT8 residual) had {int((source_gap <= 0).sum())} errors"
        )
    required = (0.85 * source_gap).clamp_max(args.margin)
    z_dn0, z_sp0, nz0 = est_base15_kb(base_exact)
    print(
        f"Initial exact pair verified (E=0). Base nz={nz0:,}, "
        f"est_zlib: dn={z_dn0:.1f} KB, sp={z_sp0:.1f} KB. Target margin={args.margin}",
        flush=True,
    )

    # 2. Stage 1A: Coarse-to-fine level-unlocked zero-base pruning of base[0].
    keep_boundary = int(base_offsets[args.keep_levels])
    base_grid.table.codes.zero_()
    base_grid.table.codes[:keep_boundary].copy_(base_exact[:keep_boundary])

    step = 0
    unlock_levels = sorted(set(args.unlock_levels))
    if unlock_levels[-1] != len(base_dims) - 1:
        unlock_levels.append(len(base_dims) - 1)

    for max_lvl in unlock_levels:
        is_final_lvl = max_lvl == len(base_dims) - 1
        allowed_end = int(base_offsets[max_lvl] + base_dims[max_lvl])
        max_rounds = args.restore_rounds if is_final_lvl else args.level_rounds
        prev_low = len(labels) + 1
        for r in range(max_rounds + 1):
            gap = compute_margins_with_fixed(
                base_grid, base_head, coords, labels, res_logits
            )
            low = (gap < required).nonzero().flatten()
            errs = int((gap <= 0).sum())
            nz = int(base_grid.table.codes.ne(0).any(1).sum())
            print(
                f"Stage 1A [base <=L{max_lvl}] round={r:2d}: "
                f"low={len(low):9,d} errors={errs:9,d} base_nz={nz:9,d}",
                flush=True,
            )
            log.log(
                {
                    "prune_base/low": len(low),
                    "prune_base/errors": errs,
                    "prune_base/nz": nz,
                },
                step,
            )
            step += 1
            if not len(low) or r == max_rounds:
                break
            if not is_final_lvl and r > 0 and len(low) >= int(prev_low * 0.992):
                break
            prev_low = len(low)
            exhaustive = is_final_lvl and r >= max_rounds - 3
            added = 0
            for indices in low.split(4096):
                with torch.no_grad():
                    logits = base_head(base_grid(coords[indices])) + res_logits[indices]
                    active = class_margin(logits, labels[indices]) < required[indices]
                indices = indices[active]
                if len(indices):
                    added += restore_with_fixed(
                        base_grid,
                        base_head,
                        base_exact,
                        coords[indices],
                        labels[indices],
                        res_logits[indices],
                        exhaustive=exhaustive,
                        allowed_end=allowed_end,
                        per_channel=args.per_channel,
                    )
            if added == 0:
                break

    z_dn1, z_sp1, nz1 = est_base15_kb(base_grid.table.codes)
    print(
        f"After Stage 1A (level-unlocked pruning): base_nz={nz1:,}, "
        f"est_zlib: dn={z_dn1:.1f} KB, sp={z_sp1:.1f} KB",
        flush=True,
    )

    # 3. Stage 1B: Progressive value coarsening on retained base rows (e.g. 4 -> 2 -> 1).
    if args.base_steps:
        pruned_base_exact = base_grid.table.codes.clone()
        bsteps = list(args.base_steps)
        base_grid.table.codes.copy_(
            coarsen_base_codes(pruned_base_exact, bsteps[0], keep_boundary, base_limit)
        )
        for s_idx, next_step in enumerate(bsteps[1:], start=1):
            is_final = s_idx == len(bsteps) - 1
            stage_target = coarsen_base_codes(
                pruned_base_exact, next_step, keep_boundary, base_limit
            )
            max_rounds = args.restore_rounds if is_final else 10
            prev_low = len(labels) + 1
            for r in range(max_rounds + 1):
                gap = compute_margins_with_fixed(
                    base_grid, base_head, coords, labels, res_logits
                )
                low = (gap < required).nonzero().flatten()
                errs = int((gap <= 0).sum())
                nz = int(base_grid.table.codes.ne(0).any(1).sum())
                print(
                    f"Stage 1B [base step={next_step}] round={r:2d}: "
                    f"low={len(low):9,d} errors={errs:9,d} base_nz={nz:9,d}",
                    flush=True,
                )
                step += 1
                if not len(low) or r == max_rounds:
                    break
                if not is_final and r > 0 and len(low) >= int(prev_low * 0.992):
                    break
                prev_low = len(low)
                exhaustive = is_final and r >= max_rounds - 3
                added = 0
                for indices in low.split(4096):
                    with torch.no_grad():
                        logits = (
                            base_head(base_grid(coords[indices])) + res_logits[indices]
                        )
                        active = (
                            class_margin(logits, labels[indices]) < required[indices]
                        )
                    indices = indices[active]
                    if len(indices):
                        added += restore_with_fixed(
                            base_grid,
                            base_head,
                            stage_target,
                            coords[indices],
                            labels[indices],
                            res_logits[indices],
                            exhaustive=exhaustive,
                            per_channel=args.per_channel,
                        )
                if added == 0:
                    break
            if not len(low):
                break

    pruned_base_codes = base_grid.table.codes.clone()
    z_dn2, z_sp2, nz2 = est_base15_kb(pruned_base_codes)
    print(
        f"After Stage 1B (base value coarsening): base_nz={nz2:,}, "
        f"est_zlib: dn={z_dn2:.1f} KB, sp={z_sp2:.1f} KB",
        flush=True,
    )

    # 4. Stage 2: Free res_logits, precompute pruned base_logits, and re-prune + coarsen residual.
    del res_logits
    base_logits = precompute_logits(base, coords)
    res_grid.table.codes.zero_()
    for r in range(args.restore_rounds + 1):
        gap = compute_margins_with_fixed(
            res_grid, res_head, coords, labels, base_logits
        )
        low = (gap < required).nonzero().flatten()
        errs = int((gap <= 0).sum())
        res_nz = int(res_grid.table.codes.ne(0).any(1).sum())
        print(
            f"Stage 2A [res zero-base] round={r:2d}: "
            f"low={len(low):9,d} errors={errs:9,d} res_nz={res_nz:9,d}",
            flush=True,
        )
        step += 1
        if not len(low) or r == args.restore_rounds:
            break
        exhaustive = r >= args.restore_rounds - 4
        for indices in low.split(4096):
            with torch.no_grad():
                logits = res_head(res_grid(coords[indices])) + base_logits[indices]
                active = class_margin(logits, labels[indices]) < required[indices]
            indices = indices[active]
            if len(indices):
                restore_with_fixed(
                    res_grid,
                    res_head,
                    res_exact_deq,
                    coords[indices],
                    labels[indices],
                    base_logits[indices],
                    exhaustive=exhaustive,
                    per_channel=args.per_channel,
                )

    high_elem = res_grid.table.codes.ne(0)
    if args.precise_steps:
        rsteps = list(args.precise_steps)
        cur_codes = torch.where(
            high_elem, quantize_step_int8(res_exact_codes, rsteps[0]), 0
        )
        res_grid.table.codes.copy_(
            dequantize_per_level(cur_codes, res_precise_scale, res_dims)
        )
        for s_idx, next_step in enumerate(rsteps[1:], start=1):
            is_final = s_idx == len(rsteps) - 1
            stage_codes = torch.where(
                high_elem, quantize_step_int8(res_exact_codes, next_step), 0
            )
            stage_target = dequantize_per_level(
                stage_codes, res_precise_scale, res_dims
            )
            max_rounds = args.restore_rounds if is_final else 8
            prev_low = len(labels) + 1
            for r in range(max_rounds + 1):
                gap = compute_margins_with_fixed(
                    res_grid, res_head, coords, labels, base_logits
                )
                low = (gap < required).nonzero().flatten()
                errs = int((gap <= 0).sum())
                print(
                    f"Stage 2B [res step={next_step}] round={r:2d}: "
                    f"low={len(low):9,d} errors={errs:9,d}",
                    flush=True,
                )
                step += 1
                if not len(low) or r == max_rounds:
                    break
                if not is_final and len(low) >= prev_low:
                    break
                prev_low = len(low)
                for indices in low.split(4096):
                    with torch.no_grad():
                        logits = (
                            res_head(res_grid(coords[indices])) + base_logits[indices]
                        )
                        active = (
                            class_margin(logits, labels[indices]) < required[indices]
                        )
                    indices = indices[active]
                    if len(indices):
                        restore_with_fixed(
                            res_grid,
                            res_head,
                            stage_target,
                            coords[indices],
                            labels[indices],
                            base_logits[indices],
                            exhaustive=is_final and r >= max_rounds - 4,
                            per_channel=args.per_channel,
                        )
            if not len(low):
                break

    if args.trim_passes:
        current = compute_margins_with_fixed(
            res_grid, res_head, coords, labels, base_logits
        )
        if current.min().item() <= 0:
            raise ValueError("Margin trimming needs an exact starting pair")
        minimum = (0.50 * current).clamp_max(args.trim_margin)
        res_logits = precompute_logits(nn.Sequential(res_grid, res_head), coords)
        trim_frozen_table(
            base_grid,
            base_head,
            coords,
            labels,
            res_logits,
            minimum,
            args.trim_groups,
            args.trim_passes,
            keep_boundary,
        )
        pruned_base_codes = base_grid.table.codes.clone()
        del res_logits
        base_logits = precompute_logits(base, coords)
        trim_frozen_table(
            res_grid,
            res_head,
            coords,
            labels,
            base_logits,
            minimum,
            args.trim_groups,
            args.trim_passes,
        )

    fitted_res = res_grid.table.codes
    res_codes_list = []
    for idx, (part_fit, part_high) in enumerate(
        zip(fitted_res.split(res_dims), high_elem.split(res_dims))
    ):
        q = (
            (part_fit / res_precise_scale[idx, 0])
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
        )
        res_codes_list.append(torch.where(part_high, q, 0))
    res_final_codes = torch.cat(res_codes_list)
    del base_logits

    # 5. Pack both base and residual with ZeroStartSparseTable / CompactMixedLevelRows.
    packed_res = ZeroStartSparseTable(
        res_final_codes.cpu(), res_precise_scale.cpu(), stride=args.stride
    ).to(device)
    res_grid.table = packed_res

    coarse_boundary = int(base_offsets[saved.get("coarse_int8", 0)])
    packed_base = CompactMixedLevelRows(
        pruned_base_codes.cpu(),
        base_scale.cpu(),
        boundary=coarse_boundary,
        bits=saved["bits"],
        stride=args.stride,
        auto_dense=True,
    ).to(device)
    for keys in torch.arange(len(pruned_base_codes)).split(131072):
        stored = packed_base.rows(keys.to(device)).to(torch.int8).cpu()
        if not torch.equal(stored, pruned_base_codes[keys].cpu()):
            raise ValueError("Packed base codes differ from pruned base codes")
    base_grid.table = packed_base

    # Verify exactness before ONNX export.
    log.save_json("config.json", config)
    score_model(
        model,
        train,
        test,
        config,
        log,
        step,
    )


class RunLog:
    def __init__(self, directory):
        self.directory = directory

    def log(self, values, step):
        with (self.directory / "metrics.jsonl").open("a") as stream:
            print(json.dumps({"step": step, **values}), file=stream)

    def save_json(self, name, values):
        (self.directory / name).write_text(
            json.dumps(values, indent=2, default=str) + "\n"
        )


def score_model(model, train, test, config, log, step):
    export_onnx(model, log.directory, False)
    path = log.directory / "model.onnx"
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"recipe_revision": config["recipe_revision"]})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    archive = log.directory / "submission.zip"
    with archive.open("wb") as stream:
        subprocess.run(
            ["pigz", "--zip", "-11", "-p", "2", "--no-time", "--stdout", path.name],
            cwd=log.directory,
            stdout=stream,
            check=True,
        )
    with (
        ZipFile(archive) as bundle,
        bundle.open(path.name) as packed,
        path.open("rb") as source,
    ):
        if (
            hashlib.file_digest(packed, "sha256").digest()
            != hashlib.file_digest(source, "sha256").digest()
        ):
            raise ValueError("Compressed model differs from the scored ONNX file")
    verified = {}
    providers = [("CPUExecutionProvider", "cpu")]
    if config["device"] == "cuda":
        providers.append(("CUDAExecutionProvider", "cuda"))
    for provider, device in providers:
        session = load_session(path, torch.device(device), config["threads"])
        if session.get_providers()[0] != provider:
            raise RuntimeError(f"Could not initialize {provider}")
        predicted = predict(session, train.coords, 8192)
        verified[provider] = int((predicted != train.targets).sum())
        if device == "cpu":
            metrics = scores(log.directory, predicted, train.targets, None)
            metrics["final/acc_public_test"] = (
                (predict(session, test.coords, 8192) == test.targets)
                .double()
                .mean()
                .item()
            )
        del session
    log.save_json("scores.json", {"metrics": metrics, "verification": verified})
    print(json.dumps(metrics), flush=True)
    if any(verified.values()):
        raise RuntimeError(f"Export did not retain the exact fit: {verified}")


def fit_checkpoint(model, coords, labels, config, directory, *, residual):
    """Fit the base through its INT4 phase, or fit the floating residual to margin."""
    grid, head = model
    table = torch.optim.SparseAdam([grid.table.weight], lr=0.004)
    head_opt = torch.optim.AdamW(head.parameters(), lr=0.0005, fused=coords.is_cuda)
    best = (len(labels) + 1, len(labels) + 1)
    checkpoint = directory / "best.pt"
    started = monotonic()
    for step in range(1_000_001):
        elapsed = (monotonic() - started) / 60
        finished = step == 1_000_000 or (not residual and elapsed >= config.fit_minutes)
        if (
            not residual
            and not grid.table.quantized
            and step > 0
            and (elapsed >= config.float_minutes or finished)
        ):
            model.load_state_dict(torch.load(checkpoint, weights_only=True))
            grid.table.prepare_quantization()
            for optimizer, rate in ((table, 0.0015), (head_opt, 0.00015)):
                optimizer.state.clear()
                optimizer.param_groups[0]["lr"] = rate
            best = (len(labels) + 1, len(labels) + 1)
        if step % config.scan_every == 0 or finished:
            gap = margins(model, coords, labels, 16384)
            hard = (gap < 0.08).nonzero().flatten()
            quality = (int((gap <= 0).sum()), len(hard))
            if quality < best:
                best = quality
                torch.save(model.state_dict(), checkpoint)
            print(
                f"{directory.name} step {step}: {quality[0]} ties/errors, {len(hard)} below margin",
                flush=True,
            )
            if not len(hard):
                if residual:
                    # Pruning starts from an exact INT8 approximation of the float table.
                    floating = grid.table
                    _, values, scale = quantize_exact_int8(
                        floating.weight.detach(), floating.dimensions
                    )
                    grid.table = IntegerRows(values, torch.ones_like(scale))
                    exact = margins(model, coords, labels, 16384).min().item() > 0
                    grid.table = floating
                    if exact:
                        torch.save(model.state_dict(), checkpoint)
                        return
                elif grid.table.quantized:
                    return
        if finished:
            break
        count = config.batch_size // 2 if len(hard) else 0
        indices = torch.randint(
            len(labels), (config.batch_size - count,), device=coords.device
        )
        if count:
            indices = torch.cat(
                (
                    indices,
                    hard[torch.randint(len(hard), (count,), device=coords.device)],
                )
            )
        logits = model(coords[indices])
        target = labels[indices]
        if residual:
            loss = F.relu(0.08 - class_margin(logits, target)).mean()
        else:
            loss = F.cross_entropy(logits, target)
            if grid.table.quantized:
                loss = 0.1 * loss + F.relu(0.08 - class_margin(logits, target)).mean()
        table.zero_grad(set_to_none=True)
        head_opt.zero_grad(set_to_none=True)
        loss.backward()
        table.step()
        head_opt.step()
    if residual:
        raise RuntimeError("Residual fit exhausted its updates before INT8 exactness")


def train_sources(options):
    train = load_worldcover(options.data, "train")
    device = torch.device(options.device)
    coords, labels = train.coords.to(device), train.targets.to(device)
    common = {
        "space": "lonlat",
        "aspect": 2,
        "table_bits": 20,
        "fine_table_bits": None,
        "fine_levels": 0,
        "coarse_int8": 0,
        "bits": 4,
    }
    base_cfg = dict(
        common,
        levels=12,
        features=2,
        low_channels=2,
        min_resolution=16,
        max_resolution=8192,
        coordinate_skip=True,
        interpolation="linear",
        width=64,
        depth=2,
        batch_size=3072,
        scan_every=2000,
        fit_minutes=options.base_minutes,
        float_minutes=options.base_float_minutes,
    )
    base_dir = options.output / "base"
    base_dir.mkdir()
    RunLog(base_dir).save_json("config.json", base_cfg)
    torch.manual_seed(20)
    grid = InstantGrid(SimpleNamespace(**base_cfg), device).to(device)
    model = nn.Sequential(grid, decoder(grid.out_features, 64, 2)).to(device)
    fit_checkpoint(
        model, coords, labels, SimpleNamespace(**base_cfg), base_dir, residual=False
    )
    del model, grid

    torch.manual_seed(20)
    residual_dir = options.output / "residual"
    residual_dir.mkdir()
    residual = SimpleNamespace(
        **dict(
            common,
            levels=2,
            features=4,
            low_channels=4,
            min_resolution=4096,
            max_resolution=12288,
            coordinate_skip=False,
            interpolation="smoothstep",
            scan_every=500,
            batch_size=768,
        )
    )
    base = load_base(base_dir, base_cfg, device)
    grid = InstantGrid(residual, device).to(device)
    model = ResidualField(
        base, grid, nn.Linear(grid.out_features, 11, bias=False).to(device)
    )
    fit_checkpoint(model, coords, labels, residual, residual_dir, residual=True)
    return base_dir, residual_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/best_efficiency"))
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="CUDA training verifies both CPU and CUDA. CPU training verifies CPU.",
    )
    parser.add_argument(
        "--base-minutes", type=float, default=15, help="Total base fitting time"
    )
    parser.add_argument(
        "--base-float-minutes",
        type=float,
        default=8,
        help="Base fitting time before INT4 quantization",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--base",
        type=Path,
        help="Reuse a base directory containing best.pt and config.json",
    )
    parser.add_argument(
        "--residual",
        type=Path,
        help="Reuse its paired floating residual directory with best.pt",
    )
    options = parser.parse_args(argv)
    if bool(options.base) != bool(options.residual):
        parser.error("--base and --residual must be supplied together")
    if options.threads < 1 or not 0 < options.base_float_minutes < options.base_minutes:
        parser.error("Use positive threads and 0 < base-float-minutes < base-minutes")
    if options.device == "cuda" and (
        not torch.cuda.is_available()
        or "CUDAExecutionProvider" not in ort.get_available_providers()
    ):
        parser.error(
            "Training and dual-provider scoring require CUDA PyTorch and onnxruntime-gpu"
        )
    if not shutil.which("pigz"):
        parser.error("Install pigz for the winning ZIP compression settings")
    torch.set_num_threads(options.threads)
    options.output.mkdir(parents=True, exist_ok=True)
    if any(options.output.iterdir()):
        parser.error("Choose an empty output directory")
    base, residual = (
        (options.base, options.residual) if options.base else train_sources(options)
    )
    settings = {
        "source": base,
        "resume_residual": residual,
        "data": options.data,
        "device": options.device,
        "threads": options.threads,
        "seed": 73,
        "space": "lonlat",
        "table_bits": 20,
        "levels": 2,
        "features": 4,
        "min_resolution": 4096,
        "max_resolution": 12288,
        "interpolation": "smoothstep",
        "trim_passes": 2,
        "trim_groups": 6,
        "trim_margin": 0.02,
        "keep_levels": 4,
        "unlock_levels": [6, 7, 8, 9, 10, 11],
        "level_rounds": 8,
        "restore_rounds": 34,
        "base_steps": [6, 4, 2, 1],
        "precise_steps": [16, 8, 4, 2, 1],
        "stride": 8,
        "per_channel": True,
        "margin": 0.08,
        "bits": 2,
        "low_channels": 4,
        "aspect": 2,
        "fine_levels": 0,
        "coarse_int8": 0,
        "fine_table_bits": None,
        "coordinate_skip": False,
    }
    config = dict(settings, recipe_revision="2c8c9797926b76b54ceed4e2fc9090a53ec69a12")
    for name, folder in (("source_sha256", base), ("resume_sha256", residual)):
        with (folder / "best.pt").open("rb") as stream:
            config[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    prune_and_pack(
        SimpleNamespace(**settings),
        config,
        json.loads((base / "config.json").read_text()),
        RunLog(options.output),
    )


if __name__ == "__main__":
    main()
