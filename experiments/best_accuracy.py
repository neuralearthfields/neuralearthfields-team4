# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.11.0", "onnx==1.23.2", "onnxscript==0.7.2", "numpy>=2,<3", "pyarrow>=19,<30", "onnxruntime-gpu==1.22.0", "astropy-healpix>=1.1,<2"]
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Train a geographic feature field from coordinates and WorldCover labels. Eight
spatial resolutions share randomly initialized trainable feature vectors. The
network interpolates these vectors and combines them with periodic coordinate
features. Every stored geographic feature receives its value through training.

    uv run experiments/best_accuracy.py --data data
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from itertools import product
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import astropy.units as u
import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from astropy_healpix import HEALPix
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


@dataclass(frozen=True)
class DataSplit:
    train: torch.Tensor
    heldout: torch.Tensor | None
    block_ids: tuple[int, ...]


def split_grid(
    coords: torch.Tensor, *, holdout: bool, nside: int, fraction: float, seed: int
) -> DataSplit:
    """Keep every point in a selected HEALPix block out of training."""
    if not holdout:
        return DataSplit(torch.arange(len(coords)), None, ())
    healpix = HEALPix(nside=nside, order="nested")
    lon, lat = coords.numpy().T
    blocks = healpix.lonlat_to_healpix(lon * u.deg, lat * u.deg)
    occupied = np.unique(blocks)
    count = max(1, round(len(occupied) * fraction))
    if count >= len(occupied):
        raise ValueError("Need at least one occupied block in each split")
    chosen = np.sort(np.random.default_rng(seed).choice(occupied, count, replace=False))
    heldout = np.isin(blocks, chosen)
    return DataSplit(
        torch.from_numpy(np.flatnonzero(~heldout)),
        torch.from_numpy(np.flatnonzero(heldout)),
        tuple(chosen.tolist()),
    )


def sphere_xyz(coords: torch.Tensor) -> torch.Tensor:
    """Convert longitude and latitude in degrees to unit-sphere coordinates."""
    lon, lat = (coords * (math.pi / 180)).unbind(dim=-1)
    return torch.stack(
        (lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), dim=-1
    )


class FourierFeatures(nn.Module):
    def __init__(self, bands: int, first_band: int = 0) -> None:
        super().__init__()
        indices = torch.arange(first_band, first_band + bands)
        self.register_buffer("frequencies", math.pi * 2.0**indices)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        xyz = sphere_xyz(coords)
        phase = xyz.unsqueeze(-1) * self.frequencies
        return torch.cat((xyz, phase.sin().flatten(1), phase.cos().flatten(1)), dim=1)


@dataclass(frozen=True)
class HashConfig:
    width: int = 96
    depth: int = 2
    space: str = "xyz"
    levels: int = 8
    min_resolution: int = 8
    max_resolution: int = 512
    table_size: int = 32749
    features: int = 2

    def build(self) -> nn.Module:
        return nn.Sequential(
            HashFeatures(self),
            decoder(self.levels * self.features, self.width, self.depth),
        )


class HashFeatures(nn.Module):
    def __init__(self, cfg: HashConfig) -> None:
        super().__init__()
        self.periodic = cfg.space == "lonlat"
        dimensions = 2 if self.periodic else 3
        self.table_size = cfg.table_size
        resolutions = (
            torch.linspace(
                math.log(cfg.min_resolution), math.log(cfg.max_resolution), cfg.levels
            )
            .exp()
            .round()
            .long()
        )
        self.register_buffer("resolutions", resolutions.view(1, -1, 1))
        self.register_buffer(
            "offsets", torch.arange(cfg.levels).view(1, -1, 1) * cfg.table_size
        )
        self.register_buffer(
            "corners", torch.tensor(list(product((0, 1), repeat=dimensions)))
        )
        self.register_buffer(
            "primes", torch.tensor((1, 2654435761, 805459861)[:dimensions])
        )
        self.table = nn.Embedding(cfg.levels * cfg.table_size, cfg.features)
        nn.init.uniform_(self.table.weight, -1e-4, 1e-4)

    def stencil(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return shared vertex indices and their interpolation weights."""
        if self.periodic:
            longitude, latitude = coords.unbind(dim=-1)
            points = torch.stack((longitude / 360 + 0.5, latitude / 180 + 0.5), dim=-1)
        else:
            points = (sphere_xyz(coords) + 1) * 0.5

        positions = points[:, None, :] * self.resolutions
        lower = positions.floor()
        fraction = (positions - lower).unsqueeze(2)
        vertices = lower.long().unsqueeze(2) + self.corners
        if self.periodic:
            longitude = vertices[..., 0].remainder(self.resolutions)
            vertices = torch.stack((longitude, vertices[..., 1]), dim=-1)
        # ORT CUDA 1.22 rounds int64 ReduceSum through float32. Add coordinates
        # directly so the low bits of the hash stay exact on both providers.
        x, y, *z = (vertices * self.primes).unbind(dim=-1)
        key = x + y
        if z:
            key = key + z[0]
        keys = key.remainder(self.table_size) + self.offsets
        weight = torch.where(self.corners.bool(), fraction, 1 - fraction).prod(dim=-1)
        return keys, weight.unsqueeze(-1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        keys, weight = self.stencil(coords)
        return (self.table(keys) * weight).sum(dim=2).flatten(1)


@dataclass(frozen=True)
class HybridConfig(HashConfig):
    bands: int = 6

    def build(self) -> nn.Module:
        features = self.levels * self.features + 3 + 6 * self.bands
        return nn.Sequential(
            HybridFeatures(self), decoder(features, self.width, self.depth)
        )


class HybridFeatures(nn.Module):
    def __init__(self, cfg: HybridConfig) -> None:
        super().__init__()
        self.grid = HashFeatures(cfg)
        self.fourier = FourierFeatures(cfg.bands)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.fourier(coords), self.grid(coords)), dim=1)


def build_model():
    return HybridConfig(width=192).build()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/best_accuracy"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20000)
    args = parser.parse_args(argv)
    if min(args.steps, args.threads) < 1:
        parser.error("Use positive steps and threads")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for CPU training.")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    grid = load_worldcover(args.data, "train")
    split = split_grid(grid.coords, holdout=True, nside=512, fraction=0.1, seed=2026)
    coords = grid.coords[split.train].to(args.device)
    labels = grid.targets[split.train].to(args.device)
    model = build_model().to(args.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001, fused=args.device == "cuda"
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=0.001 * 0.05
    )
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(labels), (8192,), device=args.device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(coords[ids]), labels[ids], reduction="none").mean()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 2000 == 0:
            print(
                f"Update {step}/{args.steps}, training loss {loss.item():.4f}",
                flush=True,
            )

    model = model.cpu().eval()
    program = torch.onnx.export(
        model,
        (torch.zeros(2, 2),),
        input_names=["coords"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        dynamo=True,
        external_data=False,
    )
    path = args.output / "model.onnx"
    program.save(path, external_data=False)
    onnx.checker.check_model(str(path))
    session = load_session(path, torch.device("cpu"), args.threads)
    heldout = grid.coords[split.heldout]
    probe = heldout[:: max(1, len(heldout) // 512)]
    with torch.inference_mode():
        np.testing.assert_allclose(
            session.run(None, {"coords": probe.numpy()})[0],
            model(probe).numpy(),
            rtol=2e-4,
            atol=1e-3,
        )
    test = load_worldcover(args.data, "test")
    scores = {}
    for key, x, y in (
        ("acc_heldout", heldout, grid.targets[split.heldout]),
        ("acc_public_test", test.coords, test.targets),
    ):
        scores["final/" + key] = float((predict(session, x, 8192) == y).double().mean())
    with ZipFile(args.output / "submission.zip", "w", ZIP_STORED) as archive:
        archive.write(path, "model.onnx")
    result = {
        "metrics": scores,
        "steps": args.steps,
        "seed": 0,
        "split_seed": 2026,
        "holdout_points": len(heldout),
        "public_test_points": len(test),
        "evaluation_provider": "CPUExecutionProvider",
    }
    (args.output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
