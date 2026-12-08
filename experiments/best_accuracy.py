# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.11.0", "onnx==1.23.2", "onnxscript==0.7.2", "numpy>=2,<3", "pyarrow>=19,<30", "onnxruntime-gpu==1.22.0", "astropy-healpix>=1.1,<2", "pillow"]
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Train the five-member MODIS blend, export its tiled ONNX graph and score it.

    uv run experiments/best_accuracy.py --data data --imagery data/modis --output outputs/best_accuracy

Missing WorldCover and seasonal MODIS inputs are downloaded. The default fit uses
the published geographic split, model sizes, training durations and blend weights.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import shutil
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import astropy.units as u
import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from astropy_healpix import HEALPix
from onnx import compose, helper, numpy_helper
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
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


@dataclass(frozen=True)
class RegionalPlaneConfig:
    width: int = 256
    depth: int = 3
    bands: int = 9
    divisions: int = 8
    levels: int = 2
    min_resolution: int = 8
    max_resolution: int = 32
    features: int = 4
    factorization: ClassVar[str] = "plane"

    def build(self) -> nn.Module:
        if not 1 <= self.min_resolution <= self.max_resolution:
            raise ValueError("Use positive, ordered regional grid resolutions")
        if min(self.divisions, self.levels, self.features) < 1:
            raise ValueError("Use positive tile, level, and feature counts")
        outputs = self.levels * self.features * (2 if self.factorization == "vm" else 1)
        return nn.Sequential(
            RegionalFeatures(self),
            decoder(outputs + 3 + 6 * self.bands, self.width, self.depth),
        )


class PlanetaryVMConfig(RegionalPlaneConfig):
    factorization = "vm"


class RegionalFeatures(nn.Module):
    def __init__(self, cfg: RegionalPlaneConfig) -> None:
        super().__init__()
        self.divisions = cfg.divisions
        self.fourier = FourierFeatures(cfg.bands)
        resolutions = (
            torch.linspace(
                math.log(cfg.min_resolution), math.log(cfg.max_resolution), cfg.levels
            )
            .exp()
            .round()
            .tolist()
            if cfg.levels > 1
            else [cfg.max_resolution]
        )
        self.levels = nn.ModuleList(
            RegionalFeatureLevel(
                int(resolution),
                6 * cfg.divisions**2,
                cfg.features,
                cfg.factorization,
            )
            for resolution in resolutions
        )
        self.register_buffer("axes", torch.arange(3))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        xyz = sphere_xyz(coords)
        # Project onto the cube face normal to the largest absolute component.
        axis = xyz.abs().argmax(dim=1, keepdim=True)
        normal = xyz.gather(1, axis)
        face = 2 * axis[:, 0] + (normal[:, 0] < 0).long()
        other_axes = (axis + self.axes[1:]) % 3
        uv = xyz.gather(1, other_axes) / normal.abs()
        position = ((uv + 1) * (self.divisions / 2)).clamp(0, self.divisions)
        tile_xy = position.floor().long().clamp_max(self.divisions - 1)
        tile = (face * self.divisions + tile_xy[:, 0]) * self.divisions + tile_xy[:, 1]
        local = position - tile_xy
        # Tile features fade near seams so either side shares the same limit.
        edge = torch.minimum(local, 1 - local).amin(dim=1, keepdim=True)
        features = [level(tile, local, edge) for level in self.levels]
        return torch.cat([*features, self.fourier(coords)], dim=1)


class RegionalFeatureLevel(nn.Module):
    def __init__(
        self, resolution: int, tiles: int, features: int, factorization: str
    ) -> None:
        super().__init__()
        self.resolution = resolution
        self.side = resolution + 1
        self.factorization = factorization
        self.plane = nn.Embedding(tiles * self.side**2, features)
        nn.init.normal_(self.plane.weight, std=0.1)
        if factorization != "plane":
            self.x_line = nn.Embedding(tiles * self.side, features)
            self.y_line = nn.Embedding(tiles * self.side, features)
            mean = 1.0 if factorization == "kplanes" else 0.0
            for line in (self.x_line, self.y_line):
                nn.init.normal_(line.weight, mean=mean, std=0.1)

    def forward(
        self, tile: torch.Tensor, local: torch.Tensor, edge: torch.Tensor
    ) -> torch.Tensor:
        position = local * self.resolution
        lower = position.floor().long().clamp_max(self.resolution - 1)
        x, y = lower.unbind(dim=1)
        fx, fy = (position - lower).unsqueeze(-1).unbind(dim=1)
        corner = (tile * self.side + x) * self.side + y
        left = torch.lerp(self.plane(corner), self.plane(corner + 1), fy)
        right = torch.lerp(
            self.plane(corner + self.side), self.plane(corner + self.side + 1), fy
        )
        plane = torch.lerp(left, right, fx)
        taper = (edge * self.resolution).clamp_max(1)
        if self.factorization == "plane":
            return plane * taper

        x_key = tile * self.side + x
        y_key = tile * self.side + y
        x_factor = torch.lerp(self.x_line(x_key), self.x_line(x_key + 1), fx)
        y_factor = torch.lerp(self.y_line(y_key), self.y_line(y_key + 1), fy)
        axis_product = x_factor * y_factor
        # At fixed time, K-Planes multiplies the spatial plane by two lines.
        # VM passes an independent spatial plane and line product to the decoder.
        features = (
            plane * axis_product
            if self.factorization == "kplanes"
            else torch.cat((plane, axis_product), dim=1)
        )
        return features * taper


def read_rasters(directory: Path, items: list[dict]) -> list[torch.Tensor]:
    rasters = []
    for item in items:
        path = directory / item["file"]
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Satellite checksum mismatch for {path.name}")
        rasters.append(torch.from_numpy(np.load(path)))
    return rasters


class SeasonalTeacher(nn.Module):
    """Condition land-cover scores on coordinates and monthly NDVI inputs."""

    def __init__(
        self,
        directory: Path,
        reflectance: Path | None = None,
        sensor_context: bool = False,
        masked_months: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        source = json.loads((directory / "sources.json").read_text())
        months = [int(item["date"][5:7]) for item in source["months"]]
        if set(masked_months) - set(months):
            raise ValueError("Each masked month must be present in the NDVI manifest")
        self.register_buffer(
            "visible_months",
            torch.tensor([month not in masked_months for month in months])
            if masked_months
            else None,
            persistent=False,
        )
        rasters = read_rasters(directory, source["months"])
        self.register_buffer("rasters", torch.stack(rasters), persistent=False)
        bands = None
        if reflectance:
            scenes = json.loads((reflectance / "sources.json").read_text())["scenes"]
            bands = torch.cat(read_rasters(reflectance, scenes))
            if bands.shape[1:] != self.rasters.shape[1:]:
                raise ValueError("The teacher requires aligned satellite rasters")
        self.register_buffer("reflectance", bands, persistent=False)
        self.missing = source["missing"]
        self.scale = source["scale"]
        self.sensor_context = sensor_context
        self.position = FourierFeatures(6)
        self.head = decoder(
            39
            + 2 * len(rasters)
            + (len(bands) if bands is not None else 0)
            + (
                2 * (len(rasters) + (len(bands) if bands is not None else 0))
                if sensor_context
                else 0
            ),
            256,
            3,
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        _, height, width = self.rasters.shape
        lon, lat = coords.unbind(1)
        row = ((90 - lat) * (height / 180)).floor().long().clamp(0, height - 1)
        col = ((lon + 180) * (width / 360)).floor().long().remainder(width)
        raw = self.rasters[:, row, col].T
        valid = raw != self.missing
        ndvi = torch.where(valid, raw.float() * self.scale, 0)
        if self.visible_months is not None:
            ndvi = ndvi * self.visible_months
        features = [self.position(coords), ndvi, valid.float()]
        if self.reflectance is not None:
            features.append(self.reflectance[:, row, col].T.float() / 255)
        if self.sensor_context:
            features.extend(self.context(row, col))
        return self.head(torch.cat(features, dim=1))

    def context(self, row: torch.Tensor, col: torch.Tensor) -> list[torch.Tensor]:
        """Read local variation in a three-by-three MODIS window around each point."""
        _, h, w = self.rasters.shape
        delta = torch.arange(-1, 2, device=row.device)
        rows = (row[:, None, None] + delta[None, :, None]).clamp(0, h - 1)
        cols = (col[:, None, None] + delta[None, None, :]).remainder(w)
        raw = self.rasters[:, rows, cols].flatten(2)
        valid = raw.ne(self.missing)
        values = torch.where(valid, raw.float() * self.scale, 0)
        count = valid.sum(-1).clamp_min(1)
        mean = values.sum(-1) / count
        variance = (
            torch.where(valid, (values - mean[:, :, None]).square(), 0).sum(-1) / count
        )
        if self.visible_months is not None:
            mean = mean * self.visible_months[:, None]
            variance = variance * self.visible_months[:, None]
        features = [mean.T, variance.sqrt().T]
        if self.reflectance is not None:
            bands = self.reflectance[:, rows, cols].float().flatten(2) / 255
            features.extend((bands.mean(-1).T, bands.std(-1, unbiased=False).T))
        return features


def soft_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Match the detached teacher class distribution at temperature two."""
    return 4 * F.kl_div(
        F.log_softmax(student.float() / 2, 1),
        F.softmax(teacher.detach().float() / 2, 1),
        reduction="batchmean",
    )


def satellite_points(
    teacher: SeasonalTeacher,
    excluded: tuple[int, ...],
    nside: int,
    seed: int,
    draws: int = 8_000_000,
) -> torch.Tensor:
    """Sample independent sensor pixels by surface area with bounded working memory."""
    device = teacher.rasters.device
    _, height, width = teacher.rasters.shape
    streams = []
    for offset in (0, draws, 2 * draws):
        bit_generator = np.random.PCG64(seed)
        bit_generator.advance(offset)
        streams.append(np.random.Generator(bit_generator))
    rng_lon, rng_lat, rng_keep = streams
    hp = HEALPix(nside=nside, order="nested")
    parts = []
    chunk = 500_000
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        lon = rng_lon.uniform(-180, 180, size)
        lat = np.rad2deg(np.arcsin(rng_lat.uniform(-1, 1, size)))
        col = ((lon + 180) * width / 360).astype(np.int64)
        row = ((90 - lat) * height / 180).astype(np.int64)
        raw = teacher.rasters[
            :, torch.from_numpy(row).to(device), torch.from_numpy(col).to(device)
        ]
        observed = raw.ne(teacher.missing).any(0).cpu().numpy()
        keep = observed | (rng_keep.random(size) < 0.08)
        points = np.column_stack(
            (
                (col[keep] + 0.5) * 360 / width - 180,
                90 - (row[keep] + 0.5) * 180 / height,
            )
        ).astype("float32")
        if excluded:
            blocks = hp.lonlat_to_healpix(points[:, 0] * u.deg, points[:, 1] * u.deg)
            points = points[~np.isin(blocks, excluded)]
        parts.append(torch.from_numpy(points))
    return torch.cat(parts).to(device)


SERVER = "https://gibs.earthdata.nasa.gov"
NDVI_LAYER = "MODIS_Terra_L3_NDVI_Monthly"
PALETTE = f"{SERVER}/colormaps/v1.3/MODIS_L3_NDVI.xml"
MONTHS = (1, 4, 7, 10)
MISSING = -128


def download(url: str) -> bytes:
    return subprocess.check_output(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "3",
            "--retry-all-errors",
            "--max-time",
            "45",
            "--limit-rate",
            "4M",
            url,
        ]
    )


def make_palette(xml: bytes) -> np.ndarray:
    colors = np.full(1 << 24, MISSING, dtype=np.int8)
    for item in ET.fromstring(xml).iter("ColorMapEntry"):
        if item.get("transparent") == "true":
            continue
        r, g, b = map(int, item.attrib["rgb"].split(","))
        low, high = map(float, item.attrib["value"][1:-1].split(","))
        colors[(r * 256 + g) * 256 + b] = round(100 * (low + high) / 2)
    return colors


def fetch_ndvi(directory):
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    xml = download(PALETTE)
    colors = make_palette(xml)
    zoom = 5
    rows = 10 * 2 ** (zoom - 4)
    columns = 2 * rows
    sources = []
    for month in sorted(set(MONTHS)):
        date = f"2021-{month:02}-01"
        path = directory / f"ndvi-{date}.npy"
        endpoint = f"{SERVER}/wmts/epsg4326/best/{NDVI_LAYER}/default/{date}/1km/{zoom}"
        if not path.exists():
            partial = path.with_suffix(".partial.npy")
            raster = np.lib.format.open_memmap(
                partial, mode="w+", dtype=np.int8, shape=(rows * 512, columns * 512)
            )

            def fetch(
                tile: tuple[int, int], endpoint: str = endpoint
            ) -> tuple[int, int, np.ndarray]:
                row, col = tile
                raw = download(f"{endpoint}/{row}/{col}.png")
                rgba = np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))
                rgb = rgba[:, :, :3].astype(np.int32)
                keys = (rgb[:, :, 0] * 256 + rgb[:, :, 1]) * 256 + rgb[:, :, 2]
                values = colors[keys]
                values[rgba[:, :, 3] == 0] = MISSING
                return row, col, values

            with ThreadPoolExecutor(max_workers=4) as workers:
                for row, col, values in workers.map(
                    fetch, product(range(rows), range(columns))
                ):
                    raster[row * 512 : (row + 1) * 512, col * 512 : (col + 1) * 512] = (
                        values
                    )
            valid = int((raster != MISSING).sum())
            if valid < 0.05 * raster.size:
                raise ValueError(f"Unexpected coverage in {date}: {valid} valid pixels")
            raster.flush()
            del raster
            partial.replace(path)
        if np.load(path, mmap_mode="r").shape != (rows * 512, columns * 512):
            raise ValueError("Use a separate directory for each tile zoom")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        sources.append(
            {
                "date": date,
                "file": path.name,
                "sha256": digest,
                "tile_endpoint": endpoint,
            }
        )
        print(f"{date} ready", flush=True)
    metadata = {
        "layer": NDVI_LAYER,
        "palette": PALETTE,
        "palette_sha256": hashlib.sha256(xml).hexdigest(),
        "extent": [-180, -90, 180, 90],
        "pixel_degrees": 360 / (columns * 512),
        "scale": 0.01,
        "missing": MISSING,
        "months": sources,
    }
    partial = directory / "sources.tmp"
    partial.write_text(json.dumps(metadata, indent=2) + "\n")
    partial.replace(directory / "sources.json")


REFLECTANCE_LAYER = "MODIS_Terra_L3_SurfaceReflectance_Bands721_8Day"


def fetch_date(directory: Path, date: str, zoom: int) -> dict[str, str]:
    from PIL import Image

    rows = 10 * 2 ** (zoom - 4)
    columns = 2 * rows
    endpoint = (
        f"{SERVER}/wmts/epsg4326/best/{REFLECTANCE_LAYER}/default/{date}/500m/{zoom}"
    )
    path = directory / f"bands721-{date}.npy"
    if not path.exists():
        partial = path.with_suffix(".partial.npy")
        raster = np.lib.format.open_memmap(
            partial, mode="w+", dtype=np.uint8, shape=(3, rows * 512, columns * 512)
        )

        def tile(index: tuple[int, int]) -> tuple[int, int, np.ndarray]:
            row, col = index
            raw = download(f"{endpoint}/{row}/{col}.jpeg")
            return (
                row,
                col,
                np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).transpose(
                    2, 0, 1
                ),
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            for row, col, rgb in pool.map(tile, product(range(rows), range(columns))):
                raster[:, row * 512 : (row + 1) * 512, col * 512 : (col + 1) * 512] = (
                    rgb
                )
        if raster[:, ::16, ::16].std() < 5:
            raise ValueError("Unexpected reflectance image contrast")
        raster.flush()
        del raster
        partial.replace(path)
    if np.load(path, mmap_mode="r").shape != (3, rows * 512, columns * 512):
        raise ValueError("Use a separate directory for each tile zoom")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    print(f"{date} ready", flush=True)
    return {
        "date": date,
        "file": path.name,
        "sha256": digest,
        "tile_endpoint": endpoint,
    }


def load_layers(imagery):
    ndvi = imagery / "ndvi-2021-z5"
    reflectance = imagery / "reflectance-2021-z5"
    ndvi_index = json.loads((ndvi / "sources.json").read_text())
    reflectance_index = json.loads((reflectance / "sources.json").read_text())
    seasonal = [
        np.load(ndvi / item["file"], mmap_mode="r") for item in ndvi_index["months"]
    ]
    color = [
        band
        for item in reflectance_index["scenes"]
        for band in np.load(reflectance / item["file"], mmap_mode="r")
    ]
    return seasonal, color, ndvi_index["missing"], ndvi_index["scale"]


def sample_sensors(coords, layers):
    seasonal, color, missing, scale = layers
    height, width = seasonal[0].shape
    lon, lat = coords.numpy().T.astype(np.float64, copy=False)
    row = ((90 - lat) * height / 180).astype(np.int64).clip(0, height - 1)
    col = ((lon + 180) * width / 360).astype(np.int64) % width
    ndvi = np.stack([layer[row, col] for layer in seasonal], axis=1)
    valid = ndvi != missing
    color_samples = np.stack([layer[row, col] for layer in color], axis=1)
    return np.column_stack(
        (
            np.where(valid, ndvi * np.float32(scale), 0),
            valid,
            color_samples / np.float32(255),
        )
    ).astype(np.float32, copy=False)


def fit_projection(samples, dimensions):
    mean = samples.mean(0)
    std = samples.std(0).clip(0.08)
    z = (samples - mean) / std
    _, basis = np.linalg.eigh(z.T @ z / len(z))
    projection = basis[:, -dimensions:][:, ::-1].copy()
    latent = z @ projection
    lower, upper = np.quantile(latent, (0.001, 0.999), axis=0).astype(np.float32)
    scale = ((upper - lower) / 255).clip(1e-6)
    return mean, std, projection, lower, scale


def fit_classifier(train_x, train_y, val_x, val_y, options):
    torch.manual_seed(options.seed)
    model = decoder(train_x.shape[1], options.width, options.depth).to(options.device)
    train_x, train_y, val_x, val_y = (
        tensor.to(options.device) for tensor in (train_x, train_y, val_x, val_y)
    )
    rng = torch.Generator(device=options.device).manual_seed(options.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, options.steps, eta_min=0.0003
    )
    for step in range(1, options.steps + 1):
        indices = torch.randint(
            len(train_y), (2048,), device=options.device, generator=rng
        )
        loss = F.cross_entropy(model(train_x[indices]), train_y[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.inference_mode():
        good = sum(
            (model(x).argmax(1) == y).sum()
            for x, y in zip(val_x.split(8192), val_y.split(8192), strict=True)
        )
    return model.cpu(), int(good) / len(val_y)


def encoded(values, transform):
    mean, deviation, basis, lower, scale, maximum = (
        transform[key] for key in ("mean", "std", "basis", "lower", "scale", "maximum")
    )
    latent = ((values - mean) / deviation) @ basis
    code = np.rint((latent - lower) / scale).clip(0, maximum).astype(np.uint8)
    return code


def write_table(path, layers, projection):
    seasonal, colors, missing, scale = layers
    height, width = seasonal[0].shape
    with path.open("wb") as stream:
        for start in range(0, height, 16):
            rows = slice(start, min(start + 16, height))
            ndvi = np.column_stack([layer[rows].ravel() for layer in seasonal])
            valid = ndvi != missing
            color = np.column_stack([layer[rows].ravel() for layer in colors])
            sensors = np.column_stack(
                (
                    np.where(valid, ndvi * np.float32(scale), 0),
                    valid,
                    color / np.float32(255),
                )
            )
            encoded(sensors, projection).tofile(stream)
    size = path.stat().st_size
    if size != height * width * len(projection["scale"]):
        raise ValueError("The external MODIS lookup has an unexpected length")
    return height, width, size


class Neighborhood(nn.Module):
    def __init__(self, height, width, lower, scale, multiscale=False):
        super().__init__()
        self.height = height
        self.width = width
        self.multiscale = multiscale
        self.geometry = FourierFeatures(6)
        dx, dy = torch.meshgrid(torch.arange(-1, 2), torch.arange(-1, 2), indexing="xy")
        for name, value in (
            ("dx", dx.ravel()),
            ("dy", dy.ravel()),
            ("lower", torch.from_numpy(lower)),
            ("scale", torch.from_numpy(scale)),
        ):
            self.register_buffer(name, value)

    def pixels(self, table, row, col, stride):
        cols = (col[:, None] + stride * self.dx) % self.width
        rows = (row[:, None] + stride * self.dy).clamp(0, self.height - 1)
        return table[rows * self.width + cols].float() * self.scale + self.lower

    @staticmethod
    def moments(pixels):
        mean = pixels.mean(1)
        spread = ((pixels - mean[:, None]).square().mean(1) + 1e-8).sqrt()
        return mean, spread

    def forward(self, coords, table):
        lon, lat = coords.double().unbind(1)
        x = (lon + 180) * self.width / 360
        y = (90 - lat) * self.height / 180
        col = x.floor().long()
        row = y.floor().long().clamp(0, self.height - 1)
        pixels = self.pixels(table, row, col, 1)
        fx = (x - col - 0.5).float()[:, None]
        fy = (y - row - 0.5).float()[:, None]
        wx = (1 - (fx - self.dx).abs()).clamp_min(0)
        wy = (1 - (fy - self.dy).abs()).clamp_min(0)
        bilinear = (pixels * (wx * wy)[:, :, None]).sum(1)
        parts = [
            self.geometry(coords),
            pixels[:, 4],
            bilinear,
            *self.moments(pixels),
            fx,
            fy,
        ]
        if self.multiscale:
            for stride in (3, 9):
                parts.extend(self.moments(self.pixels(table, row, col, stride)))
        return torch.cat(parts, dim=1)


class Readout(nn.Module):
    def __init__(self, features, classifier):
        super().__init__()
        self.features = features
        self.classifier = classifier

    def forward(self, coords, pixel_table):
        return self.classifier(self.features(coords, pixel_table))


def export_neighborhood(readout, folder, source, tensor, dimensions):
    model = folder / "model.onnx"
    # Both example coordinates are in the first two raster rows.
    sample = torch.tensor([[-180.0, 90.0], [0.0, 90.0]])
    batch = torch.export.Dim("batch", min=1)
    example_table = torch.zeros(
        (min(10, readout.features.height) * readout.features.width, dimensions),
        dtype=torch.uint8,
    )
    program = torch.onnx.export(
        readout,
        (sample, example_table),
        input_names=["coords", "pixel_table"],
        output_names=["logits"],
        dynamic_shapes=({0: batch}, {0: torch.export.Dim("cells")}),
        dynamo=True,
        external_data=False,
        opset_version=20,
        optimize=False,
    )
    program.save(model, external_data=False)
    graph = onnx.load(model, load_external_data=False)
    parameter = next(p for p in graph.graph.input if p.name == "pixel_table")
    graph.graph.input.remove(parameter)
    stored = graph.graph.initializer.add()
    stored.CopyFrom(tensor)
    stored.name = "pixel_table"
    weights = folder / "model.onnx.data"
    shutil.copyfile(source / weights.name, weights)
    onnx.save(graph, model)
    onnx.checker.check_model(str(model))
    return model


def blend_regional(
    paths: list[Path], weights: np.ndarray, rule: str, path: Path
) -> None:
    nodes, tensors, values, terms = [], [], [], []
    versions = None
    for i, (source, weight) in enumerate(zip(paths, weights, strict=True)):
        original = onnx.load(source)
        imports = {entry.domain: entry.version for entry in original.opset_import}
        if versions is not None and imports != versions:
            raise ValueError("Blend sources must use the same ONNX operator versions")
        versions = imports
        prefix = f"member{i}_"
        member = compose.add_prefix(original, prefix).graph
        for node in member.node:
            for j, name in enumerate(node.input):
                if name == prefix + "coords":
                    node.input[j] = "coords"
        nodes.extend(member.node)
        tensors.extend(member.initializer)
        values.extend(member.value_info)
        logits = prefix + "logits"
        blend_prefix = f"blend_{i}_"
        if rule == "probabilities":
            nodes.append(
                helper.make_node("Softmax", [logits], [blend_prefix + "prob"], axis=1)
            )
            logits = blend_prefix + "prob"
        weight_name = blend_prefix + "weight"
        tensors.append(numpy_helper.from_array(np.float32(weight), weight_name))
        terms.append(blend_prefix + "term")
        nodes.append(helper.make_node("Mul", [logits, weight_name], [terms[-1]]))
    if rule == "probabilities":
        tensors.append(numpy_helper.from_array(np.float32(1e-30), "floor"))
        nodes.extend(
            [
                helper.make_node("Sum", terms, ["mean_prob"]),
                helper.make_node("Max", ["mean_prob", "floor"], ["positive_prob"]),
                helper.make_node("Log", ["positive_prob"], ["logits"]),
            ]
        )
    else:
        nodes.append(helper.make_node("Sum", terms, ["logits"]))
    graph = helper.make_graph(
        nodes,
        "coordinate_ensemble",
        list(original.graph.input),
        list(original.graph.output),
        tensors,
        value_info=values,
    )
    result = helper.make_model(
        graph, opset_imports=list(original.opset_import), ir_version=original.ir_version
    )
    onnx.save(result, path)
    onnx.checker.check_model(str(path))


WEIGHTS_FILE = "model.onnx.data"


def blend_neighborhood(latent, regional, weight, destination):
    model = onnx.load(latent, load_external_data=False)
    extra = onnx.load(regional, load_external_data=False)
    if extra.opset_import != model.opset_import:
        raise ValueError("The members must have matching ONNX operator versions")
    if model.graph.node[-1].output[0] != "logits":
        raise ValueError("The latent model must end with a logits node")
    model.graph.node[-1].output[0] = "latent_logits"
    graph = compose.add_prefix(extra, "regional_").graph
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == "regional_coords":
                node.input[index] = "coords"
    model.graph.node.extend(graph.node)
    model.graph.initializer.extend(graph.initializer)
    model.graph.value_info.extend(graph.value_info)
    for name, value in (
        ("latent_weight", 1 - weight),
        ("regional_weight", weight),
        ("blend_floor", 1e-30),
    ):
        model.graph.initializer.append(numpy_helper.from_array(np.float32(value), name))
    model.graph.node.extend(
        [
            helper.make_node("Softmax", ["latent_logits"], ["latent_prob"], axis=1),
            helper.make_node("Softmax", ["regional_logits"], ["regional_prob"], axis=1),
            helper.make_node("Mul", ["latent_prob", "latent_weight"], ["latent_term"]),
            helper.make_node(
                "Mul", ["regional_prob", "regional_weight"], ["regional_term"]
            ),
            helper.make_node("Add", ["latent_term", "regional_term"], ["blend_prob"]),
            helper.make_node("Max", ["blend_prob", "blend_floor"], ["blend_positive"]),
            helper.make_node("Log", ["blend_positive"], ["logits"]),
        ]
    )
    original_weights = latent.with_name(WEIGHTS_FILE)
    weights = destination.with_name(WEIGHTS_FILE)
    if (
        not weights.exists()
        or weights.stat().st_nlink > 1
        or weights.stat().st_size != original_weights.stat().st_size
    ):
        temporary = weights.with_suffix(".partial")
        shutil.copyfile(original_weights, temporary)
        temporary.replace(weights)
    onnx.save(model, destination)
    onnx.checker.check_model(str(destination))


def retile(source, destination, height, width, side=16):
    model = onnx.load(source / "model.onnx", load_external_data=False)
    graph = model.graph
    table = next(x for x in graph.initializer if x.name == "pixel_table")
    cells, channels = table.dims
    if height * width != cells or height % side or width % side:
        raise ValueError("The tile size must divide the input raster dimensions")
    data = "model.onnx.data"
    external = {item.key: item.value for item in table.external_data}
    if external["location"] != data or int(external["offset"]) != 0:
        raise ValueError("Expected a single, contiguous external lookup")
    if (source / data).stat().st_size != cells * channels:
        raise ValueError("Unexpected MODIS table length")
    raster = np.memmap(source / data, "u1", "r", shape=(height, width, channels))
    packed = np.memmap(destination / data, "u1", "w+", shape=(channels, cells))
    for row in range(0, height, side):
        tile_row = raster[row : row + side].reshape(side, width // side, side, channels)
        packed[:, row * width : (row + side) * width] = tile_row.transpose(
            3, 1, 0, 2
        ).reshape(channels, -1)
    packed.flush()
    del packed
    table.dims[:] = [channels, cells]

    def scalar(name, value):
        graph.initializer.append(
            numpy_helper.from_array(np.array(value, "int64"), name)
        )
        return name

    row_width = scalar("tiled_row_width", width)
    tile_side = scalar("tiled_side", side)
    stripe = scalar("tiled_stripe", side * width)
    tile_area = scalar("tiled_area", side * side)
    last_axis = scalar("tiled_last_axis", [-1])
    aliases = {
        node.output[0]
        for node in graph.node
        if node.op_type == "Transpose"
        and list(node.input) == [table.name]
        and list(node.attribute[0].ints) == [0, 1]
    }
    nodes = []
    replaced = 0
    for node in graph.node:
        if node.output[0] in aliases:
            continue
        if node.op_type != "GatherND" or node.input[0] not in aliases:
            nodes.append(node)
            continue
        name = f"tiled_{replaced}_"

        def append(op, args, suffix, prefix=name, **attrs):
            output = prefix + suffix
            nodes.append(helper.make_node(op, args, [output], **attrs))
            return output

        linear = append("Squeeze", [node.input[1], last_axis], "linear")
        # Inside a 16-row stripe the raster stores rows, the tiled array stores tiles.
        stripe_id = append("Div", [linear, stripe], "stripe_id")
        stripe_start = append("Mul", [stripe_id, stripe], "stripe_start")
        col = append("Mod", [linear, row_width], "col")
        tile_col = append("Div", [col, tile_side], "tile_col")
        tile_start = append("Mul", [tile_col, tile_area], "tile_start")
        row = append("Div", [linear, row_width], "row")
        dy = append("Mod", [row, tile_side], "dy")
        dx = append("Mod", [col, tile_side], "dx")
        tile_row = append("Mul", [dy, tile_side], "tile_row")
        position = append("Add", [tile_row, dx], "position")
        tile = append("Add", [stripe_start, tile_start], "tile")
        index = append("Add", [tile, position], "index")
        fetched = append("Gather", [table.name, index], "fetched", axis=1)
        nodes.append(
            helper.make_node("Transpose", [fetched], node.output, perm=[1, 2, 0])
        )
        replaced += 1
    if not aliases or replaced != len(aliases):
        raise ValueError("Expected one indexed lookup per MODIS neighborhood")
    del graph.node[:]
    graph.node.extend(nodes)
    output = destination / "model.onnx"
    onnx.save(model, output)
    onnx.checker.check_model(str(output))


def prepare_imagery(root):
    ndvi = root / "ndvi-2021-z5"
    reflectance = root / "reflectance-2021-z5"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "imagery.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if not (ndvi / "sources.json").exists():
            fetch_ndvi(ndvi)
        if not (reflectance / "sources.json").exists():
            reflectance.mkdir(parents=True, exist_ok=True)
            scenes = [
                fetch_date(reflectance, date, 5)
                for date in ("2021-01-17", "2021-07-12")
            ]
            manifest = {
                "layer": REFLECTANCE_LAYER,
                "bands": [7, 2, 1],
                "scenes": scenes,
            }
            temp = reflectance / "sources.tmp"
            temp.write_text(json.dumps(manifest, indent=2))
            temp.replace(reflectance / "sources.json")
    return ndvi, reflectance


def train_regional(
    settings, sensor_context, ema, grid, split, imagery, options, folder
):
    device = torch.device(options.device)
    torch.manual_seed(0)
    model = settings.build().to(device)
    teacher = SeasonalTeacher(*imagery, sensor_context=sensor_context).to(device)
    off_grid = satellite_points(
        teacher, split.block_ids, 512, 0, options.transfer_draws
    )
    coords, targets = (
        grid.coords[split.train].to(device),
        grid.targets[split.train].to(device),
    )
    optimizer = torch.optim.Adam(
        [*model.parameters(), *teacher.parameters()],
        lr=0.001,
        fused=device.type == "cuda",
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, options.regional_steps, eta_min=0.00005
    )
    average = (
        AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999)) if ema else None
    )
    for step in range(1, options.regional_steps + 1):
        ids = torch.randint(len(targets), (8192,), device=device)
        points, labels = coords[ids], targets[ids]
        optimizer.zero_grad(set_to_none=True)
        logits, teacher_logits = model(points), teacher(points)
        extra = off_grid[torch.randint(len(off_grid), (4096,), device=device)]
        with torch.no_grad():
            extra_logits = teacher(extra)
        transfer = 0.5 * soft_loss(logits, teacher_logits) + 0.5 * soft_loss(
            model(extra), extra_logits
        )
        loss = (
            0.3 * F.cross_entropy(logits, labels, reduction="none").mean()
            + 0.7 * transfer
            + F.cross_entropy(teacher_logits, labels)
        )
        loss.backward()
        optimizer.step()
        if average is not None:
            average.update_parameters(model)
        schedule.step()
        if step == 1 or step % 2000 == 0:
            print(
                f"{folder.name} step {step}/{options.regional_steps}: loss {loss.item():.4f}",
                flush=True,
            )
    export_onnx(model if average is None else average.module, folder, False)
    return folder / "model.onnx"


def train_neighborhood(options, grid, split, work):
    # Fit the imagery projection on training rows in the original seeded order.
    order = torch.randperm(len(split.train), generator=torch.Generator().manual_seed(0))
    train = split.train[order]
    layers = load_layers(options.imagery)
    samples = sample_sensors(grid.coords[train], layers)
    projection = dict(
        zip(
            ("mean", "std", "basis", "lower", "scale"),
            fit_projection(samples, 8),
            strict=True,
        )
    )
    del samples
    projection["maximum"] = np.uint8(255)
    source = work / "lookup"
    source.mkdir()
    path = source / WEIGHTS_FILE
    height, width, size = write_table(path, layers, projection)
    table = torch.from_file(str(path), size=size, dtype=torch.uint8).reshape(-1, 8)
    features = Neighborhood(
        height, width, projection["lower"], projection["scale"], multiscale=True
    )

    def extract(rows):
        result = None
        for start in range(0, len(rows), 16384):
            block = features(grid.coords[rows[start : start + 16384]], table)
            if result is None:
                result = torch.empty((len(rows), block.shape[1]))
            result[start : start + len(block)] = block
        return result

    classifier, accuracy = fit_classifier(
        extract(train),
        grid.targets[train],
        extract(split.heldout),
        grid.targets[split.heldout],
        SimpleNamespace(
            seed=0,
            width=256,
            depth=3,
            steps=options.decoder_steps,
            device=options.device,
        ),
    )
    print(f"MODIS decoder holdout: {accuracy:.4%}", flush=True)
    folder = work / "neighborhood"
    folder.mkdir()
    tensor = onnx.TensorProto(
        name="pixel_table",
        data_type=onnx.TensorProto.UINT8,
        dims=[height * width, 8],
        data_location=onnx.TensorProto.EXTERNAL,
    )
    for key, value in [
        ("location", WEIGHTS_FILE),
        ("offset", "0"),
        ("length", str(size)),
    ]:
        tensor.external_data.add(key=key, value=value)
    model = Readout(features, classifier).eval()
    path = export_neighborhood(model, folder, source, tensor, 8)
    session = load_session(path, torch.device("cpu"), options.threads)
    sample = grid.coords[split.heldout][::997]
    with torch.inference_mode():
        expected = model(sample, table).numpy()
    np.testing.assert_allclose(
        session.run(None, {"coords": sample.numpy()})[0], expected, rtol=3e-5, atol=2e-4
    )
    return path, height, width


def package_and_score(folder, original, grid, split, test, threads):
    holdout = grid.coords[split.heldout]
    edges = torch.tensor(
        [[-180.0, -90.0], [-180.0, 90.0], [180.0, -90.0], [180.0, 90.0], [0.0, 0.0]]
    )
    cpu = torch.device("cpu")
    source = load_session(original, cpu, threads)
    final = load_session(folder / "model.onnx", cpu, threads)
    for block in torch.cat((holdout, edges)).split(8192):
        feed = {"coords": block.numpy()}
        np.testing.assert_array_equal(
            source.run(None, feed)[0], final.run(None, feed)[0]
        )
    del source
    metrics = {}
    for key, coords, targets in [
        ("acc_heldout", holdout, grid.targets[split.heldout]),
        ("acc_public_test", test.coords, test.targets),
    ]:
        metrics["final/" + key] = (
            (predict(final, coords, 8192) == targets).double().mean().item()
        )
    temp = folder / "submission.partial"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in ("model.onnx", WEIGHTS_FILE):
            archive.write(folder / name, name)
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Submission archive failed its CRC check")
    temp.replace(folder / "submission.zip")
    metrics["final/size_mb"] = (folder / "submission.zip").stat().st_size / 1e6
    (folder / "scores.json").write_text(
        json.dumps(
            {
                "metrics": metrics,
                "evaluation_provider": "CPUExecutionProvider",
                "heldout_points": len(holdout),
                "public_test_points": len(test),
                "verified_identical_output_rows": len(holdout) + len(edges),
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(metrics), flush=True)


def main(argv=None):
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--imagery",
        type=Path,
        default=Path("data/modis"),
        help="Cache for the 2021 zoom-5 NDVI and reflectance mosaics",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/best_accuracy"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--regional-steps", type=int, default=42000)
    parser.add_argument("--decoder-steps", type=int, default=16000)
    parser.add_argument("--transfer-draws", type=int, default=32000000)
    options = parser.parse_args(argv)
    if (
        min(
            options.threads,
            options.regional_steps,
            options.decoder_steps,
            options.transfer_draws,
        )
        < 1
    ):
        parser.error("Training budgets and thread count must be positive")
    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for CPU training.")
    torch.set_num_threads(options.threads)
    options.output.mkdir(parents=True, exist_ok=True)
    if any(options.output.iterdir()):
        parser.error("Choose an empty output directory")
    grid = load_worldcover(options.data, "train")
    split = split_grid(grid.coords, holdout=True, nside=512, fraction=0.1, seed=2026)
    config = {
        "seed": 0,
        "split_seed": 2026,
        "block_nside": 512,
        "holdout_fraction": 0.1,
        "decoder_steps": options.decoder_steps,
        "regional_steps": options.regional_steps,
        "transfer_draws": options.transfer_draws,
        "device": options.device,
        "data": str(options.data.resolve()),
        "imagery": str(options.imagery.resolve()),
        "member_order": [
            "modis-neighborhood",
            "hybrid-capacity",
            "hybrid-context",
            "hybrid-finer",
            "regional-vm",
        ],
        "probability_weights": [0.8, 0.05625, 0.05625, 0.0375, 0.05],
    }
    (options.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    imagery = prepare_imagery(options.imagery)
    members = [
        (
            HybridConfig(width=192, depth=2, features=8, table_size=262147, bands=6),
            False,
            False,
        ),
        (
            HybridConfig(width=192, depth=2, features=4, table_size=131071, bands=6),
            True,
            False,
        ),
        (
            HybridConfig(
                width=192,
                depth=2,
                features=8,
                table_size=262147,
                max_resolution=1024,
                bands=6,
            ),
            False,
            False,
        ),
        (PlanetaryVMConfig(levels=3, max_resolution=64, features=8), False, True),
    ]
    with TemporaryDirectory(dir=options.output) as scratch:
        work = Path(scratch)
        regional_paths = []
        for i, (settings, context, ema) in enumerate(members):
            folder = work / f"regional-{i + 1}"
            folder.mkdir()
            regional_paths.append(
                train_regional(
                    settings, context, ema, grid, split, imagery, options, folder
                )
            )
        regional = work / "regional.onnx"
        blend_regional(
            regional_paths,
            np.array([0.28125, 0.28125, 0.1875, 0.25]),
            "probabilities",
            regional,
        )
        neighborhood, height, width = train_neighborhood(options, grid, split, work)
        untiled = work / "untiled"
        untiled.mkdir()
        original = untiled / "model.onnx"
        blend_neighborhood(neighborhood, regional, 0.2, original)
        retile(untiled, options.output, height, width)
        package_and_score(
            options.output,
            original,
            grid,
            split,
            load_worldcover(options.data, "test"),
            options.threads,
        )


if __name__ == "__main__":
    main()
