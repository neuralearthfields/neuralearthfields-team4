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
"""Train a single classifier on 3x3 neighborhoods of compressed MODIS imagery.

Compress seasonal vegetation and reflectance into six values per pixel. At each
coordinate, a single classifier combines geographic position with the center,
interpolation, mean and variation of a 3x3 image patch to predict land cover.
The --explain LON LAT option reports each group's contribution to one decision.

On the fixed 13 km holdout, six values and a center-pixel classifier reached
75.59%. Including the 3x3 neighborhood reached 76.10%. Reducing the decoder
from three hidden layers to two scored 75.93% with a 0.25 MB smaller archive.
The default keeps all three layers. Eight values per pixel raised the same
three-layer classifier to 76.26% and added 241 MB to the archive.

Run on a CUDA machine with Python 3.12 and curl.
    uv run experiments/simple_accuracy.py --output outputs/simple_accuracy
Use --imagery PATH to reuse downloaded imagery. For exact reference imagery
codes, add --reuse-projection experiments/simplification/modis6_projection.npz.
A fresh fit can quantize a few pixels differently across CPU architectures.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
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
    def __init__(self, height, width, lower, scale):
        super().__init__()
        self.height = height
        self.width = width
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
        return torch.cat(parts, dim=1)


class Readout(nn.Module):
    def __init__(self, features, classifier):
        super().__init__()
        self.features = features
        self.classifier = classifier

    def forward(self, coords, pixel_table):
        return self.classifier(self.features(coords, pixel_table))


@torch.inference_mode()
def explain_prediction(model, table, training_coords, lon_lat):
    """Split the predicted class's lead over the runner-up among six input groups."""
    coord = torch.tensor([lon_lat], dtype=torch.float32)
    observed = model.features(coord, table)[0]
    reference = model.features(training_coords[:4096], table).mean(0)
    channels = table.shape[1]
    geography = model.features.geometry(coord).shape[1]
    groups = {
        "geographic position": geography,
        "center pixel": channels,
        "interpolated imagery": channels,
        "neighborhood mean": channels,
        "neighborhood variation": channels,
        "position within pixel": 2,
    }
    count = len(groups)
    masks = torch.arange(2**count)[:, None].bitwise_and(2 ** torch.arange(count)) != 0
    active = masks.repeat_interleave(torch.tensor(list(groups.values())), dim=1)
    logits = model.classifier(torch.where(active, observed, reference))
    winner, runner_up = logits[-1].topk(2).indices.tolist()
    gaps = (logits[:, winner] - logits[:, runner_up]).double()
    contributions = {}
    for index, name in enumerate(groups):
        absent = torch.where(~masks[:, index])[0]
        # Exact group Shapley values average over all input-group orderings.
        weights = [
            1 / (count * math.comb(count - 1, n)) for n in masks[absent].sum(1).tolist()
        ]
        gains = gaps[absent + 2**index] - gaps[absent]
        contributions[name] = float(gains @ torch.tensor(weights, dtype=gains.dtype))
    if not math.isclose(
        float(gaps[0]) + sum(contributions.values()), float(gaps[-1]), abs_tol=1e-8
    ):
        raise ValueError("The group contributions did not reconstruct the logit margin")
    names = [name for name, _ in WORLDCOVER.values()]
    return {
        "longitude_latitude": list(lon_lat),
        "prediction": names[winner],
        "runner_up": names[runner_up],
        "reference": f"Mean features of {min(4096, len(training_coords))} training points in seed-0 shuffled order.",
        "reference_margin": float(gaps[0]),
        "group_contributions_to_margin": contributions,
        "prediction_margin": float(gaps[-1]),
    }


def export_neighborhood(readout, folder, tensor, dimensions):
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
    onnx.save(graph, model)
    onnx.checker.check_model(str(model))
    return model


WEIGHTS_FILE = "model.onnx.data"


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


def train_neighborhood(options, grid, split):
    # Fit the imagery projection on training rows in the original seeded order.
    order = torch.randperm(len(split.train), generator=torch.Generator().manual_seed(0))
    train = split.train[order]
    layers = load_layers(options.imagery)
    if options.reuse_projection:
        with np.load(options.reuse_projection) as saved:
            projection = dict(saved)
        if len(projection["scale"]) != options.dimensions:
            raise ValueError("The projection does not match --dimensions")
    else:
        samples = sample_sensors(grid.coords[train], layers)
        projection = dict(
            zip(
                ("mean", "std", "basis", "lower", "scale"),
                fit_projection(samples, options.dimensions),
                strict=True,
            )
        )
        del samples
        projection["maximum"] = np.uint8(255)
    np.savez(options.output / "projection.npz", **projection)
    path = options.output / WEIGHTS_FILE
    height, width, size = write_table(path, layers, projection)
    table = torch.from_file(str(path), size=size, dtype=torch.uint8).reshape(
        -1, options.dimensions
    )
    features = Neighborhood(height, width, projection["lower"], projection["scale"])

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
            depth=options.depth,
            steps=options.decoder_steps,
            device=options.device,
        ),
    )
    print(f"MODIS decoder holdout: {accuracy:.4%}", flush=True)
    folder = options.output
    tensor = onnx.TensorProto(
        name="pixel_table",
        data_type=onnx.TensorProto.UINT8,
        dims=[height * width, options.dimensions],
        data_location=onnx.TensorProto.EXTERNAL,
    )
    for key, value in [
        ("location", WEIGHTS_FILE),
        ("offset", "0"),
        ("length", str(size)),
    ]:
        tensor.external_data.add(key=key, value=value)
    model = Readout(features, classifier).eval()
    if options.explain:
        explanation = explain_prediction(
            model, table, grid.coords[train[:4096]], options.explain
        )
        (folder / "explanation.json").write_text(
            json.dumps(explanation, indent=2) + "\n"
        )
    path = export_neighborhood(model, folder, tensor, options.dimensions)
    session = load_session(path, torch.device("cpu"), options.threads)
    sample = grid.coords[split.heldout][::997]
    with torch.inference_mode():
        expected = model(sample, table).numpy()
    np.testing.assert_allclose(
        session.run(None, {"coords": sample.numpy()})[0], expected, rtol=3e-5, atol=2e-4
    )
    return accuracy


def package_and_score(folder, grid, split, test, threads, expected):
    holdout = grid.coords[split.heldout]
    final = load_session(folder / "model.onnx", torch.device("cpu"), threads)
    metrics = {}
    for key, coords, targets in [
        ("acc_heldout", holdout, grid.targets[split.heldout]),
        ("acc_public_test", test.coords, test.targets),
    ]:
        metrics["final/" + key] = (
            (predict(final, coords, 8192) == targets).double().mean().item()
        )
    if abs(metrics["final/acc_heldout"] - expected) > 0.0001:
        raise ValueError("ONNX holdout accuracy differs from the trained model")
    temp = folder / "submission.partial"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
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
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--imagery", type=Path, default=Path("data/modis"))
    parser.add_argument("--output", type=Path, default=Path("outputs/simple_accuracy"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dimensions", type=int, choices=(4, 6, 8), default=6)
    parser.add_argument(
        "--reuse-projection",
        type=Path,
        help="Use a fitted projection.npz to reproduce the same quantized imagery across machines.",
    )
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--decoder-steps", type=int, default=16000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--explain",
        type=float,
        nargs=2,
        metavar=("LON", "LAT"),
        help="Explain one prediction by decomposing its lead over the runner-up.",
    )
    options = parser.parse_args()
    if min(options.decoder_steps, options.threads) < 1:
        parser.error("Use positive steps and threads")
    if options.explain and not (
        -180 <= options.explain[0] <= 180 and -90 <= options.explain[1] <= 90
    ):
        parser.error("Use longitude in [-180, 180] and latitude in [-90, 90]")
    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for CPU training.")
    options.output.mkdir(parents=True, exist_ok=True)
    if any(options.output.iterdir()):
        parser.error("Choose an empty output directory")
    torch.set_num_threads(options.threads)
    grid = load_worldcover(options.data, "train")
    split = split_grid(grid.coords, holdout=True, nside=512, fraction=0.1, seed=2026)
    (options.output / "config.json").write_text(
        json.dumps(
            vars(options)
            | {
                "seed": 0,
                "split_seed": 2026,
                "block_nside": 512,
                "holdout_fraction": 0.1,
            },
            default=str,
            indent=2,
        )
        + "\n"
    )
    prepare_imagery(options.imagery)
    expected = train_neighborhood(options, grid, split)
    package_and_score(
        options.output,
        grid,
        split,
        load_worldcover(options.data, "test"),
        options.threads,
        expected,
    )


if __name__ == "__main__":
    main()
