from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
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
CLASS_CODES = np.array(list(WORLDCOVER), dtype=np.uint8)
NUM_CLASSES = len(CLASS_CODES)
DRIVE_IDS = {
    "worldcover_train.parquet": "1cJYy7f52VWs19yz3fgNGJWWvh5hzZgb_",
    "worldcover_test.parquet": "1IwcpjBHjRiXJq0ennAErxP5hMbNk8wT-",
}


class WorldCoverDataset(Dataset):
    """Longitude and latitude in degrees, with zero-based class indices."""

    def __init__(self, path):
        path = Path(path)
        if not path.exists():
            download(path)
        table = pq.read_table(path, columns=["worldcover", "geometry"])
        lon = pc.struct_field(table["geometry"], "x").to_numpy()
        lat = pc.struct_field(table["geometry"], "y").to_numpy()
        codes = table["worldcover"].to_numpy()
        self.coords = torch.from_numpy(np.column_stack((lon, lat)).astype(np.float32))
        self.targets = torch.from_numpy(np.searchsorted(CLASS_CODES, codes))
        if not len(self.targets) or not np.array_equal(
            CLASS_CODES.take(self.targets, mode="clip"), codes
        ):
            raise ValueError(f"{path} must contain points with valid WorldCover codes")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.coords[index], self.targets[index]


class PointBatches:
    """Gather whole batches from tensors stored together on CPU or CUDA."""

    def __init__(self, dataset, batch_size, storage_device, *, shuffle=False):
        self.coords = dataset.coords.to(storage_device)
        self.targets = dataset.targets.to(storage_device)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        indices = (
            torch.randperm(len(self.targets), device=self.targets.device)
            if self.shuffle
            else None
        )
        for start in range(0, len(self.targets), self.batch_size):
            batch = slice(start, start + self.batch_size)
            if indices is not None:
                batch = indices[batch]
            yield self.coords[batch], self.targets[batch]


def download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name}", flush=True)
    url = (
        "https://drive.usercontent.google.com/download"
        f"?id={DRIVE_IDS[path.name]}&export=download&confirm=t"
    )
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
        partial = Path(handle.name)
    try:
        urlretrieve(url, partial)
        with partial.open("rb") as handle:
            if handle.read(4) != b"PAR1":
                raise RuntimeError(f"{url} did not return a parquet file")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
