import numpy as np
import torch
from torch import nn

from ._data import NUM_CLASSES

RESOLUTIONS = (8, 16, 32, 64, 128, 256, 512, 1024)
SLOTS = 1_048_573
CHANNELS = 8
PAGE_KEYS = 128
GROUP_KEYS = 8


class HashClassifier(nn.Module):
    def __init__(self, rows=None, decoder=None):
        super().__init__()
        self.rows = DenseRows() if rows is None else rows
        self.decoder = (
            nn.Sequential(
                nn.Linear(len(RESOLUTIONS) * CHANNELS, 96),
                nn.ReLU(),
                nn.Linear(96, 96),
                nn.ReLU(),
                nn.Linear(96, NUM_CLASSES),
            )
            if decoder is None
            else decoder
        )
        self.register_buffer("resolution", torch.tensor(RESOLUTIONS), persistent=False)
        self.register_buffer(
            "offset",
            torch.arange(len(RESOLUTIONS), dtype=torch.int64) * SLOTS,
            persistent=False,
        )
        corners = torch.arange(8)[:, None] // torch.tensor([1, 2, 4]) % 2
        self.register_buffer("corners", corners, persistent=False)

    def stencil(self, coords):
        longitude, latitude = coords.unbind(dim=1)
        longitude = torch.where(longitude == 180, longitude - 360, longitude)
        lon = longitude * (torch.pi / 180)
        lat = latitude * (torch.pi / 180)
        radius = torch.where(latitude.abs() == 90, 0.0, lat.cos())
        xyz = torch.stack((radius * lon.cos(), radius * lon.sin(), lat.sin()), dim=1)
        grid = ((xyz[:, None, :] + 1) * 0.5) * self.resolution[None, :, None]
        base = grid.floor()
        x, y, z = (base.to(torch.int64).unsqueeze(2) + self.corners).unbind(dim=-1)
        keys = (x + 2654435761 * y + 805459861 * z) % SLOTS + self.offset[:, None]

        fraction = (grid - base).unsqueeze(2)
        axis = torch.where(self.corners.bool(), fraction, 1 - fraction)
        weights = axis[..., 0] * axis[..., 1] * axis[..., 2]
        return keys, weights

    @staticmethod
    def interpolate(rows, weights):
        return (rows * weights.unsqueeze(-1)).sum(dim=2).flatten(1)

    def forward(self, coords):
        keys, weights = self.stencil(coords)
        return self.decoder(self.interpolate(self.rows(keys), weights))


class DenseRows(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(len(RESOLUTIONS) * SLOTS, CHANNELS))
        nn.init.uniform_(self.weight, -1e-4, 1e-4)

    def forward(self, keys):
        return self.weight[keys]


class Int8Rows(nn.Module):
    def __init__(self, codes, scale):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)

    @classmethod
    @torch.no_grad()
    def quantize(cls, weight):
        levels = weight.view(len(RESOLUTIONS), SLOTS, CHANNELS)
        scale = levels.abs().amax(dim=1) / 127
        divisor = torch.where(scale == 0, 1.0, scale)
        codes = (levels / divisor[:, None]).round().clamp_(-127, 127).to(torch.int8)
        return cls(codes.flatten(0, 1), scale)

    def forward(self, keys):
        return self.codes[keys].float() * self.scale[:, None, :]


class PackedRows(Int8Rows):
    def __init__(self, rows):
        codes = rows.codes.cpu()
        occupied = codes.ne(0).any(dim=1).numpy()
        packed = torch.cat((codes.new_zeros(1, CHANNELS), codes[occupied]))
        super().__init__(packed, rows.scale.cpu())

        # A page prefix spans all preceding pages. A group prefix starts at
        # zero in each page and therefore fits in one byte.
        padding = -len(occupied) % PAGE_KEYS
        groups = np.pad(occupied, (0, padding)).reshape(
            -1, PAGE_KEYS // GROUP_KEYS, GROUP_KEYS
        )
        counts = groups.sum(axis=2)
        page_totals = counts.sum(axis=1, dtype=np.int32)
        page_prefix = page_totals.cumsum(dtype=np.int32) - page_totals
        group_prefix = (counts.cumsum(axis=1) - counts).astype(np.uint8)
        masks = np.packbits(groups, axis=2, bitorder="little").flatten()

        bits = np.arange(256)[:, None] >> np.arange(GROUP_KEYS) & 1
        # Encode presence and one-based rank together. Zero means absent.
        rank = (bits.cumsum(axis=1) * bits).astype(np.uint8)
        self.register_buffer("page_prefix", torch.from_numpy(page_prefix))
        self.register_buffer("group_prefix", torch.from_numpy(group_prefix.flatten()))
        self.register_buffer("masks", torch.from_numpy(masks))
        self.register_buffer("rank", torch.from_numpy(rank))

    def forward(self, keys):
        group = keys // GROUP_KEYS
        mask = self.masks[group].to(torch.int64)
        rank = self.rank.flatten()[mask * GROUP_KEYS + keys % GROUP_KEYS].to(
            torch.int32
        )
        index = self.page_prefix[keys // PAGE_KEYS] + self.group_prefix[group].to(
            torch.int32
        )
        index = torch.where(rank > 0, index + rank, 0)
        return self.codes[index.to(torch.int64)].float() * self.scale[:, None, :]
