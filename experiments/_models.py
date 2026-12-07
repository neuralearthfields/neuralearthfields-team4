import math

import torch
import torch.nn.functional as F
from torch import nn

from ._data import NUM_CLASSES


class Wrap(nn.Module):
    out_features = 4

    def forward(self, coords):
        # [lon, lat] in degrees -> [cos(lon), sin(lon), cos(lat), sin(lat)]
        radians = coords * (torch.pi / 180)
        return torch.stack((radians.cos(), radians.sin()), dim=-1).flatten(1)


def spherical_components(coords):
    """Return longitude in radians, cos(latitude), and sin(latitude)."""
    radians_per_degree = torch.pi / 180
    longitude = coords[:, :1]
    # Give both representations of the antimeridian identical features.
    longitude = torch.where(longitude == 180, longitude - 360, longitude)
    latitude = coords[:, 1:2]
    z = (latitude * radians_per_degree).sin()
    # Evaluate cos(latitude) via angular distance from the nearest pole.
    radius = ((90 - latitude.abs()) * radians_per_degree).sin()
    return longitude * radians_per_degree, radius, z


class SphericalHarmonics(nn.Module):
    """Real spherical harmonics from degree 0 through max_degree."""

    def __init__(self, max_degree):
        super().__init__()
        if not isinstance(max_degree, int) or max_degree < 0:
            raise ValueError("sh_max_degree must be a nonnegative integer")
        self.max_degree = max_degree
        self.out_features = (max_degree + 1) ** 2

        orders = torch.arange(-max_degree, max_degree + 1)
        self.register_buffer("orders", orders, persistent=False)

        # Diagonal normalization for |m| = l, omitting the Condon–Shortley phase.
        diagonal = [1 / math.sqrt(4 * math.pi)]
        for order in range(1, max_degree + 1):
            diagonal.append(diagonal[-1] * math.sqrt((2 * order + 1) / (2 * order)))
        scales = torch.tensor(diagonal)[orders.abs()]
        scales[orders != 0] *= math.sqrt(2)  # real basis normalization
        self.register_buffer("diagonal_scales", scales, persistent=False)

        # Coefficients for the normalized associated Legendre recurrence.
        a = torch.zeros(max_degree + 1, 2 * max_degree + 1)
        b = torch.zeros_like(a)
        for degree in range(1, max_degree + 1):
            order_squared = torch.arange(1 - degree, degree).square()
            denominator = degree**2 - order_squared
            a[degree, : 2 * degree - 1] = ((4 * degree**2 - 1) / denominator).sqrt()
            if degree > 1:
                ratio = ((degree - 1) ** 2 - order_squared[1:-1]) / denominator[1:-1]
                b[degree, : 2 * degree - 3] = (
                    (2 * degree + 1) / (2 * degree - 3) * ratio
                ).sqrt()
        self.register_buffer("a", a, persistent=False)
        self.register_buffer("b", b, persistent=False)

    def extra_repr(self):
        return f"max_degree={self.max_degree}"

    def forward(self, coords):
        return self.encode(*spherical_components(coords))

    def encode(self, longitude, radius, z):
        orders = self.orders.abs()
        angles = longitude * orders
        azimuth = torch.where(self.orders < 0, angles.sin(), angles.cos())
        diagonal = self.diagonal_scales * radius.pow(orders) * azimuth

        center = self.max_degree
        bands = [diagonal[:, center : center + 1]]
        for degree in range(1, center + 1):
            band = self.a[degree, : 2 * degree - 1] * z * bands[-1]
            if degree > 1:
                previous = self.b[degree, : 2 * degree - 3] * bands[-2]
                band = band - F.pad(previous, (1, 1))
            left, right = center - degree, center + degree
            negative = diagonal[:, left : left + 1]
            positive = diagonal[:, right : right + 1]
            bands.append(torch.cat((negative, band, positive), dim=1))
        return torch.cat(bands, dim=1)


class MultiscaleEncoder(nn.Module):
    """Spherical harmonics plus random Fourier features at several length scales."""

    def __init__(self, max_degree, scales_km, pairs_per_scale, seed):
        super().__init__()
        self.scales_km = tuple(float(scale) for scale in scales_km)
        if not self.scales_km or any(
            not math.isfinite(scale) or scale <= 0 for scale in self.scales_km
        ):
            raise ValueError("fourier_scales_km must contain positive finite distances")
        if not isinstance(pairs_per_scale, int) or pairs_per_scale < 1:
            raise ValueError("fourier_pairs_per_scale must be a positive integer")
        self.pairs_per_scale = pairs_per_scale
        self.harmonics = SphericalHarmonics(max_degree)

        # For a displacement of one length scale, the phase has a 1-radian RMS change.
        bandwidth = 6371.0 / torch.tensor(self.scales_km)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # Reuse directions across bands so changing the scales preserves the other bands.
        directions = torch.randn(pairs_per_scale, 3, generator=generator).T
        frequencies = (directions[:, None, :] * bandwidth[None, :, None]).flatten(1)
        self.register_buffer("frequencies", frequencies)
        self.out_features = self.harmonics.out_features + 2 * frequencies.shape[1]

    def extra_repr(self):
        return f"scales_km={self.scales_km}, pairs_per_scale={self.pairs_per_scale}"

    def forward(self, coords):
        longitude, radius, z = spherical_components(coords)
        xyz = torch.cat((radius * longitude.cos(), radius * longitude.sin(), z), dim=1)
        # Explicit 3-term sum keeps full FP32 precision even when MLP matmuls use TF32.
        phase = (xyz.unsqueeze(-1) * self.frequencies).sum(dim=1)
        fourier = torch.cat((phase.sin(), phase.cos()), dim=1) / math.sqrt(2 * math.pi)
        return torch.cat((self.harmonics.encode(longitude, radius, z), fourier), dim=1)


def mlp(encoder, widths):
    layers = [encoder]
    in_features = encoder.out_features
    for width in widths:
        layers.extend((nn.Linear(in_features, width), nn.ReLU()))
        in_features = width
    layers.append(nn.Linear(in_features, NUM_CLASSES))
    return nn.Sequential(*layers)
