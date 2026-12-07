"""Learn a continuous mixture of coordinate MLPs with overlapping sphere caps."""

import math
import subprocess
from time import monotonic

import torch
import torch.nn.functional as F
from torch import nn

from ._data import NUM_CLASSES, WorldCoverDataset
from .implicit_overfitter import quantize, scan, score_export


class ParallelLinear(nn.Module):
    def __init__(self, experts, inputs, outputs):
        super().__init__()
        bound = 1 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(experts, outputs, inputs))
        nn.init.uniform_(self.weight, -bound, bound)
        self.bias = nn.Parameter(torch.zeros(experts, outputs))

    def forward(self, features, experts=None):
        weight = self.weight if experts is None else self.weight[experts]
        bias = self.bias if experts is None else self.bias[experts]
        codes, scale = quantize(weight)
        weight = weight + (codes * scale - weight).detach()
        return torch.bmm(features, weight.transpose(1, 2)) + bias[:, None, :]


class PackedParallelLinear(nn.Module):
    def __init__(self, layer):
        super().__init__()
        codes, scale = quantize(layer.weight.detach())
        self.register_buffer("codes", codes.to(torch.int8))
        self.register_buffer("scale", scale)
        self.register_buffer("bias", layer.bias.detach().clone())

    def forward(self, features, experts=None):
        weight = self.codes.float() * self.scale
        return torch.bmm(features, weight.transpose(1, 2)) + self.bias[:, None, :]


def unit_sphere(coords):
    lon, lat = (coords * (math.pi / 180)).unbind(dim=-1)
    radius = lat.cos()
    return torch.stack((radius * lon.cos(), radius * lon.sin(), lat.sin()), dim=-1)


class RegionalField(nn.Module):
    def __init__(self, experts, bands, width, max_frequency):
        super().__init__()
        z = 1 - (2 * torch.arange(experts, dtype=torch.float32) + 1) / experts
        longitude = torch.arange(experts) * (math.pi * (3 - math.sqrt(5)))
        r = (1 - z.square()).sqrt()
        self.register_buffer(
            "centers", torch.stack((r * longitude.cos(), r * longitude.sin(), z), 1)
        )
        self.radius = 3.9 / math.sqrt(experts)
        self.support_cosine = math.cos(self.radius)
        scales = torch.linspace(0, max_frequency, bands).exp2()
        self.register_buffer("projection", torch.randn(3, bands) * scales)
        self.layers = nn.ModuleList(
            [
                ParallelLinear(experts, bands * 2 + 3, width),
                ParallelLinear(experts, width, width),
                ParallelLinear(experts, width, NUM_CLASSES),
            ]
        )

    def features(self, xyz, centers, experts=None):
        local = (xyz - centers[:, None, :]) / self.radius
        with torch.autocast(local.device.type, enabled=False):
            phase = local @ self.projection
        features = torch.cat((local, phase.sin(), phase.cos()), dim=-1)
        for layer in self.layers[:-1]:
            features = F.silu(layer(features, experts))
        return self.layers[-1](features, experts)

    def logits(self, coords):
        xyz = unit_sphere(coords)
        gates = (self.centers @ xyz.T - self.support_cosine).clamp_min(0).square()
        scores = self.features(xyz[None, :, :], self.centers)
        return (scores * gates[:, :, None]).sum(dim=0) / gates.sum(dim=0).clamp_min(
            1e-12
        )[:, None]

    def forward(self, coords):
        return self.logits(coords).softmax(dim=1)

    def pack(self):
        self.layers = nn.ModuleList(
            PackedParallelLinear(layer) for layer in self.layers
        )


@torch.no_grad()
def point_groups(model, xyz):
    indices = []
    for offset in range(0, len(xyz), 65_536):
        nearby = xyz[offset : offset + 65_536] @ model.centers.T > model.support_cosine
        point, expert = nearby.nonzero(as_tuple=True)
        indices.append(torch.stack((expert, point + offset)))
    experts, points = torch.cat(indices, dim=1)
    counts = experts.bincount(minlength=len(model.centers))
    offsets = counts.cumsum(0) - counts
    return points[experts.argsort()], counts, offsets


def run_regional(args):
    import json
    import time

    started = monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        **vars(args),
        "data": str(args.data.resolve()),
        "track": "overfitter",
        "split": "full grid",
        "code_revision": revision,
    }
    print(json.dumps(metadata, default=str), flush=True)
    (args.output / "config.json").write_text(
        json.dumps(metadata, default=str, indent=2)
    )

    train = WorldCoverDataset(args.data / "worldcover_train.parquet")
    if args.train_limit:
        train.coords = train.coords[: args.train_limit]
        train.targets = train.targets[: args.train_limit]
    coords = train.coords.to(device)
    labels = train.targets.to(device)
    xyz = unit_sphere(coords)
    model = RegionalField(
        args.experts, args.frequencies, args.width, args.max_frequency
    ).to(device)
    if args.resume:
        model.load_state_dict(
            torch.load(args.resume, map_location=device, weights_only=True)
        )
    points, counts, offsets = point_groups(model, xyz)
    live = (counts > 0).nonzero().flatten()
    with torch.no_grad():
        for layer in model.layers:
            layer.weight[counts == 0] = 0
    print(f"{len(live)} active experts, {len(points):,} point assignments", flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0, fused=device.type == "cuda"
    )
    group_size = min(16, len(live))
    local_batch_size = max(1, args.batch_size // group_size)
    # Keep evaluation memory bounded when all experts are evaluated concurrently.
    args.batch_size = min(args.batch_size, 512)
    best = len(labels) + 1
    for step in range(args.steps + 1):
        finished = step == args.steps or (
            args.fit_minutes and monotonic() - started >= 60 * args.fit_minutes
        )
        if step % args.scan_every == 0 or finished:
            errors, _ = scan(model, coords, labels, args.batch_size)
            print(
                f"Step {step:,}: E={errors:,}, elapsed={time.monotonic() - started:.0f}s",
                flush=True,
            )
            if errors < best:
                best = errors
                pending = args.output / "best.pt.tmp"
                torch.save(model.state_dict(), pending)
                pending.replace(args.output / "best.pt")
            if (
                not errors
                and not args.train_limit
                and score_export(model, args, revision, train, require_exact=True)
            ):
                return
        if finished:
            break
        experts = live[torch.randperm(len(live), device=device)[:group_size]]
        samples = torch.rand(group_size, local_batch_size, device=device)
        rows = points[offsets[experts, None] + (samples * counts[experts, None]).long()]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            logits = model.features(xyz[rows], model.centers[experts], experts)
            loss = F.cross_entropy(logits.flatten(0, 1), labels[rows].flatten())
        loss.backward()
        optimizer.step()

    if not args.train_limit:
        model.load_state_dict(
            torch.load(args.output / "best.pt", map_location=device, weights_only=True)
        )
        score_export(model, args, revision, train, require_exact=False)
