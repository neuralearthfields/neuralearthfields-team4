"""Learn a continuous mixture of coordinate MLPs with overlapping sphere caps."""

import json
import math
import subprocess
from time import monotonic

import torch
import torch.nn.functional as F
from torch import nn

from ._data import NUM_CLASSES, WorldCoverDataset
from .implicit_overfitter import CoordinateField, PackedWeight, quantize, score_export


class ParallelLinear(nn.Module):
    def __init__(self, experts, inputs, outputs, precision):
        super().__init__()
        bound = 1 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(experts, outputs, inputs))
        nn.init.uniform_(self.weight, -bound, bound)
        self.bias = nn.Parameter(torch.zeros(experts, outputs))
        self.precision = precision

    def forward(self, features, experts=None):
        weight = self.weight if experts is None else self.weight[experts]
        bias = self.bias if experts is None else self.bias[experts]
        codes, scale = quantize(weight, self.precision)
        weight = weight + (codes * scale - weight).detach()
        return torch.bmm(features, weight.transpose(1, 2)) + bias[:, None, :]


class PackedParallelLinear(PackedWeight):
    def forward(self, features, experts=None):
        return (
            torch.bmm(features, self.weight().transpose(1, 2)) + self.bias[:, None, :]
        )


def unit_sphere(coords):
    lon, lat = (coords * (math.pi / 180)).unbind(dim=-1)
    radius = lat.cos()
    return torch.stack((radius * lon.cos(), radius * lon.sin(), lat.sin()), dim=-1)


class RegionalField(nn.Module):
    def __init__(
        self, experts, bands, width, max_frequency, precision="int8", cap_factor=3.9
    ):
        super().__init__()
        z = 1 - (2 * torch.arange(experts, dtype=torch.float32) + 1) / experts
        longitude = torch.arange(experts) * (math.pi * (3 - math.sqrt(5)))
        r = (1 - z.square()).sqrt()
        self.register_buffer(
            "centers", torch.stack((r * longitude.cos(), r * longitude.sin(), z), 1)
        )
        self.radius = cap_factor / math.sqrt(experts)
        self.support_cosine = math.cos(self.radius)
        scales = torch.linspace(0, max_frequency, bands).exp2()
        self.register_buffer("projection", torch.randn(3, bands) * scales)
        self.layers = nn.ModuleList(
            [
                ParallelLinear(experts, bands * 2 + 3, width, precision),
                ParallelLinear(experts, width, width, precision),
                ParallelLinear(experts, width, NUM_CLASSES, precision),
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

    def joint_logits(self, xyz):
        gates = (xyz @ self.centers.T - self.support_cosine).clamp_min(0).square()
        rows, experts = gates.nonzero(as_tuple=True)
        local = self.features(xyz[rows, None, :], self.centers[experts], experts)[:, 0]
        weighted = local * gates[rows, experts, None]
        scores = xyz.new_zeros((len(xyz), NUM_CLASSES)).index_add(0, rows, weighted)
        return scores / gates.sum(dim=1).clamp_min(1e-12)[:, None]

    def forward(self, coords):
        return self.logits(coords).softmax(dim=1)

    def pack(self):
        self.layers = nn.ModuleList(
            PackedParallelLinear(layer) for layer in self.layers
        )


class ResidualField(nn.Module):
    def __init__(self, base, residual):
        super().__init__()
        self.base = base
        self.residual = residual

    def forward(self, coords):
        return (self.base.logits(coords) + self.residual.logits(coords)).softmax(dim=1)

    def pack(self):
        self.base.pack()
        self.residual.pack()


def load_base(checkpoint, precision, device):
    settings = json.loads(checkpoint.with_name("config.json").read_text())
    base = CoordinateField(
        settings["frequencies"],
        settings["width"],
        settings["depth"],
        settings["max_frequency"],
        settings["activation"],
        precision,
    )
    base.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return base.to(device).eval().requires_grad_(False)


@torch.no_grad()
def point_groups(model, xyz):
    indices = []
    for offset in range(0, len(xyz), 65_536):
        nearby = xyz[offset : offset + 65_536] @ model.centers.T > model.support_cosine
        if not nearby.any(dim=1).all():
            raise ValueError("The sphere caps leave some training points uncovered")
        point, expert = nearby.nonzero(as_tuple=True)
        indices.append(torch.stack((expert, point + offset)))
    experts, points = torch.cat(indices, dim=1)
    counts = experts.bincount(minlength=len(model.centers))
    offsets = counts.cumsum(0) - counts
    return points[experts.argsort()], counts, offsets


@torch.inference_mode()
def scan_regions(model, xyz, labels, points, ranges, batch_size, base_logits=None):
    scores = xyz.new_zeros((len(xyz), NUM_CLASSES))
    total_weight = xyz.new_zeros((len(xyz), 1)) if base_logits is not None else None
    for expert, (start, count) in enumerate(ranges):
        center = model.centers[expert : expert + 1]
        for rows in points[start : start + count].split(batch_size):
            if not len(rows):
                continue
            coords = xyz[rows]
            weight = (coords @ center.T - model.support_cosine).clamp_min(0).square()
            logits = model.features(
                coords[None, :, :], center, slice(expert, expert + 1)
            )[0]
            scores.index_add_(0, rows, weight * logits)
            if total_weight is not None:
                total_weight.index_add_(0, rows, weight)
    if total_weight is not None:
        scores.addcmul_(base_logits, total_weight)
    return scores.argmax(dim=1) != labels


def hard_examples(points, offsets, counts, incorrect):
    hard = incorrect[points]
    prefix = F.pad(hard.cumsum(0), (1, 0))
    starts = prefix[offsets]
    sizes = prefix[offsets + counts] - starts
    return points[hard], starts, sizes


def run_regional(args):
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
        args.experts,
        args.frequencies,
        args.width,
        args.max_frequency,
        args.precision,
        args.cap_factor,
    ).to(device)
    candidate = model
    base_logits = None
    if args.base_checkpoint:
        base = load_base(args.base_checkpoint, args.base_precision, device)
        candidate = ResidualField(base, model)
        with torch.no_grad():
            base_logits = torch.cat(
                [base.logits(batch) for batch in coords.split(8192)]
            )
    if args.resume:
        model.load_state_dict(
            torch.load(args.resume, map_location=device, weights_only=True)
        )
    points, counts, offsets = point_groups(model, xyz)
    live = (counts > 0).nonzero().flatten()
    ranges = torch.stack((offsets, counts), dim=1).tolist()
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
            incorrect = scan_regions(
                model, xyz, labels, points, ranges, 8192, base_logits
            )
            errors = int(incorrect.sum())
            hard, hard_offsets, hard_counts = hard_examples(
                points, offsets, counts, incorrect
            )
            mistakes = incorrect.nonzero().flatten()
            print(
                f"Step {step:,}: E={errors:,}, elapsed={monotonic() - started:.0f}s",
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
                and score_export(candidate, args, revision, train, require_exact=True)
            ):
                return
        if finished:
            break
        if args.joint_after and step >= args.joint_after:
            batch = args.joint_batch_size
            hard_count = batch // 2 if len(mistakes) else 0
            indices = torch.randint(len(labels), (batch - hard_count,), device=device)
            if hard_count:
                focus = torch.randint(len(mistakes), (hard_count,), device=device)
                indices = torch.cat((indices, mistakes[focus]))
            optimizer.zero_grad(set_to_none=True)
            predictions = model.joint_logits(xyz[indices])
            if base_logits is not None:
                predictions = predictions + base_logits[indices]
            loss = F.cross_entropy(predictions, labels[indices])
            loss.backward()
            optimizer.step()
            continue
        experts = live[torch.randperm(len(live), device=device)[:group_size]]
        samples = torch.rand(group_size, local_batch_size, device=device)
        rows = points[offsets[experts, None] + (samples * counts[experts, None]).long()]
        if len(hard):
            count = local_batch_size // 2
            candidates = (
                hard_offsets[experts, None]
                + (samples[:, :count] * hard_counts[experts, None]).long()
            )
            rows[:, :count] = torch.where(
                hard_counts[experts, None] > 0,
                hard[candidates.clamp_max(len(hard) - 1)],
                rows[:, :count],
            )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            logits = model.features(xyz[rows], model.centers[experts], experts)
            if base_logits is not None:
                logits = logits + base_logits[rows]
            loss = F.cross_entropy(logits.flatten(0, 1), labels[rows].flatten())
        loss.backward()
        optimizer.step()

    if not args.train_limit:
        model.load_state_dict(
            torch.load(args.output / "best.pt", map_location=device, weights_only=True)
        )
        score_export(candidate, args, revision, train, require_exact=False)
