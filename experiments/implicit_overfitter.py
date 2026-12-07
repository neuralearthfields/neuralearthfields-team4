"""Fit and verify an INT8 coordinate network using the full WorldCover grid."""

import argparse
import json
import math
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import onnx
import torch
import torch.nn.functional as F
from torch import nn

from ._data import NUM_CLASSES, WorldCoverDataset

SIZE_LIMIT = 4_000_000
TARGET_MARGIN = 0.1
PRECISIONS = ("int8", "int4", "ternary", "cluster4")


def set_precision(layer, precision):
    layer.precision = precision
    layer.cluster_steps = None
    if precision == "cluster4":
        initial = (torch.linspace(0, 1, 8) ** 1.5).diff().log()
        layer.cluster_steps = nn.Parameter(initial)


def cluster_values(steps):
    if steps is None:
        return None
    positive = steps.softmax(dim=0).cumsum(0)
    return torch.cat((-positive.flip(0), steps.new_zeros(1), positive))


def quantize(weight, precision="int8", centers=None):
    magnitude = weight.detach().abs()
    if precision == "ternary":
        scale = magnitude.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        limit = 1
    else:
        limit = 7 if precision in ("int4", "cluster4") else 127
        scale = magnitude.amax(dim=-1, keepdim=True).clamp_min(1e-8) / limit
    if centers is not None:
        scale = scale * limit
        boundaries = (centers[:-1] + centers[1:]) * 0.5
        codes = torch.bucketize(weight.detach() / scale, boundaries.detach()) - limit
        return codes, scale
    codes = (weight / scale).round().clamp(-limit, limit)
    return codes, scale


def dequantize(codes, scale, centers):
    values = codes.float() if centers is None else centers[codes.long() + 7]
    return values * scale


def train_weight(weight, precision, cluster_steps):
    centers = cluster_values(cluster_steps)
    codes, scale = quantize(weight, precision, centers)
    decoded = dequantize(codes, scale, centers)
    if centers is not None:
        return decoded + (weight - weight.detach())
    return weight + (decoded - weight).detach()


def load_weights(model, path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    for name, layer in model.named_modules():
        key = f"{name}.prune_mask"
        if key in state and not hasattr(layer, "prune_mask"):
            layer.register_buffer("prune_mask", torch.ones_like(state[key]))
    missing, unexpected = model.load_state_dict(state, strict=False)
    optional = (".cluster_steps", ".prune_mask")
    if any(not key.endswith(optional) for key in (*missing, *unexpected)):
        raise ValueError(f"{path} does not match the model architecture")


class GradualPruning:
    def __init__(self, model, args):
        if not 0 <= args.sparsity < 1:
            raise ValueError("Sparsity must be in [0, 1)")
        if args.sparsity and not 0 <= args.prune_start < args.prune_end:
            raise ValueError("Pruning must start before it ends")
        self.layers = list(model.layers[1:-1]) if args.sparsity else []
        self.target = args.sparsity
        self.start = args.prune_start
        self.end = args.prune_end
        self.fraction = 0.0
        for layer in self.layers:
            layer.register_buffer(
                "prune_mask", torch.ones_like(layer.weight, dtype=torch.bool)
            )

    @torch.no_grad()
    def update(self, step):
        if not self.layers or step <= self.start or self.fraction >= self.target:
            return False
        progress = min(1.0, (step - self.start) / (self.end - self.start))
        self.fraction = self.target * (1 - (1 - progress) ** 3)
        for layer in self.layers:
            count = int(layer.weight.shape[-1] * self.fraction)
            if count:
                weights = layer.weight.abs().masked_fill(~layer.prune_mask, -1.0)
                remove = weights.topk(count, dim=-1, largest=False).indices
                layer.prune_mask.scatter_(-1, remove, False)
        return True


def masked_weight(layer):
    mask = getattr(layer, "prune_mask", None)
    return layer.weight if mask is None else layer.weight * mask


class QuantizedLinear(nn.Linear):
    def forward(self, features):
        weight = train_weight(masked_weight(self), self.precision, self.cluster_steps)
        return F.linear(features, weight, self.bias)


class PackedWeight(nn.Module):
    def __init__(self, layer):
        super().__init__()
        centers = cluster_values(layer.cluster_steps)
        codes, scale = quantize(masked_weight(layer).detach(), layer.precision, centers)
        self.inputs = codes.shape[-1]
        self.precision = layer.precision
        if self.precision != "int8":
            # Base-three digits and four-bit weights both fit into whole bytes.
            # Decoding these constants is independent of the query coordinates.
            self.radix, digits_per_byte, self.zero = (
                (3, 5, 1) if self.precision == "ternary" else (16, 2, 7)
            )
            powers = self.radix ** torch.arange(digits_per_byte, dtype=torch.int32)
            digits = F.pad(
                codes.to(torch.int32) + self.zero,
                (0, -self.inputs % digits_per_byte),
                value=self.zero,
            )
            codes = (
                (digits.unflatten(-1, (-1, digits_per_byte)) * powers)
                .sum(dim=-1)
                .to(torch.uint8)
            )
            self.register_buffer("powers", powers)
        else:
            codes = codes.to(torch.int8)
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", layer.bias.detach().clone())
        self.register_buffer(
            "centers", centers.detach() if centers is not None else None
        )

    def weight(self):
        codes = self.codes
        if self.precision != "int8":
            digits = (codes.to(torch.int32).unsqueeze(-1) // self.powers) % self.radix
            codes = digits.flatten(-2)[..., : self.inputs] - self.zero
        return dequantize(codes, self.scale, self.centers)


class PackedLinear(PackedWeight):
    def forward(self, features):
        return F.linear(features, self.weight(), self.bias)


def sphere_coordinates(coords):
    lon, lat = (coords * (torch.pi / 180)).unbind(dim=1)
    radius = lat.cos()
    return torch.stack((radius * lon.cos(), radius * lon.sin(), lat.sin()), dim=1)


class PackedCoordinateModel(nn.Module):
    def forward(self, coords):
        return self.logits(coords).softmax(dim=1)

    def pack(self):
        self.layers = nn.ModuleList(PackedLinear(layer) for layer in self.layers)


class CoordinateField(PackedCoordinateModel):
    def __init__(
        self, frequencies, width, depth, max_frequency, activation, precision="int8"
    ):
        super().__init__()
        bands = torch.linspace(0, max_frequency, frequencies).exp2()
        self.projection = nn.Parameter(torch.randn(3, frequencies) * bands)
        self.layers = nn.ModuleList(
            [QuantizedLinear(2 * frequencies + 3, width)]
            + [QuantizedLinear(width, width) for _ in range(depth - 1)]
            + [QuantizedLinear(width, NUM_CLASSES)]
        )
        for layer in self.layers:
            set_precision(layer, precision)
        self.activation = activation

    def logits(self, coords):
        xyz = sphere_coordinates(coords)
        with torch.autocast(coords.device.type, enabled=False):
            phase = xyz @ self.projection
        features = torch.cat((xyz, phase.sin(), phase.cos()), dim=1)
        for layer in self.layers[:-1]:
            features = layer(features)
            features = features.sin() if self.activation == "sine" else F.silu(features)
        return self.layers[-1](features)


class MultiplicativeField(PackedCoordinateModel):
    """Apply learned Fourier or Gabor coordinate filters at every hidden layer."""

    def __init__(self, width, depth, max_frequency, precision, envelope):
        super().__init__()
        bands = torch.linspace(0, max_frequency, width).exp2() / depth**0.5
        self.projection = nn.Parameter(torch.randn(depth, 3, width) * bands)
        self.phase = nn.Parameter(
            torch.empty(depth, width).uniform_(-torch.pi, torch.pi)
        )
        if envelope:
            centers = F.normalize(torch.randn(depth, width, 3), dim=-1).transpose(1, 2)
            self.centers = nn.Parameter(centers)
            self.log_concentration = nn.Parameter(
                torch.full((depth, width), math.log(4))
            )
        else:
            self.centers = None
        self.layers = nn.ModuleList(
            [QuantizedLinear(width, width) for _ in range(depth - 1)]
            + [QuantizedLinear(width, NUM_CLASSES)]
        )
        for layer in self.layers:
            set_precision(layer, precision)

    def logits(self, coords):
        xyz = sphere_coordinates(coords)
        with torch.autocast(coords.device.type, enabled=False):
            filters = (
                xyz @ self.projection + self.phase[:, None, :]
            ).sin() * math.sqrt(2)
            if self.centers is not None:
                similarity = xyz @ F.normalize(self.centers, dim=1)
                damping = (similarity - 1).clamp_max(0) * self.log_concentration.exp()[
                    :, None, :
                ]
                filters = filters * damping.exp()
        features = filters[0]
        for index, layer in enumerate(self.layers[:-1], start=1):
            features = layer(features) * filters[index] + 0.5 * features
        return self.layers[-1](features)


@torch.inference_mode()
def scan(model, coords, labels, batch_size):
    margins = []
    errors = 0
    for batch, target in zip(
        coords.split(batch_size), labels.split(batch_size), strict=True
    ):
        logits = model.logits(batch)
        correct = logits.gather(1, target[:, None])
        errors += (logits.argmax(dim=1) != target).sum()
        rivals = logits.scatter(1, target[:, None], -torch.inf).amax(dim=1)
        margins.append(correct[:, 0] - rivals)
    return int(errors), torch.cat(margins)


def export(model, directory, revision):
    model = deepcopy(model).cpu().eval()
    model.pack()
    model_path = directory / "model.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(2, 2),),
        model_path,
        input_names=["coords"],
        output_names=["logits"],
        dynamic_axes={"coords": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
        do_constant_folding=False,
    )
    serialized = onnx.load(model_path)
    onnx.helper.set_model_props(serialized, {"git_commit": revision})
    onnx.checker.check_model(serialized)
    onnx.save(serialized, model_path)
    archive_path = directory / "submission.zip"
    with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=9) as archive:
        archive.write(model_path, model_path.name)
    return archive_path


def verify(archive_path, train, batch_size, require_exact, providers=None):
    import onnxruntime as ort

    with ZipFile(archive_path) as archive:
        serialized = archive.read("model.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    errors = {}
    for provider in providers or ("CUDAExecutionProvider", "CPUExecutionProvider"):
        configured = (
            [(provider, {"use_tf32": "0"}), "CPUExecutionProvider"]
            if provider == "CUDAExecutionProvider"
            else [provider]
        )
        session = ort.InferenceSession(
            serialized, sess_options=options, providers=configured
        )
        if session.get_providers()[0] != provider:
            raise RuntimeError(f"ONNX Runtime did not initialize {provider}")
        session.disable_fallback()
        errors[provider] = 0
        for inputs, targets in zip(
            train.coords.split(batch_size), train.targets.split(batch_size), strict=True
        ):
            probabilities = session.run(None, {"coords": inputs.numpy()})[0]
            mistakes = int((probabilities.argmax(1) != targets.numpy()).sum())
            errors[provider] += mistakes
            if mistakes and require_exact:
                print(f"{provider}: rejected at first batch with mistakes", flush=True)
                return errors
        print(
            f"{provider}: E={errors[provider]:,} on all {len(train):,} points",
            flush=True,
        )
        if errors[provider]:
            break
    return errors


def score_export(model, args, revision, train, require_exact):
    archive = export(model, args.output, revision)
    size = archive.stat().st_size
    if require_exact and size >= SIZE_LIMIT:
        print(f"ZIP size {size:,} bytes exceeds the limit", flush=True)
        return False
    verified = verify(archive, train, args.batch_size, require_exact)
    if require_exact and any(verified.values()):
        return False
    errors = verified["CUDAExecutionProvider"]
    graph = onnx.load(args.output / "model.onnx").graph
    tensors = list(graph.initializer) + [
        attr.t
        for node in graph.node
        for attr in node.attribute
        if attr.type == onnx.AttributeProto.TENSOR
    ]
    stored = sum(math.prod(tensor.dims) for tensor in tensors)
    qualified = len(verified) == 2 and not any(verified.values()) and size < SIZE_LIMIT
    metrics = {
        "final/E": errors,
        "final/P": stored,
        "final/S": errors**2 + stored,
        "final/size_mb": size / 1_000_000,
        "final/zip_bytes": size,
        "final/acc_full": 1 - errors / len(train),
    }
    result = {
        "metrics": metrics,
        "track": "overfitter",
        "code_revision": revision,
        "train_points": len(train),
        "verification": verified,
        "verified_exact_fit_below_limit": qualified,
    }
    (args.output / "scores.json").write_text(json.dumps(result, indent=2))
    (args.output / "outcome.json").write_text('{"outcome": "completed"}\n')
    return qualified


def run(args):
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
    if args.architecture == "fourier":
        model = CoordinateField(
            args.frequencies,
            args.width,
            args.depth,
            args.max_frequency,
            args.activation,
            args.precision,
        )
    else:
        model = MultiplicativeField(
            args.width,
            args.depth,
            args.max_frequency,
            args.precision,
            args.architecture == "gabor",
        )
    model.to(device)
    pruning = GradualPruning(model, args)
    if args.resume:
        load_weights(model, args.resume, device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layers.parameters()},
            {
                "params": [
                    param
                    for name, param in model.named_parameters()
                    if not name.startswith("layers.")
                ],
                "lr": args.lr * 0.1,
            },
        ],
        lr=args.lr,
        weight_decay=0,
        fused=device.type == "cuda",
    )
    best = len(labels) + 1
    hard = labels.new_empty(0)
    for step in range(args.steps + 1):
        finished = step == args.steps or (
            args.fit_minutes and monotonic() - started >= 60 * args.fit_minutes
        )
        if step % args.scan_every == 0 or finished:
            if pruning.update(step):
                best = len(labels) + 1
                print(f"Pruned {pruning.fraction:.1%} of hidden weights", flush=True)
            errors, margins = scan(model, coords, labels, args.batch_size)
            low = int((margins < TARGET_MARGIN).sum())
            print(f"Step {step:,}: E={errors:,}, low margins={low:,}", flush=True)
            if errors < best:
                best = errors
                pending = args.output / "best.pt.tmp"
                torch.save(model.state_dict(), pending)
                pending.replace(args.output / "best.pt")
            if (
                errors == 0
                and not args.train_limit
                and score_export(model, args, revision, train, require_exact=True)
            ):
                return
            hard = (margins < TARGET_MARGIN).nonzero().flatten()
        if finished:
            break
        count = args.batch_size // 2 if len(hard) else 0
        rows = torch.randint(len(labels), (args.batch_size - count,), device=device)
        if count:
            difficult = hard[torch.randint(len(hard), (count,), device=device)]
            rows = torch.cat((rows, difficult))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            logits = model.logits(coords[rows])
            loss = F.cross_entropy(logits, labels[rows])
        loss.backward()
        optimizer.step()
    if not args.train_limit:
        model.load_state_dict(
            torch.load(args.output / "best.pt", map_location=device, weights_only=True)
        )
        score_export(model, args, revision, train, require_exact=False)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4"))
    )
    parser.add_argument("--activation", choices=("silu", "sine"), default="silu")
    parser.add_argument(
        "--architecture",
        choices=("fourier", "multiplicative", "gabor"),
        default="fourier",
    )
    parser.add_argument("--precision", choices=PRECISIONS, default="int8")
    parser.add_argument("--frequencies", type=int, default=384)
    parser.add_argument("--width", type=int, default=992)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--max-frequency", type=float, default=13)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--scan-every", type=int, default=5000)
    parser.add_argument("--steps", type=int, default=450_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--fit-minutes", type=float, default=0)
    parser.add_argument("--sparsity", type=float, default=0)
    parser.add_argument("--prune-start", type=int, default=30_000)
    parser.add_argument("--prune-end", type=int, default=175_000)
    parser.add_argument(
        "--train-limit", type=int, default=0, help="cap rows for a smoke test"
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.output is None:
        parser.error("--output is required")
    run(args)


if __name__ == "__main__":
    main()
