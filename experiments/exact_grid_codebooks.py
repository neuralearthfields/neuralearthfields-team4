"""Compress the learned weights of an already verified two-grid ONNX field."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import torch
from onnx.numpy_helper import to_array
from torch import nn
from torch.nn import functional as F

from nef._starter import export_onnx
from nef.data import load_worldcover
from nef.models import decoder
from nef.refine import class_margin, margins
from nef.runs_log import RunLog
from nef.sparse_table import IntegerRows, SparseTable

from .compact_grid_index import compact_index, store_half
from .instant_additive import ResidualField, SelectiveRows
from .instant_grid import InstantGrid, MixedLevelRows
from .instant_recovery import restore_rows
from .narrow_hash import PackedChannels
from .verify_grid_export import score_archive


def read_json(path):
    return json.loads(path.read_text())


def occupied(mask, length):
    return np.flatnonzero(np.unpackbits(mask, bitorder="little")[:length])


def zeros(length, features, dtype=np.int8):
    return np.zeros((length, features), dtype=dtype)


def unpack_bits(packed, count, bits):
    cursor = np.arange(count, dtype=np.int64) * bits
    offset = cursor // 8
    bank = np.pad(packed.astype(np.uint16), (0, 1))
    pair = bank[offset] + 256 * bank[offset + 1]
    return ((pair >> (cursor % 8)) & ((1 << bits) - 1)).astype(np.int8)


def read_model(path, layout, device):
    """Recover the exact integer and floating feature weights from the archive."""
    arrays = {value.name: to_array(value) for value in onnx.load(path).graph.initializer}
    saved = read_json(Path(layout["source"]) / "config.json")
    defaults = {"fine_levels": 0, "fine_table_bits": None, "coarse_int8": 0}
    base_grid = InstantGrid(SimpleNamespace(**(defaults | saved)), device).to(device)
    grid = InstantGrid(SimpleNamespace(**(defaults | layout)), device).to(device)
    base_readout = decoder(base_grid.out_features, saved["width"], saved["depth"]).to(device)
    delta_readout = nn.Linear(grid.out_features, 11, bias=False).to(device)
    base = nn.Sequential(base_grid, base_readout)
    model = ResidualField(base, grid, delta_readout).to(device).eval()
    with torch.no_grad():
        for name, value in base_readout.named_parameters():
            value.copy_(torch.from_numpy(arrays[f"0.base.1.{name}"].copy()))
        delta_readout.weight.copy_(torch.from_numpy(arrays["0.readout.weight"].copy()))
    base_grid.level_sizes = base_grid.table.dimensions
    length = sum(base_grid.level_sizes)
    keys = occupied(arrays["0.base.0.table.address.mask"], length)
    (packed,) = [a[:, 0] for a in arrays.values()
                 if a.dtype == np.uint8 and a.shape == (len(keys) + 1, 1)]
    original = zeros(length, 2)
    original[keys, 0] = (packed[1:] % 16).astype(np.int8) - 7
    original[keys, 1] = (packed[1:] // 16).astype(np.int8) - 7
    original = torch.from_numpy(original).to(device)
    scale = torch.from_numpy(arrays["0.base.0.table.address.scale"].copy()).to(device)
    base_grid.table = IntegerRows(original.clone(), scale)

    length = sum(grid.table.dimensions)
    width = layout["features"]
    keys = occupied(arrays["0.grid.table.base.address.mask"], length)
    detail = zeros(length, width)
    detail[keys] = unpack_bits(arrays["0.grid.table.base.fine"], (len(keys) + 1) * width, 3).reshape(-1, width)[1:] - 3
    keys = occupied(arrays["0.grid.table.precise.mask"], length)
    (values,) = [a for a in arrays.values()
                 if a.dtype == np.float32 and a.shape == (len(keys) + 1, width)]
    precise = zeros(length, width, np.float32)
    precise[keys] = values[1:]
    packed_grid = SelectiveRows(
        torch.from_numpy(detail), torch.from_numpy(precise),
        torch.from_numpy(arrays["0.grid.table.base.address.scale"].copy()), 3,
    ).to(device)
    grid.table = packed_grid
    return model, original, torch.from_numpy(detail), torch.from_numpy(precise)


def fit_centers(vectors, counts, entries, metric):
    """Weighted Lloyd iterations over the distinct pairs of learned INT4 codes."""
    width = vectors.shape[1]
    centers = vectors.new_zeros((entries, width))
    distance = vectors.float() @ metric
    best = distance.square().sum(1)
    for k in range(1, entries):
        chosen = (best * counts).argmax()
        centers[k] = vectors[chosen]
        best = torch.minimum(best, (distance - distance[chosen]).square().sum(1))
    for _ in range(18):
        distance = (vectors[:, None] - centers).float() @ metric
        index = distance.square().sum(-1).argmin(1)
        weights = counts.new_zeros((entries,)).index_add_(0, index, counts)
        sums = counts.new_zeros((entries, width)).index_add_(0, index, vectors * counts[:, None])
        values = (sums / weights.clamp_min(1)[:, None]).round().to(centers.dtype)
        centers[1:] = torch.where(weights[1:, None] > 0, values[1:], centers[1:])
    index = (((vectors[:, None] - centers).float() @ metric).square().sum(-1)).argmin(1)
    return centers, index


def build_books(model, exact, args):
    grid, readout = model.base
    books = []
    all_ids = []
    vectors = torch.cartesian_prod(*[torch.arange(-7, 8, device=exact.device)] * 2).to(torch.int8)
    entries = 1 << args.bits
    for level, chunk in enumerate(exact.split(grid.level_sizes)):
        vector_id = (chunk[:, 0].int() + 7) * 15 + chunk[:, 1].int() + 7
        if level < args.keep_coarse:
            books.append(torch.zeros((entries, 2), dtype=torch.int8, device=exact.device))
            all_ids.append(torch.zeros_like(vector_id, dtype=torch.uint8))
            continue
        weights = torch.bincount(vector_id, minlength=len(vectors)).float()
        weights[112] = 0
        impact = readout[0].weight[:, level * 2 : level * 2 + 2].T
        metric = impact * grid.table.scale[level, 0, :, None]
        centers, matches = fit_centers(vectors, weights, entries, metric)
        index = matches[vector_id].byte()
        index[vector_id == 112] = 0
        if args.drop:
            norm = (chunk.float() @ metric).square().sum(1)
            active = index.ne(0)
            if active.any():
                index[norm <= torch.quantile(norm[active], args.drop)] = 0
        books.append(centers)
        all_ids.append(index)
    return torch.stack(books), torch.cat(all_ids)


class IndexStream(nn.Module):
    def __init__(self, values, bits):
        super().__init__()
        self.bits = bits
        padded = F.pad(values.long(), (0, -len(values) % 8))
        words = (padded.unflatten(0, (-1, 8)) * (1 << (bits * torch.arange(8)))).sum(1)
        octets = (words[:, None] // (1 << (8 * torch.arange(bits)))) % 256
        self.register_buffer("data", F.pad(octets.byte().flatten(), (0, 1)))
        self.register_buffer("shift", 1 << torch.arange(8, dtype=torch.int32))

    def forward(self, index):
        cursor = index * self.bits
        offset = cursor // 8
        pair = self.data[offset].int() + 256 * self.data[offset + 1].int()
        return ((pair // self.shift[cursor % 8]) % (1 << self.bits)).long()


class PaletteRows(nn.Module):
    def __init__(self, ids, books, scale, bits, stride):
        super().__init__()
        self.index = SparseTable(ids[:, None], scale, bitmap=True, stride=stride)
        self.stream = IndexStream(self.index.values.flatten(), bits)
        self.register_buffer("book", books.flatten(0, 1))
        self.register_buffer("level_start", torch.arange(len(books)).view(-1, 1) << bits)

    def rows(self, keys):
        return self.book[self.level_start + self.stream(self.index.index(keys))].int()


class CodebookRows(nn.Module):
    def __init__(self, ids, books, precise, scale, bits, stride):
        super().__init__()
        self.low = PaletteRows(ids, books, scale, bits, stride)
        self.precise = PackedChannels(precise, scale, 2)

    def rows(self, keys):
        low = self.low.rows(keys)
        high = self.precise.rows(keys)
        return torch.where(high.ne(0).any(-1, keepdim=True), high, low)

    def forward(self, keys):
        return self.rows(keys).float() * self.low.index.scale


class ResidualCodebook(nn.Module):
    def __init__(self, ids, books, restored, precise, scale, bits, stride):
        super().__init__()
        self.low = PaletteRows(ids, books, scale, bits, stride)
        self.restored = MixedLevelRows(restored, scale, 0, 3)
        self.precise = SparseTable(precise, scale, bitmap=True, stride=stride)

    def forward(self, keys):
        low = self.low.rows(keys)
        high = self.restored.rows(keys)
        rows = torch.where(high.ne(0).any(-1, keepdim=True), high, low)
        indices = self.precise.index(keys)
        return torch.where(
            (indices > 0).unsqueeze(-1), self.precise.values[indices].float(),
            rows.float() * self.low.index.scale,
        )


def recover(model, exact, books, ids, coords, labels, args, log):
    grid = model.base[0]
    desired = (0.85 * margins(model, coords, labels, 16384)).clamp_max(args.margin)
    if (desired <= 0).any():
        raise ValueError("The reloaded exact ONNX weights must have positive full-grid margins")
    reduced = torch.cat([
        book[part.long()] for book, part in zip(books, ids.split(grid.level_sizes), strict=True)
    ])
    fitted = grid.table.codes
    fitted.copy_(reduced)
    coarse = sum(grid.level_sizes[:args.keep_coarse])
    fitted[:coarse] = exact[:coarse]
    for step in range(args.sweeps + 1):
        gap = margins(model, coords, labels, 16384)
        errors = int((gap <= 0).sum())
        low = (gap < desired).nonzero().flatten()
        log.log({"restore/errors_or_ties": errors,
                 "restore/precise_rows": int(fitted.ne(reduced).any(1).sum()),
                 "restore/low_margin": len(low)}, step)
        if not len(low) or step == args.sweeps:
            break
        for indices in low.split(2048):
            with torch.no_grad():
                active = class_margin(model(coords[indices]), labels[indices]) < desired[indices]
            if active.any():
                indices = indices[active]
                restore_rows(model.base, exact, coords[indices], labels[indices],
                             step >= args.sweeps // 2, base=lambda x: model.readout(model.grid(x)))
    precise = torch.where(fitted.ne(reduced).any(1, keepdim=True), exact, 0)
    return fitted, precise, step


def reduce_residual(model, codes, precise, coords, labels, args, log, start):
    grid = model.grid
    scale = grid.table.base.address.scale
    sizes = tuple(grid.slots.flatten().tolist())
    device = coords.device
    codes = codes.to(device)
    precise = precise.to(device)
    has_precise = precise.ne(0).any(1)
    vectors = torch.cartesian_prod(*[torch.arange(-3, 4, device=device)] * 4).to(torch.int8)
    place_values = 7 ** torch.arange(3, -1, -1, device=device)
    precision = 1 << args.residual_bits
    reduced, books, ids, original = [], [], [], []
    for level, chunk in enumerate(codes.split(sizes)):
        index = ((chunk.int() + 3) * place_values).sum(1)
        counts = torch.bincount(index, minlength=len(vectors)).float()
        counts[1200] = 0
        metric = model.readout.weight[:, level * 4 : level * 4 + 4].T * scale[level, 0, :, None]
        centers, matches = fit_centers(vectors, counts, precision, metric)
        mapped = matches[index]
        mapped[index == 1200] = 0
        books.append(centers)
        ids.append(mapped.byte())
        reduced.append(centers[mapped].float() * scale[level, 0])
        original.append(chunk.float() * scale[level, 0])
    reduced = torch.cat(reduced)
    original = torch.cat(original)
    for values in (reduced, original):
        values[has_precise] = precise[has_precise]
    goal = (0.85 * margins(model, coords, labels, 16384)).clamp_max(args.margin)
    if (goal <= 0).any():
        raise ValueError("Residual compression requires an exact starting model")
    fitted = reduced.clone()
    grid.table = IntegerRows(fitted, torch.ones_like(scale))
    for step in range(args.sweeps + 1):
        gap = margins(model, coords, labels, 16384)
        weak = (gap < goal).nonzero().flatten()
        log.log({"residual/errors_or_ties": int((gap <= 0).sum()),
                 "residual/restored_rows": int(fitted.ne(reduced).any(1).sum())}, start + step)
        if not len(weak) or step == args.sweeps:
            break
        for indices in weak.split(2048):
            with torch.no_grad():
                active = class_margin(model(coords[indices]), labels[indices]) < goal[indices]
            if active.any():
                indices = indices[active]
                restore_rows(model, original, coords[indices], labels[indices],
                             step >= args.sweeps // 2, base=model.base)
    correction = torch.where(fitted.ne(reduced).any(1, keepdim=True), codes, 0)
    packed = ResidualCodebook(
        torch.cat(ids).cpu(), torch.stack(books).cpu(), correction.cpu(), precise.cpu(),
        scale.cpu(), args.residual_bits, args.stride,
    ).to(device)
    for level, part in enumerate(fitted.split(sizes)):
        offset = int(grid.offsets.flatten()[level])
        for index in torch.arange(len(part), device=device).split(65536):
            keys = (index + offset).reshape(-1, 1, 1).expand(-1, len(sizes), 1)
            if not torch.equal(packed(keys)[:, level, 0], part[index]):
                raise ValueError("The exported residual differs from the restored grid values")
    grid.table = packed
    return start + step


def run(args, config, layout, log):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, exact, detail, detail_precise = read_model(args.source / "model.onnx", layout, device)
    data = load_worldcover(args.data, "train")
    coords, labels = data.coords.to(device), data.targets.to(device)
    grid = model.base[0]
    step = 0
    scale = grid.table.scale.cpu()
    if args.bits:
        books, ids = build_books(model, exact, args)
        fitted, precise, step = recover(model, exact, books, ids, coords, labels, args, log)
        packed = CodebookRows(ids.cpu(), books.cpu(), precise.cpu(), scale, args.bits, args.stride).to(device)
        for level, part in enumerate(fitted.split(grid.level_sizes)):
            offset = int(grid.offsets.flatten()[level])
            for index in torch.arange(len(part), device=device).split(65536):
                keys = (index + offset).reshape(-1, 1, 1).expand(-1, len(grid.level_sizes), 1)
                if not torch.equal(packed.rows(keys)[:, level, 0], part[index]):
                    raise ValueError("The exported codebook differs from the restored grid values")
        grid.table = packed
    else:
        grid.table = PackedChannels(exact.cpu(), scale, 2).to(device)
    if args.residual_bits:
        step = reduce_residual(model, detail, detail_precise, coords, labels, args, log, step)
    export_onnx(nn.Sequential(model, nn.Softmax(dim=1)), log.directory, False)
    path = log.directory / "model.onnx"
    graph = onnx.load(path)
    if args.compact_indexes:
        count, saved = compact_index(graph)
        print(f"Regenerated {count} index arrays, omitting {saved:,} raw bytes", flush=True)
    if args.half_residual or args.half_decoder:
        count = store_half(graph, args.half_residual, args.half_decoder)
        print(f"Stored {count} learned weight tensors in FP16 with FP32 arithmetic", flush=True)
    onnx.helper.set_model_props(graph, {"git_commit": config["code_revision"], "source_onnx_sha256": config["source_sha256"]})
    onnx.save(graph, path)
    score_archive(args, config, log, path, step)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--track", choices=("overfitter",), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--bits", type=int, choices=(0, 4, 5, 6, 7), default=5)
    parser.add_argument("--residual-bits", type=int, choices=(0, 3, 4, 5, 6, 7, 8), default=0)
    parser.add_argument("--compact-indexes", action="store_true")
    parser.add_argument("--half-residual", action="store_true")
    parser.add_argument("--half-decoder", action="store_true")
    parser.add_argument("--zopfli", action="store_true")
    parser.add_argument("--keep-coarse", type=int, default=6)
    parser.add_argument("--stride", type=int, choices=(2, 4, 8, 16), default=8)
    parser.add_argument("--margin", type=float, default=0.045)
    parser.add_argument("--sweeps", type=int, default=22)
    parser.add_argument("--drop", type=float, default=0)
    parser.add_argument("--seed", type=int, default=20)
    args = parser.parse_args()
    layout = read_json(args.layout)
    source = read_json(args.source / "scores.json")
    if (source.get("verification") != {"CPUExecutionProvider": 0, "CUDAExecutionProvider": 0}
        or source.get("points") != 5_504_940 or layout.get("bits") != 3
        or Path(layout["data"]).resolve() != args.data.resolve()):
        parser.error("The input must be a verified exact three-bit residual overfitter")
    if not ((args.bits or args.residual_bits) and 0 <= args.keep_coarse < 12
            and 0 <= args.drop < 1 and args.margin > 0 and args.sweeps > 1):
        parser.error("Use a valid coarse level count, pruning fraction and recovery budget")
    if args.cpu_only != (args.device == "cpu"):
        parser.error("CPU-only verification requires a CPU fitting run")
    checksum = hashlib.sha256((args.source / "model.onnx").read_bytes()).hexdigest()
    if checksum != source.get("source_onnx_sha256"):
        parser.error("The starting ONNX differs from its verified bytes")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = vars(args) | {
        "source": str(args.source.resolve()), "layout": str(args.layout.resolve()),
        "data": str(args.data.resolve()), "split": "full grid", "source_sha256": checksum,
        "previous_code_revision": source["code_revision"],
        "source_code_revision": revision, "code_revision": revision,
        "reference_revision": subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip(),
    }
    log = RunLog(Path(os.environ["NEF_RUN_DIR"]), f"overfitter-exact-grid-vq{args.bits}-r{args.residual_bits}-s{args.seed}",
                 config, "final/S", args.sweeps, upload=False)
    outcome = "failed"
    try:
        run(args, config, layout, log)
        outcome = "completed"
    finally:
        log.finish(outcome)
