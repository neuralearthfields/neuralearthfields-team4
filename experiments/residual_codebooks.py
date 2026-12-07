"""Compress exact shared hash weights with residual vector quantization."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from nef.data import load_worldcover
from nef.export import export_model
from nef.models.hash_grid import HashConfig
from nef.product_weights import learn_book, pack_indices, read_bitmap_weights
from nef.refine import class_margin, margins
from nef.runs_log import RunLog
from nef.score import predict, scores
from nef.sparse_table import IntegerRows, SparseTable
from nef.subvector_weights import restore_groups
from torch import nn

from nef.train import interrupt

from .implicit_overfitter import SIZE_LIMIT, verify


def decode(base, detail, ids):
    return torch.where(ids[..., None] > 0, (base + detail).clamp(-127, 127), 0)


def read_product_weights(model, path, config, *, include_encoding=False):
    settings = config["product_quantization"]
    width = config["model_settings"]["features"]
    levels = config["model_settings"]["levels"]
    group = settings["group"]
    groups = width // group
    table_length = levels * config["model_settings"]["table_size"]
    graph = onnx.load(path).graph
    weights = {
        item.name: onnx.numpy_helper.to_array(item) for item in graph.initializer
    }
    if "0.0.table.address.mask" in weights:
        # A probability export wraps the trained lookup and decoder in Softmax.
        weights = {
            name.removeprefix("0."): value for name, value in weights.items()
        }
    active = np.unpackbits(weights["0.table.address.mask"], bitorder="little")[
        :table_length
    ]
    active = active.nonzero()[0]
    full = np.unpackbits(weights["0.table.precise.mask"], bitorder="little")[
        1 : len(active) + 1
    ]
    full = full.astype(bool)
    (precise,) = [
        weight
        for weight in weights.values()
        if weight.dtype == np.int8 and weight.shape == (int(full.sum()) + 1, width)
    ]
    (indices,) = [
        weight
        for weight in weights.values()
        if weight.dtype == np.uint8 and weight.shape == (int((~full).sum()) + 1, groups)
    ]
    (book,) = [
        weight
        for weight in weights.values()
        if weight.dtype == np.int8 and weight.shape == (levels * groups * 256, group)
    ]
    codes = np.zeros((table_length, width), dtype=np.int8)
    codes[active[full]] = precise[1:]
    layer = active[~full] // (table_length // levels)
    slots = (layer[:, None] * groups + np.arange(groups)) * 256 + indices[1:]
    codes[active[~full]] = book[slots].reshape(-1, width)
    table = IntegerRows(
        torch.from_numpy(codes),
        torch.from_numpy(weights["0.table.address.scale"].copy()),
    )
    model[0].table = table
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(torch.from_numpy(weights[name].copy()))
    if include_encoding:
        all_ids = np.zeros((table_length, groups), dtype=np.uint8)
        all_ids[active[~full]] = indices[1:]
        precise_rows = np.zeros(table_length, dtype=bool)
        precise_rows[active[full]] = True
        return (
            table,
            torch.from_numpy(book.reshape(levels, groups, 256, group).copy()),
            torch.from_numpy(all_ids),
            torch.from_numpy(precise_rows),
        )
    return table


@torch.no_grad()
def fit_books(table, base_bits, detail_bits, decoder_weight=None):
    levels, _, channels = table.scale.shape
    rows = table.codes.reshape(levels, -1, channels)
    base_ids = rows.new_zeros(rows.shape[:2], dtype=torch.uint8)
    detail_ids = rows.new_zeros((*rows.shape[:2], 2), dtype=torch.uint8)
    base_books, detail_books = [], []
    for level, values in enumerate(rows):
        used = values.ne(0).any(1).nonzero().flatten()
        original = values[used]
        weights = None
        if decoder_weight is not None:
            weights = (
                decoder_weight.unflatten(-1, (levels, channels))[:, level]
                * table.scale[level]
            )
        base, ids = learn_book(
            original, codebook_metric(values, channels, weights), 2**base_bits
        )
        base_ids[level, used] = ids
        base_vectors = base[ids.long()].int().unflatten(-1, (2, 4))
        subvectors = original.int().unflatten(-1, (2, 4))
        residual = (subvectors - base_vectors).clamp(-127, 127)
        books = []
        for group in range(2):
            local = (
                weights[:, group * 4 : (group + 1) * 4] if weights is not None else None
            )
            book, ids = learn_book(
                residual[:, group],
                codebook_metric(values, 4, local),
                2**detail_bits - 1,
            )
            book = torch.cat((torch.zeros_like(book[:1]), book))
            ids = torch.where(subvectors[:, group].ne(0).any(1), ids + 1, 0)
            detail_ids[level, used, group] = ids
            books.append(book)
        books = torch.stack(books)
        chosen = detail_ids[level, used].long()
        detail = books[torch.arange(2, device=values.device), chosen].int()
        values[used] = decode(base_vectors, detail, chosen).flatten(1).to(torch.int8)
        base_books.append(base)
        detail_books.append(books)
    return (
        torch.stack(base_books),
        torch.stack(detail_books),
        base_ids.flatten(),
        detail_ids.flatten(0, 1),
    )


def codebook_metric(rows, width, weights):
    if weights is None:
        return torch.eye(width, device=rows.device)
    eigenvalues, directions = torch.linalg.eigh(weights.T @ weights)
    relative = eigenvalues / eigenvalues.max().clamp_min(1e-8)
    return directions * relative.clamp_min(1e-8).sqrt()


def adjust_codes(model, coords, labels, center_rows, detail_books, detail_ids, target):
    grid, decoder = model
    table = grid.table
    count = detail_books.shape[2]
    keys, weights = grid.stencil(coords)
    values = table.codes[keys].float().requires_grad_()
    gap = class_margin(
        decoder((values * table.scale * weights).sum(2).flatten(1)), labels
    )
    (gradient,) = torch.autograd.grad(gap.sum(), values)
    with torch.no_grad():
        gradient = gradient.unflatten(-1, (2, 4))
        priority = gradient.square().sum(-1)
        priority = priority.masked_fill(
            (center_rows[keys, 0, 0] == -1000).unsqueeze(-1), -1
        )
        top = priority.flatten(1).topk(4, dim=1).indices
        group, corner, level = (
            top % 2,
            (top // 2) % keys.shape[2],
            top // (2 * keys.shape[2]),
        )
        batch = torch.arange(len(coords), device=coords.device)[:, None]
        vertex = keys[batch, level, corner]
        direction = gradient[batch, level, corner, group]
        current = values.detach().unflatten(-1, (2, 4))[batch, level, corner, group]
        centers = center_rows[vertex, group].unsqueeze(-2)
        proposals = detail_books[level, group].int()
        variants = decode(
            centers, proposals, torch.arange(count, device=coords.device)[None, None, :]
        )
        change = variants - current[:, :, None]
        gain = (change * direction[:, :, None]).sum(-1)
        deficit = (target - gap).clamp_min(1e-5)[:, None, None]
        quality = (gain / deficit).clamp_max(1) - 0.00005 * change.square().sum(-1)
        valid = (gain > 0) & (priority[batch, level, corner, group] > 0)[:, :, None]
        best = quality.masked_fill(~valid, -torch.inf).flatten(1).argmax(1)
        rows = valid.flatten(1).any(1).nonzero().flatten()
        which, code = best[rows] // count, best[rows] % count
        vertices, groups = vertex[rows, which], group[rows, which]
        _, inverse = torch.unique(2 * vertices + groups, return_inverse=True)
        order = torch.arange(len(rows), device=coords.device)
        first = torch.full_like(order, len(rows))
        first.scatter_reduce_(0, inverse, order, reduce="amin")
        keep = first[inverse] == order
        vertices, groups, code = vertices[keep], groups[keep], code[keep]
        detail_ids[vertices, groups] = code.byte()
        columns = 4 * groups[:, None] + torch.arange(4, device=coords.device)
        table.codes[vertices[:, None], columns] = variants[
            rows[keep], which[keep], code
        ].to(torch.int8)


class ResidualRows(nn.Module):
    def __init__(
        self, original, scale, base, detail, base_ids, detail_ids, precise, stride
    ):
        super().__init__()
        occupied = original.ne(0).any(1)
        self.address = SparseTable(original, scale, bitmap=True, stride=stride)
        self.table_size = len(original) // len(base)
        self.base_count = base.shape[1]
        self.detail_count = detail.shape[2]
        self.register_buffer("base_book", base.flatten(0, 1))
        self.register_buffer("detail_book", detail.flatten(0, 2))
        self.register_buffer("groups", torch.arange(2))
        self.register_buffer("divisors", 2 ** torch.arange(8))
        base_ids = torch.cat((torch.zeros_like(base_ids[:1]), base_ids[occupied]))
        detail_ids = torch.cat((torch.zeros_like(detail_ids[:1]), detail_ids[occupied]))
        full = torch.cat((torch.zeros_like(precise[:1]), precise[occupied]))
        compact = self.address.values.unflatten(-1, (2, 4))
        zero = full & compact.eq(0).all(-1)
        detail_ids[zero] = 0
        full = full & ~zero
        exact = torch.where(full[:, :, None], compact, 0).flatten(0, 1)
        self.precise = SparseTable(exact, scale, bitmap=True, stride=stride)
        self.address.values = self.pack(base_ids, self.base_count)
        self.register_buffer(
            "detail_values", self.pack(detail_ids[~full], self.detail_count)
        )

    @staticmethod
    def pack(ids, count):
        return ids if count == 256 else pack_indices(ids, (count - 1).bit_length())

    def unpack(self, values, index, count):
        if count == 256:
            return values[index].long()
        offset = index * (count - 1).bit_length()
        byte = offset // 8
        word = values[byte].int() + 256 * values[byte + 1].int()
        return ((word // self.divisors[offset % 8]) % count).long()

    def rows(self, keys):
        row = self.address.index(keys)
        level = keys // self.table_size
        base_id = self.unpack(self.address.values, row, self.base_count)
        center = (
            self.base_book[level * self.base_count + base_id]
            .int()
            .unflatten(-1, (2, 4))
        )
        slots = row.unsqueeze(-1) * 2 + self.groups
        rank, present = self.precise.rank_and_presence(slots)
        ids = self.unpack(self.detail_values, slots - rank, self.detail_count)
        detail = self.detail_book[
            (level.unsqueeze(-1) * 2 + self.groups) * self.detail_count + ids
        ].int()
        low = decode(center, detail, ids)
        return torch.where(
            present.unsqueeze(-1), self.precise.values[rank].int(), low
        ).flatten(-2)

    def forward(self, keys):
        return self.rows(keys).float() * self.address.scale


class ResidualReadout(nn.Module):
    def __init__(self, base, inputs, width):
        super().__init__()
        self.base = base
        self.residual = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, 11)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, features):
        return self.base(features) + self.residual(features)


@torch.no_grad()
def feature_margins(readout, features, labels):
    return torch.cat(
        [
            class_margin(readout(rows), targets)
            for rows, targets in zip(
                features.split(32768), labels.split(32768), strict=True
            )
        ]
    )


def improve_readout(model, original, coords, labels, args, log):
    grid, base = model
    with torch.no_grad():
        approximate = torch.cat([grid(rows) for rows in coords.split(16384)])
        reduced = grid.table.codes.clone()
        grid.table.codes.copy_(original)
        anchor = torch.cat([grid(rows) for rows in coords.split(16384)])
        grid.table.codes.copy_(reduced)
    readout = ResidualReadout(base, approximate.shape[1], args.readout_width).to(
        coords.device
    )
    optimizer = torch.optim.AdamW(
        readout.residual.parameters(), lr=3e-4, weight_decay=0
    )
    best_state = None
    fewest = len(labels) + 1
    for step in range(args.readout_updates + 1):
        if step % 250 == 0 or step == args.readout_updates:
            gap = feature_margins(readout, approximate, labels)
            anchor_gap = feature_margins(readout, anchor, labels)
            low = (gap < args.margin).nonzero().flatten()
            weak_anchor = anchor_gap.topk(min(4096, len(labels)), largest=False).indices
            violations = int((anchor_gap <= 0).sum())
            log.log(
                {
                    "train/compressed_low_margin": len(low),
                    "train/anchor_errors_or_ties": violations,
                },
                args.code_updates + step,
            )
            if violations == 0 and len(low) < fewest:
                fewest = len(low)
                best_state = (
                    {
                        key: value.detach().clone()
                        for key, value in readout.residual.state_dict().items()
                    }
                    if step
                    else None
                )
            if not len(low) and not violations:
                break
        if step == args.readout_updates:
            break
        uniform = torch.randint(len(labels), (3072,), device=coords.device)
        work = uniform
        if len(low):
            hard = low[torch.randint(len(low), (1024,), device=coords.device)]
            work = torch.cat((uniform, hard))
        anchor_rows = torch.cat(
            (
                work,
                weak_anchor[
                    torch.randint(len(weak_anchor), (512,), device=coords.device)
                ],
            )
        )
        compressed_loss = F.relu(
            args.margin - class_margin(readout(approximate[work]), labels[work])
        ).mean()
        anchor_loss = F.relu(
            args.margin
            - class_margin(readout(anchor[anchor_rows]), labels[anchor_rows])
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        (compressed_loss + 3 * anchor_loss).backward()
        optimizer.step()
    if best_state is not None:
        readout.residual.load_state_dict(best_state)
        model[1] = readout.eval().requires_grad_(False)
    return step


def fit(args, config, log):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    root = Path(config["data"])
    train, test = load_worldcover(root, "train"), load_worldcover(root, "test")
    model = HashConfig(**config["model_settings"]).build()
    path = args.source / "model.onnx"
    if config["source_weight_format"] == "mixed-product":
        table = read_product_weights(model, path, config)
    else:
        table = read_bitmap_weights(model, path)
    model.to(device).eval().requires_grad_(False)
    original = table.codes.clone()
    coords, labels = train.coords.to(device), train.targets.to(device)
    target = (margins(model, coords, labels, 16384) * 0.8).clamp(0.001, args.margin)
    weight = model[1][0].weight if args.metric == "decoder" else None
    base, detail, base_ids, detail_ids = fit_books(
        table, args.base_bits, args.detail_bits, weight
    )
    center_rows = base[
        torch.arange(len(base), device=device)[:, None],
        base_ids.reshape(len(base), -1).long(),
    ]
    center_rows = center_rows.flatten(0, 1).int().unflatten(-1, (2, 4))
    center_rows[original.eq(0).all(1)] = -1000
    best = len(labels) + 1
    best_codes, best_ids = table.codes.clone(), detail_ids.clone()
    for step in range(args.code_updates + 1):
        gap = margins(model, coords, labels, 16384)
        low = (gap < target).nonzero().flatten()
        log.log(
            {
                "train/errors_or_ties": int((gap <= 0).sum()),
                "train/low_margin": len(low),
            },
            step,
        )
        if len(low) < best:
            best = len(low)
            best_codes.copy_(table.codes)
            best_ids.copy_(detail_ids)
        if not len(low) or step == args.code_updates or len(low) > 1.15 * best:
            break
        low = low[torch.randperm(len(low), device=device)]
        for part in low.split(512):
            adjust_codes(
                model,
                coords[part],
                labels[part],
                center_rows,
                detail,
                detail_ids,
                target[part],
            )
    table.codes.copy_(best_codes)
    detail_ids.copy_(best_ids)
    readout_steps = (
        improve_readout(model, original, coords, labels, args, log)
        if args.readout_updates
        else 0
    )
    for step in range(args.rounds + 1):
        gap = margins(model, coords, labels, 16384)
        low = (gap < target).nonzero().flatten()
        precise = table.codes.ne(best_codes).unflatten(-1, (2, 4)).any(-1)
        log.log(
            {
                "train/errors_or_ties": int((gap <= 0).sum()),
                "train/high_precision_groups": int(precise.sum()),
            },
            args.code_updates + readout_steps + step,
        )
        if not len(low):
            break
        if step == args.rounds:
            raise RuntimeError("The recovered weights did not reach the margin")
        low = low[torch.randperm(len(low), device=device)]
        for part in low.split(args.repair_batch):
            if step < args.exhaustive_after:
                active = class_margin(model(coords[part]), labels[part]) < target[part]
                part = part[active]
            if len(part):
                restore_groups(
                    model,
                    original,
                    coords[part],
                    labels[part],
                    step >= args.exhaustive_after,
                    4,
                )
    packed = ResidualRows(
        original.cpu(),
        table.scale.cpu(),
        base.cpu(),
        detail.cpu(),
        base_ids.cpu(),
        detail_ids.cpu(),
        precise.cpu(),
        args.stride,
    ).to(device)
    for keys in torch.arange(len(original), device=device).split(131072):
        if not torch.equal(packed.rows(keys).to(torch.int8), table.codes[keys]):
            raise ValueError("Packed residual weights differ from the fitted weights")
    model[0].table = packed
    probe = torch.cat((train.coords[:: len(train) // 129][:129], test.coords[:16]))
    probabilities = nn.Sequential(model, nn.Softmax(dim=1))
    session = export_model(probabilities, log.directory, probe, device, 4, False)
    path = log.directory / "model.onnx"
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"git_commit": config["code_revision"]})
    onnx.save(graph, path)
    archive = log.directory / "submission.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=9) as package:
        package.write(path, path.name)
    metrics = scores(
        log.directory, predict(session, train.coords, 8192), train.targets, None
    )
    providers = {}
    if metrics["final/E"] == 0 and archive.stat().st_size < 6_000_000:
        providers = verify(archive, train, 8192, require_exact=False)
    log.save_json(
        "scores.json",
        {
            "metrics": metrics,
            "code_revision": config["code_revision"],
            "verification": providers,
            "verified_exact_fit_below_limit": len(providers) == 2
            and not any(providers.values())
            and archive.stat().st_size < SIZE_LIMIT,
        },
    )
    log.log(metrics, args.code_updates + readout_steps + step)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--base-bits", choices=(6, 8), type=int, default=8)
    parser.add_argument("--detail-bits", choices=(4, 6, 8), type=int, default=4)
    parser.add_argument("--metric", choices=("euclidean", "decoder"), default="decoder")
    parser.add_argument("--code-updates", type=int, default=18)
    parser.add_argument("--readout-updates", type=int, default=0)
    parser.add_argument("--readout-width", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=130)
    parser.add_argument("--exhaustive-after", type=int, default=110)
    parser.add_argument("--stride", choices=(4, 8, 16), type=int, default=16)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--repair-batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    source_scores = json.loads((args.source / "scores.json").read_text())["metrics"]
    source_format = config["weight_format"]
    product = config.get("product_quantization", {})
    supported = source_format in ("bitmap", "pruned-bitmap") or (
        source_format == "mixed-product"
        and product.get("bits") == 8
        and not product.get("subvector_precision")
    )
    if not supported or source_scores["final/E"] != 0:
        parser.error("Provide a verified exact bitmap or eight-bit row-product field")
    if config["model_settings"]["features"] != 8:
        parser.error("Use an eight-channel field")
    config.update(
        source_run=args.source.name,
        source_weight_format=source_format,
        source_code_revision=config["code_revision"],
        code_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        reference_revision=subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=hashlib.sha256(
            (args.source / "model.onnx").read_bytes()
        ).hexdigest(),
        data=str(Path(os.environ["NEF_DATA_DIR"]).resolve()),
        weight_format="residual-product",
        compression={
            key: value for key, value in vars(args).items() if key != "source"
        },
    )
    signal.signal(signal.SIGTERM, interrupt)
    tag = f"overfitter-hash-residual-b{args.base_bits}-d{args.detail_bits}-s{args.seed}"
    log = RunLog(
        Path(os.environ["NEF_RUN_DIR"]),
        tag,
        config,
        "final/S",
        args.code_updates + args.readout_updates + args.rounds,
        upload=False,
    )
    outcome = "failed"
    try:
        fit(args, config, log)
        outcome = "completed"
    finally:
        log.finish(outcome)
