from copy import deepcopy

import torch
import torch.nn.functional as F

from ._hash_model import (
    CHANNELS,
    RESOLUTIONS,
    SLOTS,
    HashClassifier,
    Int8Rows,
    PackedRows,
)

REPAIR_BATCH = 64
PROJECTION_MARGIN = 0.35


def class_margins(logits, targets):
    correct = targets[:, None]
    rivals = logits.detach().scatter(1, correct, -torch.inf).argmax(dim=1, keepdim=True)
    return (logits.gather(1, correct) - logits.gather(1, rivals)).squeeze(1), rivals[
        :, 0
    ]


@torch.no_grad()
def scan(model, coords, targets, batch_size):
    return torch.cat(
        [
            class_margins(model(points), labels)[0]
            for points, labels in zip(
                coords.split(batch_size), targets.split(batch_size), strict=True
            )
        ]
    )


def weakest(margins, threshold, limit):
    low = (margins < threshold).nonzero().flatten()
    if len(low) > limit:
        low = low[margins[low].topk(limit, largest=False).indices]
    return low[margins[low].argsort()]


def tune_float(model, coords, targets, trial):
    batch_size = trial.batch_size
    hard_count = max(1, round(0.05 * batch_size))
    optimizer = trial.optimizer(model.parameters(), lr=3e-4)
    model.train()
    for steps, rate in ((20_000, 3e-4), (10_000, 1e-4)):
        optimizer.param_groups[0]["lr"] = rate
        for step in range(steps):
            if step % 1000 == 0:
                margins = scan(model, coords, targets, trial.prediction_batch_size)
                hard = margins.topk(min(4096, len(margins)), largest=False).indices
                print(
                    f"Float32 LR {rate:g}, step {step:,}/{steps:,}, "
                    f"{int((margins <= 0).sum()):,} nonpositive margins",
                    flush=True,
                )
            uniform = torch.randint(
                len(coords), (batch_size - hard_count,), device=coords.device
            )
            difficult = hard[
                torch.randint(len(hard), (hard_count,), device=coords.device)
            ]
            indices = torch.cat((uniform, difficult))
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(coords[indices]), targets[indices]).backward()
            optimizer.step()


def row_gradients(model, weights, rows, targets):
    with torch.enable_grad():
        rows = rows.detach().requires_grad_()
        features = rows
        if isinstance(model.rows, Int8Rows):
            features = rows * model.rows.scale[:, None, :]
        logits = model.decoder(model.interpolate(features, weights))
        margins, _ = class_margins(logits, targets)
        (gradients,) = torch.autograd.grad(margins.sum(), rows)
    return margins.detach(), gradients


@torch.no_grad()
def project_rows(model, coords, targets, finest=None):
    keys, weights = model.stencil(coords)
    quantized = isinstance(model.rows, Int8Rows)
    table = model.rows.codes if quantized else model.rows.weight
    margins, gradient = row_gradients(model, weights, table[keys].float(), targets)
    if finest is not None:
        keys, gradient = keys[:, -finest:], gradient[:, -finest:]
    norm = gradient.square().flatten(1).sum(dim=1).clamp_min(1e-12)
    step = (PROJECTION_MARGIN - margins).clamp_min(0) / norm
    delta = gradient * step[:, None, None, None]
    if quantized:
        delta = delta.round()

    unique, inverse = keys.flatten().unique(return_inverse=True)
    updates = delta.new_zeros(len(unique), CHANNELS)
    updates.index_add_(0, inverse, delta.reshape(-1, CHANNELS))
    if quantized:
        table[unique] = (
            (table[unique].float() + updates).clamp_(-127, 127).to(torch.int8)
        )
    else:
        table.index_add_(0, unique, updates)


@torch.no_grad()
def fit_exact_int8(model, coords, targets, trial):
    batch_size = trial.prediction_batch_size
    model.eval().requires_grad_(False)
    # Each window prioritizes the current weakest points across the grid.
    float_threshold = PROJECTION_MARGIN - 1e-4
    for window in range(100):
        margins = scan(model, coords, targets, batch_size)
        low = weakest(margins, float_threshold, 4096)
        if not len(low):
            break
        if window % 10 == 0:
            print(
                f"Float32 projection window {window + 1}, "
                f"{int((margins < float_threshold).sum()):,} margins below the target",
                flush=True,
            )
        for batch in low.split(REPAIR_BATCH):
            project_rows(model, coords[batch], targets[batch])

    dense = HashClassifier(Int8Rows.quantize(model.rows.weight), model.decoder).to(
        coords.device
    )
    updates = 0
    while True:
        margins = scan(dense, coords, targets, batch_size)
        low = weakest(margins, 0.15, 4096)
        if not len(low) or updates >= 16:
            break
        for batch in low.split(REPAIR_BATCH)[: 16 - updates]:
            project_rows(dense, coords[batch], targets[batch], finest=3)
            updates += 1

    hidden = dense.decoder[:-1]
    head = dense.decoder[-1]
    for window in range(256):
        if not len(low):
            return dense
        if window % 10 == 0:
            print(
                f"INT8 decoder repair window {window + 1}, "
                f"{int((margins < 0.15).sum()):,} margins below 0.15",
                flush=True,
            )
        keys, weights = dense.stencil(coords[low])
        features = hidden(dense.interpolate(dense.rows(keys), weights))
        labels = targets[low]
        for _ in range(min(REPAIR_BATCH, len(low))):
            margin, rivals = class_margins(head(features), labels)
            index = margin.argmin().view(1)
            feature = features[index]
            step = (PROJECTION_MARGIN - margin[index]).clamp_min(0) / (
                2 * (feature.square().sum() + 1)
            )
            classes = torch.cat((labels[index], rivals[index]))
            shifts = torch.cat((step, -step))
            head.weight.index_add_(0, classes, shifts[:, None] * feature)
            head.bias.index_add_(0, classes, shifts)
        margins = scan(dense, coords, targets, batch_size)
        low = weakest(margins, 0.15, 4096)
    if len(low):
        raise RuntimeError(
            f"INT8 repair left {int((margins < 0.15).sum()):,} margins below 0.15"
        )
    return dense


@torch.no_grad()
def recover(
    model, exact_codes, coords, targets, batch_size, greedy, passes, eligible=None
):
    codes = model.rows.codes
    for pass_number in range(passes + 1):
        low = (scan(model, coords, targets, batch_size) < 0.03).nonzero().flatten()
        if not len(low):
            return True
        if pass_number == passes:
            return False
        restore = torch.zeros(len(codes), dtype=torch.bool, device=codes.device)
        for batch in low.split(batch_size):
            keys, weights = model.stencil(coords[batch])
            if pass_number >= greedy:
                restore.index_fill_(0, keys.flatten(), True)
                continue
            current = codes[keys].float()
            change = exact_codes[keys].float() - current
            _, gradient = row_gradients(model, weights, current, targets[batch])
            gains = (gradient * change).sum(dim=-1)
            missing = change.ne(0).any(dim=-1)
            if eligible is not None:
                missing &= eligible[keys]
            gains = gains.masked_fill(~missing, -torch.inf).flatten(1)
            best = gains.argmax(dim=1, keepdim=True)
            chosen = keys.flatten(1).gather(1, best)[gains.gather(1, best).isfinite()]
            restore.index_fill_(0, chosen, True)
        if eligible is not None:
            restore &= eligible
        keys = restore.nonzero().flatten()
        if not len(keys):
            return False
        codes[keys] = exact_codes[keys]
    return False


@torch.no_grad()
def prune(model, exact_codes, coords, targets, batch_size):
    codes = model.rows.codes.view(len(RESOLUTIONS), SLOTS, CHANNELS)
    norms = model.decoder[0].weight.square().sum(dim=0).view(len(RESOLUTIONS), CHANNELS)
    for level, rows in enumerate(codes):
        occupied = rows.ne(0).any(dim=1).nonzero().flatten()
        weight = model.rows.scale[level].square() * norms[level]
        scores = (rows[occupied].float().square() * weight).sum(dim=1)
        remove = scores.argsort(stable=True)[: int(0.98 * len(occupied))]
        rows[occupied[remove]] = 0
    if not recover(
        model, exact_codes, coords, targets, batch_size, greedy=9, passes=18
    ):
        raise RuntimeError("Importance pruning failed to restore the full-grid margin")


@torch.no_grad()
def prune_smaller(model, exact_codes, coords, targets, batch_size):
    codes = model.rows.codes
    rng = torch.Generator().manual_seed(1)
    for cycle in range(6):
        for level in reversed(range(len(RESOLUTIONS))):
            start = level * SLOTS
            occupied = codes[start : start + SLOTS].ne(0).any(dim=1).nonzero().flatten()
            count = int(0.65 * len(occupied))
            if not count:
                continue
            order = torch.randperm(len(occupied), generator=rng)[:count].to(
                codes.device
            )
            removed = occupied[order] + start
            eligible = torch.zeros(len(codes), dtype=torch.bool, device=codes.device)
            eligible[removed] = True
            codes[removed] = 0
            if not recover(
                model, exact_codes, coords, targets, batch_size, 2, 8, eligible
            ):
                codes[removed] = exact_codes[removed]
                print(
                    f"Restored proposal for cycle {cycle + 1}, resolution {RESOLUTIONS[level]}",
                    flush=True,
                )
        print(f"Completed smaller pruning cycle {cycle + 1}/6", flush=True)


def prepare_submissions(model, trial, train_data, device, directory):
    coords = train_data.coords.to(device)
    targets = train_data.targets.to(device)
    tune_float(model, coords, targets, trial)
    dense = fit_exact_int8(model, coords, targets, trial)
    torch.save(dense.state_dict(), directory / "dense_int8.pt")
    exact_codes = dense.rows.codes
    candidate = HashClassifier(
        Int8Rows(exact_codes.clone(), dense.rows.scale), dense.decoder
    ).to(device)
    for name, compress in (("", prune), ("smaller", prune_smaller)):
        candidate.rows.codes.copy_(exact_codes)
        compress(candidate, exact_codes, coords, targets, trial.prediction_batch_size)
        yield (
            name,
            HashClassifier(PackedRows(candidate.rows), deepcopy(dense.decoder).cpu()),
        )
