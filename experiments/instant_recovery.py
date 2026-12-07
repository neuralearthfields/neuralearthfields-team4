"""Recover full-grid class margins by updating shared integer grid weights."""

import torch
from nef.int8_refine import refine_readout
from nef.refine import class_margin, margins
from nef.sparse_table import IntegerRows


def project_codes(model, coords, labels, required, limits):
    grid, decoder = model
    table = grid.table
    keys, weights = grid.stencil(coords)
    rows = table.codes[keys].float().requires_grad_()
    features = grid.interpolate(coords, rows * table.scale, weights)
    gap = class_margin(decoder(features), labels)
    (gradient,) = torch.autograd.grad(gap.sum(), rows)
    with torch.no_grad():
        gradient[:, :-3] = 0
        saturated = ((rows >= limits) & (gradient > 0)) | (
            (rows <= -limits) & (gradient < 0)
        )
        gradient.masked_fill_(saturated, 0)
        flat = gradient.flatten(1)
        deficit = (required - gap).clamp_min(0)
        norm = flat.square().sum(1).clamp_min(1e-12)
        increments = (flat * (deficit / norm)[:, None]).round()
        stalled = (deficit > 0) & (increments.abs().amax(1) == 0)
        strongest = flat.abs().argmax(1, keepdim=True)
        increments.scatter_add_(
            1, strongest, stalled[:, None] * flat.gather(1, strongest).sign()
        )
        increments = increments.reshape_as(rows).flatten(0, 2).int()
        changed = increments.ne(0).any(1)
        vertices, inverse = torch.unique(keys.flatten()[changed], return_inverse=True)
        combined = increments.new_zeros((len(vertices), increments.shape[1]))
        combined.index_add_(0, inverse, increments[changed])
        levels = torch.bucketize(vertices, grid.offsets.flatten()[1:], right=True)
        bounds = limits[0, :, 0][levels]
        table.codes[vertices] = (
            (table.codes[vertices].int() + combined).clamp(-bounds, bounds).to(torch.int8)
        )


def polish(model, coords, labels, args, log, start):
    grid = model[0]
    previous = grid.table
    table = IntegerRows(previous.int8(), previous.scale)
    grid.table = table
    model.eval().requires_grad_(False)
    limits = previous.limits.unsqueeze(0)
    best = (len(labels) + 1, len(labels) + 1)
    best_codes = table.codes.clone()
    stagnant = 0
    for sweep in range(args.polish_sweeps + 1):
        gap = margins(model, coords, labels, 16384)
        errors = int((gap <= 0).sum())
        weak = (gap < args.margin).nonzero().flatten()
        quality = (errors, len(weak))
        log.log(
            {"polish/errors_or_ties": errors, "polish/low_margin": len(weak)},
            start + sweep,
        )
        if quality < best:
            best_codes.copy_(table.codes)
            best = quality
            stagnant = 0
        else:
            stagnant += 1
        if not len(weak) or stagnant >= 10 or sweep == args.polish_sweeps:
            break
        if len(weak) > args.polish_limit:
            weak = gap.topk(args.polish_limit, largest=False).indices
        weak = weak[torch.randperm(len(weak), device=coords.device)]
        for indices in weak.split(128):
            with torch.no_grad():
                active = (
                    class_margin(model(coords[indices]), labels[indices]) < args.margin
                )
            indices = indices[active]
            if len(indices):
                project_codes(
                    model, coords[indices], labels[indices], 1.4 * args.margin, limits
                )
    step = start + sweep
    if best[0] <= 512 and best[1]:
        table.codes.copy_(best_codes)
        layer = model[1][-1]
        weights = {name: value.clone() for name, value in layer.state_dict().items()}
        step = refine_readout(
            model, coords, labels, step, step + 4096, 16384, args.margin / 4, log
        )
        gap = margins(model, coords, labels, 16384)
        quality = (int((gap <= 0).sum()), int((gap < args.margin).sum()))
        if quality > best:
            layer.load_state_dict(weights)
    grid.table = previous
    return best_codes, step


def restore_rows(model, exact, coords, labels, exhaustive, base=None):
    grid, decoder = model
    keys, weights = grid.stencil(coords)
    table = grid.table
    if exhaustive:
        chosen = keys.unique()
    else:
        rows = table.codes[keys].float().requires_grad_()
        delta = exact[keys].float() - rows.detach()
        features = grid.interpolate(coords, rows * table.scale, weights)
        logits = decoder(features)
        if base is not None:
            logits = logits + base(coords)
        loss = class_margin(logits, labels).sum()
        (gradient,) = torch.autograd.grad(loss, rows)
        eligible = delta.ne(0).any(-1)
        gain = (gradient * delta).sum(-1).masked_fill(~eligible, -torch.inf)
        best = keys.flatten(1).gather(1, gain.flatten(1).argmax(1, keepdim=True))
        chosen = best[eligible.flatten(1).any(1)].unique()
    table.codes[chosen] = exact[chosen]


def recover_precision(model, exact, coords, labels, boundary, args, log, start):
    grid = model[0]
    previous = grid.table
    grid.table = IntegerRows(exact, previous.scale)
    model.eval().requires_grad_(False)
    source_gap = margins(model, coords, labels, 16384)
    if (source_gap <= 0).any():
        grid.table = previous
        return None, start
    required = (0.8 * source_gap).clamp_max(args.margin)
    limit = (1 << (args.residual_bits - 1)) - 1
    factor = 127 // limit
    base = (exact.float() / factor).round().clamp(-limit, limit).to(torch.int8)
    base[:boundary] = exact[:boundary]
    reduced = base.clone()
    reduced[boundary:] *= factor
    grid.table = IntegerRows(reduced.clone(), previous.scale)
    for iteration in range(args.residual_rounds + 1):
        gap = margins(model, coords, labels, 16384)
        weak = (gap < required).nonzero().flatten()
        fitted = grid.table.codes
        log.log(
            {
                "restore/errors_or_ties": int((gap <= 0).sum()),
                "restore/low_margin": len(weak),
                "restore/precise_rows": int(fitted.ne(reduced).any(1).sum()),
            },
            start + iteration,
        )
        if not len(weak) or iteration == args.residual_rounds:
            break
        exhaustive = iteration >= args.residual_rounds // 2
        for indices in weak.split(1024):
            with torch.no_grad():
                active = class_margin(model(coords[indices]), labels[indices]) < required[indices]
            indices = indices[active]
            if len(indices):
                restore_rows(model, exact, coords[indices], labels[indices], exhaustive)
    grid.table = previous
    return (base, fitted - reduced, fitted, factor), start + iteration
