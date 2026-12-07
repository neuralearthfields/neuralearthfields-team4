from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain, islice, repeat
from math import cos, pi

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Trial:
    label: str
    build_model: Callable[[], nn.Module]
    train_steps: int = 5_000
    batch_size: int = 4096
    eval_every: int = 250
    log_every: int = 50
    learning_rate: float = 1e-3
    seed: int = 0
    prediction_batch_size: int = 32_768
    external_weights: bool = False
    optimizer: Callable[..., torch.optim.Optimizer] = torch.optim.Adam
    loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = F.cross_entropy
    bfloat16: bool = False
    decay_start: int | None = None
    prepare_submissions: Callable | None = None
    data_on_gpu: bool = True


@torch.inference_mode()
def validation_metrics(model, batches, loss_fn, device):
    totals = torch.zeros(2, device=device)
    model.eval()
    for coords, targets in batches:
        targets = targets.to(device, non_blocking=True)
        logits = model(coords.to(device, non_blocking=True))
        totals[0] += loss_fn(logits, targets) * len(targets)
        totals[1] += (logits.argmax(dim=1) == targets).sum()
    model.train()
    return (totals / len(batches.targets)).tolist()


def train(model, trial, train_batches, test_batches, device, log):
    optimizer = trial.optimizer(model.parameters(), lr=trial.learning_rate)
    loss_fn = trial.loss.to(device) if isinstance(trial.loss, nn.Module) else trial.loss
    batches = islice(chain.from_iterable(repeat(train_batches)), trial.train_steps)
    totals = torch.zeros(2, device=device)
    count = 0
    model.train()

    for step, (coords, targets) in enumerate(batches, start=1):
        coords = coords.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if trial.decay_start is not None and step > trial.decay_start:
            length = trial.train_steps - trial.decay_start
            progress = (step - trial.decay_start - 1) / max(1, length - 1)
            optimizer.param_groups[0]["lr"] = (
                trial.learning_rate * (1 + cos(pi * progress)) / 2
            )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=trial.bfloat16):
            logits = model(coords)
            loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()

        totals[0] += loss.detach() * len(targets)
        totals[1] += (logits.detach().argmax(dim=1) == targets).sum()
        count += len(targets)
        validate = step % trial.eval_every == 0 or step == trial.train_steps
        if step % trial.log_every == 0 or validate:
            train_loss, train_accuracy = (totals / count).tolist()
            row = {
                "step": step,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
            }
            totals.zero_()
            count = 0
            status = f"Step {step:,}/{trial.train_steps:,}  train loss {train_loss:.4f}"
            if validate:
                val_loss, val_accuracy = validation_metrics(
                    model, test_batches, loss_fn, device
                )
                row.update(val_loss=val_loss, val_accuracy=val_accuracy)
                status += f"  held-out accuracy {val_accuracy:.2%}"
            log.writerow(row)
            print(status, flush=True)
