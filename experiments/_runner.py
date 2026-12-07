import csv
import json
from dataclasses import fields, replace
from datetime import UTC, datetime
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch

from ._data import PointBatches, WorldCoverDataset
from ._evaluation import (
    export_submission,
    nearest_neighbour,
    predict,
    save_predictions,
    score_predictions,
    verify_submission,
)
from ._report import plot_history, plot_predictions, write_report
from ._training import train

METRIC_COLUMNS = ("step", "train_loss", "train_accuracy", "val_loss", "val_accuracy")


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Use a GPU allocation or pass --device cpu."
        )
    trial = import_module(f".{args.trial}", package=__package__).TRIAL
    if trial.prepare_submissions is not None and find_spec("onnxruntime") is None:
        raise SystemExit("Install onnxruntime-gpu to run the submission checks.")
    if args.steps is not None:
        trial = replace(trial, train_steps=args.steps)
    if args.no_data_on_gpu:
        trial = replace(trial, data_on_gpu=False)
    for key in (
        "train_steps",
        "batch_size",
        "eval_every",
        "log_every",
        "prediction_batch_size",
    ):
        if getattr(trial, key) < 1:
            raise SystemExit(f"{args.trial}: {key} must be positive")

    started = datetime.now(UTC)
    trial_directory = args.output.resolve() / args.trial
    trial_directory.mkdir(parents=True, exist_ok=True)
    directory = Path(
        mkdtemp(prefix=started.strftime("%Y%m%dT%H%M%SZ-"), dir=trial_directory)
    )
    device_label = (
        f"{device} ({torch.cuda.get_device_name(device)})"
        if device.type == "cuda"
        else str(device)
    )
    print(f"{trial.label} on {device_label}\nRun directory: {directory}", flush=True)

    data_directory = args.data.resolve()
    train_data = WorldCoverDataset(data_directory / "worldcover_train.parquet")
    test_data = WorldCoverDataset(data_directory / "worldcover_test.parquet")
    storage_device = device if trial.data_on_gpu else torch.device("cpu")
    print(
        f"{len(train_data):,} training points, {len(test_data):,} held-out points. "
        f"Batch storage: {storage_device}.",
        flush=True,
    )
    settings = {}
    for field in fields(trial):
        value = getattr(trial, field.name)
        if callable(value):
            value_type = type(value)
            module = getattr(value, "__module__", value_type.__module__)
            name = getattr(value, "__qualname__", value_type.__qualname__)
            value = f"{module}.{name}"
        settings[field.name] = value
    config = {
        **settings,
        "trial": args.trial,
        "started_at": started.isoformat(),
        "device": device_label,
        "batch_storage_device": str(storage_device),
        "data_directory": str(data_directory),
        "nearest_neighbour": args.nearest_neighbour,
    }
    write_json(directory / "config.json", config)

    torch.manual_seed(trial.seed)
    torch.set_float32_matmul_precision("high")
    model = trial.build_model().to(device)
    train_batches = PointBatches(
        train_data, trial.batch_size, storage_device, shuffle=True
    )
    test_batches = PointBatches(test_data, trial.batch_size, storage_device)
    print(
        f"{sum(p.numel() for p in model.parameters()):,} model parameters", flush=True
    )
    with (directory / "metrics.csv").open("w", newline="", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        start = perf_counter()
        train(model, trial, train_batches, test_batches, device, writer)
        training_seconds = perf_counter() - start
    steps_per_second = trial.train_steps / training_seconds
    print(
        f"Training took {training_seconds:.1f} s at {steps_per_second:.1f} steps/s",
        flush=True,
    )
    prediction_coords = train_batches.coords, test_batches.coords
    del train_batches, test_batches
    model.eval()
    plot_history(directory)
    torch.set_float32_matmul_precision("highest")
    if trial.prepare_submissions is None:
        submissions = [("", model)]
    else:
        submissions = trial.prepare_submissions(
            model, trial, train_data, device, directory
        )

    reference = None
    if args.nearest_neighbour:
        print("Scoring the 1-nearest-neighbour reference", flush=True)
        predictions = nearest_neighbour(train_data, test_data, device)
        reference = int((predictions == test_data.targets).sum()) / len(test_data)

    accepted = True
    for variant, submission_model in submissions:
        destination = directory / variant
        destination.mkdir(exist_ok=True)
        label = f"{trial.label} (smaller variant)" if variant else trial.label
        scores = evaluate(
            submission_model,
            trial,
            train_data,
            test_data,
            device,
            destination,
            reference,
            prediction_coords=prediction_coords,
        )
        scores.update(
            training_seconds=training_seconds,
            training_steps_per_second=steps_per_second,
        )
        write_json(destination / "scores.json", scores)
        write_report(
            destination, label, device_label, scores, shared_training=bool(variant)
        )
        accepted &= scores.get("onnx_verification", {}).get("passed", True)
        print(
            f"{label}\n"
            f"Train accuracy {scores['train_accuracy']:.2%} ({scores['train_errors']:,} mistakes)\n"
            f"Held-out accuracy {scores['interpolator_accuracy']:.2%}\n"
            f"Local overfitter score {scores['overfitter_score_estimate']:,.6f}\n"
            f"ZIP size {scores['submission_bytes']:,} bytes\n"
            f"Report: {destination / 'report.html'}",
            flush=True,
        )
    if not accepted:
        raise SystemExit("The compact submission did not pass all ONNX Runtime checks.")


def evaluate(
    model,
    trial,
    train_data,
    test_data,
    device,
    directory,
    reference,
    *,
    prediction_coords,
):
    model.to(device).eval()
    torch.save(model.state_dict(), directory / "model.pt")
    print("Scoring the training and held-out predictions", flush=True)
    train_coords, test_coords = prediction_coords
    train_predictions = predict(
        model, train_coords, device, trial.prediction_batch_size
    )
    test_predictions = predict(model, test_coords, device, trial.prediction_batch_size)
    save_predictions(directory, train_predictions, test_predictions)
    plot_predictions(
        directory, train_data, test_data, train_predictions, test_predictions
    )

    print("Exporting the ONNX submission", flush=True)
    stored_values, submission_bytes = export_submission(
        model, directory, trial.external_weights
    )
    scores = score_predictions(
        train_data,
        test_data,
        train_predictions,
        test_predictions,
        stored_values,
        submission_bytes,
    )
    if reference is not None:
        scores["references"]["nearest_neighbour_heldout_accuracy"] = reference
    if trial.prepare_submissions is not None:
        scores["onnx_verification"] = verify_submission(
            directory / "submission.zip",
            model,
            train_data,
            test_data,
            trial.prediction_batch_size,
        )
    return scores


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
