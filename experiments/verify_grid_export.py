"""Score serialized probabilities from exact-start compression on both providers."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import onnx
import torch
from nef.data import load_worldcover
from nef.export import load_session
from nef.runs_log import RunLog
from nef.score import scores

from .implicit_overfitter import SIZE_LIMIT


def predict_probabilities(path, data, device, args):
    session = load_session(path, torch.device(device), args.threads)
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"ONNX Runtime did not initialize {provider}")
    session.disable_fallback()
    predictions = []
    negative = 0
    probability_error = 0.0
    for batch in data.coords.split(args.batch_size):
        probabilities = session.run(["logits"], {"coords": batch.numpy()})[0]
        if probabilities.shape != (len(batch), 11) or not np.isfinite(probabilities).all():
            raise ValueError(f"Invalid class probabilities from {provider}")
        negative += int((probabilities < 0).sum())
        probability_error = max(
            probability_error, np.abs(probabilities.sum(1) - 1).max().item()
        )
        predictions.append(torch.from_numpy(probabilities.argmax(1)))
    if negative or probability_error > 1e-5:
        raise ValueError(f"Invalid probability normalization from {provider}")
    return provider, torch.cat(predictions), probability_error


def run(args, config, log):
    torch.set_num_threads(args.threads)
    source = args.source / "model.onnx"
    graph = onnx.load(source, load_external_data=False)
    if graph.functions or graph.training_info or any(
        node.domain not in ("", "ai.onnx") for node in graph.graph.node
    ):
        raise ValueError("An ONNX archive must contain only standard inference operators")
    if any(item.data_location == onnx.TensorProto.EXTERNAL for item in graph.graph.initializer):
        raise ValueError("Expected a self-contained ONNX export")
    onnx.helper.set_model_props(graph, {
        "git_commit": config["source_code_revision"],
        "verification_git_commit": config["code_revision"],
        "source_onnx_sha256": config["source_sha256"],
    })
    path = log.directory / "model.onnx"
    onnx.save(graph, path)
    score_archive(args, config, log, path)


def score_archive(args, config, log, path, step=1, source_archive=None):
    onnx.checker.check_model(str(path))
    archive = log.directory / "submission.zip"
    if source_archive is not None:
        shutil.copyfile(source_archive, archive)
    elif getattr(args, "zopfli", False):
        with archive.open("wb") as handle:
            subprocess.run(
                ["pigz", "--zip", "-11", "-p", "2", "--no-time", "--stdout", path.name],
                cwd=path.parent, stdout=handle, check=True,
            )
    else:
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=9) as package:
            package.write(path, path.name)
    with ZipFile(archive) as package:
        if package.read(path.name) != path.read_bytes():
            raise ValueError("The archived ONNX differs from the model being verified")
    data = load_worldcover(args.data, "train")
    verification = {}
    normalization = {}
    devices = ("cpu",) if getattr(args, "cpu_only", False) else ("cuda", "cpu")
    for device in devices:
        provider, predicted, error = predict_probabilities(path, data, device, args)
        if not verification:
            metrics = scores(log.directory, predicted, data.targets, None)
        verification[provider] = int((predicted != data.targets).sum())
        normalization[provider] = error
        print(f"{provider}: E={verification[provider]:,} on all {len(data):,} points", flush=True)
    log.save_json("scores.json", {
        "metrics": metrics,
        "verification": verification,
        "maximum_probability_sum_error": normalization,
        "points": len(data),
        "zip_bytes": archive.stat().st_size,
        "code_revision": config["source_code_revision"],
        "verification_code_revision": config["code_revision"],
        "verified_exact_fit_below_limit": (
            len(verification) == 2 and not any(verification.values())
            and archive.stat().st_size < SIZE_LIMIT
        ),
    })
    log.log(metrics, step)


def record_repack(args, config, log):
    verified = json.loads((args.source / "scores.json").read_text())
    if verified.get("verification") != {"CPUExecutionProvider": 0, "CUDAExecutionProvider": 0}:
        raise ValueError("The original archive must have passed both providers")
    if verified.get("points") != 5_504_940 or verified["metrics"]["final/E"] != 0:
        raise ValueError("The original verification must cover the full training grid")

    model = (args.source / "model.onnx").read_bytes()
    destination = log.directory / "submission.zip"
    shutil.copyfile(args.repacked, destination)
    for path in (args.source / "submission.zip", destination):
        with ZipFile(path) as archive:
            if archive.namelist() != ["model.onnx"] or archive.read("model.onnx") != model:
                raise ValueError(f"The archive {path.name} does not contain the verified ONNX")
    (log.directory / "model.onnx").write_bytes(model)
    size = destination.stat().st_size
    metrics = verified["metrics"] | {
        "final/size_mb": size / 1e6,
        "final/S_space_zip": size / 1e6,
        "final/zip_bytes": size,
    }
    result = verified | {
        "metrics": metrics,
        "zip_bytes": size,
        "verified_exact_fit_below_limit": size < SIZE_LIMIT,
        "source_run": args.source.name,
        "source_onnx_sha256": hashlib.sha256(model).hexdigest(),
        "repack_verification_revision": config["code_revision"],
    }
    log.save_json("scores.json", result)
    log.log(metrics, 1)


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    configured_data = os.environ.get("NEF_DATA_DIR")
    parser.add_argument("--track", choices=("overfitter",), default="overfitter")
    parser.add_argument("--data", type=Path, default=configured_data, required=not configured_data)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8192)
    source_type = parser.add_mutually_exclusive_group()
    source_type.add_argument("--repacked", type=Path)
    source_type.add_argument("--cpu-preview", action="store_true")
    args = parser.parse_args()
    source = json.loads((args.source / "config.json").read_text())
    if Path(source["data"]).resolve() != args.data.resolve():
        parser.error("Choose an export from the same training grid")
    if args.repacked:
        if source.get("track") != "overfitter" or source.get("split") != "full grid":
            parser.error("Choose an already verified full-grid archive")
    elif args.cpu_preview:
        proof = json.loads((args.source / "scores.json").read_text())
        if proof.get("points") != 5_504_940 or proof.get("verification", {}).get("CPUExecutionProvider") != 0:
            parser.error("Choose an archive with a completed zero-error CPU result")
    else:
        history = [json.loads(line) for line in (args.source / "metrics.jsonl").read_text().splitlines()]
        if source.get("weight_format") != "instant-additive-grid" or history[-1].get(
            "restore/errors_or_ties"
        ) != 0:
            parser.error("Choose a zero-error exact-start export")
    with (args.source / "model.onnx").open("rb") as exported:
        checksum = hashlib.file_digest(exported, "sha256").hexdigest()
    config = {
        "source_run": args.source.name,
        "source_code_revision": (
            source["source_code_revision"] if args.repacked else source["code_revision"]
        ),
        "source_sha256": checksum,
        "data": str(args.data.resolve()),
        "track": "overfitter",
        "split": "full grid",
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "reference_revision": subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    if args.repacked:
        tag = "overfitter-hashgrid-repack"
    elif args.cpu_preview:
        tag = "overfitter-hashgrid-verify-preview"
    else:
        tag = f"overfitter-hashgrid-verify-q{source['bits']}"
    log = RunLog(Path(os.environ["NEF_RUN_DIR"]), tag, config, "final/S", 1, upload=False)
    outcome = "failed"
    try:
        if args.repacked:
            record_repack(args, config, log)
        elif args.cpu_preview:
            path = log.directory / "model.onnx"
            shutil.copyfile(args.source / "model.onnx", path)
            score_archive(args, config, log, path, source_archive=args.source / "submission.zip")
        else:
            run(args, config, log)
        outcome = "completed"
    finally:
        log.finish(outcome)
