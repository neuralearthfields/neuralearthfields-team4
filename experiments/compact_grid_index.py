"""Derive redundant sparse row indices from the stored bitmaps on ONNX load."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto
from onnx.helper import make_node
from onnx.numpy_helper import from_array, to_array

from nef.runs_log import RunLog

from .verify_grid_export import score_archive


POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.int32)


def match_array(arrays, expected):
    return [name for name, value in arrays.items()
            if value.dtype == expected.dtype and value.shape == expected.shape
            and np.array_equal(value, expected)]


def compact_index(model):
    graph = model.graph
    arrays = {value.name: to_array(value) for value in graph.initializer}
    prefix = "derived_grid_index_"
    constants = {
        "popcount": POPCOUNT,
        "pages_shape": np.array([-1, 4, 4], dtype=np.int64),
        "flat_shape": np.array([-1], dtype=np.int64),
        "axis_0": np.array(0, dtype=np.int64),
        "axis_1": np.array(1, dtype=np.int64),
        "axes_1": np.array([1], dtype=np.int64),
        "axes_2": np.array([2], dtype=np.int64),
    }
    nodes = []
    regenerated = set()
    for mask, value in arrays.items():
        if not (mask.endswith(".mask") and value.dtype == np.uint8 and value.ndim == 1 and len(value) % 16 == 0):
            continue
        counts = POPCOUNT[value].reshape(-1, 4, 4).sum(axis=2)
        before = (counts.cumsum(axis=1) - counts).astype(np.uint8).flatten()
        counts_by_page = counts.sum(axis=1)
        start = (counts_by_page.cumsum() - counts_by_page).astype(np.int32)
        before_names = [name for name in match_array(arrays, before) if name not in regenerated]
        start_names = [name for name in match_array(arrays, start) if name not in regenerated]
        if not before_names or not start_names:
            continue
        p = f"{prefix}{len(regenerated)}_"
        nodes.extend([
            make_node("Cast", [mask], [p + "mask64"], to=TensorProto.INT64),
            make_node("Gather", [prefix + "popcount", p + "mask64"], [p + "counts"]),
            make_node("Reshape", [p + "counts", prefix + "pages_shape"], [p + "pages"]),
            make_node("ReduceSum", [p + "pages", prefix + "axes_2"], [p + "groups"], keepdims=0),
            make_node("CumSum", [p + "groups", prefix + "axis_1"], [p + "before"], exclusive=1),
            make_node("Cast", [p + "before"], [p + "before8"], to=TensorProto.UINT8),
            make_node("Reshape", [p + "before8", prefix + "flat_shape"], [before_names[0]]),
            make_node("ReduceSum", [p + "groups", prefix + "axes_1"], [p + "page_total"], keepdims=0),
            make_node("CumSum", [p + "page_total", prefix + "axis_0"], [start_names[0]], exclusive=1),
        ])
        for names in (before_names, start_names):
            nodes.extend(make_node("Identity", [names[0]], [name]) for name in names[1:])
            regenerated.update(names)
    if not regenerated:
        raise ValueError("No equivalent sparse row indices were found")

    removed_bytes = sum(arrays[name].nbytes for name in regenerated)
    initializers = [value for value in graph.initializer if value.name not in regenerated]
    initializers.extend(from_array(value, prefix + name) for name, value in constants.items())
    graph.ClearField("initializer")
    graph.initializer.extend(initializers)
    nodes.extend(graph.node)
    graph.ClearField("node")
    graph.node.extend(nodes)
    return len(regenerated), removed_bytes


def main(reference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--track", choices=("overfitter",), required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--zopfli", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    scores = json.loads((args.source / "scores.json").read_text())
    source = json.loads((args.source / "config.json").read_text())
    data = args.data.resolve()
    if (scores.get("verification") != {"CPUExecutionProvider": 0, "CUDAExecutionProvider": 0}
        or scores.get("points") != 5_504_940 or Path(source["data"]).resolve() != data):
        parser.error("The input must be an exact model verified on the same full grid")

    contents = (args.source / "model.onnx").read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = {
        "data": str(data), "track": "overfitter", "split": "full grid",
        "source_run": args.source.name, "source_sha256": digest,
        "previous_code_revision": scores["code_revision"],
        "source_code_revision": revision, "code_revision": revision,
        "reference_revision": subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    log = RunLog(Path(os.environ["NEF_RUN_DIR"]), "overfitter-compact-grid-index",
                 config, "final/S", 1, upload=False)
    outcome = "failed"
    try:
        model = onnx.load_model_from_string(contents)
        count, saved = compact_index(model)
        print(f"Regenerated {count} index arrays from bitmaps, omitting {saved:,} raw bytes", flush=True)
        onnx.helper.set_model_props(model, {"git_commit": revision, "source_onnx_sha256": digest})
        path = log.directory / "model.onnx"
        onnx.save(model, path)
        score_archive(args, config, log, path)
        outcome = "completed"
    finally:
        log.finish(outcome)
