import csv
from html import escape

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from ._data import NUM_CLASSES, WORLDCOVER


def plot_history(directory):
    with (directory / "metrics.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    fig = Figure(figsize=(10, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, metric in zip(axes, ("loss", "accuracy"), strict=True):
        for split, label in (("train", "Training"), ("val", "Held-out")):
            key = f"{split}_{metric}"
            values = [
                (int(row["step"]), float(row[key])) for row in history if row[key]
            ]
            steps, scores = zip(*values, strict=True)
            ax.plot(steps, scores, label=label, marker="o", markersize=2)
        ax.set(xlabel="Training step", ylabel=metric.capitalize())
        ax.grid(alpha=0.25)
    axes[0].legend()
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(directory / "training.png", dpi=140, backend="agg")


def plot_predictions(
    directory, train_data, test_data, train_predictions, test_predictions
):
    cmap = ListedColormap([color for _, color in WORLDCOVER.values()])
    cmap.set_bad("#dbe7f3")
    fig = Figure(figsize=(14, 9), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.15)
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    coords = train_data.coords.numpy()
    cols = ((coords[:, 0] + 180) * 10).astype(np.int32).clip(0, 3599)
    rows = ((90 - coords[:, 1]) * 10).astype(np.int32).clip(0, 1799)
    for ax, values, title in zip(
        axes[0],
        (train_data.targets, train_predictions),
        ("Training ground truth", "Training predictions"),
        strict=True,
    ):
        image = np.full((1800, 3600), -1, dtype=np.int8)
        image[rows, cols] = values.numpy()
        ax.imshow(
            np.ma.masked_less(image, 0),
            cmap=cmap,
            vmin=-0.5,
            vmax=NUM_CLASSES - 0.5,
            extent=(-180, 180, -90, 90),
            interpolation="nearest",
        )
        ax.set_title(title)
    for ax, values, title in zip(
        axes[1],
        (test_data.targets, test_predictions),
        ("Held-out ground truth", "Held-out predictions"),
        strict=True,
    ):
        ax.set_facecolor("#dbe7f3")
        ax.scatter(
            *test_data.coords.T,
            c=values.numpy(),
            cmap=cmap,
            s=5,
            vmin=-0.5,
            vmax=NUM_CLASSES - 0.5,
            linewidths=0,
        )
        ax.set(title=title, xlim=(-180, 180), ylim=(-90, 90), aspect="equal")
    for ax in axes[1]:
        ax.set_xlabel("Longitude")
    for ax in axes[:, 0]:
        ax.set_ylabel("Latitude")
    handles = [Patch(color=color, label=name) for name, color in WORLDCOVER.values()]
    fig.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False)
    fig.savefig(directory / "predictions.png", dpi=140, backend="agg")


def write_report(directory, label, device, scores, shared_training=False):
    references = scores["references"]
    rows = [
        (
            "Local overfitter score estimate",
            f"{scores['overfitter_score_estimate']:,.6f}",
        ),
        (
            "Training mistakes",
            f"{scores['train_errors']:,} / {scores['train_points']:,}",
        ),
        ("Training accuracy", f"{scores['train_accuracy']:.2%}"),
        ("Submission size", f"{scores['submission_size_mb']:.6f} MB"),
        ("ONNX stored values", f"{scores['onnx_stored_values']:,}"),
        ("Notebook efficiency score", f"{scores['notebook_efficiency_score']:,}"),
        ("Local interpolator accuracy", f"{scores['interpolator_accuracy']:.2%}"),
        (
            "Held-out mistakes",
            f"{scores['heldout_errors']:,} / {scores['heldout_points']:,}",
        ),
        (
            "Majority-class training accuracy",
            f"{references['majority_train_accuracy']:.2%}",
        ),
        (
            "Majority-class held-out accuracy",
            f"{references['majority_heldout_accuracy']:.2%}",
        ),
        (
            "Majority-class notebook score",
            f"{references['majority_notebook_efficiency_score']:,}",
        ),
        (
            "Full-lookup notebook score",
            f"{references['full_lookup_notebook_efficiency_score']:,}",
        ),
    ]
    if "nearest_neighbour_heldout_accuracy" in references:
        rows.append(
            (
                "1-nearest-neighbour held-out accuracy",
                f"{references['nearest_neighbour_heldout_accuracy']:.2%}",
            )
        )
    verification = scores.get("onnx_verification")
    if verification is not None:
        rows.append(("Submission ZIP", f"{scores['submission_bytes']:,} bytes"))
        rows.append(
            ("ONNX acceptance", "Passed" if verification["passed"] else "Failed")
        )
        if "error" in verification:
            rows.append(("ONNX Runtime", verification["error"]))
        for provider, result in verification["providers"].items():
            if "error" in result:
                rows.append((provider, result["error"]))
                continue
            rows.extend(
                [
                    (f"{provider} training errors", f"{result['train_errors']:,}"),
                    (
                        f"{provider} held-out accuracy",
                        f"{result['heldout_accuracy']:.2%}",
                    ),
                    (
                        f"{provider} logit parity",
                        "Passed" if result["logit_parity"] else "Failed",
                    ),
                ]
            )
    table = "\n".join(
        f'<tr><th scope="row">{escape(name)}</th><td>{escape(value)}</td></tr>'
        for name, value in rows
    )
    training = "../" if shared_training else ""
    (directory / "report.html").write_text(
        f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(label)} · {escape(directory.name)}</title>
<style>
  body {{ font: 1rem/1.5 system-ui, sans-serif; color: #17273a; margin: 2rem auto; padding: 0 1rem; max-width: 70rem; }}
  h2 {{ margin-top: 2rem; }}
  table {{ border-collapse: collapse; width: min(100%, 42rem); }}
  th, td {{ border-bottom: 1px solid #d5dde5; padding: .5rem; }}
  th {{ text-align: left; font-weight: 500; }}
  td {{ text-align: right; font-variant-numeric: tabular-nums; }}
  img {{ display: block; width: 100%; height: auto; }}
  a {{ color: #14528a; }}
</style>
<h1>{escape(label)}</h1>
<p>{escape(directory.name)} · {escape(device)}</p>
<h2>Scores</h2>
<table>{table}</table>
<p>The local overfitter estimate adds squared training mistakes to the ZIP size in decimal MB.
The notebook score uses the ONNX stored-value count in place of size.
Scoring uses PyTorch predictions. The interpolator accuracy uses the starter held-out parquet.</p>
<h2>Training</h2>
<p>{scores["training_seconds"]:.1f} s · {scores["training_steps_per_second"]:.1f} steps/s</p>
<img src="{training}training.png" alt="Training and held-out loss and accuracy by step">
<h2>Predictions</h2>
<img src="predictions.png" alt="WorldCover ground truth and predictions for training and held-out locations">
<h2>Run files</h2>
<p><a href="scores.json">Scores</a> · <a href="{training}config.json">Settings</a> ·
<a href="{training}metrics.csv">Training metrics</a> · <a href="predictions.npz">Prediction arrays</a> ·
<a href="model.pt">Checkpoint</a> · <a href="submission.zip">ONNX submission</a></p>
</html>
""",
        encoding="utf-8",
    )
