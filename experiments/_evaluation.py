import math
import zipfile

import numpy as np
import onnx
import torch

from ._data import CLASS_CODES


def export_submission(model, directory, external_weights):
    model_path = directory / "model.onnx"
    program = torch.onnx.export(
        model.cpu().eval(),
        (torch.zeros(2, 2),),
        input_names=["coords"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        dynamo=True,
        external_data=external_weights,
    )
    program.save(model_path, external_data=external_weights)
    onnx.checker.check_model(str(model_path))
    graph = onnx.load(model_path, load_external_data=False).graph
    tensors = list(graph.initializer) + [
        attr.t
        for node in graph.node
        for attr in node.attribute
        if attr.type == onnx.AttributeProto.TENSOR
    ]
    stored_values = sum(math.prod(tensor.dims) for tensor in tensors)

    submission = directory / "submission.zip"
    with zipfile.ZipFile(submission, "w", zipfile.ZIP_STORED) as archive:
        archive.write(model_path, model_path.name)
        weights = directory / "model.onnx.data"
        if weights.is_file():
            archive.write(weights, weights.name)
    return stored_values, submission.stat().st_size


@torch.inference_mode()
def verify_submission(submission, model, train_data, test_data, batch_size):
    results = {}
    verification = {"passed": False, "providers": results}
    try:
        import onnxruntime as ort
    except ImportError as error:
        verification["error"] = f"ONNX Runtime is required: {error}"
        print(verification["error"], flush=True)
        return verification

    with zipfile.ZipFile(submission) as archive:
        members = archive.infolist()
        if (
            len(members) != 1
            or members[0].filename != "model.onnx"
            or members[0].compress_type != zipfile.ZIP_STORED
        ):
            raise ValueError(
                "Expected a single uncompressed model.onnx at the ZIP root"
            )
        serialized = archive.read(members[0])

    boundary = torch.tensor(
        [
            [0, 90],
            [180, 90],
            [-180, -90],
            [0, -90],
            [-180, 0],
            [180, 0],
            [-179.999, 45],
            [179.999, -45],
        ],
        dtype=torch.float32,
    )
    probes = torch.cat((boundary, train_data.coords[:16], test_data.coords[:16]))
    expected = model(probes).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        print(f"Verifying ONNX on {provider}", flush=True)
        try:
            if provider not in ort.get_available_providers():
                raise RuntimeError(f"{provider} is unavailable")
            providers = [provider]
            if provider == "CUDAExecutionProvider":
                providers = [(provider, {"use_tf32": "0"}), "CPUExecutionProvider"]
            session = ort.InferenceSession(
                serialized, sess_options=options, providers=providers
            )
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"ONNX Runtime did not initialize {provider}")
            if (
                provider == "CUDAExecutionProvider"
                and session.get_provider_options()[provider].get("use_tf32") != "0"
            ):
                raise RuntimeError("ONNX Runtime did not disable CUDA TF32")
            session.disable_fallback()

            def infer(coords, session=session):
                return session.run(["logits"], {"coords": coords.numpy()})[0]

            logits = infer(probes)
            singleton = infer(probes[:1])
            if logits.shape != expected.shape or singleton.shape != (
                1,
                len(CLASS_CODES),
            ):
                raise ValueError("ONNX logits have an unexpected shape")
            if logits.dtype != np.float32 or singleton.dtype != np.float32:
                raise ValueError("ONNX logits must be float32")
            parity = bool(
                np.allclose(logits, expected, rtol=2e-4, atol=2e-3)
                and np.allclose(singleton, expected[:1], rtol=2e-4, atol=2e-3)
            )
            train_errors = count_onnx_errors(infer, train_data, batch_size)
            heldout_errors = count_onnx_errors(infer, test_data, batch_size)
            results[provider] = {
                "passed": parity and train_errors == 0,
                "train_errors": train_errors,
                "heldout_errors": heldout_errors,
                "heldout_accuracy": 1 - heldout_errors / len(test_data),
                "logit_parity": parity,
                "max_abs_logit_difference": float(np.max(np.abs(logits - expected))),
            }
            if provider == "CUDAExecutionProvider":
                results[provider]["tf32"] = False
            print(
                f"{provider}: {train_errors:,} training errors, "
                f"{results[provider]['heldout_accuracy']:.2%} held-out accuracy",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - record provider failures independently
            results[provider] = {"passed": False, "error": str(error)}
            print(f"{provider}: {error}", flush=True)
    verification["passed"] = all(result["passed"] for result in results.values())
    return verification


def count_onnx_errors(infer, data, batch_size):
    return sum(
        int(np.count_nonzero(infer(coords).argmax(axis=1) != targets.numpy()))
        for coords, targets in zip(
            data.coords.split(batch_size), data.targets.split(batch_size), strict=True
        )
    )


@torch.inference_mode()
def predict(model, coords, device, batch_size):
    return torch.cat(
        [
            model(chunk.to(device)).argmax(dim=1).cpu()
            for chunk in coords.split(batch_size)
        ]
    )


def unit_vectors(coords, device):
    lon, lat = torch.deg2rad(coords.double()).T
    xyz = torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), dim=1)
    return xyz.float().to(device)


@torch.inference_mode()
def nearest_neighbour(train_data, test_data, device):
    reference = unit_vectors(train_data.coords, device)
    queries = unit_vectors(test_data.coords, device)
    # Direct differences preserve precision between nearby points on the sphere.
    nearest = [
        (query[:, None] - reference).square().sum(dim=-1).argmin(dim=1).cpu()
        for query in queries.split(8)
    ]
    return train_data.targets[torch.cat(nearest)]


def score_predictions(
    train_data,
    test_data,
    train_predictions,
    test_predictions,
    stored_values,
    submission_bytes,
):
    errors = int((train_predictions != train_data.targets).sum())
    heldout_errors = int((test_predictions != test_data.targets).sum())
    majority = int(torch.bincount(train_data.targets).argmax())
    majority_errors = int((train_data.targets != majority).sum())
    size_mb = submission_bytes / 1_000_000
    return {
        "train_points": len(train_data),
        "train_errors": errors,
        "train_accuracy": (len(train_data) - errors) / len(train_data),
        "exact_fit": errors == 0,
        "heldout_points": len(test_data),
        "heldout_errors": heldout_errors,
        "interpolator_accuracy": (len(test_data) - heldout_errors) / len(test_data),
        "onnx_stored_values": stored_values,
        "submission_bytes": submission_bytes,
        "submission_size_mb": size_mb,
        "overfitter_score_estimate": size_mb + errors**2,
        "notebook_efficiency_score": stored_values + errors**2,
        "references": {
            "majority_class_code": int(CLASS_CODES[majority]),
            "majority_train_accuracy": (len(train_data) - majority_errors)
            / len(train_data),
            "majority_heldout_accuracy": int((test_data.targets == majority).sum())
            / len(test_data),
            "majority_notebook_efficiency_score": 1 + majority_errors**2,
            "full_lookup_notebook_efficiency_score": len(train_data),
        },
    }


def save_predictions(directory, train_predictions, test_predictions):
    np.savez_compressed(
        directory / "predictions.npz",
        train=CLASS_CODES[train_predictions.numpy()],
        heldout=CLASS_CODES[test_predictions.numpy()],
    )
