"""Numerical summaries for backend validation reports."""

from __future__ import annotations

import numpy as np


def describe_array(values: np.ndarray) -> dict[str, float]:
    """Return stable scalar statistics for a NumPy array."""

    if values.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
    }


def compare_action_files(
    reference: np.ndarray, candidates: dict[str, np.ndarray]
) -> dict[str, dict]:
    """Compare action tensors against one reference backend."""

    results: dict[str, dict] = {}
    for label, values in candidates.items():
        delta = values.astype(np.float32) - reference.astype(np.float32)
        abs_delta = np.abs(delta)
        sample_max = abs_delta.reshape(abs_delta.shape[0], -1).max(axis=1)
        results[label] = {
            "samples": int(delta.shape[0]),
            "shape": list(delta.shape),
            "mae": float(abs_delta.mean()),
            "rmse": float(np.sqrt((delta * delta).mean())),
            "max_abs": float(abs_delta.max()),
            "per_sample_max_abs_p50": float(np.quantile(sample_max, 0.50)),
            "per_sample_max_abs_p90": float(np.quantile(sample_max, 0.90)),
            "per_sample_max_abs_p99": float(np.quantile(sample_max, 0.99)),
            "has_nan_reference": bool(np.isnan(reference).any()),
            "has_nan_candidate": bool(np.isnan(values).any()),
        }
    return results


def timing_record(
    backend: str,
    samples: int,
    load_seconds: float,
    warmup_seconds: float,
    inference_seconds: float,
    extra: dict | None = None,
) -> dict:
    """Build a JSON-serializable backend benchmark record."""

    payload = {
        "backend": backend,
        "samples": samples,
        "batch_size": 1,
        "load_seconds": load_seconds,
        "warmup_seconds": warmup_seconds,
        "inference_seconds": inference_seconds,
        "latency_ms_per_sample": inference_seconds * 1000.0 / samples,
        "samples_per_second": samples / inference_seconds,
    }
    if extra:
        payload.update(extra)
    return payload
