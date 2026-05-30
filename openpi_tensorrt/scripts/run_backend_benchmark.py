#!/usr/bin/env python3
"""Benchmark Kai0 action backends from the same cached input bundle."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openpi_tensorrt.eval.backend_benchmarks import (
    benchmark_jax,
    benchmark_onnx,
    benchmark_torch,
    benchmark_trt,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["jax", "torch", "onnx", "trt", "all"])
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/task_a_base_episode001_subset")
    )
    parser.add_argument("--jax-checkpoint", type=Path, default=Path("models/jax"))
    parser.add_argument("--torch-checkpoint", type=Path, default=Path("models/torch"))
    parser.add_argument(
        "--onnx", type=Path, default=Path("models/onnx/model.onnx")
    )
    parser.add_argument(
        "--engine", type=Path, default=Path("models/engines/model_fp32.engine")
    )
    parser.add_argument(
        "--inputs", type=Path, default=Path("outputs/validation_cache/consistency_inputs.npz")
    )
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--report", type=Path, default=Path("outputs/backend_outputs/backend_speed_report.json")
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    runners = {
        "jax": benchmark_jax,
        "torch": benchmark_torch,
        "onnx": benchmark_onnx,
        "trt": benchmark_trt,
    }
    modes = ["jax", "torch", "onnx", "trt"] if args.mode == "all" else [args.mode]
    results = []
    for mode in modes:
        started = time.perf_counter()
        record = runners[mode](args)
        record["total_process_seconds"] = time.perf_counter() - started
        print(json.dumps(record, indent=2), flush=True)
        results.append(record)
        gc.collect()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps({"samples": args.samples, "warmup": args.warmup, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
