#!/usr/bin/env python3
"""Export PI0 checkpoints through the JAX -> PyTorch -> ONNX -> TensorRT path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openpi_tensorrt.deployment.checkpoint_export import (
    run_checkpoint_port,
    run_environment_check,
    run_torch_dataset_benchmark,
)
from openpi_tensorrt.deployment.onnx_export import run_onnx_export
from openpi_tensorrt.deployment.trtexec_export import run_trtexec_build


def add_model_path_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config-name", default="pi05_flatten_fold_normal")
    parser.add_argument("--checkpoint", default="models/jax")
    parser.add_argument("--repo-id", default="datasets/task_a_base")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description="PI0 JAX to TensorRT export utility.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check")
    check.add_argument("--checkpoint", default="models/jax")
    check.set_defaults(func=run_environment_check)

    convert = subparsers.add_parser("convert-jax-to-pytorch")
    convert.add_argument("--config-name", default="pi05_flatten_fold_normal")
    convert.add_argument("--checkpoint", default="models/jax")
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--attention-backend", choices=["eager", "sdpa"], default="sdpa")
    convert.add_argument("--dry-run", action="store_true")
    convert.set_defaults(func=run_checkpoint_port)

    benchmark = subparsers.add_parser("benchmark-pytorch")
    add_model_path_args(benchmark)
    benchmark.add_argument("--warmup-batches", type=int, default=1)
    benchmark.add_argument("--measure-batches", type=int, default=5)
    benchmark.add_argument("--num-denoise-steps", type=int, default=10)
    benchmark.add_argument("--compile-mode", default="max-autotune")
    benchmark.add_argument("--attention-backend", choices=["eager", "sdpa"], default="sdpa")
    benchmark.add_argument("--eager", action="store_true")
    benchmark.add_argument("--json-out", type=Path, default=None)
    benchmark.set_defaults(func=run_torch_dataset_benchmark)

    export = subparsers.add_parser("export-onnx")
    add_model_path_args(export)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--num-denoise-steps", type=int, default=10)
    export.add_argument("--attention-backend", choices=["eager", "sdpa"], default="sdpa")
    export.add_argument("--opset", type=int, default=18)
    export.add_argument("--dynamic-batch", action="store_true")
    export.add_argument("--dynamo", action="store_true")
    export.set_defaults(func=run_onnx_export)

    trt = subparsers.add_parser("build-tensorrt")
    trt.add_argument("--onnx", required=True)
    trt.add_argument("--engine", required=True)
    trt.add_argument("--precision", choices=["fp16", "fp8", "int8", "best"], default="fp16")
    trt.add_argument("--min-shapes", required=True)
    trt.add_argument("--opt-shapes", required=True)
    trt.add_argument("--max-shapes", required=True)
    trt.add_argument("--workspace-mb", type=int, default=4096)
    trt.add_argument("--trtexec", default="trtexec")
    trt.set_defaults(func=run_trtexec_build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
