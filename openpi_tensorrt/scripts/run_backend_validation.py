#!/usr/bin/env python3
"""Collect inputs, run backends, and compare action accuracy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from openpi_tensorrt.config import Kai0DataConfig
from openpi_tensorrt.data.kai0_dataset import (
    collect_backend_inputs,
    open_kai0_loader,
    write_input_bundle,
)
from openpi_tensorrt.eval.backend_actions import (
    save_jax_actions,
    save_onnx_actions,
    save_torch_actions,
    save_trt_actions,
)
from openpi_tensorrt.eval.numeric import compare_action_files


def collect_inputs(args: argparse.Namespace) -> None:
    loader = open_kai0_loader(
        Kai0DataConfig(dataset=args.dataset, assets_dir=args.torch_checkpoint / "assets")
    )
    write_input_bundle(args.inputs, collect_backend_inputs(loader, args.samples))


def run_backend(args: argparse.Namespace) -> None:
    if args.backend == "torch":
        save_torch_actions(
            args.inputs, args.output, args.dataset, args.torch_checkpoint, args.batch_size
        )
    elif args.backend == "jax":
        save_jax_actions(
            args.inputs,
            args.output,
            args.dataset,
            args.torch_checkpoint,
            args.jax_checkpoint,
            args.batch_size,
        )
    elif args.backend == "onnx":
        save_onnx_actions(args.inputs, args.output, args.onnx, args.batch_size)
    elif args.backend == "trt":
        save_trt_actions(args.inputs, args.output, args.engine)
    else:
        raise ValueError(f"Unsupported backend: {args.backend}")


def compare_outputs(args: argparse.Namespace) -> None:
    torch_output = np.load(args.torch_output)
    report = {
        "inputs": str(args.inputs),
        "torch_output": str(args.torch_output),
        "jax_output": str(args.jax_output),
        "onnx_output": str(args.onnx_output),
        "trt_output": str(args.trt_output),
        "comparisons": compare_action_files(
            torch_output,
            {
                "jax_vs_torch": np.load(args.jax_output),
                "torch_vs_onnx": np.load(args.onnx_output),
                "torch_vs_tensorrt": np.load(args.trt_output),
            },
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect")
    collect.add_argument("--dataset", type=Path, required=True)
    collect.add_argument("--torch-checkpoint", type=Path, required=True)
    collect.add_argument("--samples", type=int, default=200)
    collect.add_argument(
        "--inputs", type=Path, default=Path("outputs/validation_cache/consistency_inputs.npz")
    )
    collect.set_defaults(func=collect_inputs)

    run = subparsers.add_parser("run")
    run.add_argument("backend", choices=["jax", "torch", "onnx", "trt"])
    run.add_argument("--dataset", type=Path, default=Path("datasets/task_a_base_episode001_subset"))
    run.add_argument("--jax-checkpoint", type=Path, default=Path("models/jax"))
    run.add_argument("--torch-checkpoint", type=Path, default=Path("models/torch"))
    run.add_argument(
        "--onnx", type=Path, default=Path("models/onnx/model.onnx")
    )
    run.add_argument(
        "--engine", type=Path, default=Path("models/engines/model_fp32.engine")
    )
    run.add_argument(
        "--inputs", type=Path, default=Path("outputs/validation_cache/consistency_inputs.npz")
    )
    run.add_argument("--output", type=Path, default=Path("outputs/backend_outputs/tmp_output.npy"))
    run.add_argument("--batch-size", type=int, default=1)
    run.set_defaults(func=run_backend)

    compare = subparsers.add_parser("compare")
    compare.add_argument(
        "--inputs", type=Path, default=Path("outputs/validation_cache/consistency_inputs.npz")
    )
    compare.add_argument(
        "--torch-output", type=Path, default=Path("outputs/backend_outputs/torch_outputs.npy")
    )
    compare.add_argument(
        "--jax-output", type=Path, default=Path("outputs/backend_outputs/jax_outputs.npy")
    )
    compare.add_argument(
        "--onnx-output", type=Path, default=Path("outputs/backend_outputs/onnx_outputs.npy")
    )
    compare.add_argument(
        "--trt-output", type=Path, default=Path("outputs/backend_outputs/trt_outputs.npy")
    )
    compare.add_argument(
        "--report", type=Path, default=Path("outputs/backend_outputs/backend_accuracy_report.json")
    )
    compare.set_defaults(func=compare_outputs)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
