#!/usr/bin/env python3
"""Build and smoke-test a TensorRT engine from a PI0 ONNX export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openpi_tensorrt.deployment.tensorrt_build import build_basic_engine, smoke_static_engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--workspace-gb", type=float, default=20.0)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.skip_build:
        build_basic_engine(
            args.onnx, args.engine, fp16=not args.no_fp16, workspace_gb=args.workspace_gb
        )
    smoke_static_engine(args.engine)


if __name__ == "__main__":
    main()
