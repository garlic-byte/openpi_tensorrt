#!/usr/bin/env python3
"""Build FP16 TensorRT while pinning selected normalization layers to FP32."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openpi_tensorrt.deployment.tensorrt_build import build_guarded_precision_engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--onnx", type=Path, default=Path("models/onnx/model.onnx")
    )
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--inspector-json", type=Path, required=True)
    parser.add_argument("--workspace-gb", type=float, default=20.0)
    parser.add_argument(
        "--mode", choices=["reducepow-fp32", "norm-fp32", "norm-block-fp32"], default="norm-fp32"
    )
    parser.add_argument("--prefer", dest="obey", action="store_false")
    parser.set_defaults(obey=True)
    return parser


def main() -> None:
    build_guarded_precision_engine(build_parser().parse_args())


if __name__ == "__main__":
    main()
