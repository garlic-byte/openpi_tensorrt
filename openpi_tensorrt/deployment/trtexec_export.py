"""trtexec wrapper for PI0 ONNX exports."""

from __future__ import annotations

import argparse
import shutil
import subprocess


def run_trtexec_build(args: argparse.Namespace) -> None:
    trtexec = shutil.which(args.trtexec)
    if trtexec is None:
        raise FileNotFoundError("trtexec was not found. Install TensorRT and put trtexec on PATH.")
    precision_flags = {
        "fp16": ["--fp16"],
        "fp8": ["--fp8"],
        "int8": ["--int8"],
        "best": ["--best"],
    }[args.precision]
    command = [
        trtexec,
        f"--onnx={args.onnx}",
        f"--saveEngine={args.engine}",
        f"--minShapes={args.min_shapes}",
        f"--optShapes={args.opt_shapes}",
        f"--maxShapes={args.max_shapes}",
        "--skipInference",
        *precision_flags,
    ]
    if args.workspace_mb:
        command.append(f"--memPoolSize=workspace:{args.workspace_mb}")
    print(" ".join(command))
    subprocess.run(command, check=True)
