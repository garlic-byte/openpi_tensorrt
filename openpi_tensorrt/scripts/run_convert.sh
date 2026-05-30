#!/usr/bin/env bash
# Convert a Kai0/OpenPI JAX checkpoint into PyTorch, ONNX, and TensorRT engines.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
JAX_CHECKPOINT="${JAX_CHECKPOINT:-models/jax}"
CONFIG_NAME="${CONFIG_NAME:-pi05_flatten_fold_normal}"
TORCH_CHECKPOINT="${TORCH_CHECKPOINT:-models/torch}"
ONNX_PATH="${ONNX_PATH:-models/onnx/model.onnx}"
FP32_ENGINE="${FP32_ENGINE:-models/engines/model_fp32.engine}"
MIXED_ENGINE="${MIXED_ENGINE:-models/engines/model.engine}"
TRT_LIB_DIR="${TRT_LIB_DIR:-}"

if [[ -n "${TRT_LIB_DIR}" ]]; then
  export LD_LIBRARY_PATH="${TRT_LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

mkdir -p models/onnx models/engines models/reports outputs/backend_outputs

"${PYTHON_BIN}" openpi_tensorrt/scripts/export_jax_to_trt.py convert-jax-to-pytorch \
  --config-name "${CONFIG_NAME}" \
  --checkpoint "${JAX_CHECKPOINT}" \
  --output "${TORCH_CHECKPOINT}" \
  --attention-backend sdpa

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" openpi_tensorrt/scripts/export_jax_to_trt.py export-onnx \
  --config-name "${CONFIG_NAME}" \
  --checkpoint "${TORCH_CHECKPOINT}" \
  --output "${ONNX_PATH}" \
  --num-denoise-steps 10 \
  --attention-backend sdpa \
  --opset 18 \
  --dynamo

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" openpi_tensorrt/scripts/build_trt_engine.py \
  --onnx "${ONNX_PATH}" \
  --engine "${FP32_ENGINE}" \
  --workspace-gb "${WORKSPACE_GB:-20}" \
  --no-fp16

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" openpi_tensorrt/scripts/build_trt_precision_engine.py \
  --onnx "${ONNX_PATH}" \
  --mode reducepow-fp32 \
  --engine "${MIXED_ENGINE}" \
  --summary models/reports/mixed_precision_reducepowfp32_summary.json \
  --inspector-json models/reports/engine_inspector_fp16_reducepowfp32.json \
  --workspace-gb "${WORKSPACE_GB:-20}"
