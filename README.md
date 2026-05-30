# OpenPI TensorRT

Utilities for the Kai0/OpenPI PI0 deployment path:

1. Convert a JAX Orbax checkpoint to PyTorch, ONNX, and TensorRT.
2. Load a LeRobot dataset and compare JAX, PyTorch, ONNX Runtime, and TensorRT speed/accuracy from the same cached inputs.

Generated data stays out of git: `models/`, `datasets/`, `outputs/`, `reports/`, ONNX files, TensorRT engines, NumPy dumps, and checkpoints are ignored.

## Layout

```text
openpi_tensorrt/
  config.py                         # dataclass configs for loaders and engine runs
  contract.py                       # tensor names, action shape, Kai0 repack map
  environment.py                    # dependency path and JAX runtime setup
  data/
    kai0_dataset.py                 # Kai0 dataloader and input bundle collection
    lerobot_kai0_repair.py          # LeRobot metadata/parquet repair helpers
  deployment/
    tensorrt_build.py               # TensorRT builders and smoke execution
  eval/
    backend_actions.py              # JAX/PyTorch/ONNX/TRT runners
    numeric.py                      # accuracy and timing summaries
  scripts/
    export_jax_to_trt.py            # checkpoint, ONNX, and trtexec export CLI
    build_trt_engine.py             # basic TensorRT build + smoke check
    build_trt_precision_engine.py   # FP16 build with selected FP32 layers
    run_backend_validation.py       # collect, run, and compare backend outputs
    run_backend_benchmark.py        # speed benchmark CLI
    repair_kai0_dataset.py          # dataset repair CLI
    run_convert.sh                  # end-to-end shell workflow
dependencies/kai0/                  # vendored OpenPI/Kai0 source
tests/test_runtime.py
```

## Environment

Use Python 3.11 with `requirements.txt` installed. For a local uv environment:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

If TensorRT libraries are not on the system linker path, pass `TRT_LIB_DIR` when running conversion or validation commands.

## JAX to TensorRT

Run the default conversion/build pipeline:

```bash
PYTHON_BIN=.venv/bin/python \
JAX_CHECKPOINT=models/jax \
TRT_LIB_DIR=.venv/lib/python3.11/site-packages/tensorrt_libs \
CUDA_VISIBLE_DEVICES=0 \
openpi_tensorrt/scripts/run_convert.sh
```

Default outputs:

```text
models/torch/model.safetensors
models/onnx/model.onnx
models/engines/model_fp32.engine
models/engines/model.engine
```

## Dataset Accuracy Comparison

Repair a LeRobot dataset once if it has not been normalized for Kai0/OpenPI:

```bash
.venv/bin/python openpi_tensorrt/scripts/repair_kai0_dataset.py \
  --dataset datasets/demo
```

Collect fixed backend inputs from the dataset:

```bash
.venv/bin/python openpi_tensorrt/scripts/run_backend_validation.py collect \
  --dataset datasets/demo \
  --torch-checkpoint models/torch \
  --samples 10 \
  --inputs outputs/validation_cache/consistency_inputs.npz
```

Run each backend and compare outputs:

```bash
.venv/bin/python openpi_tensorrt/scripts/run_backend_validation.py run jax \
  --jax-checkpoint models/jax \
  --torch-checkpoint models/torch \
  --output outputs/backend_outputs/jax_outputs.npy

.venv/bin/python openpi_tensorrt/scripts/run_backend_validation.py run torch \
  --torch-checkpoint models/torch \
  --output outputs/backend_outputs/torch_outputs.npy

.venv/bin/python openpi_tensorrt/scripts/run_backend_validation.py run onnx \
  --onnx models/onnx/model.onnx \
  --output outputs/backend_outputs/onnx_outputs.npy

CUDA_VISIBLE_DEVICES=0 .venv/bin/python openpi_tensorrt/scripts/run_backend_validation.py run trt \
  --engine models/engines/model.engine \
  --output outputs/backend_outputs/trt_outputs.npy

.venv/bin/python openpi_tensorrt/scripts/run_backend_validation.py compare \
  --report outputs/backend_outputs/consistency_samples_report.json
```

## Dataset Speed Benchmark

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python openpi_tensorrt/scripts/run_backend_benchmark.py all \
  --dataset datasets/demo \
  --jax-checkpoint models/jax \
  --torch-checkpoint models/torch \
  --onnx models/onnx/model.onnx \
  --engine models/engines/model.engine \
  --inputs outputs/validation_cache/consistency_inputs.npz \
  --samples 200 \
  --report outputs/backend_outputs/backend_speed_report.json
```

## Checks

```bash
.venv/bin/python -m ruff format .
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest tests -q
```

## License

Apache-2.0. Vendored Kai0/OpenPI license files are kept under `dependencies/kai0/`.
