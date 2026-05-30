"""TensorRT engine builders and smoke checks for exported PI0 ONNX graphs."""

from __future__ import annotations

import json
import time
from pathlib import Path


def _trt_logger():
    import tensorrt as trt

    return trt.Logger(trt.Logger.INFO)


def torch_dtype_from_trt(dtype):
    """Map TensorRT dtypes to torch dtypes for smoke buffers."""

    import tensorrt as trt
    import torch

    if dtype == trt.float32:
        return torch.float32
    if dtype == trt.float16:
        return torch.float16
    if hasattr(trt, "bfloat16") and dtype == trt.bfloat16:
        return torch.bfloat16
    if dtype == trt.int32:
        return torch.int32
    if dtype == trt.int64:
        return torch.int64
    if dtype == trt.bool:
        return torch.bool
    raise TypeError(f"Unsupported TensorRT dtype: {dtype}")


def parse_onnx_network(onnx_path: Path):
    """Create a TensorRT builder, network, and parsed ONNX graph."""

    import tensorrt as trt

    logger = _trt_logger()
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed:\n" + "\n".join(errors))
    return builder, network


def build_basic_engine(onnx_path: Path, engine_path: Path, fp16: bool, workspace_gb: float) -> None:
    """Build a TensorRT engine with optional global FP16."""

    import tensorrt as trt

    builder, network = parse_onnx_network(onnx_path)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1024**3)))
    fp16_enabled = bool(fp16 and builder.platform_has_fast_fp16)
    if fp16_enabled:
        config.set_flag(trt.BuilderFlag.FP16)
    elif fp16:
        print(
            "FP16 requested but platform_has_fast_fp16 is false; using default precision.",
            flush=True,
        )

    print(
        json.dumps(
            {
                "num_inputs": network.num_inputs,
                "num_outputs": network.num_outputs,
                "fp16": fp16_enabled,
                "workspace_gb": workspace_gb,
            },
            indent=2,
        ),
        flush=True,
    )
    started = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT builder returned None")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    print(f"saved {engine_path} size_gib={engine_path.stat().st_size / (1024**3):.2f}")
    print(f"build_seconds={time.time() - started:.1f}", flush=True)


def smoke_static_engine(engine_path: Path) -> None:
    """Allocate static IO tensors and execute one TensorRT inference."""

    import tensorrt as trt
    import torch

    logger = _trt_logger()
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError("Failed to deserialize TensorRT engine")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Failed to create TensorRT execution context")

    torch.cuda.init()
    stream = torch.cuda.current_stream()
    tensors: dict[str, torch.Tensor] = {}
    io_rows = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        mode = engine.get_tensor_mode(name)
        shape = tuple(engine.get_tensor_shape(name))
        dtype = engine.get_tensor_dtype(name)
        torch_dtype = torch_dtype_from_trt(dtype)
        if mode == trt.TensorIOMode.INPUT and any(dim < 0 for dim in shape):
            raise RuntimeError(f"Dynamic input shape is not set by smoke runner: {name} {shape}")
        if any(dim < 0 for dim in shape):
            shape = tuple(context.get_tensor_shape(name))
        if any(dim < 0 for dim in shape):
            raise RuntimeError(f"Unresolved tensor shape for {name}: {shape}")
        tensor = _make_smoke_tensor(shape, torch_dtype, mode == trt.TensorIOMode.INPUT)
        tensors[name] = tensor
        context.set_tensor_address(name, int(tensor.data_ptr()))
        io_rows.append({"name": name, "mode": str(mode), "shape": list(shape), "dtype": str(dtype)})

    if not context.execute_async_v3(stream_handle=stream.cuda_stream):
        raise RuntimeError("TensorRT execute_async_v3 returned false")
    stream.synchronize()
    print(
        json.dumps({"io": io_rows, "outputs": _summarize_outputs(engine, tensors)}, indent=2),
        flush=True,
    )


def _make_smoke_tensor(shape: tuple[int, ...], dtype, is_input: bool):
    import torch

    if not is_input:
        return torch.empty(shape, device="cuda", dtype=dtype)
    if dtype == torch.bool:
        return torch.ones(shape, device="cuda", dtype=dtype)
    return torch.zeros(shape, device="cuda", dtype=dtype)


def _summarize_outputs(engine, tensors: dict) -> dict:
    import tensorrt as trt
    import torch

    outputs = {}
    for name, tensor in tensors.items():
        if engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
            continue
        values = tensor.detach().float()
        outputs[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "mean": float(values.mean().item()),
            "std": float(values.std().item()),
            "min": float(values.min().item()),
            "max": float(values.max().item()),
            "has_nan": bool(torch.isnan(values).any().item()),
        }
    return outputs


def is_float_tensor(tensor) -> bool:
    """Return whether a TensorRT ITensor is a floating-point tensor."""

    import tensorrt as trt

    float_types = {trt.float32, trt.float16}
    if hasattr(trt, "bfloat16"):
        float_types.add(trt.bfloat16)
    try:
        return tensor.dtype in float_types
    except Exception:
        return False


def mark_layer_fp32(layer) -> int:
    """Force one layer and its floating outputs to FP32 when TensorRT allows it."""

    import tensorrt as trt

    changed = 0
    try:
        layer.precision = trt.float32
        changed += 1
    except Exception:
        pass
    for index in range(layer.num_outputs):
        output = layer.get_output(index)
        if output is not None and is_float_tensor(output):
            try:
                layer.set_output_type(index, trt.float32)
                changed += 1
            except Exception:
                pass
    return changed


def select_precision_layers(network, mode: str) -> list[dict]:
    """Apply FP32 constraints to numerically sensitive normalization layers."""

    selected = []
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        if _layer_matches_precision_mode(layer, mode):
            changed = mark_layer_fp32(layer)
            if changed:
                selected.append(
                    {
                        "index": index,
                        "name": layer.name,
                        "type": str(layer.type),
                        "changed": changed,
                    }
                )
    return selected


def _layer_matches_precision_mode(layer, mode: str) -> bool:
    import tensorrt as trt

    name = layer.name
    reduce_tokens = ("Pow", "ReduceMean", "Sqrt", "Reciprocal")
    norm_tokens = reduce_tokens + ("LayerNormalization",)
    block_tokens = norm_tokens + ("Mean", "Div", "Cast")
    if mode == "reducepow-fp32":
        return layer.type == trt.LayerType.REDUCE or any(token in name for token in reduce_tokens)
    if mode == "norm-block-fp32":
        return layer.type == trt.LayerType.REDUCE or any(token in name for token in block_tokens)
    if any(token in name for token in norm_tokens):
        return True
    return hasattr(trt.LayerType, "NORMALIZATION") and layer.type == trt.LayerType.NORMALIZATION


def build_guarded_precision_engine(args) -> None:
    """Build FP16 TensorRT while keeping selected normalization math in FP32."""

    import tensorrt as trt

    builder, network = parse_onnx_network(args.onnx)
    forced_layers = select_precision_layers(network, args.mode)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_gb * (1024**3)))
    if not builder.platform_has_fast_fp16:
        raise RuntimeError("platform_has_fast_fp16 is false")
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(
        trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS
        if args.obey
        else trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS
    )
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    summary = {
        "onnx": str(args.onnx),
        "engine": str(args.engine),
        "mode": args.mode,
        "obey_precision_constraints": args.obey,
        "forced_layer_count": len(forced_layers),
        "forced_first_50": forced_layers[:50],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    started = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT builder returned None")
    args.engine.parent.mkdir(parents=True, exist_ok=True)
    args.engine.write_bytes(bytes(serialized))
    print(
        f"saved {args.engine} size={args.engine.stat().st_size} build_seconds={time.time() - started:.1f}",
        flush=True,
    )

    runtime = trt.Runtime(_trt_logger())
    engine = runtime.deserialize_cuda_engine(args.engine.read_bytes())
    inspector = engine.create_engine_inspector()
    args.inspector_json.parent.mkdir(parents=True, exist_ok=True)
    args.inspector_json.write_text(
        inspector.get_engine_information(trt.LayerInformationFormat.JSON), encoding="utf-8"
    )
    print(f"wrote {args.inspector_json}", flush=True)
