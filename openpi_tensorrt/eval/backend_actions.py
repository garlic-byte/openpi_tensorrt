"""Backend runners for accuracy validation and speed comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from openpi_tensorrt.config import Kai0DataConfig
from openpi_tensorrt.contract import (
    ACTION_DIM,
    ACTION_HORIZON,
    ACTION_OUTPUT,
    CAMERA_STREAMS,
    ENGINE_FEEDS,
)
from openpi_tensorrt.data.kai0_dataset import (
    make_kai0_train_config,
    read_input_bundle,
    sample_ranges,
)
from openpi_tensorrt.environment import prepare_openpi_process


def _load_torch_model(config: Kai0DataConfig, checkpoint: Path):
    prepare_openpi_process()
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    import safetensors.torch

    train_config = make_kai0_train_config(config)
    model = pi0_pytorch.PI0Pytorch(train_config.model)
    if hasattr(type(model), "sample_actions"):
        model.sample_actions = type(model).sample_actions.__get__(model, type(model))
    safetensors.torch.load_model(model, checkpoint / "model.safetensors", strict=True)
    return model.eval().cuda(), train_config


def _torch_observation(model_lib, inputs: dict[str, np.ndarray], start: int, end: int):
    import torch

    images = {
        camera: torch.from_numpy(inputs[f"image__{camera}"][start:end]).cuda()
        for camera in CAMERA_STREAMS
    }
    masks = {
        camera: torch.from_numpy(inputs[f"image_mask__{camera}"][start:end]).cuda()
        for camera in CAMERA_STREAMS
    }
    return model_lib.Observation(
        images=images,
        image_masks=masks,
        state=torch.from_numpy(inputs["state"][start:end]).cuda(),
        tokenized_prompt=torch.from_numpy(inputs["tokenized_prompt"][start:end]).cuda(),
        tokenized_prompt_mask=torch.from_numpy(inputs["tokenized_prompt_mask"][start:end]).cuda(),
    )


def save_torch_actions(
    inputs_path: Path,
    output_path: Path,
    dataset: Path,
    checkpoint: Path,
    batch_size: int,
) -> None:
    """Run the PyTorch checkpoint over cached backend inputs."""

    prepare_openpi_process()
    import openpi.models.model as model_lib
    import torch

    model, _ = _load_torch_model(
        Kai0DataConfig(dataset=dataset, assets_dir=checkpoint / "assets"), checkpoint
    )
    inputs = read_input_bundle(inputs_path)
    outputs = []
    with torch.no_grad():
        for start, end in sample_ranges(inputs["state"].shape[0], batch_size):
            observation = _torch_observation(model_lib, inputs, start, end)
            noise = torch.from_numpy(inputs["noise"][start:end]).cuda()
            actions = model.sample_actions("cuda", observation, noise=noise, num_steps=10)
            outputs.append(actions.detach().cpu().numpy().astype(np.float32))
            print(f"torch {end}/{inputs['state'].shape[0]}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, np.concatenate(outputs, axis=0))


def save_jax_actions(
    inputs_path: Path,
    output_path: Path,
    dataset: Path,
    torch_checkpoint: Path,
    jax_checkpoint: Path,
    batch_size: int,
) -> None:
    """Run the original JAX checkpoint over cached backend inputs."""

    prepare_openpi_process()
    import jax
    import jax.numpy as jnp
    import openpi.models.model as model_lib

    train_config = make_kai0_train_config(
        Kai0DataConfig(dataset=dataset, assets_dir=torch_checkpoint / "assets")
    )
    jax_model = train_config.model.load(
        model_lib.restore_params(jax_checkpoint / "params", dtype=jnp.bfloat16)
    )
    sample_fn = jax.jit(
        lambda obs, noise: jax_model.sample_actions(
            jax.random.key(0), obs, noise=noise, num_steps=10
        )
    )
    inputs = read_input_bundle(inputs_path)
    outputs = []
    for start, end in sample_ranges(inputs["state"].shape[0], batch_size):
        observation = model_lib.Observation(
            images={
                camera: jnp.asarray(
                    inputs[f"image__{camera}"][start:end].transpose(0, 2, 3, 1), dtype=jnp.float32
                )
                for camera in CAMERA_STREAMS
            },
            image_masks={
                camera: jnp.asarray(inputs[f"image_mask__{camera}"][start:end])
                for camera in CAMERA_STREAMS
            },
            state=jnp.asarray(inputs["state"][start:end], dtype=jnp.float32),
            tokenized_prompt=jnp.asarray(inputs["tokenized_prompt"][start:end], dtype=jnp.int32),
            tokenized_prompt_mask=jnp.asarray(inputs["tokenized_prompt_mask"][start:end]),
        )
        actions = np.asarray(
            sample_fn(observation, jnp.asarray(inputs["noise"][start:end], dtype=jnp.float32)),
            dtype=np.float32,
        )
        outputs.append(actions)
        print(f"jax {end}/{inputs['state'].shape[0]}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, np.concatenate(outputs, axis=0))


def save_onnx_actions(
    inputs_path: Path, output_path: Path, onnx_path: Path, batch_size: int
) -> None:
    """Run ONNX Runtime CUDA over cached backend inputs."""

    import onnxruntime as ort

    inputs = read_input_bundle(inputs_path)
    session = ort.InferenceSession(
        str(onnx_path),
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
    )
    outputs = []
    for start, end in sample_ranges(inputs["state"].shape[0], batch_size):
        batch_outputs = []
        for index in range(start, end):
            feed = {name: inputs[name][index : index + 1] for name in ENGINE_FEEDS}
            batch_outputs.append(session.run([ACTION_OUTPUT], feed)[0].astype(np.float32))
        outputs.append(np.concatenate(batch_outputs, axis=0))
        print(f"onnx {end}/{inputs['state'].shape[0]}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, np.concatenate(outputs, axis=0))


def _trt_dtype_to_torch(dtype):
    import tensorrt as trt
    import torch

    mapping = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
        trt.int64: torch.int64,
        trt.bool: torch.bool,
    }
    if dtype in mapping:
        return mapping[dtype]
    raise TypeError(dtype)


def _open_trt_context(engine_path: Path):
    import tensorrt as trt

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"failed to load TensorRT engine: {engine_path}")
    return engine, engine.create_execution_context()


def save_trt_actions(inputs_path: Path, output_path: Path, engine_path: Path) -> None:
    """Run TensorRT over cached inputs and save action predictions."""

    import torch

    engine, context = _open_trt_context(engine_path)
    if context is None:
        raise RuntimeError("failed to create TensorRT execution context")
    stream = torch.cuda.current_stream()
    inputs = read_input_bundle(inputs_path)
    outputs = []
    del engine
    for index in range(inputs["state"].shape[0]):
        tensors = {}
        for name in ENGINE_FEEDS:
            tensor = torch.from_numpy(inputs[name][index : index + 1]).contiguous().cuda()
            tensors[name] = tensor
            context.set_tensor_address(name, int(tensor.data_ptr()))
        actions = torch.empty((1, ACTION_HORIZON, ACTION_DIM), dtype=torch.float32, device="cuda")
        context.set_tensor_address(ACTION_OUTPUT, int(actions.data_ptr()))
        if not context.execute_async_v3(stream_handle=stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 returned false")
        stream.synchronize()
        outputs.append(actions.detach().cpu().numpy().astype(np.float32))
        if (index + 1) % 20 == 0:
            print(f"trt {index + 1}/{inputs['state'].shape[0]}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, np.concatenate(outputs, axis=0))
