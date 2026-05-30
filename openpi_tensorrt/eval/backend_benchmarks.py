"""Speed benchmark runners for Kai0 action backends."""

from __future__ import annotations

import time
from typing import Callable

from openpi_tensorrt.config import Kai0DataConfig
from openpi_tensorrt.contract import (
    ACTION_DIM,
    ACTION_HORIZON,
    ACTION_OUTPUT,
    CAMERA_STREAMS,
    ENGINE_FEEDS,
)
from openpi_tensorrt.data.kai0_dataset import make_kai0_train_config, read_input_bundle
from openpi_tensorrt.environment import prepare_openpi_process
from openpi_tensorrt.eval.backend_actions import (
    _load_torch_model,
    _open_trt_context,
    _torch_observation,
)
from openpi_tensorrt.eval.numeric import timing_record


def benchmark_torch(args) -> dict:
    prepare_openpi_process()
    import openpi.models.model as model_lib
    import torch

    start = time.perf_counter()
    model, _ = _load_torch_model(
        Kai0DataConfig(dataset=args.dataset, assets_dir=args.torch_checkpoint / "assets"),
        args.torch_checkpoint,
    )
    inputs = read_input_bundle(args.inputs, args.samples)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start

    def run_one(index: int):
        observation = _torch_observation(model_lib, inputs, index, index + 1)
        noise = torch.from_numpy(inputs["noise"][index : index + 1]).cuda()
        return model.sample_actions("cuda", observation, noise=noise, num_steps=10)

    return _time_backend(
        "torch", run_one, args.samples, args.warmup, lambda: torch.cuda.synchronize(), load_seconds
    )


def benchmark_jax(args) -> dict:
    prepare_openpi_process()
    import jax
    import jax.numpy as jnp
    import openpi.models.model as model_lib

    start = time.perf_counter()
    train_config = make_kai0_train_config(
        Kai0DataConfig(dataset=args.dataset, assets_dir=args.torch_checkpoint / "assets")
    )
    jax_model = train_config.model.load(
        model_lib.restore_params(args.jax_checkpoint / "params", dtype=jnp.bfloat16)
    )
    inputs = read_input_bundle(args.inputs, args.samples)
    sample_fn = jax.jit(
        lambda obs, noise: jax_model.sample_actions(
            jax.random.key(0), obs, noise=noise, num_steps=10
        )
    )
    load_seconds = time.perf_counter() - start

    def make_observation(index: int):
        return model_lib.Observation(
            images={
                camera: jnp.asarray(
                    inputs[f"image__{camera}"][index : index + 1].transpose(0, 2, 3, 1),
                    dtype=jnp.float32,
                )
                for camera in CAMERA_STREAMS
            },
            image_masks={
                camera: jnp.asarray(inputs[f"image_mask__{camera}"][index : index + 1])
                for camera in CAMERA_STREAMS
            },
            state=jnp.asarray(inputs["state"][index : index + 1], dtype=jnp.float32),
            tokenized_prompt=jnp.asarray(
                inputs["tokenized_prompt"][index : index + 1], dtype=jnp.int32
            ),
            tokenized_prompt_mask=jnp.asarray(inputs["tokenized_prompt_mask"][index : index + 1]),
        )

    def run_one(index: int):
        output = sample_fn(
            make_observation(index),
            jnp.asarray(inputs["noise"][index : index + 1], dtype=jnp.float32),
        )
        output.block_until_ready()
        return output

    return _time_backend("jax", run_one, args.samples, args.warmup, lambda: None, load_seconds)


def benchmark_onnx(args) -> dict:
    import onnxruntime as ort

    start = time.perf_counter()
    inputs = read_input_bundle(args.inputs, args.samples)
    session = ort.InferenceSession(
        str(args.onnx),
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
    )
    load_seconds = time.perf_counter() - start

    def run_one(index: int):
        feed = {name: inputs[name][index : index + 1] for name in ENGINE_FEEDS}
        return session.run([ACTION_OUTPUT], feed)

    return _time_backend(
        "onnxruntime_gpu", run_one, args.samples, args.warmup, lambda: None, load_seconds
    )


def benchmark_trt(args) -> dict:
    import torch

    start = time.perf_counter()
    inputs = read_input_bundle(args.inputs, args.samples)
    _, context = _open_trt_context(args.engine)
    stream = torch.cuda.current_stream()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start

    def run_one(index: int):
        tensors = {}
        for name in ENGINE_FEEDS:
            tensor = torch.from_numpy(inputs[name][index : index + 1]).contiguous().cuda()
            tensors[name] = tensor
            context.set_tensor_address(name, int(tensor.data_ptr()))
        actions = torch.empty((1, ACTION_HORIZON, ACTION_DIM), dtype=torch.float32, device="cuda")
        context.set_tensor_address(ACTION_OUTPUT, int(actions.data_ptr()))
        if not context.execute_async_v3(stream_handle=stream.cuda_stream):
            raise RuntimeError("execute_async_v3 failed")
        return actions

    return _time_backend(
        "tensorrt", run_one, args.samples, args.warmup, stream.synchronize, load_seconds
    )


def _time_backend(
    backend: str,
    run_one: Callable[[int], object],
    samples: int,
    warmup: int,
    synchronize: Callable[[], None],
    load_seconds: float,
) -> dict:
    warmup_start = time.perf_counter()
    for index in range(warmup):
        run_one(index % samples)
    synchronize()
    warmup_seconds = time.perf_counter() - warmup_start

    infer_start = time.perf_counter()
    for index in range(samples):
        run_one(index)
    synchronize()
    infer_seconds = time.perf_counter() - infer_start
    return timing_record(backend, samples, load_seconds, warmup_seconds, infer_seconds)
