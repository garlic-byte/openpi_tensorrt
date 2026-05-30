"""Export PI0 checkpoints through the JAX -> PyTorch -> ONNX -> TensorRT path.

This entrypoint intentionally keeps only the conversion path needed by this project.
The JAX Orbax checkpoint is converted into a PyTorch safetensors directory, exported
as ONNX, and then handed to TensorRT builders for deployment validation.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import shutil
import time
from pathlib import Path
from typing import Any

from openpi_tensorrt.environment import prepare_openpi_process

prepare_openpi_process()

import openpi.models.model as _model
import openpi.models.pi0_config as _pi0_config
import openpi.models_pytorch.pi0_pytorch as _pi0_pytorch
import openpi.training.config as _config
import openpi.training.data_loader as _data
import safetensors.torch
import torch


def map_nested(fn, tree):
    if isinstance(tree, dict):
        return {key: map_nested(fn, value) for key, value in tree.items()}
    if isinstance(tree, list):
        return [map_nested(fn, value) for value in tree]
    if isinstance(tree, tuple):
        return tuple(map_nested(fn, value) for value in tree)
    return fn(tree)


def move_leaf_to_device(x, device: torch.device):
    return x.to(device) if hasattr(x, "to") else x


def detach_leaf_to_cpu(x):
    return x.detach().cpu() if torch.is_tensor(x) else x


def classify_checkpoint_dir(path: str | Path) -> tuple[Path, str]:
    ckpt = Path(path).expanduser().resolve()
    if ckpt.is_file():
        if ckpt.name == "model.safetensors":
            return ckpt.parent, "pytorch"
        raise FileNotFoundError(f"Expected model.safetensors file, got: {ckpt}")
    if (ckpt / "model.safetensors").exists():
        return ckpt, "pytorch"
    if (ckpt / "params").exists():
        return ckpt, "jax"
    raise FileNotFoundError(f"Checkpoint must contain model.safetensors or params/: {ckpt}")


def require_torch_checkpoint(path: str | Path) -> Path:
    ckpt, fmt = classify_checkpoint_dir(path)
    if fmt != "pytorch":
        raise ValueError(
            f"{ckpt} is a JAX checkpoint. PyTorch compile/quantization requires model.safetensors. "
            "Run `convert-jax-to-pytorch` or provide a trained PyTorch checkpoint first, then re-run this command."
        )
    return ckpt


def load_train_config(
    config_name: str, repo_id: str | None, batch_size: int, num_workers: int
) -> _config.TrainConfig:
    cfg = _config.get_config(config_name)
    if repo_id is not None:
        cfg = dataclasses.replace(
            cfg, data=dataclasses.replace(cfg.data, repo_id=str(Path(repo_id).resolve()))
        )
    updates: dict[str, Any] = {"batch_size": batch_size, "num_workers": num_workers}
    cfg_fields = {field.name for field in dataclasses.fields(cfg)}
    if "pin_memory" in cfg_fields:
        updates["pin_memory"] = True
    if "persistent_workers" in cfg_fields:
        updates["persistent_workers"] = num_workers > 0
    return dataclasses.replace(cfg, **updates)


def load_torch_policy(
    cfg: _config.TrainConfig,
    ckpt_dir: Path,
    device: torch.device,
    *,
    compile_model: bool,
    compile_mode: str,
    attention_backend: str,
) -> torch.nn.Module:
    if isinstance(cfg.model, _pi0_config.Pi0Config):
        model_cfg = cfg.model
        object.__setattr__(
            model_cfg, "dtype", getattr(cfg, "pytorch_training_precision", "bfloat16")
        )
    else:
        model_cfg = _pi0_config.Pi0Config(
            dtype=getattr(cfg, "pytorch_training_precision", "bfloat16"),
            action_dim=cfg.model.action_dim,
            action_horizon=cfg.model.action_horizon,
            max_token_len=cfg.model.max_token_len,
            paligemma_variant=getattr(cfg.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(cfg.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(cfg.model, "pi05", False),
        )

    model = make_torch_policy_module(
        model_cfg,
        compile_sample_actions=compile_model,
        compile_mode=compile_mode,
        attention_backend=attention_backend,
    ).to(device)
    safetensors.torch.load_model(
        model, ckpt_dir / "model.safetensors", strict=not cfg.advantage_estimator
    )
    model.eval()
    return model


def make_torch_policy_module(
    model_cfg,
    *,
    compile_sample_actions: bool,
    compile_mode: str,
    attention_backend: str,
) -> torch.nn.Module:
    signature = inspect.signature(_pi0_pytorch.PI0Pytorch)
    if "compile_sample_actions" in signature.parameters:
        return _pi0_pytorch.PI0Pytorch(
            model_cfg,
            compile_sample_actions=compile_sample_actions,
            compile_mode=compile_mode,
            attention_backend=attention_backend,
        )
    model = _pi0_pytorch.PI0Pytorch(model_cfg)
    if not compile_sample_actions and hasattr(type(model), "sample_actions"):
        model.sample_actions = type(model).sample_actions.__get__(model, type(model))
    return model


from openpi_tensorrt.deployment.weight_port import (
    convert_dense_kernel,
    copy_named_weight,
    port_gemma_transformer_weights,
    port_vision_tower_weights,
)


def run_checkpoint_port(args: argparse.Namespace) -> None:
    ckpt_dir, ckpt_format = classify_checkpoint_dir(args.checkpoint)
    if ckpt_format != "jax":
        raise ValueError(f"Expected JAX checkpoint with params/, got {ckpt_format}: {ckpt_dir}")
    try:
        import jax.numpy as jnp
        import numpy as np
        from flax.traverse_util import flatten_dict
    except Exception as exc:
        raise RuntimeError("JAX/Flax/Numpy are required to convert an Orbax checkpoint.") from exc

    cfg = _config.get_config(args.config_name)
    print("Instantiating PyTorch model skeleton...", flush=True)
    model = make_torch_policy_module(
        cfg.model,
        compile_sample_actions=False,
        compile_mode="default",
        attention_backend=args.attention_backend,
    )
    state = dict(model.state_dict())
    assigned: set[str] = set()

    print(f"Restoring JAX params from {ckpt_dir / 'params'}...", flush=True)
    params = _model.restore_params(ckpt_dir / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    flat_params = flatten_dict(params, sep=".")

    print("Converting SigLIP vision parameters...", flush=True)
    port_vision_tower_weights(flat_params, state, assigned)
    print("Converting PaliGemma language parameters...", flush=True)
    port_gemma_transformer_weights(
        flat_params,
        state,
        assigned,
        torch_prefix="paligemma_with_expert.paligemma.model.language_model",
        suffix="",
        width=2048,
        adaptive_norm=False,
    )
    print("Converting action expert parameters...", flush=True)
    port_gemma_transformer_weights(
        flat_params,
        state,
        assigned,
        torch_prefix="paligemma_with_expert.gemma_expert.model",
        suffix="_1",
        width=1024,
        adaptive_norm=cfg.model.pi05,
    )
    print("Converting action/time projection parameters...", flush=True)
    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        copy_named_weight(
            state, assigned, f"{name}.weight", convert_dense_kernel(flat_params[f"{name}.kernel"])
        )
        copy_named_weight(state, assigned, f"{name}.bias", flat_params[f"{name}.bias"])

    paligemma_lm_head = "paligemma_with_expert.paligemma.lm_head.weight"
    if paligemma_lm_head in state and paligemma_lm_head not in assigned:
        copy_named_weight(
            state,
            assigned,
            paligemma_lm_head,
            flat_params["PaliGemma.llm.embedder.input_embedding"],
        )

    expert_lm_head = "paligemma_with_expert.gemma_expert.lm_head.weight"
    if expert_lm_head in state and expert_lm_head not in assigned:
        state[expert_lm_head] = torch.zeros_like(state[expert_lm_head])
        assigned.add(expert_lm_head)

    unassigned = sorted(set(state) - assigned)
    if unassigned:
        raise RuntimeError(
            f"Converter did not assign {len(unassigned)} PyTorch tensors. First keys: {unassigned[:20]}"
        )

    print(f"Converted {len(assigned)} tensors.", flush=True)
    if args.dry_run:
        return

    print("Loading converted state into PyTorch model...", flush=True)
    model.load_state_dict(state, strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Saving {args.output / 'model.safetensors'}...", flush=True)
    safetensors.torch.save_model(model, args.output / "model.safetensors")
    if (ckpt_dir / "assets").exists() and not (args.output / "assets").exists():
        print("Copying assets...", flush=True)
        shutil.copytree(ckpt_dir / "assets", args.output / "assets")
    print(f"Saved PyTorch checkpoint to {args.output / 'model.safetensors'}")


def run_environment_check(args: argparse.Namespace) -> None:
    ckpt_dir, ckpt_format = classify_checkpoint_dir(args.checkpoint)
    packages = {}
    for module_name in (
        "torch",
        "safetensors",
        "onnx",
        "tensorrt",
        "tvm",
        "modelopt",
        "nvidia.modelopt",
    ):
        try:
            module = __import__(module_name)
            packages[module_name] = getattr(module, "__version__", "installed")
        except Exception as exc:
            packages[module_name] = f"missing: {type(exc).__name__}"

    result = {
        "checkpoint": str(ckpt_dir),
        "checkpoint_format": ckpt_format,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "torch_version": torch.__version__,
        "packages": packages,
    }
    if torch.cuda.is_available():
        result["cuda_devices"] = [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ]
    print(json.dumps(result, indent=2, sort_keys=True))


def run_torch_dataset_benchmark(args: argparse.Namespace) -> None:
    ckpt_dir = require_torch_checkpoint(args.checkpoint)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg = load_train_config(args.config_name, args.repo_id, args.batch_size, args.num_workers)
    model = load_torch_policy(
        cfg,
        ckpt_dir,
        device,
        compile_model=not args.eager,
        compile_mode=args.compile_mode,
        attention_backend=args.attention_backend,
    )
    loader = _data.create_data_loader(
        cfg, framework="pytorch", shuffle=False, skip_norm_stats=cfg.skip_norm_stats
    )
    iterator = iter(loader)

    total_batches = args.warmup_batches + args.measure_batches
    model_seconds = 0.0
    measured_samples = 0
    total_abs_err = 0.0
    total_elems = 0

    with torch.no_grad():
        for batch_idx in range(total_batches):
            observation, actions = next(iterator)
            observation = map_nested(lambda x: move_leaf_to_device(x, device), observation)
            actions = actions.to(device=device, dtype=torch.float32)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            pred_actions = model.sample_actions(
                device, observation, num_steps=args.num_denoise_steps
            ).to(torch.float32)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start

            if batch_idx < args.warmup_batches:
                print(f"warmup_batch={batch_idx} model_s={elapsed:.4f}")
                continue

            model_seconds += elapsed
            measured_samples += int(pred_actions.shape[0])
            abs_err = (pred_actions - actions).abs()
            total_abs_err += float(abs_err.sum().detach().cpu())
            total_elems += int(abs_err.numel())
            print(f"measure_batch={batch_idx - args.warmup_batches} model_s={elapsed:.4f}")

    summary = {
        "checkpoint": str(ckpt_dir),
        "config_name": args.config_name,
        "repo_id": str(Path(args.repo_id).resolve()) if args.repo_id else None,
        "batch_size": args.batch_size,
        "compile": not args.eager,
        "compile_mode": args.compile_mode if not args.eager else None,
        "attention_backend": args.attention_backend,
        "num_denoise_steps": args.num_denoise_steps,
        "model_seconds": model_seconds,
        "samples": measured_samples,
        "samples_per_second": measured_samples / model_seconds if model_seconds else None,
        "action_l1_mae": total_abs_err / total_elems if total_elems else None,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
