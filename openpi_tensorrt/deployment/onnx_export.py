"""ONNX export helpers for the converted PI0 PyTorch checkpoint."""

from __future__ import annotations

import argparse
import json

import torch

from openpi_tensorrt.deployment.checkpoint_export import (
    _data,
    _model,
    _pi0_pytorch,
    load_torch_policy,
    load_train_config,
    map_nested,
    move_leaf_to_device,
    require_torch_checkpoint,
)


class Pi0ActionOnnxModule(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, image_keys: list[str], num_steps: int):
        super().__init__()
        self.model = model
        self.image_keys = image_keys
        self.num_steps = num_steps

    def forward(
        self,
        state: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.Tensor,
        noise: torch.Tensor,
        *image_and_mask_tensors: torch.Tensor,
    ) -> torch.Tensor:
        num_images = len(self.image_keys)
        images = {key: image_and_mask_tensors[index] for index, key in enumerate(self.image_keys)}
        image_masks = {
            key: image_and_mask_tensors[num_images + index]
            for index, key in enumerate(self.image_keys)
        }
        observation = _model.Observation(
            images=images,
            image_masks=image_masks,
            state=state,
            tokenized_prompt=tokenized_prompt,
            tokenized_prompt_mask=tokenized_prompt_mask,
        )
        return self.model.sample_actions(
            state.device, observation, noise=noise, num_steps=self.num_steps
        )


def patch_onnx_timestep_embedding() -> None:
    def create_sinusoidal_pos_embedding(
        time: torch.Tensor, dimension: int, min_period: float, max_period: float, device="cpu"
    ) -> torch.Tensor:
        if dimension % 2 != 0:
            raise ValueError(f"dimension ({dimension}) must be divisible by 2")
        if time.ndim != 1:
            raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")
        fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32, device=device)
        ratio = torch.tensor(max_period / min_period, dtype=torch.float32, device=device)
        period = torch.tensor(min_period, dtype=torch.float32, device=device) * torch.pow(
            ratio, fraction
        )
        scaling_factor = (2.0 * torch.pi) / period
        sin_input = scaling_factor[None, :] * time[:, None].to(torch.float32)
        return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)

    _pi0_pytorch.create_sinusoidal_pos_embedding = create_sinusoidal_pos_embedding
    try:
        from transformers.models.gemma import modeling_gemma

        modeling_gemma.GemmaRMSNorm.extra_repr = lambda self: f"eps={self.eps}"
    except Exception:
        pass


def run_onnx_export(args: argparse.Namespace) -> None:
    ckpt_dir = require_torch_checkpoint(args.checkpoint)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg = load_train_config(args.config_name, args.repo_id, args.batch_size, args.num_workers)
    model = load_torch_policy(
        cfg,
        ckpt_dir,
        device,
        compile_model=False,
        compile_mode="default",
        attention_backend=args.attention_backend,
    )
    try:
        loader = _data.create_data_loader(
            cfg, framework="pytorch", shuffle=False, skip_norm_stats=cfg.skip_norm_stats
        )
        observation, _ = next(iter(loader))
        observation = map_nested(lambda x: move_leaf_to_device(x, device), observation)
    except TypeError as exc:
        print(
            f"Falling back to synthetic ONNX example inputs because data loader failed: {exc}",
            flush=True,
        )
        batch = args.batch_size
        image_keys = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
        observation = _model.Observation(
            images={
                key: torch.zeros(batch, 3, 224, 224, dtype=torch.float32, device=device)
                for key in image_keys
            },
            image_masks={
                key: torch.ones(batch, dtype=torch.bool, device=device) for key in image_keys
            },
            state=torch.zeros(batch, cfg.model.action_dim, dtype=torch.float32, device=device),
            tokenized_prompt=torch.zeros(
                batch, cfg.model.max_token_len, dtype=torch.long, device=device
            ),
            tokenized_prompt_mask=torch.ones(
                batch, cfg.model.max_token_len, dtype=torch.bool, device=device
            ),
        )

    default_image_keys = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
    image_keys = [key for key in default_image_keys if key in observation.images]
    if len(image_keys) != len(default_image_keys):
        image_keys = list(observation.images)

    batch_shape = observation.state.shape[:-1]
    noise = torch.zeros(
        (*batch_shape, cfg.model.action_horizon, cfg.model.action_dim),
        dtype=torch.float32,
        device=device,
    )
    example_inputs: list[torch.Tensor] = [
        observation.state,
        observation.tokenized_prompt,
        observation.tokenized_prompt_mask,
        noise,
    ]
    input_names = ["state", "tokenized_prompt", "tokenized_prompt_mask", "noise"]
    for key in image_keys:
        example_inputs.append(observation.images[key])
        input_names.append(f"image__{key}")
    for key in image_keys:
        mask = observation.image_masks.get(
            key,
            torch.ones(batch_shape, dtype=torch.bool, device=device),
        )
        example_inputs.append(mask)
        input_names.append(f"image_mask__{key}")

    dynamic_axes = None
    if args.dynamic_batch:
        dynamic_axes = {name: {0: "batch"} for name in input_names}
        dynamic_axes["actions"] = {0: "batch"}

    patch_onnx_timestep_embedding()
    wrapper = Pi0ActionOnnxModule(model, image_keys, args.num_denoise_steps).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            tuple(example_inputs),
            args.output,
            input_names=input_names,
            output_names=["actions"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=args.dynamo,
            external_data=True,
        )
    print(f"Exported ONNX model to {args.output}")
    print(
        json.dumps(
            {"input_names": input_names, "output_names": ["actions"], "image_keys": image_keys},
            indent=2,
        )
    )
