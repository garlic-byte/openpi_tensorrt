"""JAX-to-PyTorch tensor name and layout porting rules."""

from __future__ import annotations

from typing import Any

import torch


def tensor_from_jax_array(array, *, dtype: torch.dtype) -> torch.Tensor:
    tensor = torch.from_numpy(array.astype("float32") if str(array.dtype) == "bfloat16" else array)
    return tensor.to(dtype=dtype)


def copy_named_weight(state: dict[str, torch.Tensor], assigned: set[str], name: str, array) -> None:
    if name not in state:
        raise KeyError(f"PyTorch state_dict has no key: {name}")
    tensor = tensor_from_jax_array(array, dtype=state[name].dtype)
    if tuple(tensor.shape) != tuple(state[name].shape):
        raise ValueError(
            f"Shape mismatch for {name}: converted={tuple(tensor.shape)} target={tuple(state[name].shape)}"
        )
    state[name] = tensor
    assigned.add(name)


def convert_dense_kernel(array):
    return array.T


def convert_attention_input_kernel(array):
    return array.reshape(array.shape[0], -1).T


def convert_gemma_attention_kernel(array):
    return array.transpose(0, 2, 1).reshape(-1, array.shape[-2])


def convert_attention_output_kernel(array):
    return array.reshape(-1, array.shape[-1]).T


def port_vision_tower_weights(
    flat_params: dict[str, Any], state: dict[str, torch.Tensor], assigned: set[str]
) -> None:
    prefix = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
    copy_named_weight(
        state,
        assigned,
        f"{prefix}.embeddings.patch_embedding.weight",
        flat_params["PaliGemma.img.embedding.kernel"].transpose(3, 2, 0, 1),
    )
    copy_named_weight(
        state,
        assigned,
        f"{prefix}.embeddings.patch_embedding.bias",
        flat_params["PaliGemma.img.embedding.bias"],
    )
    copy_named_weight(
        state,
        assigned,
        f"{prefix}.embeddings.position_embedding.weight",
        flat_params["PaliGemma.img.pos_embedding"][0],
    )
    copy_named_weight(
        state,
        assigned,
        f"{prefix}.post_layernorm.weight",
        flat_params["PaliGemma.img.Transformer.encoder_norm.scale"],
    )
    copy_named_weight(
        state,
        assigned,
        f"{prefix}.post_layernorm.bias",
        flat_params["PaliGemma.img.Transformer.encoder_norm.bias"],
    )
    copy_named_weight(
        state,
        assigned,
        "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight",
        convert_dense_kernel(flat_params["PaliGemma.img.head.kernel"]),
    )
    copy_named_weight(
        state,
        assigned,
        "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias",
        flat_params["PaliGemma.img.head.bias"],
    )

    for layer_idx in range(
        flat_params["PaliGemma.img.Transformer.encoderblock.LayerNorm_0.scale"].shape[0]
    ):
        layer = f"{prefix}.encoder.layers.{layer_idx}"
        copy_named_weight(
            state,
            assigned,
            f"{layer}.layer_norm1.weight",
            flat_params["PaliGemma.img.Transformer.encoderblock.LayerNorm_0.scale"][layer_idx],
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.layer_norm1.bias",
            flat_params["PaliGemma.img.Transformer.encoderblock.LayerNorm_0.bias"][layer_idx],
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.layer_norm2.weight",
            flat_params["PaliGemma.img.Transformer.encoderblock.LayerNorm_1.scale"][layer_idx],
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.layer_norm2.bias",
            flat_params["PaliGemma.img.Transformer.encoderblock.LayerNorm_1.bias"][layer_idx],
        )
        for flax_name, torch_name in (("key", "k_proj"), ("value", "v_proj"), ("query", "q_proj")):
            copy_named_weight(
                state,
                assigned,
                f"{layer}.self_attn.{torch_name}.weight",
                convert_attention_input_kernel(
                    flat_params[
                        f"PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.{flax_name}.kernel"
                    ][layer_idx]
                ),
            )
            copy_named_weight(
                state,
                assigned,
                f"{layer}.self_attn.{torch_name}.bias",
                flat_params[
                    f"PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.{flax_name}.bias"
                ][layer_idx].reshape(-1),
            )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.self_attn.out_proj.weight",
            convert_attention_output_kernel(
                flat_params[
                    "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.out.kernel"
                ][layer_idx]
            ),
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.self_attn.out_proj.bias",
            flat_params[
                "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.out.bias"
            ][layer_idx],
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.mlp.fc1.weight",
            convert_dense_kernel(
                flat_params["PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_0.kernel"][
                    layer_idx
                ]
            ),
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.mlp.fc1.bias",
            flat_params["PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_0.bias"][
                layer_idx
            ],
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.mlp.fc2.weight",
            convert_dense_kernel(
                flat_params["PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_1.kernel"][
                    layer_idx
                ]
            ),
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.mlp.fc2.bias",
            flat_params["PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_1.bias"][
                layer_idx
            ],
        )


def port_gemma_transformer_weights(
    flat_params: dict[str, Any],
    state: dict[str, torch.Tensor],
    assigned: set[str],
    *,
    torch_prefix: str,
    suffix: str,
    width: int,
    adaptive_norm: bool,
) -> None:
    if suffix == "":
        copy_named_weight(
            state,
            assigned,
            f"{torch_prefix}.embed_tokens.weight",
            flat_params["PaliGemma.llm.embedder.input_embedding"],
        )
        copy_named_weight(
            state,
            assigned,
            f"{torch_prefix}.norm.weight",
            flat_params["PaliGemma.llm.final_norm.scale"],
        )
    elif adaptive_norm:
        copy_named_weight(
            state,
            assigned,
            f"{torch_prefix}.norm.dense.weight",
            convert_dense_kernel(flat_params[f"PaliGemma.llm.final_norm{suffix}.Dense_0.kernel"]),
        )
        copy_named_weight(
            state,
            assigned,
            f"{torch_prefix}.norm.dense.bias",
            flat_params[f"PaliGemma.llm.final_norm{suffix}.Dense_0.bias"],
        )

    q_key = f"PaliGemma.llm.layers.attn.q_einsum{suffix}.w"
    depth = flat_params[q_key].shape[0]
    for layer_idx in range(depth):
        layer = f"{torch_prefix}.layers.{layer_idx}"
        copy_named_weight(
            state,
            assigned,
            f"{layer}.self_attn.q_proj.weight",
            convert_gemma_attention_kernel(flat_params[q_key][layer_idx]),
        )
        kv = flat_params[f"PaliGemma.llm.layers.attn.kv_einsum{suffix}.w"][layer_idx]
        copy_named_weight(
            state,
            assigned,
            f"{layer}.self_attn.k_proj.weight",
            convert_gemma_attention_kernel(kv[0]),
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.self_attn.v_proj.weight",
            convert_gemma_attention_kernel(kv[1]),
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.self_attn.o_proj.weight",
            convert_attention_output_kernel(
                flat_params[f"PaliGemma.llm.layers.attn.attn_vec_einsum{suffix}.w"][layer_idx]
            ),
        )
        gating = flat_params[f"PaliGemma.llm.layers.mlp{suffix}.gating_einsum"][layer_idx]
        copy_named_weight(
            state, assigned, f"{layer}.mlp.gate_proj.weight", convert_dense_kernel(gating[0])
        )
        copy_named_weight(
            state, assigned, f"{layer}.mlp.up_proj.weight", convert_dense_kernel(gating[1])
        )
        copy_named_weight(
            state,
            assigned,
            f"{layer}.mlp.down_proj.weight",
            convert_dense_kernel(
                flat_params[f"PaliGemma.llm.layers.mlp{suffix}.linear"][layer_idx]
            ),
        )

        if adaptive_norm:
            for flax_norm, torch_norm in (
                ("pre_attention_norm", "input_layernorm"),
                ("pre_ffw_norm", "post_attention_layernorm"),
            ):
                copy_named_weight(
                    state,
                    assigned,
                    f"{layer}.{torch_norm}.dense.weight",
                    convert_dense_kernel(
                        flat_params[f"PaliGemma.llm.layers.{flax_norm}{suffix}.Dense_0.kernel"][
                            layer_idx
                        ]
                    ),
                )
                copy_named_weight(
                    state,
                    assigned,
                    f"{layer}.{torch_norm}.dense.bias",
                    flat_params[f"PaliGemma.llm.layers.{flax_norm}{suffix}.Dense_0.bias"][
                        layer_idx
                    ],
                )
        else:
            copy_named_weight(
                state,
                assigned,
                f"{layer}.input_layernorm.weight",
                flat_params[f"PaliGemma.llm.layers.pre_attention_norm{suffix}.scale"][
                    layer_idx
                ].reshape(width),
            )
            copy_named_weight(
                state,
                assigned,
                f"{layer}.post_attention_layernorm.weight",
                flat_params[f"PaliGemma.llm.layers.pre_ffw_norm{suffix}.scale"][layer_idx].reshape(
                    width
                ),
            )
