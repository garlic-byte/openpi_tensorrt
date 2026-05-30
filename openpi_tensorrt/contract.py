"""Tensor and dataset contracts for the Kai0 TensorRT workflows."""

from __future__ import annotations

ACTION_HORIZON = 50
ACTION_DIM = 32
ACTION_OUTPUT = "actions"
CAMERA_STREAMS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ENGINE_FEEDS = (
    "state",
    "tokenized_prompt",
    "tokenized_prompt_mask",
    "noise",
    "image__base_0_rgb",
    "image__left_wrist_0_rgb",
    "image__right_wrist_0_rgb",
    "image_mask__base_0_rgb",
    "image_mask__left_wrist_0_rgb",
    "image_mask__right_wrist_0_rgb",
)

# Local Dagger datasets use robot collection names. Kai0 expects normalized
# OpenPI names, so every dataset-facing workflow shares this exact repack map.
KAI0_FIELD_MAP = {
    "images": {
        "top_head": "observation.images.cam_front",
        "hand_left": "observation.images.cam_left",
        "hand_right": "observation.images.cam_right",
    },
    "state": "observation.qpos",
    "actions": "action",
}
