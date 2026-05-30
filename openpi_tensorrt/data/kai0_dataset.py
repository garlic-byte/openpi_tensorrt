"""Kai0 dataset construction and input archive collection."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from openpi_tensorrt.config import Kai0DataConfig
from openpi_tensorrt.contract import CAMERA_STREAMS, ENGINE_FEEDS, KAI0_FIELD_MAP
from openpi_tensorrt.environment import prepare_openpi_process


def make_kai0_train_config(config: Kai0DataConfig):
    """Build an OpenPI train config pointed at a local LeRobot dataset."""

    prepare_openpi_process()
    import openpi.training.config as train_config_lib
    import openpi.transforms as transforms_lib

    base_config = train_config_lib.get_config(config.config_name)
    assets = train_config_lib.AssetsConfig(
        assets_dir=str(config.assets_dir),
        asset_id=config.asset_id,
    )
    repack = transforms_lib.Group(inputs=[transforms_lib.RepackTransform(KAI0_FIELD_MAP)])
    return dataclasses.replace(
        base_config,
        data=dataclasses.replace(
            base_config.data,
            repo_id=str(config.dataset.resolve()),
            assets=assets,
            repack_transforms=repack,
        ),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )


def open_kai0_loader(config: Kai0DataConfig):
    """Create the PyTorch OpenPI loader used by validation and benchmarking."""

    prepare_openpi_process()
    import openpi.training.data_loader as data_loader_lib

    train_config = make_kai0_train_config(config)
    return data_loader_lib.create_data_loader(
        train_config,
        framework="pytorch",
        shuffle=False,
        skip_norm_stats=True,
    )


def read_input_bundle(path: Path, samples: int | None = None) -> dict[str, np.ndarray]:
    """Load a `.npz` TensorRT input bundle."""

    data = np.load(path)
    if samples is None:
        return {name: data[name] for name in data.files}
    return {name: data[name][:samples] for name in data.files}


def write_input_bundle(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Persist fixed-shape backend inputs and print their shapes."""

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(
        json.dumps({key: list(value.shape) for key, value in arrays.items()}, indent=2), flush=True
    )


def collect_backend_inputs(loader, sample_count: int) -> dict[str, np.ndarray]:
    """Collect dataset observations into the static ONNX/TensorRT feed order."""

    buffers: dict[str, list[np.ndarray]] = {name: [] for name in ENGINE_FEEDS}
    for index, (observation, _) in enumerate(loader):
        if index >= sample_count:
            break
        buffers["state"].append(observation.state.numpy().astype(np.float32))
        buffers["tokenized_prompt"].append(observation.tokenized_prompt.numpy().astype(np.int64))
        buffers["tokenized_prompt_mask"].append(
            observation.tokenized_prompt_mask.numpy().astype(bool)
        )
        buffers["noise"].append(np.zeros((1, 50, 32), dtype=np.float32))
        for camera in CAMERA_STREAMS:
            buffers[f"image__{camera}"].append(
                observation.images[camera].numpy().astype(np.float32)
            )
            buffers[f"image_mask__{camera}"].append(
                observation.image_masks[camera].numpy().astype(bool)
            )
        if (index + 1) % 50 == 0:
            print(f"collected {index + 1}/{sample_count}", flush=True)
    return {name: np.concatenate(values, axis=0) for name, values in buffers.items()}


def sample_ranges(total: int, batch_size: int):
    """Yield half-open ranges for fixed-size backend loops."""

    for start in range(0, total, batch_size):
        yield start, min(total, start + batch_size)
