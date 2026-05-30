"""Dataclass configs used by command-line workflows."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from openpi_tensorrt.contract import ACTION_DIM, ACTION_HORIZON


@dataclasses.dataclass(frozen=True)
class PathCheckConfig:
    """Paths that must exist before running dataset-to-engine validation."""

    dataset: Path
    """LeRobot dataset root, relative to the project when possible."""
    assets_dir: Path
    """OpenPI/Kai0 asset directory copied next to the converted checkpoint."""
    engine: Path
    """TensorRT engine file produced from the exported ONNX graph."""

    def validate(self) -> None:
        for label, path in (
            ("dataset", self.dataset),
            ("assets", self.assets_dir),
            ("engine", self.engine),
        ):
            if not path.exists():
                raise FileNotFoundError(f"Missing {label} path: {path}")


@dataclasses.dataclass(frozen=True)
class Kai0DataConfig:
    """Loader configuration for collecting model inputs from a dataset."""

    dataset: Path
    """LeRobot dataset directory."""
    assets_dir: Path
    """Directory containing Kai0 normalization assets."""
    asset_id: str = "OpenDriveLab-org/Kai0"
    """Asset identifier expected by the Kai0 config."""
    config_name: str = "pi05_flatten_fold_normal"
    """OpenPI training config used only to build the dataloader."""
    batch_size: int = 1
    """Dataset batch size. TRT comparison keeps this at one."""
    num_workers: int = 0
    """Worker count; zero avoids multiprocessing surprises in smoke tests."""


@dataclasses.dataclass(frozen=True)
class EngineRunConfig:
    """Runtime shape contract for the fixed-shape PI0 TensorRT engine."""

    engine_path: Path
    """Serialized TensorRT engine path."""
    device: str = "cuda"
    """Torch device used for input and output tensors."""
    action_horizon: int = ACTION_HORIZON
    """Number of predicted action steps."""
    action_dim: int = ACTION_DIM
    """Action vector width per step."""
