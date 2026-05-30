from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from openpi_tensorrt.config import EngineRunConfig, Kai0DataConfig, PathCheckConfig
from openpi_tensorrt.contract import (
    ACTION_DIM,
    ACTION_HORIZON,
    CAMERA_STREAMS,
    ENGINE_FEEDS,
    KAI0_FIELD_MAP,
)
from openpi_tensorrt.data.lerobot_kai0_repair import copy_metadata_backup, read_metadata_json
from openpi_tensorrt.eval.numeric import describe_array

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SCRIPTS = {
    "build_trt_engine.py",
    "build_trt_precision_engine.py",
    "export_jax_to_trt.py",
    "repair_kai0_dataset.py",
    "run_backend_benchmark.py",
    "run_backend_validation.py",
}


def test_script_surface_is_jax_to_trt_only() -> None:
    actual = {
        path.name
        for path in (ROOT / "openpi_tensorrt" / "scripts").glob("*.py")
        if path.name != "__init__.py"
    }
    assert actual == EXPECTED_SCRIPTS
    assert not (ROOT / "scripts").exists()
    assert not (ROOT / "vendor").exists()


def test_trt_io_contract() -> None:
    assert ACTION_HORIZON == 50
    assert ACTION_DIM == 32
    assert CAMERA_STREAMS == ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    assert ENGINE_FEEDS[:4] == ("state", "tokenized_prompt", "tokenized_prompt_mask", "noise")
    assert len(ENGINE_FEEDS) == 10


def test_kai0_repack_contract() -> None:
    assert KAI0_FIELD_MAP["images"] == {
        "top_head": "observation.images.cam_front",
        "hand_left": "observation.images.cam_left",
        "hand_right": "observation.images.cam_right",
    }
    assert KAI0_FIELD_MAP["state"] == "observation.qpos"
    assert KAI0_FIELD_MAP["actions"] == "action"


def test_configs_are_explicit(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    assets_dir = tmp_path / "assets"
    engine = tmp_path / "model.engine"
    dataset.mkdir()
    assets_dir.mkdir()
    engine.write_bytes(b"engine")

    PathCheckConfig(dataset=dataset, assets_dir=assets_dir, engine=engine).validate()
    data_config = Kai0DataConfig(dataset=dataset, assets_dir=assets_dir)
    engine_config = EngineRunConfig(engine_path=engine)

    assert data_config.asset_id == "OpenDriveLab-org/Kai0"
    assert data_config.config_name == "pi05_flatten_fold_normal"
    assert engine_config.action_horizon == ACTION_HORIZON
    assert engine_config.action_dim == ACTION_DIM


def test_numeric_summary_handles_empty_and_values() -> None:
    assert describe_array(np.asarray([], dtype=np.float32))["mean"] == 0.0

    summary = describe_array(np.asarray([1.0, 2.0, 3.0], dtype=np.float32))
    assert summary["mean"] == 2.0
    assert summary["min"] == 1.0
    assert summary["max"] == 3.0


def test_dataset_repair_file_helpers(tmp_path: Path) -> None:
    path = tmp_path / "meta.json"
    path.write_text('{"ok": true}\n')

    assert read_metadata_json(path) == {"ok": True}
    assert copy_metadata_backup(path, ".bak", overwrite=False).exists()


def test_key_cli_help_commands() -> None:
    commands = [
        [sys.executable, "openpi_tensorrt/scripts/export_jax_to_trt.py", "--help"],
        [sys.executable, "openpi_tensorrt/scripts/run_backend_benchmark.py", "--help"],
        [sys.executable, "openpi_tensorrt/scripts/build_trt_engine.py", "--help"],
        [sys.executable, "openpi_tensorrt/scripts/build_trt_precision_engine.py", "--help"],
        [sys.executable, "openpi_tensorrt/scripts/repair_kai0_dataset.py", "--help"],
        [sys.executable, "openpi_tensorrt/scripts/run_backend_validation.py", "--help"],
    ]
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout
