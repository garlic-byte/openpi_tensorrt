"""Patch a local LeRobot dataset so Kai0 can load its modalities."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC_DTYPES = {
    "float32",
    "float64",
    "int64",
    "int32",
    "int16",
    "int8",
    "uint64",
    "uint32",
    "uint16",
    "uint8",
}
IMAGE_COLUMN_ALIASES = {
    "observation.images.top_head": "observation.images.cam_front",
    "observation.images.hand_left": "observation.images.cam_left",
    "observation.images.hand_right": "observation.images.cam_right",
}
STATE_COLUMN_ALIASES = {"observation.state": "observation.qpos"}


def read_metadata_json(path: Path) -> dict:
    """Read one JSON metadata file."""

    return json.loads(path.read_text())


def read_metadata_jsonl(path: Path) -> list[dict]:
    """Read a LeRobot JSONL metadata file."""

    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_metadata_json(path: Path, data: dict) -> None:
    """Write normalized JSON metadata."""

    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def copy_metadata_backup(path: Path, suffix: str, overwrite: bool) -> Path:
    """Copy a metadata file before in-place repair."""

    backup = path.with_name(path.name + suffix)
    if backup.exists() and not overwrite:
        return backup
    shutil.copy2(path, backup)
    return backup


def parquet_path_for_episode(dataset: Path, info: dict, episode_index: int) -> Path:
    """Resolve one episode parquet from LeRobot path templates."""

    chunk_size = int(info.get("chunks_size", 1000))
    return dataset / info["data_path"].format(
        episode_chunk=episode_index // chunk_size,
        episode_index=episode_index,
    )


def add_kai0_feature_aliases(dataset: Path, info: dict, copy_videos: bool) -> list[str]:
    """Add Kai0-compatible feature names and matching video directories."""

    changes: list[str] = []
    features = info.setdefault("features", {})
    for alias, source in {**IMAGE_COLUMN_ALIASES, **STATE_COLUMN_ALIASES}.items():
        if source not in features:
            raise KeyError(f"Missing source feature: {source}")
        if alias not in features:
            features[alias] = dict(features[source])
            changes.append(f"feature {alias} -> {source}")

    if not info.get("video_path"):
        return changes
    for chunk_dir in sorted((dataset / "videos").glob("chunk-*")):
        if not chunk_dir.is_dir():
            continue
        for alias, source in IMAGE_COLUMN_ALIASES.items():
            source_dir = chunk_dir / source
            alias_dir = chunk_dir / alias
            if not source_dir.exists():
                raise FileNotFoundError(f"Missing source video directory: {source_dir}")
            if alias_dir.exists():
                continue
            if copy_videos:
                shutil.copytree(source_dir, alias_dir)
                changes.append(f"copied videos {alias_dir} from {source_dir.name}")
            else:
                alias_dir.symlink_to(source_dir.name, target_is_directory=True)
                changes.append(f"linked videos {alias_dir} -> {source_dir.name}")
    return changes


def numeric_column_matrix(series: pd.Series, width: int) -> np.ndarray:
    """Convert scalar/list parquet cells into a 2D numeric matrix."""

    values = series.to_list()
    if width == 1:
        return np.asarray(values, dtype=np.float64).reshape(-1, 1)
    return np.stack(
        [np.asarray(value, dtype=np.float64).reshape(width) for value in values], axis=0
    )


def repair_episode_tables(
    dataset: Path, info: dict, episodes: list[dict], add_aliases: bool
) -> int:
    """Patch timestamps and optional Kai0 column aliases inside parquet files."""

    fps = float(info["fps"])
    changed_files = 0
    for episode in episodes:
        path = parquet_path_for_episode(dataset, info, int(episode["episode_index"]))
        frame = pd.read_parquet(path)
        changed = False
        expected_ts = (frame["frame_index"].to_numpy(dtype=np.float64) / fps).astype(np.float32)
        if "timestamp" not in frame.columns or not np.allclose(
            frame["timestamp"].to_numpy(dtype=np.float32), expected_ts
        ):
            frame["timestamp"] = expected_ts
            changed = True
        if add_aliases:
            for alias, source in STATE_COLUMN_ALIASES.items():
                if alias not in frame.columns:
                    if source not in frame.columns:
                        raise KeyError(f"Missing source column {source} in {path}")
                    frame[alias] = frame[source]
                    changed = True
        if changed:
            frame.to_parquet(path, index=False)
            changed_files += 1
    return changed_files


def refresh_episode_stats(dataset: Path, info: dict, episodes: list[dict]) -> int:
    """Regenerate per-episode stats for numeric features."""

    features = info["features"]
    numeric_keys = [key for key, spec in features.items() if spec.get("dtype") in NUMERIC_DTYPES]
    lines: list[str] = []
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        frame = pd.read_parquet(parquet_path_for_episode(dataset, info, episode_index))
        stats: dict[str, dict] = {}
        for key in numeric_keys:
            if key not in frame.columns:
                continue
            shape = features[key].get("shape") or [1]
            width = int(np.prod(shape))
            values = numeric_column_matrix(frame[key], width).reshape(len(frame), *shape)
            stats[key] = {
                "min": np.nanmin(values, axis=0).tolist(),
                "max": np.nanmax(values, axis=0).tolist(),
                "mean": np.nanmean(values, axis=0).tolist(),
                "std": np.nanstd(values, axis=0).tolist(),
                "count": [int(values.shape[0])],
            }
        lines.append(
            json.dumps({"episode_index": episode_index, "stats": stats}, separators=(",", ":"))
        )
    (dataset / "meta" / "episodes_stats.jsonl").write_text("\n".join(lines) + "\n")
    return len(lines)


def verify_lerobot_metadata(dataset: Path) -> None:
    """Load LeRobot metadata after repair as a sanity check."""

    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

    metadata = LeRobotDatasetMetadata(str(dataset))
    print("metadata ok:", f"episodes={len(metadata.episodes)}", f"stats_keys={len(metadata.stats)}")
