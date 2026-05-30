#!/usr/bin/env python3
"""Repair a local LeRobot dataset for Kai0/OpenPI loading."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openpi_tensorrt.data.lerobot_kai0_repair import (
    add_kai0_feature_aliases,
    copy_metadata_backup,
    read_metadata_json,
    read_metadata_jsonl,
    refresh_episode_stats,
    repair_episode_tables,
    verify_lerobot_metadata,
    write_metadata_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/demo"))
    parser.add_argument("--backup-suffix", default=".bak_before_kai0_repair")
    parser.add_argument("--overwrite-backup", action="store_true")
    parser.add_argument("--no-model-aliases", action="store_true")
    parser.add_argument("--copy-videos", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = args.dataset.resolve()
    meta_dir = dataset / "meta"
    info_path = meta_dir / "info.json"
    episodes_path = meta_dir / "episodes.jsonl"
    stats_path = meta_dir / "episodes_stats.jsonl"

    if not dataset.exists():
        raise FileNotFoundError(f"Dataset does not exist: {dataset}")
    for path in (info_path, episodes_path, stats_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required metadata file: {path}")

    copy_metadata_backup(info_path, args.backup_suffix, args.overwrite_backup)
    copy_metadata_backup(stats_path, args.backup_suffix, args.overwrite_backup)
    info = read_metadata_json(info_path)
    episodes = read_metadata_jsonl(episodes_path)

    alias_changes: list[str] = []
    should_alias = not args.no_model_aliases
    if should_alias:
        alias_changes = add_kai0_feature_aliases(dataset, info, copy_videos=args.copy_videos)
        write_metadata_json(info_path, info)

    parquet_updates = repair_episode_tables(dataset, info, episodes, add_aliases=should_alias)
    stats_count = refresh_episode_stats(dataset, info, episodes)
    print(f"dataset: {dataset}")
    print(f"episodes: {len(episodes)}")
    print(f"parquet files updated: {parquet_updates}")
    print(f"episode stats written: {stats_count}")
    print("aliases added:")
    for item in alias_changes or ["none"]:
        print(f"  - {item}")
    if not args.skip_verify:
        verify_lerobot_metadata(dataset)


if __name__ == "__main__":
    main()
