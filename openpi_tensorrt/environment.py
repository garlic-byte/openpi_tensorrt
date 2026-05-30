"""Process setup for running the vendored Kai0/OpenPI tree from source."""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path
from typing import Any


def project_root() -> Path:
    """Return the repository root regardless of the caller's cwd."""

    return Path(__file__).resolve().parents[1]


def prepend_dependency_sources() -> None:
    """Make the checked-in dependency tree importable before OpenPI imports."""

    root = project_root()
    candidates = (
        root / "dependencies" / "kai0" / "src",
        root / "dependencies" / "kai0" / "packages" / "openpi-client" / "src",
    )
    for path in reversed(candidates):
        path_text = str(path)
        if path.exists() and path_text not in sys.path:
            sys.path.insert(0, path_text)


def relax_dataclass_replace() -> None:
    """Drop unknown dataclass keys to tolerate small Kai0 config skew."""

    original_replace = dataclasses.replace
    if getattr(original_replace, "_openpi_tensorrt_relaxed", False):
        return

    def guarded_replace(obj: Any, **changes: Any):
        if dataclasses.is_dataclass(obj):
            allowed = {field.name for field in dataclasses.fields(obj)}
            changes = {key: value for key, value in changes.items() if key in allowed}
        return original_replace(obj, **changes)

    guarded_replace._openpi_tensorrt_relaxed = True  # type: ignore[attr-defined]
    dataclasses.replace = guarded_replace


def prepare_openpi_process() -> None:
    """Apply JAX memory defaults and import-path setup for all entrypoints."""

    prepend_dependency_sources()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    relax_dataclass_replace()
