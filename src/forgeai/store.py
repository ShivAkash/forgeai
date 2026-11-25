"""Atomic JSON and YAML persistence for typed pipeline artifacts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def save_json(path: Path | str, model: BaseModel) -> None:
    _atomic_write(Path(path), model.model_dump_json(indent=2) + "\n")


def load_json(path: Path | str, model_type: type[T]) -> T:
    return model_type.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_yaml(path: Path | str, model: BaseModel) -> None:
    serialized = yaml.safe_dump(
        model.model_dump(mode="json"), sort_keys=False, allow_unicode=True
    )
    _atomic_write(Path(path), serialized)


def save_text(path: Path | str, content: str) -> None:
    _atomic_write(Path(path), content)


def load_yaml(path: Path | str, model_type: type[T]) -> T:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return model_type.model_validate(value)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
