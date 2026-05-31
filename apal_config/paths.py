from __future__ import annotations

from pathlib import Path
from typing import Any


def resolve_workspace_path(path_like: str | Path, base_dir: Path) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else base_dir / path


def sanitize_experiment_name(name: object) -> str:
    raw = str(name or "default").strip()
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in raw)
    return safe or "default"


def resolve_checkpoint_paths(config_obj: Any, base_dir: Path) -> dict[str, Path]:
    root = resolve_workspace_path(getattr(config_obj, "checkpoint_root", "checkpoints"), base_dir)
    experiment_name = sanitize_experiment_name(getattr(config_obj, "experiment_name", "default"))
    model_dir = root / experiment_name
    best_model_dir = model_dir / "bestmodel"
    return {
        "model_dir": model_dir,
        "checkpoint_path": model_dir / "latest_checkpoint.pth",
        "best_model_dir": best_model_dir,
        "best_model_path": best_model_dir / "best_model.pth",
        "best_model_meta_path": best_model_dir / "best_model_meta.json",
    }
