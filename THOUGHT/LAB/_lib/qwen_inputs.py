"""Read-only preflight for the local Eigen Buddy student."""
from pathlib import Path

from .env_paths import qwen_05b_dir


def require_student(*, config: bool = False) -> Path:
    root = qwen_05b_dir()
    names = ["model.safetensors", "tokenizer.json"]
    if config:
        names.append("config.json")
    missing = [name for name in names if not (root / name).is_file() or not (root / name).stat().st_size]
    if missing:
        raise FileNotFoundError(
            f"Local Qwen student at {root} missing or empty: {', '.join(missing)}. "
            "Set THOUGHT_QWEN_05B_DIR to a complete local copy when needed."
        )
    return root
