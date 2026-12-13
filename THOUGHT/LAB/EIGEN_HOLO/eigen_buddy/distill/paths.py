"""Resolve local distillation inputs and generated outputs only when requested."""

from contextlib import contextmanager
import json
import os
from pathlib import Path

from _lib import env_paths


_NAMESPACE = "eigen_buddy/distill"
_DISTILL = Path(__file__).resolve().parent


def model_dir() -> Path:
    return env_paths.qwen_27b_dir()


def artifact(name: str) -> Path:
    """Locate a precomputed input. An explicit input folder takes precedence."""
    override = os.environ.get("THOUGHT_EIGEN_DISTILL_DIR")
    if override:
        return Path(override).expanduser() / name
    generated = env_paths.outputs_dir(_NAMESPACE) / name
    if generated.is_file():
        return generated
    for directory in ("distilled", "train/distilled", "eval/distilled"):
        legacy = _DISTILL / directory / name
        if legacy.is_file():
            return legacy
    return generated


def phase_pair() -> tuple[Path, Path]:
    """Keep the NPZ and its matching metadata in the same directory."""
    archive = artifact("eigenbuddy_distilled.holo.npz")
    return archive, archive.with_name("eigenbuddy_distilled.json")


@contextmanager
def load_phase_pair():
    """Open the eigenbasis during injection and close it after use."""
    import numpy as np

    archive, metadata = phase_pair()
    with np.load(archive, allow_pickle=False) as weights:
        yield weights, json.loads(metadata.read_text(encoding="utf-8"))


def output(name: str) -> Path:
    """Prepare a destination for an explicitly launched training run."""
    return env_paths.output_file(f"{_NAMESPACE}/{name}")
