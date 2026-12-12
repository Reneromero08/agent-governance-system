"""Shared locations and engine bindings for the Qwen 0.5B Lab experiments."""
from importlib import import_module

import torch

from _lib.env_paths import qwen_05b_dir, qwen_05b_holo


MODEL_DIR = str(qwen_05b_dir())
HOLO_PATH = str(qwen_05b_holo())

_engine = import_module("EIGEN_HOLO.holo.weights.pipeline.01_distill.holographic_cybernetic_engine")
patch_model_with_holo = _engine.patch_model_with_holo
get_truth_vector_C = _engine.get_truth_vector_C
cybernetic_inference = _engine.cybernetic_inference


def load_holo_weights(path):
    """Read external tensor weights on CPU before the engine places the layers."""
    return torch.load(path, map_location="cpu", weights_only=True)
