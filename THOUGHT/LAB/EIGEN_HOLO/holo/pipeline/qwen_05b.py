"""Shared locations and engine bindings for the Qwen 0.5B Lab experiments."""
from importlib import import_module
import os
from pathlib import Path


_LAB = Path(__file__).resolve().parents[3]
MODEL_DIR = str(_LAB / "CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b")
_WEIGHTS = Path(os.environ.get("THOUGHT_MODELS_DIR") or _LAB / "EIGEN_HOLO/eigen_buddy/cybernetic_truth")
HOLO_PATH = str(_WEIGHTS / "qwen_0_5b_k128.holo")

_engine = import_module("EIGEN_HOLO.holo.weights.pipeline.01_distill.holographic_cybernetic_engine")
patch_model_with_holo = _engine.patch_model_with_holo
get_truth_vector_C = _engine.get_truth_vector_C
cybernetic_inference = _engine.cybernetic_inference
