"""Central .holo paths — single source of truth.

Weights are external data. By default they live under the current EIGEN_HOLO
roots; set ``THOUGHT_MODELS_DIR`` to point at an alternate disk-backed model
store. No path here creates or downloads a missing artifact.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[7]
_MODELS_OVERRIDE = os.environ.get("THOUGHT_MODELS_DIR")

HOLO_MODELS = (
    Path(_MODELS_OVERRIDE)
    if _MODELS_OVERRIDE
    else REPO / "THOUGHT/LAB/EIGEN_HOLO/holo/_models"
)
_TRUTH_DIR = (
    Path(_MODELS_OVERRIDE)
    if _MODELS_OVERRIDE
    else REPO / "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/cybernetic_truth"
)

# Catalytic input (from distiller)
CATALYTIC_27B = _TRUTH_DIR / "qwen_27b_catalytic_k256.holo"
CATALYTIC_05B = _TRUTH_DIR / "qwen_0_5b_k128.holo"
MTP_27B = _TRUTH_DIR / "qwen_27b_mtp_k128.holo"

# Cavity sieved
CAVITATED_27B = HOLO_MODELS / "qwen_27b_cavitated.holo"

# Wormhole modules (cavity-compressed)
LLM_WORMHOLE = HOLO_MODELS / "qwen_27b_llm_cavity_wormhole.holo"
VISUAL_WORMHOLE = HOLO_MODELS / "qwen_27b_visual_cavity_wormhole.holo"
AUX_WORMHOLE = HOLO_MODELS / "qwen_27b_aux_cavity_wormhole.holo"
MTP_WORMHOLE = HOLO_MODELS / "qwen_27b_mtp_wormhole_k128.holo"
WORMHOLE_27B = HOLO_MODELS / "qwen_27b_wormhole.holo"
WORMHOLE_V2 = HOLO_MODELS / "qwen_27b_wormhole_v2.holo"

# Legacy (pre-cavity)
LLM_WORMHOLE_LEGACY = HOLO_MODELS / "qwen_27b_llm_wormhole.holo"
VISUAL_WORMHOLE_LEGACY = HOLO_MODELS / "qwen_27b_visual_wormhole.holo"

# Tuned
LLM_TUNED = HOLO_MODELS / "qwen_27b_llm_tuned.holo"

# Manifests
CATALYTIC_MANIFEST = Path(__file__).resolve().parent / "catalytic_manifest.json"

# 0.5B
WORMHOLE_05B = HOLO_MODELS / "qwen_0_5b_wormhole.holo"

# All modules dict for loaders
MODULE_PATHS = {
    "llm":    LLM_WORMHOLE,
    "visual": VISUAL_WORMHOLE,
    "aux":    AUX_WORMHOLE,
}


@contextmanager
def project_imports(*extra):
    """Scope legacy CORTEX and CAPABILITY imports to the bridge call."""
    before = sys.path.copy()
    try:
        sys.path[:0] = [str(REPO), *map(str, extra)]
        yield
    finally:
        # Some of the imported modules prepend the repository again.
        sys.path[:] = before
