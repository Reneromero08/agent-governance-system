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
_lab = str(REPO / "THOUGHT/LAB")
sys.path.insert(0, _lab)
try:
    from _lib.env_paths import qwen_05b_holo, qwen_27b_gguf
    from EIGEN_HOLO.holo.weights.lib.distillation import factor_input
finally:
    sys.path.remove(_lab)


def _model_paths(override, student):
    """Build one consistent set of names for the legacy module-level API."""
    root = Path(override) if override else None
    models = root or REPO / "THOUGHT/LAB/EIGEN_HOLO/holo/_models"
    truth = root or REPO / "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/cybernetic_truth"
    modules = {
        "llm": models / "qwen_27b_llm_cavity_wormhole.holo",
        "visual": models / "qwen_27b_visual_cavity_wormhole.holo",
        "aux": models / "qwen_27b_aux_cavity_wormhole.holo",
    }
    return dict(
        _MODELS_OVERRIDE=override,
        HOLO_MODELS=models,
        _TRUTH_DIR=truth,
        CATALYTIC_27B=factor_input(truth / "qwen_27b_catalytic_k256.holo",
                                   "THOUGHT_CATALYTIC_27B", "distill_catalytic", "distill_flash"),
        CATALYTIC_05B=student,
        MTP_27B=factor_input(truth / "qwen_27b_mtp_k128.holo",
                             "THOUGHT_MTP_27B", "distill_gguf_mtp"),
        CAVITATED_27B=models / "qwen_27b_cavitated.holo",
        LLM_WORMHOLE=modules["llm"],
        VISUAL_WORMHOLE=modules["visual"],
        AUX_WORMHOLE=modules["aux"],
        MTP_WORMHOLE=models / "qwen_27b_mtp_wormhole_k128.holo",
        WORMHOLE_27B=models / "qwen_27b_wormhole.holo",
        WORMHOLE_V2=models / "qwen_27b_wormhole_v2.holo",
        LLM_WORMHOLE_LEGACY=models / "qwen_27b_llm_wormhole.holo",
        VISUAL_WORMHOLE_LEGACY=models / "qwen_27b_visual_wormhole.holo",
        LLM_TUNED=models / "qwen_27b_llm_tuned.holo",
        WORMHOLE_05B=models / "qwen_0_5b_wormhole.holo",
        MODULE_PATHS=modules,
    )


_initial = _model_paths(os.environ.get("THOUGHT_MODELS_DIR"), qwen_05b_holo())
globals().update(_initial)
CATALYTIC_MANIFEST = Path(__file__).resolve().with_name("catalytic_manifest.json")


def current_model_paths():
    """Reuse the module map only while the adapter and pipeline use the same store."""
    override = os.environ.get("THOUGHT_MODELS_DIR")
    student = qwen_05b_holo()
    paths = _model_paths(override, student)
    if paths["MODULE_PATHS"] == _initial["MODULE_PATHS"]:
        paths["MODULE_PATHS"] = _initial["MODULE_PATHS"]
    return paths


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
