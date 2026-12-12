"""MERA entry point for the shared EIGEN_HOLO _paths module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._paths")
finally:
    sys.path.remove(_lab)

REPO = _impl.REPO
_MODELS_OVERRIDE = _impl._MODELS_OVERRIDE
HOLO_MODELS = _impl.HOLO_MODELS
_TRUTH_DIR = _impl._TRUTH_DIR
CATALYTIC_27B = _impl.CATALYTIC_27B
CATALYTIC_05B = _impl.CATALYTIC_05B
MTP_27B = _impl.MTP_27B
CAVITATED_27B = _impl.CAVITATED_27B
LLM_WORMHOLE = _impl.LLM_WORMHOLE
VISUAL_WORMHOLE = _impl.VISUAL_WORMHOLE
AUX_WORMHOLE = _impl.AUX_WORMHOLE
MTP_WORMHOLE = _impl.MTP_WORMHOLE
WORMHOLE_27B = _impl.WORMHOLE_27B
WORMHOLE_V2 = _impl.WORMHOLE_V2
LLM_WORMHOLE_LEGACY = _impl.LLM_WORMHOLE_LEGACY
VISUAL_WORMHOLE_LEGACY = _impl.VISUAL_WORMHOLE_LEGACY
LLM_TUNED = _impl.LLM_TUNED
CATALYTIC_MANIFEST = Path(__file__).resolve().with_name("catalytic_manifest.json")
WORMHOLE_05B = _impl.WORMHOLE_05B
MODULE_PATHS = _impl.MODULE_PATHS
project_imports = _impl.project_imports
