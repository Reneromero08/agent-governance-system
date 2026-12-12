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
current_model_paths = _impl.current_model_paths
globals().update(current_model_paths())
CATALYTIC_MANIFEST = Path(__file__).resolve().with_name("catalytic_manifest.json")
project_imports = _impl.project_imports
