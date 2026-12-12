"""MERA entry point for the shared EIGEN_HOLO 20_tuneable_holo_model module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.20_tuneable_holo_model")
finally:
    sys.path.remove(_lab)

R_CONVERGENT = _impl.R_CONVERGENT
R_CRITICAL = _impl.R_CRITICAL
EPSILON = _impl.EPSILON
CyberneticState = _impl.CyberneticState
TuneableHoloLinear = _impl.TuneableHoloLinear
TuneableHoloModel = _impl.TuneableHoloModel
auto_tune_cybernetic = _impl.auto_tune_cybernetic
TruthAnchor = _impl.TruthAnchor
safe_auto_tune = _impl.safe_auto_tune
main = _impl.main


if __name__ == "__main__":
    main()
