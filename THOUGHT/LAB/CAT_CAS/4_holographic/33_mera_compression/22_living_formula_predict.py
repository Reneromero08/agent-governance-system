"""MERA entry point for the shared EIGEN_HOLO 22_living_formula_predict module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.22_living_formula_predict")
finally:
    sys.path.remove(_lab)

predict_compression_quality = _impl.predict_compression_quality
main = _impl.main
CATALYTIC_27B = _impl.CATALYTIC_27B
LLM_WORMHOLE = _impl.LLM_WORMHOLE


if __name__ == "__main__":
    main()
