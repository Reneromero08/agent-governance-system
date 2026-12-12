"""Calibration entry point for the shared EIGEN_HOLO _residual_correct module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._residual_correct")
finally:
    sys.path.remove(_lab)

build_residuals = _impl.build_residuals
main = _impl.main


if __name__ == "__main__":
    main()
