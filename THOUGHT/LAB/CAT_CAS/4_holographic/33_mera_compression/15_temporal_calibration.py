"""MERA entry point for the shared EIGEN_HOLO 15_temporal_calibration module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.15_temporal_calibration")
finally:
    sys.path.remove(_lab)

compute_calibration = _impl.compute_calibration
apply_calibration = _impl.apply_calibration
calibrate_and_merge = _impl.calibrate_and_merge
main = _impl.main


if __name__ == "__main__":
    main()
