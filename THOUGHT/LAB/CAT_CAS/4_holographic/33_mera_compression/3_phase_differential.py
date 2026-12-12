"""MERA entry point for the shared EIGEN_HOLO 3_phase_differential module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.3_phase_differential")
finally:
    sys.path.remove(_lab)

REPO = _impl.REPO
HOLO_05B = _impl.HOLO_05B
HOLO_27B = _impl.HOLO_27B
matrix_to_phase = _impl.matrix_to_phase
phase_to_matrix = _impl.phase_to_matrix
phase_rotation_angle = _impl.phase_rotation_angle
apply_rotation = _impl.apply_rotation
compress_phase_differential = _impl.compress_phase_differential
main = _impl.main


if __name__ == "__main__":
    main()
