"""MERA entry point for the shared EIGEN_HOLO wormhole implementation."""
from importlib import import_module
from pathlib import Path
import sys

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.19_er_epr_verify")
finally:
    sys.path.remove(_lab)

test_h1_rotation_is_teleportation = _impl.test_h1_rotation_is_teleportation
test_h4_catalytic_unscrambler = _impl.test_h4_catalytic_unscrambler
test_h5_negative_energy = _impl.test_h5_negative_energy
test_h7_zero_trace_communication = _impl.test_h7_zero_trace_communication

if __name__ == "__main__":
    _impl.main()
