"""MERA entry point for the shared EIGEN_HOLO 21_goe_validate module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.21_goe_validate")
finally:
    sys.path.remove(_lab)

compute_eigenvalue_spacings = _impl.compute_eigenvalue_spacings
test_goe = _impl.test_goe
main = _impl.main
LLM_WORMHOLE = _impl.LLM_WORMHOLE


if __name__ == "__main__":
    main()
