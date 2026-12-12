"""MERA entry point for the shared EIGEN_HOLO _r_diag module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._r_diag")
finally:
    sys.path.remove(_lab)

LLM_WORMHOLE = _impl.LLM_WORMHOLE
main = _impl.main


if __name__ == "__main__":
    main()
