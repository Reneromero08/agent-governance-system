"""Compatibility entry point for weights/pipeline/02_wormhole/_extract_aux.py."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._extract_aux")
finally:
    sys.path.remove(_lab)

load = _impl.load
extract_aux = _impl.extract_aux
main = _impl.main
__getattr__ = _impl.__getattr__


if __name__ == "__main__":
    main()
