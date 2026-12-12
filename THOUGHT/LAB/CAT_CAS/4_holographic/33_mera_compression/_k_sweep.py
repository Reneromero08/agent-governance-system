"""MERA entry point for the shared EIGEN_HOLO _k_sweep module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._k_sweep")
finally:
    sys.path.remove(_lab)

MODEL_DIR = _impl.MODEL_DIR
K_VALUES = _impl.K_VALUES
LAYERS = _impl.LAYERS
_index = _impl._index
__getattr__ = _impl.__getattr__
load_expert = _impl.load_expert
main = _impl.main


if __name__ == "__main__":
    main()
