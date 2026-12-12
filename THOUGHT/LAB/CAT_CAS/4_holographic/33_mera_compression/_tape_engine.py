"""MERA entry point for the shared DeepSeek CatalyticEngine."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._tape_engine")
finally:
    sys.path.remove(_lab)

CatalyticEngine = _impl.CatalyticEngine
main = _impl.main
PI = _impl.PI
CX_SCALE = _impl.CX_SCALE


def __getattr__(name):
    if name == "GLOBAL_PHASE":
        return _impl.GLOBAL_PHASE
    return _impl.__getattr__(name)


if __name__ == "__main__":
    main()
