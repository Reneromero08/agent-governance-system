"""MERA entry point for the shared DeepSeek InfinityEngine."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._infinity_engine")
finally:
    sys.path.remove(_lab)

InfinityEngine = _impl.InfinityEngine
main = _impl.main
K = _impl.K
HIDDEN = _impl.HIDDEN
HEADS = _impl.HEADS
__getattr__ = _impl.__getattr__


if __name__ == "__main__":
    main()
