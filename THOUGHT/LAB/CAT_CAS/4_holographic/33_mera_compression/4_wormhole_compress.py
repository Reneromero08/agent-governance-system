"""MERA entry point for the shared EIGEN_HOLO 4_wormhole_compress module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.4_wormhole_compress")
finally:
    sys.path.remove(_lab)

REPO = _impl.REPO
HOLO_05B = _impl.HOLO_05B
wormhole_compress = _impl.wormhole_compress
main = _impl.main


if __name__ == "__main__":
    main()
