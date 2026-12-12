"""MERA entry point for the shared EIGEN_HOLO _wormhole_loader module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_loader")
finally:
    sys.path.remove(_lab)

_decode_groups = _impl._decode_groups
load_wormhole_holo = _impl.load_wormhole_holo
main = _impl.main


if __name__ == "__main__":
    main()
