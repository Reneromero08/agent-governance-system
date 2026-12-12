"""MERA entry point for the shared EIGEN_HOLO 6_wormhole_decoder module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.6_wormhole_decoder")
finally:
    sys.path.remove(_lab)

CAT_PREFIX = _impl.CAT_PREFIX
decode_wormhole_holo = _impl.decode_wormhole_holo
main = _impl.main


if __name__ == "__main__":
    main()
