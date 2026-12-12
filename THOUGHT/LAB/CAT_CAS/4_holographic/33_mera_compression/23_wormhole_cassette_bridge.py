"""MERA entry point for the shared EIGEN_HOLO 23_wormhole_cassette_bridge module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.23_wormhole_cassette_bridge")
finally:
    sys.path.remove(_lab)

REPO = _impl.REPO
_bridge_types = _impl._bridge_types
__getattr__ = _impl.__getattr__
WormholeCassetteAdapter = _impl.WormholeCassetteAdapter
wire_full_system = _impl.wire_full_system
main = _impl.main


if __name__ == "__main__":
    main()
