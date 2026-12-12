"""MERA entry point for the shared EIGEN_HOLO 24_wormhole_alignment_key module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.24_wormhole_alignment_key")
finally:
    sys.path.remove(_lab)

REPO = _impl.REPO
WormholeEmbedFn = _impl.WormholeEmbedFn
CassetteEmbedFn = _impl.CassetteEmbedFn
create_wormhole_keypair = _impl.create_wormhole_keypair
test_keypair_routing = _impl.test_keypair_routing
main = _impl.main


if __name__ == "__main__":
    main()
