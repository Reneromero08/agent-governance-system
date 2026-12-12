"""MERA entry point for the shared EIGEN_HOLO 11_tuneable_wormhole module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.11_tuneable_wormhole")
finally:
    sys.path.remove(_lab)

TuneableWeight = _impl.TuneableWeight
TuneableWormhole = _impl.TuneableWormhole
create_tuneable_session = _impl.create_tuneable_session
main = _impl.main


if __name__ == "__main__":
    main()
