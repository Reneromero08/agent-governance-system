"""MERA entry point for the shared EIGEN_HOLO 17_pan_temporal_wormhole module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.17_pan_temporal_wormhole")
finally:
    sys.path.remove(_lab)

TemporalTape = _impl.TemporalTape
PanTemporalWormhole = _impl.PanTemporalWormhole
demo_pan_temporal = _impl.demo_pan_temporal
main = _impl.main


if __name__ == "__main__":
    main()
