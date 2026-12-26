"""MERA entry point for the shared EIGEN_HOLO wormhole implementation."""
from importlib import import_module
from pathlib import Path
import sys

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.16_auto_tune")
finally:
    sys.path.remove(_lab)

compress_correction_tape = _impl.compress_correction_tape
decompress_correction = _impl.decompress_correction
fit_anchor = _impl.fit_anchor
