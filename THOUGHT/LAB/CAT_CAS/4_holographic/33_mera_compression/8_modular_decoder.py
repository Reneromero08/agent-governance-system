"""MERA entry point for the shared EIGEN_HOLO 8_modular_decoder module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.8_modular_decoder")
finally:
    sys.path.remove(_lab)

OUT_DIR = _impl.OUT_DIR
MODULE_MAP = _impl.MODULE_MAP
PREFIX_MAP = _impl.PREFIX_MAP
_parse_wormhole = _impl._parse_wormhole
_resolve_prefix = _impl._resolve_prefix
decode_module = _impl.decode_module
load_modules = _impl.load_modules
decode_to_file = _impl.decode_to_file
main = _impl.main


if __name__ == "__main__":
    main()
