"""MERA entry point for the shared EIGEN_HOLO 13_patch_model module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.13_patch_model")
finally:
    sys.path.remove(_lab)

WormholeLinear = _impl.WormholeLinear
parse_wormhole = _impl.parse_wormhole
map_wt_to_hf = _impl.map_wt_to_hf
patch_model_with_wormhole = _impl.patch_model_with_wormhole
load_remaining = _impl.load_remaining
load_local_model = _impl.load_local_model
load_model_patched = _impl.load_model_patched
main = _impl.main


if __name__ == "__main__":
    main()
