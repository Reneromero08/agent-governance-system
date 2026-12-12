"""MERA entry point for the shared DeepSeek ds_wormhole command."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._ds_wormhole")
finally:
    sys.path.remove(_lab)

K = _impl.K
LORA = _impl.LORA
extract_slim = _impl.extract_slim
compress_slim = _impl.compress_slim
build_wormhole = _impl.build_wormhole
main = _impl.main
__getattr__ = _impl.__getattr__


if __name__ == "__main__":
    main()
