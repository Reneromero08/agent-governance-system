"""MERA entry point for the shared EIGEN_HOLO 25_gguf_patcher module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.25_gguf_patcher")
finally:
    sys.path.remove(_lab)

GGUF_PATH = _impl.GGUF_PATH
WORMHOLE_PATH = _impl.WORMHOLE_PATH
extract_gguf_config = _impl.extract_gguf_config
load_wormhole = _impl.load_wormhole
reconstruct_U = _impl.reconstruct_U
wormhole_linear = _impl.wormhole_linear
print_architecture = _impl.print_architecture
main = _impl.main


if __name__ == "__main__":
    main()
