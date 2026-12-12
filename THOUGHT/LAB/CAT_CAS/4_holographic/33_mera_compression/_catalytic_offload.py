"""MERA entry point for the shared DeepSeek catalytic_offload command."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._catalytic_offload")
finally:
    sys.path.remove(_lab)

K = _impl.K
load_shard = _impl.load_shard
load_attention = _impl.load_attention
offload = _impl.offload
main = _impl.main
__getattr__ = _impl.__getattr__


if __name__ == "__main__":
    main()
