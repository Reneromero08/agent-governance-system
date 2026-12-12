"""MERA entry point for the shared DeepSeek ds_integrated command."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._ds_integrated")
finally:
    sys.path.remove(_lab)

K = _impl.K
THRESHOLD_STEPS = _impl.THRESHOLD_STEPS
find_expert_keys = _impl.find_expert_keys
get_shard_header = _impl.get_shard_header
load_int8_weight = _impl.load_int8_weight
spectral_signature = _impl.spectral_signature
cavity_sieve_R = _impl.cavity_sieve_R
build_integrated = _impl.build_integrated
main = _impl.main
__getattr__ = _impl.__getattr__


if __name__ == "__main__":
    main()
