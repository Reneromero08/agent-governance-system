"""MERA entry point for the shared EIGEN_HOLO 14_self_contained module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.14_self_contained")
finally:
    sys.path.remove(_lab)

read_safetensors_metadata = _impl.read_safetensors_metadata
load_tensor_from_safetensors = _impl.load_tensor_from_safetensors
embed_config = _impl.embed_config
embed_embed_norm = _impl.embed_embed_norm
embed_bias = _impl.embed_bias
extract_config_from_holo = _impl.extract_config_from_holo
extract_embed_norm_from_holo = _impl.extract_embed_norm_from_holo
build_self_contained = _impl.build_self_contained
main = _impl.main


if __name__ == "__main__":
    main()
