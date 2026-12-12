"""MERA entry point for the shared EIGEN_HOLO _wormhole_loader module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_loader")
finally:
    sys.path.remove(_lab)

teacher_layers = _impl.teacher_layers
compare_layers = _impl.compare_layers
projection_error = _impl.projection_error
projection_summary = _impl.projection_summary
require_complete = _impl.require_complete
parse_groups = _impl.parse_groups
layer_ids = _impl.layer_ids
iter_layers = _impl.iter_layers
rotation = _impl.rotation
quantize_residual = _impl.quantize_residual
record_fidelity = _impl.record_fidelity
reconstruct = _impl.reconstruct
_decode_groups = _impl._decode_groups
load_wormhole_holo = _impl.load_wormhole_holo
main = _impl.main


if __name__ == "__main__":
    main()
