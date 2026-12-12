"""MERA entry point for the shared EIGEN_HOLO 1_cross_layer_mera module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.1_cross_layer_mera")
finally:
    sys.path.remove(_lab)

REPO = _impl.REPO
HOLO_27B = _impl.HOLO_27B
HOLO_05B = _impl.HOLO_05B
group_by_type = _impl.group_by_type
mera_compress_group = _impl.mera_compress_group
main = _impl.main


if __name__ == "__main__":
    main()
