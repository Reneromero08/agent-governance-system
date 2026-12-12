"""MERA entry point for the shared EIGEN_HOLO 2_subspace_overlap module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.2_subspace_overlap")
finally:
    sys.path.remove(_lab)

REPO = _impl.REPO
HOLO_05B = _impl.HOLO_05B
HOLO_27B = _impl.HOLO_27B
subspace_overlap = _impl.subspace_overlap
compress_differential = _impl.compress_differential
main = _impl.main


if __name__ == "__main__":
    main()
