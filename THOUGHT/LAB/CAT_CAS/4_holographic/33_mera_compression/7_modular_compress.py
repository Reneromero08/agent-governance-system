"""MERA entry point for the shared EIGEN_HOLO 7_modular_compress module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.7_modular_compress")
finally:
    sys.path.remove(_lab)

MODULES = _impl.MODULES
group_u_matrices = _impl.group_u_matrices
compress_group = _impl.compress_group
compress_holo_modular = _impl.compress_holo_modular
DEFAULT_INPUT = _impl.DEFAULT_INPUT
OUT_DIR = _impl.OUT_DIR
main = _impl.main


if __name__ == "__main__":
    main()
