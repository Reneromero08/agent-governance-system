"""CAT_CAS entry point for the shared catalytic inference implementation."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.pipeline.05_inference.catalytic_27b")
finally:
    sys.path.remove(_lab)


MODEL_DIR = _impl.MODEL_DIR
HOLO_PATH = _impl.HOLO_PATH
QubitLatticeEncoder = _impl.QubitLatticeEncoder
load_lwe_instance = _impl.load_lwe_instance
patch_model_with_holo = _impl.patch_model_with_holo


def main():
    return _impl.main(instance_path=Path(__file__).with_name("lwe_instance.pt"))


if __name__ == "__main__":
    main()
