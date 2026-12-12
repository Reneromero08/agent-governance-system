"""MERA entry point for the shared EIGEN_HOLO _wormhole_v2_patcher module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_v2_patcher")
finally:
    sys.path.remove(_lab)

HoloLinear = _impl.HoloLinear
WH_PATH = str(Path(__file__).with_name("qwen_27b_wormhole_v2.holo"))
MODEL_DIR = _impl.MODEL_DIR
load_v2 = _impl.load_v2


def main(path=WH_PATH, model_dir=MODEL_DIR):
    return _impl.main(path, model_dir)


if __name__ == "__main__":
    main()
