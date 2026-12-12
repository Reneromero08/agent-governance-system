"""Load a local V2 cassette through the verified inference loader."""
from importlib import import_module
import os
from pathlib import Path
import sys

import torch

_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    _runner = import_module("EIGEN_HOLO.holo.analysis.bench_compare")
finally:
    sys.path.remove(_lab)

WH_PATH = str(Path(__file__).with_name("qwen_27b_wormhole_v2.holo"))
MODEL_DIR = os.environ.get("THOUGHT_GGUF_MODEL_DIR")
HoloLinear = _runner.patcher.WormholeLinear


def load_v2(path, model_dir, device):
    """Load every declared projection, checking every corresponding model layer."""
    return _runner.patcher.load_local_model(
        model_dir, variant="v2", wormhole_paths={"llm": path},
        device=device, dtype=torch.bfloat16, weight_types="declared")


def main(argv=None):
    return _runner.main(argv, mode="v2")


if __name__ == "__main__":
    main()
