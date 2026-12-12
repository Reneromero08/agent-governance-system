"""Evaluate local MTP factors with an optional full-weight correction tape."""
import torch
import sys
from pathlib import Path

import importlib

_LAB_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_LAB_ROOT))
try:
    _correction = importlib.import_module("EIGEN_HOLO.holo.pipeline.03_wormhole.mtp_correction")
    _runner = importlib.import_module("EIGEN_HOLO.holo.analysis.bench_compare")
    _layers = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_loader")
finally:
    sys.path.remove(str(_LAB_ROOT))

GGUF_TO_HF = _correction.GGUF_TO_HF


def parse_wormhole(path):
    """Parse wormhole cassette into groups + shared SVh. Lightweight."""
    worm = torch.load(str(path), map_location='cpu', weights_only=True)
    return _layers.parse_groups(worm)

class MTPWormholeLinear(_runner.patcher.WormholeLinear):
    """Keep the MTP constructor name with the canonical factor checks."""

    @classmethod
    def from_wormhole(cls, wt_name, layer_idx, groups, shared_svh, device="cpu"):
        return cls.from_wormhole_rotations(wt_name, layer_idx, groups, shared_svh, device)


def find_wt_name(hf_path, layer_idx):
    """Use the same mapping as the tape writer."""
    return _correction.NAME_MAP.get(".".join(hf_path.split(".")[-2:]))


def main(argv=None):
    return _runner.main(argv, mode="mtp", resolve=find_wt_name)


if __name__ == "__main__":
    main()
