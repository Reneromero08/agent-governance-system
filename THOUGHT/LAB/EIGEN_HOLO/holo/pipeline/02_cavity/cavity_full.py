"""Sieve all Qwen attention projections, then sample 20 tokens by default."""
from importlib import import_module
from pathlib import Path
import sys

_lab = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, _lab)
try:
    _cavity = import_module("EIGEN_HOLO.holo.pipeline.02_cavity._cavity")
finally:
    sys.path.remove(_lab)

CavitatedHoloLinear = _cavity.CavitatedHoloLinear
cosine_sim_fast = _cavity.cosine_sim_fast


def main(argv=None):
    return _cavity.command(argv, __doc__, _cavity.run_inference, steps=20)


if __name__ == "__main__":
    main()
