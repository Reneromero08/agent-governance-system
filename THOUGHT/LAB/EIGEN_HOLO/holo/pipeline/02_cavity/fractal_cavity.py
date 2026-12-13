"""Bit-reorder Qwen attention modes before the sieve and sample 15 tokens.

The earlier Feistel and QR experiment remains separate in unified_cavity.py.
Applying both transformations to static weights reduced output cosine in
the original comparison.
"""
from functools import partial
from importlib import import_module
from pathlib import Path
import sys

_lab = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, _lab)
try:
    _cavity = import_module("EIGEN_HOLO.holo.pipeline.02_cavity._cavity")
finally:
    sys.path.remove(_lab)

fractal_index = _cavity.fractal_index
fractal_reorder = _cavity.fractal_reorder
cosine_sim = _cavity.cosine_sim_fast
phase_cavity_sieve = _cavity.phase_cavity_sieve
CavitatedHoloLinear = _cavity.CavitatedHoloLinear


def main(argv=None):
    return _cavity.command(argv, __doc__, partial(_cavity.run_inference, reorder=True), steps=15)


if __name__ == "__main__":
    main()
