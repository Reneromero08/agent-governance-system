"""MERA entry point for the shared EIGEN_HOLO 10_cavity_sieve module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.10_cavity_sieve")
finally:
    sys.path.remove(_lab)

cavity_sieve_weight_type = _impl.cavity_sieve_weight_type
cavity_sieve_holo = _impl.cavity_sieve_holo
main = _impl.main


if __name__ == "__main__":
    main()
