"""Offline calibrated inference through the shared benchmark runner."""
from importlib import import_module
from pathlib import Path
import sys


def main(argv=None):
    lab = str(Path(__file__).resolve().parents[3])
    sys.path.insert(0, lab)
    try:
        runner = import_module("EIGEN_HOLO.holo.analysis.bench_compare")
    finally:
        sys.path.remove(lab)
    return runner.main(argv, mode="calibrated")


if __name__ == "__main__":
    main()
