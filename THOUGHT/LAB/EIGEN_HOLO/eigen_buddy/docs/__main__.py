"""Run python -m EIGEN_HOLO.eigen_buddy.docs from the Lab root."""

import sys
from pathlib import Path

if not __package__ or __package__ == "docs":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from EIGEN_HOLO.eigen_buddy.alignment.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
