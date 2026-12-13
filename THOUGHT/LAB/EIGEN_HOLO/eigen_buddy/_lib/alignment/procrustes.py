"""Keep Eigen Buddy's alignment imports on the shared AGS implementation."""
from pathlib import Path
import sys

# Legacy lib.procrustes callers may have only eigen_buddy on their search path.
_ROOT = Path(__file__).resolve().parents[6]
if not (_ROOT / "CAPABILITY/PRIMITIVES/procrustes.py").is_file():
    raise ImportError("Eigen Buddy alignment needs the AGS CAPABILITY primitives")

_previous = sys.path.count(str(_ROOT))
sys.path.insert(0, str(_ROOT))
try:
    from CAPABILITY.PRIMITIVES.procrustes import (
        align_points,
        alignment_quality,
        cosine_similarity,
        out_of_sample_mds,
        procrustes_align,
    )
finally:
    # PRIMITIVES imports cas_store, which prepends this root again on first use.
    while sys.path.count(str(_ROOT)) > _previous:
        sys.path.remove(str(_ROOT))

__all__ = [
    "align_points",
    "alignment_quality",
    "cosine_similarity",
    "out_of_sample_mds",
    "procrustes_align",
]
