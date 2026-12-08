"""Cross-lab bridge experiments (`THOUGHT/LAB/_lib/bridges/`).

Loads the shared spectral/statistical primitives by explicit file path, so
importing this package never resolves the ambiguous `_lib` namespace.

Bridge 1 exports:
  compute_spectral_profile       spectral shape C(k) + Df, alpha, k_95, k_8e
  evaluate_bridge1               cross-model C(k)/Df*alpha/retrieval report
  generate_synthetic_benchmark   five near-isometric power-law models
  loaded_libraries               which primitives loaded by file path
  to_jsonable / dumps_report     strict-JSON helpers
  EIGHT_E                        the 8*e reference constant
"""
from .bridge1_spectrum_vs_8e import (
    EIGHT_E,
    compute_spectral_profile,
    dumps_report,
    evaluate_bridge1,
    generate_synthetic_benchmark,
    loaded_libraries,
    to_jsonable,
)

__all__ = [
    "EIGHT_E",
    "compute_spectral_profile",
    "dumps_report",
    "evaluate_bridge1",
    "generate_synthetic_benchmark",
    "loaded_libraries",
    "to_jsonable",
]
