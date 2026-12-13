"""Typed mechanism corpus for FormalGen (``THOUGHT/LAB/FORMALGEN/corpus``).

The corpus is the calibration ground truth for the FormalGen screen: 12
hand-typed mechanism records drawn from CAT_CAS, EIGEN_HOLO, FORMULA and AGENTS,
plus three registered negative controls that must be pruned by interface typing
and/or joint linear feasibility.  An optional 13th record, the classical
sunflower/bamboo reference pair, keeps the source paper's coupling mechanics
represented without changing the 12-mechanism Lab count.

Import it with ``FORMALGEN`` on ``sys.path``::

    from corpus.lab_mechanisms import build_lab_mechanism_corpus

Nothing in this package performs I/O, network access, or randomness; building
the corpus is a pure, deterministic dataclass construction.
"""
from __future__ import annotations

from .lab_mechanisms import (
    BRIDGE_PAIRS,
    LAB_DOORS,
    MECHANISM_IDS,
    NEGATIVE_CONTROLS,
    NEGATIVE_CONTROL_OBJECTS,
    REFERENCE_PAIR_MECHANISM,
    SUNFLOWER_BAMBOO_REFERENCE,
    build_lab_mechanism_corpus,
    build_lab_mechanism_corpus_with_reference,
    build_reference_pair,
    get_mechanism_by_id,
)

__all__ = [
    "BRIDGE_PAIRS",
    "LAB_DOORS",
    "MECHANISM_IDS",
    "NEGATIVE_CONTROLS",
    "NEGATIVE_CONTROL_OBJECTS",
    "REFERENCE_PAIR_MECHANISM",
    "SUNFLOWER_BAMBOO_REFERENCE",
    "build_lab_mechanism_corpus",
    "build_lab_mechanism_corpus_with_reference",
    "build_reference_pair",
    "get_mechanism_by_id",
]
