"""Compass proof policy for FormalGen's two-receipt driver.

FRAME: calibration. Pinned experiments keep their original verification code.
"""
from pathlib import Path

from FORMALGEN.formalgen import paired
from . import compass_verification as policy
from .compass_verification import checks as checks


def verify_pair(*, source, theorems, files, proof_ids, names, replay, seal, encode, write=False):
    """Check the live Lean proof, exact bridge and ordered receipts. Publish only a fresh pair."""
    source = Path(source).absolute()
    if source.resolve(strict=True) != source or not source.is_file():
        raise ValueError("Expected a local Lean source")
    directory = source.parent
    # Strict custody scans nested evidence too. Refuse an occupied directory
    # before issuing a partial pair or adding a third receipt that would fail audit.
    if write:
        existing = next(directory.rglob("evidence_*.json"), None)
        if existing is not None:
            raise FileExistsError(existing)

    return paired.verify_pair(
        directory, names, files, proof=lambda: policy.proof(source, theorems),
        bridge=lambda mechanisms: policy.bridge(mechanisms, proof_ids),
        replay=replay, seal=seal, encode=encode, create=write,
    )
