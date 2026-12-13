"""Shared driver for experiments with two ordered FormalGen receipts and one chain."""
import re
from pathlib import Path

from .diagnostics import audit_theory_directory
from .loader import mechanism_from_json


def check_pair(files, mechanisms, evidence):
    """Bind each certificate to its actual input and the second to the first receipt."""
    if len(files) != 2 or len(mechanisms) != 2 or len(evidence) != 2:
        raise ValueError("Expected two mechanisms and two receipts")
    for path, mechanism, record in zip(files, mechanisms, evidence, strict=True):
        cert = record["formalgen_certification"]
        if (cert["accepted"] is not True or cert["lean_status"] != "lean_kernel_verified"
                or cert["mechanism_id"] != mechanism.mechanism_id
                or cert["mechanism_file"] != path.name):
            raise ValueError(f"Unverified or mismatched certificate for {path.name}")
    if evidence[1]["formalgen_certification"]["upstream_receipt_hash"] != evidence[0]["receipt"]["receipt_hash"]:
        raise ValueError("Broken receipt link")


def audit_pair(directory, mechanisms):
    audit = audit_theory_directory(directory, mechanisms)
    custody = audit["evidence_custody"]
    if (not audit["strict_passed"] or custody["valid_receipts"] != 2
            or custody["files_scanned"] != 2 or audit["certified_chain_count"] != 1):
        raise ValueError(f"Strict pair audit failed: {audit['strict_failures']}, "
                         f"chains={audit['certified_chain_count']}, custody={custody}")
    return audit


def verify_pair(directory, names, files, *, proof, bridge, replay, seal, encode, create=False):
    """Run experiment-specific callbacks. By default compare both receipts byte for byte.

    With create=True only missing receipts may be created. Existing evidence is
    checked before creating either file, and differing evidence always stops the run.
    """
    directory = Path(directory).resolve(strict=True)
    files = tuple(Path(f).absolute() for f in files)
    names = tuple(names)
    if (len(names) != 2 or len(set(names)) != 2 or len(files) != 2 or len(set(files)) != 2
            or any(not re.fullmatch(r"[\w-]+", name) for name in names)
            or any(f.parent != directory or f.is_symlink() for f in files)):
        raise ValueError("Expected two different local mechanisms and receipt names")
    direct = proof()
    mechanisms = [mechanism_from_json(f) for f in files]
    connection = bridge(mechanisms)
    evidence = tuple(seal(replay(), mechanisms, direct, connection))
    check_pair(files, mechanisms, evidence)
    pending = []
    for name, record in zip(names, evidence, strict=True):
        path = directory / f"evidence_{name}.json"
        data = encode(record)
        if not isinstance(data, bytes) or path.is_symlink():
            raise ValueError(f"Expected local receipt bytes for {name}")
        if create and not path.exists():
            pending.append((path, data))
        elif path.read_bytes() != data:
            raise ValueError(f"Receipt differs: {name}")
    for path, data in pending:
        with path.open("xb") as handle:
            handle.write(data)
        if path.read_bytes() != data:
            raise ValueError(f"Receipt write failed: {path.name}")
    return audit_pair(directory, mechanisms)
