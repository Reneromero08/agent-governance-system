"""Reusable proof and numerical checks. No registration in a persistent catalogue."""
from hashlib import sha256
import math
import re

from _lib.experiments import checked_bytes, decode
from _lib.verification import require_checks
from _refactor.local_paths import local_path


def kernel(code, *, original_locked_source=None):
    """Require a live kernel verdict bound to this exact certificate."""
    from FORMALGEN.formalgen import certify_lean_source

    require_checks()
    result = certify_lean_source(code, original_locked_source=original_locked_source, timeout_seconds=180)
    if (result.status != "lean_kernel_verified" or result.passed is not True
            or not result.lean_binary_available or result.audit_errors
            or result.certificate_sha256 != sha256(code.encode("utf-8")).hexdigest()):
        raise ValueError((result.status, result.audit_errors, result.compiler_output[:1500]))
    return result


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _exact_specs(pairs, prefix):
    from FORMALGEN.formalgen import NumericalTestSpec

    require_checks()
    tests = []
    for name, (actual, predicted) in pairs.items():
        if not isinstance(name, str) or not name.strip() or not all(map(_number, (actual, predicted))):
            raise ValueError("Expected finite named measurements")
        tests.append(NumericalTestSpec(name, prefix + name, lambda x=actual: x, predicted, rel_tol=0))
    if not tests:
        raise ValueError("Expected at least one test")
    return tuple(tests)


def exact_checks(values, expected):
    """Freeze one zero-tolerance test per prediction, in declared order.

    Supply only the predeclared measurements. Keep extra observations in
    the evidence record. A test specification still needs to be evaluated.
    """
    if type(values) is not dict or type(expected) is not dict or values.keys() != expected.keys():
        raise ValueError("Measured and predicted keys must match exactly")
    return _exact_specs({key: (values[key], pred) for key, pred in expected.items()}, "Exact replay of ")


def issue(path, *, file_sha, mechanism_sha, values, evidence, previous=None):
    """Issue an in-memory receipt for ordered exact (actual, predicted) pairs."""
    from FORMALGEN import formalgen as fg

    require_checks()
    if previous is not None and not re.fullmatch("[0-9a-f]{64}", previous):
        raise ValueError("Invalid upstream receipt hash")
    if not values or {"receipt", "formalgen_certification"}.intersection(evidence):
        raise ValueError("Expected measurements and unsigned evidence")
    tests = _exact_specs(values, "Replay ")
    checked_bytes(path, file_sha)
    record = fg.certify_mechanism_with_evidence(path, evidence, numerical_tests=tests,
                                                 upstream_receipt_hash=previous, fail_on_reject=True)
    checked_bytes(path, file_sha)
    cert = record["formalgen_certification"]
    rows = cert["numerical_results"]
    if (cert["accepted"] is not True or cert["lean_status"] != "lean_kernel_verified"
            or cert["record_sha256"] != mechanism_sha or cert["mechanism_file"] != path.name
            or cert["upstream_receipt_hash"] != (previous or "") or len(rows) != len(tests)):
        raise ValueError("Mechanism, chain, or test count mismatch")
    for (name, (actual, predicted)), row in zip(values.items(), rows, strict=True):
        if (row["test_id"] != name or row["passed"] is not True or row["error"] is not None
                or not all(_number(row[k]) for k in ("actual", "predicted", "relative_error", "rel_tol"))
                or row["rel_tol"] != 0 or row["relative_error"] != 0
                or not actual == row["actual"] == row["predicted"] == predicted):
            raise ValueError(f"Unverified exact measurement {name}")
    return record


def _audit_pair(root, files, mechanisms, receipts):
    """Check saved bytes and custody. This alone never replays a proof."""
    from FORMALGEN.formalgen import audit_theory_directory

    parent = ""
    for path, mechanism, raw in zip(files, mechanisms, receipts, strict=True):
        obj = decode(raw)
        cert = obj["formalgen_certification"]
        if (cert["accepted"] is not True or cert["lean_status"] != "lean_kernel_verified"
                or cert["mechanism_file"] != path.name or cert["mechanism_id"] != mechanism.mechanism_id
                or cert["upstream_receipt_hash"] != parent):
            raise ValueError(f"Incorrect receipt binding for {path.name}")
        parent = obj["receipt"]["receipt_hash"]
        if not re.fullmatch("[0-9a-f]{64}", parent):
            raise ValueError("Invalid receipt hash")
    audit = audit_theory_directory(root, mechanisms)
    custody = audit["evidence_custody"]
    if (audit["strict_passed"] is not True or audit["strict_failures"]
            or type(custody["valid_receipts"]) is not int or custody["valid_receipts"] != 2
            or custody["invalid_receipts"] or type(audit["certified_chain_count"]) is not int
            or audit["certified_chain_count"] != 1):
        raise ValueError(f"Failed typed chain or custody audit: {audit['strict_failures']}")
    return audit


def verify_pair(root, bindings, *, proof, bridge, replay, seal, encode):
    """Read-only two-mechanism runner. Supply ordered (receipt stem, mechanism file) pairs.

    Keep the lane's checks for the pinned compiler, axioms, exact interface,
    witnesses, numerical tests and serialization inside the required callbacks.
    """
    from FORMALGEN.formalgen.loader import mechanism_from_json

    require_checks()
    pairs = tuple(bindings)
    if len(pairs) != 2:
        raise ValueError("Expected two ordered bindings")
    names, filenames = zip(*pairs, strict=True)
    if (len(set(names)) != 2 or len(set(filenames)) != 2
            or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names)
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]+[.]mechanism[.]json", n) for n in filenames)):
        raise ValueError("Expected distinct local mechanisms and receipts")
    files = [local_path(root, f) for f in filenames]
    paths = [local_path(root, f"evidence_{name}.json") for name in names]
    pins = {p: sha256(p.read_bytes()).hexdigest() for p in files + paths}
    direct = proof()
    if direct["status"] != "lean_kernel_verified":
        raise ValueError("Direct proof failed")
    mechanisms = [mechanism_from_json(path) for path in files]
    connection = bridge(mechanisms)
    if connection["kernel"] != "lean_kernel_verified" or connection["exact_rational"] is not True:
        raise ValueError("Bridge proof failed")
    evidence = seal(replay(), mechanisms, direct, connection)
    receipts = []
    for path, obj in zip(paths, evidence, strict=True):
        raw = checked_bytes(path, pins[path])
        if raw != encode(obj):
            raise ValueError(f"Receipt differs: {path.name}")
        receipts.append(raw)
    audit = _audit_pair(root, files, mechanisms, receipts)
    for path, digest in pins.items():
        checked_bytes(local_path(root, path.name), digest)
    return audit
