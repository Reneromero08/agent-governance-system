from types import SimpleNamespace
from unittest.mock import patch

import pytest

from _lib.verification.formalgen import kernel, issue
from _tools import formalgen_replay as replay


def test_pinned_chain_and_kernel():
    assert replay.verify() == 8


def test_source_audit_or_unbound_kernel_does_not_pass():
    result = SimpleNamespace(status="audited_no_lean_binary", passed=True, lean_binary_available=False,
                             audit_errors=(), certificate_sha256="wrong", compiler_output="")
    with patch("FORMALGEN.formalgen.certify_lean_source", return_value=result):
        with pytest.raises(ValueError):
            kernel("example")
        result.status, result.lean_binary_available = "lean_kernel_verified", True
        with pytest.raises(ValueError):
            kernel("example")


def test_exact_checks_fail_on_omissions_changed_values_or_chain():
    name = next(iter(replay.PINS))
    path = replay.lab_root() / replay.ROOT / name
    row = dict(test_id="count", predicted=9, actual=9, passed=True, error=None, rel_tol=0, relative_error=0)
    ok = dict(accepted=True, lean_status="lean_kernel_verified", record_sha256="a"*64,
              mechanism_file=name, upstream_receipt_hash="b"*64, numerical_results=[row])
    def call(**kwargs):
        return issue(path, file_sha=replay.PINS[name], mechanism_sha="a"*64, evidence={},
                     previous="b"*64, values=kwargs.get("values", {"count": (9, 9)}))
    with patch("FORMALGEN.formalgen.certify_mechanism_with_evidence") as certify:
        for changes in (dict(numerical_results=[]), dict(upstream_receipt_hash="c"*64),
                        dict(record_sha256="d"*64), dict(accepted=False),
                        dict(numerical_results=[dict(row, actual=8)]),
                        dict(numerical_results=[dict(row, test_id="other")]),
                        dict(numerical_results=[dict(row, rel_tol=0.01)])):
            certify.return_value = {"formalgen_certification": dict(ok, **changes)}
            with pytest.raises(ValueError):
                call()
        for values in ({}, {"count": (True, 1)}, {"count": (float("nan"), 1)}):
            with pytest.raises(ValueError):
                call(values=values)
