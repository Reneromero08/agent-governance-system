"""FRAME: calibration. Exercise shared Compass controls without writing evidence."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from CAT_CAS._lib import compass_verification as verify
from FORMALGEN.formalgen import run_numerical_test


PLAIN = "'A.x' does not depend on any axioms"
WITH_DEPS = "'A.y' depends on axioms: [Quot.sound, propext]"


def test_dependency_reports_must_cover_exactly_the_declared_names():
    assert verify.dependencies(PLAIN + "\n" + WITH_DEPS, ["A.x", "A.y"]) == {
        "A.x": [], "A.y": ["Quot.sound", "propext"]}
    for bad in ("", PLAIN, PLAIN + "\n" + PLAIN, PLAIN + "\n'B' depends on axioms: [sorryAx]",
                PLAIN + "\n" + WITH_DEPS + "\nwarning"):
        with pytest.raises(ValueError):
            verify.dependencies(bad, ["A.x", "A.y"])


def test_static_lean_audit_cannot_pass_as_kernel_verification():
    result = SimpleNamespace(passed=True, status="audited_no_lean_binary", audit_errors=(), compiler_output="")
    with patch.object(verify, "certify_lean_source", return_value=result), pytest.raises(ValueError):
        verify.kernel("example : True := by trivial")


def test_metric_specs_bind_each_key_exactly():
    checks = verify.checks({"a": 0, "b": 3}, {"a": 0, "b": 4})
    assert [run_numerical_test(spec)["passed"] for spec in checks] == [True, False]
    with pytest.raises(ValueError):
        verify.checks({}, {"missing": 1})


def test_pair_fails_on_wrong_order_changed_receipts_and_failed_audit(tmp_path):
    paths = [tmp_path / f"{n}.mechanism.json" for n in ("a", "b")]
    mechanisms = [SimpleNamespace(mechanism_id=n) for n in ("a", "b")]
    evidence = [{"formalgen_certification": dict(accepted=True, lean_status=verify.KERNEL,
                                                 mechanism_id=n)} for n in ("a", "b")]
    audit = dict(strict_passed=True, certified_chain_count=1,
                 evidence_custody={"valid_receipts": 2}, strict_failures=[])

    def run(**kwargs):
        return verify.verify_pair(source=tmp_path / "X.lean", theorems=["A.x"], files=paths,
                                  proof_ids=("a:x", "b:y"), names=("a", "b"), replay=lambda: {},
                                  seal=lambda *args: evidence, encode=lambda e: repr(e).encode(), **kwargs)

    with patch.object(verify, "proof"), patch.object(verify, "bridge"), \
         patch.object(verify, "mechanism_from_json", side_effect=lambda p: mechanisms[paths.index(p)]), \
         patch.object(verify, "audit_theory_directory", return_value=audit):
        assert run(write=True) == run() == audit
        with pytest.raises(FileExistsError):
            run(write=True)
        audit["strict_passed"] = False
        with pytest.raises(ValueError):
            run()
        evidence.reverse()
        with pytest.raises(ValueError, match="Invalid certification"):
            run()
        evidence.reverse()
        evidence[0]["changed"] = True
        with pytest.raises(ValueError, match="Receipt differs"):
            run()
