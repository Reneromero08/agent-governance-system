import ast
from unittest.mock import patch

import pytest

from _lib.verification import locked
from _tools import lab_inventory, locked_proofs as proof


def test_climb_live_reports_and_rejections():
    result = proof.verify()
    assert result["names"] == ["Climb.pull", "Climb.base"]
    assert len(result["rejected"]) == 1 and len(result["axioms"]) == 2


def test_mutants_cannot_skip_or_duplicate_a_control():
    params = proof.CLIMB
    text = (proof.COMPASS / "knowability_reports/Climb.lean").read_text()
    for edits in [[], [("missing edit token", "x", 1)], params["edits"] * 2, [("h", "x", True)]]:
        with pytest.raises(ValueError):
            locked.check_lock(text, params["lock"], 2, edits)
    with pytest.raises(ValueError, match="lock"):
        locked.check_lock(text, "0" * 64, 2, params["edits"])
    with patch("FORMALGEN.formalgen.lean_certifier.verify_repair_preserves_lock", return_value=(True, "")):
        with pytest.raises(ValueError, match="Mutation"):
            locked.check_lock(text, params["lock"], 2, params["edits"])


def test_reject_partial_static_or_incorrect_certification():
    with patch("FORMALGEN.formalgen.lean_certifier.certify_lean_source") as run:
        cert = run.return_value
        cert.passed = cert.lean_binary_available = True
        cert.audit_errors = ()
        cert.status = "lean_kernel_verified"
        cert.certificate_sha256 = proof.CLIMB["digest"]
        cert.lock_sha256 = proof.CLIMB["lock"]
        for out in ["", "'Climb.pull' does not depend on any axioms",
                    "'Climb.base' does not depend on any axioms\n'Climb.pull' does not depend on any axioms"]:
            cert.compiler_output = out
            with pytest.raises(ValueError, match="Unverified"):
                proof.verify()
        cert.status = "audited_no_lean_binary"
        cert.compiler_output = "\n".join(f"'{n}' does not depend on any axioms" for n in proof.CLIMB["names"])
        with pytest.raises(ValueError):
            proof.verify()


def test_lock_graph_counts_calls_and_preserves_intermediary():
    src = "from peer import certify_lean_source\nextract_locked_skeleton(x)\nverify_repair_preserves_lock(a,b)\n"
    assert not list(lab_inventory.locks("p.py", ast.parse(src), {}))
    row, = lab_inventory.locks("p.py", ast.parse(src + "certify_lean_source(x)"), {})
    assert row["via"] == "peer" and row["line"] == 4
