from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from _lib.verification import silent
from _tools import qcat_proofs as q


def test_both_dialects_keep_distinct_original_and_companion_outcomes():
    assert len(q.WAVES) == 6 and len(q.SILENT_WAVES) == 2
    for wave in q.SILENT_WAVES:
        out = q.kernel_companion(q.lab_root(), *wave)["proof"]
        assert out["original_kernel"] == "silent" and out["original_audit"] == [silent.MISSING]
        assert len(out["numbered"]) == 10 and len(out["helpers"]) == 2
        assert len(out["companion"]["axioms"]) == 12
        assert out["queried"]["axioms"] == out["companion"]["axioms"]
        assert out["original_sha256"] == wave[1] != out["companion"]["source_sha256"]


def test_unexpected_output_or_changed_axioms_rejected():
    data = b"namespace T\ntheorem thm1_id : True := by trivial\nend T\n"
    def verify():
        silent.verify(data, sha256(data).hexdigest(), "T", numbered=1, helpers=[])
    result = SimpleNamespace(returncode=0, stderr="", stdout="warning")
    with patch.object(silent.lean_replay, "compile_source", return_value=result):
        with pytest.raises(ValueError, match="silently"):
            verify()
        result.stdout = ""
        with patch.object(silent, "reports", side_effect=[
                dict(names=["T.thm1_id"], axioms=["one"]), dict(names=["T.thm1_id"], axioms=["two"])]):
            with pytest.raises(ValueError, match="dependency"):
                verify()


def test_wrong_ledger_or_source_rejected():
    wave = q.SILENT_WAVES[0]
    with pytest.raises(ValueError, match="receipt"):
        q.kernel_companion(q.lab_root(), *wave[:-1], 110)
    with pytest.raises(ValueError, match="Changed input"):
        q.kernel_companion(q.lab_root(), wave[0], "0"*64, *wave[2:])


@pytest.mark.parametrize("wave", q.NAMED_WAVES)
def test_semantic_names_match_exact_receipt_and_both_live_axiom_lists(wave):
    out = q.named_companion(q.lab_root(), *wave)["proof"]
    assert out["original_kernel"] == "silent" and out["original_audit"] == [silent.MISSING]
    assert out["named"] == [wave[4] + "." + name for name in wave[-1]]
    assert len(out["companion"]["axioms"]) == 10
    assert out["queried"]["axioms"] == out["companion"]["axioms"]
    with pytest.raises(ValueError, match="inventory"):
        q.named_companion(q.lab_root(), *wave[:-1], wave[-1][::-1])
    for i, wrong in [(5, 0), (6, 99), (7, "other/")]:
        args = list(wave)
        args[i] = wrong
        with pytest.raises(ValueError, match="receipt"):
            q.named_companion(q.lab_root(), *args)
