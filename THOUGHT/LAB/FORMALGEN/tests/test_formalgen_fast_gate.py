"""Fast (<15s) adversarial pre-commit gate regressions for FormalGen."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cli
from formalgen import (
    DimensionVec,
    FieldSpec,
    FormalGenPipeline,
    MechanismRecord,
    MorphismSpec,
    ObjectSpec,
    effective_verification_tier,
    find_lean_binary,
    record_obligations,
    source_review,
)
from formalgen.compass import use_index_reader
from formalgen.lean_certifier import (
    _toolchain_sort_key,
    audit_lean_certificate,
    certify_lean_source,
    generate_mechanism_lean,
)
from formalgen.loader import (
    mechanism_from_json,
    mechanism_from_text,
    mechanism_to_json,
)

LIVE_LEAN = pytest.mark.skipif(not find_lean_binary(), reason="needs a live Lean kernel")


def _field(name: str = "x", label: str = "gate_value", lo: float = 0.0, hi: float = 1.0) -> FieldSpec:
    return FieldSpec(name, label, DimensionVec(), "scalar", lo, hi)


def _obj(name: str, label: str = "gate_value", lo: float = 0.0) -> ObjectSpec:
    return ObjectSpec(name, (_field(label=label, lo=lo),), witness=(("x", lo),))


def _model(
    name: str = "gate_mech",
    expr: str = "out.x = in.x",
    *,
    verification_tier: str = "verified",
) -> MechanismRecord:
    src = _obj("src")
    dst = _obj("dst")
    step = MorphismSpec("step", src.object_id, dst.object_id, expr, "assumed", "gate_law")
    return MechanismRecord(
        name,
        "Fast gate synthetic mechanism",
        "TEST",
        "synthetic:fast_gate",
        (src, dst),
        (step,),
        src.object_id,
        dst.object_id,
        predeclared_test_criteria=("output in target domain",),
        verification_tier=verification_tier,
    )


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )


@LIVE_LEAN
def test_fast_lean_bypasses_fail_closed():
    header = "set_option autoImplicit false\n"
    stop_res = certify_lean_source(header + "theorem bogus : (1:Nat) = 2 := by\n  stop\n  rfl\n")
    assert not stop_res.passed and stop_res.status == "failed"
    assert any("LEAN_KERNEL_OUTPUT" in e or "LEAN_AXIOM_ERROR" in e for e in stop_res.audit_errors)

    raw_sorry = header + 'def s : String := r#"a"b"#\ntheorem bogus : (1:Nat) = 2 := by sorry -- "\n'
    assert any("sorry" in e for e in audit_lean_certificate(raw_sorry))
    raw_res = certify_lean_source(raw_sorry)
    assert not raw_res.passed and raw_res.status == "failed"

    orig, _ = generate_mechanism_lean(cli.get_mechanism_by_id("cat_cas_xor_tape"))
    repaired_stop = orig.replace("  exact f.domain_ok x hx", "  stop", 1)
    assert repaired_stop != orig
    rep_res = certify_lean_source(repaired_stop, original_locked_source=orig)
    assert not rep_res.passed and rep_res.status == "failed"


def test_fast_lean_binary_pinning_and_no_lean_fail_closed(monkeypatch, tmp_path):
    monkeypatch.delenv("THOUGHT_LEAN_BIN", raising=False)
    monkeypatch.setenv("LEAN_BIN", "/bin/true")
    assert find_lean_binary() is None

    code_src, _ = generate_mechanism_lean(cli.get_mechanism_by_id("cat_cas_xor_tape"))
    res = certify_lean_source(code_src)
    assert not res.passed and res.status == "audited_no_lean_binary"
    assert any("LEAN_UNAVAILABLE" in e for e in res.audit_errors)

    wrong_ver = tmp_path / "fake_lean"
    wrong_ver.write_text(
        "#!/bin/sh\necho 'Lean (version 4.9.0, x86_64-unknown-linux-gnu, Release)'\n",
        encoding="utf-8",
    )
    wrong_ver.chmod(0o755)
    monkeypatch.setenv("LEAN_BIN", str(wrong_ver))
    assert find_lean_binary() is None

    assert _toolchain_sort_key(Path("leanprover--lean4---v4.35.0")) > _toolchain_sort_key(
        Path("leanprover--lean4---v4.9.0")
    )

    monkeypatch.setattr("formalgen.lean_certifier.find_lean_binary", lambda: None)
    monkeypatch.setattr(cli, "find_lean_binary", lambda: None)
    mech = _model("no_lean_fast_gate")
    rec = FormalGenPipeline().register_mechanism(mech)
    assert not rec.accepted
    assert rec.lean_certification["status"] == "audited_no_lean_binary"

    mech_path = tmp_path / "no_lean_fast_gate.mechanism.json"
    mech_path.write_text(mechanism_to_json(mech), encoding="utf-8")
    code, payload = cli.run_check([str(mech_path)], changed=False, skip_corpus=True)
    assert code == 1 and not payload["passed"]
    assert payload["checked_files"][0]["accepted"] is False


@LIVE_LEAN
def test_fast_verification_tier_draft_vs_verified(tmp_path, monkeypatch):
    import formalgen.schema as fg_schema

    prose_verified = _model("prose_verified_gate", "unmeasured")
    p_verified = tmp_path / "prose_verified_gate.mechanism.json"
    p_verified.write_text(mechanism_to_json(prose_verified), encoding="utf-8")
    code, payload = cli.run_check([str(p_verified)], False, True, require_equations=True)
    assert code == 1
    assert "prose_verified_gate" in payload["record_equations"]["gaps"]

    prose_draft = _model("prose_draft_gate", "unmeasured", verification_tier="draft")
    p_draft = tmp_path / "prose_draft_gate.mechanism.json"
    p_draft.write_text(mechanism_to_json(prose_draft), encoding="utf-8")
    code, payload = cli.run_check([str(p_draft)], False, True, require_equations=True)
    assert code == 0
    assert payload["record_equations"]["gaps"] == []
    assert "prose_draft_gate" in payload["record_equations"]["drafts"]

    bad_data = prose_draft.to_dict()
    bad_data["verification_tier"] = "sketch"
    with pytest.raises(ValueError, match="verification_tier"):
        mechanism_from_text(json.dumps(bad_data), tmp_path / "bad_tier.mechanism.json")

    cw01_path = (
        LAB_ROOT
        / "CAT_CAS"
        / "active"
        / "compass_wall_bridge"
        / "cw01_nonlinear_s5_palindrome_relay.mechanism.json"
    )
    cw01 = mechanism_from_json(cw01_path)
    assert effective_verification_tier(cw01) == "verified"

    monkeypatch.setattr(
        fg_schema,
        "_DRAFT_PINS",
        {prose_verified.mechanism_id: {"record_sha256": prose_verified.sha256()}},
    )
    assert effective_verification_tier(prose_verified) == "draft"
    assert effective_verification_tier(replace(prose_verified, title="Mutated Title")) == "verified"


def test_fast_real_git_index_snapshot_and_staged_tampering(tmp_path, monkeypatch):
    # Isolate the temporary repository when this test runs inside a Git hook.
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key, raising=False)

    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "FormalGen Test")
    _git(tmp_path, "config", "user.email", "formalgen-test@example.invalid")

    src_dir = LAB_ROOT / "FORMULA" / "active" / "v2_3" / "q25_sigma"
    dst_dir = tmp_path / "THOUGHT" / "LAB" / "FORMULA" / "active" / "v2_3" / "q25_sigma"
    (dst_dir / "results").mkdir(parents=True)

    mech_dst = dst_dir / "q25_sigma.mechanism.json"
    ev_dst = dst_dir / "results" / "evidence_q25.json"
    orig_mech = (src_dir / "q25_sigma.mechanism.json").read_text(encoding="utf-8")
    orig_ev = (src_dir / "results" / "evidence_q25.json").read_text(encoding="utf-8")
    mech_dst.write_text(orig_mech, encoding="utf-8")
    ev_dst.write_text(orig_ev, encoding="utf-8")

    rel_mech = mech_dst.relative_to(tmp_path).as_posix()
    rel_ev = ev_dst.relative_to(tmp_path).as_posix()
    _git(tmp_path, "add", rel_mech, rel_ev)
    _git(tmp_path, "commit", "-m", "commit clean q25 mechanism and evidence")

    blobs, read = cli._index_snapshot(tmp_path)
    assert mech_dst in blobs and ev_dst in blobs
    assert read(mech_dst) == orig_mech
    assert read(ev_dst) == orig_ev

    tampered_ev = json.dumps(dict(json.loads(orig_ev), measured_value=42))
    ev_dst.write_text(tampered_ev, encoding="utf-8")
    _git(tmp_path, "add", rel_ev)
    ev_dst.write_text(orig_ev, encoding="utf-8")

    monkeypatch.setattr(cli, "repo_root", lambda: tmp_path)
    code, payload = cli.run_check([], changed=True, skip_corpus=True)
    assert code == 1
    assert any("payload digest" in failure for failure in payload["failures"])

    sym_path = dst_dir / "results" / "evidence_sym.json"
    sym_path.symlink_to("evidence_q25.json")
    _git(tmp_path, "add", sym_path.relative_to(tmp_path).as_posix())
    with pytest.raises(ValueError, match="Expected regular staged file"):
        cli._index_snapshot(tmp_path)

    # A symlink outside THOUGHT/LAB/ must be ignored by Lab-scoped _index_snapshot.
    _git(tmp_path, "reset", "HEAD", sym_path.relative_to(tmp_path).as_posix())
    sym_path.unlink()
    outside_dir = tmp_path / "OTHER"
    outside_dir.mkdir()
    (outside_dir / "target.json").write_text("{}", encoding="utf-8")
    outside_sym = outside_dir / "evidence_outside.json"
    outside_sym.symlink_to("target.json")
    _git(tmp_path, "add", outside_sym.relative_to(tmp_path).as_posix())
    lab_blobs, _ = cli._index_snapshot(tmp_path)
    assert outside_sym not in lab_blobs


def test_fast_changed_triggers_when_only_receipt_lib_staged(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key, raising=False)
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "FormalGen Test")
    _git(tmp_path, "config", "user.email", "formalgen-test@example.invalid")
    receipt_dst = tmp_path / "THOUGHT" / "LAB" / "_lib" / "receipt.py"
    receipt_dst.parent.mkdir(parents=True)
    receipt_dst.write_text("# receipt lib\n", encoding="utf-8")
    rel = receipt_dst.relative_to(tmp_path).as_posix()
    _git(tmp_path, "add", rel)
    monkeypatch.setattr(cli, "repo_root", lambda: tmp_path)
    code, payload = cli.run_check([], changed=True, skip_corpus=True)
    assert not payload.get("skipped")
    assert payload["relevant_paths"] == [rel]
    assert code == 0


@LIVE_LEAN
def test_fast_staged_compass_lean_tampering_caught_from_index(tmp_path, monkeypatch):
    compass_dir = LAB_ROOT / "CAT_CAS" / "active" / "birth_of_a_compass" / "active_inquiry"
    inquiry_mech = mechanism_from_json(compass_dir / "inquiry_span.mechanism.json")
    inquiry_lean = compass_dir / "Inquiry.lean"

    assert source_review(inquiry_mech).passed

    def tampered_reader(path: Path) -> bytes:
        if path == inquiry_lean:
            return b"-- tampered Inquiry.lean in git index\n"
        return path.read_bytes()

    with use_index_reader(tampered_reader):
        with pytest.raises(ValueError, match="Changed Compass artifact"):
            record_obligations(inquiry_mech)
        review = source_review(inquiry_mech)
        assert not review.passed
        assert any("Changed Compass artifact" in issue for issue in review.issues)
