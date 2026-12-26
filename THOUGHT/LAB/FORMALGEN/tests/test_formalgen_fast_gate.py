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


@pytest.fixture
def stage_blob(tmp_path, monkeypatch):
    """Exercise Git's index without a checkout, a commit or writes to the caller's index."""
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    root = cli.repo_root()

    def git(*args, data=None):
        return subprocess.check_output(
            ["git", "-C", str(root), "-c", "core.splitIndex=false", *args], input=data,
        ).decode("utf-8").strip()

    source = git("rev-parse", "--path-format=absolute", "--git-path", "objects")
    objects = tmp_path / "objects"
    objects.mkdir()
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "index"))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(objects))
    monkeypatch.setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", source)
    git("read-tree", "HEAD")

    def stage(path: Path, data: bytes | None, mode="100644"):
        rel = path.relative_to(root).as_posix()
        if data is None:
            # Omit the entry from this test's private index only.
            git("update-index", "--index-info", data=f"0 {'0' * 40}\t{rel}\n".encode())
            return rel
        oid = git("hash-object", "-w", "--stdin", data=data)
        git("update-index", "--add", "--cacheinfo", mode, oid, rel)
        return rel

    return stage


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


def test_formalgen_owns_its_stable_pin(monkeypatch, tmp_path):
    from formalgen import lean_certifier as cert

    assert cert.pinned_lean_version() == "4.37.1"
    pin = tmp_path / "lean-toolchain"
    monkeypatch.setattr(cert, "_TOOLCHAIN_FILE", pin)
    assert cert.find_lean_binary() is None
    for bad in ("", "leanprover/lean4:stable", "unrelated:v4.37.1", "leanprover/lean4:v4.37.1-rc1",
                "leanprover/lean4:v4.36.0"):
        pin.write_text(bad, encoding="utf-8")
        assert cert.pinned_lean_version() is None
        assert cert.find_lean_binary() is None


def test_archived_pair_version_is_scoped():
    from formalgen import lean_certifier as cert

    assert cert.pinned_lean_version() == "4.37.1"
    with pytest.raises(RuntimeError):
        with cert.historical_compass_replay():
            assert cert.pinned_lean_version() == "4.35.0"
            raise RuntimeError("aborted replay")
    assert cert.pinned_lean_version() == "4.37.1"


def test_automatic_discovery_skips_a_different_path_version(monkeypatch, tmp_path):
    from formalgen import lean_certifier as cert

    monkeypatch.delenv("THOUGHT_LEAN_BIN", raising=False)
    monkeypatch.delenv("LEAN_BIN", raising=False)
    monkeypatch.setenv("ELAN_HOME", str(tmp_path))
    version = cert.pinned_lean_version()
    preferred = tmp_path / "toolchains" / f"leanprover--lean4---v{version}" / "bin" / "lean"
    preferred.parent.mkdir(parents=True)
    preferred.write_text("#!/bin/sh\necho 'Lean (version " + version + ", test, Release)'\n")
    preferred.chmod(0o755)
    old = tmp_path / "lean"
    old.write_text("#!/bin/sh\necho 'Lean (version 4.35.0, test, Release)'\n")
    old.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert find_lean_binary() == str(preferred)
    monkeypatch.setenv("LEAN_BIN", str(old))
    assert find_lean_binary() is None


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


def test_fast_real_git_index_snapshot_and_staged_tampering(stage_blob, monkeypatch):
    root = cli.repo_root()
    study = LAB_ROOT / "FORMULA/active/v2_3/q25_sigma"
    mechanism = study / "q25_sigma.mechanism.json"
    evidence = study / "results/evidence_q25.json"
    orig = evidence.read_text(encoding="utf-8")
    stage_blob(mechanism, mechanism.read_bytes())
    stage_blob(evidence, evidence.read_bytes())
    blobs, read = cli._index_snapshot(root)
    assert mechanism in blobs and evidence in blobs
    assert read(mechanism) == mechanism.read_text(encoding="utf-8")
    assert read(evidence) == orig

    tampered = json.dumps(dict(json.loads(orig), measured_value=42))
    stage_blob(evidence, tampered.encode("utf-8"))
    # Limit this gate to the fixture's seal instead of auditing every study.
    monkeypatch.setattr(cli, "_indexed_lab_evidence", lambda root, files: [evidence])
    code, payload = cli.run_check([], changed=True, skip_corpus=True)
    assert code == 1
    assert any("payload digest" in failure for failure in payload["failures"])

    outside = root / "OTHER/evidence_outside.json"
    stage_blob(outside, b"target.json", mode="120000")
    lab_blobs, _ = cli._index_snapshot(root)
    assert outside not in lab_blobs
    stage_blob(evidence.with_name("evidence_sym.json"), b"evidence_q25.json", mode="120000")
    with pytest.raises(ValueError, match="Expected regular staged file"):
        cli._index_snapshot(root)


def test_fast_changed_triggers_when_only_receipt_lib_staged(stage_blob):
    rel = stage_blob(LAB_ROOT / "_lib/receipt.py", b"# receipt lib\n")
    code, payload = cli.run_check([], changed=True, skip_corpus=True)
    assert not payload.get("skipped")
    assert payload["relevant_paths"] == [rel]
    assert code == 0


@pytest.fixture
def indexed_inquiry(stage_blob):
    """stage_blob seeds its index from HEAD. Use the pins from that same tree."""
    root = cli.repo_root()
    pins = cli._committed_compass_pins(root)
    source, = [name for name in pins if Path(name).name == "Inquiry.lean"]
    return (root / cli.COMPASS_ROOT / source).parent, pins, source


def test_fast_changed_checks_run_folders_but_excludes_archives(stage_blob, indexed_inquiry, monkeypatch):
    study, _, _ = indexed_inquiry
    extra = study / "results/run_1/evidence_extra.json"
    stage_blob(study / "results/_archive/run_1/evidence_extra.json", b"{}")
    assert cli.run_check([], changed=True, skip_corpus=True)[1]["skipped"]
    rel = stage_blob(extra, b"{}")
    monkeypatch.setattr(cli, "_indexed_lab_evidence", lambda root, files: [extra])
    code, report = cli.run_check([], changed=True, skip_corpus=True)
    assert code == 1 and report["staged_evidence_paths"] == [rel]
    assert any("FG-REC-002" in msg and extra.name in msg for msg in report["failures"])


def test_fast_full_check_enforces_pins_even_without_a_discovered_study(monkeypatch):
    source = "studies/inquiry/active_inquiry/Inquiry.lean"
    group = json.loads((cli.repo_root() / cli.COMPASS_MANIFEST).read_bytes())[source]
    monkeypatch.setattr(cli, "_PINS", {source: group})
    monkeypatch.setattr(cli, "discover_mechanism_files", lambda _: [])
    code, report = cli.run_check([], changed=False, skip_corpus=True)
    assert code == 1
    for mid in group["models"]:
        assert f"Missing or mismatched Compass record: {mid}" in report["failures"]
    monkeypatch.setattr(cli, "_PINS", {})
    assert cli.run_check([], changed=False, skip_corpus=True)[0] == 0


def test_fast_changed_rejects_id_conflicting_with_unchanged_record(stage_blob, monkeypatch):
    original = LAB_ROOT / "FORMULA/active/v2_3/q25_sigma/q25_sigma.mechanism.json"
    model = mechanism_from_json(original)
    extra = ROOT / "corpus/examples/q25_review.mechanism.json"
    changed = replace(model, title=model.title + " (updated)")
    rel = stage_blob(extra, mechanism_to_json(changed).encode())
    monkeypatch.setattr(cli, "_indexed_lab_evidence", lambda root, files: [])
    code, report = cli.run_check([], changed=True, skip_corpus=True)
    assert code == 1
    assert any("q25_sigma" in msg and rel in msg and original.name in msg for msg in report["failures"])


@LIVE_LEAN
def test_fast_changed_requires_retiring_the_pin_with_its_record(stage_blob, indexed_inquiry, monkeypatch):
    study, _, _ = indexed_inquiry
    mechanism = study / "inquiry_separates.mechanism.json"
    evidence = study / "evidence_separates.json"
    stage_blob(mechanism, None)
    stage_blob(evidence, None)
    monkeypatch.setattr(cli, "_indexed_lab_evidence", lambda root, files: [study / "evidence_span.json"])
    code, report = cli.run_check([], changed=True, skip_corpus=True, require_equations=True)
    assert code == 1 and report["record_equations"]["verified"] == 1
    assert any("inquiry_separates" in msg for msg in report["failures"])
    assert any("evidence_separates.json" in msg for msg in report["failures"])
    # The private index deletion must leave the real files intact even if
    # this commit moves the study to another directory.
    live = cli.repo_root() / cli.COMPASS_ROOT / "studies/inquiry/active_inquiry"
    assert (live / mechanism.name).is_file() and (live / evidence.name).is_file()


def test_fast_compass_snapshot_preserves_bytes(stage_blob):
    root = cli.repo_root()
    proof = root / cli.COMPASS_ROOT / "studies/inquiry/active_inquiry/Inquiry.lean"
    packet = proof.with_name("fixture.holo")
    stage_blob(proof, b"-- comment\r\n")
    stage_blob(packet, b"\x00\xff\r\n")
    _, read = cli._index_snapshot(root)
    assert read(proof) == "-- comment\r\n"
    assert read(packet) == b"\x00\xff\r\n"


@LIVE_LEAN
def test_fast_staged_compass_lean_tampering_caught_from_index(tmp_path, monkeypatch):
    compass_dir = LAB_ROOT / "CAT_CAS" / "active" / "birth_of_a_compass" / "studies/inquiry/active_inquiry"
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


@LIVE_LEAN
@pytest.mark.parametrize("omitted", ["Inquiry.lean", "evidence_span.json"])
def test_fast_changed_requires_indexed_compass_inputs(monkeypatch, omitted):
    """An unstaged local copy must never repair an incomplete commit."""
    root = cli.repo_root()
    study = LAB_ROOT / "CAT_CAS/active/birth_of_a_compass/studies/inquiry/active_inquiry"
    missing = study / omitted
    assert missing.is_file()
    files = {path: path.read_text(encoding="utf-8") for path in (
        study / "Inquiry.lean", study / "inquiry_span.mechanism.json", study / "evidence_span.json"
    ) if path != missing}

    def read(path):
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    monkeypatch.setattr(cli, "staged_paths", lambda _: [missing.relative_to(root).as_posix()])
    monkeypatch.setattr(cli, "_index_snapshot", lambda _: (files, read))
    code, report = cli.run_check([], changed=True, skip_corpus=True, require_equations=True)
    assert code == 1
    assert report["record_equations"]["gaps"] == ["inquiry_span"]
    assert any(f"Missing Compass artifact: {omitted}" in msg for msg in report["failures"])
    if omitted == "Inquiry.lean":
        assert report["evidence_custody"]["verified_seals"] == 0
        assert not report["staged_evidence"][0]["passed"]
    assert source_review(mechanism_from_json(study / "inquiry_span.mechanism.json")).passed


@LIVE_LEAN
def test_fast_changed_uses_the_staged_compass_manifest(monkeypatch):
    root = cli.repo_root()
    study = root / cli.COMPASS_ROOT / "studies/inquiry/active_inquiry"
    manifest = root / cli.COMPASS_MANIFEST
    proof = study / "Inquiry.lean"
    mechanism = study / "inquiry_span.mechanism.json"
    evidence = study / "evidence_span.json"
    pins = json.loads(manifest.read_text())
    pins["studies/inquiry/active_inquiry/Inquiry.lean"]["lean_sha256"] = "0" * 64
    files = {p: p.read_text() for p in (proof, mechanism, evidence)}
    files[manifest] = json.dumps(pins)
    monkeypatch.setattr(cli, "staged_paths", lambda _: [mechanism.relative_to(root).as_posix()])
    monkeypatch.setattr(cli, "_index_snapshot", lambda _: (files, files.__getitem__))
    code, report = cli.run_check([], changed=True, skip_corpus=True, require_equations=True)
    assert code == 1 and any("Changed Compass artifact: Inquiry.lean" in e for e in report["failures"])
    assert source_review(mechanism_from_json(mechanism)).passed


def test_fast_manifest_only_edit_rechecks_unchanged_owners(stage_blob, indexed_inquiry, monkeypatch):
    manifest = cli.repo_root() / cli.COMPASS_MANIFEST
    study, pins, source = indexed_inquiry
    group = pins[source]
    group["lean_sha256"] = "0" * 64
    rel = stage_blob(manifest, json.dumps(pins).encode())
    # The worktree can already contain the edit. Compare with the committed pins.
    monkeypatch.setattr(cli, "_PINS", pins)
    monkeypatch.setattr(cli, "_indexed_lab_evidence", lambda root, files: [
        study / pin["evidence"] for pin in group["models"].values()
    ])
    code, report = cli.run_check([], changed=True, skip_corpus=True)
    assert code == 1 and report["relevant_paths"] == [rel]
    assert {row["mechanism_id"] for row in report["staged_mechanisms"]} == set(group["models"])
    assert len(report["staged_evidence"]) == len(group["models"])
    assert all(not row["passed"] for row in report["staged_evidence"])
    assert any("Changed Compass artifact: Inquiry.lean" in msg for msg in report["failures"])


def test_fast_staged_packet_rechecks_owners_and_skips_unrelated_files(stage_blob, monkeypatch):
    study = cli.repo_root() / cli.COMPASS_ROOT / "self_expanding_compass/learned_coordinates/closure"
    stage_blob(study / "unrelated.holo", b"\xff")
    assert cli.run_check([], changed=True, skip_corpus=True)[1]["skipped"]
    packet = study / "successor.holo"
    rel = stage_blob(packet, packet.read_bytes() + b"\x00")
    monkeypatch.setattr(cli, "_indexed_lab_evidence", lambda root, files: [
        path for path in files if path.parent == study and path.match("evidence_*.json")
    ])
    code, report = cli.run_check([], changed=True, skip_corpus=True, require_equations=True)
    assert code == 1 and report["relevant_paths"] == [rel]
    assert set(report["record_equations"]["gaps"]) == {"compass_recombine", "compass_complete"}
    assert any("Changed Compass artifact: successor.holo" in msg for msg in report["failures"])


@LIVE_LEAN
@pytest.mark.parametrize("name", ["Rule.lean", "successor.holo"])
def test_fast_input_referenced_by_evidence_is_also_required(monkeypatch, name):
    root = cli.repo_root()
    base = root / cli.COMPASS_ROOT
    study = base / "self_expanding_compass/learned_coordinates/closure"
    mechanism = study / "compass_recombine.mechanism.json"
    evidence = study / "evidence_compass_recombine.json"
    missing = study / name
    inputs = json.loads(evidence.read_text())["compass_files_sha256"]
    files = {base / rel: (base / rel).read_bytes() for rel in inputs if base / rel != missing}
    files[mechanism] = mechanism.read_text()
    files[evidence] = evidence.read_text()
    files[study / "Emitted.lean"] = (study / "Emitted.lean").read_text()
    assert missing.is_file() and missing.relative_to(base).as_posix() in inputs
    monkeypatch.setattr(cli, "staged_paths", lambda _: [missing.relative_to(root).as_posix()])
    monkeypatch.setattr(cli, "_index_snapshot", lambda _: (files, files.__getitem__))
    code, report = cli.run_check([], changed=True, skip_corpus=True, require_equations=True)
    assert code == 1
    assert report["record_equations"]["gaps"] == ["compass_recombine"]
    assert any(f"Missing Compass artifact: {name}" in error for error in report["failures"])
