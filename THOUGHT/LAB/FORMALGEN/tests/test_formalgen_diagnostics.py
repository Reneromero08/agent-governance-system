"""Deterministic tests for FormalGen wire vocabulary, evidence sealing, and audit diagnostics.

Run from ``THOUGHT/LAB``::

    PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_diagnostics.py -v

Coverage:
  * canonical wire vocabulary + alias canonicalization, while typed compatibility
    still rejects equal labels carrying different SI/domain dimensions;
  * ``certify_mechanism_with_evidence`` seals evidence onto the mechanism's Lean
    certificate receipt (chained, linked, canonical receipt verifies) and fails
    closed on a rejected numerical test;
  * ``cli.py audit --strict`` names isolated mechanisms (FG-COMP-001) and
    unchained/unlinked evidence receipts (FG-REC-003/FG-REC-004), while advisory
    mode reports the same advisories without failing;
  * a genuinely chained + sealed theory directory passes strict audit with
    ``certified_chain_count >= 1`` and clean evidence custody;
  * ``cli.py wires`` renders the canonical vocabulary in JSON and text mode.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import pytest

FORMALGEN_ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = FORMALGEN_ROOT.parent
if str(FORMALGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_ROOT))

from corpus.lab_mechanisms import get_mechanism_by_id  # noqa: E402  (path bootstrap first)
from formalgen.lean_certifier import find_lean_binary  # noqa: E402
from formalgen.loader import mechanism_to_json  # noqa: E402
from formalgen.pipeline import (  # noqa: E402
    NumericalTestSpec,
    certify_mechanism_with_evidence,
)
from formalgen.schema import DIM_BITS, DimensionVec, FieldSpec  # noqa: E402
from formalgen.typing_and_feasibility import (  # noqa: E402
    canonical_wire_vocabulary,
    fields_type_compatible,
    normalize_label,
)

CLI = FORMALGEN_ROOT / "cli.py"
HEX64 = re.compile(r"^[0-9a-f]{64}$")

# Canonical wires introduced for the catalytic-tape / quantum-information doors.
REQUIRED_CANONICAL_WIRES = (
    "catalytic_min_entropy_bits",
    "global_entropy_bits",
    "conditional_entropy_bits",
    "dissipated_heat_j",
    "boundary_entropy_bits",
    "restoration_fidelity",
)

# Two corpus mechanisms with no compositional exit->entry link in either direction.
ISOLATED_PAIR = ("cat_cas_xor_tape", "formula_meaning_wave_speed")
# Two corpus mechanisms forming a genuine exit->entry compositional chain.
CHAIN_PAIR = ("cat_cas_xor_tape", "holo_borrow_return")


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=str(cwd or FORMALGEN_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


def _load_lab_receipt():
    """Load ``THOUGHT/LAB/_lib/receipt.py`` under a private test module name."""
    spec = importlib.util.spec_from_file_location(
        "formalgen_test_diagnostics_receipt",
        str(LAB_ROOT / "_lib" / "receipt.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_mechanism(directory: Path, mechanism_id: str, filename: str | None = None) -> Path:
    path = directory / (filename or f"{mechanism_id}.mechanism.json")
    path.write_text(mechanism_to_json(get_mechanism_by_id(mechanism_id)), encoding="utf-8")
    return path


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _has_code(entries: Iterable[str], code: str) -> bool:
    return any(code in entry for entry in entries)


# --------------------------------------------------------------------------- #
# 1. Canonical wire vocabulary, aliases, and typed incompatibility
# --------------------------------------------------------------------------- #
def test_canonical_wire_vocabulary_and_entropy_aliases() -> None:
    vocab = canonical_wire_vocabulary()

    for canonical in REQUIRED_CANONICAL_WIRES:
        assert canonical in vocab, f"missing canonical wire {canonical!r}"
        assert vocab[canonical] == sorted(vocab[canonical])
        assert len(set(vocab[canonical])) == len(vocab[canonical])
        # Every listed alias canonicalizes onto its key, and keys are idempotent.
        assert normalize_label(canonical) == canonical
        for alias in vocab[canonical]:
            assert normalize_label(alias) == canonical, (alias, vocab[canonical])

    # Canonical self-registration is a data quirk: a canonical wire may be
    # reachable only through its aliases, but is still the normalize() fixed point.
    assert normalize_label("restoration_fidelity") == "restoration_fidelity"
    assert "reversal_fidelity" in vocab["restoration_fidelity"]

    # Catalytic-tape entropy aliases collapse onto one canonical wire.
    assert normalize_label("dirty_tape_min_entropy") == "catalytic_min_entropy_bits"
    assert normalize_label("min_entropy_bits") == "catalytic_min_entropy_bits"
    assert (
        normalize_label("dirty_tape_min_entropy")
        == normalize_label("min_entropy_bits")
        == "catalytic_min_entropy_bits"
    )
    # Punctuation/capitalization normalization feeds the same alias table.
    assert normalize_label("  Dirty-Tape  Min Entropy ") == "catalytic_min_entropy_bits"
    assert normalize_label("Quantum Conditional Entropy") == "conditional_entropy_bits"
    assert normalize_label("cycle dissipation j") == "dissipated_heat_j"

    # Aliases are grouped, never duplicated across canonical wires.
    flat = [alias for aliases in vocab.values() for alias in aliases]
    assert len(flat) == len(set(flat))

    # Same canonical label, different SI/domain dimension -> still incompatible.
    bits_field = FieldSpec(
        name="min_entropy",
        label="min_entropy_bits",
        dim=DIM_BITS,
        math_type="scalar",
        lower=0.0,
        upper=64.0,
    )
    area_field = FieldSpec(
        name="min_entropy_area",
        label="min_entropy_bits",
        dim=DimensionVec(length=2, domain_unit="m^2"),
        math_type="scalar",
        lower=0.0,
        upper=64.0,
    )
    assert fields_type_compatible(bits_field, area_field) is False
    assert fields_type_compatible(area_field, bits_field) is False

    # Dimension mismatch alone is enough: relabeling cannot rescue the pair.
    area_relabelled = FieldSpec(
        name="min_entropy_area",
        label="dirty_tape_min_entropy",
        dim=DimensionVec(length=2, domain_unit="m^2"),
        math_type="scalar",
        lower=0.0,
        upper=64.0,
    )
    assert fields_type_compatible(bits_field, area_relabelled) is False

    # Positive control: identical normalized label + dimension + math type matches.
    bits_twin = FieldSpec(
        name="min_entropy_alias",
        label="dirty_tape_min_entropy",
        dim=DIM_BITS,
        math_type="scalar",
        lower=1.0,
        upper=8.0,
    )
    assert fields_type_compatible(bits_field, bits_twin) is True


# --------------------------------------------------------------------------- #
# 2. certify_mechanism_with_evidence: sealing, chaining, fail-closed numerics
# --------------------------------------------------------------------------- #
def test_certify_mechanism_with_evidence_seals_and_chains_receipts(tmp_path: Path) -> None:
    lab_receipt = _load_lab_receipt()
    mech_path = _write_mechanism(tmp_path, "cat_cas_xor_tape")

    sealed = certify_mechanism_with_evidence(
        mech_path,
        {"experiment": "E1", "metric": 1.0},
        numerical_tests=(
            NumericalTestSpec("m1", "exact", lambda: 1.0, 1.0, rel_tol=0.01),
        ),
    )

    certification = sealed["formalgen_certification"]
    receipt = sealed["receipt"]

    assert certification["accepted"] is True
    assert certification["mechanism_id"] == "cat_cas_xor_tape"
    assert certification["mechanism_file"] == mech_path.name
    assert HEX64.match(certification["lean_lock_sha256"]), certification["lean_lock_sha256"]
    assert certification["lean_lock_sha256"] != ""
    assert certification["numerical_results"][0]["passed"] is True
    assert certification["numerical_results"][0]["test_id"] == "m1"

    assert receipt["schema"] == "thought.catalytic_receipt.v1"
    assert receipt["layer"] == "formula_evidence"
    assert receipt["operation"] == "evidence_cat_cas_xor_tape"
    assert (
        receipt["parent_receipt_hash"]
        == certification["mechanism_receipt_hash"]
    ), "evidence receipt must be chained to its mechanism certificate receipt"
    assert receipt["metadata"]["mechanism_id"] == "cat_cas_xor_tape"
    assert receipt["metadata"]["mechanism_file"] == mech_path.name
    assert receipt["metadata"]["lean_lock_sha256"] == certification["lean_lock_sha256"]
    assert receipt["metadata"]["mechanism_receipt_hash"] == certification["mechanism_receipt_hash"]
    assert receipt["metadata"]["numerical_tests_passed"] == 1
    assert lab_receipt.verify_receipt(sealed["receipt"]) == []

    # The sealed payload itself stays free of nesting/secret receipt material.
    assert "formalgen_certification" in sealed
    assert sealed["experiment"] == "E1"
    assert sealed["metric"] == 1.0

    lean_bin = find_lean_binary()
    if lean_bin is not None:
        assert certification["lean_status"] == "lean_kernel_verified", certification
        assert receipt["metadata"]["lean_status"] == "lean_kernel_verified"
    else:
        assert certification["lean_status"] == "audited_no_lean_binary", certification

    # Fail-closed numerical control: 100% error with rel_tol=0.01 must reject.
    with pytest.raises(RuntimeError) as excinfo:
        certify_mechanism_with_evidence(
            mech_path,
            {"experiment": "E1", "metric": 1.0},
            numerical_tests=(
                NumericalTestSpec("m_fail", "mismatch", lambda: 2.0, 1.0, rel_tol=0.01),
            ),
            fail_on_reject=True,
        )
    message = str(excinfo.value)
    assert "cat_cas_xor_tape" in message
    assert "m_fail" in message

    # With fail_on_reject=False the same mismatch is sealed but marked rejected.
    soft = certify_mechanism_with_evidence(
        mech_path,
        {"experiment": "E1", "metric": 2.0},
        numerical_tests=(
            NumericalTestSpec("m_fail", "mismatch", lambda: 2.0, 1.0, rel_tol=0.01),
        ),
        fail_on_reject=False,
    )
    assert soft["formalgen_certification"]["accepted"] is False
    assert soft["formalgen_certification"]["numerical_results"][0]["passed"] is False


# --------------------------------------------------------------------------- #
# 3. Strict audit detects isolated islands and unchained receipts
# --------------------------------------------------------------------------- #
def test_audit_theory_directory_detects_isolated_islands_and_unchained_receipts(
    tmp_path: Path,
) -> None:
    lab_receipt = _load_lab_receipt()

    for mechanism_id in ISOLATED_PAIR:
        _write_mechanism(tmp_path, mechanism_id)

    # A canonical receipt that verifies but is unchained and detached from any
    # mechanism/Lean lock: FG-REC-003 + FG-REC-004 must both fire.
    h0 = lab_receipt.sha256_bytes(b"formalgen-diagnostics-unchained")
    h1 = lab_receipt.sha256_bytes(b"formalgen-diagnostics-evidence")
    bad_receipt = lab_receipt.build_receipt(
        layer="formula_evidence",
        operation="manual_evidence_no_mechanism",
        pre_sha256=h0,
        post_sha256=h1,
        parent_receipt_hash="",
        pure_catalytic=False,
        metadata={"producer": "hand_rolled"},
    )
    assert lab_receipt.verify_receipt(bad_receipt) == []
    assert bad_receipt["parent_receipt_hash"] == ""
    assert "mechanism_id" not in bad_receipt["metadata"]
    assert "lean_lock_sha256" not in bad_receipt["metadata"]
    _write_json(tmp_path / "evidence_bad.json", bad_receipt)

    # Strict mode: fail closed on islands + unchained/unlinked evidence.
    strict_proc = _run_cli("audit", str(tmp_path), "--strict", "--json", cwd=tmp_path)
    assert strict_proc.returncode == 1, strict_proc.stderr + strict_proc.stdout
    strict_payload = json.loads(strict_proc.stdout)

    assert strict_payload["command"] == "audit"
    assert strict_payload["strict"] is True
    assert strict_payload["passed"] is False
    assert strict_payload["strict_passed"] is False
    assert strict_payload["load_errors"] == []
    assert strict_payload["mechanism_count"] == 2
    assert strict_payload["certified_chain_count"] == 0
    assert strict_payload["isolated_mechanism_count"] == 2
    assert sorted(strict_payload["isolated_mechanisms"]) == sorted(ISOLATED_PAIR)

    for code in ("FG-COMP-001", "FG-REC-003", "FG-REC-004"):
        assert _has_code(strict_payload["advisories"], code), (code, strict_payload["advisories"])
        assert _has_code(strict_payload["strict_failures"], code), (
            code,
            strict_payload["strict_failures"],
        )

    custody = strict_payload["evidence_custody"]
    assert custody["files_scanned"] == 1
    assert custody["valid_receipts"] == 1
    assert custody["invalid_receipts"] == []
    assert custody["unchained_receipts"] == ["evidence_bad.json"]
    assert custody["unlinked_evidence"] == ["evidence_bad.json"]

    # Advisory mode: identical advisories, exit 0 because nothing is strict.
    advisory_proc = _run_cli("audit", str(tmp_path), "--json", cwd=tmp_path)
    assert advisory_proc.returncode == 0, advisory_proc.stderr + advisory_proc.stdout
    advisory_payload = json.loads(advisory_proc.stdout)

    assert advisory_payload["strict"] is False
    assert advisory_payload["passed"] is True
    assert advisory_payload["strict_passed"] is False
    assert advisory_payload["advisories"] == strict_payload["advisories"]
    assert advisory_payload["strict_failures"] == strict_payload["strict_failures"]
    assert advisory_payload["evidence_custody"] == strict_payload["evidence_custody"]
    for code in ("FG-COMP-001", "FG-REC-003", "FG-REC-004"):
        assert _has_code(advisory_payload["advisories"], code), (
            code,
            advisory_payload["advisories"],
        )


# --------------------------------------------------------------------------- #
# 4. Strict audit passes for a genuinely chained and sealed directory
# --------------------------------------------------------------------------- #
def test_audit_theory_directory_strict_passes_when_chained_and_sealed(tmp_path: Path) -> None:
    lab_receipt = _load_lab_receipt()

    first_path = _write_mechanism(tmp_path, CHAIN_PAIR[0])
    second_path = _write_mechanism(tmp_path, CHAIN_PAIR[1])

    sealed_01 = certify_mechanism_with_evidence(
        first_path,
        {"experiment": "E-CUSTODY", "stage": 1, "metric": 1.0},
        numerical_tests=(NumericalTestSpec("m1", "exact", lambda: 1.0, 1.0, rel_tol=0.01),),
    )
    assert sealed_01["formalgen_certification"]["accepted"] is True
    receipt_01_hash = sealed_01["receipt"]["receipt_hash"]
    assert HEX64.match(receipt_01_hash), receipt_01_hash
    _write_json(tmp_path / "evidence_01.json", sealed_01)

    sealed_02 = certify_mechanism_with_evidence(
        second_path,
        {"experiment": "E-CUSTODY", "stage": 2, "metric": 2.0},
        numerical_tests=(NumericalTestSpec("m2", "exact", lambda: 2.0, 2.0, rel_tol=0.01),),
        upstream_receipt_hash=receipt_01_hash,
    )
    assert sealed_02["formalgen_certification"]["accepted"] is True
    assert (
        sealed_02["formalgen_certification"]["upstream_receipt_hash"] == receipt_01_hash
    )
    # The upstream link is carried in metadata, while parent stays the mechanism receipt.
    assert (
        sealed_02["receipt"]["parent_receipt_hash"]
        == sealed_02["formalgen_certification"]["mechanism_receipt_hash"]
    )
    assert lab_receipt.verify_receipt(sealed_02["receipt"]) == []
    _write_json(tmp_path / "evidence_02.json", sealed_02)

    proc = _run_cli("audit", str(tmp_path), "--strict", "--json", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)

    assert payload["command"] == "audit"
    assert payload["strict"] is True
    assert payload["passed"] is True
    assert payload["load_errors"] == []
    assert payload["strict_passed"] is True
    assert payload["strict_failures"] == []
    assert payload["mechanism_count"] == 2
    assert payload["certified_chain_count"] >= 1
    assert payload["chains_by_length"].get("2", 0) >= 1
    assert payload["isolated_mechanism_count"] == 0
    assert sorted(
        {mid for chain in payload["sample_chains"] for mid in chain["mechanisms"]}
    ) == sorted(CHAIN_PAIR)

    custody = payload["evidence_custody"]
    assert custody["files_scanned"] == 2
    assert custody["valid_receipts"] == 2
    assert custody["invalid_receipts"] == []
    assert custody["unchained_receipts"] == []
    assert custody["unlinked_evidence"] == []
    assert custody["missing_receipt_files"] == []


# --------------------------------------------------------------------------- #
# 5. cli.py wires: JSON and text rendering of the canonical vocabulary
# --------------------------------------------------------------------------- #
def test_cli_wires_json_and_text() -> None:
    json_proc = _run_cli("wires", "--json")
    assert json_proc.returncode == 0, json_proc.stderr + json_proc.stdout
    payload = json.loads(json_proc.stdout)

    assert payload["command"] == "wires"
    assert payload["passed"] is True
    assert payload["canonical_count"] >= 20
    assert payload["canonical_count"] == len(payload["vocabulary"])
    assert payload["vocabulary"] == canonical_wire_vocabulary()
    for canonical in REQUIRED_CANONICAL_WIRES:
        assert canonical in payload["vocabulary"]

    text_proc = _run_cli("wires")
    assert text_proc.returncode == 0, text_proc.stderr + text_proc.stdout
    text = text_proc.stdout
    assert "canonical wire vocabulary" in text
    for canonical in REQUIRED_CANONICAL_WIRES:
        assert canonical in text
    assert "dirty_tape_min_entropy" in text


# --------------------------------------------------------------------------- #
# 6. Pre-commit `--changed` blocks unchained staged evidence_*.json
# --------------------------------------------------------------------------- #
def test_check_changed_blocks_staged_unchained_evidence_and_allows_sealed_or_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cli as formalgen_cli

    lab_receipt = _load_lab_receipt()

    # Case A: FormalGen-backed dir (contains *.mechanism.json) with unchained evidence_*.json -> BLOCK
    fg_dir = tmp_path / "THOUGHT" / "LAB" / "theory_a"
    fg_dir.mkdir(parents=True)
    mech_path = _write_mechanism(fg_dir, "cat_cas_xor_tape")

    h0 = lab_receipt.sha256_bytes(b"pre")
    bad_rcpt = lab_receipt.build_receipt(
        layer="formula_evidence",
        operation="hand_rolled",
        pre_sha256=h0,
        post_sha256=h0,
        parent_receipt_hash="",
        metadata={"experiment": "E-bad"},
    )
    bad_rel = "THOUGHT/LAB/theory_a/evidence_bad.json"
    _write_json(tmp_path / bad_rel, {"receipt": bad_rcpt})

    monkeypatch.setattr(formalgen_cli, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(formalgen_cli, "staged_paths", lambda root: [bad_rel])
    code, payload = formalgen_cli.run_check([], changed=True, skip_corpus=True)
    assert code == 1
    assert payload["passed"] is False
    assert _has_code(payload["failures"], "FG-REC-003")
    assert _has_code(payload["failures"], "FG-REC-004")

    # Case B: Same dir with properly sealed evidence via certify_mechanism_with_evidence -> PASS
    sealed = certify_mechanism_with_evidence(mech_path, {"experiment": "E-ok"})
    ok_rel = "THOUGHT/LAB/theory_a/evidence_ok.json"
    _write_json(tmp_path / ok_rel, sealed)
    monkeypatch.setattr(formalgen_cli, "staged_paths", lambda root: [ok_rel])
    code_ok, payload_ok = formalgen_cli.run_check([], changed=True, skip_corpus=True)
    assert code_ok == 0, payload_ok
    assert payload_ok["passed"] is True

    # Case C: Scratch dir with NO *.mechanism.json -> skipped fast (zero friction)
    scratch_rel = "THOUGHT/LAB/scratch_dir/evidence_rough.json"
    (tmp_path / scratch_rel).parent.mkdir(parents=True)
    _write_json(tmp_path / scratch_rel, {"receipt": bad_rcpt})
    monkeypatch.setattr(formalgen_cli, "staged_paths", lambda root: [scratch_rel])
    code_skip, payload_skip = formalgen_cli.run_check([], changed=True, skip_corpus=True)
    assert code_skip == 0
    assert payload_skip.get("skipped") is True
