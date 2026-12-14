"""Deterministic tests for the FormalGen declarative loader and CLI.

Run from ``THOUGHT/LAB``::

    PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_cli.py -v

Coverage:
  * exact ``mechanism_from_dict(mech.to_dict()) == mech`` round-trip for all 12
    Lab corpus mechanisms (record digest included);
  * canonical JSON for the declarative XOR tape example and fail-closed loading
    of invalid JSON, bad provenance, bad math types, malformed dimensions,
    non-finite bounds, unknown/duplicate keys and missing required fields;
  * ``cli.py check --json`` end to end (real Lean 4.35 kernel when installed),
    including discovery and certification of ``example_cat_cas_xor_tape_json``;
  * fail-closed negative control: ``cli.py check <bad.mechanism.json>`` exits 1;
  * ``cli.py graph --json`` and ``cli.py certify ... --json`` strict JSON output.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FORMALGEN_ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = FORMALGEN_ROOT.parent
if str(FORMALGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_ROOT))

from corpus.lab_mechanisms import (  # noqa: E402  (path bootstrap must come first)
    MECHANISM_IDS,
    build_lab_mechanism_corpus,
    get_mechanism_by_id,
)
from formalgen.lean_certifier import find_lean_binary  # noqa: E402
from formalgen.loader import (  # noqa: E402
    discover_mechanism_files,
    mechanism_from_dict,
    mechanism_from_json,
    mechanism_to_json,
)

CLI = FORMALGEN_ROOT / "cli.py"
EXAMPLE = FORMALGEN_ROOT / "corpus" / "examples" / "cat_cas_xor_tape.mechanism.json"
EXAMPLE_ID = "example_cat_cas_xor_tape_json"
CORPUS = build_lab_mechanism_corpus()
CORPUS_IDS = [mech.mechanism_id for mech in CORPUS]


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


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture()
def example_payload() -> dict:
    """Fresh (mutable) canonical payload of the declarative XOR tape example."""
    return mechanism_from_json(EXAMPLE).to_dict()


# --------------------------------------------------------------------------- #
# 1. Round-trip parity with the frozen corpus records
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mech", CORPUS, ids=CORPUS_IDS)
def test_loader_round_trips_every_corpus_mechanism(mech) -> None:
    reloaded = mechanism_from_dict(mech.to_dict())
    assert reloaded == mech
    assert reloaded.sha256() == mech.sha256()
    # Canonical JSON is a fixed point of to_dict -> dumps -> loads -> from_dict.
    text = mechanism_to_json(mech)
    assert json.loads(text) == mech.to_dict()
    assert mechanism_from_dict(json.loads(text)) == mech


def test_corpus_registry_is_still_the_twelve_lab_mechanisms() -> None:
    assert tuple(CORPUS_IDS) == MECHANISM_IDS
    assert len(CORPUS) == 12


# --------------------------------------------------------------------------- #
# 2. Declarative example file
# --------------------------------------------------------------------------- #
def test_example_file_is_canonical_json_and_round_trips() -> None:
    mech = mechanism_from_json(EXAMPLE)
    assert mech.mechanism_id == EXAMPLE_ID
    assert mech.mechanism_id != get_mechanism_by_id("cat_cas_xor_tape").mechanism_id
    # Only the mechanism_id differs from the Python corpus record.
    assert mechanism_to_json(mech) == EXAMPLE.read_text(encoding="utf-8")
    assert mechanism_from_dict(json.loads(EXAMPLE.read_text(encoding="utf-8"))) == mech
    assert mechanism_to_json(mech).startswith("{\n  \"commutativity_claims\"")


def test_example_is_discovered_under_the_lab_root() -> None:
    found = discover_mechanism_files(LAB_ROOT)
    assert EXAMPLE in found
    assert found == sorted(found, key=lambda item: item.relative_to(LAB_ROOT).as_posix())


# --------------------------------------------------------------------------- #
# 3. Fail-closed loader behaviour
# --------------------------------------------------------------------------- #
def test_loader_rejects_invalid_json(tmp_path: Path) -> None:
    bad = tmp_path / "broken.mechanism.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        mechanism_from_json(bad)
    assert "invalid JSON" in str(excinfo.value)


def test_loader_rejects_bad_provenance(tmp_path: Path, example_payload: dict) -> None:
    example_payload["morphisms"][0]["provenance"] = "rumour"
    bad = _write_json(tmp_path / "bad_provenance.mechanism.json", example_payload)
    with pytest.raises(ValueError, match="provenance"):
        mechanism_from_json(bad)


def test_loader_rejects_missing_required_field(tmp_path: Path, example_payload: dict) -> None:
    del example_payload["exit_object"]
    bad = _write_json(tmp_path / "missing_exit.mechanism.json", example_payload)
    with pytest.raises(ValueError, match="missing required field"):
        mechanism_from_json(bad)


def test_loader_rejects_bad_math_type(tmp_path: Path, example_payload: dict) -> None:
    example_payload["objects"][0]["fields"][0]["math_type"] = "tensor_field"
    bad = _write_json(tmp_path / "bad_math_type.mechanism.json", example_payload)
    with pytest.raises(ValueError, match="math_type"):
        mechanism_from_json(bad)


def test_loader_rejects_bad_dimension_dict(tmp_path: Path, example_payload: dict) -> None:
    example_payload["objects"][0]["fields"][0]["dim"] = {"length": 1, "domain_unit": "m"}
    bad = _write_json(tmp_path / "bad_dimension.mechanism.json", example_payload)
    with pytest.raises(ValueError, match="missing required field"):
        mechanism_from_json(bad)


def test_loader_rejects_non_finite_bounds(tmp_path: Path, example_payload: dict) -> None:
    example_payload["objects"][0]["fields"][0]["upper"] = float("inf")
    bad = tmp_path / "non_finite.mechanism.json"
    bad.write_text(json.dumps(example_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        mechanism_from_json(bad)


def test_loader_rejects_unknown_fields(tmp_path: Path, example_payload: dict) -> None:
    example_payload["surprise"] = "unexpected"
    bad = _write_json(tmp_path / "unknown_field.mechanism.json", example_payload)
    with pytest.raises(ValueError, match="unknown field"):
        mechanism_from_json(bad)


def test_loader_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    bad = tmp_path / "duplicate_keys.mechanism.json"
    bad.write_text('{"mechanism_id": "a", "mechanism_id": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        mechanism_from_json(bad)


def test_loader_rejects_mismatched_witness(tmp_path: Path, example_payload: dict) -> None:
    witness = example_payload["objects"][0]["witness"]
    witness["extra_wire"] = 0.0
    bad = _write_json(tmp_path / "bad_witness.mechanism.json", example_payload)
    with pytest.raises(ValueError, match="witness"):
        mechanism_from_json(bad)


def test_loader_failure_reports_the_offending_path(tmp_path: Path, example_payload: dict) -> None:
    del example_payload["title"]
    bad = _write_json(tmp_path / "no_title.mechanism.json", example_payload)
    with pytest.raises(ValueError) as excinfo:
        mechanism_from_json(bad)
    assert str(bad) in str(excinfo.value)


def test_discovery_prunes_archives_and_sorts_deterministically(tmp_path: Path) -> None:
    rel_paths = [
        "top.mechanism.json",
        "b/z.mechanism.json",
        "a/y.mechanism.json",
        "sub/dir/deep.mechanism.json",
        "archive/old.mechanism.json",
        "_archive/retired.mechanism.json",
        ".lake/cached.mechanism.json",
        "__pycache__/shadow.mechanism.json",
        "notes.json",
    ]
    for rel in rel_paths:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}", encoding="utf-8")

    found = discover_mechanism_files(tmp_path)
    assert [item.relative_to(tmp_path).as_posix() for item in found] == [
        "a/y.mechanism.json",
        "b/z.mechanism.json",
        "sub/dir/deep.mechanism.json",
        "top.mechanism.json",
    ]

    with pytest.raises(ValueError, match="not a directory"):
        discover_mechanism_files(tmp_path / "does-not-exist")


# --------------------------------------------------------------------------- #
# 4. CLI check --json (full corpus + discovery + custody chain)
# --------------------------------------------------------------------------- #
def test_cli_check_json_passes_and_certifies_the_example(tmp_path: Path) -> None:
    proc = _run_cli("check", "--json", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)

    assert payload["command"] == "check"
    assert payload["passed"] is True
    assert payload["failures"] == []
    assert payload["corpus"]["registered"] == 12
    assert payload["corpus"]["accepted"] == 12
    assert [row["mechanism_id"] for row in payload["corpus"]["mechanisms"]] == CORPUS_IDS

    discovered = {
        row["mechanism_id"]: row for row in payload["discovered"] if row.get("mechanism_id")
    }
    assert EXAMPLE_ID in discovered
    example_row = discovered[EXAMPLE_ID]
    assert example_row["accepted"] is True
    assert example_row["record_sha256"] == mechanism_from_json(EXAMPLE).sha256()
    assert len(example_row["receipt_hash"]) == 64
    assert example_row["receipt_errors"] == []
    assert payload["discovered_accepted"] == len(payload["discovered"])

    graph = payload["graph"]
    assert graph["mechanism_count"] >= 13
    assert EXAMPLE_ID in graph["mechanisms"]
    assert graph["benchmark"]["compositional_edge_count"] > 0
    assert "compositional_precision" not in graph["benchmark"]
    assert graph["benchmark"]["exact_rational_edge_count"] == graph["benchmark"]["compositional_edge_count"]
    assert graph["total_certified_chains"] == sum(graph["chains_by_length"].values())
    assert graph["chains_by_length"].get("2", 0) >= 6

    chain = payload["savant_chain"]
    assert chain["certified"] is True
    assert chain["chain"] == [
        "cat_cas_xor_tape",
        "holo_borrow_return",
        "cat_chat_bundle_attest",
    ]

    assert find_lean_binary() is not None
    assert payload["lean_binary"]
    assert all(row["lean_kernel_verified"] for row in payload["corpus"]["mechanisms"]), (
        payload["corpus"]["mechanisms"]
    )
    assert example_row["lean_kernel_verified"] is True
    assert example_row["lean_status"] == "lean_kernel_verified"
    assert chain["lean_status"] == "lean_kernel_verified"


def test_cli_check_single_good_file_exits_zero(tmp_path: Path) -> None:
    proc = _run_cli("check", "--json", str(EXAMPLE), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "paths"
    assert payload["passed"] is True
    assert [row["mechanism_id"] for row in payload["checked_files"]] == [EXAMPLE_ID]


def test_cli_check_rejects_a_bad_mechanism_file(tmp_path: Path, example_payload: dict) -> None:
    del example_payload["morphisms"]
    bad = _write_json(tmp_path / "bad.mechanism.json", example_payload)

    proc = _run_cli("check", "--json", str(bad), cwd=tmp_path)
    assert proc.returncode == 1, proc.stdout
    payload = json.loads(proc.stdout)
    assert payload["passed"] is False
    assert payload["failures"]
    assert payload["mode"] == "paths"
    row = payload["checked_files"][0]
    assert row["loaded"] is False
    assert row["accepted"] is False


# --------------------------------------------------------------------------- #
# 5. CLI graph + certify
# --------------------------------------------------------------------------- #
def test_cli_graph_json_reports_fig5_metrics_and_chains(tmp_path: Path) -> None:
    proc = _run_cli("graph", "--json", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)

    assert payload["command"] == "graph"
    assert payload["passed"] is True
    assert payload["mechanism_count"] >= 13
    assert EXAMPLE_ID in payload["mechanisms"]

    benchmark = payload["benchmark"]
    assert benchmark["total_directed_object_pairs"] >= 882
    assert benchmark["kg_edge_count"] > benchmark["typed_edge_count"] >= 0
    assert benchmark["typed_edge_count"] >= benchmark["compositional_edge_count"] > 0
    assert benchmark["compositional_pruning_fraction"] > 0.5
    assert "compositional_precision" not in benchmark
    assert benchmark["exact_rational_edge_count"] == benchmark["compositional_edge_count"]

    assert payload["total_certified_chains"] == sum(payload["chains_by_length"].values())
    assert payload["chains_by_length"].get("2", 0) >= 6
    assert payload["chains_by_length"].get("3", 0) >= 1
    for sample in payload["sample_chains"]:
        assert len(sample["certificate_sha256"]) == 64


def test_cli_certify_json_reports_lean_lock_record_and_receipt(tmp_path: Path) -> None:
    proc = _run_cli("certify", "cat_cas_xor_tape", "--json", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)

    assert payload["command"] == "certify"
    assert payload["passed"] is True
    assert payload["mechanism_id"] == "cat_cas_xor_tape"
    assert payload["record_sha256"] == get_mechanism_by_id("cat_cas_xor_tape").sha256()
    assert len(payload["lock_sha256"]) == 64
    assert payload["source_review"] == {"passed": True, "issues": []}

    receipt = payload["canonical_receipt"]
    assert receipt["schema"] == "thought.catalytic_receipt.v1"
    assert receipt["layer"] == "formula_evidence"
    assert receipt["metadata"]["mechanism_id"] == "cat_cas_xor_tape"
    assert receipt["receipt_hash"] == payload["receipt_hash"]

    if find_lean_binary() is not None:
        assert payload["lean_kernel_verified"] is True
        assert payload["lean"]["status"] == "lean_kernel_verified"


def test_cli_certify_accepts_a_mechanism_file_path(tmp_path: Path) -> None:
    proc = _run_cli("certify", str(EXAMPLE), "--json", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)
    assert payload["mechanism_id"] == EXAMPLE_ID
    assert payload["record_sha256"] == mechanism_from_json(EXAMPLE).sha256()
    assert payload["passed"] is True


def test_cli_certify_unknown_id_fails_closed(tmp_path: Path) -> None:
    proc = _run_cli("certify", "no_such_mechanism", "--json", cwd=tmp_path)
    assert proc.returncode == 1
    assert "ERROR" in proc.stderr
