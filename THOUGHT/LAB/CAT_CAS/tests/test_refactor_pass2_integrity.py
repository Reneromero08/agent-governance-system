"""Regression tests for CAT_CAS Refactor Pass #2 integrity (_lib hardening + path wiring)."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

CC = Path(__file__).resolve().parent.parent
if str(CC) not in sys.path:
    sys.path.insert(0, str(CC))

from _lib.paths import cat_cas_root, find_exp, repo_root, resolve_path  # noqa: E402
from _lib import evidence_custody, holo_schema, no_smuggle_gate  # noqa: E402
from _lib.catalytic_engine import CatalyticMemoryLimitError, MemoryTracker, ScratchCatalyticTape  # noqa: E402
from _lib.catalytic_tape import BennettHistoryTape, CatalyticTape  # noqa: E402
from _lib.lean import audit_generator  # noqa: E402


def test_paths_prefix_matching_and_multihop():
    # Legacy 7_decoder path resolves to live canonical directory
    p1 = resolve_path("7_decoder/49_the_decoder", base=cat_cas_root())
    assert p1.exists() and p1.name == "b07_decoder_49"

    # Moved d07 >100 KB .tsv resolves to data/family10h_dumps/
    legacy_tsv = (
        cat_cas_root()
        / "dormant_gold/d07_pmu_carrier_tomography/official/family10h_carrier_tomography_v1"
        / "CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv"
    )
    resolved_tsv = resolve_path(legacy_tsv)
    assert resolved_tsv.is_file()
    assert "data/family10h_dumps/" in resolved_tsv.as_posix()

    # Substring trap must NOT rewrite unrelated path segments
    bogus = resolve_path("unrelated/prefix_7_decoder/49_the_decoder", base=cat_cas_root())
    assert not bogus.exists()
    assert "b07_decoder_49" not in bogus.as_posix()

    # Deterministic find_exp
    assert find_exp("01_") == find_exp("01_")


def test_d07_official_schedule_tsv_resolution():
    official_tsvs = [
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_carrier_tomography_v1/CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_carrier_tomography_v1_1_paired_dirty_probe/CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_relation_spatial_pair_readout_v1/RELATION_SPATIAL_PUBLIC_SCHEDULE.tsv",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_relation_spatial_pair_readout_v1_1_segmented/RELATION_SPATIAL_PUBLIC_SCHEDULE.tsv",
    ]
    for rel in official_tsvs:
        target = resolve_path(cat_cas_root() / rel)
        assert target.is_file(), f"Missing resolved official TSV for {rel}"


def test_wall_audit_experiments_have_no_legacy_paths():
    exp_dir = cat_cas_root() / "active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments"
    for py in sorted(exp_dir.glob("*.py")):
        src = py.read_text(encoding="utf-8", errors="replace")
        assert '"7_decoder/' not in src and "'7_decoder/" not in src, f"Legacy 7_decoder in {py.name}"
        assert "HERE.parents[2]" not in src and "HERE.parents[4]" not in src, f"Legacy HERE.parents in {py.name}"
        ast.parse(src, filename=str(py))


def test_holo_schema_hardening():
    obj = holo_schema.seal_holo_object({
        "schema_family": holo_schema.SCHEMA_FAMILY,
        "schema_version": holo_schema.SCHEMA_VERSION,
        "integrity_profile": holo_schema.INTEGRITY_PROFILE,
        "materialization_mode": "native_holo",
        "lifecycle_state": "restored",
        "geometry": {"coordinates": [1.0, -1.0]},
        "carrier": {"carrier_type": "software_orbit"},
        "evolution": {
            "operator_id": "step_v1",
            "path_history": [{"index": 0, "operator": "fwd", "pre_digest": "a", "post_digest": "b"}],
        },
        "projection": {"operator": "even"},
        "invariant_family": {"relations": ["r1"]},
        "restoration": {"restored": True},
    })
    assert holo_schema.validate_holo_object(obj) == []

    # Forged step_digest caught even if outer object_digest is resealed
    bad_step = json.loads(json.dumps(obj))
    bad_step["evolution"]["path_history"][0]["step_digest"] = "0000"
    bad_step["object_digest"] = holo_schema.compute_object_digest(bad_step)
    assert any("H5b:" in e for e in holo_schema.validate_holo_object(bad_step))

    # Non-finite float rejected
    bad_nan = json.loads(json.dumps(obj))
    bad_nan["geometry"]["coordinates"] = [float("nan")]
    assert any("H1b:" in e for e in holo_schema.validate_holo_object(bad_nan))

    # Non-dict restoration rejected even when lifecycle != restored
    bad_rest = json.loads(json.dumps(obj))
    bad_rest["lifecycle_state"] = "evolved"
    bad_rest["restoration"] = "yes"
    bad_rest["object_digest"] = holo_schema.compute_object_digest(bad_rest)
    assert any("H6:" in e for e in holo_schema.validate_holo_object(bad_rest))


def test_evidence_custody_hardening():
    with tempfile.TemporaryDirectory(prefix="cat_cas_test_custody_") as td:
        root = Path(td)
        (root / "a.bin").write_bytes(b"payload")
        m = evidence_custody.build_manifest(root, [("manifest", "a.bin")], require_quorum=False)
        assert evidence_custody.verify_manifest(root, m) == []

        # Runtime-only overlay rejected even when require_quorum=False
        m_ov = dict(m, runtime_only_overlay=True)
        assert any("E_RUNTIME_OVERLAY_REJECTED" in e for e in evidence_custody.verify_manifest(root, m_ov))

        # Duplicate path rejected
        m_dup = dict(m, files=[m["files"][0], m["files"][0]])
        assert any("E_DUPLICATE_PATH" in e for e in evidence_custody.verify_manifest(root, m_dup))


def test_catalytic_tape_uncompute_restores_pointers():
    tape = CatalyticTape(size_mb=1, seed=7)
    tape.record_operation(b"hello-catalytic")
    assert tape._offset > 0 and tape.bytes_written > 0
    tape.uncompute()
    assert tape._offset == 0 and tape.bytes_written == 0
    assert tape.verify() is True

    bt = BennettHistoryTape(size_mb=1, seed=11)
    bt.record_operation("hello-bennett")
    assert bt.next_offset > 0 and bt.bytes_written > 0
    bt.uncompute()
    assert bt.next_offset == 0 and bt.bytes_written == 0
    assert bt.verify() is True


def test_memory_tracker_enforces_combined_heap_and_stack():
    mt = MemoryTracker(limit_bytes=128)
    mt.allocate(112)
    mt.record_stack(1)  # 112 + 16 = 128 OK
    with pytest.raises(CatalyticMemoryLimitError):
        mt.record_stack(2)  # 112 + 32 = 144 > 128 MUST FAIL
    st = ScratchCatalyticTape(size_bytes=64)
    assert len(st.get_sha256()) == 64


def test_no_smuggle_gate_signed_auc_and_odd_parity():
    assert no_smuggle_gate.odd_parity_negative_control()["passed"] is True
    assert no_smuggle_gate._roc_auc_signed([0.0, 0.0, 1.0, 1.0], [1, 1, 0, 0]) == 0.0
    assert no_smuggle_gate._roc_auc_folded([0.0, 0.0, 1.0, 1.0], [1, 1, 0, 0]) == 1.0


def test_lean_module_graph_and_audit_generator():
    mat_src = (cat_cas_root() / "_lib/lean/Mat.lean").read_text(encoding="utf-8")
    assert "import Ring" in mat_src
    assert "import CatalyticNC.Ring" not in mat_src
    cat_lib_src = (cat_cas_root() / "_lib/lean/CatCasLib.lean").read_text(encoding="utf-8")
    for mod in ("import CommRing", "import Ring", "import Mat"):
        assert mod in cat_lib_src

    # Substring 'admit' inside valid identifier allowed; exact 'admit'/'sorry' rejected
    rendered = audit_generator.render("CatCasLib", ["CatCasLib.admissible_bound"])
    assert "#print axioms CatCasLib.admissible_bound" in rendered
    with pytest.raises(ValueError):
        audit_generator.render("CatCasLib", ["CatCasLib.admit"])
    with pytest.raises(ValueError):
        audit_generator.render("CatCasLib", ["CatCasLib.sorry"])
