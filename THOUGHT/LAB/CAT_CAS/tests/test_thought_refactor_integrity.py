"""Regression tests for the All-THOUGHT 5-door restructure & DEPRECATED absorption."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

CC = Path(__file__).resolve().parent.parent
LAB = CC.parent


def test_pinned_contracts_guard_passes():
    res = subprocess.run(
        [sys.executable, str(LAB / "_refactor/check_pinned_contracts.py")],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_five_door_layout_and_absorbed_homes():
    required_dirs = [
        "CAT_CAS",
        "ORACLE",
        "FORMULA/active/v2_3",
        "FORMULA/baselines/v4",
        "FORMULA/baselines/v1/verification",
        "FORMULA/baselines/compression_phase5",
        "FORMULA/baselines/ml_program",
        "FORMULA/archive/v0",
        "FORMULA/archive/v3",
        "FORMULA/data",
        "FORMULA/_lib/spc/canon_symbol",
        "EIGEN_HOLO/eigen_buddy/alignment",
        "EIGEN_HOLO/eigen_buddy/_lib/alignment",
        "EIGEN_HOLO/eigen_buddy/vector_communication",
        "EIGEN_HOLO/eigen_buddy/docs/vector_elo",
        "EIGEN_HOLO/holo/weights",
        "EIGEN_HOLO/holo/compression/image",
        "EIGEN_HOLO/holo/compression/llm_spectral",
        "AGENTS/commonsense/evidence/lil_q",
        "AGENTS/feral_resident",
        "AGENTS/cat_chat",
        "AGENTS/turbo_swarm/_archive/orchestrator_variants",
        "AGENTS/model_tests/data/nemotron_outputs",
        "AGENTS/market_bot/compass_agi",
        "_lib/qgt_lib",
        "_schemas",
        "_archive/mcp_experimental",
        "_archive/system_evolution",
    ]
    for rel in required_dirs:
        assert (LAB / rel).is_dir(), f"Missing expected directory: THOUGHT/LAB/{rel}"


def test_eleven_project_cards_present_and_valid():
    expected_cards = [
        "CAT_CAS",
        "ORACLE",
        "FORMULA",
        "EIGEN_HOLO/eigen_buddy",
        "EIGEN_HOLO/holo",
        "AGENTS/commonsense",
        "AGENTS/feral_resident",
        "AGENTS/cat_chat",
        "AGENTS/turbo_swarm",
        "AGENTS/model_tests",
        "AGENTS/market_bot",
    ]
    for rel in expected_cards:
        cp = LAB / rel / "PROJECT_CARD.json"
        assert cp.is_file(), f"Missing PROJECT_CARD.json at {rel}"
        data = json.loads(cp.read_text(encoding="utf-8"))
        for key in ("id", "pillar", "status", "front_door", "one_line_purpose"):
            assert key in data and data[key], f"Card {rel} missing {key}"


def test_cross_lab_shared_lib_self_tests():
    for mod in ("env_paths.py", "receipt.py", "formula.py", "spectral.py", "stats.py"):
        res = subprocess.run(
            [sys.executable, str(LAB / "_lib" / mod), "--self-test"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{mod} failed: {res.stdout} {res.stderr}"


def test_formula_crosswalks_and_absorption_ledger():
    q_cross = json.loads((LAB / "FORMULA/Q_CROSSWALK.json").read_text(encoding="utf-8"))
    est_cross = json.loads((LAB / "FORMULA/ESTIMATOR_CROSSWALK.json").read_text(encoding="utf-8"))
    assert q_cross, "Q_CROSSWALK.json is empty"
    assert est_cross, "ESTIMATOR_CROSSWALK.json is empty"
    assert (LAB / "FORMULA/FORMULA_MAP.md").is_file()
    assert (LAB / "FORMULA/data/INDEX.md").is_file()

    ledger = json.loads((LAB / "_refactor/ABSORPTION_LEDGER.json").read_text(encoding="utf-8"))
    b0b = [b for b in ledger.get("batches", []) if b.get("id") == "0B"]
    assert len(b0b) == 1 and b0b[0]["total_files_verified"] == 1545
