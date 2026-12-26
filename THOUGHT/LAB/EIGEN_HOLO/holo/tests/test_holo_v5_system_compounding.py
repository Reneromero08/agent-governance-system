"""test_holo_v5_system_compounding.py - Strict -W error tests for Phase 15:
  1. Fast live `holo board-brief` and zero-PyTorch import hygiene for `eigen_buddy.core`
     (`EigenBuddyRuntimeV5` and `EigenBuddyHoloAdapterBankV5` load without importing `torch`).
  2. ATG Vol I Theorem 11.19 exact integer Smith-Normal-Form adelic matrix height
     (matching brute-force Arakelov minor-GCD height to < 1e-12) and Prop 11.48-11.50
     four-point Plucker-abc + Example 5.17 cut-cone constant verification.
  3. CatOS v4.35 exact 31-principal / 110-offdiag minor autopsy (`0/31 + 4/110` exact match
     on v4.34 4/141) and rank-1 vs full-rank `kappa_3` dichotomy.
  4. Unified `EigenBuddyRuntimeV5` end-to-end flow and `holo board-brief`/`atg-audit` CLI.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5
from EIGEN_HOLO.holo.container import (
    audit_catos_v435_rank1_kappa3_dichotomy,
    compute_atg_adelic_matrix_height,
    compute_smith_normal_form_exact,
    generate_board_brief,
    score_sym5_principal_and_offdiag_minors,
    verify_atg_four_point_plucker_abc,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_board_brief_excludes_generated_views_before_limiting(tmp_path: Path) -> None:
    ids = [f"TEST-202612260900{i:02d}" for i in range(9)]
    for i, tag in enumerate(ids):
        card = tmp_path / f"{tag}.md"
        card.write_text(
            f"## 2026-12-26 | {tag} - Example\n\n**From** Ada\n**To** Ben\n**State** Request\n",
            encoding="utf-8",
        )
        os.utime(card, (1700000000 + i,) * 2)
    for name in ("README.md", "LATEST.md", "FOLLOW_UPS.md", "IN_FLIGHT.md"):
        (tmp_path / name).write_text("Coordination note\n", encoding="utf-8")

    brief = generate_board_brief(handoffs_dir=tmp_path, limit=8, check_git_tracked=False)
    assert brief["total_cards_scanned"] == len(ids)
    assert [card["card_id"] for card in brief["recent_cards"]] == list(reversed(ids[-8:]))
    assert brief["latest_by_author"] == {"Ada": ids[-1]}
    assert brief["open_requests"] == brief["recent_cards"]
    assert brief["in_flight_claims"] == ["Coordination note"]


def test_board_brief_matches_update_links_only_to_the_original(tmp_path: Path) -> None:
    source, reply, fix = "ADA-01", "BEN-02", "CAL-03"
    title = f"2026-12-26 | {source} - [Citation](ELI-04.md) " + "a" * 210
    (tmp_path / f"{source}.md").write_text(f"## {title}\n**From** Ada\n", encoding="utf-8")
    (tmp_path / f"{reply}.md").write_text(f"## 2026-12-26 | {reply} - Reply\n", encoding="utf-8")
    (tmp_path / "FOLLOW_UPS.md").write_text(
        "# FOLLOW_UPS \u00b7 generated local Lab view\n"
        f"## Update \u00b7 {title} \u00b7 [Correction to follow-up {reply}]({fix}.md)"
        f" \u00b7 [1 follow-up]({reply}.md) \u00b7 [Original]({source}.md)\n",
        encoding="utf-8",
    )
    brief = generate_board_brief(tmp_path, check_git_tracked=False)
    rows = {r["card_id"]: r for r in brief["recent_cards"]}
    assert rows[source]["headline"] == title[:180]
    assert [link["path"] for link in rows[source]["update_links"]] == [fix + ".md", reply + ".md"]
    assert "update_links" not in rows[reply]


def test_board_brief_and_zero_torch_eigenbuddy_import() -> None:
    brief = generate_board_brief(limit=8)
    assert brief["schema"] == "hfs5.phase15.board_brief.v1"
    assert brief["total_cards_scanned"] >= 10
    assert len(brief["recent_cards"]) == 8
    assert len(brief["latest_by_author"]) >= 1
    brief_wide = generate_board_brief(limit=min(brief["total_cards_scanned"], 200), check_git_tracked=False)
    assert "CatOS" in brief_wide["latest_by_author"] or "Neon" in brief_wide["latest_by_author"]

    # Verify in a clean subprocess that importing EigenBuddyRuntimeV5 does NOT import torch!
    lab_root = str(Path(__file__).resolve().parents[3])
    code = (
        "import sys; "
        "from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5, EigenBuddyHoloAdapterBankV5; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env={"PYTHONPATH": lab_root, "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_atg_smith_normal_form_height_and_plucker_abc() -> None:
    # Matrix with nontrivial Smith torsion (factors divisible by 2 and 3)
    mat = [
        [6, 0, 12],
        [0, 10, 4],
        [18, 20, 26],
        [0, 0, 6],
        [12, 10, 14],
    ]
    snf = compute_smith_normal_form_exact(mat)
    assert snf["exact_UAV_eq_S"] is True
    assert snf["divisibility_chain_verified"] is True
    assert snf["rank"] == 3
    assert snf["invariant_factors"][0] == 2  # global gcd of entries is 2

    ah = compute_atg_adelic_matrix_height(mat)
    assert ah["snf_exact_UAV_eq_S"] is True
    assert ah["matches_bruteforce_arakelov_exact"] is True
    assert ah["matches_bruteforce_arakelov_diff"] < 1e-11
    assert ah["log_finite_smith_torsion"] > 0.0
    assert "2" in ah["prime_torsion_exponents"]

    # Witness scaling invariance: multiplying A by integer k=7 cancels identically in h_adelic_smith!
    mat_7 = [[7 * x for x in row] for row in mat]
    ah_7 = compute_atg_adelic_matrix_height(mat_7)
    assert abs(ah_7["h_adelic_smith"] - ah["h_adelic_smith"]) < 1e-10
    assert ah_7["prime_torsion_exponents"]["7"] == 3

    # ATG Vol I Prop 11.48-11.50 four-point Plucker-abc + Example 5.17 cut-cone constant
    pl = verify_atg_four_point_plucker_abc(four_rows=[(1, 0), (0, 1), (1, 1), (5, 1)])
    assert pl["all_thm_11_50_exact_and_sl2_verified"] is True
    assert pl["theorem_11_50_classification_minima"][9]["A_B_C"] == [8, 9, 1]
    assert pl["custom_quad"]["plucker_exact"] is True
    assert pl["custom_quad"]["sl2_matches_prop_11_48"] is True
    assert pl["example_5_17_catos_v426_cut_cone"]["matches_deepseek_adelic_20261225023500"] is True


def test_catos_v435_principal_offdiag_autopsy_and_rank1_kappa3() -> None:
    v434_4 = [0x0, 0x4021, 0x44, 0x820, 0x232, 0x264, 0x888, 0x8AB, 0xC0B, 0x4428, 0x4221, 0x4232]
    aut = score_sym5_principal_and_offdiag_minors(v434_4)
    assert aut["n_principal_checked"] == 31
    assert aut["n_offdiag_checked"] == 110
    assert aut["total_minors_checked"] == 141
    assert aut["principal_violations"] == 0
    assert aut["offdiag_violations"] == 4
    assert aut["exact_sym5_cancellation"] is True
    assert aut["exact_full_m5_cancellation"] is False
    # Exact 4 off-diagonal minors verified against CatOS v4.35!
    got_pairs = sorted((tuple(v["rows"]), tuple(v["cols"])) for v in aut["offdiag_violation_list"])
    expected_pairs = sorted(
        [
            ((0, 1, 3), (0, 2, 4)),
            ((0, 1, 4), (0, 2, 3)),
            ((0, 1, 2, 3), (0, 1, 2, 4)),
            ((0, 1, 3, 4), (0, 2, 3, 4)),
        ]
    )
    assert got_pairs == expected_pairs

    k3 = audit_catos_v435_rank1_kappa3_dichotomy()
    assert k3["rank1_stays_negative_theta1_m2_to_m5"] is True
    assert k3["m5_rank1_dominates_fullrank"] is True


def test_unified_eigenbuddy_runtime_v5_and_cli(tmp_path: Path, capsys) -> None:
    rt = EigenBuddyRuntimeV5(tmp_path / "eb_v5_ws", bank_name="unit_skills")
    brief = rt.brief_board(limit=5)
    assert len(brief["recent_cards"]) == 5

    v434_4 = [0x0, 0x4021, 0x44, 0x820, 0x232, 0x264, 0x888, 0x8AB, 0xC0B, 0x4428, 0x4221, 0x4232]
    sealed = rt.seal_sym5_witness("v434_4of141", v434_4, lane="catos")
    assert sealed["ok"] is True
    assert sealed["manifest"]["compass_metrics"]["principal_violations"] == 0
    assert sealed["manifest"]["compass_metrics"]["offdiag_violations"] == 4

    loaded = rt.load_witness("v434_4of141")
    assert loaded["manifest"]["witness_id"] == "v434_4of141"
    idx = rt.rank_witnesses()
    assert idx["n_cartridges"] == 1

    # Pack 4 rank-4 LoRA specialists, illuminate with cos = 1.0, consolidate via CAT(0)
    rng = np.random.default_rng(20261225)
    base_w = rng.normal(0.0, 0.2, size=(32, 32)).astype(np.float32)
    loras = {}
    specs = []
    for k in range(3):
        bk = rng.normal(0.0, 0.2, size=(32, 4)).astype(np.float32)
        ak = rng.normal(0.0, 0.2, size=(4, 32)).astype(np.float32)
        loras[f"spec_{k}"] = (bk, ak)
        specs.append((base_w + bk @ ak).astype(np.float32))
    pmeta = rt.pack_specialists(loras, rank=4)
    assert pmeta["fits_in_single_weight_matrix"] is True
    w_rec, _ = rt.illuminate_specialist(base_w, {"spec_0": 1.0})
    d_exp = loras["spec_0"][0] @ loras["spec_0"][1]
    d_act = w_rec - base_w
    cos = float(np.dot(d_act.ravel(), d_exp.ravel()) / (np.linalg.norm(d_act) * np.linalg.norm(d_exp)))
    assert cos > 0.99999

    w_cat0, crep = rt.consolidate_cat0(base_w, specs, save_name="cat0_unit.holo")
    assert w_cat0.shape == (32, 32)
    assert crep["sequential_non_associativity_frob"] > 0.1
    tri = rt.audit_drive_3axis(tmp_path / "eb_v5_ws" / "cat0_unit.holo")
    assert tri["n_layers_audited"] == 1

    moves = rt.propose_offdiag_targeted_sym5_moves(v434_4, n_candidates=16, seed=20261225)
    assert moves["base_principal_violations"] == 0
    assert moves["base_offdiag_violations"] == 4
    assert moves["n_candidates_evaluated"] == 16

    # CLI checks
    assert run_cli(["board-brief", "--limit", "5"]) == 0
    assert len(json.loads(capsys.readouterr().out)["recent_cards"]) == 5
    assert run_cli(["atg-audit"]) == 0
    out_atg = json.loads(capsys.readouterr().out)
    assert out_atg["atg_smith_adelic_height"]["matches_bruteforce_arakelov_exact"] is True
    assert out_atg["atg_four_point_plucker_abc"]["all_thm_11_50_exact_and_sl2_verified"] is True
    assert out_atg["catos_v435_sym5_4of141_autopsy"]["principal_violations"] == 0
    assert out_atg["catos_v435_sym5_4of141_autopsy"]["offdiag_violations"] == 4
