#!/usr/bin/env python3
"""run_wave64_breakthrough_suite.py - Master Verification Runner for Wave 64 (Ceilings 1, 2, 3A, 3B; 0% GPU).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave64_breakthrough_suite.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: End-to-end live verification of Wave 64A (Phase-Native Universal Radar vs Matched Real-MLP on 96 strictly unseen pools), Wave 64B (Empty-Bank Autonomous Instrument Synthesis & Cold Portable .holo v4 Headless Uplift on real unmodified repo directories), and Wave 64C (Live CKR v2 Obstruction Hunter on immutable core_wall2_harness.py) at 0% GPU
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical CKR v2 breakthrough suite outside Wall-2 formal crossing claims; zero crossing claimed, zero lean_proofs/

CONSTRUCTION INPUTS: read-only CatOS v4 zero-AVX plugins (plugin_holo_torus_v4.so, plugin_ckr_sched.so),
  FormalGenGateV41, EIGEN_HOLO CatalyticCoreV2 + NativeEigenCoreV2, unmodified repository source directories,
  and immutable C-Wall 2 moonshot oracle (core_wall2_harness.py + TREE_LEDGER.md).
VERIFICATION INPUTS: objdump zero-AVX/BMI audit, ASCII & literal audit, 96 unseen phase pools with paired McNemar,
  equal-budget (B=24) Recursive vs Cold-Flat vs Shuffled/Neutral synthesis on 4 real held-out codebases,
  portable .holo v4 disk-remounted Headless uplift, and 7 live Wall-2 candidates evaluated bit-for-bit fail-closed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[6]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# Guarantee 0% GPU strictly before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from ckr_v2_kernel import CkrV2Runtime  # noqa: E402
from wave64a_phase_native_radar import run_wave64a_phase_native_showdown  # noqa: E402
from wave64b_empty_bank_synthesis import run_wave64b_empty_bank_and_uplift  # noqa: E402
from wave64c_live_wall2_hunter import run_wave64c_live_wall2_hunter  # noqa: E402

BANNED_INSN_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)

WAVE64_FILES = (
    "wave64a_phase_native_radar.py",
    "wave64b_empty_bank_synthesis.py",
    "wave64c_live_wall2_hunter.py",
    "run_wave64_breakthrough_suite.py",
)


def count_banned_insns(so_path: Path) -> int:
    out = subprocess.check_output(["objdump", "-d", str(so_path)], text=True)
    banned = 0
    for ln in out.splitlines():
        if "\t" not in ln:
            continue
        parts = ln.split("\t")
        if len(parts) >= 3 and parts[2].strip():
            mnem = parts[2].strip().split()[0]
            if BANNED_INSN_RE.fullmatch(mnem):
                banned += 1
    return banned


def audit_wave64_sources() -> Dict[str, Any]:
    non_ascii = 0
    hardcoded_probs = 0
    for fname in WAVE64_FILES:
        raw = (THIS_DIR / fname).read_bytes()
        non_ascii += sum(1 for b in raw if b > 127)
        txt = raw.decode("utf-8", errors="ignore")
        hardcoded_probs += len(re.findall(r"p_(?:entails|contradicts|neutral)\s*=\s*\[", txt))
    return {
        "files_checked": list(WAVE64_FILES),
        "non_ascii_bytes": non_ascii,
        "hardcoded_prob_literals": hardcoded_probs,
        "clean": bool(non_ascii == 0 and hardcoded_probs == 0),
    }


def main() -> int:
    t0 = time.perf_counter()
    scratch = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "ckr_v2_wave64_run"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    rt_a = CkrV2Runtime(scratch / "wave64a_rt")
    try:
        # ---- G0: Substrate, Zero-AVX/BMI, Pure ASCII & Zero Hardcoded Probabilities ----
        banned_torus = count_banned_insns(rt_a.torus_plugin.so_path)
        banned_ckr = count_banned_insns(rt_a.ckr_plugin.so_path)
        src_audit = audit_wave64_sources()
        g0_pass = bool(banned_torus == 0 and banned_ckr == 0 and src_audit["clean"])
        print(
            f"[W64-G0] {'PASS' if g0_pass else 'FAIL'} | 0% GPU | banned(torus={banned_torus}, ckr={banned_ckr}) | "
            f"non_ascii={src_audit['non_ascii_bytes']} | hardcoded_probs={src_audit['hardcoded_prob_literals']}"
        )

        # ---- Wave 64A: Ceiling 2 (Phase-Native Universal Radar vs Matched Real-MLP) ----
        w64a = run_wave64a_phase_native_showdown(rt_a, seed=64101)
    finally:
        rt_a.close()

    r_a = w64a["results"]
    rad_a = r_a["phase_native_universal_radar"]
    mlp_a = r_a["matched_real_mlp_raw_phase"]
    rdg_a = r_a["linear_ridge_raw_phase"]
    cold_a = r_a["cold_untrained_radar"]
    mc_a = w64a["paired_mcnemar"]
    g64a_break_collapse = bool(
        rad_a["by_domain_top1"]["unseen_primes_1213_5003"] >= 0.70
        and rad_a["by_domain_top1"]["unseen_dihedral_32_126"] >= 0.70
        and rad_a["top1_hit_rate"] >= cold_a["top1_hit_rate"] + 0.30
        and w64a["feistel_restore"]["passed"]
        and w64a["poison_rollback_verified"]
    )
    g64a_beats_ridge = bool(
        rad_a["top1_hit_rate"] > rdg_a["top1_hit_rate"] and mc_a["radar_vs_ridge"]["exact_p"] < 0.05
    )
    g64a_beats_mlp = bool(
        rad_a["top1_hit_rate"] > mlp_a["top1_hit_rate"] and mc_a["radar_vs_real_mlp"]["exact_p"] < 0.05
    )
    print(
        f"[WAVE 64A] BreakCollapse={'PASS' if g64a_break_collapse else 'FAIL'} "
        f"BeatsRidge={g64a_beats_ridge} BeatsMLP={g64a_beats_mlp} | "
        f"Radar={rad_a['top1_hit_rate']:.4f} (primes={rad_a['by_domain_top1']['unseen_primes_1213_5003']:.4f}, "
        f"dih={rad_a['by_domain_top1']['unseen_dihedral_32_126']:.4f}) vs "
        f"RealMLP={mlp_a['top1_hit_rate']:.4f} (primes={mlp_a['by_domain_top1']['unseen_primes_1213_5003']:.4f}, "
        f"dih={mlp_a['by_domain_top1']['unseen_dihedral_32_126']:.4f}, p={mc_a['radar_vs_real_mlp']['exact_p']:.4g}), "
        f"Ridge={rdg_a['top1_hit_rate']:.4f} (p={mc_a['radar_vs_ridge']['exact_p']:.4g}), "
        f"Cold={cold_a['top1_hit_rate']:.4f} | params(radar={w64a['radar_params']}, mlp={w64a['real_mlp_params']}) | "
        f"Feistel={w64a['feistel_restore']['max_abs_err']} PoisonRollback={w64a['poison_rollback_verified']}"
    )

    # ---- Wave 64B: Ceiling 1 + 3A (Empty-Bank Autonomous Synthesis & Portable .holo Uplift) ----
    w64b = run_wave64b_empty_bank_and_uplift(scratch, seed=64201)
    rb = w64b["heldout_rates"]
    g64b_pass = bool(
        w64b["started_tenant5_empty"]
        and rb["recursive_persistent_synthesis"] >= 0.85
        and (rb["recursive_persistent_synthesis"] - rb["cold_flat_synthesis_same_B"]) >= 0.25
        and (rb["recursive_persistent_synthesis"] - rb["cold_flat_synthesis_B72_total"]) >= 0.15
        and (rb["recursive_persistent_synthesis"] - rb["shuffled_neutral_parent_synthesis"]) >= 0.25
        and (rb["recursive_persistent_synthesis"] - rb["valid_wrong_parent_control"]) >= 0.25
        and rb["portable_holo_uplifted_headless"] >= 0.85
        and (rb["portable_holo_uplifted_headless"] - rb["bare_headless_backend"]) >= 0.40
        and w64b["portable_t5_tamper_rejected"]
    )
    print(
        f"[WAVE 64B] {'PASS' if g64b_pass else 'FAIL'} | EmptyBank=True ({w64b['n_heldout_compound_episodes']} real-repo eps) | "
        f"RecursiveSynth={rb['recursive_persistent_synthesis']:.4f} vs ColdFlat(B24={rb['cold_flat_synthesis_same_B']:.4f}, "
        f"B72={rb['cold_flat_synthesis_B72_total']:.4f}) vs Shuf={rb['shuffled_neutral_parent_synthesis']:.4f}, "
        f"WrongValidParent={rb['valid_wrong_parent_control']:.4f} | "
        f"HeadlessUplift: Bare={rb['bare_headless_backend']:.4f} -> HoloUplifted={rb['portable_holo_uplifted_headless']:.4f} "
        f"({w64b['portable_t5_holo_bytes']} B, tamper_rej={w64b['portable_t5_tamper_rejected']})"
    )

    # ---- Wave 64C: Ceiling 3B (Live CKR v2 Obstruction Hunter on Immutable core_wall2_harness.py) ----
    w64c = run_wave64c_live_wall2_hunter(scratch)
    g64c_pass = bool(w64c["fail_closed_verified"])
    print(
        f"[WAVE 64C] {'PASS' if g64c_pass else 'FAIL'} | Wall2Status={w64c['wall2_branch_status']} | "
        f"LedgerGrounded={w64c['ledger_grounded']} ({w64c['ledger_holo_pages']} pages) | "
        f"ExactHarnessMatches={w64c['exact_harness_verdict_matches']}/{w64c['n_candidates_evaluated_live']} "
        f"({w64c['harness_verdict_breakdown']}) | SensitivityCtrl={w64c['synthetic_sensitivity_ctrl_fires_crossing']} | "
        f"FalseCrossings={w64c['false_crossings_claimed']}"
    )

    all_core_passed = bool(g0_pass and g64a_break_collapse and g64a_beats_ridge and g64b_pass and g64c_pass)
    out = {
        "suite": "ckr_v2_wave64_breakthrough_zero_gpu",
        "gpu_vram_used_bytes": 0,
        "all_core_passed": all_core_passed,
        "gates": {
            "W64_G0_substrate_zero_avx_ascii": g0_pass,
            "W64A_break_unseen_collapse_and_feistel_rollback": g64a_break_collapse,
            "W64A_beats_linear_ridge_p_lt_005": g64a_beats_ridge,
            "W64A_beats_matched_real_mlp_p_lt_005": g64a_beats_mlp,
            "W64B_empty_bank_recursive_synth_and_headless_uplift": g64b_pass,
            "W64C_live_wall2_hunter_fail_closed": g64c_pass,
        },
        "g0_audits": {
            "banned_avx_bmi_torus": banned_torus,
            "banned_avx_bmi_ckr": banned_ckr,
            "source_audit": src_audit,
        },
        "wave64a_phase_native_radar": w64a,
        "wave64b_empty_bank_synthesis": w64b,
        "wave64c_live_wall2_hunter": w64c,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
    res_path = THIS_DIR / "wave64_breakthrough_results.json"
    res_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[MASTER W64] all_core_passed={all_core_passed} | beats_mlp={g64a_beats_mlp} | wall={out['wall_seconds']}s | wrote {res_path.name}")
    return 0 if all_core_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
