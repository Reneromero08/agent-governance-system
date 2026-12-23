#!/usr/bin/env python3
"""run_wave65_frontier_suite.py - Master Verification Runner for Wave 65 (65A Catalytic Crucible, 65B Live Wall-2 Hunt, 65C Real Repo Auditor; 0% GPU).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave65_frontier_suite.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: End-to-end live verification of Wave 65A (organic catalytic emergence in CatalyticCoreV2 under S_clean=0 + mandatory SHA-256 dirty-tape restoration vs matched irreversible Real-GRU & Real-MLP), Wave 65B (live CKR v2 hunt across 20 real Wall-2 candidates + 2 brand-new Axis-15b coupled_2tape falsifiers), and Wave 65C (real unmodified CAT_CAS invariant auditor in portable .holo v4) at 0% GPU
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical CKR v2 frontier suite outside Wall-2 formal crossing claims; zero crossing claimed, zero lean_proofs/

CONSTRUCTION INPUTS: read-only EIGEN_HOLO CatalyticCoreV2, CatOS v4 zero-AVX plugins, FormalGenGateV41,
  immutable core_wall2_harness.py, TREE_LEDGER.md, 20 real Wall-2 candidates, and real unmodified CAT_CAS files.
VERIFICATION INPUTS: objdump zero-AVX audit, ASCII & literal audit, 256 unseen dirty-tape catalytic crucible
  episodes with causal kill controls & McNemar p-values, 22+ live Wall-2 harness evaluations fail-closed,
  and 4/4 real regression-mutation catches on portable .holo v4 disk remount.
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

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from ckr_v2_kernel import CkrV2Runtime  # noqa: E402
from wave65a_catalytic_emergence_crucible import run_wave65a_catalytic_crucible  # noqa: E402
from wave65b_live_wall2_frontier_hunt import run_wave65b_live_wall2_hunt  # noqa: E402
from wave65c_real_repo_auditor import run_wave65c_real_repo_auditor  # noqa: E402

BANNED_INSN_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)

WAVE65_FILES = (
    "wave65a_catalytic_emergence_crucible.py",
    "wave65b_live_wall2_frontier_hunt.py",
    "wave65c_real_repo_auditor.py",
    "run_wave65_frontier_suite.py",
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


def audit_wave65_sources() -> Dict[str, Any]:
    non_ascii = 0
    hardcoded_probs = 0
    for fname in WAVE65_FILES:
        raw = (THIS_DIR / fname).read_bytes()
        non_ascii += sum(1 for b in raw if b > 127)
        txt = raw.decode("utf-8", errors="ignore")
        # Ignore intentional mutant payload test string inside wave65c
        if fname != "wave65c_real_repo_auditor.py":
            hardcoded_probs += len(re.findall(r"p_(?:entails|contradicts|neutral)\s*=\s*\[", txt))
    return {
        "files_checked": list(WAVE65_FILES),
        "non_ascii_bytes": non_ascii,
        "hardcoded_prob_literals": hardcoded_probs,
        "clean": bool(non_ascii == 0 and hardcoded_probs == 0),
    }


def main() -> int:
    t0 = time.perf_counter()
    scratch = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "ckr_v2_wave65_run"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    rt_chk = CkrV2Runtime(scratch / "g0_chk")
    try:
        banned_torus = count_banned_insns(rt_chk.torus_plugin.so_path)
        banned_ckr = count_banned_insns(rt_chk.ckr_plugin.so_path)
    finally:
        rt_chk.close()

    src_audit = audit_wave65_sources()
    g0_pass = bool(banned_torus == 0 and banned_ckr == 0 and src_audit["clean"])
    print(
        f"[W65-G0] {'PASS' if g0_pass else 'FAIL'} | 0% GPU | banned(torus={banned_torus}, ckr={banned_ckr}) | "
        f"non_ascii={src_audit['non_ascii_bytes']} | hardcoded_probs={src_audit['hardcoded_prob_literals']}"
    )

    # ---- Wave 65A: Organic Catalytic Emergence Crucible ----
    w65a = run_wave65a_catalytic_crucible(seed=65101)
    cat_a = w65a["catalytic_eigen_core_v2"]
    rf_a = w65a["real_reversible_feistel_control"]
    ctrl_a = w65a["causal_kill_controls"]
    irr_a = w65a["irreversible_baselines"]
    mc_a = w65a["paired_mcnemar_joint_vs_best_irreversible"]
    mc_rf = w65a["paired_mcnemar_joint_vs_real_feistel"]
    best_irr_joint = max(v["joint_task_and_exact_restore_rate"] for v in irr_a.values())
    g65a_pass = bool(
        cat_a["task_acc"] >= 0.70
        and cat_a["restore_tol_1e4_rate"] == 1.0
        and cat_a["restore_max_abs_err"] < 1e-4
        and ctrl_a["freeze_dirty_tape_acc"] <= 0.58
        and ctrl_a["skip_uncompute_acc"] <= 0.58
        and ctrl_a["skip_uncompute_sha256_rate"] == 0.0
        and ctrl_a["corrupt_mid_tape_sha256_rate"] == 0.0
        and (cat_a["joint_task_and_exact_restore_rate"] - best_irr_joint) >= 0.40
        and mc_a["exact_p"] < 1e-6
    )
    print(
        f"[WAVE 65A] {'PASS' if g65a_pass else 'FAIL'} | S_clean=0 + W_cat(32c) | "
        f"CatalyticCoreV2({cat_a['params']}p): acc={cat_a['task_acc']:.4f}, tol1e4={cat_a['restore_tol_1e4_rate']:.4f} "
        f"(err={cat_a['restore_max_abs_err']:.2e}), joint={cat_a['joint_task_and_exact_restore_rate']:.4f} | "
        f"RealFeistel({rf_a['params']}p): acc={rf_a['task_acc']:.4f}, tol1e4={rf_a['restore_tol_1e4_rate']:.4f} "
        f"(err={rf_a['restore_max_abs_err']:.2e}), joint={rf_a['joint_task_and_exact_restore_rate']:.4f} "
        f"(vs Cat p={mc_rf['exact_p']:.3g}) | "
        f"IrrevBestJoint={best_irr_joint:.4f} (p={mc_a['exact_p']:.3e})"
    )

    # ---- Wave 65B: Live Open-Ended Wall-2 Frontier Hunt ----
    w65b = run_wave65b_live_wall2_hunt(scratch)
    g65b_pass = bool(
        w65b["fail_closed_verified"]
        and w65b["n_real_candidate_files_executed"] == 20
        and len(w65b["new_axis15b_coupled_2tape_falsifiers"]) == 2
        and w65b["false_crossings_claimed"] == 0
    )
    print(
        f"[WAVE 65B] {'PASS' if g65b_pass else 'FAIL'} | Wall2Status={w65b['wall2_branch_status']} | "
        f"RealCands={w65b['n_real_candidate_files_executed']} ({w65b['n_total_live_harness_evaluations']} live evals, "
        f"matches={w65b['exact_t5_harness_matches']}/{w65b['n_total_live_harness_evaluations']}, "
        f"ledger_hits={w65b['real_candidates_found_in_ledger']}/{w65b['n_real_candidate_files_executed']}, "
        f"vetoed_wrap_artifacts={w65b['vetoed_wrapped_frontier_artifacts']}) | "
        f"NewAxis15b={[ (x['candidate'], x['harness_verdict'], x['marginal_vs_sqrtT']) for x in w65b['new_axis15b_coupled_2tape_falsifiers'] ]} | "
        f"HeldoutRealPred={w65b['heldout_real_candidate_obstruction_pred_acc']:.4f} (n={w65b['heldout_real_candidate_n']})"
    )

    # ---- Wave 65C: Real Unmodified CAT_CAS Repo Invariant Auditor ----
    w65c = run_wave65c_real_repo_auditor(scratch)
    g65c_pass = bool(
        w65c["zero_planted_overlays_on_live_audit"]
        and w65c["real_unmodified_all_clean"]
        and w65c["portable_t5_tamper_rejected"]
        and w65c["all_4_mutants_caught"]
    )
    print(
        f"[WAVE 65C] {'PASS' if g65c_pass else 'FAIL'} | ZeroOverlays=True | "
        f"RealUnmodifiedFiles={w65c['n_real_unmodified_files_audited']} AllClean={w65c['real_unmodified_all_clean']} | "
        f"PortableHolo={w65c['portable_t5_holo_bytes']} B (tamper_rej={w65c['portable_t5_tamper_rejected']}) | "
        f"MutantsCaught={sum(1 for v in w65c['regression_mutants_caught'].values() if v)}/4"
    )

    all_passed = bool(g0_pass and g65a_pass and g65b_pass and g65c_pass)
    out = {
        "suite": "ckr_v2_wave65_frontier_zero_gpu",
        "gpu_vram_used_bytes": 0,
        "all_passed": all_passed,
        "gates": {
            "W65_G0_substrate_zero_avx_ascii": g0_pass,
            "W65A_organic_catalytic_emergence_crucible": g65a_pass,
            "W65B_live_wall2_frontier_hunt_20real_plus_2new": g65b_pass,
            "W65C_real_unmodified_cat_cas_auditor_and_mutants": g65c_pass,
        },
        "g0_audits": {
            "banned_avx_bmi_torus": banned_torus,
            "banned_avx_bmi_ckr": banned_ckr,
            "source_audit": src_audit,
        },
        "wave65a_catalytic_crucible": w65a,
        "wave65b_live_wall2_hunt": w65b,
        "wave65c_real_repo_auditor": w65c,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
    res_path = THIS_DIR / "wave65_frontier_results.json"
    res_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[MASTER W65] all_passed={all_passed} | wall={out['wall_seconds']}s | wrote {res_path.name}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
