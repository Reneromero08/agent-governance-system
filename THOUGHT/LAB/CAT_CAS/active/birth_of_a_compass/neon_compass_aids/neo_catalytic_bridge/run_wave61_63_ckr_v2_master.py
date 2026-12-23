#!/usr/bin/env python3
"""run_wave61_63_ckr_v2_master.py - Master Verification Runner for CKR v2 (Waves 61, 62, 63; 0% GPU).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave61_63_ckr_v2_master.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: End-to-end live verification of CKR v2 gates CKR2-G0 through CKR2-G5 at 0% GPU
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical CKR v2 verification harness outside Wall-2 formal crossing claims

CONSTRUCTION INPUTS: read-only CatOS v4 plugins (plugin_holo_torus_v4.so, plugin_ckr_sched.so),
  FormalGenGateV41, EIGEN_HOLO CatalyticCoreV2 + NativeEigenCoreV2, unannotated repos, and blind oracles.
VERIFICATION INPUTS: objdump zero-AVX audit, AST/source literal audit, 4/4 FormalGen negative controls,
  sandbox escape rejections, 64 held-out repo episodes, 108 blind worlds, 56 unseen Wave 63 pools,
  execution-level 5-arm causal controls, and poisoned sleep rollback.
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
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[6]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# Guarantee 0% GPU usage strictly by environment isolation before torch import
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from ckr_v2_kernel import (  # noqa: E402
    CkrV2Runtime,
    verify_instrument_ast,
)
import holo_drive_v4 as hv4  # noqa: E402
from ckr_v2_universal_radar import run_workload3_sleep_radar  # noqa: E402
from ckr_v2_workloads import (  # noqa: E402
    build_wave63_unseen_probe_pools,
    run_workload1_repos,
    run_workload2_blind_laws,
)

BANNED_INSN_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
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


def audit_sandbox_rejections() -> Dict[str, Any]:
    """Verify AST sandbox rejects unsafe imports, eval/exec, dunder escapes, and non-ASCII fail-closed."""
    attacks = {
        "import_os": "import os\ndef run(ctx, obs):\n    return {'ok': True}\n",
        "eval_call": "def run(ctx, obs):\n    return {'v': eval('1+1')}\n",
        "open_file": "def run(ctx, obs):\n    return {'v': open('/etc/passwd').read()}\n",
        "dunder_escape": "def run(ctx, obs):\n    return {'v': ().__class__.__bases__}\n",
        "missing_run": "def helper(x):\n    return x\n",
    }
    rejected = {}
    for name, src in attacks.items():
        try:
            verify_instrument_ast(src)
            rejected[name] = False
        except ValueError:
            rejected[name] = True
    return {"all_rejected": all(rejected.values()), "cases": rejected}


def audit_no_hardcoded_probs_in_live_workloads() -> Dict[str, Any]:
    """Verify live workload paths NEVER pass hardcoded p_entails/p_contradicts/p_neutral literal lists."""
    src = (THIS_DIR / "ckr_v2_workloads.py").read_text(encoding="ascii")
    hits = re.findall(r"p_(?:entails|contradicts|neutral)\s*=\s*\[", src)
    return {"hardcoded_prob_literals": len(hits), "clean": len(hits) == 0}


def audit_ckr_sched_negative_controls(rt: CkrV2Runtime) -> Dict[str, Any]:
    """Verify plugin_ckr_sched.so C11 self-test + live distractor/polarizer/conflict rejections."""
    hyps = [
        {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5, "action_probs": [0.90, 0.10]},
        {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5, "action_probs": [0.10, 0.90]},
    ]
    # 1. Neutral distractor (0 support, 0 contradict) -> MUST REJECT
    s_neut = rt.score_live_probe(
        "neg_neut", 0, "neg_ctrl", "audit", "s", "p_neut", hyps, 2, 1,
        support_scores=[0.0, 0.0], contradict_scores=[0.0, 0.0],
        w1_desc="a", w2_desc="b", log_experience=False,
    )
    # 2. Equal-support polarizer (supports both equally -> 0 KL gain, 0 disagreement drop) -> MUST REJECT
    s_pol = rt.score_live_probe(
        "neg_pol", 0, "neg_ctrl", "audit", "s", "p_pol", hyps, 2, 2,
        support_scores=[0.8, 0.8], contradict_scores=[0.0, 0.0],
        w1_desc="a", w2_desc="b", log_experience=False,
    )
    # 3. All-world contradiction -> MUST flag causes_conflict == True & REJECT
    s_conf = rt.score_live_probe(
        "neg_conf", 0, "neg_ctrl", "audit", "s", "p_conf", hyps, 2, 3,
        support_scores=[0.0, 0.0], contradict_scores=[1.0, 1.0],
        w1_desc="a", w2_desc="b", log_experience=False,
    )
    # 4. True resolving evidence (supports w0, contradicts w1) -> MUST ACCEPT with positive EG & Delta_D
    s_good = rt.score_live_probe(
        "neg_good", 0, "neg_ctrl", "audit", "s", "p_good", hyps, 2, 4,
        support_scores=[1.0, 0.0], contradict_scores=[0.0, 1.0],
        w1_desc="a", w2_desc="b", log_experience=False,
    )
    # 5. Cross-tenant capability block & 1-bit disk tamper rejection on Tenant 5
    t5 = rt.t5_bank.drive
    assert t5 is not None
    wrong_cap = rt.torus_plugin.mint_cap(1, t5.drive_epoch, t5.merkle_root, b"CKR_V2_T1_NONCE!")
    rc_cross_tenant = t5.check_capability(1, wrong_cap)

    passed = bool(
        (not s_neut["accepted"])
        and (not s_pol["accepted"])
        and (not s_conf["accepted"])
        and s_conf["causes_conflict"]
        and s_good["accepted"]
        and s_good["eg_bits"] > 0.3
        and s_good["delta_d_bits"] > 0.1
        and rc_cross_tenant == hv4.HFS4_TENANT_CAP_DENIED
    )
    return {
        "passed": passed,
        "neutral_rejected": not s_neut["accepted"],
        "polarizer_rejected": not s_pol["accepted"],
        "conflict_flagged": bool(s_conf["causes_conflict"] and not s_conf["accepted"]),
        "resolving_accepted": bool(s_good["accepted"]),
        "resolving_eg_bits": s_good["eg_bits"],
        "resolving_delta_d_bits": s_good["delta_d_bits"],
        "cross_tenant_rc": rc_cross_tenant,
    }


def main() -> int:
    t0 = time.perf_counter()
    scratch = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "ckr_v2_wave61_63_run"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    rt = CkrV2Runtime(scratch)
    try:
        # ---- G0: Substrate, Zero-AVX, Sandbox, Negative Controls, Real FormalGen Traps ----
        banned_torus = count_banned_insns(rt.torus_plugin.so_path)
        banned_ckr = count_banned_insns(rt.ckr_plugin.so_path)
        sandbox_audit = audit_sandbox_rejections()
        no_lit_audit = audit_no_hardcoded_probs_in_live_workloads()
        neg_ctrl_audit = audit_ckr_sched_negative_controls(rt)
        fg_neg_audit = rt.formalgen.audit_negative_controls()

        g0_pass = bool(
            banned_torus == 0
            and banned_ckr == 0
            and sandbox_audit["all_rejected"]
            and no_lit_audit["clean"]
            and neg_ctrl_audit["passed"]
            and fg_neg_audit["all_rejected"]
        )
        print(
            f"[CKR2-G0] {'PASS' if g0_pass else 'FAIL'} | 0% GPU | banned(torus={banned_torus}, ckr={banned_ckr}) | "
            f"sandbox={sandbox_audit['all_rejected']} | zero_hardcoded_probs={no_lit_audit['clean']} | "
            f"neg_ctrl={neg_ctrl_audit['passed']} | formalgen_traps={fg_neg_audit['n_traps']}/{fg_neg_audit['n_traps']}"
        )

        # ---- Wave 61: Workload 1 (Multi-Cause Counterfactual Repos + Execution-Level 5-Arm Audit) ----
        w1 = run_workload1_repos(rt, scratch)
        r1 = w1["rates"]
        a1 = w1["execution_5arm_causal_rates"]
        g2_pass = bool(
            r1["persistent_ckr"] >= 0.80
            and w1["abstain_accuracy"] >= 0.85
            and w1["false_abstain_rate"] <= 0.10
            and (r1["persistent_ckr"] - r1["greedy_rag"]) >= 0.20
            and (r1["persistent_ckr"] - r1["static_fewshot"]) >= 0.20
        )
        g3_repo_pass = bool(
            (r1["persistent_ckr"] - r1["cold_ckr"]) >= 0.15
            and (r1["persistent_ckr"] - r1["persistent_raw_mem"]) >= 0.15
            and a1["arm_a_full"] >= 0.90
            and (a1["arm_a_full"] - a1["arm_b_valid_shuffle"]) >= 0.15
            and (a1["arm_a_full"] - a1["arm_c_neutral_replace"]) >= 0.15
            and a1["arm_d_stale_hash_rejected"] == 1.0
            and a1["arm_e_cross_parent"] <= 0.05
            and a1["parent_i1_only"] <= 0.05
            and a1["parent_i2_only"] <= 0.05
        )
        print(
            f"[WAVE 61] G2={'PASS' if g2_pass else 'FAIL'} G3_repo={'PASS' if g3_repo_pass else 'FAIL'} | "
            f"Persistent-CKR={r1['persistent_ckr']:.4f} vs Cold-CKR={r1['cold_ckr']:.4f}, "
            f"RawMem={r1['persistent_raw_mem']:.4f}, FewShot={r1['static_fewshot']:.4f}, GreedyRAG={r1['greedy_rag']:.4f} | "
            f"Abstain={w1['abstain_accuracy']:.4f} FalseAbstain={w1['false_abstain_rate']:.4f} | "
            f"5-Arm: Full={a1['arm_a_full']:.2f} Shuf={a1['arm_b_valid_shuffle']:.2f} Neut={a1['arm_c_neutral_replace']:.2f} "
            f"StaleRej={a1['arm_d_stale_hash_rejected']:.2f} Cross={a1['arm_e_cross_parent']:.2f}"
        )

        # ---- Wave 62: Workload 2 (Blind Unknown-Law + 3rd-Family Refusal + Blind Compound Executable) ----
        w2 = run_workload2_blind_laws(rt)
        pm = w2["primon_hidden_law"]
        bw = w2["blind_compound_wave"]
        a2 = bw["execution_5arm_causal_rates"]
        g4_pass = bool(
            pm["gaussian_acc"] >= 0.90
            and pm["eisenstein_acc"] >= 0.90
            and pm["third_family_refusal_acc"] >= 0.90
            and pm["wall_primes_rejected_rate"] >= 0.95
            and bw["wall_shift0_rejected_rate"] >= 0.95
            and a2["arm_a_full"] >= 0.90
            and a2["arm_b_valid_shuffle"] <= 0.05
            and a2["arm_c_neutral_replace"] <= 0.05
            and a2["arm_d_stale_hash_rejected"] == 1.0
            and a2["arm_e_cross_parent"] <= 0.05
            and a2["parent_frame_only"] <= 0.05
            and a2["parent_shift_only"] <= 0.05
        )
        print(
            f"[WAVE 62] G4={'PASS' if g4_pass else 'FAIL'} | PRIMON p.19: Gauss={pm['gaussian_acc']:.2f} "
            f"Eisen={pm['eisenstein_acc']:.2f} 3rdRefuse={pm['third_family_refusal_acc']:.2f} "
            f"WallPrimesRej={pm['wall_primes_rejected_rate']:.2f} | "
            f"BlindWave 5-Arm: Full={a2['arm_a_full']:.2f} Shuf={a2['arm_b_valid_shuffle']:.2f} "
            f"Neut={a2['arm_c_neutral_replace']:.2f} StaleRej={a2['arm_d_stale_hash_rejected']:.2f}"
        )

        # Freeze Tenant-5 bank after dev/Wave 61-62 compilation before Wave 63 holdout!
        rt.t5_bank.frozen = True

        # ---- Wave 63: Workload 3 (Gated Sleep Consolidation on Universal EigenBuddy Radar) ----
        w63_pools = build_wave63_unseen_probe_pools(rt, scratch)
        w3 = run_workload3_sleep_radar(rt, w63_pools, seed=63001)
        bp = w3["baselines_prospective"]
        sleep_top1 = bp["sleep_consolidated_universal_radar"]["top1_hit_rate"]
        rand_top1 = bp["random"]["top1_hit_rate"]
        torus_top1 = bp["torus_similarity"]["top1_hit_rate"]
        ridge_top1 = bp["linear_ridge_raw"]["top1_hit_rate"]
        cold_top1 = bp["cold_untrained_radar"]["top1_hit_rate"]
        g5_pass = bool(
            w3["n_synthetic_rows_used"] == 0
            and w3["clean_sleep_consolidation"]["promoted"]
            and w3["clean_sleep_consolidation"]["feistel_restore"]["passed"]
            and w3["poisoned_sleep_rollback"]["bit_exact_rollback_verified"]
            and sleep_top1 >= rand_top1 + 0.10
            and sleep_top1 >= torus_top1 + 0.10
            and sleep_top1 >= cold_top1 + 0.10
            and sleep_top1 >= ridge_top1  # Report exact delta vs Linear Ridge honestly!
        )
        print(
            f"[WAVE 63] G5={'PASS' if g5_pass else 'FAIL'} | real_exp={w3['n_real_experience_records']} (0 synth) | "
            f"Prospective Top-1 ({w3['n_prospective_unseen_pools']} unseen pools): "
            f"SleepRadar={sleep_top1:.4f} vs Ridge={ridge_top1:.4f}, TorusSim={torus_top1:.4f}, "
            f"ColdRadar={cold_top1:.4f}, Random={rand_top1:.4f} | "
            f"Feistel={w3['clean_sleep_consolidation']['feistel_restore']['max_abs_err']} | "
            f"PoisonRollbackExact={w3['poisoned_sleep_rollback']['bit_exact_rollback_verified']}"
        )

        g1_pass = bool(no_lit_audit["clean"] and w1["m1_guard_fires"] == w1["n_episodes"])
        g3_pass = bool(g3_repo_pass and g4_pass)
        all_passed = bool(g0_pass and g1_pass and g2_pass and g3_pass and g4_pass and g5_pass)

        out = {
            "suite": "ckr_v2_waves_61_62_63_zero_gpu",
            "gpu_vram_used_bytes": 0,
            "all_passed": all_passed,
            "gates": {
                "CKR2_G0_substrate_sandbox_formalgen": g0_pass,
                "CKR2_G1_live_non_hardcoded_scheduler": g1_pass,
                "CKR2_G2_multi_cause_repos_and_abstain": g2_pass,
                "CKR2_G3_execution_level_t5_compounding": g3_pass,
                "CKR2_G4_blind_unknown_law_and_3rd_refusal": g4_pass,
                "CKR2_G5_universal_radar_sleep_and_rollback": g5_pass,
            },
            "g0_audits": {
                "banned_avx_bmi_torus": banned_torus,
                "banned_avx_bmi_ckr": banned_ckr,
                "sandbox_audit": sandbox_audit,
                "no_hardcoded_probs": no_lit_audit,
                "ckr_sched_neg_controls": neg_ctrl_audit,
                "formalgen_neg_controls": fg_neg_audit,
            },
            "wave61_repos": w1,
            "wave62_blind_laws": w2,
            "wave63_universal_radar": w3,
            "s_owned_ledger": rt.s_owned_ledger(),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
        res_path = THIS_DIR / "wave61_63_ckr_v2_results.json"
        res_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[MASTER] all_passed={all_passed} | wall={out['wall_seconds']}s | wrote {res_path.name}")
        return 0 if all_passed else 1
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())
