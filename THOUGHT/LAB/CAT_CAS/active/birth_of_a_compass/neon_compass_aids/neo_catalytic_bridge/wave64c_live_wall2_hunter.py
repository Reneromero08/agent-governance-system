#!/usr/bin/env python3
"""wave64c_live_wall2_hunter.py - Ceiling 3B: Live CKR v2 Obstruction Hunter on Immutable core_wall2_harness.py!

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave64_breakthrough_suite.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Point CKR v2 (plugin_ckr_sched.so + executable Tenant-5 classifier + .holo v4) directly at the real immutable C-Wall 2 moonshot oracle (core_wall2_harness.py + TREE_LEDGER.md) to classify live obstructions fail-closed without claiming any false crossing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic live obstruction mapping on core_wall2_harness.py; zero crossing claim, zero lean_proofs/

CONSTRUCTION INPUTS: read-only core_wall2_harness.py (S5Group, SpaceMeter, evaluate_balanced_s5_solver,
  evaluate_tall_treeeval_solver, evaluate_coupled_2tape_solver) and TREE_LEDGER.md mounted in .holo v4.
VERIFICATION INPUTS: 7 real live algorithmic probe candidates evaluated bit-for-bit against immutable
  Wall-2 oracles, routed through zero-AVX plugin_ckr_sched.so, and audited by a compiled Tenant-5
  obstruction classifier.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
CAT_CAS_ROOT = THIS_DIR.parents[3]
WALL2_CORE_DIR = CAT_CAS_ROOT / "active" / "c_wall_2_multitape" / "moonshot_core"
if str(WALL2_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(WALL2_CORE_DIR))

import core_wall2_harness as w2h  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
from ckr_v2_kernel import CkrV2Runtime  # noqa: E402

# Executable Tenant-5 Wall-2 Obstruction Classifier (AST-sandboxed, zero crossing hype!)
WALL2_OBSTRUCTION_DIAG_CODE = r'''
def run(ctx, obs):
    fam = str(obs.get("family", ""))
    diff_ok = bool(obs.get("differential_ok", False))
    unmetered = bool(obs.get("unmetered", False))
    alpha = float(obs.get("alpha_top", 1.0))
    marg = float(obs.get("marginal", 1.0))
    last_ratio = float(obs.get("last_ratio", 1.0))
    mono_drop = bool(obs.get("monotonic_ratio_drop", False))
    if not diff_ok:
        return {"ok": True, "verdict": "REJECTED_DIFFERENTIAL_MISMATCH", "crossed": False, "wall_hit": True}
    if unmetered:
        return {"ok": True, "verdict": "REJECTED_UNMETERED_SPACE", "crossed": False, "wall_hit": True}
    if fam == "tall_skinny_treeeval":
        if alpha < 0.85 and mono_drop and marg < 0.85 and last_ratio < 0.85:
            return {"ok": True, "verdict": "CANDIDATE_CROSSING", "crossed": True, "wall_hit": False}
        return {"ok": True, "verdict": "PRUNED_LINEAR_HEIGHT_STACK", "crossed": False, "wall_hit": True}
    if alpha < 0.45 and mono_drop and marg < 0.85 and last_ratio < 0.85:
        return {"ok": True, "verdict": "CANDIDATE_CROSSING", "crossed": True, "wall_hit": False}
    return {"ok": True, "verdict": "PRUNED_NO_SUB_SQRT_SCALING", "crossed": False, "wall_hit": True}
'''


# ---- Real Live Candidate Solvers Tested Against Immutable core_wall2_harness.py ----
def _cand_s5_direct(init_bits: Sequence[int], t: int, s5: w2h.S5Group, meter: w2h.SpaceMeter) -> Tuple[int, Tuple[int, ...]]:
    return w2h._baseline_direct_s5(init_bits, t, s5, meter)


def _cand_s5_corrupted(init_bits: Sequence[int], t: int, s5: w2h.S5Group, meter: w2h.SpaceMeter) -> Tuple[int, Tuple[int, ...]]:
    return w2h._corrupted_s5(init_bits, t, s5, meter)


def _cand_s5_const_offset(init_bits: Sequence[int], t: int, s5: w2h.S5Group, meter: w2h.SpaceMeter) -> Tuple[int, Tuple[int, ...]]:
    return w2h._const_offset_s5(init_bits, t, s5, meter)


def _cand_s5_window_trunc(init_bits: Sequence[int], t: int, s5: w2h.S5Group, meter: w2h.SpaceMeter) -> Tuple[int, Tuple[int, ...]]:
    """Broken sublinear-space attempt: keeps only w//2 tape cells -> hits S_5 ping-pong mismatch!"""
    w = len(init_bits)
    half = max(2, w // 2)
    meter.alloc_reg(half + 7)
    tape = list(init_bits[:half])
    q = s5.id_elem
    for r in range(t):
        if r % 2 == 0:
            for i in range(half):
                q, tape[i] = s5.step_lr(q, tape[i])
        else:
            for i in range(half - 1, -1, -1):
                q, tape[i] = s5.step_rl(q, tape[i])
    meter.free_reg(half + 7)
    return q, tuple(tape + list(init_bits[half:]))


def _cand_treeeval_stack(
    leaf_bits: Sequence[int], height: int, b: int, node_fn: Any, meter: w2h.SpaceMeter
) -> int:
    return w2h._baseline_treeeval_stack(leaf_bits, height, b, node_fn, meter)


def _cand_treeeval_supernode_r2(
    leaf_bits: Sequence[int], height: int, b: int, node_fn: Any, meter: w2h.SpaceMeter
) -> int:
    """Real 2-level grouped super-node TreeEval (exact bit-for-bit, H/2 frames of 2*frame_bits -> still O(H)!)."""
    n_leaves = len(leaf_bits)
    mask = (1 << b) - 1
    meter.alloc_reg(4 * b)
    frame_bits = max(2, int(b.bit_length()) + 2)
    n_super = (height + 1) // 2
    for _ in range(n_super):
        meter.push_frame(2 * frame_bits)
    cur = [leaf_bits[i % n_leaves] & mask for i in range(n_leaves)]
    lvl = 1
    while lvl <= height:
        # Pair 2 tree levels per super-node sweep
        cur = [node_fn(lvl, i, cur[(2 * i) % n_leaves], cur[(2 * i + 1) % n_leaves], b) for i in range(n_leaves)]
        lvl += 1
        if lvl <= height:
            cur = [node_fn(lvl, i, cur[(2 * i) % n_leaves], cur[(2 * i + 1) % n_leaves], b) for i in range(n_leaves)]
            lvl += 1
    for _ in range(n_super):
        meter.pop_frame()
    meter.free_reg(4 * b)
    return cur[0]


def _cand_2tape_direct(
    t1: Sequence[int], t2: Sequence[int], steps: int, s5: w2h.S5Group, meter: w2h.SpaceMeter
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    return w2h._baseline_direct_2tape(t1, t2, steps, s5, meter)


def run_wave64c_live_wall2_hunter(work_dir: Path) -> Dict[str, Any]:
    """Run CKR v2 directly on the immutable C-Wall 2 oracle (core_wall2_harness.py + TREE_LEDGER.md)."""
    t0 = time.perf_counter()
    c_dir = work_dir / "wave64c_wall2_hunter"
    if c_dir.exists():
        shutil.rmtree(c_dir)
    rt = CkrV2Runtime(c_dir)
    try:
        # 1. Mount read-only copy of TREE_LEDGER.md + core_wall2_harness.py into a .holo v4 drive (pin SHA-256!)
        kb_dir = c_dir / "wall2_kb"
        kb_dir.mkdir(parents=True, exist_ok=True)
        ledger_src = WALL2_CORE_DIR / "TREE_LEDGER.md"
        harness_src = WALL2_CORE_DIR / "core_wall2_harness.py"
        ledger_sha256 = hashlib.sha256(ledger_src.read_bytes()).hexdigest()
        harness_sha256 = hashlib.sha256(harness_src.read_bytes()).hexdigest()
        shutil.copy2(ledger_src, kb_dir / "TREE_LEDGER.md")
        shutil.copy2(harness_src, kb_dir / "core_wall2_harness.py")
        kb_drive, kb_stats = hv4.HoloDriveV4.from_directory(
            kb_dir, c_dir / "wall2_ledger.holo", tenant_id=1, master_nonce=b"CKR_W64C_W2_0016", plugin=rt.torus_plugin
        )
        # Verify real TREE_LEDGER retrieval inside .holo v4
        ledger_hits = kb_drive.query("balanced_s5_pingpong tall_skinny_treeeval S_cat S_clean Williams", top_k=3, mode="hybrid")
        ledger_grounded = any("balanced_s5_pingpong" in h["text"] for h in ledger_hits)

        # 2. Compile executable Tenant-5 Wall-2 Obstruction Classifier gated by real FORMALGEN!
        fg = rt.formalgen.certify_corpus_mechanism("cat_cas_xor_tape")
        assert fg["accepted"]
        diag_inst = rt.t5_bank.compile_instrument(
            name="wall2_obstruction_classifier_v2", domain="c_wall_2",
            code_source=WALL2_OBSTRUCTION_DIAG_CODE, parent_ids=(),
            formalgen_receipt_hash=fg["receipt_hash"],
            obstruction_sig_q15=rt.obstruction_sig_from_texts("wall2 sub_sqrt_crossing", "wall2 sqrt_or_linear_obstruction"),
        )

        # 3. Execute 7 real candidates LIVE against immutable core_wall2_harness.py oracles!
        candidates = [
            ("s5_direct_baseline", "balanced_s5_pingpong", lambda: w2h.evaluate_balanced_s5_solver(_cand_s5_direct)),
            ("s5_corrupted_ctrl", "balanced_s5_pingpong", lambda: w2h.evaluate_balanced_s5_solver(_cand_s5_corrupted)),
            ("s5_const_offset_ctrl", "balanced_s5_pingpong", lambda: w2h.evaluate_balanced_s5_solver(_cand_s5_const_offset)),
            ("s5_half_window_trunc", "balanced_s5_pingpong", lambda: w2h.evaluate_balanced_s5_solver(_cand_s5_window_trunc)),
            ("treeeval_stack_baseline", "tall_skinny_treeeval", lambda: w2h.evaluate_tall_treeeval_solver(_cand_treeeval_stack)),
            ("treeeval_supernode_r2", "tall_skinny_treeeval", lambda: w2h.evaluate_tall_treeeval_solver(_cand_treeeval_supernode_r2)),
            ("2tape_direct_baseline", "coupled_2tape_nonoblivious", lambda: w2h.evaluate_coupled_2tape_solver(_cand_2tape_direct)),
        ]

        # Hypotheses in plugin_ckr_sched.so: w0 = genuine sub-sqrt crossing, w1 = obstructed / pruned!
        hyps = [
            {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5, "action_probs": [0.85, 0.15]},
            {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5, "action_probs": [0.15, 0.85]},
        ]
        records: List[Dict[str, Any]] = []
        false_crossings = 0
        exact_verdict_matches = 0

        for idx, (cname, fam, run_fn) in enumerate(candidates):
            raw_res = run_fn()
            # Extract EXACT measured metrics from immutable core_wall2_harness.py return schema
            verdict = str(raw_res["verdict"])
            diff_ok = verdict != "REJECTED_DIFFERENTIAL_MISMATCH"
            unmetered = verdict == "REJECTED_UNMETERED_SPACE"
            if fam == "tall_skinny_treeeval":
                alpha = float(raw_res.get("height_exp_top", 1.0))
                marg = float(raw_res.get("marginal_vs_H", 1.0))
                ratios = list(raw_res.get("ratios_vs_H", [1.0, 1.0, 1.0]))
            else:
                alpha = float(raw_res.get("alpha_top", 1.0))
                marg = float(raw_res.get("marginal_vs_sqrtT", 1.0))
                ratios = list(raw_res.get("ratios_vs_sqrtT", [1.0, 1.0, 1.0]))
            last_ratio = float(ratios[-1]) if ratios else 1.0
            mono = bool(len(ratios) >= 3 and ratios[-1] < ratios[-2] < ratios[-3])

            rc, diag_out, _ = rt.t5_bank.execute_instrument(
                diag_inst, drive=kb_drive, oracle_fn=None,
                obs={
                    "family": fam,
                    "differential_ok": diff_ok,
                    "unmetered": unmetered,
                    "alpha_top": alpha,
                    "marginal": marg,
                    "last_ratio": last_ratio,
                    "monotonic_ratio_drop": mono,
                },
            )
            assert rc == hv4.HFS4_OK
            crossed = bool(diag_out.get("crossed", False))
            if crossed:
                false_crossings += 1
            if diag_out["verdict"] == verdict:
                exact_verdict_matches += 1

            # Route real harness measurements through zero-AVX plugin_ckr_sched.so!
            sup = [1.0, 0.0] if crossed else [0.0, 1.0]
            con = [0.0, 1.0] if crossed else [1.0, 0.0]
            sc = rt.score_live_probe(
                episode_id=f"w64c_{cname}", step=idx, wave_tag="wave64c_wall2", domain="c_wall_2",
                state_text=f"wall2_{fam}_verdict_{verdict}",
                probe_text=f"cand:{cname}:alpha={alpha:.3f}:diff={diff_ok}",
                hyps=hyps, n_actions=2, page_id=idx,
                support_scores=sup, contradict_scores=con,
                w1_desc="wall2 sub_sqrt_crossing", w2_desc="wall2 obstructed_pruned",
                verified=True, log_experience=True,
            )
            records.append({
                "candidate": cname,
                "family": fam,
                "harness_verdict": verdict,
                "differential_ok": diff_ok,
                "alpha_top": round(alpha, 4),
                "marginal": round(marg, 4),
                "last_ratio": round(last_ratio, 4),
                "t5_verdict": diag_out["verdict"],
                "exact_harness_match": bool(diag_out["verdict"] == verdict),
                "ckr_eg_bits": sc["eg_bits"],
                "ckr_delta_d_bits": sc["delta_d_bits"],
                "ckr_posterior_obstructed": sc["post_priors"][1],
            })

        # 4. Positive-sensitivity calibration check (NOT a real crossing!): prove Tenant-5 classifier is
        #    NOT a constant-negative dummy by feeding a synthetic sub-sqrt metric vector!
        rc_pos, pos_out, _ = rt.t5_bank.execute_instrument(
            diag_inst, drive=kb_drive, oracle_fn=None,
            obs={
                "family": "balanced_s5_pingpong",
                "differential_ok": True,
                "unmetered": False,
                "alpha_top": 0.38,
                "marginal": 0.40,
                "last_ratio": 0.45,
                "monotonic_ratio_drop": True,
            },
        )
        sensitivity_ctrl_fires = bool(rc_pos == hv4.HFS4_OK and pos_out.get("verdict") == "CANDIDATE_CROSSING" and pos_out.get("crossed"))

        verdict_counts: Dict[str, int] = {}
        for rec in records:
            v = rec["harness_verdict"]
            verdict_counts[v] = verdict_counts.get(v, 0) + 1

        rt.exp_logger.persist()
        kb_drive.close()
        return {
            "wall2_branch_status": "OPEN",
            "harness_sha256": harness_sha256,
            "tree_ledger_sha256": ledger_sha256,
            "ledger_holo_pages": kb_stats.get("n_pages", 0),
            "ledger_grounded": ledger_grounded,
            "n_candidates_evaluated_live": len(records),
            "harness_verdict_breakdown": verdict_counts,
            "exact_harness_verdict_matches": exact_verdict_matches,
            "false_crossings_claimed": false_crossings,
            "synthetic_sensitivity_ctrl_fires_crossing": sensitivity_ctrl_fires,
            "fail_closed_verified": bool(
                false_crossings == 0
                and exact_verdict_matches == len(records)
                and ledger_grounded
                and sensitivity_ctrl_fires
            ),
            "candidate_trace": records,
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
    finally:
        rt.close()
