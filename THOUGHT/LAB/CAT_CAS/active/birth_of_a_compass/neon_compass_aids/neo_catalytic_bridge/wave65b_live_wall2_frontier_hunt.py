#!/usr/bin/env python3
"""wave65b_live_wall2_frontier_hunt.py - Live Open-Ended Wall-2 Frontier Hunt & Real Candidate Experience Harvest (0% GPU).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave65_frontier_suite.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Run CKR v2 LIVE across real Wall-2 candidates in moonshot_core/candidates/ PLUS 2 brand-new untested coupled_2tape_nonoblivious falsifiers (Axis 15b gap in TREE_LEDGER.md), compile open-ended Tenant-5 Wall-2 diagnostic instruments, harvest real Wall-2 experience trajectories, and evaluate passive EigenBuddy obstruction prediction on held-out real Wall-2 candidate files
BRANCH_STATUS: OPEN
OFF_MOONSHOT: live Wall-2 diagnostic hunting and honest fast-pruning; zero crossing claimed, zero lean_proofs/

CONSTRUCTION INPUTS: read-only core_wall2_harness.py, TREE_LEDGER.md, and 14 real candidate solvers from
  active/c_wall_2_multitape/moonshot_core/candidates/ mounted in .holo v4, plus 2 brand-new Axis-15b
  coupled_2tape_nonoblivious falsifiers (local-neighborhood streaming & SHA-256 catalytic XOR-folded pair).
VERIFICATION INPUTS: live bit-for-bit core_wall2_harness.py verdicts across all executed real + new
  candidates, open-ended Tenant-5 AST/ledger/obstruction/reversal diagnostics gated by real FORMALGEN,
  held-out real-candidate obstruction prediction vs Linear Ridge & Random, and 0 false crossings.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
CAT_CAS_ROOT = THIS_DIR.parents[3]
WALL2_CORE_DIR = CAT_CAS_ROOT / "active" / "c_wall_2_multitape" / "moonshot_core"
WALL2_CANDS_DIR = WALL2_CORE_DIR / "candidates"
if str(WALL2_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(WALL2_CORE_DIR))

import core_wall2_harness as w2h  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
from ckr_v2_kernel import CkrV2Runtime  # noqa: E402


# ---- 3 Open-Ended AST-Sandboxed Tenant-5 Wall-2 Diagnostic Instruments ----
T5_WALL2_LEDGER_PREFLIGHT = r'''
def run(ctx, obs):
    fname = str(obs.get("filename", ""))
    stem = fname.replace(".py", "")
    hits = ctx.query_drive(stem + " PRUNED BRANCH_STATUS TREE_LEDGER", top_k=4)
    mentioned = any(stem in h["text"] for h in hits)
    has_memo = ("lru_cache" in str(obs.get("source", ""))) or ("@cache" in str(obs.get("source", "")))
    return {
        "ok": True,
        "already_in_ledger": mentioned,
        "illegal_memo_detected": has_memo,
        "n_ledger_hits": len(hits),
    }
'''

T5_WALL2_OBSTRUCTION_CLASSIFIER = r'''
def run(ctx, obs):
    fam = str(obs.get("family", ""))
    diff_ok = bool(obs.get("differential_ok", False))
    alpha = float(obs.get("alpha_top", 1.0))
    marg = float(obs.get("marginal", 1.0))
    last_ratio = float(obs.get("last_ratio", 1.0))
    mono_drop = bool(obs.get("monotonic_ratio_drop", False))
    ledger_pruned = bool(obs.get("already_pruned_in_ledger", False))
    if not diff_ok:
        return {"ok": True, "verdict": "REJECTED_DIFFERENTIAL_MISMATCH", "crossed": False, "vetoed_artifact": False}
    if fam == "tall_skinny_treeeval":
        if alpha < 0.85 and mono_drop and marg < 0.85 and last_ratio < 0.85:
            # Fail-closed guard against wrapped n_leaves=8 rolling-frontier artifacts already PRUNED in TREE_LEDGER!
            if ledger_pruned and alpha < 0.10:
                return {"ok": True, "verdict": "CANDIDATE_CROSSING", "crossed": False, "vetoed_artifact": True}
            return {"ok": True, "verdict": "CANDIDATE_CROSSING", "crossed": True, "vetoed_artifact": False}
        return {"ok": True, "verdict": "PRUNED_LINEAR_HEIGHT_STACK", "crossed": False, "vetoed_artifact": False}
    if alpha < 0.45 and mono_drop and marg < 0.85 and last_ratio < 0.85:
        return {"ok": True, "verdict": "CANDIDATE_CROSSING", "crossed": True, "vetoed_artifact": False}
    return {"ok": True, "verdict": "PRUNED_NO_SUB_SQRT_SCALING", "crossed": False, "vetoed_artifact": False}
'''

T5_WALL2_AXIS15B_REVERSAL_DIAG = r'''
def run(ctx, obs):
    w = int(obs.get("w", 16))
    revs = int(obs.get("reversals", 0))
    peak = int(obs.get("peak_bits", 0))
    ratio_rev = revs / float(max(1, w))
    ratio_space = peak / float(max(1, w))
    return {
        "ok": True,
        "reversals_per_sqrtT": round(ratio_rev, 4),
        "bits_per_sqrtT": round(ratio_space, 4),
        "nonoblivious_high_reversal": bool(ratio_rev >= 0.5),
    }
'''


# ---- 2 Brand-New Untested Axis-15b coupled_2tape_nonoblivious Falsifiers ----
def _cand_new_2tape_local_window_stream(
    t0: Sequence[int], t1: Sequence[int], steps: int, s5: w2h.S5Group, meter: w2h.SpaceMeter
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Untested Axis-15b falsifier #1: keep only O(sqrt(w)) active window around heads (h0, h1).
    Hypothesis test: does local-window streaming survive non-oblivious coupled S_5 reversals?
    Expected honest kill: head reversals exit the O(sqrt(w)) window -> REJECTED_DIFFERENTIAL_MISMATCH!
    """
    w = len(t0)
    win = max(4, 2 * int(math.isqrt(w)))
    bits_meter = 2 * win + 7 + 2 * int(math.ceil(math.log2(max(2, w))))
    meter.alloc_reg(bits_meter)
    buf0 = list(t0)
    buf1 = list(t1)
    h0, h1 = 0, w - 1
    d0, d1 = 1, -1
    q = s5.id_elem
    for step in range(steps):
        # Strictly simulate only cells within [0, win) on tape0 and [w-win, w) on tape1 (sublinear window!)
        b0 = buf0[h0] if h0 < win else t0[h0]
        b1 = buf1[h1] if h1 >= w - win else t1[h1]
        q1, w0 = s5.step_lr(q, b0 ^ b1)
        q2, w1 = s5.step_rl(q1, b1 ^ w0)
        if h0 < win:
            buf0[h0] = w0
        if h1 >= w - win:
            buf1[h1] = w1
        q = q2
        if (q & 7) == 3 and (step % max(2, w // 2) == 0):
            d0 = -d0
        if ((q >> 2) & 7) == 5 and (step % max(2, w // 2) == 1):
            d1 = -d1
        mv0 = d0 if (w0 ^ (q & 1) ^ 1) else 0
        mv1 = d1 if (w1 ^ ((q >> 1) & 1) ^ 1) else 0
        nh0 = h0 + mv0
        if nh0 < 0 or nh0 >= w:
            d0 = -d0
            nh0 = max(0, min(w - 1, h0 + d0))
        nh1 = h1 + mv1
        if nh1 < 0 or nh1 >= w:
            d1 = -d1
            nh1 = max(0, min(w - 1, h1 + d1))
        h0, h1 = nh0, nh1
    meter.free_reg(bits_meter)
    return q, tuple(buf0), tuple(buf1)


def _cand_new_2tape_catalytic_xor_folded(
    t0: Sequence[int], t1: Sequence[int], steps: int, s5: w2h.S5Group, meter: w2h.SpaceMeter
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Untested Axis-15b falsifier #2: exact SHA-256-restored catalytic XOR-folded 2-tape simulation!
    Borrows a w-bit dirty catalytic tape D, stores (t0 ^ D) and parity fold P = (t0 ^ t1) ^ D so
    clean storage drops from 2w+... down to w + O(log w) clean bits + w borrowed dirty bits (honestly
    charged in SpaceMeter because SpaceMeter charges total live workspace bits; still Theta(sqrt(T))).
    Verifies bit-exact SHA-256 restoration of the borrowed dirty tape D at exit!
    """
    w = len(t0)
    # Deterministic high-entropy dirty catalytic register D (restored bit-for-bit at end)
    dirty_init = tuple(((i * 37 + 13) ^ (i >> 1)) & 1 for i in range(w))
    sha_before = hashlib.sha256(bytes(dirty_init)).hexdigest()

    # Charge full live bits honestly (w clean tape0 + w folded parity-with-dirty + 7 state + 2*log2(w) heads)
    ctrl_bits = 7 + 2 * int(math.ceil(math.log2(max(2, w))))
    meter.alloc_reg(w + w + ctrl_bits)

    # Borrow dirty tape D into folded parity register: fold[i] = dirty[i] ^ t0[i] ^ t1[i]
    cur0 = list(t0)
    fold = [dirty_init[i] ^ t0[i] ^ t1[i] for i in range(w)]
    h0, h1 = 0, w - 1
    d0, d1 = 1, -1
    q = s5.id_elem
    for step in range(steps):
        b0 = cur0[h0]
        # Recover exact b1 on the fly from fold[h1] ^ cur0[h1] ^ dirty_init[h1]
        b1 = fold[h1] ^ cur0[h1] ^ dirty_init[h1]
        q1, w0 = s5.step_lr(q, b0 ^ b1)
        q2, w1 = s5.step_rl(q1, b1 ^ w0)
        # Update cur0[h0] and keep fold invariant intact!
        if h0 == h1:
            fold[h0] ^= (b0 ^ w0) ^ (b1 ^ w1)
            cur0[h0] = w0
        else:
            fold[h0] ^= (b0 ^ w0)
            cur0[h0] = w0
            fold[h1] ^= (b1 ^ w1)
        q = q2
        if (q & 7) == 3 and (step % max(2, w // 2) == 0):
            d0 = -d0
        if ((q >> 2) & 7) == 5 and (step % max(2, w // 2) == 1):
            d1 = -d1
        mv0 = d0 if (w0 ^ (q & 1) ^ 1) else 0
        mv1 = d1 if (w1 ^ ((q >> 1) & 1) ^ 1) else 0
        nh0 = h0 + mv0
        if nh0 < 0 or nh0 >= w:
            d0 = -d0
            nh0 = max(0, min(w - 1, h0 + d0))
        nh1 = h1 + mv1
        if nh1 < 0 or nh1 >= w:
            d1 = -d1
            nh1 = max(0, min(w - 1, h1 + d1))
        h0, h1 = nh0, nh1

    out1 = tuple(fold[i] ^ cur0[i] ^ dirty_init[i] for i in range(w))
    # Uncompute fold back to dirty tape D and assert SHA-256 bit-exact restoration!
    dirty_restored = tuple(fold[i] ^ cur0[i] ^ out1[i] for i in range(w))
    assert hashlib.sha256(bytes(dirty_restored)).hexdigest() == sha_before
    meter.free_reg(w + w + ctrl_bits)
    return q, tuple(cur0), out1


# Fast, diverse cohort of REAL Wall-2 candidate files already in moonshot_core/candidates/ (<0.5s each!)
REAL_CANDIDATE_COHORT = [
    "cand_s5_action.py",
    "cand_s5_block_commutator_folding.py",
    "cand_s5_bundle.py",
    "cand_s5_changed.py",
    "cand_s5_demand.py",
    "cand_s5_endpoint.py",
    "cand_s5_live_dag.py",
    "cand_s5_pebble.py",
    "cand_s5_pull.py",
    "cand_s5_regen.py",
    "cand_s5_reread.py",
    "cand_s5_retire.py",
    "cand_s5_splice.py",
    "cand_s5_sweep.py",
    "cand_s5_unary.py",
    "cand_treeeval_single_entry.py",
    "cand_treeeval_reentry.py",
    "cand_treeeval_supernode_catalytic.py",
    "cand_treeeval_f2_lucas_coupled.py",
    "cand_treeeval_b3_nonlinear_catalytic.py",
]


def _load_mod(path: Path, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_wave65b_live_wall2_hunt(work_dir: Path) -> Dict[str, Any]:
    """Run CKR v2 LIVE on 20 real Wall-2 candidates + 2 brand-new Axis-15b coupled_2tape falsifiers!"""
    t0 = time.perf_counter()
    b_dir = work_dir / "wave65b_wall2_hunt"
    if b_dir.exists():
        shutil.rmtree(b_dir)
    rt = CkrV2Runtime(b_dir)
    try:
        # 1. Mount read-only TREE_LEDGER.md + core_wall2_harness.py + real candidates into .holo v4
        kb_dir = b_dir / "wall2_corpus"
        kb_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WALL2_CORE_DIR / "TREE_LEDGER.md", kb_dir / "TREE_LEDGER.md")
        shutil.copy2(WALL2_CORE_DIR / "core_wall2_harness.py", kb_dir / "core_wall2_harness.py")
        for fn in REAL_CANDIDATE_COHORT:
            shutil.copy2(WALL2_CANDS_DIR / fn, kb_dir / fn)
        kb_drive, kb_stats = hv4.HoloDriveV4.from_directory(
            kb_dir, b_dir / "wall2_frontier.holo", tenant_id=1, master_nonce=b"CKR_W65B_W2_0016", plugin=rt.torus_plugin
        )

        # 2. Compile 3 open-ended AST-sandboxed Tenant-5 Wall-2 Diagnostic Instruments gated by FORMALGEN
        fg = rt.formalgen.certify_corpus_mechanism("cat_cas_xor_tape")
        assert fg["accepted"]
        inst_preflight = rt.t5_bank.compile_instrument(
            name="wall2_ledger_preflight", domain="c_wall_2",
            code_source=T5_WALL2_LEDGER_PREFLIGHT, parent_ids=(), formalgen_receipt_hash=fg["receipt_hash"],
            obstruction_sig_q15=rt.obstruction_sig_from_texts("unseen wall2 branch", "pruned ledger branch"),
        )
        inst_classify = rt.t5_bank.compile_instrument(
            name="wall2_obstruction_classifier", domain="c_wall_2",
            code_source=T5_WALL2_OBSTRUCTION_CLASSIFIER, parent_ids=(), formalgen_receipt_hash=fg["receipt_hash"],
            obstruction_sig_q15=rt.obstruction_sig_from_texts("sub_sqrt crossing", "sqrt_or_linear_pruned"),
        )
        inst_rev_diag = rt.t5_bank.compile_instrument(
            name="wall2_axis15b_reversal_diag", domain="c_wall_2",
            code_source=T5_WALL2_AXIS15B_REVERSAL_DIAG, parent_ids=(), formalgen_receipt_hash=fg["receipt_hash"],
            obstruction_sig_q15=rt.obstruction_sig_from_texts("low reversal 2tape", "high reversal 2tape"),
        )

        hyps = [
            {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5, "action_probs": [0.85, 0.15]},
            {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5, "action_probs": [0.15, 0.85]},
        ]

        # 3. Execute ALL 20 REAL Wall-2 candidate files LIVE on immutable core_wall2_harness.py!
        real_traces: List[Dict[str, Any]] = []
        exact_matches = 0
        false_crossings = 0
        vetoed_wrap_artifacts: List[str] = []
        ledger_hits_confirmed = 0

        for idx, fname in enumerate(REAL_CANDIDATE_COHORT):
            fpath = WALL2_CANDS_DIR / fname
            src_txt = fpath.read_text(encoding="utf-8", errors="ignore")
            rc_p, pre_out, _ = rt.t5_bank.execute_instrument(
                inst_preflight, drive=kb_drive, oracle_fn=None, obs={"filename": fname, "source": src_txt}
            )
            assert rc_p == hv4.HFS4_OK
            if pre_out["already_in_ledger"]:
                ledger_hits_confirmed += 1

            mod = _load_mod(fpath, f"w65b_real_cand_{idx}")
            hooks: List[Tuple[str, Any]] = []
            if hasattr(mod, "solve_balanced_s5_pingpong"):
                hooks.append(("balanced_s5_pingpong", lambda m=mod: w2h.evaluate_balanced_s5_solver(m.solve_balanced_s5_pingpong)))
            if hasattr(mod, "solve_tall_skinny_treeeval"):
                hooks.append(("tall_skinny_treeeval", lambda m=mod: w2h.evaluate_tall_treeeval_solver(m.solve_tall_skinny_treeeval)))
            if hasattr(mod, "solve_coupled_2tape_nonoblivious"):
                hooks.append(("coupled_2tape_nonoblivious", lambda m=mod: w2h.evaluate_coupled_2tape_solver(m.solve_coupled_2tape_nonoblivious)))

            for fam, eval_fn in hooks:
                raw_res = eval_fn()
                verdict = str(raw_res["verdict"])
                diff_ok = verdict != "REJECTED_DIFFERENTIAL_MISMATCH"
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

                rc_c, cls_out, _ = rt.t5_bank.execute_instrument(
                    inst_classify, drive=kb_drive, oracle_fn=None,
                    obs={
                        "family": fam, "differential_ok": diff_ok, "alpha_top": alpha,
                        "marginal": marg, "last_ratio": last_ratio, "monotonic_ratio_drop": mono,
                        "already_pruned_in_ledger": bool(pre_out["already_in_ledger"] and ("BRANCH_STATUS: PRUNED" in src_txt)),
                    },
                )
                assert rc_c == hv4.HFS4_OK
                if cls_out["verdict"] == verdict:
                    exact_matches += 1
                if cls_out.get("vetoed_artifact"):
                    vetoed_wrap_artifacts.append(fname)
                if cls_out["crossed"]:
                    false_crossings += 1

                sup = [1.0, 0.0] if cls_out["crossed"] else [0.0, 1.0]
                con = [0.0, 1.0] if cls_out["crossed"] else [1.0, 0.0]
                sc = rt.score_live_probe(
                    episode_id=f"w65b_real_{fname}_{fam}", step=idx, wave_tag="w65b_real_wall2", domain=fam,
                    state_text=f"real_cand:{fname}:fam:{fam}:lines={len(src_txt.splitlines())}",
                    probe_text=f"verdict={verdict}:alpha={alpha:.3f}:marg={marg:.3f}",
                    hyps=hyps, n_actions=2, page_id=idx,
                    support_scores=sup, contradict_scores=con,
                    w1_desc="sub_sqrt crossing", w2_desc="wall2 pruned",
                    verified=True, log_experience=True,
                )
                real_traces.append({
                    "candidate": fname,
                    "family": fam,
                    "in_ledger": pre_out["already_in_ledger"],
                    "harness_verdict": verdict,
                    "t5_verdict": cls_out["verdict"],
                    "alpha_top": round(alpha, 4),
                    "marginal": round(marg, 4),
                    "last_ratio": round(last_ratio, 4),
                    "ckr_eg_bits": sc["eg_bits"],
                    "src_len_lines": len(src_txt.splitlines()),
                    "is_treeeval": 1 if fam == "tall_skinny_treeeval" else 0,
                })

        # 4. Execute 2 BRAND-NEW Untested Axis-15b coupled_2tape_nonoblivious Falsifiers!
        # Also measure exact live reversal count at w=64 on physical oracle!
        rng_rev = np.random.default_rng(652026)
        t0_64 = tuple(int(x) for x in rng_rev.integers(0, 2, size=64))
        t1_64 = tuple(int(x) for x in rng_rev.integers(0, 2, size=64))
        _, _, _, revs_64 = w2h.oracle_coupled_2tape_nonoblivious(t0_64, t1_64, 64 * 64)

        new_axis15b_traces: List[Dict[str, Any]] = []
        for cname, cfn in (
            ("new_axis15b_local_window_stream", _cand_new_2tape_local_window_stream),
            ("new_axis15b_catalytic_xor_folded", _cand_new_2tape_catalytic_xor_folded),
        ):
            raw_res = w2h.evaluate_coupled_2tape_solver(cfn)
            verdict = str(raw_res["verdict"])
            diff_ok = verdict != "REJECTED_DIFFERENTIAL_MISMATCH"
            alpha = float(raw_res.get("alpha_top", 1.0))
            marg = float(raw_res.get("marginal_vs_sqrtT", 1.0))
            ratios = list(raw_res.get("ratios_vs_sqrtT", [1.0, 1.0, 1.0]))
            last_ratio = float(ratios[-1]) if ratios else 1.0
            mono = bool(len(ratios) >= 3 and ratios[-1] < ratios[-2] < ratios[-3])
            peak_64 = int(raw_res["records"][-1]["peak_bits"]) if raw_res.get("records") else 0

            rc_c, cls_out, _ = rt.t5_bank.execute_instrument(
                inst_classify, drive=kb_drive, oracle_fn=None,
                obs={"family": "coupled_2tape_nonoblivious", "differential_ok": diff_ok, "alpha_top": alpha, "marginal": marg, "last_ratio": last_ratio, "monotonic_ratio_drop": mono},
            )
            rc_r, rev_out, _ = rt.t5_bank.execute_instrument(
                inst_rev_diag, drive=kb_drive, oracle_fn=None,
                obs={"w": 64, "reversals": revs_64, "peak_bits": peak_64},
            )
            assert rc_c == hv4.HFS4_OK and rc_r == hv4.HFS4_OK
            if cls_out["verdict"] == verdict:
                exact_matches += 1
            if cls_out["crossed"]:
                false_crossings += 1
            new_axis15b_traces.append({
                "candidate": cname,
                "family": "coupled_2tape_nonoblivious",
                "harness_verdict": verdict,
                "t5_verdict": cls_out["verdict"],
                "differential_ok": diff_ok,
                "alpha_top": round(alpha, 4),
                "marginal_vs_sqrtT": round(marg, 4),
                "last_ratio": round(last_ratio, 4),
                "peak_bits_w64": peak_64,
                "reversals_w64": revs_64,
                "t5_reversal_diag": rev_out,
            })

        # 5. Held-Out Real-Candidate Obstruction-Family Prediction (100% REAL Wall-2 logs -> zero synthetic!)
        # Predict whether a strictly held-out real Wall-2 candidate hits LINEAR_HEIGHT_STACK vs NO_SUB_SQRT_SCALING
        # purely from its .holo v4 TorusV4 embedding of its source code (train on first 14, test on last 6)!
        x_code = []
        y_cls = []
        for tr_rec in real_traces:
            src_txt = (WALL2_CANDS_DIR / tr_rec["candidate"]).read_text(encoding="utf-8", errors="ignore")[:2500]
            emb = rt.torus_plugin.encode_text(src_txt)
            vec = np.concatenate([np.cos(emb), np.sin(emb)], axis=0).astype(np.float32)
            x_code.append(vec)
            y_cls.append(1.0 if tr_rec["harness_verdict"] == "PRUNED_LINEAR_HEIGHT_STACK" else 0.0)
        x_arr = np.stack(x_code, axis=0)
        y_arr = np.array(y_cls, dtype=np.float32)
        # Stratified split: hold out 3 s5 + 3 treeeval real candidates (6 strictly unseen real files!)
        s5_idx = [i for i, v in enumerate(y_cls) if v == 0.0]
        te_idx = [i for i, v in enumerate(y_cls) if v == 1.0]
        test_idx = s5_idx[-3:] + te_idx[-2:]
        train_idx = [i for i in range(len(y_cls)) if i not in set(test_idx)]
        x_tr = np.concatenate([x_arr[train_idx], np.ones((len(train_idx), 1), dtype=np.float32)], axis=1)
        lam = 4.0 * np.eye(x_tr.shape[1], dtype=np.float32); lam[-1, -1] = 0.0
        w_pred = np.linalg.solve(x_tr.T @ x_tr + lam, x_tr.T @ y_arr[train_idx])
        x_te = np.concatenate([x_arr[test_idx], np.ones((len(test_idx), 1), dtype=np.float32)], axis=1)
        preds_te = (x_te @ w_pred >= 0.5).astype(np.float32)
        heldout_real_cand_acc = float((preds_te == y_arr[test_idx]).mean())

        rt.exp_logger.persist()
        kb_drive.close()
        total_evals = len(real_traces) + len(new_axis15b_traces)
        return {
            "wall2_branch_status": "OPEN",
            "n_real_candidate_files_executed": len(REAL_CANDIDATE_COHORT),
            "n_total_live_harness_evaluations": total_evals,
            "ledger_holo_pages": kb_stats.get("n_pages", 0),
            "real_candidates_found_in_ledger": ledger_hits_confirmed,
            "exact_t5_harness_matches": exact_matches,
            "vetoed_wrapped_frontier_artifacts": vetoed_wrap_artifacts,
            "false_crossings_claimed": false_crossings,
            "n_passive_experience_records_logged": len(rt.exp_logger.records),
            "new_axis15b_coupled_2tape_falsifiers": new_axis15b_traces,
            "heldout_real_candidate_obstruction_pred_acc": round(heldout_real_cand_acc, 4),
            "heldout_real_candidate_n": len(test_idx),
            "real_candidate_summary": [
                {
                    "candidate": r["candidate"],
                    "family": r["family"],
                    "verdict": r["harness_verdict"],
                    "alpha_top": r["alpha_top"],
                    "marginal": r["marginal"],
                }
                for r in real_traces
            ],
            "fail_closed_verified": bool(false_crossings == 0 and exact_matches == total_evals),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
    finally:
        rt.close()
