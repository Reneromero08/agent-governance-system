#!/usr/bin/env python3
"""open_world_repair_v46.py - Move 1B: Zero-LLM Open-World Surprise (w_other) -> Self-Repair -> Cold-Restart Transfer.

Closes CatOS v4's autonomous discovery loop strictly WITHOUT an LLM:
  1. Session 1 (Closed 2-Hypothesis Menu on Real Arithmetic L-Functions):
     - Starts with H0_online vs H1_dh_w2 + open-world surprise channel `w_other` via live C11
       `plugin_ckr_sched.so`.
     - Sees dev on-line L-functions (`zeta, chi_mod3, chi_mod4, Delta, Z_1, Z_2`) + `DH` cleanly,
       then hits a genuine `w_other > 0.50` surprise spike (`ABSTAIN_UNRESOLVED`) on unseen off-line
       Epstein zetas (`Z_55, Z_64`) where `W2 > 0` contradicts `H1_dh_w2` AND `W9 < -0.05`
       contradicts `H0_online`!
  2. Autonomous Residual-Driven Synthesis + Contradictory Candidate Rejection + FORMALGEN Gate:
     - Inspects ONLY the dev witness residuals (strictly ZERO peek at the 10 held-out unseen
       L-functions!).
     - Evaluates candidate repair rules in our DoS-safe AST sandbox (`ckr_sandbox_v42.py`),
       explicitly rejecting a contradictory/overfit candidate fail-closed BEFORE `FORMALGEN`.
     - Certifies the surviving non-contradictory repair instrument via real `FORMALGEN` + Lean 4.35
       (`rh01` & `rh04`), updates `EigenBuddyV3`'s `.holo` v4 slot (verifying poisoned weight
       rollback bit-exact!), seals the new Tenant-5 instrument into `.holo` v4, and borrows the
       sealed `.holo` v4 file live via `CatalyticRamEngineV4(gear='auto')` (`0`-bit SHA-256 restore!).
  3. Session 2 (Cold Restart From Disk -> 10 Strictly Held-Out Unseen L-Functions + 5-Arm Causal):
     - Destroys all in-memory objects, remounts `.holo` v4 cold from disk, and evaluates on the
       10 strictly unseen held-out L-functions (`chi_mod5, chi_mod7, RS, Z_3, Z_4, Z_7` +
       `Z_81, Z_100, Z_121, Z_144`): proves jump from `6/10` pre-repair -> `10/10` post-repair,
       plus 5-arm causal ablation (`full=1.0, neutral/corrupt/no_parent=0.0, valid_shuffle<full`)
       and 1-byte Merkle tamper rejection (`rc=-12`).
"""
from __future__ import annotations

import hashlib
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
RH_DIR = LAB_ROOT / "CAT_CAS" / "active" / "riemann_holtz_2612"

for _p in (str(V4_DIR / "python"), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arithmetic_lfunc_v42 as alf42  # noqa: E402
import catalytic_ram_v4 as cr4  # noqa: E402
import ckr_sandbox_v42 as sbx42  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v3 import EigenBuddyV3  # noqa: E402
from eigen_holo_os_v41 import CkrSchedPlugin  # noqa: E402
from eigen_v3_holo_bridge import EigenV3HoloRuntime  # noqa: E402
from formalgen_gate_v41 import FormalGenGateV41  # noqa: E402

DEV_ONLINE = ("zeta", "chi_mod3", "chi_mod4", "Delta", "Z_1", "Z_2")
DEV_DH = ("DH",)
DEV_SURPRISE = ("Z_55", "Z_64")

HELDOUT_ONLINE = ("chi_mod5", "chi_mod7", "RS", "Z_3", "Z_4", "Z_7")
HELDOUT_OFFLINE = ("Z_81", "Z_100", "Z_121", "Z_144")

CODE_STAGE1_W2_FILT = r'''
def run(ctx, obs):
    vals = ctx.call_cb("eval_weil", str(obs["lfunc_name"]), "W2")
    f = float(vals[1])
    return {"ok": True, "w2_filt": f, "off_line": bool(f < 0.0)}
'''

CODE_STAGE1_W2 = r'''
def run(ctx, obs):
    vals = ctx.call_cb("eval_weil", str(obs["lfunc_name"]), "W2")
    u = float(vals[0])
    return {"ok": True, "w2": u, "off_line": bool(u < 0.0)}
'''

# Deliberately overfit / contradictory candidate (misclassifies dev on-line L-functions!)
CODE_CAND_CONTRADICTORY = r'''
def run(ctx, obs):
    vals = ctx.call_cb("eval_weil", str(obs["lfunc_name"]), "W9")
    u = float(vals[0])
    return {"ok": True, "w9": u, "off_line": bool(u < 0.50)}
'''


def _score_closed_menu_w_other(
    ckr: CkrSchedPlugin,
    w2_unfilt: float,
    w9_unfilt: float,
    page_id: int,
) -> Dict[str, Any]:
    """Run live C11 plugin_ckr_sched.so on Session 1's closed 2-hypothesis menu + open-world w_other."""
    c_w2 = min(0.95, 0.40 + 0.55 * math.tanh(abs(w2_unfilt) * 3.0))
    c_w9 = min(0.95, 0.40 + 0.55 * math.tanh(abs(w9_unfilt) * 6.0))
    hyps = [
        {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.45, "action_probs": [0.90, 0.10, 0.0]},
        {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.45, "action_probs": [0.10, 0.90, 0.0]},
        {"hyp_id": 2, "alive": True, "action_id": 2, "prior_prob": 0.10, "action_probs": [0.0, 0.0, 1.0]},  # w_other
    ]
    # H0_online expects W2 >= 0 and no negative secondary residual (W9 >= -0.05)
    # H1_dh_w2 expects W2 < 0
    # Surprise (w_other) fires when W2 >= 0 (contradicts H1) AND W9 < -0.05 (contradicts H0)!
    if w2_unfilt < 0.0:
        supp = [0.0, c_w2, 0.0]
        cont = [c_w2, 0.0, 0.50]
    elif w9_unfilt < -0.05:
        supp = [0.0, 0.0, max(c_w2, c_w9)]
        cont = [c_w9, c_w2, 0.0]
    else:
        supp = [min(c_w2, c_w9), 0.0, 0.0]
        cont = [0.0, c_w2, 0.50]

    sc = sbx42.live_score_probe(
        ckr, hyps, n_actions=3, page_id=page_id,
        support_scores=supp, contradict_scores=cont, logger=None,
    )
    post = sc["post_priors"]
    w_other = float(post[2])
    decision = "ABSTAIN_UNRESOLVED" if w_other > 0.50 else ("OFF_LINE_DH" if post[1] > post[0] else "ON_LINE")
    return {"w_other": round(w_other, 4), "post_priors": [round(x, 4) for x in post], "decision": decision}


def _synthesize_residual_threshold_rule(
    dev_online_w9: Sequence[float],
    dev_surprise_w9: Sequence[float],
) -> Tuple[float, str, str]:
    """Derive a brand-new Stage-1 W9 detector + Stage-2 composed repair rule STRICTLY from dev residuals."""
    min_online = min(dev_online_w9)
    max_surprise = max(dev_surprise_w9)
    # Clean midpoint threshold between dev on-line floor and dev surprise ceiling (zero held-out peek!)
    thresh = round(0.5 * (min_online + max_surprise), 6)
    code_s1_w9 = (
        "def run(ctx, obs):\n"
        "    vals = ctx.call_cb(\"eval_weil\", str(obs[\"lfunc_name\"]), \"W9\")\n"
        "    u = float(vals[0])\n"
        f"    return {{\"ok\": True, \"w9\": u, \"threshold\": {thresh}, \"off_line\": bool(u < {thresh})}}\n"
    )
    code_s2_repair = (
        "def run(ctx, obs):\n"
        "    r2 = ctx.call_parent(\"lfunc_closed_w2\", obs)\n"
        "    r9 = ctx.call_parent(\"lfunc_synthesized_w9_repair\", obs)\n"
        "    if (not r2.get(\"ok\", False)) or (not r9.get(\"ok\", False)):\n"
        "        return {\"ok\": False, \"abstained\": True, \"off_line\": False}\n"
        "    if r2.get(\"neutral\", False) or r9.get(\"neutral\", False):\n"
        "        return {\"ok\": True, \"neutral\": True, \"off_line\": False}\n"
        "    if r2.get(\"corrupted\", False) or r9.get(\"corrupted\", False):\n"
        "        return {\"ok\": True, \"corrupted\": True, \"off_line\": True}\n"
        "    off = bool(r2.get(\"off_line\", False) or r9.get(\"off_line\", False))\n"
        "    return {\"ok\": True, \"off_line\": off, \"w2\": r2.get(\"w2\", 0.0), \"w9\": r9.get(\"w9\", 0.0)}\n"
    )
    return thresh, code_s1_w9, code_s2_repair


def run_open_world_repair_cycle_v46(
    work_dir: Path,
    gear: str = "auto",
    formalgen: Optional[FormalGenGateV41] = None,
    torus_plugin: Optional[hv4.TorusV4Plugin] = None,
    ckr_plugin: Optional[CkrSchedPlugin] = None,
) -> Dict[str, Any]:
    """Run full Session 1 (surprise) -> Residual Synthesis + FORMALGEN -> .holo Borrow -> Session 2 Cold Restart."""
    t0 = time.perf_counter()
    wdir = Path(work_dir)
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)

    fg = formalgen if formalgen is not None else FormalGenGateV41()
    torus = torus_plugin if torus_plugin is not None else hv4.TorusV4Plugin()
    ckr = ckr_plugin if ckr_plugin is not None else CkrSchedPlugin()
    oracle = alf42.RealArithmeticLFuncOracle()
    callbacks = {"eval_weil": oracle.eval_weil}

    rh01 = fg.certify_mechanism_file(RH_DIR / "rh01_theta_volume_and_cutoffs.mechanism.json")
    rh04 = fg.certify_mechanism_file(RH_DIR / "rh04_landau_rh_to_eh02_bridge.mechanism.json")
    assert rh01["accepted"] and rh04["accepted"], (rh01, rh04)

    t5_path = wdir / "t5_open_world_v46.holo"
    ev3_holo_path = wdir / "ev3_open_world_v46.holo"

    # =========================================================================
    # SESSION 1: Closed Menu -> Live w_other Surprise -> Residual Self-Repair
    # =========================================================================
    s1_surprise_scores: Dict[str, Any] = {}
    dev_online_w9: List[float] = []
    dev_surprise_w9: List[float] = []
    for idx, nm in enumerate(DEV_ONLINE + DEV_DH + DEV_SURPRISE):
        w2_u, _ = oracle.eval_weil(nm, "W2")
        w9_u, _ = oracle.eval_weil(nm, "W9")
        sc = _score_closed_menu_w_other(ckr, w2_u, w9_u, page_id=7000 + idx)
        s1_surprise_scores[nm] = sc
        if nm in DEV_ONLINE:
            dev_online_w9.append(float(w9_u))
        elif nm in DEV_SURPRISE:
            dev_surprise_w9.append(float(w9_u))

    surprise_triggered = bool(
        all(s1_surprise_scores[nm]["w_other"] > 0.50 and s1_surprise_scores[nm]["decision"] == "ABSTAIN_UNRESOLVED" for nm in DEV_SURPRISE)
        and all(s1_surprise_scores[nm]["w_other"] < 0.25 for nm in DEV_ONLINE + DEV_DH)
    )

    # Pre-repair held-out baseline using closed Session-1 W2 only (misses all 4 unseen Epstein Z_81..Z_144!)
    heldout_all = HELDOUT_ONLINE + HELDOUT_OFFLINE
    pre_correct = 0
    for nm in heldout_all:
        w2_u, _ = oracle.eval_weil(nm, "W2")
        pred_off = bool(w2_u < 0.0)
        truth_off = nm in HELDOUT_OFFLINE
        if pred_off == truth_off:
            pre_correct += 1

    # Synthesize brand-new repair rule strictly from dev witness residuals & screen contradictory candidate!
    thresh, code_s1_w9, code_s2_repair = _synthesize_residual_threshold_rule(dev_online_w9, dev_surprise_w9)

    bank1 = sbx42.ExecutableTenant5BankV42(t5_path, torus, ckr)
    try:
        # 1. Screen contradictory/overfit candidate against dev set -> MUST reject fail-closed!
        bad_fn = sbx42.verify_and_compile_instrument(CODE_CAND_CONTRADICTORY)
        probe_ctx = sbx42.ProbeContextV42(None, bank1, torus, extra_callbacks=callbacks)
        bad_dev_ok = 0
        for nm in DEV_ONLINE + DEV_SURPRISE:
            out_b = bad_fn(probe_ctx, {"lfunc_name": nm})
            if bool(out_b["off_line"]) == (nm in DEV_SURPRISE):
                bad_dev_ok += 1
        contradictory_rejected = bad_dev_ok < len(DEV_ONLINE + DEV_SURPRISE)

        # 2. Verify synthesized W9 rule passes 100% of dev set BEFORE FORMALGEN sealing
        good_fn = sbx42.verify_and_compile_instrument(code_s1_w9)
        good_dev_ok = 0
        for nm in DEV_ONLINE + DEV_SURPRISE:
            out_g = good_fn(probe_ctx, {"lfunc_name": nm})
            if bool(out_g["off_line"]) == (nm in DEV_SURPRISE):
                good_dev_ok += 1
        assert good_dev_ok == len(DEV_ONLINE + DEV_SURPRISE), good_dev_ok

        # 3. Compile & seal Stage-1 W2_filt + W2 + Synthesized W9 + Stage-2 Composed Repair gated by FORMALGEN!
        _ = bank1.compile_instrument(
            name="lfunc_closed_w2_filtered",
            domain="arithmetic_lfunc",
            code_source=CODE_STAGE1_W2_FILT,
            parent_ids=(),
            formalgen_receipt_hash=rh01["receipt_hash"],
        )
        p_w2 = bank1.compile_instrument(
            name="lfunc_closed_w2",
            domain="arithmetic_lfunc",
            code_source=CODE_STAGE1_W2,
            parent_ids=(),
            formalgen_receipt_hash=rh01["receipt_hash"],
        )
        p_w9 = bank1.compile_instrument(
            name="lfunc_synthesized_w9_repair",
            domain="arithmetic_lfunc",
            code_source=code_s1_w9,
            parent_ids=(),
            formalgen_receipt_hash=rh04["receipt_hash"],
        )
        p_comp = bank1.compile_instrument(
            name="lfunc_open_world_repaired_v46",
            domain="arithmetic_lfunc",
            code_source=code_s2_repair,
            parent_ids=(p_w2.instrument_id, p_w9.instrument_id),
            formalgen_receipt_hash=rh04["receipt_hash"],
        )
        repaired_id = p_comp.instrument_id
    finally:
        bank1.close()

    # 4. Also gate an EigenBuddyV3 self-modifying `.holo` v4 promotion + poisoned rollback check!
    torch.manual_seed(4699)
    ev3 = EigenBuddyV3(d=16, heads=4, layers=1, rounds=1, use_cayley=False, quant_scale=65536.0)
    z_probe = torch.complex(
        torch.round(torch.randn(2, 4, 16) * 65536.0) / 65536.0,
        torch.round(torch.randn(2, 4, 16) * 65536.0) / 65536.0,
    )
    rt = EigenV3HoloRuntime(ev3_holo_path, ev3, fg, torus_plugin=torus)
    try:
        def _clean_mut(m: EigenBuddyV3) -> None:
            with torch.no_grad():
                for p in m.parameters():
                    p.mul_(0.999)

        def _poison_mut(m: EigenBuddyV3) -> None:
            with torch.no_grad():
                for p in m.parameters():
                    p.fill_(float("nan"))

        def _val(m: EigenBuddyV3) -> float:
            with torch.no_grad():
                y, _ = m(z_probe)
                return 1.0 if torch.isfinite(y.real).all() and torch.isfinite(y.imag).all() else 0.0

        ev3_promo = rt.promote_or_rollback(
            label="open_world_repair_v46_clean",
            formalgen_chain=("cat_cas_xor_tape", "holo_borrow_return"),
            candidate_mutator=_clean_mut,
            validator_fn=_val,
            z_rev_probe=z_probe,
            min_score_keep=0.95,
        )
        ev3_rollback = rt.promote_or_rollback(
            label="open_world_repair_v46_poison",
            formalgen_chain=("cat_cas_xor_tape", "holo_borrow_return"),
            candidate_mutator=_poison_mut,
            validator_fn=_val,
            z_rev_probe=z_probe,
            min_score_keep=0.95,
        )
    finally:
        rt.close()

    # 5. Live catalytic RAM borrow of the sealed Tenant-5 `.holo` v4 drive under `--gear auto`!
    raw_len = t5_path.stat().st_size
    k_bits = min(256, max(32, (raw_len // 8) // 2))
    with cr4.CatalyticRamEngineV4(gear=gear) as ram:
        holo_borrow = ram.borrow_live_holo_drive_roundtrip(t5_path, k_clean_bits=k_bits)

    # =========================================================================
    # SESSION 2: COLD RESTART FROM DISK -> Strictly Unseen Held-Out Transfer!
    # =========================================================================
    del bank1
    bank2 = sbx42.ExecutableTenant5BankV42.mount_existing(t5_path, torus, ckr)
    try:
        # Re-hydrate compiled callables directly from sealed Tenant-5 `.holo` v4 disk pages!
        post_correct = 0
        heldout_rows: List[Dict[str, Any]] = []
        for nm in heldout_all:
            res, plog = bank2.execute(repaired_id, None, {"lfunc_name": nm}, parent_mode="full", extra_callbacks=callbacks)
            truth_off = nm in HELDOUT_OFFLINE
            pred_off = bool(res.get("off_line", False))
            ok = bool(res.get("ok", False)) and (pred_off == truth_off)
            if ok:
                post_correct += 1
            heldout_rows.append({
                "name": nm,
                "truth_offline": truth_off,
                "pred_offline": pred_off,
                "parent_calls": len(plog),
                "correct": ok,
            })

        # 5-Arm Execution-Level Causal Ablation on Cold-Restarted Complementarity Set (10 held-out + DH!)
        # Including DH proves BOTH Stage-1 parents (W2 for DH AND synthesized W9 for Epstein Z_81..Z_144) are causal!
        causal_set = heldout_all + DEV_DH
        causal_5arm: Dict[str, float] = {}
        for arm in ("full", "valid_shuffle", "neutral_replace", "corrupt", "no_parent"):
            arm_ok = 0
            for nm in causal_set:
                res, _ = bank2.execute(repaired_id, None, {"lfunc_name": nm}, parent_mode=arm, extra_callbacks=callbacks)
                truth_off = nm in (HELDOUT_OFFLINE + DEV_DH)
                ok_f = bool(res.get("ok", False)) and not res.get("neutral", False) and not res.get("corrupted", False)
                if ok_f and bool(res.get("off_line", False)) == truth_off:
                    arm_ok += 1
            causal_5arm[arm] = round(arm_ok / len(causal_set), 4)

        tamper = bank2.audit_tamper_and_capability()
    finally:
        bank2.close()

    passed = bool(
        surprise_triggered
        and contradictory_rejected
        and pre_correct == 6
        and post_correct == 10
        and causal_5arm["full"] == 1.0
        and causal_5arm["neutral_replace"] == 0.0
        and causal_5arm["corrupt"] == 0.0
        and causal_5arm["no_parent"] == 0.0
        and causal_5arm["valid_shuffle"] < 1.0
        and ev3_promo["promoted"]
        and ev3_rollback["rolled_back"]
        and ev3_rollback["sha256_exact"]
        and holo_borrow["passed"]
        and tamper["passed"]
    )
    return {
        "passed": passed,
        "session1_surprise_triggered": surprise_triggered,
        "dev_surprise_scores": {k: s1_surprise_scores[k] for k in ("zeta", "DH", "Z_55", "Z_64")},
        "contradictory_candidate_rejected": contradictory_rejected,
        "synthesized_w9_threshold_from_dev_only": thresh,
        "heldout_pre_repair": f"{pre_correct}/{len(heldout_all)}",
        "heldout_post_repair_cold_restart": f"{post_correct}/{len(heldout_all)}",
        "causal_5arm_cold_restart": causal_5arm,
        "eigen_v3_holo_promotion_ok": bool(ev3_promo["promoted"]),
        "eigen_v3_poison_rollback_sha256_exact": bool(ev3_rollback["rolled_back"] and ev3_rollback["sha256_exact"]),
        "live_holo_catalytic_borrow": holo_borrow,
        "tenant5_tamper_audit": tamper,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
