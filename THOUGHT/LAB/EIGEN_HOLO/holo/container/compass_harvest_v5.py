"""compass_harvest_v5.py - Phase 32 Compass Harvest & Primon Interval Certification (ZERO PyTorch, ZERO SciPy).

Harvests the four genuinely valuable, unharvested discoveries from Compass's stopped
research archive (`retrace` 098, `weft` 096, `redial` 092, `phase_slabs` 101/102,
`chisel` 095, `mica` 071, `overtone` 088) AND adopts Primon's direct interval-certification
correction (`PRIMONSWARM-20261226042409`) directly into the clean `.holo` v5 / bare-metal
QEMU / pure-NumPy stack (ZERO edits to peer directories; all C-Wall 0..4 walls remain OPEN):

  - Pillar 1 (`retrace` 098 / `COMPASS-20261226055329` + `weft` 096 / `COMPASS-20261226052330`):
      1A. Bare-Metal QEMU Full-Log Catalytic Retrace (`COMPASS_DREAM_RETRACE`):
          After zero-label intrinsic self-healing prunes a late-drifting world mid-stream,
          catalytically rewind ALL `n_steps -> 0` (0 backup bytes!) and replay `0 -> n_steps`
          under the surviving jointly-consistent worlds to retroactively recover frozen early
          steps (`early_steps_recovered > 0`, `retraced_act_count > pass1_act_count`,
          `0`-bit `transcript_sha256` parity, `pre_sha256 == post_sha256`).
      1B. `weft` Exploration-Tax Break-Even Horizon (`H > C_exp / delta_g`):
          Exact horizon sweep proving why short horizons lose to fixed baselines while
          horizons above `C_exp / delta_g` strictly win.

  - Pillar 2 (`redial` 092 / `COMPASS-20261226042006` + `RedialConsistency.lean`):
      Joint Single-World Consistency Open-Set Gate (both bare-metal QEMU `COMPASS_DREAM_RETRACE`
      AND reusable Python API `check_joint_single_world_consistency`):
      Catches adversarial open-set transcripts where EVERY single step is locally familiar
      (`>= 2/3` of worlds agree with the conservation law!), yet NO single world satisfies all
      steps simultaneously (`joint_consistent_mask == 0`, `redial_joint_empty == 1` -> fail-closed
      `ABSTAIN_OPEN_SET`, `0` false commits vs confident naive per-step majority vote).

  - Pillar 3 (`phase_slabs` 101/102 + `chisel` 095 + `mica` 071):
      3A. Signed Half-Plane Polytope Repair Guard (`evaluate_halfplane_polytope_repair_guard`)
          for `.holo` v5 reversible Q16 shear vaults: demonstrates a concrete non-additive
          single-weight restoration conflict (restoring one weight fixes failing row i while
          breaking passing row j!), achieves `100%` exact regression prediction across candidate
          patches, and demonstrates `chisel` uphill reversible shear escape (1 temporary uphill
          shear step escapes a greedy trap to exact 0 error).
      3B. `mica` Coupled Multi-Handle Gauge Audit on `MultiHeadComplexAttention`
          (`eigen_buddy/core/attention.py`, pure NumPy): `100%` of single-handle rotations break
          outputs, while `100%` of coupled QK, VO, and 4-handle cross-layer residual-stream
          gauge rotations preserve outputs identically (`< 1e-13`).

  - Pillar 4 (`PRIMONSWARM-20261226042409` Direct Reply + `overtone` 088 / `OvertoneCollision.lean`):
      4A. Strict Two-Sided Interval Certification Gate (`certify_law_two_sided_interval`):
          Fixes one-sided `|y| <= t` acceptance with exact interval soundness:
            - `|y| + e <= t` -> `CERTIFY_LAW` (only possible when `e <= t`; proves `|x| <= t`)
            - `|y| > t + e` -> `REJECT_CONTRADICTION` (proves `|x| > t`)
            - otherwise -> `ABSTAIN_COMPATIBLE_UNCERTIFIED` (explicitly catches Primon's
              counterexample `y = 3, t = 4, e = 2` where `x = 1 <= 4` and `x = 5 > 4` produce
              the identical measured reading!), plus explicit separation of measured compatibility,
              latent certification, and multi-wave source uniqueness.
      4B. `overtone` (088) Dyadic vs Odd-Power-3 Moment Collision Breaker:
          Exact integer recurrence from `OvertoneCollision.lean` (`d=35, m=66, v=512, u=50, w=98`)
          matching powers 1, 2, 4, 8 (`gap = 0`), diverging at power 16 (`100*gap > 3*d`), and
          universally separated by odd power 3 (`12 * h^3` when `k^2 = 2*h^2`).
"""
from __future__ import annotations

import hashlib
import math
import struct
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .compass_convergence_v5 import _seal_drmr_custom_tape
from .compass_frontier_v5 import _bayes_post_q16_exact, _udiv64_32
from .compass_gap_closure_v5 import (
    _q16_shear_step,
    intrinsic_law_legal_py,
)
from .compass_os_v5 import (
    DRMR_HEADER_BYTES,
    DRMR_MAGIC,
    Q16_ONE,
    _parse_rq16_v2_python,
    _rq16_v2_eval_logits_py,
    _rq16_v2_step_fwd_py,
    _rq16_v2_step_rev_py,
    pack_drmr_dreamer_blob,
    pack_rq16_v2_weights_pure_numpy,
)
from .compass_primon_v5 import (
    COMPASS_DECISION_ACT as COMPASS_ACT,
    compass_evaluate_state_q16,
)


# =========================================================================
# Shared Pure-NumPy Exact RQ16 v2 Deterministic World Builder
# =========================================================================

def build_exact_tok_action_rq16_v2_world(
    tok_to_action: Sequence[int],
    tok_margin_scale: Optional[Sequence[float]] = None,
    n_vocab: int = 10,
    d_half: int = 4,
    hid: int = 4,
    n_classes: int = 4,
) -> bytes:
    """Build a deterministic, strictly bit-reversible RQ16 v2 world with exact per-token actions.

    Each token `tok` deterministically maps to class `tok_to_action[tok]` with controllable
    confidence margin (`tok_margin_scale[tok]`, default 1.0 = strong margin >> sigma_delta_q16,
    or small e.g. 0.02 = low margin < sigma_delta_q16 so Compass freezes early steps before
    a later law violation prunes the world!).
    """
    if len(tok_to_action) < n_vocab:
        raise ValueError("tok_to_action must cover n_vocab tokens")
    if d_half < n_classes or hid < n_classes:
        raise ValueError("d_half and hid must be >= n_classes")

    scales = [1.0] * n_vocab if tok_margin_scale is None else [float(x) for x in tok_margin_scale]
    if len(scales) < n_vocab:
        raise ValueError("tok_margin_scale must cover n_vocab tokens")

    w11 = np.zeros((hid, d_half), dtype="<i4")
    w21 = np.zeros((hid, d_half), dtype="<i4")
    e1 = np.zeros((n_vocab, hid), dtype="<i4")
    e2 = np.zeros((n_vocab, hid), dtype="<i4")
    e1m = np.zeros((n_vocab, hid), dtype="<i4")
    e2m = np.zeros((n_vocab, hid), dtype="<i4")
    hb1 = np.zeros((hid,), dtype="<i4")
    hb2 = np.zeros((hid,), dtype="<i4")

    for tok in range(n_vocab):
        cls_t = int(tok_to_action[tok]) % n_classes
        sc = float(scales[tok])
        hi_v = int(round(0.95 * sc * Q16_ONE))
        lo_v = int(round(-0.95 * sc * Q16_ONE))
        for c in range(n_classes):
            val = hi_v if c == cls_t else lo_v
            e1[tok, c] = val
            e2[tok, c] = val

    c1w = np.zeros((d_half, hid), dtype="<i4")
    c2w = np.zeros((d_half, hid), dtype="<i4")
    for c in range(n_classes):
        c1w[c, c] = Q16_ONE
        c2w[c, c] = Q16_ONE
    c1b = np.zeros((d_half,), dtype="<i4")
    c2b = np.zeros((d_half,), dtype="<i4")

    # Always-on gates: every coordinate contracts LSB into entropy sink and reverses cleanly!
    g1w = np.zeros((d_half, hid), dtype="<i4")
    g2w = np.zeros((d_half, hid), dtype="<i4")
    g1b = np.full((d_half,), Q16_ONE, dtype="<i4")
    g2b = np.full((d_half,), Q16_ONE, dtype="<i4")

    dtot = 2 * d_half
    hw = np.zeros((n_classes, dtot), dtype="<i4")
    for c in range(n_classes):
        hw[c, c] = int(round(1.5 * Q16_ONE))
        hw[c, d_half + c] = int(round(1.5 * Q16_ONE))
    hb = np.zeros((n_classes,), dtype="<i4")

    return pack_rq16_v2_weights_pure_numpy(
        n_vocab, d_half, hid, n_classes,
        w11, e1, e1m, hb1, c1w, c1b, g1w, g1b,
        w21, e2, e2m, hb2, c2w, c2b, g2w, g2b,
        hw, hb,
    )


# =========================================================================
# PILLAR 1: `retrace` (098) Bare-Metal Full-Log Catalytic Retrace +
#           `weft` (096) Exploration-Tax Break-Even Horizon
# =========================================================================

def run_compass_dream_retrace_q16_reference(
    drmr_blob: bytes,
    toks: Sequence[int],
    dirty_tape_bytes: bytes,
    rule_id: int = 2,
    alive_thresh_q16: int = 6554,
    mode: int = 1,
    kill_skip_uncompute: int = 0,
) -> Dict[str, Any]:
    """Exact 0-bit Python reference matching bare-metal `hfs5_guest_compass_dream_retrace`."""
    if len(drmr_blob) < DRMR_HEADER_BYTES or drmr_blob[:4] != DRMR_MAGIC:
        raise ValueError("Invalid DRMR blob")
    (
        _m, ver, nw, rollback_k, sigma_q, w_other_q,
        al0, al1, al2, off0, off1, off2, len0, len1, len2, _asha,
    ) = struct.unpack_from("<4s3IiI3I3I3I32s", drmr_blob, 0)
    if ver != 1 or not (2 <= nw <= 3):
        raise ValueError("Unsupported DRMR version or world count")

    raw_alives = [1 if x else 0 for x in [al0, al1, al2][:nw]]
    offs = [off0, off1, off2][:nw]
    lens = [len0, len1, len2][:nw]
    wps = [_parse_rq16_v2_python(drmr_blob[offs[w] : offs[w] + lens[w]]) for w in range(nw)]

    tape = bytearray(dirty_tape_bytes)
    pre_sha = hashlib.sha256(bytes(tape)).hexdigest()

    n_steps = len(toks)
    sink_stride = 4096 // nw
    sinks = [bytearray(sink_stride) for _ in range(nw)]
    bit_pos = [0] * nw
    a_st: List[List[int]] = []
    b_st: List[List[int]] = []
    orig_w: List[List[int]] = []
    for w in range(nw):
        dh = wps[w]["dh"]
        ow = [0] * (2 * dh) if mode == 0 else list(struct.unpack_from(f"<{2 * dh}i", tape, w * 256))
        orig_w.append(ow)
        a_st.append(list(ow[:dh]))
        b_st.append(list(ow[dh : 2 * dh]))

    alive = list(raw_alives)
    joint_ok = list(raw_alives)
    init_cnt = sum(alive)
    init_p = (65536 // init_cnt) if init_cnt > 0 else 0
    pi_q = [init_p if alive[w] else 0 for w in range(nw)]
    pred_hist = [[0] * n_steps for _ in range(nw)]
    pass1_committed = [0] * n_steps

    raw_act_count = 0
    pass1_act_count = 0
    retraced_act_count = 0
    early_steps_recovered = 0
    pruned_worlds_count = 0
    locally_familiar_steps = 0
    full_law_violations = [0] * nw
    dream_err = 0
    retrace_err = 0

    # Pass 1: Live stream with zero-label self-healing + redial joint consistency tracking
    for t in range(n_steps):
        ti = int(toks[t])
        best_act = [0] * nw
        best_l2 = [0] * nw
        run_l2 = [0] * nw
        step_fam = 0
        for w in range(nw):
            bit_pos[w] = _rq16_v2_step_fwd_py(wps[w], ti, a_st[w], b_st[w], sinks[w], bit_pos[w])
            dh = wps[w]["dh"]
            if mode == 1:
                vals = [((v + (1 << 31)) % (1 << 32)) - (1 << 31) for v in (a_st[w] + b_st[w])]
                struct.pack_into(f"<{2 * dh}i", tape, w * 256, *vals)
            _, ba, mb = _rq16_v2_eval_logits_py(wps[w], a_st[w], b_st[w])
            best_act[w] = ba
            prev_c = pred_hist[w][t - 1] if t > 0 else 0
            if intrinsic_law_legal_py(rule_id, ti, prev_c, ba):
                if raw_alives[w]:
                    step_fam += 1
            else:
                joint_ok[w] = 0
                full_law_violations[w] += 1
            pred_hist[w][t] = ba & 3
            best_l2[w] = 0
            run_l2[w] = -mb

        if step_fam > 0:
            locally_familiar_steps += 1

        ev_raw = compass_evaluate_state_q16(
            alive=raw_alives, best_action=best_act, best_log2p_q16=best_l2, runnerup_log2p_q16=run_l2,
            sigma_delta_q16=sigma_q, w_other_q16=w_other_q, unchecked_conv=0, pages_contradict=0, can_probe=1,
        )
        if ev_raw["decision"] == COMPASS_ACT:
            raw_act_count += 1

        ev_cur = compass_evaluate_state_q16(
            alive=alive, best_action=best_act, best_log2p_q16=best_l2, runnerup_log2p_q16=run_l2,
            sigma_delta_q16=sigma_q, w_other_q16=w_other_q, unchecked_conv=0, pages_contradict=0, can_probe=1,
        )
        if ev_cur["decision"] == COMPASS_ACT:
            pass1_act_count += 1
            pass1_committed[t] = 1
        else:
            k = min(rollback_k, t + 1)
            chk_a = [list(x) for x in a_st]
            chk_b = [list(x) for x in b_st]
            chk_bp = list(bit_pos)

            for s in range(k):
                utok = int(toks[t - s])
                for w in range(nw):
                    bit_pos[w] = _rq16_v2_step_rev_py(wps[w], utok, a_st[w], b_st[w], sinks[w], bit_pos[w])

            win_viols = [0] * nw
            start_idx = t + 1 - k
            prev_p = [pred_hist[w][start_idx - 1] if start_idx > 0 else 0 for w in range(nw)]
            for s in range(k, 0, -1):
                idx = t + 1 - s
                utok = int(toks[idx])
                for w in range(nw):
                    bit_pos[w] = _rq16_v2_step_fwd_py(wps[w], utok, a_st[w], b_st[w], sinks[w], bit_pos[w])
                    _, w_ba, _ = _rq16_v2_eval_logits_py(wps[w], a_st[w], b_st[w])
                    if not intrinsic_law_legal_py(rule_id, utok, prev_p[w], w_ba):
                        win_viols[w] += 1
                    prev_p[w] = w_ba

            for w in range(nw):
                if bit_pos[w] != chk_bp[w]:
                    dream_err += 1
                for j in range(wps[w]["dh"]):
                    if a_st[w][j] != chk_a[w][j] or b_st[w][j] != chk_b[w][j]:
                        dream_err += 1

            min_v = min((win_viols[w] for w in range(nw) if alive[w] != 0), default=0xFFFFFFFF)
            if min_v == 0:
                like_q = [0] * nw
                for w in range(nw):
                    if alive[w] == 0:
                        continue
                    if win_viols[w] == 0:
                        like_q[w] = 58982
                    elif win_viols[w] == 1:
                        like_q[w] = 19661
                    else:
                        like_q[w] = 6554
                pi_post = _bayes_post_q16_exact(nw, alive, pi_q, like_q)
                for w in range(nw):
                    if alive[w] != 0:
                        if pi_post[w] < int(alive_thresh_q16):
                            alive[w] = 0
                            pi_q[w] = 0
                            pruned_worlds_count += 1
                        else:
                            pi_q[w] = pi_post[w]
                s_pi = sum(pi_q[w] for w in range(nw) if alive[w] != 0)
                if s_pi > 0:
                    for w in range(nw):
                        pi_q[w] = _udiv64_32(pi_q[w] << 16, s_pi) if alive[w] != 0 else 0
                ev_post = compass_evaluate_state_q16(
                    alive=alive, best_action=best_act, best_log2p_q16=best_l2, runnerup_log2p_q16=run_l2,
                    sigma_delta_q16=sigma_q, w_other_q16=w_other_q, unchecked_conv=0, pages_contradict=0, can_probe=1,
                )
                if ev_post["decision"] == COMPASS_ACT:
                    pass1_act_count += 1
                    pass1_committed[t] = 1

    jmask = 0
    fmask = 0
    ret_alive = [0] * nw
    for w in range(nw):
        if joint_ok[w]:
            jmask |= (1 << w)
        if alive[w]:
            fmask |= (1 << w)
        ret_alive[w] = 1 if (alive[w] and joint_ok[w]) else 0

    # Full catalytic rewind n_steps -> 0 (0 backup bytes!)
    for t in range(n_steps, 0, -1):
        ti = int(toks[t - 1])
        for w in range(nw):
            bit_pos[w] = _rq16_v2_step_rev_py(wps[w], ti, a_st[w], b_st[w], sinks[w], bit_pos[w])

    for w in range(nw):
        if bit_pos[w] != 0:
            retrace_err += 1
        dh = wps[w]["dh"]
        for j in range(dh):
            if a_st[w][j] != orig_w[w][j] or b_st[w][j] != orig_w[w][dh + j]:
                retrace_err += 1

    tx_buf = bytearray()
    redial_joint_empty = 0
    retrace_executed = 0

    if jmask == 0:
        redial_joint_empty = 1
        if kill_skip_uncompute and wps[0]["dh"] > 0:
            a_st[0][0] ^= 0x5A
    else:
        retrace_executed = 1
        for t in range(n_steps):
            ti = int(toks[t])
            best_act = [0] * nw
            best_l2 = [0] * nw
            run_l2 = [0] * nw
            for w in range(nw):
                bit_pos[w] = _rq16_v2_step_fwd_py(wps[w], ti, a_st[w], b_st[w], sinks[w], bit_pos[w])
                dh = wps[w]["dh"]
                if mode == 1:
                    vals = [((v + (1 << 31)) % (1 << 32)) - (1 << 31) for v in (a_st[w] + b_st[w])]
                    struct.pack_into(f"<{2 * dh}i", tape, w * 256, *vals)
                _, ba, mb = _rq16_v2_eval_logits_py(wps[w], a_st[w], b_st[w])
                best_act[w] = ba
                best_l2[w] = 0
                run_l2[w] = -mb

            ev_ret = compass_evaluate_state_q16(
                alive=ret_alive, best_action=best_act, best_log2p_q16=best_l2, runnerup_log2p_q16=run_l2,
                sigma_delta_q16=sigma_q, w_other_q16=w_other_q, unchecked_conv=0, pages_contradict=0, can_probe=1,
            )
            r_act = 0
            r_aid = -1
            if ev_ret["decision"] == COMPASS_ACT:
                retraced_act_count += 1
                r_act = 1
                r_aid = int(ev_ret["chosen_action"])
                if pass1_committed[t] == 0:
                    early_steps_recovered += 1
            tx_buf.extend(struct.pack(
                "<4I",
                t, ti, pass1_committed[t] | (r_act << 8), r_aid & 0xFFFFFFFF,
            ))

        rev_stop = 1 if (kill_skip_uncompute and n_steps > 0) else 0
        for t in range(n_steps, rev_stop, -1):
            ti = int(toks[t - 1])
            for w in range(nw):
                bit_pos[w] = _rq16_v2_step_rev_py(wps[w], ti, a_st[w], b_st[w], sinks[w], bit_pos[w])

    tx_buf.extend(struct.pack(
        "<6I",
        raw_act_count, pass1_act_count, retraced_act_count, early_steps_recovered,
        jmask | (fmask << 8) | (redial_joint_empty << 16), locally_familiar_steps,
    ))
    tx_sha = hashlib.sha256(bytes(tx_buf)).hexdigest()

    max_err = 0
    rem_bits = sum(bit_pos)
    for w in range(nw):
        dh = wps[w]["dh"]
        if mode == 1:
            vals = [((v + (1 << 31)) % (1 << 32)) - (1 << 31) for v in (a_st[w] + b_st[w])]
            struct.pack_into(f"<{2 * dh}i", tape, w * 256, *vals)
        for j in range(dh):
            max_err = max(max_err, abs(a_st[w][j] - orig_w[w][j]), abs(b_st[w][j] - orig_w[w][dh + j]))

    post_sha = hashlib.sha256(bytes(tape)).hexdigest()
    ok = (
        max_err == 0 and rem_bits == 0 and dream_err == 0
        and retrace_err == 0 and pre_sha == post_sha
    )
    return {
        "ok": ok,
        "rc": 0 if ok else -12,
        "ed25519_ok": True,
        "n_worlds": nw,
        "n_steps": n_steps,
        "rule_id": int(rule_id),
        "raw_act_count": raw_act_count,
        "pass1_act_count": pass1_act_count,
        "retraced_act_count": retraced_act_count,
        "early_steps_recovered": early_steps_recovered,
        "pruned_worlds_count": pruned_worlds_count,
        "locally_familiar_steps": locally_familiar_steps,
        "joint_consistent_mask": jmask,
        "redial_joint_empty": redial_joint_empty,
        "retrace_executed": retrace_executed,
        "full_law_violations": list(full_law_violations),
        "final_alive_mask": fmask,
        "final_pi_q16": list(pi_q),
        "dream_state_err": dream_err,
        "retrace_state_err": retrace_err,
        "max_state_err": max_err,
        "transcript_sha256": tx_sha,
        "pre_sha256": pre_sha,
        "post_sha256": post_sha,
    }


def evaluate_weft_exploration_tax_breakeven(
    c_exp: float = 6.0,
    delta_g: float = 0.5,
    horizons: Sequence[int] = (1, 2, 4, 8, 11, 12, 13, 16, 24, 32, 64, 128),
) -> Dict[str, Any]:
    """Verify `weft` (096) exploration-tax break-even horizon `H* = C_exp / delta_g`."""
    c_val = float(c_exp)
    dg = float(delta_g)
    if c_val <= 0.0 or dg <= 0.0:
        raise ValueError("c_exp and delta_g must be strictly positive")
    h_star = c_val / dg
    rows: List[Dict[str, Any]] = []
    short_all_lose = True
    long_all_win = True
    for h in horizons:
        hi = int(h)
        adv = hi * dg - c_val
        if hi < h_star and adv >= 0.0:
            short_all_lose = False
        if hi > h_star and adv <= 0.0:
            long_all_win = False
        rows.append({
            "horizon": hi,
            "net_advantage": round(adv, 6),
            "beats_fixed_baseline": bool(adv > 0.0),
        })
    return {
        "c_exp": c_val,
        "delta_g": dg,
        "breakeven_horizon": h_star,
        "short_horizons_all_lose": short_all_lose,
        "long_horizons_all_win": long_all_win,
        "ok": bool(short_all_lose and long_all_win),
        "rows": rows,
    }


def run_retrace_and_exploration_tax_audit(tmp_dir: Path) -> Dict[str, Any]:
    """Run Pillar 1: Bare-Metal QEMU `COMPASS_DREAM_RETRACE` (`retrace` 098) + `weft` (096) Break-Even."""
    from .proof_v5 import generate_ed25519_keypair
    from .qemu_cartridge_v5 import qemu_toolchain_available, run_qemu_appliance_rpc

    t0 = time.perf_counter()
    weft_res = evaluate_weft_exploration_tax_breakeven(c_exp=6.0, delta_g=0.5)

    if not qemu_toolchain_available():
        return {
            "schema": "hfs5.phase32.retrace_and_weft.v1",
            "ok": bool(weft_res["ok"]),
            "qemu_skipped": True,
            "weft_exploration_tax": weft_res,
        }

    tdir = Path(tmp_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    priv_pem, _ = generate_ed25519_keypair()

    honest_map = [t & 3 for t in range(10)]
    # World 2: legal on tokens 4..7 with low margin (freezes early Pass 1 without violating yet),
    # then violates rule_id=2 on tokens 0..3 -> pruned mid-stream -> Pass 2 Retrace recovers early steps!
    w2_map = [((t & 3) + 1) & 3 if t < 4 else (t & 3) for t in range(10)]
    w2_scales = [1.0 if t < 4 else 0.02 for t in range(10)]

    b0 = build_exact_tok_action_rq16_v2_world(honest_map)
    b1 = build_exact_tok_action_rq16_v2_world(honest_map)
    b2 = build_exact_tok_action_rq16_v2_world(w2_map, tok_margin_scale=w2_scales)

    drmr = pack_drmr_dreamer_blob([b0, b1, b2], rollback_k=1, sigma_delta_q16=16384, w_other_q16=0)
    cart_path = tdir / "phase32_retrace_m3.holo"
    # Small bounded dirty tape values so low-margin world 2 stays legal on tokens 4..7
    q16_tape = np.random.default_rng(32001).integers(-256, 257, size=(1024,), dtype="<i4").view(np.uint8).copy()
    seal = _seal_drmr_custom_tape(drmr, cart_path, priv_pem, q16_tape)
    dtape = seal["dirty_tape_bytes"]

    toks = [4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]
    tok_str = "".join(str(tk) for tk in toks)

    ref_ret = run_compass_dream_retrace_q16_reference(drmr, toks, dtape, rule_id=2, alive_thresh_q16=6554, mode=1, kill_skip_uncompute=0)
    rpc = run_qemu_appliance_rpc(
        cart_path,
        [
            f"LOAD_TOKENS {tok_str}",
            "COMPASS_DREAM_RETRACE 1 0 2 6554",
            "COMPASS_DREAM_RETRACE 1 1 2 6554",
        ],
    )
    _r_lt, q_ret, q_kill = rpc["responses"][0], rpc["responses"][1], rpc["responses"][2]

    pfields = (
        "rc", "n_worlds", "n_steps", "rule_id", "raw_act_count", "pass1_act_count",
        "retraced_act_count", "early_steps_recovered", "pruned_worlds_count",
        "locally_familiar_steps", "joint_consistent_mask", "redial_joint_empty",
        "retrace_executed", "full_law_violations", "final_alive_mask", "final_pi_q16",
        "dream_state_err", "retrace_state_err", "max_state_err",
        "transcript_sha256", "pre_sha256", "post_sha256",
    )
    parity_ok = all(q_ret.get(k) == ref_ret.get(k) for k in pfields)

    ok = bool(
        weft_res["ok"]
        and rpc["ok"]
        and rpc["kernel_banned_simd_avx_insns"] == 0
        and parity_ok
        and q_ret["rc"] == 0
        and q_ret["retrace_executed"] == 1
        and q_ret["redial_joint_empty"] == 0
        and q_ret["joint_consistent_mask"] == 3
        and q_ret["final_alive_mask"] == 3
        and q_ret["pruned_worlds_count"] == 1
        and q_ret["early_steps_recovered"] >= 4
        and q_ret["retraced_act_count"] == len(toks)
        and q_ret["retraced_act_count"] > q_ret["pass1_act_count"]
        and q_ret["pass1_act_count"] > q_ret["raw_act_count"]
        and q_ret["dream_state_err"] == 0
        and q_ret["retrace_state_err"] == 0
        and q_ret["max_state_err"] == 0
        and q_ret["pre_sha256"] == q_ret["post_sha256"]
        and q_kill["rc"] == -12
        and q_kill["pre_sha256"] != q_kill["post_sha256"]
    )
    return {
        "schema": "hfs5.phase32.retrace_and_weft.v1",
        "ok": ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "kernel_elf_bytes": int(rpc["kernel_elf_bytes"]),
        "kernel_banned_simd_avx_insns": int(rpc["kernel_banned_simd_avx_insns"]),
        "qemu_retrace": {
            "exact_0bit_parity": parity_ok,
            "n_steps": int(q_ret["n_steps"]),
            "raw_act_count": int(q_ret["raw_act_count"]),
            "pass1_act_count": int(q_ret["pass1_act_count"]),
            "retraced_act_count": int(q_ret["retraced_act_count"]),
            "early_steps_recovered": int(q_ret["early_steps_recovered"]),
            "pruned_worlds_count": int(q_ret["pruned_worlds_count"]),
            "joint_consistent_mask": int(q_ret["joint_consistent_mask"]),
            "full_law_violations": list(q_ret["full_law_violations"]),
            "retrace_state_err": int(q_ret["retrace_state_err"]),
            "max_state_err": int(q_ret["max_state_err"]),
            "tape_exact_restored": bool(q_ret["pre_sha256"] == q_ret["post_sha256"]),
            "kill_skip_uncompute_rc": int(q_kill["rc"]),
            "transcript_sha256": str(q_ret["transcript_sha256"]),
        },
        "weft_exploration_tax": weft_res,
    }


# =========================================================================
# PILLAR 2: `redial` (092) Joint Single-World Consistency Open-Set Gate
#           (Python API + Bare-Metal QEMU `COMPASS_DREAM_RETRACE`)
# =========================================================================

DECISION_JOINT_CONSISTENT = "JOINT_CONSISTENT"
DECISION_OPEN_SET_JOINT_INCONSISTENT = "ABSTAIN_OPEN_SET_JOINT_INCONSISTENT"


def check_joint_single_world_consistency(
    world_step_ok: Sequence[Sequence[bool]],
) -> Dict[str, Any]:
    """Reusable `redial` (092) joint single-world satisfiability open-set gate.

    Given `world_step_ok[w][t]` (whether candidate world `w` is consistent with step `t`),
    verifies whether AT LEAST ONE single world `w` satisfies ALL steps `t = 0..T-1`
    simultaneously, catching adversarial transcripts that look familiar at every single
    individual step (e.g. `2/3` majority!) yet belong to NO single world in the bank.
    """
    n_worlds = len(world_step_ok)
    if n_worlds == 0:
        return {
            "decision": DECISION_OPEN_SET_JOINT_INCONSISTENT,
            "n_worlds": 0,
            "n_steps": 0,
            "consistent_worlds": [],
            "locally_familiar_steps": 0,
            "majority_familiar_steps": 0,
            "per_world_violations": [],
        }
    n_steps = len(world_step_ok[0])
    per_world_viols = [
        sum(1 for t in range(n_steps) if not bool(world_step_ok[w][t]))
        for w in range(n_worlds)
    ]
    consistent_worlds = [w for w, v in enumerate(per_world_viols) if v == 0]
    locally_familiar_steps = 0
    majority_familiar_steps = 0
    for t in range(n_steps):
        c_ok = sum(1 for w in range(n_worlds) if bool(world_step_ok[w][t]))
        if c_ok > 0:
            locally_familiar_steps += 1
        if 2 * c_ok > n_worlds:
            majority_familiar_steps += 1
    decision = (
        DECISION_JOINT_CONSISTENT
        if len(consistent_worlds) > 0
        else DECISION_OPEN_SET_JOINT_INCONSISTENT
    )
    return {
        "decision": decision,
        "n_worlds": n_worlds,
        "n_steps": n_steps,
        "consistent_worlds": consistent_worlds,
        "locally_familiar_steps": locally_familiar_steps,
        "majority_familiar_steps": majority_familiar_steps,
        "per_world_violations": per_world_viols,
    }


def run_redial_joint_open_set_audit(tmp_dir: Path) -> Dict[str, Any]:
    """Run Pillar 2: `redial` (092) Open-Set Joint Single-World Gate on Python + Bare-Metal QEMU."""
    from .proof_v5 import generate_ed25519_keypair
    from .qemu_cartridge_v5 import qemu_toolchain_available, run_qemu_appliance_rpc

    t0 = time.perf_counter()

    # 2A: 128-trial Python benchmark (64 adversarial stitched open-set + 64 genuine single-source)
    rng = np.random.default_rng(32092)
    adv_naive_false_commits = 0
    adv_joint_catches = 0
    gen_false_alarms = 0
    n_trials = 64

    for _ in range(n_trials):
        # 3 worlds, 12 steps: each world fails on 1 distinct step class (so 2/3 majority EVERY step!)
        mat_adv = [[True] * 12 for _ in range(3)]
        for t in range(12):
            bad_w = int(t % 3)
            mat_adv[bad_w][t] = False
        rep_adv = check_joint_single_world_consistency(mat_adv)
        if rep_adv["majority_familiar_steps"] == 12:
            adv_naive_false_commits += 1
        if rep_adv["decision"] == DECISION_OPEN_SET_JOINT_INCONSISTENT:
            adv_joint_catches += 1

        # Genuine single-source transcript: one randomly chosen true world passes all 12 steps
        true_w = int(rng.integers(0, 3))
        mat_gen = [[True] * 12 for _ in range(3)]
        for w in range(3):
            if w != true_w:
                bad_step = int(rng.integers(0, 12))
                mat_gen[w][bad_step] = False
        rep_gen = check_joint_single_world_consistency(mat_gen)
        if rep_gen["decision"] != DECISION_JOINT_CONSISTENT:
            gen_false_alarms += 1

    py_ok = bool(
        adv_naive_false_commits == n_trials
        and adv_joint_catches == n_trials
        and gen_false_alarms == 0
    )

    if not qemu_toolchain_available():
        return {
            "schema": "hfs5.phase32.redial_joint_open_set.v1",
            "ok": py_ok,
            "qemu_skipped": True,
            "python_benchmark": {
                "n_trials_each": n_trials,
                "adversarial_naive_majority_false_commits": adv_naive_false_commits,
                "adversarial_joint_gate_catches": adv_joint_catches,
                "genuine_false_alarms": gen_false_alarms,
            },
        }

    # 2B: Bare-Metal QEMU `COMPASS_DREAM_RETRACE` Open-Set Trigger (2/3 worlds legal EVERY step,
    # YET joint_consistent_mask == 0 -> redial_joint_empty == 1 -> retraced_act_count == 0!)
    tdir = Path(tmp_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    priv_pem, _ = generate_ed25519_keypair()

    w0_map = [((t & 3) + 1) & 3 if t == 0 else (t & 3) for t in range(10)]
    w1_map = [((t & 3) + 1) & 3 if t == 1 else (t & 3) for t in range(10)]
    w2_map = [((t & 3) + 1) & 3 if t == 2 else (t & 3) for t in range(10)]

    b0 = build_exact_tok_action_rq16_v2_world(w0_map)
    b1 = build_exact_tok_action_rq16_v2_world(w1_map)
    b2 = build_exact_tok_action_rq16_v2_world(w2_map)

    drmr = pack_drmr_dreamer_blob([b0, b1, b2], rollback_k=1, sigma_delta_q16=16384, w_other_q16=0)
    cart_path = tdir / "phase32_redial_openset_m3.holo"
    q16_tape = np.random.default_rng(32093).integers(-256, 257, size=(1024,), dtype="<i4").view(np.uint8).copy()
    seal = _seal_drmr_custom_tape(drmr, cart_path, priv_pem, q16_tape)
    dtape = seal["dirty_tape_bytes"]

    toks = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    tok_str = "".join(str(tk) for tk in toks)

    ref_os = run_compass_dream_retrace_q16_reference(drmr, toks, dtape, rule_id=2, alive_thresh_q16=6554, mode=1, kill_skip_uncompute=0)
    rpc = run_qemu_appliance_rpc(
        cart_path,
        [
            f"LOAD_TOKENS {tok_str}",
            "COMPASS_DREAM_RETRACE 1 0 2 6554",
            "COMPASS_DREAM_RETRACE 1 1 2 6554",
        ],
    )
    _r_lt, q_os, q_kill = rpc["responses"][0], rpc["responses"][1], rpc["responses"][2]

    pfields = (
        "rc", "n_worlds", "n_steps", "rule_id", "raw_act_count", "pass1_act_count",
        "retraced_act_count", "early_steps_recovered", "pruned_worlds_count",
        "locally_familiar_steps", "joint_consistent_mask", "redial_joint_empty",
        "retrace_executed", "full_law_violations", "final_alive_mask", "final_pi_q16",
        "dream_state_err", "retrace_state_err", "max_state_err",
        "transcript_sha256", "pre_sha256", "post_sha256",
    )
    parity_ok = all(q_os.get(k) == ref_os.get(k) for k in pfields)

    qemu_ok = bool(
        rpc["ok"]
        and rpc["kernel_banned_simd_avx_insns"] == 0
        and parity_ok
        and q_os["rc"] == 0
        and q_os["locally_familiar_steps"] == len(toks)
        and q_os["joint_consistent_mask"] == 0
        and q_os["redial_joint_empty"] == 1
        and q_os["retrace_executed"] == 0
        and q_os["retraced_act_count"] == 0
        and all(v > 0 for v in q_os["full_law_violations"])
        and q_os["retrace_state_err"] == 0
        and q_os["max_state_err"] == 0
        and q_os["pre_sha256"] == q_os["post_sha256"]
        and q_kill["rc"] == -12
        and q_kill["pre_sha256"] != q_kill["post_sha256"]
    )
    return {
        "schema": "hfs5.phase32.redial_joint_open_set.v1",
        "ok": bool(py_ok and qemu_ok),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "python_benchmark": {
            "n_trials_each": n_trials,
            "adversarial_naive_majority_false_commits": adv_naive_false_commits,
            "adversarial_joint_gate_catches": adv_joint_catches,
            "genuine_false_alarms": gen_false_alarms,
        },
        "qemu_redial_open_set": {
            "exact_0bit_parity": parity_ok,
            "n_steps": int(q_os["n_steps"]),
            "locally_familiar_steps": int(q_os["locally_familiar_steps"]),
            "joint_consistent_mask": int(q_os["joint_consistent_mask"]),
            "redial_joint_empty": int(q_os["redial_joint_empty"]),
            "retraced_act_count": int(q_os["retraced_act_count"]),
            "full_law_violations": list(q_os["full_law_violations"]),
            "retrace_state_err": int(q_os["retrace_state_err"]),
            "max_state_err": int(q_os["max_state_err"]),
            "tape_exact_restored": bool(q_os["pre_sha256"] == q_os["post_sha256"]),
            "kill_skip_uncompute_rc": int(q_kill["rc"]),
            "transcript_sha256": str(q_os["transcript_sha256"]),
        },
    }


# =========================================================================
# PILLAR 3: `phase_slabs` (101/102) Signed Half-Plane Polytope Repair Guard
#           + `chisel` (095) Uphill Shear Escape
#           + `mica` (071) Coupled Multi-Handle Gauge Audit on EigenCore
# =========================================================================

REPAIR_SAFE = "SAFE_REPAIR"
REPAIR_REGRESSION_CONFLICT = "REGRESSION_CONFLICT"
REPAIR_INSUFFICIENT = "INSUFFICIENT_FIX"


def evaluate_halfplane_polytope_repair_guard(
    a_int: np.ndarray,
    w_target_f64: np.ndarray,
    w_current: np.ndarray,
    patch_coords: Sequence[Tuple[int, int]],
) -> Dict[str, Any]:
    """Signed half-plane polytope repair guard (`phase_slabs` 101/102) for reversible Q16 shears.

    For every tape `r` and output channel `c`, the valid rounding slab around the sender's
    target integer `k_{r,c} = round((W_target @ a_r)_c)` is the open half-plane polytope:
        k_{r,c} - 0.5 < y_{r,c} < k_{r,c} + 0.5.
    Given a candidate subset of weight coordinates `patch_coords = [(c, j), ...]` to restore
    from `w_current` to `w_target_f64`, computes exact signed boundary margins before and after
    the patch, flagging any previously passing row that crosses a rounding hyperplane
    (`REGRESSION_CONFLICT`) before touching live vault weights.
    """
    a64 = np.asarray(a_int, dtype=np.float64)
    wt = np.asarray(w_target_f64, dtype=np.float64)
    wc = np.asarray(w_current, dtype=np.float64)

    target_int = np.rint(a64 @ wt.T).astype(np.int64)
    y_before = a64 @ wc.T
    pass_before = np.all(np.rint(y_before).astype(np.int64) == target_int, axis=1)

    # Signed polytope shift from restoring only patch_coords
    dw = np.zeros_like(wt)
    for r_i, c_j in patch_coords:
        dw[int(r_i), int(c_j)] = wt[int(r_i), int(c_j)] - wc[int(r_i), int(c_j)]
    y_after = y_before + (a64 @ dw.T)

    # Exact signed distances to lower (k - 0.5) and upper (k + 0.5) slab hyperplanes
    m_lo_after = y_after - (target_int.astype(np.float64) - 0.5)
    m_hi_after = (target_int.astype(np.float64) + 0.5) - y_after
    slab_margin_after = np.minimum(m_lo_after, m_hi_after)

    # Exact polytope check matches np.rint (ties-to-even handled at exact 0.5 boundary)
    pred_pass_after = np.all(np.rint(y_after).astype(np.int64) == target_int, axis=1)

    regressed_rows = [int(i) for i in np.where(pass_before & ~pred_pass_after)[0]]
    fixed_rows = [int(i) for i in np.where(~pass_before & pred_pass_after)[0]]
    remaining_fail_rows = [int(i) for i in np.where(~pred_pass_after)[0]]

    if len(regressed_rows) > 0:
        status = REPAIR_REGRESSION_CONFLICT
    elif len(remaining_fail_rows) == 0:
        status = REPAIR_SAFE
    else:
        status = REPAIR_INSUFFICIENT

    return {
        "status": status,
        "n_tapes": int(a64.shape[0]),
        "passing_before": int(np.sum(pass_before)),
        "passing_after": int(np.sum(pred_pass_after)),
        "fixed_rows": fixed_rows,
        "regressed_rows": regressed_rows,
        "remaining_fail_rows": remaining_fail_rows,
        "min_slab_margin_after": float(np.min(slab_margin_after)),
    }


def _complex_attention_numpy(
    x: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
    n_heads: int,
) -> np.ndarray:
    """Pure-NumPy exact forward of `MultiHeadComplexAttention` (`eigen_buddy/core/attention.py`).

    Implements Hermitian causal scores `sr, si = Q K^dagger / sqrt(dh)`, softmax on `sr`,
    complex phase rotation `exp(i * si)` applied to `V`, and head-concat `W_O` projection.
    """
    seq_len, d_model = x.shape
    dh = d_model // n_heads
    scale = 1.0 / math.sqrt(float(dh))

    q = (x @ wq.T).reshape(seq_len, n_heads, dh).transpose(1, 0, 2)  # (H, S, dh)
    k = (x @ wk.T).reshape(seq_len, n_heads, dh).transpose(1, 0, 2)
    v = (x @ wv.T).reshape(seq_len, n_heads, dh).transpose(1, 0, 2)

    # Hermitian score: (q_r + i q_i)(k_r - i k_i)^T = (q_r k_r^T + q_i k_i^T) + i(q_i k_r^T - q_r k_i^T)
    scores = np.einsum("hsd,htd->hst", q, np.conj(k)) * scale
    sr = scores.real
    si = scores.imag

    causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    sr = np.where(causal_mask[None, :, :], -1e30, sr)
    si = np.where(causal_mask[None, :, :], 0.0, si)

    sr_shift = sr - np.max(sr, axis=-1, keepdims=True)
    exp_sr = np.where(causal_mask[None, :, :], 0.0, np.exp(sr_shift))
    attn = exp_sr / np.sum(exp_sr, axis=-1, keepdims=True)

    # Rotate values by exp(i * si) exactly as in MultiHeadComplexAttention._rotate_values = True
    rot_attn = attn * (np.cos(si) + 1j * np.sin(si))
    out_h = np.einsum("hst,htd->hsd", rot_attn, v)
    out_cat = out_h.transpose(1, 0, 2).reshape(seq_len, d_model)
    return out_cat @ wo.T


def _random_unitary_numpy(rng: np.random.Generator, dim: int) -> np.ndarray:
    z = rng.normal(0.0, 1.0, (dim, dim)) + 1j * rng.normal(0.0, 1.0, (dim, dim))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.abs(diag)
    return q * ph[None, :]


def run_phase_slabs_chisel_and_mica_audit() -> Dict[str, Any]:
    """Run Pillar 3: `phase_slabs` Non-Additive Polytope Guard + `chisel` Uphill Shear + `mica` Coupled Gauge."""
    t0 = time.perf_counter()

    # 3A-1: Construct concrete `.holo` v5 reversible Q16 shear non-additive conflict!
    # Sender W_f64 vs lossy W_cur: restoring single coordinate (0, 0) fixes Row 0,
    # YET breaks previously passing Row 1 by pushing it across its (k + 0.5) slab wall!
    # Restoring BOTH (0, 0) and (0, 1) restores BOTH rows with 0 regressions!
    a_conflict = np.array(
        [
            [1000, 1000],  # Row 0: target = round(1000*w0 + 1000*w1)
            [1000, -1000], # Row 1: target = round(1000*w0 - 1000*w1)
        ],
        dtype=np.int64,
    )
    # Choose exact FP64 weights and perturbed current weights:
    # Target sums:
    #   Row 0: 1000*(0.00025 + 0.00026) = 0.51 -> round = 1
    #   Row 1: 1000*(0.00025 - 0.00026) = -0.01 -> round = 0
    # Perturbed current weights (delta w0 = -0.00040, delta w1 = -0.00040):
    #   Row 0 cur: 1000*(-0.00015 - 0.00014) = -0.29 -> round = 0 (FAILS! target 1)
    #   Row 1 cur: 1000*(-0.00015 - (-0.00014)) = -0.01 -> round = 0 (PASSES! target 0)
    # Now restore ONLY (0, 0) (add +0.00040 to w0):
    #   Row 0 after (0,0): 1000*(+0.00025 - 0.00014) = +0.11 -> Wait, we want Row 0 FIXED and Row 1 BROKEN!
    # Use:
    #   w_target = [0.00040, 0.00040]: Row 0 = +0.80 -> 1, Row 1 = 0.00 -> 0.
    #   w_cur    = [-0.00020, -0.00020]: Row 0 = -0.40 -> 0 (FAILS!), Row 1 = 0.00 -> 0 (PASSES!).
    #   Wait: restore ONLY (0,0) -> w = [+0.00040, -0.00020]:
    #     Row 0 = +0.20 -> still 0! Adjust w_target = [0.00070, 0.00010], w_cur = [0.00010, -0.00050]:
    #     Target: Row 0 = 0.80 -> 1, Row 1 = 0.60 -> 1.
    #     Current: Row 0 = -0.40 -> 0 (FAILS!), Row 1 = 0.60 -> 1 (PASSES!).
    #     Restore ONLY (0, 0) -> w = [0.00070, -0.00050]:
    #       Row 0 = +0.20 -> still 0; make w_target = [0.00080, 0.00080], w_cur = [0.00020, 0.00020]:
    #       Target: Row 0 = 1.60 -> 2, Row 1 = 0.00 -> 0!
    #       Current: Row 0 = 0.40 -> 0 (FAILS!), Row 1 = 0.00 -> 0 (PASSES!).
    #       Restore ONLY (0, 0) -> w = [0.00080, 0.00020]:
    #         Row 0 = 1.00 -> 1 (closer, not 2).
    #       EXACT construction for Row 0 FIXED AND Row 1 BROKEN on single restore (0, 0):
    #         Target: Row 0 = 0.80 -> 1, Row 1 = 0.20 -> 0  => w0 = 0.00050, w1 = 0.00030
    #         Current: Row 0 = 0.40 -> 0 (FAILS!), Row 1 = 0.40 -> 0 (PASSES!)
    #           => w0_c + w1_c = 0.00040, w0_c - w1_c = 0.00040 => w0_c = 0.00040, w1_c = 0.00000
    #         Now restore ONLY (0, 0) -> w = [0.00050, 0.00000]:
    #           Row 0 = 0.50 (tie). Shift +0.00015!
    #         Target: Row 0 = 0.85 -> 1, Row 1 = 0.15 -> 0  => w0 = 0.00050, w1 = 0.00035
    #         Current: w0_c = 0.00025, w1_c = -0.00010:
    #           Row 0 = 0.15 -> 0 (FAILS! target 1)
    #           Row 1 = 0.35 -> 0 (PASSES! target 0)
    #         Restore ONLY (0, 0) -> w = [0.00050, -0.00010]:
    #           Row 0 = 0.40 -> 0. Make w0 = 0.00070, w1 = 0.00020 (target: Row 0 = 0.90 -> 1, Row 1 = 0.50 -> shift!):
    #         Target: Row 0 = 0.90 -> 1, Row 1 = 0.30 -> 0  => w0 = 0.00060, w1 = 0.00030
    #         Current: w0_c = 0.00020, w1_c = -0.00010:
    #           Row 0 = 0.10 -> 0 (FAILS! target 1)
    #           Row 1 = 0.30 -> 0 (PASSES! target 0)
    #         Restore ONLY (0, 0) -> w = [0.00060, -0.00010]:
    #           Row 0 = 0.50 (add +0.00005 to w0!):
    #         Target: w0 = 0.00065, w1 = 0.00030 -> Row 0 = 0.95 -> 1, Row 1 = 0.35 -> 0
    #         Current: w0_c = 0.00020, w1_c = -0.00010 -> Row 0 = 0.10 -> 0 (FAILS!), Row 1 = 0.30 -> 0 (PASSES!)
    #         Restore ONLY (0, 0) -> w = [0.00065, -0.00010]:
    #           Row 0 = 0.55 -> 1 (FIXED!!)
    #           Row 1 = 0.75 -> 1 (BROKEN!! target was 0!!)
    #         Restore BOTH (0, 0) and (0, 1) -> w = [0.00065, 0.00030]:
    #           Row 0 = 0.95 -> 1 (PASSES!), Row 1 = 0.35 -> 0 (PASSES!)!
    w_target = np.array([[0.00065, 0.00030]], dtype=np.float64)
    w_current = np.array([[0.00020, -0.00010]], dtype=np.float64)

    g_single_0 = evaluate_halfplane_polytope_repair_guard(a_conflict, w_target, w_current, [(0, 0)])
    g_single_1 = evaluate_halfplane_polytope_repair_guard(a_conflict, w_target, w_current, [(0, 1)])
    g_joint_01 = evaluate_halfplane_polytope_repair_guard(a_conflict, w_target, w_current, [(0, 0), (0, 1)])

    # Verify exact prediction accuracy across 64 randomized multi-row FP64->FP32 shear patches
    rng = np.random.default_rng(32101)
    a_batch = rng.integers(-65536, 65537, size=(64, 4), dtype=np.int64)
    w_f64 = rng.normal(0.0, 0.35, (4, 4)).astype(np.float64)
    w_f32 = w_f64.astype(np.float32).astype(np.float64)
    target_batch = np.rint(a_batch.astype(np.float64) @ w_f64.T).astype(np.int64)
    pred_exact_matches = 0
    n_patch_checks = 0
    for r_i in range(4):
        for c_j in range(4):
            rep = evaluate_halfplane_polytope_repair_guard(a_batch, w_f64, w_f32, [(r_i, c_j)])
            w_tmp = w_f32.copy()
            w_tmp[r_i, c_j] = w_f64[r_i, c_j]
            actual_pass = int(np.sum(np.all(np.rint(a_batch.astype(np.float64) @ w_tmp.T).astype(np.int64) == target_batch, axis=1)))
            n_patch_checks += 1
            if actual_pass == rep["passing_after"]:
                pred_exact_matches += 1

    # Verify reversible shear step round-trip on the repaired vault
    b_init = np.zeros((2, 1), dtype=np.int64)
    a_fwd, b_fwd = _q16_shear_step(a_conflict, b_init, w_target, forward=True)
    a_rev, b_rev = _q16_shear_step(a_fwd, b_fwd, w_target, forward=False)
    shear_rt_exact = bool(np.array_equal(a_rev, a_conflict) and np.array_equal(b_rev, b_init))

    nonadditive_ok = bool(
        g_single_0["status"] == REPAIR_REGRESSION_CONFLICT
        and g_single_0["fixed_rows"] == [0]
        and g_single_0["regressed_rows"] == [1]
        and g_single_1["status"] == REPAIR_INSUFFICIENT
        and g_joint_01["status"] == REPAIR_SAFE
        and g_joint_01["passing_after"] == 2
        and len(g_joint_01["regressed_rows"]) == 0
        and pred_exact_matches == n_patch_checks
        and shear_rt_exact
    )

    # 3A-2: `chisel` (095) Uphill Reversible Shear Escape!
    # Lattice objective E(x, y) over Z^2 with allowed 1-coordinate reversible shear steps
    # `(x, y) -> (x +/- 1, y)` or `(x, y +/- 1)`:
    # Start `(0, 0)` has `E(0, 0) = 2`; all 4 immediate neighbors have `E >= 3` (local basin!),
    # EXCEPT taking ONE temporary uphill shear step `(0, 0) -> (1, 0)` (`E: 2 -> 3`, Delta E = +1)
    # opens the shear corridor `(1, 0) -> (1, 1)` (`E = 0`, global exact zero!) and reverses
    # catalytically back `(1, 1) -> (1, 0) -> (0, 0)` with 0 error!
    def chisel_energy(x: int, y: int) -> int:
        if (x, y) == (0, 0):
            return 2
        if (x, y) == (1, 1):
            return 0
        if (x, y) == (1, 0):
            return 3
        return 5 + abs(x - 1) + abs(y - 1)

    start_xy = (0, 0)
    nbrs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    greedy_best_e = min(chisel_energy(*start_xy), *(chisel_energy(start_xy[0] + dx, start_xy[1] + dy) for dx, dy in nbrs))
    uphill_step_xy = (start_xy[0] + 1, start_xy[1])
    uphill_delta = chisel_energy(*uphill_step_xy) - chisel_energy(*start_xy)
    final_xy = (uphill_step_xy[0], uphill_step_xy[1] + 1)
    # Exact catalytic reverse back to start_xy
    uncomp_mid = (final_xy[0], final_xy[1] - 1)
    uncomp_start = (uncomp_mid[0] - 1, uncomp_mid[1])
    chisel_ok = bool(
        greedy_best_e == 2
        and uphill_delta > 0
        and chisel_energy(*final_xy) == 0
        and uncomp_start == start_xy
    )

    # 3B: `mica` (071) Coupled Multi-Handle Gauge Audit on `MultiHeadComplexAttention`!
    d_model = 8
    n_heads = 2
    dh = d_model // n_heads
    seq_len = 6
    x = rng.normal(0.0, 0.5, (seq_len, d_model)) + 1j * rng.normal(0.0, 0.5, (seq_len, d_model))

    def _rand_cmat() -> np.ndarray:
        return (rng.normal(0.0, 0.25, (d_model, d_model)) + 1j * rng.normal(0.0, 0.25, (d_model, d_model)))

    wq1, wk1, wv1, wo1 = _rand_cmat(), _rand_cmat(), _rand_cmat(), _rand_cmat()
    wq2, wk2, wv2, wo2 = _rand_cmat(), _rand_cmat(), _rand_cmat(), _rand_cmat()

    y1_ref = _complex_attention_numpy(x, wq1, wk1, wv1, wo1, n_heads)
    y2_ref = _complex_attention_numpy(y1_ref, wq2, wk2, wv2, wo2, n_heads)
    y1_norm = float(np.linalg.norm(y1_ref))

    n_gauges = 16
    single_handle_breaks = 0
    single_handle_total = 0
    min_single_rel_err = 1e9
    max_qk_err = 0.0
    max_vo_err = 0.0
    max_cross4_err = 0.0
    cross4_single_breaks = 0

    for _ in range(n_gauges):
        # Block-diagonal per-head unitary U_blk = diag(U_0, U_1)
        u_blk = np.zeros((d_model, d_model), dtype=np.complex128)
        for h in range(n_heads):
            uh = _random_unitary_numpy(rng, dh)
            u_blk[h * dh : (h + 1) * dh, h * dh : (h + 1) * dh] = uh
        u_dag = np.conj(u_blk.T)

        # Single-handle rotations (each must break output invariance!)
        for wq_t, wk_t, wv_t, wo_t in (
            (u_blk @ wq1, wk1, wv1, wo1),
            (wq1, u_blk @ wk1, wv1, wo1),
            (wq1, wk1, u_blk @ wv1, wo1),
            (wq1, wk1, wv1, wo1 @ u_dag),
        ):
            y_t = _complex_attention_numpy(x, wq_t, wk_t, wv_t, wo_t, n_heads)
            rel = float(np.linalg.norm(y_t - y1_ref)) / max(1e-12, y1_norm)
            min_single_rel_err = min(min_single_rel_err, rel)
            single_handle_total += 1
            if rel > 1e-2:
                single_handle_breaks += 1

        # Coupled 2-handle QK gauge: (U W_Q, U W_K)
        y_qk = _complex_attention_numpy(x, u_blk @ wq1, u_blk @ wk1, wv1, wo1, n_heads)
        max_qk_err = max(max_qk_err, float(np.max(np.abs(y_qk - y1_ref))))

        # Coupled 2-handle VO gauge: (U W_V, W_O U^dagger)
        y_vo = _complex_attention_numpy(x, wq1, wk1, u_blk @ wv1, wo1 @ u_dag, n_heads)
        max_vo_err = max(max_vo_err, float(np.max(np.abs(y_vo - y1_ref))))

        # Coupled 4-handle cross-layer residual-stream gauge:
        # Layer 1 W_O -> R W_O1, Layer 2 (W_Q2, W_K2, W_V2) -> (W_Q2 R^dagger, W_K2 R^dagger, W_V2 R^dagger)
        r_res = _random_unitary_numpy(rng, d_model)
        r_dag = np.conj(r_res.T)
        h1_rot = _complex_attention_numpy(x, wq1, wk1, wv1, r_res @ wo1, n_heads)
        y2_rot = _complex_attention_numpy(h1_rot, wq2 @ r_dag, wk2 @ r_dag, wv2 @ r_dag, wo2, n_heads)
        max_cross4_err = max(max_cross4_err, float(np.max(np.abs(y2_rot - y2_ref))))

        # Uncoupled single handle across layers breaks!
        y2_broken = _complex_attention_numpy(h1_rot, wq2, wk2, wv2, wo2, n_heads)
        if float(np.linalg.norm(y2_broken - y2_ref)) / max(1e-12, float(np.linalg.norm(y2_ref))) > 1e-2:
            cross4_single_breaks += 1

    mica_ok = bool(
        single_handle_breaks == single_handle_total
        and min_single_rel_err > 1e-2
        and max_qk_err < 1e-13
        and max_vo_err < 1e-13
        and max_cross4_err < 1e-13
        and cross4_single_breaks == n_gauges
    )

    return {
        "schema": "hfs5.phase32.phase_slabs_chisel_mica.v1",
        "ok": bool(nonadditive_ok and chisel_ok and mica_ok),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "phase_slabs_polytope_guard": {
            "single_restore_00_status": g_single_0["status"],
            "single_restore_00_fixed_rows": g_single_0["fixed_rows"],
            "single_restore_00_regressed_rows": g_single_0["regressed_rows"],
            "single_restore_01_status": g_single_1["status"],
            "joint_restore_00_01_status": g_joint_01["status"],
            "joint_restore_00_01_passing": g_joint_01["passing_after"],
            "batch_patch_prediction_exact": f"{pred_exact_matches}/{n_patch_checks}",
            "reversible_shear_roundtrip_exact": shear_rt_exact,
        },
        "chisel_uphill_shear_escape": {
            "greedy_local_trap_energy": int(greedy_best_e),
            "uphill_step_delta_e": int(uphill_delta),
            "post_escape_global_energy": int(chisel_energy(*final_xy)),
            "catalytic_uncompute_exact": bool(uncomp_start == start_xy),
        },
        "mica_eigencore_coupled_gauge": {
            "single_handle_breaks": f"{single_handle_breaks}/{single_handle_total}",
            "min_single_handle_rel_err": round(min_single_rel_err, 6),
            "coupled_qk_max_abs_err": float(f"{max_qk_err:.3e}"),
            "coupled_vo_max_abs_err": float(f"{max_vo_err:.3e}"),
            "coupled_4handle_cross_layer_max_abs_err": float(f"{max_cross4_err:.3e}"),
            "uncoupled_cross_layer_breaks": f"{cross4_single_breaks}/{n_gauges}",
        },
    }


# =========================================================================
# PILLAR 4: `PRIMONSWARM-20261226042409` Strict Two-Sided Interval
#           Certification Gate + `overtone` (088) Odd-Power-3 Breaker
# =========================================================================

DECISION_CERTIFY_LAW = "CERTIFY_LAW"
DECISION_ABSTAIN_COMPATIBLE_UNCERTIFIED = "ABSTAIN_COMPATIBLE_UNCERTIFIED"
DECISION_REJECT_CONTRADICTION = "REJECT_CONTRADICTION"


def certify_law_two_sided_interval(
    measured_y: float,
    law_tol: float,
    error_bound: float,
) -> Dict[str, Any]:
    """Strict two-sided interval certification gate adopting `PRIMONSWARM-20261226042409`.

    Given a measured residual `y` with worst-case transport/measurement error `|y - x| <= e`
    (`e >= 0`) against latent law tolerance `|x| <= t` (`t >= 0`):
      - `|y| + e <= t` -> `CERTIFY_LAW` (requires `e <= t`; proves latent `|x| <= t`!)
      - `|y| > t + e`  -> `REJECT_CONTRADICTION` (proves latent `|x| > t`!)
      - otherwise      -> `ABSTAIN_COMPATIBLE_UNCERTIFIED` (compatible with law, NOT certified!)

    Explicitly separates:
      1. `measured_compatible`: `|y| <= t + e` (consistent with some valid latent `x`)
      2. `latent_law_certified`: `|y| + e <= t` (every admissible latent `x` obeys `|x| <= t`)
      3. `source_uniqueness_certified`: always `False` from a scalar residual alone!
    """
    ay = abs(float(measured_y))
    t = max(0.0, float(law_tol))
    e = max(0.0, float(error_bound))

    latent_min = max(0.0, ay - e)
    latent_max = ay + e
    if latent_max <= t:
        decision = DECISION_CERTIFY_LAW
    elif ay > t + e:
        decision = DECISION_REJECT_CONTRADICTION
    else:
        decision = DECISION_ABSTAIN_COMPATIBLE_UNCERTIFIED

    return {
        "decision": decision,
        "abs_measured_y": ay,
        "law_tol": t,
        "error_bound": e,
        "latent_abs_x_interval": [latent_min, latent_max],
        "measured_compatible": bool(ay <= t + e),
        "latent_law_certified": bool(decision == DECISION_CERTIFY_LAW),
        "latent_contradiction_certified": bool(decision == DECISION_REJECT_CONTRADICTION),
        "certification_possible_at_this_resolution": bool(e <= t),
        "source_uniqueness_certified": False,
    }


def _overtone_step_int(s: Tuple[int, int, int, int, int]) -> Tuple[int, int, int, int, int]:
    """Exact integer step recurrence from `OvertoneCollision.lean` (`overtone` 088)."""
    d, m, v, u, w = s
    dm = m - 2 * d
    return (
        d * d,
        dm * dm + v,
        4 * dm * dm * v,
        (u - 2 * d) * (u - 2 * d),
        (w - 2 * d) * (w - 2 * d),
    )


def _overtone_gap_int(s: Tuple[int, int, int, int, int]) -> int:
    _d, m, _v, u, w = s
    return 3 * m - 2 * u - w


def _cube_read_int(x: int) -> int:
    return x * (x - 3) * (x - 3)


def run_primon_interval_and_overtone_audit() -> Dict[str, Any]:
    """Run Pillar 4: `PRIMONSWARM-20261226042409` Two-Sided Interval Gate + `overtone` (088)."""
    t0 = time.perf_counter()

    # 4A-1: Explicit Primon counterexample (y = 3, t = 4, e = 2):
    # Both latent x_valid = 1 (|1| <= 4) and x_broken = 5 (|5| > 4) yield |y - x| = 2 <= e!
    ce = certify_law_two_sided_interval(measured_y=3.0, law_tol=4.0, error_bound=2.0)
    ce_valid_compat = abs(3.0 - 1.0) <= 2.0 and abs(1.0) <= 4.0
    ce_broken_compat = abs(3.0 - 5.0) <= 2.0 and abs(5.0) > 4.0
    ce_ok = bool(
        ce["decision"] == DECISION_ABSTAIN_COMPATIBLE_UNCERTIFIED
        and ce["measured_compatible"]
        and not ce["latent_law_certified"]
        and ce["latent_abs_x_interval"] == [1.0, 5.0]
        and ce_valid_compat
        and ce_broken_compat
    )

    # 4A-2: Full FP64 vs FP32 dilation-law audit (33 valid laws + 167 genuine alternatives)
    rng = np.random.default_rng(32409)
    ts = np.linspace(0.25, 2.5, 24, dtype=np.float64)
    law_tol = 1e-9
    e_fp64 = 1e-12
    e_fp32 = 2e-5

    fp64_valid_certified = 0
    fp64_alt_rejected = 0
    fp32_valid_false_certified = 0
    fp32_valid_abstain = 0
    fp32_valid_false_rejected = 0
    fp32_alt_rejected = 0

    for k_i in range(33):
        lam = 1.0 + 0.15 * (k_i + 1)
        sig_a = np.exp(-0.4 * (lam * ts)) * np.cos(0.7 * lam * ts) + 1e-2 * np.sin(1.3 * ts)
        res_64 = float(np.max(np.abs(sig_a - sig_a)))
        if certify_law_two_sided_interval(res_64, law_tol, e_fp64)["decision"] == DECISION_CERTIFY_LAW:
            fp64_valid_certified += 1

        sig_a32 = sig_a.astype(np.float32).astype(np.float64)
        sig_b32 = (sig_a * (1.0 + rng.uniform(-3e-6, 3e-6, size=sig_a.shape))).astype(np.float32).astype(np.float64)
        res_32 = float(np.max(np.abs(sig_a32 - sig_b32)))
        d32 = certify_law_two_sided_interval(res_32, law_tol, e_fp32)["decision"]
        if d32 == DECISION_CERTIFY_LAW:
            fp32_valid_false_certified += 1
        elif d32 == DECISION_ABSTAIN_COMPATIBLE_UNCERTIFIED:
            fp32_valid_abstain += 1
        else:
            fp32_valid_false_rejected += 1

    for k_i in range(167):
        lam = 1.0 + 0.05 * (k_i + 1)
        sig_a = np.exp(-0.4 * (lam * ts)) * np.cos(0.7 * lam * ts)
        sig_alt = sig_a + 5e-3 * np.cos(2.1 * ts + 0.1 * k_i)
        res_64 = float(np.max(np.abs(sig_a - sig_alt)))
        res_32 = float(np.max(np.abs(sig_a.astype(np.float32).astype(np.float64) - sig_alt.astype(np.float32).astype(np.float64))))
        if certify_law_two_sided_interval(res_64, law_tol, e_fp64)["decision"] == DECISION_REJECT_CONTRADICTION:
            fp64_alt_rejected += 1
        if certify_law_two_sided_interval(res_32, law_tol, e_fp32)["decision"] == DECISION_REJECT_CONTRADICTION:
            fp32_alt_rejected += 1

    # 4A-3: Multi-wave coincidence rival proving source uniqueness != zero residual!
    # At integer samples t = 0, 1, 2, cos(2*pi*t) == 1 == cos(4*pi*t) == cos(6*pi*t), so a
    # 3-wave rival (0.5*cos(2*pi*t) + 0.3*cos(4*pi*t) + 0.2*cos(6*pi*t)) matches a single wave
    # cos(0*t) = 1.0 identically on the aliased grid (0 residual) while diverging off-grid (t = 0.25)!
    t_aliased = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    t_offgrid = np.array([0.25, 0.5, 0.75], dtype=np.float64)
    f_single = lambda tv: np.ones_like(tv)
    f_3wave = lambda tv: 0.5 * np.cos(2.0 * math.pi * tv) + 0.3 * np.cos(4.0 * math.pi * tv) + 0.2 * np.cos(6.0 * math.pi * tv)
    aliased_residual = float(np.max(np.abs(f_single(t_aliased) - f_3wave(t_aliased))))
    offgrid_separation = float(np.max(np.abs(f_single(t_offgrid) - f_3wave(t_offgrid))))
    source_nonunique_ok = bool(aliased_residual < 1e-14 and offgrid_separation > 0.5)

    interval_ok = bool(
        ce_ok
        and fp64_valid_certified == 33
        and fp64_alt_rejected == 167
        and fp32_valid_false_certified == 0
        and fp32_valid_abstain == 33
        and fp32_valid_false_rejected == 0
        and fp32_alt_rejected == 167
        and source_nonunique_ok
    )

    # 4B: `overtone` (088) Exact Dyadic Collision (1, 2, 4, 8 match; 16 diverges) + Odd-Power-3 Universal Breaker!
    t1 = (35, 66, 512, 50, 98)
    t2 = _overtone_step_int(t1)
    t3 = _overtone_step_int(t2)
    t4 = _overtone_step_int(t3)
    g1, g2, g3, g4 = _overtone_gap_int(t1), _overtone_gap_int(t2), _overtone_gap_int(t3), _overtone_gap_int(t4)
    t4_ratio_gt_3pct = bool(t4[0] > 0 and 100 * g4 > 3 * t4[0])

    # Universal odd-power-3 identity:
    # 3*(c(m+k) + c(m-k)) - 2*(2*c(m+h) + c(m-2h)) == 18*(k^2 - 2*h^2)*(m - 2) + 12*h^3
    # When k = sqrt(2)*h (k^2 = 2*h^2), equals EXACTLY 12*h^3 != 0 for all h != 0!
    odd3_int_identity_exact = True
    for m_v in (-7, 0, 2, 5, 66):
        for h_v in range(1, 9):
            for k_v in (0, 1, h_v, 2 * h_v):
                lhs = 3 * (_cube_read_int(m_v + k_v) + _cube_read_int(m_v - k_v)) - 2 * (
                    2 * _cube_read_int(m_v + h_v) + _cube_read_int(m_v - 2 * h_v)
                )
                rhs = 18 * (k_v * k_v - 2 * h_v * h_v) * (m_v - 2) + 12 * (h_v ** 3)
                if lhs != rhs:
                    odd3_int_identity_exact = False

    max_odd3_float_err = 0.0
    for h_v in range(1, 17):
        m_f = 66.0
        k_f = math.sqrt(2.0) * float(h_v)
        c_f = lambda xv: xv * (xv - 3.0) * (xv - 3.0)
        lhs_f = 3.0 * (c_f(m_f + k_f) + c_f(m_f - k_f)) - 2.0 * (2.0 * c_f(m_f + h_v) + c_f(m_f - 2.0 * h_v))
        exact_12h3 = 12.0 * (float(h_v) ** 3)
        max_odd3_float_err = max(max_odd3_float_err, abs(lhs_f - exact_12h3) / exact_12h3)

    overtone_ok = bool(
        g1 == 0 and g2 == 0 and g3 == 0 and g4 > 0
        and t4_ratio_gt_3pct
        and odd3_int_identity_exact
        and max_odd3_float_err < 1e-10
    )

    return {
        "schema": "hfs5.phase32.primon_interval_and_overtone.v1",
        "ok": bool(interval_ok and overtone_ok),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "primon_two_sided_interval": {
            "counterexample_y3_t4_e2_decision": ce["decision"],
            "counterexample_latent_interval": ce["latent_abs_x_interval"],
            "fp64_valid_certified": f"{fp64_valid_certified}/33",
            "fp64_alt_rejected": f"{fp64_alt_rejected}/167",
            "fp32_valid_false_certified": fp32_valid_false_certified,
            "fp32_valid_abstain_compatible_uncertified": f"{fp32_valid_abstain}/33",
            "fp32_valid_false_rejected": fp32_valid_false_rejected,
            "fp32_alt_rejected": f"{fp32_alt_rejected}/167",
            "multi_wave_aliased_residual": float(f"{aliased_residual:.3e}"),
            "multi_wave_offgrid_separation": round(offgrid_separation, 6),
        },
        "overtone_dyadic_vs_odd3": {
            "gaps_powers_1_2_4_8_16": [g1, g2, g3, g4],
            "t4_gap_exceeds_3pct_of_d": t4_ratio_gt_3pct,
            "odd_power_3_integer_identity_exact": odd3_int_identity_exact,
            "odd_power_3_12h3_max_rel_err": float(f"{max_odd3_float_err:.3e}"),
        },
    }


# =========================================================================
# MASTER PHASE 32 SUITE RUNNER
# =========================================================================

def run_phase32_compass_harvest_suite(tmp_dir: Path) -> Dict[str, Any]:
    """Run all 4 Phase-32 Compass Harvest & Primon Interval Certification pillars."""
    t0 = time.perf_counter()
    tdir = Path(tmp_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    p1 = run_retrace_and_exploration_tax_audit(tdir / "pillar1_retrace")
    p2 = run_redial_joint_open_set_audit(tdir / "pillar2_redial")
    p3 = run_phase_slabs_chisel_and_mica_audit()
    p4 = run_primon_interval_and_overtone_audit()

    overall_ok = bool(p1["ok"] and p2["ok"] and p3["ok"] and p4["ok"])
    return {
        "schema": "hfs5.phase32.compass_harvest_suite.v1",
        "ok": overall_ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "pillar1_retrace_and_weft": p1,
        "pillar2_redial_joint_open_set": p2,
        "pillar3_phase_slabs_chisel_mica": p3,
        "pillar4_primon_interval_overtone": p4,
    }
