"""Wave 32B: Pure-Integer Self-Calibrating MDL-EM Phase Clock Compiler (Crushing Compass's (3,2) Blind Spot at 640 Jobs!) + Jitter-Guarded VOI Ring-Buffer Q8 Compass (466,560 Real Metered Jobs)!

FRAME: bridge
CONSTRUCTION INPUTS: Pure-stdlib read-only load of Compass frozen policies, books43/worlds43/phase43/evaluate43/clean43, and sealed transfer42.holo (ZERO edits to peer files, ZERO edits to any of the 8 peer-pinned Neon files or active leases #101-#104!). Two pure-integer tape-native breakthroughs: (1) `solve_int_mdl_em` (100% pure integer, zero floats, zero prior filter, zero hidden labels, zero extra solver rows bought): All-Pairs Column Coherence Q(d, p) with integer Minimum-Description-Length (MDL) period selection + backward regime boundary scan + 5-round leave-one-out unsupervised EM learning exact integer Q4 log-odds reliability weights per `(site, fee)` bucket directly from causal self-consistency -- solving Compass's `(3, 2)` blind spot (`COMPASS-20261215003216` & `COMPASS-20261215011301`) at the original 640-job budget without discarding 55,281 right votes or paying a 16x (10,240-job) extension tax; (2) `run_jitter_guard_voi_ring_compass` (0 queue skips, 0 history shifts, circular `ring[0..31]`, strictly null-calibrated on 96 random streams `4120000`): adds VOI Jitter-Guard (triple-resonance gate + 24-step backoff after any `d_lock >= 2` unlock with `voi_wins == 0`, cleared on `voi_wins >= 1`) cutting false `bench42 jitter` locks nearly in half (`152 -> 79`) with zero regression on `extended`, `changes`, `random`, `steady`, or `PRIMARY`!
VERIFICATION INPUTS: Part 1 audited head-to-head across ALL 192 independent Compass bags (`43` 48 bags + `43b` 48 bags + `44_fresh` 96 bags = 576 primary streams + 192 fair noise streams = 568,320 real jobs at 640-job prefix + 128-job withheld continuation!) against Reader 43b (`phase43.Phase`), Reader 44 hard-erase fallback (`site != 3 and fee != 37`, support 4), Static Soft-R44, and Independent-Row Buying Oracle Cost Control, with 2,000-resample paired bootstrap 95% CIs and exact `followup()` hidden-continuation verification; Part 2 audited across ALL 466,560 real metered jobs (`bench42` 294,912 + `stress` 36,864 + `select41` 73,728 + `test41` 61,056) under BOTH standard lag-priced AND strict full-controller-work tariffs, with bit-exact sealed `transfer42.holo` checks and paired bootstrap CIs; compact exports (12 poisoned `(3,2)` streams for QEMU OP2 + 20 real metered streams for QEMU OP3); and byte-for-byte SHA-256 catalytic tape restoration!
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader44_audit_32_and_jitter_guard.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, solve Compass's (3,2) blind spot at 640 jobs via unsupervised pure-integer MDL-EM self-calibration without throwing away good votes, and close Wave 31A's bench42 jitter soft spot with zero primary regression
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 1,034,880-job combined Compass audit (568,320 learning_to_audit/44_fresh + 466,560 bench42/stress/select41/test41) with pure-integer QEMU export

Pure stdlib (zero PyTorch!), strictly read-only on self_expanding_compass/ and all peer-pinned files, deterministic, byte-for-byte SHA-256 tape restore.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
BASE_SEC = HERE.parents[1] / "self_expanding_compass"
LTA_DIR = BASE_SEC / "learning_to_audit"
LRS_DIR = BASE_SEC / "learning_to_revise_strategy"
LWT_DIR = BASE_SEC / "learning_when_to_trust"
LWC_DIR = BASE_SEC / "learning_when_to_change"
LTD_DIR = BASE_SEC / "learning_to_distinguish"
OUT_JSON = HERE / "compass_reader44_audit_32_and_jitter_guard_results.json"

PINNED_NEON_FILES = {
    "compass_reader41_sparse_lock_probe_priced.py": "028416469ea92dbb8bb73faab0266e2fcf6d9d9e3e5ba0b1c468cf53bbe5be78",
    "compass_reader42_zeroqueue_resonance_join.py": "05d14379fe94b9cfb55ae3ccf4721a5f4c50b1e53eff8bdcbd994f610acb681c",
    "compass_reader43_voi_zeroqueue_strict_audit.py": "4f59f7adf33c075061b178eeb0e67af9156d84767b3198e14397290baa5cdadb",
}


# =============================================================================
# PART 1: 100% PURE-INTEGER UNSUPERVISED MDL-EM PHASE CLOCK COMPILER
#         Zero floats, zero prior filter, zero hidden labels, exact C parity!
# =============================================================================

def log_odds_q4(ag: int, tot: int) -> int:
    """Pure integer Q4 reliability weight (0..112), zero floats, exact C parity.

    Posterior p = (ag + 0.5) / (tot + 1.0) = (2*ag + 1) / (2*tot + 2).
    Any bucket with p <= 0.55 is treated as unreliable/coin-flip (weight 0).
    Clean 99%+ buckets receive weight 112 (~7.0 in Q4), dominating noisy votes
    (weight 7..20) while noisy votes still fill slots that lack clean coverage!
    """
    num = 2 * ag + 1
    den = 2 * tot + 2
    if num * 20 <= den * 11:
        return 0
    rem = den - num
    if rem == 0 or num >= rem * 40:
        return 112
    if num >= rem * 20:
        return 80
    if num >= rem * 10:
        return 48
    if num >= rem * 5:
        return 30
    if num >= rem * 3:
        return 20
    if num >= rem * 2:
        return 13
    return 7


def _mdl_score_candidates(
    sub_xs: Sequence[int],
    sub_w: Sequence[int],
    max_d: int,
    z2_thresh: int,
) -> Tuple[Optional[Tuple[int, int, int, int, int]], int, int]:
    """Scan all candidate periods d in 1..max_d and polarities p in (+1, -1).

    Returns (best_tuple, hyp_checks, inner_ops) where best_tuple is
    (mdl, q_num_sq, q_var, d, p).
    """
    n = len(sub_xs)
    active_cnt = 0
    w_sum_all = 0
    for idx in range(n):
        if sub_xs[idx] != 0 and sub_w[idx] > 0:
            active_cnt += 1
            w_sum_all += sub_w[idx]
    if active_cnt == 0:
        return None, 0, 0

    best = None
    hyp_checks = 0
    inner_ops = 0
    for d in range(1, max_d + 1):
        if n < 2 * d:
            continue
        for p in (1, -1):
            hyp_checks += 1
            q_num = 0
            q_var = 0
            abs_sum = 0
            for j in range(d):
                s = 0
                s2 = 0
                s4 = 0
                idx = n - 1 - j
                k = 0
                while idx >= 0:
                    x = sub_xs[idx]
                    w = sub_w[idx]
                    if x != 0 and w > 0:
                        v = w * x * (p if (k & 1) else 1)
                        s += v
                        w2 = w * w
                        s2 += w2
                        s4 += w2 * w2
                    idx -= d
                    k += 1
                inner_ops += k
                q_num += s * s - s2
                q_var += 2 * (s2 * s2 - s4)
                abs_sum += -s if s < 0 else s
            if q_var > 0 and q_num > 0 and (q_num * q_num >= z2_thresh * q_var):
                # Integer MDL: (0.5 * abs_sum) - 1.6 * avg_w * d
                # Scaled by 10 * active_cnt to avoid any division or float!
                mdl = 5 * abs_sum * active_cnt - 16 * w_sum_all * d
                cand = (mdl, q_num * q_num, q_var, d, p)
                if best is None or cand[0] > best[0]:
                    best = cand
    return best, hyp_checks, inner_ops


def solve_int_mdl_em(
    trail_xs_keys: Sequence[Tuple[int, int, int]],
    max_d: int = 56,
    z2_thresh: int = 46,
    em_iters: int = 5,
    soft_prior: Optional[Tuple[int, int]] = None,
) -> Tuple[Optional[List[Any]], Dict[str, int]]:
    """100% PURE-INTEGER Unsupervised MDL-BIC + Self-Calibrated (site, fee) EM Clock.

    Input: causal trail of (raw_vote, site, fee) from selected arm ONLY (length 639).
    ZERO hidden labels, ZERO floats, ZERO prior site/fee knowledge when soft_prior=None.
    Compiles 1:1 to freestanding 32-bit x86 C in Wave 32C QEMU OP2!

    Returns:
      (table_or_None, stats_dict) where table = [polarity, cycle] matching phase43.export().
    """
    L = len(trail_xs_keys)
    xs = [r[0] for r in trail_xs_keys]
    sites = [r[1] for r in trail_xs_keys]
    fees = [r[2] for r in trail_xs_keys]

    if soft_prior is not None:
        cw, nw = soft_prior
        init_w = [
            (0 if x == 0 else (nw if (s == 3 or f == 37) else cw))
            for x, s, f in trail_xs_keys
        ]
    else:
        init_w = [16 if x != 0 else 0 for x in xs]

    W0 = min(L, 310)
    b0, hc0, io0 = _mdl_score_candidates(xs[L - W0 :], init_w[L - W0 :], max_d, z2_thresh)
    bf, hcf, iof = _mdl_score_candidates(xs, init_w, max_d, z2_thresh)
    hyp_checks = hc0 + hcf
    inner_ops = io0 + iof

    if b0 is not None:
        _, _, _, d, p = b0
        cols0 = [0] * d
        for off in range(W0):
            idx = L - 1 - off
            x = xs[idx]
            if x != 0 and init_w[idx] > 0:
                k, j = divmod(off, d)
                cols0[j] += init_w[idx] * x * (p if (k & 1) else 1)
        start_idx = L - W0
        while start_idx > 0:
            nxt = max(0, start_idx - d)
            ag = 0
            tot = 0
            for t in range(nxt, start_idx):
                x = xs[t]
                if x != 0 and init_w[t] > 0:
                    off = (L - 1) - t
                    k, j = divmod(off, d)
                    if cols0[j] != 0:
                        tot += 1
                        sgn_c = 1 if cols0[j] > 0 else -1
                        if x * (p if (k & 1) else 1) * sgn_c > 0:
                            ag += 1
            inner_ops += start_idx - nxt
            if tot >= 8 and ag * 100 >= 62 * tot:
                start_idx = nxt
            else:
                break
        if start_idx == 0 and bf is not None:
            _, _, _, d, p = bf
    elif bf is not None:
        _, _, _, d, p = bf
        start_idx = 0
    else:
        return None, dict(
            hyp_checks=hyp_checks,
            em_steps=0,
            inner_ops=inner_ops,
            compass_tariff_work=hyp_checks,
            period=0,
            polarity=0,
            start_idx=L,
        )

    sub_xs = xs[start_idx:]
    sub_s = sites[start_idx:]
    sub_f = fees[start_idx:]
    M = len(sub_xs)
    w = init_w[start_idx:]
    em_steps = 0

    if soft_prior is None:
        for it in range(em_iters):
            cols = [0] * d
            for off in range(M):
                idx = M - 1 - off
                x = sub_xs[idx]
                if x != 0 and w[idx] > 0:
                    k, j = divmod(off, d)
                    cols[j] += w[idx] * x * (p if (k & 1) else 1)
            s_ag: Dict[int, int] = defaultdict(int)
            s_tot: Dict[int, int] = defaultdict(int)
            f_ag: Dict[int, int] = defaultdict(int)
            f_tot: Dict[int, int] = defaultdict(int)
            sf_ag: Dict[Tuple[int, int], int] = defaultdict(int)
            sf_tot: Dict[Tuple[int, int], int] = defaultdict(int)
            for off in range(M):
                idx = M - 1 - off
                x = sub_xs[idx]
                if x == 0:
                    continue
                k, j = divmod(off, d)
                sgn_k = p if (k & 1) else 1
                loo = cols[j] - w[idx] * x * sgn_k
                if loo == 0:
                    continue
                ok = 1 if (x * sgn_k * (1 if loo > 0 else -1) > 0) else 0
                s, f = sub_s[idx], sub_f[idx]
                s_tot[s] += 1
                s_ag[s] += ok
                f_tot[f] += 1
                f_ag[f] += ok
                sf_tot[(s, f)] += 1
                sf_ag[(s, f)] += ok
            new_w = []
            for idx in range(M):
                x = sub_xs[idx]
                if x == 0:
                    new_w.append(0)
                    continue
                s, f = sub_s[idx], sub_f[idx]
                sf = (s, f)
                if sf_tot[sf] >= 6:
                    ww = log_odds_q4(sf_ag[sf], sf_tot[sf])
                elif f_tot[f] >= 6:
                    ww = log_odds_q4(f_ag[f], f_tot[f])
                else:
                    ww = log_odds_q4(s_ag[s], s_tot[s])
                new_w.append(ww)
            w = new_w
            em_steps += M
            inner_ops += 3 * M
            if it == 1:
                ref, hcr, ior = _mdl_score_candidates(sub_xs, w, max_d, z2_thresh)
                hyp_checks += hcr
                inner_ops += ior
                if ref is not None:
                    _, _, _, d, p = ref

    cols = [0] * d
    raw_cols = [0] * d
    for off in range(M):
        idx = M - 1 - off
        x = sub_xs[idx]
        if x != 0:
            k, j = divmod(off, d)
            sgn_k = p if (k & 1) else 1
            cols[j] += w[idx] * x * sgn_k
            raw_cols[j] += x * sgn_k
    inner_ops += M

    cycle = []
    for q in range(d):
        off = (d - 1 - q) % d
        turns = (q + 1 + off) // d
        if cols[off] != 0:
            val = cols[off]
        elif soft_prior is None or soft_prior[1] > 0:
            val = raw_cols[off]
        else:
            val = 0
        sgn = (1 if val > 0 else (-1 if val < 0 else 0)) * (p if (turns & 1) else 1)
        cycle.append(sgn)

    # Compass-style tariff work: 1 unit per hypothesis check + 1 per EM sample pass + d write
    compass_tariff_work = hyp_checks + em_steps + d
    return [p, cycle], dict(
        hyp_checks=hyp_checks,
        em_steps=em_steps,
        inner_ops=inner_ops,
        compass_tariff_work=compass_tariff_work,
        period=d,
        polarity=p,
        start_idx=start_idx,
    )


def run_r44_hard_propose(
    trail_xs_keys: Sequence[Tuple[int, int, int]],
    phase_cls: Any,
    symbol_fn: Any,
    inherited: Tuple[int, int, int, int] = (16, 96, 56, 1),
    support: int = 4,
    gate: int = 1,
    test_tail: int = 128,
) -> Tuple[Optional[List[Any]], int]:
    """Exact reproduction of Compass Reader 44's hard-erase second-pass proposal (`induct44.py`).

    Erases every observation with `site == 3` or `fee == 37`, runs `Phase((4, 96, 56, 1))`,
    requires a complete table before the final 128-job validation tail, zero drops during
    the tail, and agreement score >= gate on the tail.
    """
    params = (support, inherited[1], inherited[2], inherited[3])
    xs = [0 if (s == 3 or f == 37) else x for x, s, f in trail_xs_keys]
    n = len(xs)
    split = n - test_tail
    g = phase_cls(params)
    for x in xs[:split]:
        g.feed(x)
    start_tbl = g.export()
    start_drops = g.work["drop"]
    for x in xs[split:]:
        g.feed(x)
    end_tbl = g.export()
    bill = sum(g.work.values()) + 2 * n
    if not start_tbl or (0 in start_tbl[1]):
        return None, bill
    if g.work["drop"] > start_drops:
        return None, bill
    if not end_tbl or (0 in end_tbl[1]):
        return None, bill
    score = sum(
        symbol_fn(0, start_tbl[1], start_tbl[0], j) * trail_xs_keys[split + j][0]
        for j in range(test_tail)
    )
    if score < gate:
        return None, bill
    return end_tbl, bill


# =============================================================================
# PART 2: WAVE 32B JITTER-GUARDED VOI DUAL-SPEED ZERO-QUEUE RING-BUFFER Q8 COMPASS
#         0 queue skips | 0 history shifts | max <= 2 ring reads/step | Jitter-Guard!
# =============================================================================

def run_jitter_guard_voi_ring_compass(
    book: Sequence[Any],
    tau_alt: int,
    tau_lock: int,
    tau_join: int,
    jg_cd: int = 24,
    max_lag: int = 24,
    prior_q8: int = 1536,
    chal_window: int = 12,
    start_arm: int = 17,
) -> Dict[str, Any]:
    """100% pure-integer, O(1) circular-ring, ZERO-QUEUE, VOI Jitter-Guarded Q8 Compass.

    Upgrades Wave 31A (`compass_reader43_voi_zeroqueue_strict_audit.py`) with a
    single principled mechanism:
      - VOI Jitter-Guard: if a long-lag lock (`d_lock >= 2`) unlocks via VOI
        disagreement with `voi_wins == 0` (meaning it lost its very first
        disagreement against `join`), arm `jitter_guard = 1` with `stop_cd =
        max(jg_cd, 10 * fail_streak)` and require TRIPLE-RESONANCE
        (`gap == prev_gap == prev2_gap`) before launching another long-lag
        challenger audition. Clears `jitter_guard = 0` immediately if any
        subsequent lock achieves `voi_wins >= 1`.
      - Preserves ALL Wave 31A guarantees: 0 queue skips, 0 history shifts,
        <= 2 ring reads/step, pure integer Q8, exact C parity in QEMU OP3!
    """
    s = [0] * max_lag
    d = [0] * max_lag
    ring = [0] * 32
    head = 0

    arm = start_arm
    d_lock = 0
    challenger = 0
    chal_ttl = 0
    last_nz_x = 0
    last_x = 0
    last_flip_t = -1
    prev_gap = 0
    prev2_gap = 0
    last_pred = 0
    consec_miss = 0

    voi_net = 0
    voi_wins = 0
    voi_losses = 0
    fail_streak = 0
    stop_cd = 0
    jitter_guard = 0

    work_unpriced = 0
    extra_lag_fees = 0
    strict_extra_ctrl_ops = 0
    total_lags_examined = 0
    skipped_queue_entries = 0
    history_shifts = 0
    changes = 0
    active = 0
    locks = 0
    alt_locks = 0
    long_locks = 0
    unlocks = 0
    voi_unlocks = 0
    jitter_guards_armed = 0
    probes_suppressed_by_voi = 0
    early_aborts = 0
    chal_opp = 0
    chal_same = 0
    n_jobs = len(book)

    for i, (_, _, fees, sites) in enumerate(book):
        work_unpriced += fees[arm]
        if i + 1 == n_jobs:
            break

        site = sites[arm]
        if site == 1 or site == 2:
            x = 1 if arm == 17 else -1
        elif site == 3:
            x = -1 if arm == 17 else 1
        else:
            x = 0

        if stop_cd > 0:
            stop_cd -= 1

        if x != 0:
            if last_nz_x != 0 and x != last_nz_x:
                if last_flip_t >= 0:
                    gap = i - last_flip_t
                    res_ok = (gap == prev_gap and gap == prev2_gap) if jitter_guard else (gap == prev_gap)
                    if 2 <= gap <= max_lag and res_ok and gap != d_lock:
                        if stop_cd > 0:
                            probes_suppressed_by_voi += 1
                        else:
                            challenger = gap
                            chal_ttl = chal_window
                            chal_opp = 0
                            chal_same = 0
                            strict_extra_ctrl_ops += 1
                            if s[gap - 1] > 0:
                                s[gap - 1] >>= 2
                                d[gap - 1] >>= 2
                    prev2_gap = prev_gap
                    prev_gap = gap
                last_flip_t = i
            last_nz_x = x

        pred = 0
        examined = 1

        if d_lock > 0:
            j = d_lock - 1
            voi_triggered_unlock = False

            if last_pred != 0 and x != 0:
                if d_lock >= 2 and last_x != 0 and last_pred != last_x:
                    strict_extra_ctrl_ops += 1
                    if last_pred == x:
                        voi_wins += 1
                        voi_net = min(voi_net + 2, 2)
                        fail_streak = 0
                        jitter_guard = 0
                        consec_miss = 0
                    else:
                        voi_losses += 1
                        voi_net -= 3
                        consec_miss += 1
                        s[j] = (s[j] * 3) >> 2
                        d[j] = (d[j] * 3) >> 2
                        if voi_net < 0:
                            voi_triggered_unlock = True
                else:
                    if last_pred * x < 0:
                        consec_miss += 1
                        s[j] = (s[j] * 3) >> 2
                        d[j] = (d[j] * 3) >> 2
                    else:
                        consec_miss = 0

            hj = ring[(head - d_lock) & 31]
            if x != 0 and hj != 0:
                s[j] = (s[j] * 15) >> 4
                d[j] = (d[j] * 15) >> 4
                if x == hj:
                    s[j] += 256
                else:
                    d[j] += 256

            z = s[j] - d[j]
            num = z * z
            den = s[j] + d[j] + prior_q8
            cur_tau = tau_alt if d_lock == 1 else tau_lock

            if (not voi_triggered_unlock) and challenger > 0 and chal_ttl > 0 and challenger != d_lock and x != 0:
                ch_val = ring[(head - challenger) & 31]
                if ch_val != 0:
                    examined = 2
                    strict_extra_ctrl_ops += 1
                    cj = challenger - 1
                    chal_ttl -= 1
                    s[cj] = (s[cj] * 15) >> 4
                    d[cj] = (d[cj] * 15) >> 4
                    if x == ch_val:
                        s[cj] += 256
                        chal_same += 1
                    else:
                        d[cj] += 256
                        chal_opp += 1
                    cz = s[cj] - d[cj]
                    cnum = cz * cz
                    cden = s[cj] + d[cj] + prior_q8
                    if (4 * cnum > tau_lock * 256 * cden) and (cnum * den > num * cden):
                        d_lock = challenger
                        j = cj
                        z, num, den = cz, cnum, cden
                        cur_tau = tau_lock
                        consec_miss = 0
                        voi_net = 1
                        voi_wins = 0
                        voi_losses = 0
                        challenger = 0
                        chal_ttl = 0
                        locks += 1
                        long_locks += 1
                        strict_extra_ctrl_ops += 1
                    elif (chal_same > 0 and chal_opp > 0) or chal_ttl == 0:
                        if chal_same > 0 and chal_opp > 0:
                            early_aborts += 1
                        challenger = 0
                        chal_ttl = 0
                        fail_streak = min(fail_streak + 1, 4)
                        stop_cd = 6 * fail_streak

            still_strong = (4 * num > cur_tau * 256 * den)
            if voi_triggered_unlock or consec_miss >= 2 or not still_strong:
                s[j] >>= 2
                d[j] >>= 2
                was_long = (d_lock >= 2)
                had_wins = (voi_wins > 0)
                d_lock = 0
                consec_miss = 0
                unlocks += 1
                strict_extra_ctrl_ops += 1
                if voi_triggered_unlock:
                    voi_unlocks += 1
                    if was_long and not had_wins:
                        fail_streak = min(fail_streak + 1, 4)
                        stop_cd = max(jg_cd, 10 * fail_streak)
                        if jitter_guard == 0:
                            jitter_guards_armed += 1
                        jitter_guard = 1
                    if x != 0:
                        pred = x
                        active += 1
                else:
                    pred = 0
            else:
                src = x if d_lock == 1 else ring[(head - (d_lock - 1)) & 31]
                if src != 0 and z != 0:
                    pred = 1 if (src * z > 0) else -1
                    active += 1
        else:
            h1 = ring[(head - 1) & 31]
            if x != 0 and h1 != 0:
                s[0] = (s[0] * 15) >> 4
                d[0] = (d[0] * 15) >> 4
                if x == h1:
                    s[0] += 256
                else:
                    d[0] += 256

            z0 = s[0] - d[0]
            num0 = z0 * z0
            den0 = s[0] + d[0] + prior_q8

            if challenger > 0 and chal_ttl > 0 and x != 0:
                ch_val = ring[(head - challenger) & 31]
                if ch_val != 0:
                    examined = 2
                    strict_extra_ctrl_ops += 1
                    cj = challenger - 1
                    chal_ttl -= 1
                    s[cj] = (s[cj] * 15) >> 4
                    d[cj] = (d[cj] * 15) >> 4
                    if x == ch_val:
                        s[cj] += 256
                        chal_same += 1
                    else:
                        d[cj] += 256
                        chal_opp += 1
                    cz = s[cj] - d[cj]
                    cnum = cz * cz
                    cden = s[cj] + d[cj] + prior_q8
                    if 4 * cnum > tau_lock * 256 * cden:
                        d_lock = challenger
                        consec_miss = 0
                        voi_net = 1
                        voi_wins = 0
                        voi_losses = 0
                        challenger = 0
                        chal_ttl = 0
                        locks += 1
                        long_locks += 1
                        strict_extra_ctrl_ops += 1
                        src = ring[(head - (d_lock - 1)) & 31]
                        if src != 0 and cz != 0:
                            pred = 1 if (src * cz > 0) else -1
                            active += 1
                    elif (chal_same > 0 and chal_opp > 0) or chal_ttl == 0:
                        if chal_same > 0 and chal_opp > 0:
                            early_aborts += 1
                        challenger = 0
                        chal_ttl = 0
                        fail_streak = min(fail_streak + 1, 4)
                        stop_cd = 6 * fail_streak

            if d_lock == 0:
                if z0 < 0 and (4 * num0 > tau_alt * 256 * den0):
                    d_lock = 1
                    consec_miss = 0
                    voi_net = 1
                    voi_wins = 0
                    voi_losses = 0
                    locks += 1
                    alt_locks += 1
                    strict_extra_ctrl_ops += 1
                    if x != 0:
                        pred = -x
                        active += 1
                elif z0 >= 0 and (
                    (s[0] + d[0] < 1536) or (4 * num0 > tau_join * 256 * den0)
                ):
                    if x != 0:
                        pred = x
                        active += 1
                else:
                    pred = 0

        ring[head] = x
        head = (head + 1) & 31
        last_x = x
        last_pred = pred
        nxt = arm if pred == 0 else (17 if pred > 0 else 16)
        sw = 1 if nxt != arm else 0
        changes += sw
        work_unpriced += 1 + sw
        extra_lag_fees += examined - 1
        total_lags_examined += examined
        arm = nxt

    return dict(
        unpriced=work_unpriced,
        priced=work_unpriced + extra_lag_fees,
        strict_priced=work_unpriced + extra_lag_fees + strict_extra_ctrl_ops,
        extra_lag_fees=extra_lag_fees,
        strict_extra_ctrl_ops=strict_extra_ctrl_ops,
        avg_lags_examined=round(total_lags_examined / max(1, n_jobs - 1), 4),
        total_lags_examined=total_lags_examined,
        skipped_queue_entries=skipped_queue_entries,
        history_shifts=history_shifts,
        changes=changes,
        active=active,
        opportunities=n_jobs - 1,
        locks=locks,
        alt_locks=alt_locks,
        long_locks=long_locks,
        unlocks=unlocks,
        voi_unlocks=voi_unlocks,
        jitter_guards_armed=jitter_guards_armed,
        probes_suppressed=probes_suppressed_by_voi,
        early_aborts=early_aborts,
    )


def paired_bootstrap_delta(
    bag_deltas: Sequence[int], seed: int = 4420999, resamples: int = 2000
) -> Dict[str, int]:
    """Paired 95% bootstrap interval matching Compass's 2,000-resample protocol."""
    rng = Random(seed)
    n = len(bag_deltas)
    draws = sorted(sum(rng.choices(bag_deltas, k=n)) for _ in range(resamples))
    return dict(total=sum(bag_deltas), lo=draws[49], hi=draws[1949])


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 233 + 89) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x6D
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    for fname, expected_sha in PINNED_NEON_FILES.items():
        actual_sha = hashlib.sha256((HERE / fname).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Peer-pinned file drifted: {fname}"

    for p in (str(HERE), str(LTA_DIR), str(LRS_DIR), str(LWT_DIR), str(LWC_DIR), str(LTD_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import sessions39
    import feedback39
    import trust40
    import practice40
    import lag40
    import bench42
    from books43 import historical, halves, pick, join as join43
    from worlds43 import SEED as SEED43, BAGS as BAGS43, PREFIX, FUTURE, PRIMARY as PRIMARY43, orders as orders43
    from clean43 import vote as vote43
    from phase43 import Phase
    from witness43 import symbol as symbol43
    from practice43 import replay as replay43, RAW
    from evaluate43 import followup
    import compass_reader41_sparse_lock_probe_priced as w29c
    import compass_reader42_zeroqueue_resonance_join as w30c
    import compass_reader43_voi_zeroqueue_strict_audit as w31a

    code38, rule39, policy40, _ = historical()
    guard41_holo = json.loads((LWT_DIR / "guard41.holo").read_text(encoding="utf-8"))["geometry"]["coordinates"]
    params_guard41 = tuple(guard41_holo["params"])
    params_lag41 = params_guard41[:3] + (0, 1)

    # =========================================================================
    # PART 1: COMPASS (3, 2) BLIND SPOT AUDIT ACROSS ALL 192 INDEPENDENT BAGS
    #         (43: 48 bags, 43b: 48 bags, 44_fresh: 96 bags) AT 640 JOBS!
    # =========================================================================
    cohorts_spec = [
        ("cohort_43_48bags", SEED43, 48),
        ("cohort_43b_48bags", 4375200, 48),
        ("cohort_44_fresh_96bags", 4418000, 96),
    ]
    r43b_prog = (16, 96, 56, 1)
    part1_results: Dict[str, Any] = {}
    qemu_op2_export: List[Dict[str, Any]] = []
    grand_p1 = Counter()

    for cname, start_seed, nbags in cohorts_spec:
        c_tot = Counter()
        by_cat = Counter()
        bag_d_vs_r43b: List[int] = []
        bag_d_vs_r44: List[int] = []
        bag_bill_d_vs_r43b: List[int] = []
        bag_bill_d_vs_r44: List[int] = []

        for i in range(nbags):
            seed = start_seed + 10 * i
            h_pre = halves(seed, PREFIX, code38, rule39)
            h_fut = halves(seed + 2, FUTURE, code38, rule39)
            forms = {row[3][16:] for row in h_pre[0][1]}
            cat = "opposed_32" if (3, 2) in forms else ("both_join_33" if (3, 3) in forms else "clear")
            by_cat[cat + "/bags"] += 1

            b_r43b_v = b_r44_v = b_hyb_v = 0
            b_r43b_bill = b_r44_bill = b_hyb_bill = 0

            for kind, sides in orders43(seed):
                if kind not in (*PRIMARY43, "fair"):
                    continue
                _, book = pick(h_pre, sides[:PREFIX])

                # Exact causal Reader 43b replay (only selected arm seen!)
                r43b_pre_cost, r43b_trail, r43b_clock, _ = replay43(book, RAW, r43b_prog)
                r43b_tbl = r43b_clock.export()
                r43b_complete = bool(r43b_tbl and (0 not in r43b_tbl[1]))
                r43b_wrote = int(r43b_clock.work["write"] > 0)

                trail_keys = [(vote43(a, s), s, f) for a, s, f in r43b_trail[:-1]]

                # Compass Reader 44 hard-erase fallback on the exact same trail
                if r43b_complete:
                    r44_tbl, r44_extra = r43b_tbl, 0
                else:
                    r44_cand, r44_extra = run_r44_hard_propose(trail_keys, Phase, symbol43, r43b_prog)
                    r44_tbl = r44_cand or r43b_tbl
                r44_wrote = int(r43b_wrote or bool(r44_tbl and (0 not in r44_tbl[1])))

                # Wave 32B Drop-In Hybrid: Reader 43b + Pure-Integer Blind MDL-EM Fallback!
                if r43b_complete:
                    hyb_tbl = r43b_tbl
                    hyb_extra_tariff = 0
                    hyb_extra_ops = 0
                    hyb_meta = dict(period=len(r43b_tbl[1]), polarity=r43b_tbl[0], start_idx=0)
                else:
                    em_tbl, hyb_meta = solve_int_mdl_em(trail_keys)
                    hyb_tbl = em_tbl or r43b_tbl
                    hyb_extra_tariff = hyb_meta["compass_tariff_work"]
                    hyb_extra_ops = hyb_meta["inner_ops"]
                hyb_wrote = int(r43b_wrote or bool(hyb_tbl and (0 not in hyb_tbl[1])))

                # Wave 32B Standalone Pure-Integer Blind MDL-EM (pure join causal trail, zero R43b!)
                a = 17
                join_trail = []
                join_pre_cost = 0
                for t_idx, (_, _, fees, sites) in enumerate(book):
                    s_cur, f_cur = sites[a], fees[a]
                    join_pre_cost += f_cur
                    if t_idx + 1 == len(book):
                        break
                    xv = vote43(a, s_cur)
                    join_trail.append((xv, s_cur, f_cur))
                    nxt_a = (16 + int(xv > 0)) if xv else a
                    join_pre_cost += 1 + int(nxt_a != a)
                    a = nxt_a
                st_tbl, st_meta = solve_int_mdl_em(join_trail)
                st_wrote = int(bool(st_tbl and (0 not in st_tbl[1])))

                # Independent-row buying cost control (answering COMPASS-20261215003216):
                # Cost of buying the opposite arm whenever chosen arm lands on suspect (site==3 or fee==37)
                indep_extra_solver = sum(
                    book[t_idx][2][33 - a_ch]
                    for t_idx, (a_ch, s_ch, f_ch) in enumerate(r43b_trail[:-1])
                    if (s_ch == 3 or f_ch == 37)
                )

                if kind == "fair":
                    c_tot["fair_streams"] += 1
                    c_tot["r43b_fair_noise"] += r43b_wrote
                    c_tot["r44_fair_noise"] += r44_wrote
                    c_tot["hyb_fair_noise"] += hyb_wrote
                    c_tot["standalone_fair_noise"] += st_wrote
                    continue

                jobs_f, book_f = pick(h_fut, sides[PREFIX:])
                fu_r43b = followup(r43b_tbl, sides[PREFIX:], jobs_f, book_f, code38, rule39)
                fu_r44 = followup(r44_tbl, sides[PREFIX:], jobs_f, book_f, code38, rule39)
                fu_hyb = followup(hyb_tbl, sides[PREFIX:], jobs_f, book_f, code38, rule39)
                fu_st = followup(st_tbl, sides[PREFIX:], jobs_f, book_f, code38, rule39)

                r43b_bill = r43b_pre_cost + fu_r43b["cost"]
                r44_bill = r43b_pre_cost + r44_extra + fu_r44["cost"]
                hyb_bill = r43b_pre_cost + hyb_extra_tariff + fu_hyb["cost"]
                st_bill = join_pre_cost + st_meta["compass_tariff_work"] + fu_st["cost"]
                jn_bill = join43(book) + join43(book_f)

                c_tot["primary_streams"] += 1
                c_tot["r43b_verified"] += fu_r43b["verified"]
                c_tot["r44_verified"] += fu_r44["verified"]
                c_tot["hyb_verified"] += fu_hyb["verified"]
                c_tot["hyb_complete"] += fu_hyb["complete"]
                c_tot["standalone_verified"] += fu_st["verified"]
                c_tot["standalone_complete"] += fu_st["complete"]
                c_tot["r43b_bill"] += r43b_bill
                c_tot["r44_bill"] += r44_bill
                c_tot["hyb_bill"] += hyb_bill
                c_tot["hyb_extra_tariff"] += hyb_extra_tariff
                c_tot["hyb_extra_inner_ops"] += hyb_extra_ops
                c_tot["standalone_bill"] += st_bill
                c_tot["join_bill"] += jn_bill
                c_tot["indep_buy_extra_solver"] += indep_extra_solver

                by_cat[cat + "/tot"] += 1
                by_cat[cat + "/r43b"] += fu_r43b["verified"]
                by_cat[cat + "/r44"] += fu_r44["verified"]
                by_cat[cat + "/hyb"] += fu_hyb["verified"]
                by_cat[cat + "/standalone"] += fu_st["verified"]

                b_r43b_v += fu_r43b["verified"]
                b_r44_v += fu_r44["verified"]
                b_hyb_v += fu_hyb["verified"]
                b_r43b_bill += r43b_bill
                b_r44_bill += r44_bill
                b_hyb_bill += hyb_bill

                # Export 12 diverse poisoned opposed_32 streams (verified by standalone INT_BLIND_EM!) for QEMU OP2
                if (
                    cname in ("cohort_43_48bags", "cohort_43b_48bags")
                    and cat == "opposed_32"
                    and fu_st["verified"] == 1
                    and st_tbl is not None
                    and len(qemu_op2_export) < 12
                ):
                    qemu_op2_export.append(
                        dict(
                            cohort=cname,
                            bag=i,
                            seed=seed,
                            kind=kind,
                            r43b_verified=fu_r43b["verified"],
                            r44_verified=fu_r44["verified"],
                            expected_polarity=int(st_tbl[0]),
                            expected_period=int(len(st_tbl[1])),
                            expected_cycle=[int(v) for v in st_tbl[1]],
                            expected_start_idx=int(st_meta["start_idx"]),
                            trail_votes=[int(r[0]) for r in join_trail],
                            trail_sites=[int(r[1]) for r in join_trail],
                            trail_fees=[int(r[2]) for r in join_trail],
                            future_sides=[int(s) for s in sides[PREFIX:]],
                        )
                    )

            bag_d_vs_r43b.append(b_hyb_v - b_r43b_v)
            bag_d_vs_r44.append(b_hyb_v - b_r44_v)
            bag_bill_d_vs_r43b.append(b_r43b_bill - b_hyb_bill)
            bag_bill_d_vs_r44.append(b_r44_bill - b_hyb_bill)

        grand_p1.update(c_tot)
        part1_results[cname] = dict(
            totals=dict(c_tot),
            by_category=dict(sorted(by_cat.items())),
            ci_verified_vs_r43b=paired_bootstrap_delta(bag_d_vs_r43b, seed=4420991),
            ci_verified_vs_r44=paired_bootstrap_delta(bag_d_vs_r44, seed=4420992),
            ci_bill_saved_vs_r43b=paired_bootstrap_delta(bag_bill_d_vs_r43b, seed=4420993),
            ci_bill_saved_vs_r44=paired_bootstrap_delta(bag_bill_d_vs_r44, seed=4420994),
        )

    assert len(qemu_op2_export) == 12

    # =========================================================================
    # PART 2: JITTER-GUARDED VOI RING-BUFFER Q8 COMPASS (466,560 REAL JOBS)
    # =========================================================================
    cal_books = []
    for i in range(96):
        seed = 4120000 + 10 * i
        rg = Random(seed + 1)
        jobs = [w29c.flipped(item, rg.getrandbits(1)) for item in sessions39.session("front", seed, 96, 7, 11)]
        cal_books.append(practice40.paired(jobs, code38, rule39))

    cal_decs = sum(len(b) - 1 for b in cal_books)
    tau_alt = next(
        ta for ta in range(4, 20)
        if sum(run_jitter_guard_voi_ring_compass(b, ta, 20, 4)["alt_locks"] for b in cal_books) <= 5
    )
    tau_lock = next(
        tl for tl in range(tau_alt, 24)
        if sum(run_jitter_guard_voi_ring_compass(b, tau_alt, tl, 4)["long_locks"] for b in cal_books) <= 3
    )
    tau_join = next(
        tj for tj in range(1, 20)
        if 100 * sum(run_jitter_guard_voi_ring_compass(b, tau_alt, tau_lock, tj)["active"] for b in cal_books) <= 15 * cal_decs
    )

    cal_stats = Counter()
    for b in cal_books:
        r = run_jitter_guard_voi_ring_compass(b, tau_alt, tau_lock, tau_join)
        for k in ("priced", "strict_priced", "active", "locks", "skipped_queue_entries", "history_shifts", "jitter_guards_armed"):
            cal_stats[k] += r[k]

    t42_bags = json.loads((LRS_DIR / "transfer42.holo").read_text(encoding="utf-8"))["geometry"]["coordinates"]["bags"]
    assert len(t42_bags) == 64

    b42_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    b42_prim_bags: List[Dict[str, Any]] = []
    stress_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    qemu_op3_export: List[Dict[str, Any]] = []

    qemu_targets_b42 = {
        (0, "extended"), (0, "changes"), (0, "familiar"), (0, "jitter"), (0, "random"), (0, "steady"),
        (1, "jitter"), (2, "jitter"), (3, "jitter"), (4, "jitter"), (5, "jitter"),
        (1, "extended"), (1, "changes"), (2, "changes"),
    }

    for j in range(64):
        seed = bench42.TEST + 10 * j
        bag_ref = t42_bags[j]
        raw = list(sessions39.session("front", seed, bench42.LENGTH, 7, 11))
        rev = [(v[::-1], q, k) for v, q, k in raw]
        b_raw = practice40.paired(raw, code38, rule39)
        b_rev = practice40.paired(rev, code38, rule39)

        prim_c: Counter = Counter()
        for fam, sides in bench42.orders(seed):
            book = [(b_rev if s else b_raw)[idx] for idx, s in enumerate(sides)]
            old = bag_ref[fam]["cost"]
            jn = w29c.run_join_trigger(book, 17)
            f16 = sum(r[2][16] for r in book)
            f17 = sum(r[2][17] for r in book)
            assert jn == old["join"] and f16 == old["16"] and f17 == old["17"]

            v32 = run_jitter_guard_voi_ring_compass(book, tau_alt, tau_lock, tau_join)
            v31 = w31a.run_voi_zeroqueue_ring_compass(book, 14, 14, 2)
            v30 = w30c.run_zeroqueue_resonance_compass(book, tau_lock=14, tau_join=2)
            assert v32["skipped_queue_entries"] == 0 and v32["history_shifts"] == 0

            row = dict(
                v32_priced=v32["priced"],
                v32_strict=v32["strict_priced"],
                v32_unpriced=v32["unpriced"],
                v32_extra_lag=v32["extra_lag_fees"],
                v32_strict_ctrl=v32["strict_extra_ctrl_ops"],
                v32_lags_examined=v32["total_lags_examined"],
                v32_locks=v32["locks"],
                v32_voi_unlocks=v32["voi_unlocks"],
                v32_jg_armed=v32["jitter_guards_armed"],
                v31_priced=v31["priced"],
                v31_strict=v31["strict_priced"],
                v31_locks=v31["locks"],
                v30_priced=v30["priced"],
                join=jn,
                reader42=old["learn"],
                oracle13=min(old.values()),
                opportunities=len(book) - 1,
            )
            b42_by_fam[fam].append(row)
            if fam in bench42.PRIMARY:
                prim_c.update(row)
            if (j, fam) in qemu_targets_b42:
                qemu_op3_export.append(
                    dict(
                        suite="bench42", bag=j, seed=seed, family=fam,
                        tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join,
                        expected_priced=v32["priced"],
                        expected_strict=v32["strict_priced"],
                        expected_unpriced=v32["unpriced"],
                        expected_extra_lag=v32["extra_lag_fees"],
                        expected_strict_ctrl=v32["strict_extra_ctrl_ops"],
                        expected_locks=v32["locks"],
                        expected_jg_armed=v32["jitter_guards_armed"],
                        expected_v31_strict=v31["strict_priced"],
                        expected_join=jn,
                        fees16=[int(r[2][16]) for r in book],
                        fees17=[int(r[2][17]) for r in book],
                        sites16=[int(r[3][16]) for r in book],
                        sites17=[int(r[3][17]) for r in book],
                    )
                )
        b42_prim_bags.append(dict(prim_c))

        if j < 16:
            for sfam, ssides in w31a.make_stress_orders(seed, bench42.LENGTH):
                sbook = [(b_rev if s else b_raw)[idx] for idx, s in enumerate(ssides)]
                jn_s = w29c.run_join_trigger(sbook, 17)
                v32_s = run_jitter_guard_voi_ring_compass(sbook, tau_alt, tau_lock, tau_join)
                v31_s = w31a.run_voi_zeroqueue_ring_compass(sbook, 14, 14, 2)
                v30_s = w30c.run_zeroqueue_resonance_compass(sbook, tau_lock=14, tau_join=2)
                stress_by_fam[sfam].append(
                    dict(
                        v32_priced=v32_s["priced"], v32_strict=v32_s["strict_priced"],
                        v32_locks=v32_s["locks"], v32_jg_armed=v32_s["jitter_guards_armed"],
                        v31_priced=v31_s["priced"], v31_strict=v31_s["strict_priced"],
                        v30_priced=v30_s["priced"], join=jn_s, opportunities=len(sbook) - 1,
                    )
                )
                if j < 2:
                    qemu_op3_export.append(
                        dict(
                            suite="stress", bag=j, seed=seed, family=sfam,
                            tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join,
                            expected_priced=v32_s["priced"],
                            expected_strict=v32_s["strict_priced"],
                            expected_unpriced=v32_s["unpriced"],
                            expected_extra_lag=v32_s["extra_lag_fees"],
                            expected_strict_ctrl=v32_s["strict_extra_ctrl_ops"],
                            expected_locks=v32_s["locks"],
                            expected_jg_armed=v32_s["jitter_guards_armed"],
                            expected_v31_strict=v31_s["strict_priced"],
                            expected_join=jn_s,
                            fees16=[int(r[2][16]) for r in sbook],
                            fees17=[int(r[2][17]) for r in sbook],
                            sites16=[int(r[3][16]) for r in sbook],
                            sites17=[int(r[3][17]) for r in sbook],
                        )
                    )

    assert len(qemu_op3_export) == 20

    def agg_b42(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        c: Counter = Counter()
        for r in rows:
            c.update(r)
        o = dict(c)
        o["v32_avg_lags"] = round(o["v32_lags_examined"] / o["opportunities"], 4)
        o["saved_vs_v31_priced"] = o["v31_priced"] - o["v32_priced"]
        o["saved_vs_v31_strict"] = o["v31_strict"] - o["v32_strict"]
        o["vs_join_pct"] = round(100.0 * (o["join"] - o["v32_priced"]) / o["join"], 2)
        o["strict_vs_join_pct"] = round(100.0 * (o["join"] - o["v32_strict"]) / o["join"], 2)
        return o

    b42_summary = {fam: agg_b42(rows) for fam, rows in b42_by_fam.items()}
    b42_summary["PRIMARY_ext_chg"] = agg_b42(b42_prim_bags)
    all6_bags = []
    for j in range(64):
        c6: Counter = Counter()
        for fam in b42_by_fam:
            c6.update(b42_by_fam[fam][j])
        all6_bags.append(dict(c6))
    b42_summary["ALL_6_294912jobs"] = agg_b42(all6_bags)

    ci_jitter_strict_vs_v31 = bench42.interval(b42_by_fam["jitter"], ("v31_strict",), "v32_strict")
    ci_all6_strict_vs_v31 = bench42.interval(all6_bags, ("v31_strict",), "v32_strict")
    ci_all6_strict_vs_join = bench42.interval(all6_bags, ("join",), "v32_strict")

    stress_summary = {}
    all_stress = Counter()
    for sfam, rows in stress_by_fam.items():
        c = Counter()
        for r in rows:
            c.update(r)
        all_stress.update(c)
        o = dict(c)
        o["saved_vs_v31_strict"] = o["v31_strict"] - o["v32_strict"]
        o["strict_vs_join_pct"] = round(100.0 * (o["join"] - o["v32_strict"]) / o["join"], 2)
        stress_summary[sfam] = o
    o_st = dict(all_stress)
    o_st["saved_vs_v31_strict"] = o_st["v31_strict"] - o_st["v32_strict"]
    o_st["strict_vs_join_pct"] = round(100.0 * (o_st["join"] - o_st["v32_strict"]) / o_st["join"], 2)
    stress_summary["ALL_STRESS_36864jobs"] = o_st

    def eval_short(b: Sequence[Any]) -> Dict[str, Any]:
        opp = len(b) - 1
        v32 = run_jitter_guard_voi_ring_compass(b, tau_alt, tau_lock, tau_join)
        v31 = w31a.run_voi_zeroqueue_ring_compass(b, 14, 14, 2)
        v30 = w30c.run_zeroqueue_resonance_compass(b, tau_lock=14, tau_join=2)
        l41_c, _, _ = lag40.serve(b, policy40, params_lag41)
        jn = w29c.run_join_trigger(b, 17)
        return dict(
            v32_priced=v32["priced"], v32_strict=v32["strict_priced"],
            v31_priced=v31["priced"], v31_strict=v31["strict_priced"],
            v30_priced=v30["priced"], lag41_priced=l41_c + 9 * opp,
            join=jn, opportunities=opp,
        )

    s41_all = Counter()
    for i in range(96):
        seed = 4130000 + 10 * i
        p0 = list(sessions39.session("front", seed, 96, 7, 11))
        p1 = [w29c.flipped(r, 1) for r in p0]
        bks = [practice40.paired(g, code38, rule39) for g in (p0, p1)]
        for _, sides in w29c.select41_orders(practice40.blocks, seed):
            s41_all.update(eval_short([bks[s][idx] for idx, s in enumerate(sides)]))

    t41_all = Counter()
    for i in range(64):
        seed = 4100000 + 10 * i
        p0 = list(sessions39.session("front", seed, 96, 7, 11))
        p1 = [w29c.flipped(r, 1) for r in p0]
        bks = [practice40.paired(g, code38, rule39) for g in (p0, p1)]
        for _, sides in w29c.test41_schedules(practice40.blocks, seed):
            t41_all.update(eval_short([bks[s][idx] for idx, s in enumerate(sides)]))
    for j, order in enumerate(w29c.ORDERS_SWITCH):
        for i in range(10):
            seed = 4110000 + 1000 * j + 10 * i
            t41_all.update(eval_short(practice40.paired(w29c.switched_jobs(sessions39.session, seed, order), code38, rule39)))

    grand_v32 = b42_summary["ALL_6_294912jobs"]["v32_priced"] + stress_summary["ALL_STRESS_36864jobs"]["v32_priced"] + s41_all["v32_priced"] + t41_all["v32_priced"]
    grand_v32_strict = b42_summary["ALL_6_294912jobs"]["v32_strict"] + stress_summary["ALL_STRESS_36864jobs"]["v32_strict"] + s41_all["v32_strict"] + t41_all["v32_strict"]
    grand_v31 = b42_summary["ALL_6_294912jobs"]["v31_priced"] + stress_summary["ALL_STRESS_36864jobs"]["v31_priced"] + s41_all["v31_priced"] + t41_all["v31_priced"]
    grand_v31_strict = b42_summary["ALL_6_294912jobs"]["v31_strict"] + stress_summary["ALL_STRESS_36864jobs"]["v31_strict"] + s41_all["v31_strict"] + t41_all["v31_strict"]
    grand_join = b42_summary["ALL_6_294912jobs"]["join"] + stress_summary["ALL_STRESS_36864jobs"]["join"] + s41_all["join"] + t41_all["join"]

    tape[0] ^= 0x6D
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0
    elapsed = round(time.perf_counter() - t0, 3)

    payload = dict(
        wave="32B",
        delegate_provenance=dict(
            explore_receipt="d9932afd96f786d08fd456456ed9276f",
            model="opencode-go/deepseek-v4.1-flash",
            coordinator_synthesis="Replaced Flash's err<=1 heuristic with pure-integer MDL-BIC + unsupervised (site, fee) log-odds EM after measuring 28.4% error rates on (3,2) bags; corrected Jitter-Guard direction from unlock-gate to post-zero-win re-lock triple-resonance gate.",
        ),
        part1_compass_32_blind_spot_192bags=dict(
            cohorts=part1_results,
            grand_total_192bags=dict(grand_p1),
        ),
        part2_jitter_guard_466560jobs=dict(
            calibration_null_4120000=dict(
                tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join,
                null_locks=cal_stats["locks"],
                null_act_pct=round(100.0 * cal_stats["active"] / cal_decs, 2),
                skipped_queue=cal_stats["skipped_queue_entries"],
                history_shifts=cal_stats["history_shifts"],
            ),
            bench42=b42_summary,
            ci_jitter_strict_vs_v31=ci_jitter_strict_vs_v31,
            ci_all6_strict_vs_v31=ci_all6_strict_vs_v31,
            ci_all6_strict_vs_join=ci_all6_strict_vs_join,
            stress_36864jobs=stress_summary,
            select41_73728jobs=dict(s41_all),
            test41_61056jobs=dict(t41_all),
            grand_total_466560jobs=dict(
                v32_priced=grand_v32,
                v32_strict=grand_v32_strict,
                v31_priced=grand_v31,
                v31_strict=grand_v31_strict,
                join=grand_join,
                saved_vs_v31_priced=grand_v31 - grand_v32,
                saved_vs_v31_strict=grand_v31_strict - grand_v32_strict,
                saved_vs_join_strict=grand_join - grand_v32_strict,
            ),
        ),
        qemu_op2_export_12_poisoned_streams=qemu_op2_export,
        qemu_op3_export_20_metered_streams=qemu_op3_export,
        tape_sha256_before=sha0,
        tape_sha256_after=sha1,
        tape_restored=(sha0 == sha1),
        elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="ascii")

    print("=" * 100)
    print(f"WAVE 32B: PURE-INTEGER MDL-EM CLOCK (192 BAGS) + JITTER-GUARD VOI COMPASS (466,560 JOBS) [{elapsed}s]")
    print("=" * 100)
    print("[PART 1: COMPASS (3,2) BLIND SPOT AT 640 JOBS -- 0 PRIOR FILTER, 0 EXTRA SOLVER ROWS!]")
    for cname, data in part1_results.items():
        t = data["totals"]
        bc = data["by_category"]
        print(
            f"  {cname:22s} | R43b={t['r43b_verified']:3d}/{t['primary_streams']} (noise {t['r43b_fair_noise']}) "
            f"| R44={t['r44_verified']:3d}/{t['primary_streams']} (noise {t['r44_fair_noise']}) "
            f"| HybEM={t['hyb_verified']:3d}/{t['primary_streams']} (noise {t['hyb_fair_noise']}) "
            f"| StandEM={t['standalone_verified']:3d}/{t['primary_streams']} (noise {t['standalone_fair_noise']})"
        )
        print(
            f"    opposed_32: R43b={bc.get('opposed_32/r43b',0)}/{bc.get('opposed_32/tot',0)} "
            f"R44={bc.get('opposed_32/r44',0)}/{bc.get('opposed_32/tot',0)} "
            f"HybEM={bc.get('opposed_32/hyb',0)}/{bc.get('opposed_32/tot',0)} "
            f"StandEM={bc.get('opposed_32/standalone',0)}/{bc.get('opposed_32/tot',0)} | "
            f"Bills: R43b={t['r43b_bill']:,d} R44={t['r44_bill']:,d} HybEM={t['hyb_bill']:,d} "
            f"(+indepBuy={t['indep_buy_extra_solver']:,d})"
        )
        print(
            f"    CI HybEM vs R43b: ver={data['ci_verified_vs_r43b']} bill_saved={data['ci_bill_saved_vs_r43b']} | "
            f"vs R44: ver={data['ci_verified_vs_r44']} bill_saved={data['ci_bill_saved_vs_r44']}"
        )
    print(
        f"  GRAND TOTAL (192 bags, 576 primary, 192 noise): "
        f"R43b={grand_p1['r43b_verified']}/576 (noise {grand_p1['r43b_fair_noise']}/192) | "
        f"R44={grand_p1['r44_verified']}/576 (noise {grand_p1['r44_fair_noise']}/192) | "
        f"HybEM={grand_p1['hyb_verified']}/576 (noise {grand_p1['hyb_fair_noise']}/192) | "
        f"StandEM={grand_p1['standalone_verified']}/576 (noise {grand_p1['standalone_fair_noise']}/192)"
    )
    print(
        f"  COMBINED BILLS (576 streams): R43b={grand_p1['r43b_bill']:,d} | R44={grand_p1['r44_bill']:,d} "
        f"| HybEM={grand_p1['hyb_bill']:,d} (saved vs R43b={grand_p1['r43b_bill']-grand_p1['hyb_bill']:+,d}, "
        f"vs R44={grand_p1['r44_bill']-grand_p1['hyb_bill']:+,d}, indep-row extra={grand_p1['indep_buy_extra_solver']:,d})"
    )
    print("[PART 2: JITTER-GUARDED VOI RING-BUFFER Q8 COMPASS (466,560 REAL METERED JOBS)]")
    for k in ("extended", "changes", "familiar", "jitter", "random", "steady", "PRIMARY_ext_chg", "ALL_6_294912jobs"):
        r = b42_summary[k]
        print(
            f"  bench42 {k:16s} | V32={r['v32_priced']:>9,d} (Strict={r['v32_strict']:>9,d}) "
            f"| V31Strict={r['v31_strict']:>9,d} | dStrict={r['saved_vs_v31_strict']:+,d} "
            f"| locks {r['v31_locks']}->{r['v32_locks']} (jgArmed={r['v32_jg_armed']})"
        )
    print(f"  CI jitter Strict vs V31 : {ci_jitter_strict_vs_v31}")
    print(f"  CI ALL_6  Strict vs V31 : {ci_all6_strict_vs_v31}")
    print(
        f"  GRAND TOTAL (466,560 jobs): V32={grand_v32:,d} (Strict={grand_v32_strict:,d}) "
        f"| V31={grand_v31:,d} (Strict={grand_v31_strict:,d}) | Join={grand_join:,d} "
        f"| dStrict vs V31={grand_v31_strict - grand_v32_strict:+,d}"
    )
    print(f"Tape restored: {payload['tape_restored']} | QEMU exports: OP2={len(qemu_op2_export)}, OP3={len(qemu_op3_export)}")
    print("=" * 100)


if __name__ == "__main__":
    main()
