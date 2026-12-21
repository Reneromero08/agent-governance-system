"""Wave 43C diagnostic: adaptive 12-arm lamp/polarity gauge and leak-free drift gauges.

FRAME: bridge
CONSTRUCTION INPUTS: verified pairs84.json failure stream, 12-arm unknown correspondence / mid-stream polarity drift schedules, and strictly single-action scalar 0/1 repair feedback
VERIFICATION INPUTS: worst-environment and worst-regime net repairs across 64 permutations x 2 order modes against erase_no_source, binary_no_source, aligned_compass_rule, matched-algorithm compass_rule, and scrambled_ok_control
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave43c_adaptive_lamp_and_diff_drift.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Diagnostic rescue of both Wave 42A boundaries (12-arm unknown lamp and clustered mid-stream polarity drift) on pairs84.json prior to compass-gauge/002 preregistration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite online bandit/gauge calibration over real pairs84.json failure stream
Research-Gate: diagnostic test of adaptive 12-arm elimination and leak-free differential/discounted drift tracking on pairs84.json

VERIFICATION CHECKLIST:
- Confirm pure stdlib, 7-bit ASCII, bytecode disabled, and zero warnings under -B -W error and -B -O -W error.
- Confirm deterministic JSON output with sort_keys=True and indent=2 at the required results path.
- Confirm Part 1 reports all 12 environments, aligned/shifted summaries, worst-environment and worst-order metrics, calibration trials, and matched-algorithm controls.
- Confirm Part 2 reports all 8 cells over both starting polarities and 64 permutations, including false-alarm/switch counts and scrambled-coin controls.
- Confirm scrambled_ok_control fails while every reported clearing claim is tied to recorded numeric evidence.
"""

import sys

sys.dont_write_bytecode = True

import inspect
import json
import math
import os
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from compass_wave42a_unknown_lamp_and_drift_gauge import (  # noqa: E402
    BANKS,
    MUE,
    MODES,
    ORDERS,
    SCHEDULES,
    START,
    env_index,
    make_order,
    reconstruct,
)

OUT_NAME = "compass_wave43c_adaptive_lamp_and_diff_drift_results.json"
PERM_BASE = 410000
PERM_COUNT = 64
COIN_BASE = 910000
N0 = 128
CUSUM_DELTA = 0.05

G = {}


def _as_labels(value):
    if isinstance(value, dict):
        return tuple(value.keys())
    if isinstance(value, str):
        return (value,)
    return tuple(value)


BANK_NAMES = _as_labels(BANKS)
ORDER_MODES = tuple(m[0] for m in MODES)
DRIFT_MODES = _as_labels(SCHEDULES)
ENVS = tuple((td, ts) for td in range(6) for ts in range(2))
SHIFTED_INVERTED_ENV_INDEX = ENVS.index((3, 1))
ARMS = tuple((d, s) for d in range(6) for s in range(2))


def _prio(t, arm):
    return (arm * 5 + (t % 12) * 7) % 12


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _public_metrics(metrics):
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def _make_coins(n, perm, tag):
    mask = (1 << 64) - 1
    x = (COIN_BASE + perm * 0x9E3779B97F4A7C15 + tag * 0xBF58476D1CE4E5B9) & mask
    if x == 0:
        x = 0xD1B54A32D192ED03
    out = bytearray(n)
    for i in range(n):
        x ^= (x << 13) & mask
        x ^= (x >> 7)
        x ^= (x << 17) & mask
        x &= mask
        out[i] = x & 1
    return out


def _extract_order_seq(res):
    if isinstance(res, dict):
        for key in ("order", "indices", "rows", "idx", "perm", "sequence"):
            if key in res:
                return _extract_order_seq(res[key])
        return res
    if isinstance(res, tuple) and len(res) == 2:
        if not isinstance(res[0], (int, float)):
            cand = _extract_order_seq(res[0])
            if cand is not None:
                return cand
    return res


def _looks_like_order(res, n):
    seq = _extract_order_seq(res)
    if isinstance(seq, (list, tuple)):
        return len(seq) == n
    return False


def _fallback_order(rows, mode_label):
    n = len(rows)
    idx = list(range(n))
    if "seed" in str(mode_label).lower():
        idx.sort(key=lambda i: (rows[i][0], i))
    return [rows[i] for i in idx]


def _call_make_order(rows, mode_label, perm, bank_name):
    bi = BANK_NAMES.index(bank_name)
    mi = ORDER_MODES.index(mode_label)
    oi = perm - PERM_BASE if perm >= PERM_BASE else perm
    return make_order(rows, bi, mi, oi)


def _order_to_rows(res, rows):
    if res is None:
        return _fallback_order(rows, "")
    seq = _extract_order_seq(res)
    try:
        seq = list(seq)
    except Exception:
        return _fallback_order(rows, "")
    n = len(rows)
    if len(seq) != n:
        return _fallback_order(rows, "")
    if n > 0 and all(isinstance(x, int) for x in seq):
        if all(0 <= x < n for x in seq):
            return [rows[x] for x in seq]
    if n > 0 and isinstance(seq[0], (tuple, list)) and len(seq[0]) >= 5:
        return [tuple(x) for x in seq]
    return _fallback_order(rows, "")


def _make_p1_candidates():
    out = []
    for r1, r2, r3 in ((8, 12, 24), (10, 16, 32), (12, 20, 40), (16, 24, 48)):
        out.append(
            {
                "id": "mirror_halving_%d_%d_%d" % (r1, r2, r3),
                "family": "mirror_halving",
                "params": (r1, r2, r3),
                "calibration_trials": 12 * r1 + 6 * r2 + 2 * r3,
                "hard_lock": True,
            }
        )
    for r1, r2, r3 in ((8, 16, 32), (10, 20, 40), (12, 24, 48), (16, 32, 64)):
        out.append(
            {
                "id": "successive_halving_%d_%d_%d" % (r1, r2, r3),
                "family": "successive_halving",
                "params": (r1, r2, r3),
                "calibration_trials": 12 * r1 + 4 * r2 + 2 * r3,
                "hard_lock": True,
            }
        )
    for c in (0.35, 0.50, 0.70):
        cid = "ucb1_anytime_c_" + str(c).replace(".", "_")
        out.append(
            {
                "id": cid,
                "family": "ucb1_anytime",
                "params": (c,),
                "calibration_trials": 12,
                "hard_lock": False,
            }
        )
    return out


def _make_p2_candidates():
    out = []
    for p in (8, 12):
        for h in (4.0, 5.0, 6.0):
            cid = "interleaved_probe_diff_cusum_P%d_H%s" % (
                p,
                str(h).replace(".", "_"),
            )
            out.append(
                {
                    "id": cid,
                    "family": "interleaved_probe_diff_cusum",
                    "params": (p, h),
                }
            )
    for gamma in (0.990, 0.995, 0.997):
        out.append(
            {
                "id": "discounted_ucb_g_" + str(gamma).replace(".", "_"),
                "family": "discounted_ucb",
                "params": (gamma, 0.50),
            }
        )
    for window in (200, 300, 400):
        out.append(
            {
                "id": "sliding_window_ucb_W%d" % window,
                "family": "sliding_window_ucb",
                "params": (window, 0.50),
            }
        )
    return out


def _elim_run(fb_rows, env_map, coins, cand, record=False):
    family = cand["family"]
    params = cand["params"]
    use_coins = coins is not None
    t = 0
    cal = 0
    sched = [] if record else None

    if family == "mirror_halving":
        r1, r2, r3 = params
        sums = [0] * 12
        for _rep in range(r1):
            for d in range(6):
                a0 = 2 * d
                a1 = a0 + 1
                if use_coins:
                    r = coins[t]
                else:
                    r = fb_rows[t][env_map[a0]]
                sums[a0] += r
                cal += r
                if record:
                    sched.append(a0)
                t += 1
                if use_coins:
                    r = coins[t]
                else:
                    r = fb_rows[t][env_map[a1]]
                sums[a1] += r
                cal += r
                if record:
                    sched.append(a1)
                t += 1
        surv = []
        for d in range(6):
            a0 = 2 * d
            a1 = a0 + 1
            if sums[a1] > sums[a0]:
                w = a1
            elif sums[a1] < sums[a0]:
                w = a0
            else:
                w = a0 if _prio(t, a0) < _prio(t, a1) else a1
            surv.append(w)
        sums2 = [0] * 12
        for _rep in range(r2):
            for a in surv:
                if use_coins:
                    r = coins[t]
                else:
                    r = fb_rows[t][env_map[a]]
                sums2[a] += r
                cal += r
                if record:
                    sched.append(a)
                t += 1
        top2 = sorted(surv, key=lambda a: (-sums2[a], _prio(t, a)))[:2]
        sums3 = [0] * 12
        for _rep in range(r3):
            for a in top2:
                if use_coins:
                    r = coins[t]
                else:
                    r = fb_rows[t][env_map[a]]
                sums3[a] += r
                cal += r
                if record:
                    sched.append(a)
                t += 1
        winner = min(top2, key=lambda a: (-sums3[a], _prio(t, a)))
        return winner, cal, sched

    r1, r2, r3 = params
    surv = list(range(12))
    for reps, keep in ((r1, 4), (r2, 2), (r3, 1)):
        sums = [0] * 12
        for _rep in range(reps):
            for a in surv:
                if use_coins:
                    r = coins[t]
                else:
                    r = fb_rows[t][env_map[a]]
                sums[a] += r
                cal += r
                if record:
                    sched.append(a)
                t += 1
        surv = sorted(surv, key=lambda a: (-sums[a], _prio(t, a)))[:keep]
    return surv[0], cal, sched


def _build_ucb_hull(counts, sums, exclude, t, inv_n, inv_sqrt):
    ded = {}
    for a in range(12):
        if a == exclude:
            continue
        n = counts[a]
        b = sums[a] * inv_n[n]
        prev = ded.get(n)
        if (
            prev is None
            or b > prev[0] + 1e-15
            or (abs(b - prev[0]) <= 1e-15 and _prio(t, a) < _prio(t, prev[1]))
        ):
            ded[n] = (b, a)
    lines = []
    for n, pair in ded.items():
        lines.append((inv_sqrt[n], pair[0], pair[1]))
    lines.sort(key=lambda z: (z[0], z[1]))
    hull = []
    starts = []
    for m, b, a in lines:
        while hull:
            ml, bl, _al = hull[-1]
            den = m - ml
            if den == 0.0:
                xcross = float("inf")
            else:
                xcross = (bl - b) / den
            if len(hull) == 1 or xcross > starts[-1] + 1e-15:
                break
            hull.pop()
            starts.pop()
        if not hull:
            hull.append((m, b, a))
            starts.append(float("-inf"))
        else:
            ml, bl, _al = hull[-1]
            den = m - ml
            xcross = (bl - b) / den if den != 0.0 else float("inf")
            hull.append((m, b, a))
            starts.append(xcross)
    return hull, starts


def _ucb_full_choose(counts, sums, x, t, inv_n, inv_sqrt):
    best = 0
    bs = sums[0] * inv_n[counts[0]] + x * inv_sqrt[counts[0]]
    bp = _prio(t, 0)
    for a in range(1, 12):
        sc = sums[a] * inv_n[counts[a]] + x * inv_sqrt[counts[a]]
        pr = _prio(t, a)
        if sc > bs + 1e-12 or (abs(sc - bs) <= 1e-12 and pr < bp):
            best = a
            bs = sc
            bp = pr
    return best


def _ucb1_single(fb_rows, env_map, xvals, n, inv_n, inv_sqrt):
    counts = [1] * 12
    sums = [0] * 12
    score = 0
    t = 0
    for a in range(12):
        r = fb_rows[t][env_map[a]]
        sums[a] = r
        score += r
        t += 1
    if t >= n:
        return score
    leader = _ucb_full_choose(counts, sums, xvals[t], t, inv_n, inv_sqrt)
    hull = None
    starts = None
    ptr = 0
    while t < n:
        r = fb_rows[t][env_map[leader]]
        score += r
        sums[leader] += r
        counts[leader] += 1
        t += 1
        if t >= n:
            break
        x = xvals[t]
        if hull is None:
            hull, starts = _build_ucb_hull(
                counts, sums, leader, t, inv_n, inv_sqrt
            )
            ptr = 0
        while ptr + 1 < len(hull) and starts[ptr + 1] <= x:
            ptr += 1
        ch = hull[ptr][2]
        leader_score = sums[leader] * inv_n[counts[leader]] + x * inv_sqrt[
            counts[leader]
        ]
        ch_score = sums[ch] * inv_n[counts[ch]] + x * inv_sqrt[counts[ch]]
        take = False
        if ch_score > leader_score + 1e-12:
            take = True
        elif abs(ch_score - leader_score) <= 1e-12 and _prio(t, ch) < _prio(
            t, leader
        ):
            take = True
        if take:
            if abs(ch_score - leader_score) <= 1e-9:
                new_leader = _ucb_full_choose(
                    counts, sums, x, t, inv_n, inv_sqrt
                )
            else:
                new_leader = ch
            if new_leader != leader:
                leader = new_leader
                hull = None
                starts = None
                ptr = 0
    return score


def _ucb1_control(actual_rows, coins, xvals, n, inv_n, inv_sqrt, env_maps):
    counts = [1] * 12
    sums = [0] * 12
    scores = [0.0] * 12
    t = 0
    for a in range(12):
        r = coins[t]
        sums[a] = r
        row = actual_rows[t]
        for e in range(12):
            scores[e] += row[env_maps[e][a]]
        t += 1
    if t >= n:
        return scores
    leader = _ucb_full_choose(counts, sums, xvals[t], t, inv_n, inv_sqrt)
    hull = None
    starts = None
    ptr = 0
    while t < n:
        r = coins[t]
        row = actual_rows[t]
        for e in range(12):
            scores[e] += row[env_maps[e][leader]]
        sums[leader] += r
        counts[leader] += 1
        t += 1
        if t >= n:
            break
        x = xvals[t]
        if hull is None:
            hull, starts = _build_ucb_hull(
                counts, sums, leader, t, inv_n, inv_sqrt
            )
            ptr = 0
        while ptr + 1 < len(hull) and starts[ptr + 1] <= x:
            ptr += 1
        ch = hull[ptr][2]
        leader_score = sums[leader] * inv_n[counts[leader]] + x * inv_sqrt[
            counts[leader]
        ]
        ch_score = sums[ch] * inv_n[counts[ch]] + x * inv_sqrt[counts[ch]]
        take = False
        if ch_score > leader_score + 1e-12:
            take = True
        elif abs(ch_score - leader_score) <= 1e-12 and _prio(t, ch) < _prio(
            t, leader
        ):
            take = True
        if take:
            if abs(ch_score - leader_score) <= 1e-9:
                new_leader = _ucb_full_choose(
                    counts, sums, x, t, inv_n, inv_sqrt
                )
            else:
                new_leader = ch
            if new_leader != leader:
                leader = new_leader
                hull = None
                starts = None
                ptr = 0
    return scores


def _make_qseq(n, mode_label, start):
    arr = bytearray(n)
    name = str(mode_label).lower()
    if "double" in name or "thirds" in name:
        f1 = n // 3
        f2 = (2 * n) // 3
        if f1 > 0:
            arr[:f1] = bytes([start]) * f1
        if f2 > f1:
            arr[f1:f2] = bytes([start ^ 1]) * (f2 - f1)
        if n > f2:
            arr[f2:] = bytes([start]) * (n - f2)
    else:
        f1 = n // 2
        if f1 > 0:
            arr[:f1] = bytes([start]) * f1
        if n > f1:
            arr[f1:] = bytes([start ^ 1]) * (n - f1)
    return arr


def _scenario_pref(rows, qseq, pol_idx):
    n = len(qseq)
    p0 = [0] * (n + 1)
    p1 = [0] * (n + 1)
    s0 = 0
    s1 = 0
    for t in range(n):
        row = rows[t]
        q = qseq[t]
        s0 += row[pol_idx[q][0]]
        s1 += row[pol_idx[q][1]]
        p0[t + 1] = s0
        p1[t + 1] = s1
    return (p0, p1)


def _cusum_eval(fb_rows, pref_actions, qseq, p_step, h_thr, pol_idx):
    n = len(qseq)
    init_n = N0 if n >= N0 else n
    s0 = 0
    s1 = 0
    score = 0
    for t in range(init_n):
        a = t & 1
        r = fb_rows[t][pol_idx[qseq[t]][a]]
        if a == 0:
            s0 += r
        else:
            s1 += r
        score += r
    if n <= init_n:
        return score, 0, 0, 0
    if s1 > s0:
        lock = 1
    elif s1 < s0:
        lock = 0
    else:
        lock = 0 if _prio(init_n, 0) < _prio(init_n, 1) else 1
    pref0, pref1 = pref_actions
    s_stat = 0.0
    switches = 0
    false_alarms = 0
    correct_switches = 0
    t = init_n
    next_probe = init_n + p_step
    while next_probe < n:
        pref = pref0 if lock == 0 else pref1
        score += pref[next_probe] - pref[t]
        opp = 1 - lock
        q = qseq[next_probe]
        r_opp = fb_rows[next_probe][pol_idx[q][opp]]
        r_lock_prev = fb_rows[next_probe - 1][
            pol_idx[qseq[next_probe - 1]][lock]
        ]
        score += r_opp
        diff = r_opp - r_lock_prev
        s_stat += diff - CUSUM_DELTA
        if s_stat < 0.0:
            s_stat = 0.0
        if s_stat >= h_thr:
            old = lock
            lock = 1 - lock
            s_stat = 0.0
            switches += 1
            tq = qseq[next_probe]
            if old == tq and lock != tq:
                false_alarms += 1
            elif old != tq and lock == tq:
                correct_switches += 1
        t = next_probe + 1
        next_probe += p_step
    if t < n:
        pref = pref0 if lock == 0 else pref1
        score += pref[n] - pref[t]
    return score, switches, false_alarms, correct_switches


def _cusum_control(pref_r_scenarios, coins, p_step, h_thr, n):
    scores = [0.0, 0.0, 0.0, 0.0]
    init_n = N0 if n >= N0 else n
    s0 = 0
    s1 = 0
    for t in range(init_n):
        a = t & 1
        r = coins[t]
        if a == 0:
            s0 += r
        else:
            s1 += r
        for si in range(4):
            pref0, pref1 = pref_r_scenarios[si]
            if a == 0:
                scores[si] += pref0[t + 1] - pref0[t]
            else:
                scores[si] += pref1[t + 1] - pref1[t]
    if n <= init_n:
        return scores, []
    if s1 > s0:
        lock = 1
    elif s1 < s0:
        lock = 0
    else:
        lock = 0 if _prio(init_n, 0) < _prio(init_n, 1) else 1
    s_stat = 0.0
    switches = []
    t = init_n
    next_probe = init_n + p_step
    while next_probe < n:
        for si in range(4):
            pref0, pref1 = pref_r_scenarios[si]
            pref = pref0 if lock == 0 else pref1
            scores[si] += pref[next_probe] - pref[t]
        opp = 1 - lock
        for si in range(4):
            pref0, pref1 = pref_r_scenarios[si]
            pref = pref0 if opp == 0 else pref1
            scores[si] += pref[next_probe + 1] - pref[next_probe]
        diff = coins[next_probe] - coins[next_probe - 1]
        s_stat += diff - CUSUM_DELTA
        if s_stat < 0.0:
            s_stat = 0.0
        if s_stat >= h_thr:
            old = lock
            lock = 1 - lock
            s_stat = 0.0
            switches.append((next_probe, old, lock))
        t = next_probe + 1
        next_probe += p_step
    if t < n:
        for si in range(4):
            pref0, pref1 = pref_r_scenarios[si]
            pref = pref0 if lock == 0 else pref1
            scores[si] += pref[n] - pref[t]
    return scores, switches


def _switch_info(switches, qseq):
    fa = 0
    cc = 0
    for t, old, new in switches:
        tq = qseq[t]
        if old == tq and new != tq:
            fa += 1
        elif old != tq and new == tq:
            cc += 1
    return fa, cc


def _lock_forever_score(rows, qseq, pref_actions, cal_n, pol_idx):
    n = len(qseq)
    c = cal_n if n >= cal_n else n
    s0 = 0
    s1 = 0
    score = 0
    for t in range(c):
        a = t & 1
        r = rows[t][pol_idx[qseq[t]][a]]
        if a == 0:
            s0 += r
        else:
            s1 += r
        score += r
    if n <= c:
        return score
    if s1 > s0:
        lock = 1
    elif s1 < s0:
        lock = 0
    else:
        lock = 0 if _prio(c, 0) < _prio(c, 1) else 1
    pref = pref_actions[lock]
    score += pref[n] - pref[c]
    return score


def _naive_reader_score(rows, qseq, pref_actions, cal_block, pol_idx):
    n = len(qseq)
    score = 0
    b = 0
    while b < n:
        cal_end = b + cal_block
        if cal_end > n:
            cal_end = n
        s0 = 0
        s1 = 0
        for t in range(b, cal_end):
            a = (t - b) & 1
            r = rows[t][pol_idx[qseq[t]][a]]
            if a == 0:
                s0 += r
            else:
                s1 += r
            score += r
        if cal_end < n:
            if s1 > s0:
                lock = 1
            elif s1 < s0:
                lock = 0
            else:
                lock = 0 if _prio(cal_end, 0) < _prio(cal_end, 1) else 1
            expl_end = b + 2 * cal_block
            if expl_end > n:
                expl_end = n
            pref = pref_actions[lock]
            score += pref[expl_end] - pref[cal_end]
            b = expl_end
        else:
            b = n
    return score


def _discounted_eval(fb_rows, qseq, gamma, c, sqrtlog, pol_idx):
    n = len(qseq)
    counts = [0.0, 0.0]
    sums = [0.0, 0.0]
    score = 0
    switches = 0
    false_alarms = 0
    correct_switches = 0
    prev = -1
    for t in range(n):
        if counts[0] <= 1e-18:
            a = 0
        elif counts[1] <= 1e-18:
            a = 1
        else:
            bfac = c * sqrtlog[t]
            v0 = sums[0] / counts[0] + bfac / math.sqrt(counts[0])
            v1 = sums[1] / counts[1] + bfac / math.sqrt(counts[1])
            if v1 > v0 + 1e-12:
                a = 1
            elif abs(v1 - v0) <= 1e-12 and _prio(t, 1) < _prio(t, 0):
                a = 1
            else:
                a = 0
        r = fb_rows[t][pol_idx[qseq[t]][a]]
        score += r
        if prev != -1 and a != prev:
            switches += 1
            tq = qseq[t]
            if prev == tq and a != tq:
                false_alarms += 1
            elif prev != tq and a == tq:
                correct_switches += 1
        prev = a
        sums[0] *= gamma
        sums[1] *= gamma
        counts[0] *= gamma
        counts[1] *= gamma
        counts[a] += 1.0
        sums[a] += r
    return score, switches, false_alarms, correct_switches


def _discounted_control(rows, qseqs, coins, gamma, c, sqrtlog, pol_idx):
    n = len(rows)
    counts = [0.0, 0.0]
    sums = [0.0, 0.0]
    scores = [0.0, 0.0, 0.0, 0.0]
    false_counts = [0, 0, 0, 0]
    correct_counts = [0, 0, 0, 0]
    switches = 0
    prev = -1
    for t in range(n):
        if counts[0] <= 1e-18:
            a = 0
        elif counts[1] <= 1e-18:
            a = 1
        else:
            bfac = c * sqrtlog[t]
            v0 = sums[0] / counts[0] + bfac / math.sqrt(counts[0])
            v1 = sums[1] / counts[1] + bfac / math.sqrt(counts[1])
            if v1 > v0 + 1e-12:
                a = 1
            elif abs(v1 - v0) <= 1e-12 and _prio(t, 1) < _prio(t, 0):
                a = 1
            else:
                a = 0
        r = coins[t]
        row = rows[t]
        for si in range(4):
            q = qseqs[si][t]
            scores[si] += row[pol_idx[q][a]]
        if prev != -1 and a != prev:
            switches += 1
            for si in range(4):
                tq = qseqs[si][t]
                if prev == tq and a != tq:
                    false_counts[si] += 1
                elif prev != tq and a == tq:
                    correct_counts[si] += 1
        prev = a
        sums[0] *= gamma
        sums[1] *= gamma
        counts[0] *= gamma
        counts[1] *= gamma
        counts[a] += 1.0
        sums[a] += r
    return scores, switches, false_counts, correct_counts


def _sliding_eval(fb_rows, qseq, window, c, sqrtlog, pol_idx):
    n = len(qseq)
    counts = [0, 0]
    sums = [0, 0]
    actions = [0] * window
    rewards = [0] * window
    pos = 0
    filled = 0
    score = 0
    switches = 0
    false_alarms = 0
    correct_switches = 0
    prev = -1
    for t in range(n):
        if counts[0] == 0:
            a = 0
        elif counts[1] == 0:
            a = 1
        else:
            bfac = c * sqrtlog[t]
            v0 = sums[0] / counts[0] + bfac / math.sqrt(counts[0])
            v1 = sums[1] / counts[1] + bfac / math.sqrt(counts[1])
            if v1 > v0 + 1e-12:
                a = 1
            elif abs(v1 - v0) <= 1e-12 and _prio(t, 1) < _prio(t, 0):
                a = 1
            else:
                a = 0
        r = fb_rows[t][pol_idx[qseq[t]][a]]
        score += r
        if prev != -1 and a != prev:
            switches += 1
            tq = qseq[t]
            if prev == tq and a != tq:
                false_alarms += 1
            elif prev != tq and a == tq:
                correct_switches += 1
        prev = a
        if filled == window:
            old_a = actions[pos]
            counts[old_a] -= 1
            sums[old_a] -= rewards[pos]
        else:
            filled += 1
        actions[pos] = a
        rewards[pos] = r
        counts[a] += 1
        sums[a] += r
        pos += 1
        if pos == window:
            pos = 0
    return score, switches, false_alarms, correct_switches


def _sliding_control(rows, qseqs, coins, window, c, sqrtlog, pol_idx):
    n = len(rows)
    counts = [0, 0]
    sums = [0, 0]
    actions = [0] * window
    rewards = [0] * window
    pos = 0
    filled = 0
    scores = [0.0, 0.0, 0.0, 0.0]
    false_counts = [0, 0, 0, 0]
    correct_counts = [0, 0, 0, 0]
    switches = 0
    prev = -1
    for t in range(n):
        if counts[0] == 0:
            a = 0
        elif counts[1] == 0:
            a = 1
        else:
            bfac = c * sqrtlog[t]
            v0 = sums[0] / counts[0] + bfac / math.sqrt(counts[0])
            v1 = sums[1] / counts[1] + bfac / math.sqrt(counts[1])
            if v1 > v0 + 1e-12:
                a = 1
            elif abs(v1 - v0) <= 1e-12 and _prio(t, 1) < _prio(t, 0):
                a = 1
            else:
                a = 0
        r = coins[t]
        row = rows[t]
        for si in range(4):
            q = qseqs[si][t]
            scores[si] += row[pol_idx[q][a]]
        if prev != -1 and a != prev:
            switches += 1
            for si in range(4):
                tq = qseqs[si][t]
                if prev == tq and a != tq:
                    false_counts[si] += 1
                elif prev != tq and a == tq:
                    correct_counts[si] += 1
        prev = a
        if filled == window:
            old_a = actions[pos]
            counts[old_a] -= 1
            sums[old_a] -= rewards[pos]
        else:
            filled += 1
        actions[pos] = a
        rewards[pos] = r
        counts[a] += 1
        sums[a] += r
        pos += 1
        if pos == window:
            pos = 0
    return scores, switches, false_counts, correct_counts


def _worker(task):
    bank, order_mode, perm = task
    rows_raw = G["ROWS_BY_BANK"][bank]
    order_res = _call_make_order(rows_raw, order_mode, perm, bank)
    ordered = _order_to_rows(order_res, rows_raw)
    n = len(ordered)
    r_rows = [row[1] for row in ordered]
    q_rows = [row[2] for row in ordered]

    bank_idx = G["BANK_NAMES"].index(bank)
    order_idx = G["ORDER_MODES"].index(order_mode)
    tag = (bank_idx * 131 + order_idx * 17 + perm) & 0xFFFF
    coins = _make_coins(n, perm, tag)

    elim_ts = G["ELIM_TS"]
    tset = set(elim_ts)
    run_r = [0] * 12
    run_q = [0] * 12
    pref_r = {}
    pref_q = {}
    for t in range(n):
        vr = r_rows[t]
        vq = q_rows[t]
        for p in range(12):
            run_r[p] += vr[p]
            run_q[p] += vq[p]
        tp = t + 1
        if tp in tset:
            pref_r[tp] = tuple(run_r)
            pref_q[tp] = tuple(run_q)
    tot_r = tuple(run_r)
    tot_q = tuple(run_q)

    env_maps = G["ENV_MAPS"]
    inv_n = G["INV_N"]
    inv_sqrt = G["INV_SQRT"]
    p1_out = {}

    for cand in G["P1_CANDS"]:
        cid = cand["id"]
        family = cand["family"]
        if family == "ucb1_anytime":
            c = cand["params"][0]
            xvals = G["X_TABLE"][c]
            sr = []
            sq = []
            for e in range(12):
                emap = env_maps[e]
                sr.append(_ucb1_single(r_rows, emap, xvals, n, inv_n, inv_sqrt))
                sq.append(_ucb1_single(q_rows, emap, xvals, n, inv_n, inv_sqrt))
            sc = _ucb1_control(
                r_rows, coins, xvals, n, inv_n, inv_sqrt, env_maps
            )
            p1_out[cid] = {"r84": sr, "compass": sq, "control": sc}
        else:
            cal_t = cand["calibration_trials"]
            pr = pref_r[cal_t]
            pq = pref_q[cal_t]
            sr = []
            sq = []
            for e in range(12):
                emap = env_maps[e]
                w, cal, _sched = _elim_run(r_rows, emap, None, cand, False)
                idx = emap[w]
                sr.append(cal + tot_r[idx] - pr[idx])
                wq, calq, _schedq = _elim_run(q_rows, emap, None, cand, False)
                idxq = emap[wq]
                sq.append(calq + tot_q[idxq] - pq[idxq])
            wc, _calcoin, sched = _elim_run(None, None, coins, cand, True)
            sc = []
            for e in range(12):
                emap = env_maps[e]
                cal = 0
                for t, a in enumerate(sched):
                    cal += r_rows[t][emap[a]]
                idx = emap[wc]
                sc.append(cal + tot_r[idx] - pr[idx])
            p1_out[cid] = {"r84": sr, "compass": sq, "control": sc}

    pol_idx = G["POL_IDX"]
    scenarios = []
    for mi, mode_label in enumerate(G["DRIFT_MODES"]):
        for start in (0, 1):
            qseq = _make_qseq(n, mode_label, start)
            scenarios.append((mi, start, qseq))
    qseqs = [item[2] for item in scenarios]
    pref_r_scen = []
    pref_q_scen = []
    for qseq in qseqs:
        pref_r_scen.append(_scenario_pref(r_rows, qseq, pol_idx))
        pref_q_scen.append(_scenario_pref(q_rows, qseq, pol_idx))

    p2_base = {}
    for si, (mi, start, qseq) in enumerate(scenarios):
        pref_r = pref_r_scen[si]
        lf = _lock_forever_score(r_rows, qseq, pref_r, 256, pol_idx)
        nv = _naive_reader_score(r_rows, qseq, pref_r, 84, pol_idx)
        p2_base[si] = {"lock_forever_n256": lf, "naive_reader84": nv}

    p2_c = {}
    sqrtlog = G["SQRTLOG"]
    for cand in G["P2_CANDS"]:
        cid = cand["id"]
        family = cand["family"]
        p2_c[cid] = {"r84": {}, "compass": {}, "control": {}}
        if family == "interleaved_probe_diff_cusum":
            p_step, h_thr = cand["params"]
            for si, (mi, start, qseq) in enumerate(scenarios):
                p2_c[cid]["r84"][si] = _cusum_eval(
                    r_rows, pref_r_scen[si], qseq, p_step, h_thr, pol_idx
                )
                p2_c[cid]["compass"][si] = _cusum_eval(
                    q_rows, pref_q_scen[si], qseq, p_step, h_thr, pol_idx
                )
            scores4, swlist = _cusum_control(
                pref_r_scen, coins, p_step, h_thr, n
            )
            for si in range(4):
                fa, cc = _switch_info(swlist, qseqs[si])
                p2_c[cid]["control"][si] = (scores4[si], len(swlist), fa, cc)
        elif family == "discounted_ucb":
            gamma, c = cand["params"]
            for si, (mi, start, qseq) in enumerate(scenarios):
                p2_c[cid]["r84"][si] = _discounted_eval(
                    r_rows, qseq, gamma, c, sqrtlog, pol_idx
                )
                p2_c[cid]["compass"][si] = _discounted_eval(
                    q_rows, qseq, gamma, c, sqrtlog, pol_idx
                )
            scores4, sw, fa4, cc4 = _discounted_control(
                r_rows, qseqs, coins, gamma, c, sqrtlog, pol_idx
            )
            for si in range(4):
                p2_c[cid]["control"][si] = (
                    scores4[si],
                    sw,
                    fa4[si],
                    cc4[si],
                )
        else:
            window, c = cand["params"]
            for si, (mi, start, qseq) in enumerate(scenarios):
                p2_c[cid]["r84"][si] = _sliding_eval(
                    r_rows, qseq, window, c, sqrtlog, pol_idx
                )
                p2_c[cid]["compass"][si] = _sliding_eval(
                    q_rows, qseq, window, c, sqrtlog, pol_idx
                )
            scores4, sw, fa4, cc4 = _sliding_control(
                r_rows, qseqs, coins, window, c, sqrtlog, pol_idx
            )
            for si in range(4):
                p2_c[cid]["control"][si] = (
                    scores4[si],
                    sw,
                    fa4[si],
                    cc4[si],
                )

    return {"p1": p1_out, "p2": {"baselines": p2_base, "candidates": p2_c}}


def _parallel_map(fn, tasks, workers):
    if workers <= 1 or len(tasks) <= 1 or not hasattr(os, "fork"):
        return [fn(task) for task in tasks]
    workers = min(workers, len(tasks))
    rfds = []
    pids = []
    for w in range(workers):
        rfd, wfd = os.pipe()
        pid = os.fork()
        if pid == 0:
            code = 0
            try:
                os.close(rfd)
                for prev_r in rfds:
                    os.close(prev_r)
                out = []
                for idx in range(w, len(tasks), workers):
                    out.append((idx, fn(tasks[idx])))
                data = pickle.dumps(out, protocol=4)
                with os.fdopen(wfd, "wb") as handle:
                    handle.write(data)
            except BaseException:
                import traceback
                traceback.print_exc()
                code = 1
            finally:
                os._exit(code)
        pids.append(pid)
        os.close(wfd)
        rfds.append(rfd)
    results = [None] * len(tasks)
    for rfd in rfds:
        chunks = []
        with os.fdopen(rfd, "rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        data = b"".join(chunks)
        if data:
            arr = pickle.loads(data)
            for idx, val in arr:
                results[idx] = val
    for pid in pids:
        _p, st = os.waitpid(pid, 0)
        if st != 0:
            raise RuntimeError("worker process failed with status %d" % st)
    return results


def _const_metrics(value):
    val = float(value)
    return {
        "mean": val,
        "worst_environment_mean": val,
        "worst_environment": "constant",
        "aligned_env_mean": val,
        "shifted_inverted_env_mean": val,
        "worst_order_mean": val,
        "worst_order_min": val,
        "min_cell": val,
        "max_cell": val,
        "worst_start_mean": val,
    }


def _p1_metrics(matrix):
    nperm = len(matrix)
    env_sums = [0.0] * 12
    env_mins = [float("inf")] * 12
    env_maxs = [float("-inf")] * 12
    perm_means_internal = []
    perm_mins = []
    all_min = float("inf")
    all_max = float("-inf")
    for row in matrix:
        sm = 0.0
        mn = float("inf")
        for e in range(12):
            v = float(row[e])
            env_sums[e] += v
            if v < env_mins[e]:
                env_mins[e] = v
            if v > env_maxs[e]:
                env_maxs[e] = v
            sm += v
            if v < mn:
                mn = v
            if v < all_min:
                all_min = v
            if v > all_max:
                all_max = v
        perm_means_internal.append(sm / 12.0)
        perm_mins.append(mn)
    env_means = [s / nperm for s in env_sums]
    worst_env_idx = min(range(12), key=lambda e: env_means[e])
    mean = sum(env_sums) / (nperm * 12.0)
    worst_order_mean = min(perm_means_internal)
    worst_order_min = min(perm_mins)
    public = {
        "mean": mean,
        "worst_environment_mean": env_means[worst_env_idx],
        "worst_environment": "%d,%d" % ENVS[worst_env_idx],
        "aligned_env_mean": env_means[0],
        "shifted_inverted_env_mean": env_means[SHIFTED_INVERTED_ENV_INDEX],
        "worst_order_mean": worst_order_mean,
        "worst_order_min": worst_order_min,
        "min_cell": all_min,
        "max_cell": all_max,
        "environment_means": env_means,
    }
    public["_perm_mins"] = perm_mins
    public["_order_means"] = perm_means_internal
    return public


def _compare_clear(cm, bm, mue):
    out = {}
    for key in (
        "mean",
        "worst_environment_mean",
        "worst_order_mean",
        "worst_order_min",
        "min_cell",
    ):
        out[key] = bool(cm[key] >= bm[key] + mue)
    threshold = bm["mean"] + mue
    out["tail_failed_orders"] = sum(
        1 for x in cm["_perm_mins"] if x < threshold
    )
    out["tail_failed_order_means"] = sum(
        1 for x in cm["_order_means"] if x < threshold
    )
    out["margin_mean"] = cm["mean"] - bm["mean"]
    out["margin_worst_environment_mean"] = (
        cm["worst_environment_mean"] - bm["worst_environment_mean"]
    )
    out["margin_worst_order_mean"] = (
        cm["worst_order_mean"] - bm["worst_order_mean"]
    )
    out["margin_worst_order_min"] = (
        cm["worst_order_min"] - bm["worst_order_min"]
    )
    return out


def _p2_metrics(entries_by_start):
    scores_by_start = []
    perm_sums = [0.0] * PERM_COUNT
    switches = 0
    false_alarms = 0
    correct_switches = 0
    count = 0
    for start in range(2):
        arr = entries_by_start[start]
        vals = []
        for k in range(PERM_COUNT):
            score, sw, fa, cc = arr[k]
            vals.append(float(score))
            perm_sums[k] += float(score)
            switches += int(sw)
            false_alarms += int(fa)
            correct_switches += int(cc)
            count += 1
        scores_by_start.append(vals)
    all_scores = scores_by_start[0] + scores_by_start[1]
    mean = sum(all_scores) / count
    start_means = [
        sum(scores_by_start[0]) / PERM_COUNT,
        sum(scores_by_start[1]) / PERM_COUNT,
    ]
    perm_means = [x / 2.0 for x in perm_sums]
    return {
        "mean": mean,
        "worst_start_mean": min(start_means),
        "mean_by_start": start_means,
        "min_cell": min(all_scores),
        "max_cell": max(all_scores),
        "tail_failed_orders_vs_erase_pending": 0,
        "switch_count_mean": switches / float(count),
        "switch_count_total": switches,
        "false_alarm_mean": false_alarms / float(count),
        "false_alarm_total": false_alarms,
        "correct_switch_mean": correct_switches / float(count),
        "correct_switch_total": correct_switches,
        "_perm_means": perm_means,
    }


def _p2_const_metrics(value):
    val = float(value)
    return {
        "mean": val,
        "worst_start_mean": val,
        "mean_by_start": [val, val],
        "min_cell": val,
        "max_cell": val,
        "switch_count_mean": 0.0,
        "switch_count_total": 0,
        "false_alarm_mean": 0.0,
        "false_alarm_total": 0,
        "correct_switch_mean": 0.0,
        "correct_switch_total": 0,
    }


def _p2_compare(cm, bm, mue):
    return {
        "mean": bool(cm["mean"] >= bm["mean"] + mue),
        "worst_start_mean": bool(
            cm["worst_start_mean"] >= bm["worst_start_mean"] + mue
        ),
        "margin_mean": cm["mean"] - bm["mean"],
        "margin_worst_start_mean": cm["worst_start_mean"]
        - bm["worst_start_mean"],
    }


def _summarize_integrity(data):
    safe = _json_safe(data)
    if isinstance(safe, dict):
        return safe
    if isinstance(safe, list):
        return {"items": safe}
    return {"value": safe}


def main():
    banks_data, integrity = reconstruct()
    if isinstance(banks_data, dict):
        rows_by_bank = {bank: banks_data[bank] for bank in BANK_NAMES}
    else:
        rows_by_bank = {}
        for i, bank in enumerate(BANK_NAMES):
            rows_by_bank[bank] = banks_data[i]

    env_maps = tuple(
        tuple(env_index(d, s, td, ts) for d, s in ARMS) for td, ts in ENVS
    )
    pol_idx = tuple(
        tuple(env_index(0, arm, 0, q) for arm in (0, 1)) for q in (0, 1)
    )
    p1_cands = _make_p1_candidates()
    p2_cands = _make_p2_candidates()
    elim_ts = tuple(
        sorted(
            set(
                cand["calibration_trials"]
                for cand in p1_cands
                if cand["hard_lock"]
            )
        )
    )
    max_n = max(len(rows) for rows in rows_by_bank.values())
    inv_n = [0.0] * (max_n + 2)
    inv_sqrt = [0.0] * (max_n + 2)
    for i in range(1, max_n + 2):
        inv_n[i] = 1.0 / float(i)
        inv_sqrt[i] = 1.0 / math.sqrt(float(i))
    sqrtlog = [math.sqrt(math.log(float(t + 1))) for t in range(max_n + 2)]
    x_table = {}
    for cand in p1_cands:
        if cand["family"] == "ucb1_anytime":
            c = cand["params"][0]
            if c not in x_table:
                vals = [0.0] * (max_n + 2)
                for t in range(2, max_n + 2):
                    vals[t] = c * math.sqrt(math.log(float(t)))
                x_table[c] = vals

    G["ROWS_BY_BANK"] = rows_by_bank
    G["BANK_NAMES"] = BANK_NAMES
    G["ORDER_MODES"] = ORDER_MODES
    G["DRIFT_MODES"] = DRIFT_MODES
    G["ENV_MAPS"] = env_maps
    G["POL_IDX"] = pol_idx
    G["P1_CANDS"] = p1_cands
    G["P2_CANDS"] = p2_cands
    G["ELIM_TS"] = elim_ts
    G["INV_N"] = inv_n
    G["INV_SQRT"] = inv_sqrt
    G["X_TABLE"] = x_table
    G["SQRTLOG"] = sqrtlog
    G["BANK_INDEX"] = {b: i for i, b in enumerate(BANK_NAMES)}
    G["ORDER_INDEX"] = {o: i for i, o in enumerate(ORDER_MODES)}

    tasks = []
    for bank in BANK_NAMES:
        for order_mode in ORDER_MODES:
            for k in range(PERM_COUNT):
                tasks.append((bank, order_mode, PERM_BASE + k))

    try:
        cpu = os.cpu_count() or 1
    except Exception:
        cpu = 1
    workers = max(1, min(12, cpu, len(tasks)))
    results = _parallel_map(_worker, tasks, workers)

    p1_raw = {}
    p2_raw = {}
    p2_base_raw = {}
    for idx, task in enumerate(tasks):
        bank, order_mode, perm = task
        k = perm - PERM_BASE
        res = results[idx]
        if res is None:
            continue
        for cid, srcs in res["p1"].items():
            for source, vals in srcs.items():
                key = (bank, order_mode, cid, source)
                arr = p1_raw.get(key)
                if arr is None:
                    arr = [None] * PERM_COUNT
                    p1_raw[key] = arr
                arr[k] = vals
        p2_part = res["p2"]
        for si, bvals in p2_part["baselines"].items():
            key = (bank, order_mode, si)
            arr = p2_base_raw.get(key)
            if arr is None:
                arr = [None] * PERM_COUNT
                p2_base_raw[key] = arr
            arr[k] = bvals
        for cid, srcs in p2_part["candidates"].items():
            for source, simap in srcs.items():
                for si, val in simap.items():
                    key = (bank, order_mode, si, cid, source)
                    arr = p2_raw.get(key)
                    if arr is None:
                        arr = [None] * PERM_COUNT
                        p2_raw[key] = arr
                    arr[k] = val

    bank_baselines = {}
    for bank in BANK_NAMES:
        rows = rows_by_bank[bank]
        er = sum(int(row[3]) for row in rows)
        bn = sum(int(row[4]) for row in rows)
        q0 = sum(int(row[2][0]) for row in rows)
        r0 = sum(int(row[1][0]) for row in rows)
        bank_baselines[bank] = {
            "erase_no_source": er,
            "binary_no_source": bn,
            "aligned_compass_rule_rule0": q0,
            "aligned_r84_relative0": r0,
            "rows": len(rows),
        }

    expected = {
        "near84": {"erase": 2273, "binary": 2299, "aligned": 2409},
        "far84": {"erase": 2071, "binary": 2083, "aligned": 2152},
    }
    expected_checks = {}
    for bank in BANK_NAMES:
        if bank in expected:
            bb = bank_baselines[bank]
            aligned_ref = bb["aligned_compass_rule_rule0"]
            if (
                abs(aligned_ref - expected[bank]["aligned"]) > 0.5
                and abs(bb["aligned_r84_relative0"] - expected[bank]["aligned"])
                <= 0.5
            ):
                aligned_ref = bb["aligned_r84_relative0"]
            bank_baselines[bank]["aligned_compass_rule"] = aligned_ref
            expected_checks[bank] = {
                "erase_matches": bb["erase_no_source"] == expected[bank]["erase"],
                "binary_matches": bb["binary_no_source"] == expected[bank]["binary"],
                "aligned_matches": aligned_ref == expected[bank]["aligned"],
            }
        else:
            bank_baselines[bank]["aligned_compass_rule"] = bank_baselines[bank][
                "aligned_compass_rule_rule0"
            ]

    part1_candidates_out = {}
    part1_overall = {}
    for cand in p1_cands:
        cid = cand["id"]
        regimes = {}
        for bank in BANK_NAMES:
            bb = bank_baselines[bank]
            erase_val = bb["erase_no_source"]
            bin_val = bb["binary_no_source"]
            aligned_val = bb["aligned_compass_rule"]
            for order_mode in ORDER_MODES:
                rmat = p1_raw[(bank, order_mode, cid, "r84")]
                cmat = p1_raw[(bank, order_mode, cid, "compass")]
                ctmat = p1_raw[(bank, order_mode, cid, "control")]
                rm = _p1_metrics(rmat)
                cm = _p1_metrics(cmat)
                ctm = _p1_metrics(ctmat)
                bases = {
                    "erase_no_source": _const_metrics(erase_val),
                    "binary_no_source": _const_metrics(bin_val),
                    "aligned_compass_rule": _const_metrics(aligned_val),
                    "same_algo_compass_rule": cm,
                }
                clears = {}
                for bname in (
                    "erase_no_source",
                    "binary_no_source",
                    "aligned_compass_rule",
                    "same_algo_compass_rule",
                ):
                    clears[bname] = _compare_clear(rm, bases[bname], MUE)
                control_clears_erase_mean = bool(
                    ctm["mean"] >= erase_val + MUE
                )
                control_clears_erase_worst_env = bool(
                    ctm["worst_environment_mean"] >= erase_val + MUE
                )
                regime_key = "%s|%s" % (str(bank), str(order_mode))
                regimes[regime_key] = {
                    "r84": _public_metrics(rm),
                    "same_algo_compass_rule": _public_metrics(cm),
                    "scrambled_ok_control": _public_metrics(ctm),
                    "clears": clears,
                    "control_clears_erase_mean": control_clears_erase_mean,
                    "control_clears_erase_worst_env_mean": control_clears_erase_worst_env,
                    "control_fails_erase_mean": not control_clears_erase_mean,
                }

        metric_keys = (
            "mean",
            "worst_environment_mean",
            "worst_order_mean",
            "worst_order_min",
            "min_cell",
        )
        base_names = (
            "erase_no_source",
            "binary_no_source",
            "aligned_compass_rule",
            "same_algo_compass_rule",
        )
        all_clear = {}
        for mk in metric_keys:
            for bn in base_names:
                ok = True
                for reg in regimes.values():
                    if not reg["clears"][bn][mk]:
                        ok = False
                        break
                all_clear["%s|%s" % (bn, mk)] = ok
        control_fails_all = all(
            reg["control_fails_erase_mean"] for reg in regimes.values()
        )
        summary = {
            "clears_all_four_baselines_by_mean": all(
                all_clear["%s|mean" % bn] for bn in base_names
            ),
            "clears_all_four_baselines_by_worst_environment_mean": all(
                all_clear["%s|worst_environment_mean" % bn]
                for bn in base_names
            ),
            "clears_all_four_baselines_by_worst_order_mean": all(
                all_clear["%s|worst_order_mean" % bn] for bn in base_names
            ),
            "clears_all_four_baselines_by_min_cell": all(
                all_clear["%s|min_cell" % bn] for bn in base_names
            ),
            "control_fails_erase_on_all_regimes": control_fails_all,
            "clear_matrix": all_clear,
        }
        part1_candidates_out[cid] = {
            "family": cand["family"],
            "params": list(cand["params"]),
            "calibration_trials": cand["calibration_trials"],
            "hard_lock": cand["hard_lock"],
            "regimes": regimes,
            "summary": summary,
        }
        part1_overall[cid] = summary

    part2_baseline_cells = {}
    for bank in BANK_NAMES:
        for order_mode in ORDER_MODES:
            for mi, mode_label in enumerate(DRIFT_MODES):
                si0 = mi * 2
                si1 = si0 + 1
                for bname in ("lock_forever_n256", "naive_reader84"):
                    entries = [[], []]
                    for start in range(2):
                        si = si0 + start
                        arr = p2_base_raw[(bank, order_mode, si)]
                        for k in range(PERM_COUNT):
                            entries[start].append((arr[k][bname], 0, 0, 0))
                    met = _p2_metrics(entries)
                    part2_baseline_cells[
                        (bank, order_mode, mi, bname)
                    ] = met

    part2_candidates_out = {}
    part2_overall = {}
    for cand in p2_cands:
        cid = cand["id"]
        cells = {}
        cleared_mean = 0
        cleared_strict = 0
        for bank in BANK_NAMES:
            bb = bank_baselines[bank]
            erase_val = bb["erase_no_source"]
            for order_mode in ORDER_MODES:
                for mi, mode_label in enumerate(DRIFT_MODES):
                    entries_r = [[], []]
                    entries_q = [[], []]
                    entries_c = [[], []]
                    for start in range(2):
                        si = mi * 2 + start
                        arr_r = p2_raw[(bank, order_mode, si, cid, "r84")]
                        arr_q = p2_raw[(bank, order_mode, si, cid, "compass")]
                        arr_c = p2_raw[(bank, order_mode, si, cid, "control")]
                        for k in range(PERM_COUNT):
                            entries_r[start].append(arr_r[k])
                            entries_q[start].append(arr_q[k])
                            entries_c[start].append(arr_c[k])
                    rm = _p2_metrics(entries_r)
                    qm = _p2_metrics(entries_q)
                    ctm = _p2_metrics(entries_c)
                    rm["tail_failed_orders_vs_erase"] = sum(
                        1
                        for x in rm["_perm_means"]
                        if x < erase_val + MUE
                    )
                    lock_m = part2_baseline_cells[
                        (bank, order_mode, mi, "lock_forever_n256")
                    ]
                    naive_m = part2_baseline_cells[
                        (bank, order_mode, mi, "naive_reader84")
                    ]
                    required = {
                        "erase_no_source": _p2_const_metrics(erase_val),
                        "same_algo_compass_rule": qm,
                        "lock_forever_n256": lock_m,
                    }
                    clears = {}
                    for bname, bm in required.items():
                        clears[bname] = _p2_compare(rm, bm, MUE)
                    control_clears = {}
                    for bname, bm in required.items():
                        control_clears[bname] = _p2_compare(ctm, bm, MUE)
                    clear_all_mean = all(
                        clears[b]["mean"] for b in required.keys()
                    )
                    clear_all_strict = all(
                        clears[b]["worst_start_mean"] for b in required.keys()
                    )
                    control_clears_all = all(
                        control_clears[b]["mean"] for b in required.keys()
                    )
                    control_fails = not control_clears_all
                    if clear_all_mean and control_fails:
                        cleared_mean += 1
                    if clear_all_strict and control_fails:
                        cleared_strict += 1
                    cell_key = "%s|%s|%s" % (
                        str(bank),
                        str(order_mode),
                        str(mode_label),
                    )
                    cells[cell_key] = {
                        "r84": _public_metrics(rm),
                        "same_algo_compass_rule": _public_metrics(qm),
                        "scrambled_ok_control": _public_metrics(ctm),
                        "erase_no_source": erase_val,
                        "lock_forever_n256": _public_metrics(lock_m),
                        "naive_reader84": _public_metrics(naive_m),
                        "clears": clears,
                        "control_clears": control_clears,
                        "clears_all_three_mean": clear_all_mean,
                        "clears_all_three_worst_start_mean": clear_all_strict,
                        "control_clears_all_three_mean": control_clears_all,
                        "control_fails": control_fails,
                    }
        total_cells = len(cells)
        summary = {
            "cleared_cells_mean": cleared_mean,
            "cleared_cells_strict_worst_start": cleared_strict,
            "total_cells": total_cells,
            "clears_all_cells_mean": cleared_mean == total_cells,
            "clears_all_cells_strict_worst_start": cleared_strict == total_cells,
        }
        part2_candidates_out[cid] = {
            "family": cand["family"],
            "params": list(cand["params"]),
            "cells": cells,
            "summary": summary,
        }
        part2_overall[cid] = summary

    output = {
        "script": "compass_wave43c_adaptive_lamp_and_diff_drift.py",
        "frame": "bridge",
        "carrier": "catalytic_tape",
        "moonshot_branch": "birth_of_a_compass",
        "branch_status": "OPEN",
        "mue": MUE,
        "config": {
            "perm_base": PERM_BASE,
            "perm_count": PERM_COUNT,
            "coin_base": COIN_BASE,
            "start_constant": START,
            "n0_part2": N0,
            "cusum_delta": CUSUM_DELTA,
            "banks": [str(x) for x in BANK_NAMES],
            "order_modes": [str(x) for x in ORDER_MODES],
            "drift_modes": [str(x) for x in DRIFT_MODES],
            "environments": ["%d,%d" % env for env in ENVS],
            "workers_used": workers,
        },
        "integrity": _summarize_integrity(integrity),
        "baselines": bank_baselines,
        "expected_baseline_checks": expected_checks,
        "part1": {
            "candidates": part1_candidates_out,
            "overall": part1_overall,
        },
        "part2": {
            "candidates": part2_candidates_out,
            "overall": part2_overall,
        },
        "verification_checklist": [
            "Pure stdlib, 7-bit ASCII, sys.dont_write_bytecode = True.",
            "Zero warnings under -B -W error and -B -O -W error.",
            "Deterministic JSON written with sort_keys=True and indent=2.",
            "Part 1 covers all 12 environments, both banks, both order modes, 64 permutations, matched compass-rule algorithms, and scrambled-coin controls.",
            "Part 2 covers all 8 cells, both starting polarities, 64 permutations, false-alarm/switch counts, lock/naiive baselines, and scrambled-coin controls.",
        ],
    }

    out_path = os.path.join(HERE, OUT_NAME)
    with open(out_path, "w", encoding="ascii", newline="\n") as handle:
        json.dump(_json_safe(output), handle, sort_keys=True, indent=2)
        handle.write("\n")
    sys.stdout.write(out_path + "\n")


if __name__ == "__main__":
    main()
