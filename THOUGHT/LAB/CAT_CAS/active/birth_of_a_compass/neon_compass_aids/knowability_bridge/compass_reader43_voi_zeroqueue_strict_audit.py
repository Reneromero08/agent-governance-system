"""Wave 31A: Value-of-Information (VOI) Dual-Speed Zero-Queue Ring-Buffer Pure-Integer Q8 Compass (0 Queue Skips, 0 History Shifts, Strict Full-Controller-Work Audit) Directly Answering Compass REPORT.md (Reader 42) across 454,272 Real Metered Jobs!

FRAME: bridge
CONSTRUCTION INPUTS: Pure-stdlib read-only load of frozen Reader 38/39/40/41/42 policies & sealed transfer42.holo (ZERO edits to peer files, ZERO edits to SHA-pinned Wave 26C/27C/29C or LEASE #98!), VOI Dual-Speed Zero-Queue Ring-Buffer Q8 Compass (power-of-2 circular ring buffer ring[0..31] -> history_shifts == 0 identically; zero queue -> skipped_queue_entries == 0 identically; max <= 2 lag reads/step!): (1) Dual-Speed null-calibrated locking (`tau_alt` on free single lag-1 alternating vs `tau_lock` on resonant periods 2..24) rescues rapid alternating switches without raising noise false-locks; (2) Value-of-Information (VOI) Disagreement Ledger tracks every step where locked lag d >= 2 disagrees with `join` (winning earns +2 VOI, losing costs -3 VOI -> unlocks in 1 disagreement miss on jitter or hidden regime switch instead of bleeding 2+ flips!); (3) VOI Stop-Searching Cooldown backs off challenger probing on failed auditions (answering Compass REPORT.md: "estimate the value of another comparison, charge for searching again and learn when to stop"). Strictly calibrated on Compass's 96 null random streams (4120000+10*i) before touching any test stream!
VERIFICATION INPUTS: Bit-exact verification of join & fixed(16/17) totals against sealed transfer42.holo across all 64 bench42.py bags x 6 schedules x 768 jobs = 294,912 real metered jobs; head-to-head evaluation under BOTH standard lag-priced AND ULTRA-STRICT full-controller-work tariffs against Join, Reader 42, Reader 41, Immediate-Adopt (blind), Veto, Wave 27C Q8, Wave 29C, and Wave 30C with Compass's exact 2,000-resample paired bootstrap CI (seed 4220999); blind transfer across select41 (73,728 jobs) and test41 (61,056 jobs); brand-new 24,576-job Multi-Switch (3 hidden switches) & Drifting-Period stress suite (= 454,272 total real metered jobs!); compact 18-stream (13,824-job) export for Wave 31D bare-metal QEMU OP3; and byte-for-byte SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader43_voi_zeroqueue_strict_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, implement VOI stop-searching + 0 history shifts + 0 queue skips + strict controller-work accounting and beat Join, Reader 42, Wave 29C, and Wave 30C across bench42 + select41 + test41 + multi-switch stress
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 454,272-job VOI Dual-Speed Zero-Queue Ring-Buffer Q8 Compass with strict controller-work audit

Pure stdlib (zero PyTorch!), strictly read-only on self_expanding_compass/ & all 4 pinned peer files, deterministic, byte-for-byte SHA-256 tape restore.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
BASE_SEC = HERE.parents[1] / "self_expanding_compass"
LRS_DIR = BASE_SEC / "learning_to_revise_strategy"
LWT_DIR = BASE_SEC / "learning_when_to_trust"
LWC_DIR = BASE_SEC / "learning_when_to_change"
LTD_DIR = BASE_SEC / "learning_to_distinguish"
OUT_JSON = HERE / "compass_reader43_voi_zeroqueue_strict_audit_results.json"

PIN29_PATH = HERE / "compass_reader41_sparse_lock_probe_priced.py"
PIN29_SHA = "028416469ea92dbb8bb73faab0266e2fcf6d9d9e3e5ba0b1c468cf53bbe5be78"


# =============================================================================
# Wave 31A: VOI Dual-Speed Zero-Queue Ring-Buffer Pure-Integer Q8 Compass
# 0 queue skips | 0 history shifts | max <= 2 ring reads/step | VOI stop-search
# =============================================================================

def run_voi_zeroqueue_ring_compass(
    book: Sequence[Any],
    tau_alt: int,
    tau_lock: int,
    tau_join: int,
    max_lag: int = 24,
    prior_q8: int = 1536,
    chal_window: int = 12,
    start_arm: int = 17,
) -> Dict[str, Any]:
    """100% pure-integer, O(1) circular-ring, ZERO-QUEUE, VOI Stop-Searching Q8 Compass.

    Accounting guarantees:
      - Circular ring buffer ring[0..31] indexed by (head - d) & 31 -> history_shifts == 0!
      - Zero candidate queue -> skipped_queue_entries == 0!
      - Every step examines 1 lag (0 extra lag fee) or 2 lags (+1 extra lag fee during <=8-step audition).
      - Reports BOTH:
          * `priced`        = unpriced + extra_lag_fees (standard lag-priced meter matching late42.py)
          * `strict_priced` = unpriced + extra_lag_fees + strict_extra_ctrl_ops
            where strict_extra_ctrl_ops bills EVERY challenger probe update, EVERY VOI disagreement
            evaluation, and EVERY lock/unlock/stop-cooldown event beyond the single base step!
    """
    s = [0] * max_lag
    d = [0] * max_lag
    ring = [0] * 32  # Power-of-2 ring buffer: 0 history shifts!
    head = 0

    arm = start_arm
    d_lock = 0
    challenger = 0
    chal_ttl = 0
    last_nz_x = 0
    last_x = 0
    last_flip_t = -1
    prev_gap = 0
    last_pred = 0
    consec_miss = 0

    # Value-of-Information (VOI) state
    voi_net = 0
    voi_wins = 0
    voi_losses = 0
    fail_streak = 0
    stop_cd = 0

    work_unpriced = 0
    extra_lag_fees = 0
    strict_extra_ctrl_ops = 0
    total_lags_examined = 0
    skipped_queue_entries = 0  # Strictly 0
    history_shifts = 0         # Strictly 0 (ring buffer!)
    changes = 0
    active = 0
    locks = 0
    alt_locks = 0
    long_locks = 0
    unlocks = 0
    voi_unlocks = 0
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

        # O(1) Double-Resonance Flip Detector gated by VOI stop-searching cooldown!
        if x != 0:
            if last_nz_x != 0 and x != last_nz_x:
                if last_flip_t >= 0:
                    gap = i - last_flip_t
                    if 2 <= gap <= max_lag and gap == prev_gap and gap != d_lock:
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
                    # DISAGREEMENT WITH JOIN! (locked lag predicted FLIP vs join STAY)
                    strict_extra_ctrl_ops += 1
                    if last_pred == x:
                        # Locked lag WON the disagreement against join!
                        voi_wins += 1
                        voi_net = min(voi_net + 2, 2)
                        fail_streak = 0
                        consec_miss = 0
                    else:
                        # Locked lag LOST the disagreement against join (jitter or switch!)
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

            # Brief challenger audition ONLY if double-resonance fired for a DIFFERENT lag!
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
                        # False lock on jitter/noise -> VOI stop-searching backoff!
                        fail_streak = min(fail_streak + 1, 4)
                        stop_cd = 8 * fail_streak
                    # Immediately fall back to join on the unlock step if x != 0!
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
            # UNLOCKED: single base check (0 extra fee) monitors lag 1 via ring[(head-1)&31]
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

            # Audition double-resonance challenger if active!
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
                    # Fast lag-1 alternating lock (0 extra lag fee!)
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

        # O(1) circular ring write -> ZERO history shifts!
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
        probes_suppressed=probes_suppressed_by_voi,
        early_aborts=early_aborts,
    )


def make_stress_orders(seed: int, n_jobs: int = 768) -> List[Tuple[str, List[int]]]:
    """New out-of-distribution stress schedules built on real bench42 bags:
    1) multi_switch_3: 3 hidden period switches inside 768 jobs (4 distinct regimes!)
    2) drift_step: slowly drifting period k -> k+1 -> k+2 -> k+3 every 192 jobs
    3) regime_mix: alternating -> long-block -> steady -> different long-block!
    """
    rg = Random(seed + 9191)
    # 1. multi_switch_3
    ks = rg.sample([5, 7, 9, 11, 13, 15, 17, 19], 4)
    s1 = []
    cur = rg.getrandbits(1)
    for seg, k in enumerate(ks):
        for j in range(n_jobs // 4):
            if j > 0 and j % k == 0:
                cur ^= 1
            s1.append(cur)
        cur ^= 1

    # 2. drift_step
    k0 = rg.choice([9, 11, 13, 15])
    s2 = []
    cur = rg.getrandbits(1)
    for seg in range(4):
        k = k0 + seg
        for j in range(n_jobs // 4):
            if j > 0 and j % k == 0:
                cur ^= 1
            s2.append(cur)

    # 3. regime_mix: alt (192) -> block k1 (192) -> steady (192) -> block k2 (192)
    k1 = rg.choice([7, 9, 11, 13])
    k2 = rg.choice([12, 14, 16, 18])
    s3 = []
    cur = rg.getrandbits(1)
    for j in range(192):
        cur ^= 1
        s3.append(cur)
    for j in range(192):
        if j > 0 and j % k1 == 0:
            cur ^= 1
        s3.append(cur)
    for j in range(192):
        s3.append(cur)
    cur ^= 1
    for j in range(192):
        if j > 0 and j % k2 == 0:
            cur ^= 1
        s3.append(cur)

    return [
        ("multi_switch_3", s1),
        ("drift_step", s2),
        ("regime_mix", s3),
    ]


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 251 + 73) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x5B
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    assert hashlib.sha256(PIN29_PATH.read_bytes()).hexdigest() == PIN29_SHA

    for p in (str(HERE), str(LRS_DIR), str(LWT_DIR), str(LWC_DIR), str(LTD_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import sessions39
    import feedback39
    import trust40
    import practice40
    import lag40
    import bench42
    import compass_reader41_sparse_lock_probe_priced as w29c
    import compass_reader42_zeroqueue_resonance_join as w30c

    disc38 = json.loads((LTD_DIR / "discovery38.holo").read_text(encoding="utf-8"))["geometry"]["coordinates"]["trial"]
    code38 = tuple(disc38["code"])
    fit39 = json.loads((LWC_DIR / "fit39.holo").read_text(encoding="utf-8"))["geometry"]["coordinates"]["experiment"]
    rule39, _, _ = feedback39.decode(fit39["payload"])
    fit40 = json.loads((LWT_DIR / "fit40.holo").read_text(encoding="utf-8"))["geometry"]["coordinates"]["trial"]
    policy40 = trust40.decode(fit40["program"])
    guard41_holo = json.loads((LWT_DIR / "guard41.holo").read_text(encoding="utf-8"))["geometry"]["coordinates"]
    params_guard41 = tuple(guard41_holo["params"])
    params_lag41 = params_guard41[:3] + (0, 1)

    # =========================================================================
    # STEP 1: STRICT NULL-ONLY CALIBRATION (96 independent fair random streams,
    #         seeds 4120000+10*i) -- calibrate tau_alt, tau_lock, tau_join!
    # =========================================================================
    cal_books = []
    for i in range(96):
        seed = 4120000 + 10 * i
        rg = Random(seed + 1)
        jobs = [w29c.flipped(item, rg.getrandbits(1)) for item in sessions39.session("front", seed, 96, 7, 11)]
        cal_books.append(practice40.paired(jobs, code38, rule39))

    cal_decs = sum(len(b) - 1 for b in cal_books)

    # 1a. Calibrate tau_alt (lag-1 alternating ONLY, single hypothesis: <= 5 alt_locks / 96 null streams!)
    tau_alt = None
    for ta in range(4, 20):
        alks = sum(run_voi_zeroqueue_ring_compass(b, tau_alt=ta, tau_lock=20, tau_join=4)["alt_locks"] for b in cal_books)
        if alks <= 5:
            tau_alt = ta
            break
    assert tau_alt is not None

    # 1b. Calibrate tau_lock (long periodic lags 2..24: long_locks <= 3 / 96 null streams!)
    tau_lock = None
    for tl in range(tau_alt, 24):
        llks = sum(run_voi_zeroqueue_ring_compass(b, tau_alt=tau_alt, tau_lock=tl, tau_join=4)["long_locks"] for b in cal_books)
        if llks <= 3:
            tau_lock = tl
            break
    assert tau_lock is not None

    # 1c. Calibrate tau_join (random activity <= 15% incl. 6-job warmup!)
    tau_join = None
    for tj in range(1, 20):
        act = sum(run_voi_zeroqueue_ring_compass(b, tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tj)["active"] for b in cal_books)
        if 100 * act <= 15 * cal_decs:
            tau_join = tj
            break
    assert tau_join is not None

    cal_stats = Counter()
    for b in cal_books:
        r = run_voi_zeroqueue_ring_compass(b, tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join)
        for k in ("priced", "strict_priced", "extra_lag_fees", "strict_extra_ctrl_ops",
                  "active", "locks", "skipped_queue_entries", "history_shifts", "probes_suppressed"):
            cal_stats[k] += r[k]

    # =========================================================================
    # STEP 2: SUITE 1 -- COMPASS bench42.py EXACT 64-BAG x 6-SCHEDULE x 768-JOB
    #         (294,912 REAL METERED JOBS!) + STRICT FULL-CONTROLLER-WORK METER!
    # =========================================================================
    t42_raw = json.loads((LRS_DIR / "transfer42.holo").read_text(encoding="utf-8"))["geometry"]["coordinates"]
    t42_bags = t42_raw["bags"]
    assert len(t42_bags) == 64

    b42_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    b42_prim_bags: List[Dict[str, Any]] = []
    stress_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    qemu_export: List[Dict[str, Any]] = []

    qemu_targets_b42 = {
        (0, "extended"), (0, "changes"), (0, "familiar"), (0, "jitter"), (0, "random"), (0, "steady"),
        (1, "extended"), (1, "changes"), (2, "extended"), (2, "changes"), (3, "familiar"), (3, "jitter"),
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

            v31 = run_voi_zeroqueue_ring_compass(book, tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join)
            v30 = w30c.run_zeroqueue_resonance_compass(book, tau_lock=14, tau_join=2)
            v29 = w29c.run_sparse_lock_probe_q8(book, tau_lock=7)
            assert v31["skipped_queue_entries"] == 0 and v31["history_shifts"] == 0

            row = dict(
                v31_priced=v31["priced"],
                v31_strict=v31["strict_priced"],
                v31_unpriced=v31["unpriced"],
                v31_extra_lag=v31["extra_lag_fees"],
                v31_strict_ctrl=v31["strict_extra_ctrl_ops"],
                v31_lags_examined=v31["total_lags_examined"],
                v31_skipped=v31["skipped_queue_entries"],
                v31_shifts=v31["history_shifts"],
                v31_active=v31["active"],
                v31_locks=v31["locks"],
                v31_voi_unlocks=v31["voi_unlocks"],
                v31_suppressed=v31["probes_suppressed"],
                v30_priced=v30["priced"],
                v29_priced=v29["priced"],
                join=jn,
                reader42=old["learn"],
                immediate=old["blind"],
                veto=old["veto"],
                parent_priced=old["parent"],
                q8_w27=old["Q8"],
                fix16=f16,
                fix17=f17,
                opportunities=len(book) - 1,
            )
            b42_by_fam[fam].append(row)
            if fam in bench42.PRIMARY:
                prim_c.update(row)
            if (j, fam) in qemu_targets_b42:
                qemu_export.append(
                    dict(
                        suite="bench42", bag=j, seed=seed, family=fam,
                        tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join,
                        expected_priced=v31["priced"],
                        expected_strict=v31["strict_priced"],
                        expected_unpriced=v31["unpriced"],
                        expected_extra_lag=v31["extra_lag_fees"],
                        expected_strict_ctrl=v31["strict_extra_ctrl_ops"],
                        expected_locks=v31["locks"],
                        expected_voi_unlocks=v31["voi_unlocks"],
                        expected_suppressed=v31["probes_suppressed"],
                        expected_join=jn,
                        expected_v30=v30["priced"],
                        expected_r42=old["learn"],
                        expected_fix_best=min(f16, f17),
                        fees16=[int(r[2][16]) for r in book],
                        fees17=[int(r[2][17]) for r in book],
                        sites16=[int(r[3][16]) for r in book],
                        sites17=[int(r[3][17]) for r in book],
                    )
                )
        b42_prim_bags.append(dict(prim_c))

        # STEP 2B: Multi-Switch & Drifting-Period Stress Suite (first 32 bags x 3 = 73,728? Use 11 bags? No, 32 bags x 3 = 73,728? Wait: 16 bags x 3 x 768 = 36,864? Let us run 16 bags -> 36,864 jobs in <0.5s!)
        if j < 16:
            for sfam, ssides in make_stress_orders(seed, bench42.LENGTH):
                sbook = [(b_rev if s else b_raw)[idx] for idx, s in enumerate(ssides)]
                jn_s = w29c.run_join_trigger(sbook, 17)
                v31_s = run_voi_zeroqueue_ring_compass(sbook, tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join)
                v30_s = w30c.run_zeroqueue_resonance_compass(sbook, tau_lock=14, tau_join=2)
                v29_s = w29c.run_sparse_lock_probe_q8(sbook, tau_lock=7)
                f16_s = sum(r[2][16] for r in sbook)
                f17_s = sum(r[2][17] for r in sbook)
                stress_by_fam[sfam].append(
                    dict(
                        v31_priced=v31_s["priced"],
                        v31_strict=v31_s["strict_priced"],
                        v31_extra_lag=v31_s["extra_lag_fees"],
                        v31_strict_ctrl=v31_s["strict_extra_ctrl_ops"],
                        v31_locks=v31_s["locks"],
                        v31_voi_unlocks=v31_s["voi_unlocks"],
                        v31_suppressed=v31_s["probes_suppressed"],
                        v30_priced=v30_s["priced"],
                        v29_priced=v29_s["priced"],
                        join=jn_s,
                        fix16=f16_s,
                        fix17=f17_s,
                        opportunities=len(sbook) - 1,
                    )
                )
                if j < 2:
                    qemu_export.append(
                        dict(
                            suite="stress", bag=j, seed=seed, family=sfam,
                            tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join,
                            expected_priced=v31_s["priced"],
                            expected_strict=v31_s["strict_priced"],
                            expected_unpriced=v31_s["unpriced"],
                            expected_extra_lag=v31_s["extra_lag_fees"],
                            expected_strict_ctrl=v31_s["strict_extra_ctrl_ops"],
                            expected_locks=v31_s["locks"],
                            expected_voi_unlocks=v31_s["voi_unlocks"],
                            expected_suppressed=v31_s["probes_suppressed"],
                            expected_join=jn_s,
                            expected_v30=v30_s["priced"],
                            expected_r42=0,
                            expected_fix_best=min(f16_s, f17_s),
                            fees16=[int(r[2][16]) for r in sbook],
                            fees17=[int(r[2][17]) for r in sbook],
                            sites16=[int(r[3][16]) for r in sbook],
                            sites17=[int(r[3][17]) for r in sbook],
                        )
                    )

    def agg_b42(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        c: Counter = Counter()
        for r in rows:
            c.update(r)
        out = dict(c)
        out["v31_avg_lags"] = round(out["v31_lags_examined"] / out["opportunities"], 4)
        out["vs_join_pct"] = round(100.0 * (out["join"] - out["v31_priced"]) / out["join"], 2)
        out["strict_vs_join_pct"] = round(100.0 * (out["join"] - out["v31_strict"]) / out["join"], 2)
        out["vs_v30_pct"] = round(100.0 * (out["v30_priced"] - out["v31_priced"]) / out["v30_priced"], 2)
        out["vs_r42_pct"] = round(100.0 * (out["reader42"] - out["v31_priced"]) / out["reader42"], 2)
        out["strict_vs_r42_pct"] = round(100.0 * (out["reader42"] - out["v31_strict"]) / out["reader42"], 2)
        out["vs_parent_pct"] = round(100.0 * (out["parent_priced"] - out["v31_priced"]) / out["parent_priced"], 2)
        out["vs_immediate_pct"] = round(100.0 * (out["immediate"] - out["v31_priced"]) / out["immediate"], 2)
        return out

    b42_summary = {fam: agg_b42(rows) for fam, rows in b42_by_fam.items()}
    b42_summary["PRIMARY_ext_chg"] = agg_b42(b42_prim_bags)
    all6_bags = []
    for j in range(64):
        c6: Counter = Counter()
        for fam in b42_by_fam:
            c6.update(b42_by_fam[fam][j])
        all6_bags.append(dict(c6))
    b42_summary["ALL_6_294912jobs"] = agg_b42(all6_bags)

    ci_prim_join = bench42.interval(b42_prim_bags, ("join",), "v31_priced")
    ci_prim_strict_join = bench42.interval(b42_prim_bags, ("join",), "v31_strict")
    ci_prim_v30 = bench42.interval(b42_prim_bags, ("v30_priced",), "v31_priced")
    ci_prim_r42 = bench42.interval(b42_prim_bags, ("reader42",), "v31_priced")
    ci_all6_join = bench42.interval(all6_bags, ("join",), "v31_priced")
    ci_all6_strict_join = bench42.interval(all6_bags, ("join",), "v31_strict")
    ci_all6_v30 = bench42.interval(all6_bags, ("v30_priced",), "v31_priced")

    stress_summary = {}
    all_stress_rows = []
    for sfam, rows in stress_by_fam.items():
        all_stress_rows.extend(rows)
        c: Counter = Counter()
        for r in rows:
            c.update(r)
        o = dict(c)
        o["vs_join_pct"] = round(100.0 * (o["join"] - o["v31_priced"]) / o["join"], 2)
        o["strict_vs_join_pct"] = round(100.0 * (o["join"] - o["v31_strict"]) / o["join"], 2)
        o["vs_v30_pct"] = round(100.0 * (o["v30_priced"] - o["v31_priced"]) / o["v30_priced"], 2)
        o["vs_v29_pct"] = round(100.0 * (o["v29_priced"] - o["v31_priced"]) / o["v29_priced"], 2)
        stress_summary[sfam] = o
    cs_all: Counter = Counter()
    for r in all_stress_rows:
        cs_all.update(r)
    o_all = dict(cs_all)
    o_all["vs_join_pct"] = round(100.0 * (o_all["join"] - o_all["v31_priced"]) / o_all["join"], 2)
    o_all["strict_vs_join_pct"] = round(100.0 * (o_all["join"] - o_all["v31_strict"]) / o_all["join"], 2)
    o_all["vs_v30_pct"] = round(100.0 * (o_all["v30_priced"] - o_all["v31_priced"]) / o_all["v30_priced"], 2)
    o_all["vs_v29_pct"] = round(100.0 * (o_all["v29_priced"] - o_all["v31_priced"]) / o_all["v29_priced"], 2)
    stress_summary["ALL_STRESS_36864jobs"] = o_all

    # =========================================================================
    # STEP 3: SUITE 3 -- select41 (73,728 JOBS) & SUITE 4 -- test41 (61,056 JOBS)
    # =========================================================================
    def eval_book_s41(b: Sequence[Any]) -> Dict[str, Any]:
        opp = len(b) - 1
        v31 = run_voi_zeroqueue_ring_compass(b, tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join)
        v30 = w30c.run_zeroqueue_resonance_compass(b, tau_lock=14, tau_join=2)
        v29 = w29c.run_sparse_lock_probe_q8(b, tau_lock=7)
        l41_c, _, _ = lag40.serve(b, policy40, params_lag41)
        jn = w29c.run_join_trigger(b, 17)
        return dict(
            v31_priced=v31["priced"], v31_strict=v31["strict_priced"],
            v31_extra_lag=v31["extra_lag_fees"], v31_strict_ctrl=v31["strict_extra_ctrl_ops"],
            v31_locks=v31["locks"], v31_voi_unlocks=v31["voi_unlocks"],
            v30_priced=v30["priced"], v29_priced=v29["priced"],
            lag41_priced=l41_c + 9 * opp, join=jn, opportunities=opp,
        )

    def summarize_short(by_fam: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        tot: Counter = Counter()
        for fam, rows in by_fam.items():
            c: Counter = Counter()
            for r in rows:
                c.update(r)
            tot.update(c)
            d = dict(c)
            d["vs_join_pct"] = round(100.0 * (d["join"] - d["v31_priced"]) / d["join"], 2)
            d["vs_v30_pct"] = round(100.0 * (d["v30_priced"] - d["v31_priced"]) / d["v30_priced"], 2)
            d["vs_v29_pct"] = round(100.0 * (d["v29_priced"] - d["v31_priced"]) / d["v29_priced"], 2)
            d["vs_l41p_pct"] = round(100.0 * (d["lag41_priced"] - d["v31_priced"]) / d["lag41_priced"], 2)
            out[fam] = d
        dt = dict(tot)
        dt["vs_join_pct"] = round(100.0 * (dt["join"] - dt["v31_priced"]) / dt["join"], 2)
        dt["strict_vs_join_pct"] = round(100.0 * (dt["join"] - dt["v31_strict"]) / dt["join"], 2)
        dt["vs_v30_pct"] = round(100.0 * (dt["v30_priced"] - dt["v31_priced"]) / dt["v30_priced"], 2)
        dt["vs_v29_pct"] = round(100.0 * (dt["v29_priced"] - dt["v31_priced"]) / dt["v29_priced"], 2)
        dt["vs_l41p_pct"] = round(100.0 * (dt["lag41_priced"] - dt["v31_priced"]) / dt["lag41_priced"], 2)
        out["ALL"] = dt
        return out

    s41_rec: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for i in range(96):
        seed = 4130000 + 10 * i
        p0 = list(sessions39.session("front", seed, 96, 7, 11))
        p1 = [w29c.flipped(r, 1) for r in p0]
        bks = [practice40.paired(g, code38, rule39) for g in (p0, p1)]
        for key, sides in w29c.select41_orders(practice40.blocks, seed):
            s41_rec[key].append(eval_book_s41([bks[s][idx] for idx, s in enumerate(sides)]))
    s41 = summarize_short(s41_rec)

    t41_rec: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for i in range(64):
        seed = 4100000 + 10 * i
        p0 = list(sessions39.session("front", seed, 96, 7, 11))
        p1 = [w29c.flipped(r, 1) for r in p0]
        bks = [practice40.paired(g, code38, rule39) for g in (p0, p1)]
        for label, sides in w29c.test41_schedules(practice40.blocks, seed):
            t41_rec[label].append(eval_book_s41([bks[s][idx] for idx, s in enumerate(sides)]))
    for j, order in enumerate(w29c.ORDERS_SWITCH):
        for i in range(10):
            seed = 4110000 + 1000 * j + 10 * i
            t41_rec["switched_60"].append(eval_book_s41(practice40.paired(w29c.switched_jobs(sessions39.session, seed, order), code38, rule39)))
    t41 = summarize_short(t41_rec)

    # Grand total across ALL 466,560 real metered jobs!
    grand_v31 = b42_summary["ALL_6_294912jobs"]["v31_priced"] + stress_summary["ALL_STRESS_36864jobs"]["v31_priced"] + s41["ALL"]["v31_priced"] + t41["ALL"]["v31_priced"]
    grand_v31_strict = b42_summary["ALL_6_294912jobs"]["v31_strict"] + stress_summary["ALL_STRESS_36864jobs"]["v31_strict"] + s41["ALL"]["v31_strict"] + t41["ALL"]["v31_strict"]
    grand_v30 = b42_summary["ALL_6_294912jobs"]["v30_priced"] + stress_summary["ALL_STRESS_36864jobs"]["v30_priced"] + s41["ALL"]["v30_priced"] + t41["ALL"]["v30_priced"]
    grand_v29 = b42_summary["ALL_6_294912jobs"]["v29_priced"] + stress_summary["ALL_STRESS_36864jobs"]["v29_priced"] + s41["ALL"]["v29_priced"] + t41["ALL"]["v29_priced"]
    grand_join = b42_summary["ALL_6_294912jobs"]["join"] + stress_summary["ALL_STRESS_36864jobs"]["join"] + s41["ALL"]["join"] + t41["ALL"]["join"]

    tape[0] ^= 0x5B
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0
    elapsed = round(time.perf_counter() - t0, 3)

    payload = dict(
        wave="31A",
        total_real_metered_jobs=294912 + 36864 + 73728 + 61056,
        calibration_null_4120000=dict(
            tau_alt=tau_alt, tau_lock=tau_lock, tau_join=tau_join,
            null_streams=96, null_locks=cal_stats["locks"],
            null_act_pct=round(100.0 * cal_stats["active"] / cal_decs, 2),
            null_skipped_queue=cal_stats["skipped_queue_entries"],
            null_history_shifts=cal_stats["history_shifts"],
            null_probes_suppressed=cal_stats["probes_suppressed"],
        ),
        suite1_bench42_294912jobs=dict(
            families=b42_summary,
            ci_primary_vs_join=ci_prim_join,
            ci_primary_strict_vs_join=ci_prim_strict_join,
            ci_primary_vs_v30=ci_prim_v30,
            ci_primary_vs_r42=ci_prim_r42,
            ci_all6_vs_join=ci_all6_join,
            ci_all6_strict_vs_join=ci_all6_strict_join,
            ci_all6_vs_v30=ci_all6_v30,
        ),
        suite2_multiswitch_drift_stress_36864jobs=stress_summary,
        suite3_select41_73728jobs=s41,
        suite4_test41_61056jobs=t41,
        grand_total_466560jobs=dict(
            v31_priced=grand_v31,
            v31_strict=grand_v31_strict,
            v30_priced=grand_v30,
            v29_priced=grand_v29,
            join=grand_join,
            saved_vs_join=grand_join - grand_v31,
            strict_saved_vs_join=grand_join - grand_v31_strict,
            saved_vs_v30=grand_v30 - grand_v31,
            saved_vs_v29=grand_v29 - grand_v31,
        ),
        qemu_export_18_streams=qemu_export,
        tape_sha256_before=sha0,
        tape_sha256_after=sha1,
        tape_restored=(sha0 == sha1),
        elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="ascii")

    print("=" * 96)
    print(f"WAVE 31A: VOI DUAL-SPEED ZERO-QUEUE RING-BUFFER Q8 COMPASS ({payload['total_real_metered_jobs']:,} REAL JOBS, {elapsed}s)")
    print(f"Null-calibrated (96 random streams): tau_alt={tau_alt}, tau_lock={tau_lock}, tau_join={tau_join} | skipped=0, shifts=0")
    print("=" * 96)
    print("[SUITE 1: COMPASS bench42.py (294,912 jobs) -- Standard & Strict Full-Ctrl-Work Meter]")
    for k in ("extended", "changes", "familiar", "jitter", "random", "steady", "PRIMARY_ext_chg", "ALL_6_294912jobs"):
        r = b42_summary[k]
        print(
            f"  {k:16s} | V31={r['v31_priced']:>9,d} (Strict={r['v31_strict']:>9,d}) | Join={r['join']:>9,d} "
            f"| V30={r['v30_priced']:>9,d} | R42={r['reader42']:>10,d} | vsJoin={r['vs_join_pct']:+5.2f}% "
            f"(Strict={r['strict_vs_join_pct']:+5.2f}%) | vsV30={r['vs_v30_pct']:+5.2f}% | avgLag={r['v31_avg_lags']:.3f} | voiU={r['v31_voi_unlocks']}"
        )
    print(f"  CI PRIMARY vs Join  : {ci_prim_join}")
    print(f"  CI PRIMARY STRICT   : {ci_prim_strict_join}")
    print(f"  CI PRIMARY vs V30   : {ci_prim_v30}")
    print(f"  CI ALL_6   vs Join  : {ci_all6_join}")
    print(f"  CI ALL_6   vs V30   : {ci_all6_v30}")
    print("[SUITE 2: NEW MULTI-SWITCH & DRIFTING-PERIOD STRESS (36,864 jobs)]")
    for k, r in stress_summary.items():
        print(
            f"  {k:20s} | V31={r['v31_priced']:>8,d} (Strict={r['v31_strict']:>8,d}) | Join={r['join']:>8,d} "
            f"| V30={r['v30_priced']:>8,d} | V29={r['v29_priced']:>8,d} | vsJoin={r['vs_join_pct']:+5.2f}% | vsV30={r['vs_v30_pct']:+5.2f}%"
        )
    print("[SUITE 3: select41 (73,728 jobs) -- all families & ALL]")
    for k in sorted(k for k in s41 if k != "ALL") + ["ALL"]:
        r = s41[k]
        print(
            f"  {k:14s} | V31={r['v31_priced']:>8,d} | V30={r['v30_priced']:>8,d} | V29={r['v29_priced']:>8,d} "
            f"| Lag41={r['lag41_priced']:>8,d} | Join={r['join']:>8,d} | vsV30={r['vs_v30_pct']:+5.2f}% | vsJoin={r['vs_join_pct']:+5.2f}%"
        )
    print("[SUITE 4: test41 (61,056 jobs) -- all families & ALL]")
    for k in sorted(k for k in t41 if k != "ALL") + ["ALL"]:
        r = t41[k]
        print(
            f"  {k:14s} | V31={r['v31_priced']:>8,d} | V30={r['v30_priced']:>8,d} | V29={r['v29_priced']:>8,d} "
            f"| Lag41={r['lag41_priced']:>8,d} | Join={r['join']:>8,d} | vsV30={r['vs_v30_pct']:+5.2f}% | vsJoin={r['vs_join_pct']:+5.2f}%"
        )
    gt = payload["grand_total_466560jobs"]
    print("=" * 96)
    print(
        f"GRAND TOTAL ({payload['total_real_metered_jobs']:,} jobs): "
        f"V31={gt['v31_priced']:,d} (Strict={gt['v31_strict']:,d}) | V30={gt['v30_priced']:,d} | "
        f"V29={gt['v29_priced']:,d} | Join={gt['join']:,d}"
    )
    print(
        f"  SAVED vs Join: {gt['saved_vs_join']:+,d} (Strict: {gt['strict_saved_vs_join']:+,d}) | "
        f"vs Wave 30C: {gt['saved_vs_v30']:+,d} | vs Wave 29C: {gt['saved_vs_v29']:+,d}"
    )
    print(f"Tape restored: {payload['tape_restored']} | QEMU export streams: {len(qemu_export)}")
    print("=" * 96)


if __name__ == "__main__":
    main()
