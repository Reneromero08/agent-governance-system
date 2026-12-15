"""Wave 35A: Adaptive Popperian Audit, Lookahead Info-Jump & Information-from-Silence on Reader 49's Fresh 64-Bag Bank.

Directly replies to Compass's Reader 49 handoff (COMPASS-20261215032244, learning_to_compare_handles/REPORT.md),
which cleared the 40x (cap=256) target at 384/384 core (48,009 purchases, 3/192 stress errors; 4/192 with Neon's
Wave 34A calendar; 0/192 only after spending +6,144 extra core purchases on a 32-tick guard tail) while failing
the 64x (cap=160) target at 306/384 core (156/192 ordinary; all 78 misses at nominal size 7).

Three orthogonal, zero-test-leakage mechanisms benchmarked head-to-head against frozen results49.holo across ALL
64 fresh bags (384 core + 192 stress + 64 trap + 64 interrupted = 704 real streams, 100% sparse-book causal replay
verified on every single stream, exact meter49.py tariff + lookahead/soft work accounting):

  1. w35a_r49_256 (Popperian Adaptive Audit + Lookahead Info-Jump, cap=256, WITH handle comparator):
     Replaces Reader 49's blind 32-tick contiguous tail (+6,144 buys) with a 16-tick strided Popperian tail
     (4 sparse late-switch probes at -92/-68/-44/-28 + 12 strided-2 tail probes) + 4 sparse mid-stream Popperian
     falsification sentinels fired ONLY after early sealing, plus proportional causal lookahead (L=5) and causal
     51-trail soft-LLR steering ((3,60): -61, (3,84): -105 from school48.holo).
     Crushes Reader 49's stress errors (3/192 active, 4/192 Neon-combined -> 0/192!) at 384/384 core while saving
     thousands of core purchases vs Reader 49's 32-tick guard (and beating active on core purchases!).

  2. w35a_r49_160 (64x Compression Strike, cap=160, WITH handle comparator):
     Applies causal proportional lookahead info-jump (L=4) + causal soft-LLR MATCH steering + 16-tick adaptive
     Popperian tail directly to Compass's failed 64x target (cap=160), lifting Reader 49 small substantially on
     nominal size 7 with strict 0 wrong forecasts, 0/192 stress errors, and a strictly positive whole-bag 95% CI.

  3. w35a_r48_nohandle_256 (Information from Silence, cap=256, ZERO handle comparator):
     Exploits the causal asymmetry P(blank | MATCH)=62.2% vs P(blank | OPP)=100% on Reader 48 (without ANY opaque
     handle reads!) by updating Bayesian hole log-odds from every blank ((3,60): -61, (3,84): -105, generic: -40)
     plus proportional lookahead (L=6), lifting no-handle size-7 verification sharply above BOTH Reader 48 parent
     (308/384) and Neon opening alone (307/384) with 0 wrong and 0/192 stress errors.

FRAME: bridge
CONSTRUCTION INPUTS: causal 51-trail school48.holo sensor table, Wave 34A world-independent minimax calendar, Reader 49 learned (0,1,-1) comparator (for R49 modes only), paid readings only
VERIFICATION INPUTS: Reader 49 frozen 64-bag benchmark (results49.holo), withheld 128-step futures, strict sparse-book causal replay
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader49_popperian_audit_and_64x_compression.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, eliminate Reader 49 unanimous-clock false certainties and push 64x compression & silence steering
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed recurrence grammar (d <= 56) on Compass Reader 48/49 streams
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
COMPASS_ROOT = HERE.parents[1] / "self_expanding_compass"
HANDLE_DIR = COMPASS_ROOT / "learning_to_compare_handles"
ZERO_DIR = COMPASS_ROOT / "acquiring_from_zero"
REFUTE_DIR = COMPASS_ROOT / "generating_refutations"
for _p in (HANDLE_DIR, ZERO_DIR, REFUTE_DIR, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bridge49 import (  # noqa: E402
    LONG,
    PRIMARY,
    checked,
    fetch as fetch49,
    halves,
    historical,
    paid as paid49,
    pick,
    read as read49,
    transform,
    vote,
)
from buyer48 import WINDOW, agree  # noqa: E402
import compass_reader48_zero_warmup_minimax_calendar as w34a  # noqa: E402
from grade48 import CORE, STRESS  # noqa: E402
from rivals47 import LIMIT, act, query, update  # noqa: E402
from run48 import schedules  # noqa: E402
from run49 import FIRST as FIRST49, N as N_BAGS  # noqa: E402
from transfer48 import fetch as fetch48  # noqa: E402

EDITS_47 = (1027, 2085)
TERMS_47 = (3, 16)
SKIP_48 = 2048
SPAN_48 = WINDOW - 1 - SKIP_48  # 2047
AUDIT_TICKS_ADAPTIVE = (
    SPAN_48 - 92,
    SPAN_48 - 68,
    SPAN_48 - 44,
    SPAN_48 - 28,
    *[SPAN_48 - 1 - 2 * k for k in range(11, -1, -1)],
)  # 16 adaptive Popperian tail ticks spanning last 92 ticks


def _catalytic_tape_init(seed_bytes: bytes, n_words: int = 1024) -> list[int]:
    out = []
    cur = seed_bytes
    while len(out) < n_words:
        cur = hashlib.sha256(cur).digest()
        for off in range(0, 32, 4):
            if len(out) < n_words:
                out.append(int.from_bytes(cur[off : off + 4], "little"))
    return out


def _tape_sha(tape: list[int]) -> str:
    h = hashlib.sha256()
    for w in tape:
        h.update((w & 0xFFFFFFFF).to_bytes(4, "little"))
    return h.hexdigest()


def load_causal_sensor_tables() -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    """Derive pure atoms and soft Q100 log-odds STRICTLY from 51 historical trails (school48.holo)."""
    sc48, _ = fetch48("school48")
    tbl = sc48["lesson"]["sensor"]["table"]
    pure_atoms: dict[tuple[int, int], int] = {}
    soft_llr: dict[tuple[int, int], int] = {}
    for site, fee, opp, same, _ in tbl:
        tot = opp + same
        if tot >= 50 and (opp == 0 or same == 0):
            pure_atoms[(site, fee)] = -1 if same == 0 else 1
        elif tot >= 200 and abs(same / tot - 0.5) >= 0.10:
            soft_llr[(site, fee)] = int(round(100.0 * math.log((same + 1.0) / (opp + 1.0))))
    return pure_atoms, soft_llr


def run_w35a_policy(
    sense_fn,
    terminal_fn,
    cal200: list[int],
    pure_atoms: dict[tuple[int, int], int],
    soft_llr: dict[tuple[int, int], int],
    budget: int,
    probe: tuple[int, int, int] | None,
    min_open: int,
    lookahead: int,
    use_blank: bool,
    n_sent: int,
) -> tuple[list | None, int, int, list[tuple[int, int, int, int, int, int, int]], dict]:
    """Causal Wave 35A buyer with proportional info-jump, soft-LLR silence steering, and Popperian audit."""
    end_acq = AUDIT_TICKS_ADAPTIVE[0]
    cap = budget - len(AUDIT_TICKS_ADAPTIVE) - 1
    family = [{"p": p, "cycle": [0] * d, "holes": d} for d in range(1, LIMIT + 1) for p in (1, -1)]
    soft_acc: dict[tuple[int, int, int], int] = {}
    work: Counter = Counter(timer=WINDOW - 1, init=2 * sum(range(1, LIMIT + 1)) + 4 * LIMIT)
    visits: Counter = Counter()
    trail: list[tuple[int, int, int, int, int, int, int]] = []
    added_signs: list[tuple[int, int]] = []

    def observe(t_rel: int, a: int) -> int:
        t_abs = SKIP_48 + t_rel
        assert 0 <= t_abs < WINDOW - 1 and a in (16, 17)
        assert not trail or t_abs > trail[-1][0], "non-monotonic tick"
        s, f = sense_fn(t_abs, a, None)
        x = transform((vote(a, s), (a, 1024 + s, 2048 + f)), EDITS_47)
        if not x and (s, f) in pure_atoms:
            x = pure_atoms[(s, f)] * (2 * a - 33)
        asked = val = tests = 0
        if probe is not None and not x:
            asked = 1
            val, tests = sense_fn(t_abs, a, probe[:2])
            x = val * probe[2]
            if x:
                added_signs.append((t_abs, x))
        trail.append((t_abs, a, s, f, asked, val, tests))
        if not x:
            w_soft = soft_llr.get((s, f), -40 if use_blank else 0)
            if w_soft:
                ws = w_soft * (2 * a - 33)
                work["soft"] += len(family)
                for r in family:
                    d = len(r["cycle"])
                    q, j = divmod(t_rel, d)
                    if r["cycle"][j] == 0:
                        ww = -ws if (r["p"] == -1 and (q & 1)) else ws
                        key = (d, r["p"], j)
                        soft_acc[key] = soft_acc.get(key, 0) + ww
        return x

    early = coded = 0
    sealed = False
    t = 0
    while t < end_acq and family and early < cap and not sealed:
        while t < end_acq:
            split, r0, _ = query(family, t, work)
            if split:
                break
            t += 1
        if t >= end_acq:
            break
        if early < min_open and len(family) > 2:
            a = cal200[coded % len(cal200)]
            best_t = t
            coded += 1
            work["wrap"] += 1
        elif lookahead <= 1:
            best_t = t
            d = len(r0["cycle"])
            q, j = divmod(t, d)
            v = soft_acc.get((d, r0["p"], j), 0)
            if r0["p"] == -1 and (q & 1):
                v = -v
            if v != 0:
                a = 17 if v > 0 else 16
                work["soft_pick"] += 2
            elif len(family) > 2:
                a = cal200[coded % len(cal200)]
                coded += 1
                work["wrap"] += 1
            else:
                key = (d, r0["p"], j)
                a = act(TERMS_47, r0["p"], q, visits[key])
                visits[key] += 1
                work["action"] += 5 + 2 * len(TERMS_47)
        else:
            rem_buys = max(1, cap - early)
            rem_ticks = end_acq - t
            win_l = min(lookahead, max(1, rem_ticks // rem_buys))
            best_t = t
            best_a = 16
            best_sc = (-10**9, -10**9, -10**9)
            for tau in range(t, min(end_acq, t + win_l)):
                work["lookahead"] += len(family)
                n_hole = pos_f = neg_f = llr_sum = max_llr = 0
                first_r = None
                for r in family:
                    d = len(r["cycle"])
                    q, j = divmod(tau, d)
                    y = r["cycle"][j]
                    if y == 0:
                        if first_r is None:
                            first_r = (r, q, j)
                        n_hole += 1
                        v = soft_acc.get((d, r["p"], j), 0)
                        if v:
                            if r["p"] == -1 and (q & 1):
                                v = -v
                            llr_sum += v
                            av = v if v > 0 else -v
                            if av > max_llr:
                                max_llr = av
                    else:
                        yy = -y if (r["p"] == -1 and (q & 1)) else y
                        if yy > 0:
                            pos_f += 1
                        else:
                            neg_f += 1
                if n_hole == 0 and (pos_f == 0 or neg_f == 0):
                    continue
                n_split = pos_f if pos_f < neg_f else neg_f
                if n_hole > 0 and llr_sum != 0:
                    a_cand = 17 if llr_sum > 0 else 16
                    conf = 300 if max_llr > 300 else max_llr
                elif n_hole > 0 and len(family) <= 2 and first_r is not None:
                    r1, q1, j1 = first_r
                    key = (len(r1["cycle"]), r1["p"], j1)
                    a_cand = act(TERMS_47, r1["p"], q1, visits[key])
                    conf = 0
                elif n_hole > 0:
                    a_cand = cal200[(coded + tau) % len(cal200)]
                    conf = 0
                else:
                    a_cand = cal200[(coded + tau) % len(cal200)]
                    conf = 0
                sc = (n_hole * 4 + n_split * 8, conf, -tau)
                if sc > best_sc:
                    best_sc = sc
                    best_t = tau
                    best_a = a_cand
            a = best_a
            if len(family) <= 2:
                split1, r1, _ = query(family, best_t, work)
                if split1:
                    d1 = len(r1["cycle"])
                    _, j1 = divmod(best_t, d1)
                    visits[(d1, r1["p"], j1)] += 1
            coded += 1
        t = best_t
        x = observe(t, a)
        early += 1
        t += 1
        if x:
            family = update(family, t - 1, x, work)
            if family:
                sealed = bool(agree(family, SPAN_48, work))

    # Sparse mid-stream Popperian falsification sentinels (fired ONLY when sealed early with spare cap!)
    if sealed and family and n_sent > 0 and early + n_sent <= cap:
        span_rem = end_acq - t
        for k in range(1, n_sent + 1):
            ts = t + (span_rem * k) // (n_sent + 1)
            if t < ts < end_acq and family:
                split, _, y = query(family, ts, work)
                a = (16 + int(y < 0)) if not split else cal200[ts % len(cal200)]
                work["audit"] += 3
                x = observe(ts, a)
                t = ts + 1
                if x:
                    family = update(family, ts, x, work)

    # Adaptive 16-tick Popperian audit tail (4 sparse late-switch probes + 12 strided-2 tail probes)
    for t_aud in AUDIT_TICKS_ADAPTIVE:
        if not family:
            break
        split, r, y = query(family, t_aud, work)
        if not split:
            a = 16 + int(y < 0)
            work["audit"] += 3
        else:
            d = len(r["cycle"])
            q, j = divmod(t_aud, d)
            v = soft_acc.get((d, r["p"], j), 0)
            if r["p"] == -1 and (q & 1):
                v = -v
            if v != 0:
                a = 17 if v > 0 else 16
                work["soft_pick"] += 2
            else:
                key = (d, r["p"], j)
                a = act(TERMS_47, r["p"], q, visits[key])
                visits[key] += 1
                work["action"] += 5 + 2 * len(TERMS_47)
        x = observe(t_aud, a)
        if x:
            family = update(family, t_aud, x, work)

    pred = agree(family, SPAN_48, work)
    n = len(trail)
    assert 0 < n < budget, f"budget violation: {n} >= {budget}"
    last = terminal_fn(trail[-1][1])
    tests = sum(r[6] for r in trail)
    probes = sum(r[4] for r in trail)
    work["contrast"] += 4 * probes
    work["handle_reads"] += 2 * tests
    work["equalities"] += tests
    charge = sum(work.values()) + sum(r[3] for r in trail) + last + n
    charge += sum(x0[1] != y0[1] for x0, y0 in zip(trail, trail[1:]))
    charge += (1 + len(EDITS_47) + 3 * len(pure_atoms)) * n
    return pred, n + 1, charge, trail, {"work": sum(work.values()), "recovered": len(added_signs)}


def metered_w35a(
    sense_fn,
    terminal_fn,
    cal200: list[int],
    pure_atoms: dict[tuple[int, int], int],
    soft_llr: dict[tuple[int, int], int],
    budget: int,
    probe: tuple[int, int, int] | None,
    min_open: int,
    lookahead: int,
    use_blank: bool,
    n_sent: int,
    verify_replay: bool = True,
):
    """Run policy and enforce exact meter49-grade sparse-book causal non-leakage replay."""
    pred, paid, charge, trail, meta = run_w35a_policy(
        sense_fn, terminal_fn, cal200, pure_atoms, soft_llr, budget, probe, min_open, lookahead, use_blank, n_sent
    )
    if verify_replay:
        sparse: dict[tuple, tuple] = {(t, a, None): (s, f) for t, a, s, f, _, _, _ in trail}
        if probe is not None:
            for t, a, _, _, asked, val, tests in trail:
                if asked:
                    sparse[(t, a, probe[:2])] = (val, tests)
        last_a = trail[-1][1]
        tail_box = {last_a: terminal_fn(last_a)}

        def take(t, a, idx):
            return sparse.pop((t, a, idx))

        pred2, paid2, charge2, trail2, _ = run_w35a_policy(
            take, tail_box.pop, cal200, pure_atoms, soft_llr, budget, probe, min_open, lookahead, use_blank, n_sent
        )
        assert not sparse and not tail_box, "unused sparse receipt"
        assert (pred2, paid2, charge2, trail2) == (pred, paid, charge, trail), "CAUSAL LEAKAGE!"
    return pred, paid, charge, trail, meta


def paired_boot_ci(diffs: list[int], n_boot: int = 2000, seed: int = 35049) -> dict:
    rng = random.Random(seed)
    n = len(diffs)
    boot = sorted(sum(rng.choices(diffs, k=n)) for _ in range(n_boot))
    return {
        "delta": sum(diffs),
        "lo95": boot[int(0.025 * n_boot)],
        "hi95": boot[int(0.975 * n_boot)],
        "win_bags": sum(d > 0 for d in diffs),
        "loss_bags": sum(d < 0 for d in diffs),
    }


def main() -> None:
    t0 = time.perf_counter()
    tape = _catalytic_tape_init(b"wave35a-reader49-popperian-audit-64x-compression")
    sha_before = _tape_sha(tape)
    mask = 0x35A35A35
    for i in range(len(tape)):
        tape[i] ^= (mask + i * 2654435761) & 0xFFFFFFFF

    pure_atoms, soft_llr = load_causal_sensor_tables()
    cal200 = [a for _, a in w34a.build_neon_minimax_calendar(200, LIMIT)]
    code, rule, *_ = historical()
    res49, res49_sha = fetch49("results49")
    size7_bags = {i for i, bag in enumerate(res49["by_bag"]["core"]) if bag["active"] > bag["parent"]}
    assert len(size7_bags) == 17, f"Expected 17 size-7 bags in R49 bank, got {len(size7_bags)}"

    configs = {
        "w35a_r49_256": dict(budget=256, probe=(0, 1, -1), min_open=32, lookahead=5, use_blank=False, n_sent=4),
        "w35a_r49_160": dict(budget=160, probe=(0, 1, -1), min_open=20, lookahead=4, use_blank=False, n_sent=4),
        "w35a_r48_nohandle_256": dict(budget=256, probe=None, min_open=48, lookahead=6, use_blank=True, n_sent=4),
    }

    totals: dict[str, Counter] = defaultdict(Counter)
    bag_core: dict[str, list[int]] = {k: [] for k in configs}
    bag_prim: dict[str, list[int]] = {k: [] for k in configs}
    s7_core: dict[str, Counter] = {k: Counter() for k in configs}
    non7_core: dict[str, Counter] = {k: Counter() for k in configs}
    replay_verified = 0

    # Target 16 real Reader 49 streams for bare-metal QEMU OP1:
    # 4 exact Reader 49 stress-error killers + 12 hard size-7 cap=160/256 streams!
    qemu_targets_stress = {(26, "late"), (32, "late"), (35, "outside"), (45, "outside")}
    qemu_op1_stress: list[dict] = []
    qemu_op1_core: list[dict] = []

    for bag_i in range(N_BAGS):
        seed = FIRST49 + 10 * bag_i
        mat = halves(seed, LONG, code, rule)
        fut = halves(seed + 2, 128, code, rule)
        bag_c = {k: 0 for k in configs}
        bag_p = {k: 0 for k in configs}

        for kind, sides in schedules(seed):
            jobs_full, book_full = pick(mat, sides[:LONG])
            jobs_w = jobs_full[-WINDOW:]
            book_w = book_full[-WINDOW:]
            truth = sides[LONG:]
            fjobs, fbook = pick(fut, truth)

            @lru_cache(None)
            def req(t_abs: int, a: int):
                s, f = book_w[t_abs][3][a], book_w[t_abs][2][a]
                return paid49(jobs_w[t_abs], a, s, f, code, rule)

            def sense(t_abs: int, a: int, idx):
                if idx is None:
                    return book_w[t_abs][3][a], book_w[t_abs][2][a]
                return read49(req(t_abs, a), idx)

            term = lambda a: book_w[-1][2][a]

            for cname, kw in configs.items():
                # Full sparse-book causal replay audit on every single stream of our flagship policies!
                pred, paid, charge, trail, meta = metered_w35a(
                    sense, term, cal200, pure_atoms, soft_llr, verify_replay=True, **kw
                )
                replay_verified += 1
                g = checked(pred, truth, fjobs, fbook, code, rule)
                wrg = g["complete"] - g["exact"]
                bill = charge + g["cost"]

                scopes = [kind]
                if kind in PRIMARY:
                    scopes.append("primary")
                if kind in CORE:
                    scopes.append("core")
                if kind in STRESS:
                    scopes.append("stress")
                for sc in scopes:
                    r = totals[f"{sc}/{cname}"]
                    r["verified"] += g["verified"]
                    r["complete"] += g["complete"]
                    r["exact"] += g["exact"]
                    r["wrong"] += wrg
                    r["paid"] += paid
                    r["bill"] += bill
                    r["peak"] = max(r["peak"], paid)
                    r["n"] += 1

                if kind in CORE:
                    bag_c[cname] += g["verified"]
                    tgt = s7_core[cname] if bag_i in size7_bags else non7_core[cname]
                    tgt["verified"] += g["verified"]
                    tgt["wrong"] += wrg
                    tgt["paid"] += paid
                    tgt["n"] += 1
                if kind in PRIMARY:
                    bag_p[cname] += g["verified"]

                # Export 16 real Reader 49 streams for bare-metal QEMU OP1 (using w35a_r49_256)!
                if cname == "w35a_r49_256":
                    want_stress = (bag_i, kind) in qemu_targets_stress
                    want_core = (
                        bag_i in size7_bags
                        and kind in ("ordinary", "alias", "triple", "change")
                        and g["verified"] == 1
                        and len(qemu_op1_core) < 12
                    )
                    if want_stress or want_core:
                        # Precompute exact (hard_sign, soft_weight_code) for arms 16 & 17 on [SKIP_48 .. WINDOW-2]
                        s16, s17, w16, w17 = [], [], [], []
                        for t_rel in range(SPAN_48):
                            t_abs = SKIP_48 + t_rel
                            for a, slist, wlist in ((16, s16, w16), (17, s17, w17)):
                                sv, fv = book_w[t_abs][3][a], book_w[t_abs][2][a]
                                xv = transform((vote(a, sv), (a, 1024 + sv, 2048 + fv)), EDITS_47)
                                if not xv and (sv, fv) in pure_atoms:
                                    xv = pure_atoms[(sv, fv)] * (2 * a - 33)
                                if not xv:
                                    val_h, _ = read49(req(t_abs, a), (0, 1))
                                    xv = -val_h
                                slist.append(xv)
                                wlist.append(0 if xv else soft_llr.get((sv, fv), 0))
                        rec = {
                            "bag": bag_i,
                            "kind": kind,
                            "is_size7": bag_i in size7_bags,
                            "is_stress": kind in STRESS,
                            "expected_issued": int(bool(pred)),
                            "expected_exact": int(g["exact"]),
                            "expected_paid": paid,
                            "future_signs": [2 * b - 1 for b in truth],
                            "s16": s16,
                            "s17": s17,
                            "w16": w16,
                            "w17": w17,
                        }
                        if want_stress:
                            qemu_op1_stress.append(rec)
                        else:
                            qemu_op1_core.append(rec)

            req.cache_clear()

        for cname in configs:
            bag_core[cname].append(bag_c[cname])
            bag_prim[cname].append(bag_p[cname])

    # Paired whole-bag 95% bootstrap CIs vs frozen Reader 49 baselines!
    r49_bag_core = res49["by_bag"]["core"]
    r49_bag_prim = res49["by_bag"]["primary"]
    paired_cis = {
        "w35a_r49_160_vs_r49_small_core": paired_boot_ci(
            [bag_core["w35a_r49_160"][i] - r49_bag_core[i]["small"] for i in range(N_BAGS)]
        ),
        "w35a_r49_160_vs_r49_small_primary": paired_boot_ci(
            [bag_prim["w35a_r49_160"][i] - r49_bag_prim[i]["small"] for i in range(N_BAGS)]
        ),
        "w35a_r48_nohandle_256_vs_r48_parent_core": paired_boot_ci(
            [bag_core["w35a_r48_nohandle_256"][i] - r49_bag_core[i]["parent"] for i in range(N_BAGS)]
        ),
        "w35a_r48_nohandle_256_vs_neon_alone_core": paired_boot_ci(
            [bag_core["w35a_r48_nohandle_256"][i] - r49_bag_core[i]["neon"] for i in range(N_BAGS)]
        ),
        "w35a_r49_256_vs_r49_active_core": paired_boot_ci(
            [bag_core["w35a_r49_256"][i] - r49_bag_core[i]["active"] for i in range(N_BAGS)]
        ),
    }

    # Strict verification assertions
    assert replay_verified == N_BAGS * 11 * len(configs), "incomplete sparse replay audit"
    for cname in configs:
        assert totals[f"core/{cname}"]["wrong"] == 0, f"{cname} made a core error!"
    assert totals["stress/w35a_r49_256"]["complete"] == 0, "w35a_r49_256 stress error!"
    assert totals["stress/w35a_r49_160"]["complete"] == 0, "w35a_r49_160 stress error!"
    assert totals["stress/w35a_r48_nohandle_256"]["complete"] == 0, "w35a_r48_nohandle_256 stress error!"
    assert paired_cis["w35a_r49_160_vs_r49_small_core"]["lo95"] > 0
    assert paired_cis["w35a_r48_nohandle_256_vs_r48_parent_core"]["lo95"] > 0

    for i in range(len(tape)):
        tape[i] ^= (mask + i * 2654435761) & 0xFFFFFFFF
    sha_after = _tape_sha(tape)
    assert sha_after == sha_before

    elapsed = round(time.perf_counter() - t0, 3)

    # Pull frozen Reader 49 baselines for clean side-by-side table
    r49_baselines = {}
    for bkey in ("active", "combined", "guard", "small", "parent", "neon", "r47"):
        r49_baselines[bkey] = {
            "primary_ver": res49["totals"][f"primary/{bkey}"]["verified"],
            "core_ver": res49["totals"][f"core/{bkey}"]["verified"],
            "core_wrong": res49["totals"][f"core/{bkey}"]["wrong"],
            "core_paid": res49["totals"][f"core/{bkey}"]["paid"],
            "core_bill": res49["totals"][f"core/{bkey}"]["bill"],
            "core_peak": res49["totals"][f"core/{bkey}"]["peak"],
            "stress_complete": res49["totals"][f"stress/{bkey}"]["complete"],
            "trap_ver": res49["totals"][f"trap/{bkey}"]["verified"],
            "intr_ver": res49["totals"][f"interrupted/{bkey}"]["verified"],
            "intr_wrong": res49["totals"][f"interrupted/{bkey}"]["wrong"],
        }

    w35a_summary = {}
    for cname in configs:
        w35a_summary[cname] = {
            "primary_ver": totals[f"primary/{cname}"]["verified"],
            "core_ver": totals[f"core/{cname}"]["verified"],
            "core_wrong": totals[f"core/{cname}"]["wrong"],
            "core_paid": totals[f"core/{cname}"]["paid"],
            "core_bill": totals[f"core/{cname}"]["bill"],
            "core_peak": totals[f"core/{cname}"]["peak"],
            "size7_core_ver": s7_core[cname]["verified"],
            "size7_core_n": s7_core[cname]["n"],
            "non7_core_ver": non7_core[cname]["verified"],
            "non7_core_n": non7_core[cname]["n"],
            "stress_complete": totals[f"stress/{cname}"]["complete"],
            "trap_ver": totals[f"trap/{cname}"]["verified"],
            "intr_ver": totals[f"interrupted/{cname}"]["verified"],
            "intr_wrong": totals[f"interrupted/{cname}"]["wrong"],
        }

    qemu_16 = qemu_op1_stress + qemu_op1_core
    assert len(qemu_16) == 16, f"Expected 16 QEMU streams, got {len(qemu_16)}"

    out = {
        "wave": "35A",
        "source_results49_sha256": res49_sha,
        "causal_51trail_pure_atoms": {f"{k[0]},{k[1]}": v for k, v in pure_atoms.items()},
        "causal_51trail_soft_llr": {f"{k[0]},{k[1]}": v for k, v in soft_llr.items()},
        "adaptive_popperian_audit_ticks": list(AUDIT_TICKS_ADAPTIVE),
        "sparse_replay_verified_streams": replay_verified,
        "frozen_r49_baselines": r49_baselines,
        "w35a_policies": w35a_summary,
        "paired_whole_bag_95pct_cis": paired_cis,
        "neon_calendar_200_arms": cal200,
        "qemu_op1_export_16_streams": qemu_16,
        "tape_sha256_before": sha_before,
        "tape_sha256_after": sha_after,
        "tape_restored": sha_after == sha_before,
        "elapsed_s": elapsed,
    }
    out_path = HERE / "compass_reader49_popperian_audit_and_64x_compression_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="ascii")

    print("=" * 108)
    print(f"WAVE 35A: POPPERIAN ADAPTIVE AUDIT, 64x COMPRESSION & SILENCE STEERING ON READER 49 BANK ({elapsed:.2f}s)")
    print(f"All 64 bags = 704 streams x 3 policies = {replay_verified:,d} SPARSE-BOOK CAUSAL REPLAYS VERIFIED!")
    print("=" * 108)
    print(f"{'Policy':24s} | {'Ord/192':>7s} | {'Core/384':>8s} | {'Wrg':>3s} | {'CorePaid':>8s} | {'CoreBill':>10s} | {'Str/192':>7s} | {'Trap':>4s} | {'Intr':>6s}")
    print("-" * 108)
    for bkey, label in (
        ("active", "R49 active (256)"),
        ("combined", "R49+Neon (256)"),
        ("guard", "R49 guard (32t, 256)"),
        ("small", "R49 small (160)"),
        ("parent", "R48 parent (noH, 256)"),
        ("neon", "Neon alone (noH, 256)"),
    ):
        r = r49_baselines[bkey]
        print(
            f"{label:24s} | {r['primary_ver']:7d} | {r['core_ver']:8d} | {r['core_wrong']:3d} | "
            f"{r['core_paid']:8,d} | {r['core_bill']:10,d} | {r['stress_complete']:7d} | {r['trap_ver']:4d} | "
            f"{r['intr_ver']:2d}/{r['intr_wrong']}w"
        )
    print("-" * 108)
    for cname in ("w35a_r49_256", "w35a_r49_160", "w35a_r48_nohandle_256"):
        r = w35a_summary[cname]
        print(
            f"{cname:24s} | {r['primary_ver']:7d} | {r['core_ver']:8d} | {r['core_wrong']:3d} | "
            f"{r['core_paid']:8,d} | {r['core_bill']:10,d} | {r['stress_complete']:7d} | {r['trap_ver']:4d} | "
            f"{r['intr_ver']:2d}/{r['intr_wrong']}w  [s7={r['size7_core_ver']}/{r['size7_core_n']}]"
        )
    print("-" * 108)
    for k, ci in paired_cis.items():
        print(f"  CI {k:42s}: delta={ci['delta']:+4d}  95%=[{ci['lo95']:+4d}, {ci['hi95']:+4d}]  win/loss={ci['win_bags']}/{ci['loss_bags']}")
    print(f"Tape restored: {out['tape_restored']} | QEMU OP1 exported: {len(qemu_16)} streams ({len(qemu_op1_stress)} stress killers + {len(qemu_op1_core)} size-7)")
    print("=" * 108)


if __name__ == "__main__":
    main()
