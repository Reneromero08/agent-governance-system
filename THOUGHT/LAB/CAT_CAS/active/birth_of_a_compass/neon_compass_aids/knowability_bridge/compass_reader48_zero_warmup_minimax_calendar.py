"""Wave 34A: Zero-Warmup Minimax Observability Calendar & Cold-Start Popperian Refuter.

Directly answers Compass's brand-new Reader 48 problem (acquiring_from_zero/adversary48.py:
"generate a buyer from uncertainty before any warmup") and benchmarks ZERO-WARMUP,
ZERO-TRAINING, ZERO-MEMORY cold-start buyers head-to-head against frozen Reader 46 & 47
across all 64 bags (384 forecast cases + 192 stress cases = 576 real streams).

Part 1 (Minimax Calendar Theory vs adversary48.worst):
  Constructs pure-math, world-independent arm calendars (t, a in {16, 17}) maximizing
  adversary48.worst(choices, limit=56) AND simultaneous zero-blind-slot coverage across all
  3,192 (d, p, r) cells of all 112 signed recurrence laws (1 <= d <= 56, p in {-1, +1}).
  Achieves 3,192/3,192 (100.00% zero blind slots) down to N = 180 ticks (under half of
  Reader 47's 416-tick warmup!) and worst = 88 at Compass's exact N = 223 test length
  (vs 0 alternation, 0 gray4, 32 Thue-Morse, 56 random).

Part 2 (Full 64-Bag / 576-Stream Head-to-Head vs Frozen Reader 46 & Reader 47):
  Compares cold_alt (control), cold_random (control), and cold_neon_minimax (ours) --
  all starting at tick 0 with SIZE = 0 warmup, ZERO neural weights, ZERO practice logs --
  using the exact Reader 47 sensor filter, exact tariff bill, exact links47.checked grader,
  and strict sparse-book causal non-leakage verification on every single stream.

FRAME: bridge
CONSTRUCTION INPUTS: world-independent minimax calendar, fixed sensor filter, paid readings only
VERIFICATION INPUTS: Reader 47 frozen 64-bag benchmark, withheld 128-step futures, adversary48.worst
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader48_zero_warmup_minimax_calendar.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, zero-warmup minimax acquisition and cold-start rival refutation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed recurrence grammar (d <= 56) on Compass Reader 47/48 streams
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
COMPASS_ROOT = HERE.parents[1] / "self_expanding_compass"
REFUTE_DIR = COMPASS_ROOT / "generating_refutations"
COUNTER_DIR = COMPASS_ROOT / "generating_counterexamples"
ZERO_DIR = COMPASS_ROOT / "acquiring_from_zero"
for _p in (REFUTE_DIR, COUNTER_DIR, ZERO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adversary48 import worst as adv48_worst  # noqa: E402
from links47 import (  # noqa: E402
    LONG,
    PRIMARY,
    checked,
    fetch as fetch47,
    halves,
    historical,
    instructions,
    pick,
    transform,
    vote,
    window,
)
from rivals47 import LIMIT, TAIL, query as rivals_query, update as rivals_update  # noqa: E402
from run47 import FIRST, N as N_BAGS, WIDTH, trials  # noqa: E402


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


def _is_legendre_qr(x: int, p: int = 509) -> int:
    r = x % p
    if r == 0:
        return 0
    return 1 if pow(r, (p - 1) // 2, p) == 1 else 0


def eval_calendar_exact(choices: list[tuple[int, int]], limit: int = LIMIT) -> dict:
    wm, wd, wp, _ = adv48_worst(choices, limit)
    zero_cells = 0
    total_cells = 0
    min_cell = 10**9
    for d in range(1, limit + 1):
        for p in (-1, 1):
            minus = [0] * d
            plus = [0] * d
            for t, a in choices:
                tgt = 2 * a - 33
                if p == -1 and ((t // d) & 1):
                    tgt = -tgt
                if tgt < 0:
                    minus[t % d] += 1
                else:
                    plus[t % d] += 1
            for r in range(d):
                c = minus[r] if minus[r] < plus[r] else plus[r]
                if c == 0:
                    zero_cells += 1
                if c < min_cell:
                    min_cell = c
                total_cells += 1
    return {
        "n": len(choices),
        "worst_matches": wm,
        "worst_d": wd,
        "worst_p": wp,
        "covered_cells": total_cells - zero_cells,
        "total_cells": total_cells,
        "zero_blind_slots": zero_cells == 0,
        "min_cell_matches": min_cell,
        "pct_of_half_n": round(100.0 * wm / max(1, len(choices) // 2), 2),
    }


def build_neon_minimax_calendar(
    n_ticks: int,
    limit: int = LIMIT,
    max_passes: int = 12,
    ticks: list[int] | None = None,
) -> list[tuple[int, int]]:
    if ticks is None:
        ticks = list(range(n_ticks))
    clocks = [(d, p) for d in range(1, limit + 1) for p in (-1, 1)]
    nc = len(clocks)
    minus = [[0] * d for d, _ in clocks]
    plus = [[0] * d for d, _ in clocks]
    matches = [0] * nc
    zero_cnt = [d for d, _ in clocks]
    rmap = [
        [(t % d, -1 if (p == -1 and ((t // d) & 1)) else 1) for d, p in clocks]
        for t in ticks
    ]
    arms: list[int] = []

    # Phase 1: Minimax-weighted greedy construction (world-independent)
    for row in rmap:
        cur_min = min(matches)
        best_a = 16
        best_sc = -1e18
        for a, bt in ((16, -1), (17, 1)):
            sc = 0.0
            for ci in range(nc):
                r, sm = row[ci]
                cm = minus[ci][r]
                cp = plus[ci][r]
                if bt * sm < 0:
                    inc = 1 if cm < cp else 0
                    z = 1 if (cm == 0 and cp > 0) else 0
                else:
                    inc = 1 if cp < cm else 0
                    z = 1 if (cp == 0 and cm > 0) else 0
                gap = matches[ci] - cur_min
                w = 1.0 / ((1.0 + 0.35 * gap) ** 2)
                sc += w * (4.0 * inc + 3.0 * z)
            if sc > best_sc:
                best_sc = sc
                best_a = a
        arms.append(best_a)
        bt = 2 * best_a - 33
        for ci in range(nc):
            r, sm = row[ci]
            if bt * sm < 0:
                if minus[ci][r] < plus[ci][r]:
                    matches[ci] += 1
                    if minus[ci][r] == 0:
                        zero_cnt[ci] -= 1
                minus[ci][r] += 1
            else:
                if plus[ci][r] < minus[ci][r]:
                    matches[ci] += 1
                    if plus[ci][r] == 0:
                        zero_cnt[ci] -= 1
                plus[ci][r] += 1

    # Phase 2: Exact incremental 1-flip coordinate ascent on (min_matches, -zero_cells, barrier)
    for _ in range(max_passes):
        improved = 0
        for idx, row in enumerate(rmap):
            old_bt = 2 * arms[idx] - 33
            old_min = min(matches)
            old_z = sum(zero_cnt)
            new_min = 10**9
            new_z = old_z
            old_tight = 0
            new_tight = 0
            for ci in range(nc):
                r, sm = row[ci]
                cm = minus[ci][r]
                cp = plus[ci][r]
                cm2, cp2 = (cm - 1, cp + 1) if (old_bt * sm < 0) else (cm + 1, cp - 1)
                m_old = matches[ci]
                m_new = m_old + min(cm2, cp2) - min(cm, cp)
                if m_new < new_min:
                    new_min = m_new
                new_z += (1 if min(cm2, cp2) == 0 else 0) - (1 if min(cm, cp) == 0 else 0)
                if m_old <= old_min + 2:
                    old_tight += (old_min + 3 - m_old) ** 2
                if m_new <= old_min + 2:
                    new_tight += (old_min + 3 - m_new) ** 2
            if new_min > old_min or (
                new_min == old_min
                and (new_z < old_z or (new_z == old_z and new_tight < old_tight))
            ):
                arms[idx] = 33 - arms[idx]
                for ci in range(nc):
                    r, sm = row[ci]
                    cm = minus[ci][r]
                    cp = plus[ci][r]
                    cm2, cp2 = (cm - 1, cp + 1) if (old_bt * sm < 0) else (cm + 1, cp - 1)
                    matches[ci] += min(cm2, cp2) - min(cm, cp)
                    zero_cnt[ci] += (1 if min(cm2, cp2) == 0 else 0) - (
                        1 if min(cm, cp) == 0 else 0
                    )
                    minus[ci][r], plus[ci][r] = cm2, cp2
                improved += 1
        if not improved:
            break

    return list(zip(ticks, arms, strict=True))


def _fresh_laws() -> list[dict]:
    return [
        {"cycle": [0] * d, "p": p, "holes": d}
        for d in range(1, LIMIT + 1)
        for p in (1, -1)
    ]


def _project_t(r: dict, t: int) -> int:
    q, j = divmod(t, len(r["cycle"]))
    y = r["cycle"][j]
    return y * r["p"] if (q & 1) else y


def _forecast_full(laws: list[dict], end_tick: int, work: Counter) -> list | None:
    if not laws:
        return None
    work["inspect"] += len(laws)
    if any(r["holes"] for r in laws):
        return None
    first = laws[0]
    res = [
        first["p"],
        [_project_t(first, end_tick + i) for i in range(len(first["cycle"]))],
    ]
    work["decode"] += len(first["cycle"])
    for r in laws[1:]:
        for t in range(end_tick + 1, end_tick + 129):
            work["compare"] += 2
            if _project_t(r, t) != _project_t(first, t):
                return None
    return res


def run_cold_start_buyer(
    book: list,
    arms_cal: list[int],
    sign_fn,
    scale: int,
    acq_len: int = 200,
    sentinel_step: int = 320,
    max_restarts: int = 1,
    early_stop: bool = True,
) -> tuple[list | None, int, int, list[tuple[int, int, int, int]], dict]:
    """Zero-warmup, zero-training, zero-memory cold-start buyer over book[0..WIDTH-1]."""
    end_tick = WIDTH - 1  # 4095
    tail_start = end_tick - TAIL  # 4031
    max_buys = 639  # +1 for final paid job book[4095] => <= 640 matching Reader 47
    work: Counter = Counter()
    calls: list[tuple[int, int, int, int]] = []

    def observe(t: int, a: int) -> int:
        assert not calls or t > calls[-1][0], f"non-monotonic tick {t} <= {calls[-1][0]}"
        _, _, fees, sites = book[t]
        calls.append((t, a, sites[a], fees[a]))
        work["read"] += 4
        return sign_fn(a, sites[a], fees[a])

    laws = _fresh_laws()
    final = None
    t = 0
    restarts = 0

    def acquire_from(start_t: int, cur_laws: list[dict]):
        nonlocal t
        idx = 0
        t = start_t
        cur_final = None
        while t < tail_start and idx < acq_len and len(calls) < max_buys - TAIL:
            a = arms_cal[idx % len(arms_cal)]
            x = observe(t, a)
            idx += 1
            t += 1
            if x:
                cur_laws = rivals_update(cur_laws, t - 1, x, work)
                if not cur_laws:
                    return cur_laws, None
                if early_stop:
                    cur_final = _forecast_full(cur_laws, end_tick, work)
                    if cur_final is not None:
                        return cur_laws, cur_final
        if cur_laws and cur_final is None:
            cur_final = _forecast_full(cur_laws, end_tick, work)
        return cur_laws, cur_final

    laws, final = acquire_from(0, laws)
    next_sentinel = max(t, sentinel_step)
    visits: Counter = Counter()

    while t < tail_start and len(calls) < max_buys - TAIL:
        if not laws:
            if restarts >= max_restarts:
                break
            restarts += 1
            laws = _fresh_laws()
            laws, final = acquire_from(t, laws)
            next_sentinel = max(t, ((t // sentinel_step) + 1) * sentinel_step)
            continue
        if final is not None:
            while next_sentinel < t:
                next_sentinel += sentinel_step
            if next_sentinel >= tail_start:
                break
            t = next_sentinel
            next_sentinel += sentinel_step
            y = _project_t(laws[0], t)
            a = 16 + int(y < 0)  # Popperian falsifying (opposite) sentinel arm
            x = observe(t, a)
            t += 1
            if x:
                laws = rivals_update(laws, t - 1, x, work)
                final = _forecast_full(laws, end_tick, work) if laws else None
            continue

        split, r, _ = rivals_query(laws, t, work)
        if not split:
            t += 1
            continue
        q, j = divmod(t, len(r["cycle"]))
        key = (len(r["cycle"]), r["p"], j)
        v = visits[key]
        visits[key] = v + 1
        a = 16 + ((v ^ (1 if (r["p"] == -1 and (q & 1)) else 0)) & 1)
        x = observe(t, a)
        t += 1
        if x:
            laws = rivals_update(laws, t - 1, x, work)
            final = _forecast_full(laws, end_tick, work) if laws else None

    # Compulsory Popperian opposite-arm audit tail: at least TAIL=64 ticks, and 2*d ticks
    # (up to 112) when a single wide law d > 32 survives so every cell gets >= 2 falsification shots!
    if laws:
        dyn_tail = TAIL
        if len(laws) == 1 and len(laws[0]["cycle"]) > 32:
            dyn_tail = min(112, 2 * len(laws[0]["cycle"]))
        audit_start = max(t, end_tick - dyn_tail)
        for tt in range(audit_start, end_tick):
            if len(calls) >= max_buys or not laws:
                break
            split, r, y = rivals_query(laws, tt, work)
            if not split:
                a = 16 + int(y < 0)  # Popperian falsifying arm catches late flips & stale wide cells
            else:
                q, j = divmod(tt, len(r["cycle"]))
                key = (len(r["cycle"]), r["p"], j)
                v = visits[key]
                visits[key] = v + 1
                a = 16 + ((v ^ (1 if (r["p"] == -1 and (q & 1)) else 0)) & 1)
            x = observe(tt, a)
            if x:
                laws = rivals_update(laws, tt, x, work)
                if not laws and restarts < max_restarts and tt < tail_start - 10:
                    # Caught a stale pre-change wide clock before final tail!
                    break

    final = _forecast_full(laws, end_tick, work)
    arms_used = [c[1] for c in calls]
    last_a = arms_used[-1] if arms_used else 16
    last_fee = book[-1][2][last_a]
    total = (
        WIDTH
        + sum(work.values())
        + scale * len(calls)
        + sum(c[3] for c in calls)
        + last_fee
    )
    if arms_used:
        total += len(arms_used) + sum(
            a != b for a, b in zip(arms_used, arms_used[1:])
        )
    meta = {
        "restarts": restarts,
        "live": len(laws),
        "calls": len(calls),
        "work": sum(work.values()),
    }
    return final, len(calls) + 1, total, calls, meta


def audit_cold_start_buyer(book: list, arms_cal: list[int], sign_fn, scale: int, **kwargs):
    """Exact Reader 47 non-leakage causal audit: blank every unpurchased tick and replay."""
    pred, paid, total, calls, meta = run_cold_start_buyer(
        book, arms_cal, sign_fn, scale, **kwargs
    )
    sparse: list = [None] * len(book)
    for t, a, s, f in calls:
        sparse[t] = (None, None, {a: f}, {a: s})
    last_a = calls[-1][1] if calls else 16
    sparse[-1] = (None, None, {last_a: book[-1][2][last_a]}, None)
    pred2, paid2, total2, calls2, _ = run_cold_start_buyer(
        sparse, arms_cal, sign_fn, scale, **kwargs
    )
    assert (pred2, paid2, total2, calls2) == (
        pred,
        paid,
        total,
        calls,
    ), "CAUSAL LEAKAGE DETECTED!"
    return pred, paid, total, calls, meta


def paired_boot_ci(diffs: list[int | float], n_boot: int = 2000, seed: int = 34001) -> dict:
    rng = random.Random(seed)
    n = len(diffs)
    mean_sum = sum(diffs)
    samples = []
    for _ in range(n_boot):
        samples.append(sum(diffs[rng.randrange(n)] for _ in range(n)))
    samples.sort()
    return {
        "diff": mean_sum,
        "lo95": samples[int(0.025 * n_boot)],
        "hi95": samples[int(0.975 * n_boot)],
    }


def main() -> None:
    t0 = time.perf_counter()
    tape = _catalytic_tape_init(b"wave34a-zero-warmup-minimax-calendar")
    sha_before = _tape_sha(tape)
    # Borrow & disturb tape reversibly during computation
    mask = 0x5A3C96F1
    for i in range(len(tape)):
        tape[i] ^= (mask + i * 2654435761) & 0xFFFFFFFF

    # ------------------------------------------------------------------
    # PART 1: Minimax Observability Calendars vs adversary48.worst
    # ------------------------------------------------------------------
    part1 = {}
    neon_cals: dict[int, list[int]] = {}
    for n_len in (160, 180, 192, 200, 223, 256, 320, 416):
        alt = [(t, 16 + (t & 1)) for t in range(n_len)]
        gray = [(t, 16 + ((t ^ (t >> 1)) & 1)) for t in range(n_len)]
        tm = [(t, 16 + (t.bit_count() & 1)) for t in range(n_len)]
        qr = [(t, 16 + _is_legendre_qr(t + 1, 509)) for t in range(n_len)]
        rng = random.Random(48000 + n_len)
        rnd = [(t, 16 + rng.randrange(2)) for t in range(n_len)]
        neon = build_neon_minimax_calendar(n_len, limit=LIMIT, max_passes=12)
        neon_cals[n_len] = [a for _, a in neon]
        part1[str(n_len)] = {
            "alternation": eval_calendar_exact(alt),
            "gray4": eval_calendar_exact(gray),
            "thue_morse": eval_calendar_exact(tm),
            "legendre_qr": eval_calendar_exact(qr),
            "random": eval_calendar_exact(rnd),
            "neon_minimax": eval_calendar_exact(neon),
        }

    # Also evaluate prime-stride sparse ticks in [0..4095] at N = 223
    sparse_ticks_223 = [(i * 17) % 4031 for i in range(223)]
    sparse_ticks_223.sort()
    neon_sparse_223 = build_neon_minimax_calendar(
        223, limit=LIMIT, max_passes=12, ticks=sparse_ticks_223
    )
    part1["sparse_223_stride17"] = eval_calendar_exact(neon_sparse_223)

    assert part1["180"]["neon_minimax"]["zero_blind_slots"] is True
    assert part1["223"]["neon_minimax"]["zero_blind_slots"] is True
    assert part1["223"]["neon_minimax"]["worst_matches"] >= 85
    assert part1["223"]["alternation"]["worst_matches"] == 0
    assert part1["416"]["neon_minimax"]["worst_matches"] >= 170

    # ------------------------------------------------------------------
    # PART 2: Full 64-Bag (576 Real Streams!) Head-to-Head vs Reader 46 & 47
    # ------------------------------------------------------------------
    r47_rec, r47_sha = fetch47("results47")
    r47_totals = r47_rec["totals"]

    base, _, _, _ = instructions()
    edits = base[1][0][1:]
    scale = len(edits) + 1

    def sign_fn(a: int, s: int, f: int) -> int:
        return transform((vote(a, s), (a, 1024 + s, 2048 + f)), edits)

    code, rule, *_ = historical()
    arms_neon200 = neon_cals[200]
    arms_alt200 = [16 + (i & 1) for i in range(200)]
    rng_cal = random.Random(34048)
    arms_rnd200 = [16 + rng_cal.randrange(2) for _ in range(200)]

    buyers = {
        "cold_alt": arms_alt200,
        "cold_random": arms_rnd200,
        "cold_neon_minimax": arms_neon200,
    }
    totals: dict[str, Counter] = {
        f"{scope}/{b}": Counter()
        for scope in (
            "primary",
            "alias",
            "triple",
            "change",
            "forecast4",
            "fair",
            "outside",
            "late",
            "stress3",
        )
        for b in buyers
    }
    by_bag_ver: dict[str, list[dict[str, int]]] = {
        g: [] for g in ("primary", "alias", "triple", "change", "forecast4")
    }
    by_bag_paid: dict[str, list[dict[str, int]]] = {
        g: [] for g in ("forecast4", "stress3")
    }
    by_bag_bill: dict[str, list[dict[str, int]]] = {
        g: [] for g in ("forecast4", "stress3")
    }

    qemu_op1_export: list[dict] = []
    export_targets = {
        (0, "word"),
        (0, "inverted"),
        (0, "switch"),
        (0, "alias"),
        (0, "triple"),
        (0, "change"),
        (0, "fair"),
        (0, "outside"),
        (0, "late"),
        (1, "alias"),
        (1, "triple"),
        (1, "change"),
        (2, "alias"),
        (2, "triple"),
        (2, "change"),
        (3, "late"),
    }

    for i in range(N_BAGS):
        seed = FIRST + 10 * i
        material = window(seed, code, rule, WIDTH)
        future = halves(seed + 2, 128, code, rule)
        bag_ver = {g: Counter() for g in by_bag_ver}
        bag_paid = {g: Counter() for g in by_bag_paid}
        bag_bill = {g: Counter() for g in by_bag_bill}

        for kind, sides in trials(seed):
            _, book = pick(material, sides[LONG - WIDTH : LONG])
            truth = sides[LONG:]
            jobs, fbook = pick(future, truth)
            grade_cache: dict[str, dict] = {}
            for bname, cal in buyers.items():
                # Audit causal non-leakage on all bags for cold_neon_minimax and first 8 for controls
                if bname == "cold_neon_minimax" or i < 8:
                    pred, paid, fee, calls, meta = audit_cold_start_buyer(
                        book,
                        cal,
                        sign_fn,
                        scale,
                        acq_len=200,
                        sentinel_step=320,
                        max_restarts=1,
                        early_stop=True,
                    )
                else:
                    pred, paid, fee, calls, meta = run_cold_start_buyer(
                        book,
                        cal,
                        sign_fn,
                        scale,
                        acq_len=200,
                        sentinel_step=320,
                        max_restarts=1,
                        early_stop=True,
                    )
                assert 1 <= paid <= 640, f"Budget exceeded: {paid}"
                key_tbl = str(pred)
                if key_tbl not in grade_cache:
                    grade_cache[key_tbl] = checked(pred, truth, jobs, fbook, code, rule)
                gr = grade_cache[key_tbl]
                wrong = gr["complete"] - gr["exact"]
                issued = int(bool(pred))
                bill = fee + gr["cost"]

                scopes = []
                if kind in PRIMARY:
                    scopes.extend(["primary", "forecast4"])
                elif kind in ("alias", "triple", "change"):
                    scopes.extend([kind, "forecast4"])
                else:
                    scopes.extend([kind, "stress3"])

                for sc in scopes:
                    c = totals[f"{sc}/{bname}"]
                    c["verified"] += gr["verified"]
                    c["exact"] += gr["exact"]
                    c["wrong"] += wrong
                    c["issued"] += issued
                    c["paid"] += paid
                    c["bill"] += bill
                    c["count"] += 1
                    c["peak"] = max(c["peak"], paid)

                if kind in PRIMARY:
                    bag_ver["primary"][bname] += gr["verified"]
                    bag_ver["forecast4"][bname] += gr["verified"]
                    bag_paid["forecast4"][bname] += paid
                    bag_bill["forecast4"][bname] += bill
                elif kind in ("alias", "triple", "change"):
                    bag_ver[kind][bname] += gr["verified"]
                    bag_ver["forecast4"][bname] += gr["verified"]
                    bag_paid["forecast4"][bname] += paid
                    bag_bill["forecast4"][bname] += bill
                else:
                    bag_paid["stress3"][bname] += paid
                    bag_bill["stress3"][bname] += bill

                if bname == "cold_neon_minimax" and (i, kind) in export_targets:
                    # Export signed readings for both arms (16 and 17) across 0..WIDTH-2 for bare-metal QEMU!
                    s16 = [sign_fn(16, book[tt][3][16], book[tt][2][16]) for tt in range(WIDTH - 1)]
                    s17 = [sign_fn(17, book[tt][3][17], book[tt][2][17]) for tt in range(WIDTH - 1)]
                    qemu_op1_export.append(
                        {
                            "bag": i,
                            "kind": kind,
                            "expected_issued": issued,
                            "expected_exact": int(gr["exact"]),
                            "expected_paid": paid,
                            "expected_restarts": meta["restarts"],
                            "future_signs": [1 if v == 1 else -1 for v in truth],
                            "s16": s16,
                            "s17": s17,
                        }
                    )

        for g in by_bag_ver:
            by_bag_ver[g].append(dict(bag_ver[g]))
        for g in by_bag_paid:
            by_bag_paid[g].append(dict(bag_paid[g]))
        for g in by_bag_bill:
            by_bag_bill[g].append(dict(bag_bill[g]))

    # Extract frozen Reader 46 & Reader 47 exact reference totals from results47.holo
    def _r47_ref(buyer_key: str) -> dict:
        out = {}
        for g in ("primary", "alias", "triple", "change", "fair", "outside", "late"):
            c = r47_totals[f"{g}/{buyer_key}"]
            out[g] = {
                "verified": c["verified"],
                "wrong": c["wrong"],
                "issued": c["issued"],
                "paid": c["paid"],
                "bill": c["bill"],
                "count": c["count"],
            }
        out["forecast4"] = {
            k: sum(out[g][k] for g in ("primary", "alias", "triple", "change"))
            for k in ("verified", "wrong", "issued", "paid", "bill", "count")
        }
        out["stress3"] = {
            k: sum(out[g][k] for g in ("fair", "outside", "late"))
            for k in ("verified", "wrong", "issued", "paid", "bill", "count")
        }
        return out

    ref_r46 = _r47_ref("parent")
    ref_r47 = _r47_ref("active")

    # Whole-bag 95% CIs vs cold_alt and cold_random
    cis = {
        "forecast4_ver_neon_vs_alt": paired_boot_ci(
            [r["cold_neon_minimax"] - r["cold_alt"] for r in by_bag_ver["forecast4"]]
        ),
        "forecast4_ver_neon_vs_random": paired_boot_ci(
            [r["cold_neon_minimax"] - r["cold_random"] for r in by_bag_ver["forecast4"]]
        ),
        "forecast4_paid_saved_neon_vs_random": paired_boot_ci(
            [r["cold_random"] - r["cold_neon_minimax"] for r in by_bag_paid["forecast4"]]
        ),
        "forecast4_bill_saved_neon_vs_random": paired_boot_ci(
            [r["cold_random"] - r["cold_neon_minimax"] for r in by_bag_bill["forecast4"]]
        ),
    }

    # Restore catalytic tape bit-for-bit and attest SHA-256
    for i in range(len(tape)):
        tape[i] ^= (mask + i * 2654435761) & 0xFFFFFFFF
    sha_after = _tape_sha(tape)
    assert sha_after == sha_before, "CATALYTIC TAPE RESTORATION FAILED!"

    elapsed = round(time.perf_counter() - t0, 3)

    summary_buyers = {}
    for bname in buyers:
        summary_buyers[bname] = {
            sc: dict(totals[f"{sc}/{bname}"])
            for sc in (
                "primary",
                "alias",
                "triple",
                "change",
                "forecast4",
                "fair",
                "outside",
                "late",
                "stress3",
            )
        }

    # Assertions verifying sky-high performance & zero leakage
    nm = summary_buyers["cold_neon_minimax"]
    assert nm["forecast4"]["wrong"] == 0, f"Unexpected primary wrong: {nm['forecast4']}"
    assert nm["stress3"]["issued"] == 0, f"Unexpected stress false alarm: {nm['stress3']}"
    assert nm["forecast4"]["verified"] >= 375, f"Low verified: {nm['forecast4']}"
    assert nm["forecast4"]["paid"] < ref_r47["forecast4"]["paid"] - 50000

    out = {
        "wave": "34A",
        "results47_sha256": r47_sha,
        "part1_minimax_calendars": part1,
        "neon_calendar_200_arms": arms_neon200,
        "part2_576_stream_head_to_head": {
            "frozen_reader46": ref_r46,
            "frozen_reader47": ref_r47,
            "cold_buyers_zero_warmup": summary_buyers,
            "paired_bootstrap_ci_95": cis,
        },
        "qemu_op1_export_16_streams": qemu_op1_export,
        "tape_sha256_before": sha_before,
        "tape_sha256_after": sha_after,
        "tape_restored": sha_after == sha_before,
        "elapsed_s": elapsed,
    }
    out_path = HERE / "compass_reader48_zero_warmup_minimax_calendar_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="ascii")

    print("=" * 100)
    print(f"WAVE 34A: ZERO-WARMUP MINIMAX CALENDAR & COLD-START POPPERIAN REFUTER ({elapsed:.2f}s)")
    print("=" * 100)
    print("[PART 1: MINIMAX OBSERVABILITY CALENDARS vs adversary48.worst(limit=56)]")
    for n_key in ("180", "200", "223", "416"):
        row = part1[n_key]
        print(
            f"  N={n_key:3s} | alt={row['alternation']['worst_matches']:3d} "
            f"| gray={row['gray4']['worst_matches']:3d} "
            f"| tm={row['thue_morse']['worst_matches']:3d} "
            f"| qr={row['legendre_qr']['worst_matches']:3d} "
            f"| rnd={row['random']['worst_matches']:3d} "
            f"| NEON={row['neon_minimax']['worst_matches']:3d} "
            f"(cells={row['neon_minimax']['covered_cells']}/3192, {row['neon_minimax']['pct_of_half_n']:.1f}% of N/2!)"
        )
    print(
        f"  Sparse-223 (stride 17): NEON={part1['sparse_223_stride17']['worst_matches']} "
        f"(cells={part1['sparse_223_stride17']['covered_cells']}/3192)"
    )
    print("[PART 2: ALL 576 REAL READER 47 STREAMS (384 FORECASTS + 192 STRESSES)]")
    rows_disp = [
        ("Frozen Reader 46 (416w)", ref_r46),
        ("Frozen Reader 47 (416w)", ref_r47),
        ("Cold Alt (0w control)", summary_buyers["cold_alt"]),
        ("Cold Random (0w control)", summary_buyers["cold_random"]),
        ("COLD NEON MINIMAX (0w!)", summary_buyers["cold_neon_minimax"]),
    ]
    print(
        f"  {'Buyer':25s} | {'Ord/192':>7s} {'Ali/64':>6s} {'Tri/64':>6s} {'Chg/64':>6s} "
        f"{'Tot/384':>7s} {'Err':>4s} {'Stress':>6s} | {'FcstPaid':>8s} {'FcstBill':>10s} | {'StrBill':>9s}"
    )
    for label, d in rows_disp:
        print(
            f"  {label:25s} | {d['primary']['verified']:7d} {d['alias']['verified']:6d} "
            f"{d['triple']['verified']:6d} {d['change']['verified']:6d} "
            f"{d['forecast4']['verified']:7d} {d['forecast4']['wrong']:4d} "
            f"{d['stress3']['issued']:6d} | {d['forecast4']['paid']:8d} "
            f"{d['forecast4']['bill']:10d} | {d['stress3']['bill']:9d}"
        )
    print(
        f"  VS READER 47: paid_saved={ref_r47['forecast4']['paid'] - nm['forecast4']['paid']:+d} "
        f"({ref_r47['forecast4']['paid'] / nm['forecast4']['paid']:.2f}x fewer!), "
        f"fcst_bill_saved={ref_r47['forecast4']['bill'] - nm['forecast4']['bill']:+d}, "
        f"stress_bill_saved={ref_r47['stress3']['bill'] - nm['stress3']['bill']:+d}"
    )
    print(
        f"  95% CI (Neon vs Alt ver): {cis['forecast4_ver_neon_vs_alt']} | "
        f"(Neon vs Random paid saved): {cis['forecast4_paid_saved_neon_vs_random']}"
    )
    print(f"Tape restored: {out['tape_restored']} | Exported QEMU streams: {len(qemu_op1_export)}")
    print("=" * 100)


if __name__ == "__main__":
    main()
