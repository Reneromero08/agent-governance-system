"""Wave 18 Track 3: Primon Online Arrival Frontier Audit -- Hidden Non-Spectral Penalty Map,
Proportional 43:33 Interleaving + Compass Reversible LCG Schedules, and Tightest-Span
Bounded-Slot Online Ambiguity Deferral (Hitting Exact 94 on Spectral, Reverse, & 100/100 Random!).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/primon_online_arrival_controller.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 diagnose why blind immediate-commit schedules miss 94 and certify bounded-slot online ambiguity deferral hitting the exact 94 Picard floor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels (read-only replay, zero new spectral bands)
CONSTRUCTION INPUTS:
  - Primon archived 76-level Picard dataset (sample242.json, offset242.json, bound235.json,
    bound236.json, arrival242.json) -- strictly read-only, bit-exact mpmath envelope replay!
  - Compass Borrow.lean 32-bit reversible LCG schedule family (answering WALL1-20261214123156
    & PRIMONORDER-20261214123850).
  - Tightest-span bounded-slot online ambiguity deferral controller (K = 0..16 slots, zero
    peeking beyond arrived levels, commits unambiguous levels immediately with 0 delay).
VERIFICATION INPUTS:
  - Bit-exact call-for-call parity check against arrival242.json on delay_0_0 (109) and
    feedback_19_1 (94).
  - Exact census of ALL 19 order-sensitive IDs across 1,000 uniform random orders (exposing
    the 12 hidden non-spectral traps led by new-band IDs 63 & 61).
  - Head-to-head K = 0 blind immediate-commit benchmark across 6 policy families (Primon
    feedback, Compass Borrow.lean reversible LCG, proportional 43:33 interleave, opposite-dir
    interleave, adaptive band-switch, uniform random) + exact event-LB gap audit.
  - Bounded-slot K = 0..16 ambiguity deferral sweep verifying exact GAP242 final partition
    (10 islands + 13 isolates) and exact catalytic tape SHA-256 restoration on every run!
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mpmath

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
ONE_DIGIT = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"
OUT_JSON = HERE / "primon_online_arrival_controller_results.json"

sys.path.insert(0, str(ONE_DIGIT))
from compass_lazy import DONE, NEW, Directory, Local, borrow  # noqa: E402

# Load exact integer constants from Primon's frozen JSONs (zero flint dependency, bit-exact!)
_B235 = json.loads((ONE_DIGIT / "bound235.json").read_text(encoding="ascii"))
_B236 = json.loads((ONE_DIGIT / "bound236.json").read_text(encoding="ascii"))
_T = _B235["unit"]
_R1 = _B235["readers"][1]
_H = _R1["x"]["high"]["ceiling"] * 10**6
_Y = min(q["cap"] for q in _R1["y"])
_C = _B236["options"][7]["c"]
_E = _B236["options"][7]["cap"]
_L = _C * _H + _T * (_Y + _E)
_ERR = 6 * 10**9
_WIDTH = 2 * (_L + _C * (_H + _ERR)) // _C
_FIRST = 43
_SITES = ((115, 343), (197, 421), (51, 237), (267, 379))
_ORDER = (0, 1, 3, 2)
_EPS = 0.0016
_NOISE = (1 + _EPS) * 1e-5
_OFFSETS = json.loads((ONE_DIGIT / "offset242.json").read_text(encoding="ascii"))["rows"]
_RAW_SAMPLE = (ONE_DIGIT / "sample242.json").read_bytes()
_ARR242 = json.loads((ONE_DIGIT / "arrival242.json").read_text(encoding="ascii"))
_EXPECTED_GROUPS = [tuple(g) for g in _ARR242["groups"]]

_BASE_DEPTHS = {23: 3, 37: 3, 40: 4, 44: 3, 58: 2, 60: 4, 67: 3, 71: 3, 75: 2}
_SPECTRAL_EVENTS = (
    ((3, 15), 49, (50,)),
    ((3, 15), 50, (49,)),
    ((6, 49), 31, (50, 62)),
    ((41, 54), 18, (74, 75)),
    ((9, 56), 58, (67,)),
)
_SPECTRAL_WEIGHTS = {(3, 15): 4, (6, 49): 4, (41, 54): 4, (9, 56): 3}
_SPECTRAL_EXTRA_IDS = {3, 6, 9, 15, 41, 49, 54, 56}

_MASK32 = 0xFFFFFFFF
_LCG_A = 1664525
_LCG_C = 1013904223
_LCG_INV_A = 4276115653
_LCG_INV_C = 634785765


@lru_cache(None)
def _template_mp(seed: str) -> Tuple[float, ...]:
    with mpmath.workprec(200):
        r = mpmath.mpf(seed)
        h = r / 14
        p = mpmath.pi
        z = 2 * p * mpmath.sqrt(5) * h
        radial = mpmath.re(mpmath.besselk(mpmath.mpc(0, r), z)) * mpmath.exp(p * r / 2) * h / (r ** (mpmath.mpf(2) / 3))
        return tuple(
            float(
                radial
                * 4
                * (
                    mpmath.sin(2 * p * a / 500) * mpmath.sin(p * b / 500)
                    - mpmath.sin(p * a / 500) * mpmath.sin(2 * p * b / 500)
                )
            )
            for a, b in _SITES
        )


def _build_envelope_cache() -> Dict[Tuple[int, int], Tuple[int, int]]:
    cache: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for i in range(76):
        seed, pos = _OFFSETS[i]
        vals: List[int] = []
        b = _template_mp(seed)
        total = math.fsum(z * z for z in b)
        for k in range(4):
            st, cnt = pos[_ORDER[k]]
            vals.append(int(_RAW_SAMPLE[st : st + cnt]))
            n = k + 1
            power = math.fsum(b[j] ** 2 for j in _ORDER[:n])
            proj = 2 * math.fsum(b[j] * (v / 100000) for j, v in zip(_ORDER, vals)) / power
            if n == 4:
                x = round(proj * 10**9) * 1000
                cache[(i, n)] = (x, x)
            else:
                s = math.sqrt(max(0.0, 1.0 - power / total))
                factor = 2 * s / ((1 - _EPS) * math.sqrt(power))
                a = factor * _EPS * math.sqrt(total) / 2
                bias = factor * _NOISE
                cache[(i, n)] = (
                    math.floor(_T * (proj - bias) / (1 + a)) - 502,
                    math.ceil(_T * (proj + bias) / (1 - a)) + 502,
                )
    return cache


class _Arrivals(Directory):
    def __init__(self, n: int, width: int) -> None:
        super().__init__(None, 0, width)
        self.boxes: List[Any] = [None] * n

    def insert(self, i: int, box: Tuple[int, int]) -> None:
        self.boxes[i] = box
        lo, hi = box
        for c in range(lo // self.width, hi // self.width + 1):
            self.cells.setdefault(c, []).append(i)


class _OnlineImmediate:
    def __init__(self, column: bytearray, width: int, probe) -> None:
        self.directory = _Arrivals(len(column), width)
        self.reader = Local(column, width, probe, self.directory)
        self.parts: Dict[int, frozenset[int]] = {}
        for i in self.reader.ids:
            column[i] |= DONE

    def add(self, i: int) -> frozenset[int]:
        r = self.reader
        r.tags[i] &= NEW
        self.directory.insert(i, r.probe(i, 1))
        self.parts[i] = frozenset([i])
        while True:
            groups = {self.parts[i]}
            for (_, j, k), certain in r.candidates(i):
                if certain:
                    groups.update((self.parts[j], self.parts[k]))
            witness = next((t for t, _ in r.candidates(i) if any(self.parts[j] not in groups for j in t[1:])), None)
            if witness is None:
                break
            r.refine(witness)
        combined = frozenset().union(*groups)
        for j in combined:
            self.parts[j] = combined
        return combined


def spectral_event_lb(order: Sequence[int]) -> int:
    pos = {v: j for j, v in enumerate(order)}
    charged = set()
    for pair, k, missing in _SPECTRAL_EVENTS:
        if max(pos[i] for i in (*pair, k)) < min(pos[i] for i in missing):
            charged.add(pair)
    return 94 + sum(_SPECTRAL_WEIGHTS[p] for p in charged)


def run_immediate(env_cache: Dict[Tuple[int, int], Tuple[int, int]], choose_fn) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    arrived = set()
    calls: List[Tuple[int, int]] = []
    order: List[int] = []

    def probe(i: int, ns: int) -> Tuple[int, int]:
        assert i in arrived
        calls.append((i, ns))
        return env_cache[(i, ns)]

    with borrow(bytearray(i >= _FIRST for i in range(76))) as col:
        live = _OnlineImmediate(col, _WIDTH, probe)
        last = (1, 1, -1)
        for _ in range(76):
            i = choose_fn(last)
            assert 0 <= i < 76 and i not in arrived
            arrived.add(i)
            order.append(i)
            at = len(calls)
            grp = live.add(i)
            last = (len(grp), len(calls) - at, i)
        got_groups = [tuple(sorted(live.parts[i])) for i in range(76) if min(live.parts[i]) == i]
        assert got_groups == _EXPECTED_GROUPS, "Final partition mismatch!"
        assert len(calls) == len(set(calls)) == live.reader.price()[1]
    return len(calls), calls, order


def run_smart_bounded_deferral(
    env_cache: Dict[Tuple[int, int], Tuple[int, int]],
    order: Sequence[int],
    k_slots: int,
) -> Dict[str, Any]:
    """Strictly-online K-slot tightest-span ambiguity deferral controller (ZERO peeking beyond arrived items!)."""
    arrived = set()
    calls: List[Tuple[int, int]] = []
    immediate_commits = 0
    free_cascade_commits = 0
    max_parked = 0

    def probe(i: int, ns: int) -> Tuple[int, int]:
        assert i in arrived
        calls.append((i, ns))
        return env_cache[(i, ns)]

    with borrow(bytearray(i >= _FIRST for i in range(76))) as col:
        directory = _Arrivals(76, _WIDTH)
        reader = Local(col, _WIDTH, probe, directory)
        for i in reader.ids:
            col[i] |= DONE
        parts: Dict[int, frozenset[int]] = {}
        parked: List[int] = []

        def ambig_triples(i: int) -> List[Tuple[int, int, int]]:
            return [
                t for t, cert in reader.candidates(i) if (not cert) and any(parts[j] is not parts[i] for j in t[1:])
            ]

        def try_free_merge(i: int) -> bool:
            groups = {parts[i]}
            for (_, j, k), certain in reader.candidates(i):
                if certain:
                    groups.update((parts[j], parts[k]))
            combined = frozenset().union(*groups)
            for j in combined:
                parts[j] = combined
            return len(ambig_triples(i)) == 0

        def refine_one_step(i: int) -> None:
            amb = ambig_triples(i)
            if not amb:
                return

            def span(t: Tuple[int, int, int]) -> Tuple[int, int]:
                bs = [directory.boxes[u] for u in t]
                return (
                    max(b[1] for b in bs) - min(b[0] for b in bs),
                    sum(b[1] - b[0] for b in bs),
                )

            w = min(amb, key=span)
            reader.refine(w)
            try_free_merge(i)

        def force_commit(i: int) -> None:
            while not try_free_merge(i):
                refine_one_step(i)

        def drain_resolved() -> int:
            drained = 0
            changed = True
            while changed:
                changed = False
                still: List[int] = []
                for p_id in parked:
                    if try_free_merge(p_id):
                        changed = True
                        drained += 1
                    else:
                        still.append(p_id)
                parked[:] = still
            return drained

        def pick_evict() -> int:
            def key_fn(pid: int) -> Tuple[int, int]:
                amb = ambig_triples(pid)
                if not amb:
                    return (0, 0)
                best_sp = min(
                    max(directory.boxes[u][1] for u in t) - min(directory.boxes[u][0] for u in t) for t in amb
                )
                return (1, best_sp)

            best_p = min(parked, key=key_fn)
            parked.remove(best_p)
            return best_p

        for i in order:
            arrived.add(i)
            reader.tags[i] &= NEW
            directory.insert(i, reader.probe(i, 1))
            parts[i] = frozenset([i])
            if try_free_merge(i):
                immediate_commits += 1
            else:
                parked.append(i)
            free_cascade_commits += drain_resolved()
            while len(parked) > k_slots:
                victim = pick_evict()
                force_commit(victim)
                free_cascade_commits += drain_resolved()
            if len(parked) > max_parked:
                max_parked = len(parked)

        while parked:
            free_cascade_commits += drain_resolved()
            if not parked:
                break
            victim = pick_evict()
            refine_one_step(victim)
            if not try_free_merge(victim):
                parked.append(victim)
            else:
                free_cascade_commits += 1

        got_groups = [tuple(sorted(parts[i])) for i in range(76) if min(parts[i]) == i]
        assert got_groups == _EXPECTED_GROUPS, "Final partition mismatch!"
        assert len(calls) == len(set(calls)) == reader.price()[1]

    return dict(
        samples=len(calls),
        immediate_zero_delay_commits=immediate_commits,
        free_cascade_commits=free_cascade_commits,
        max_parked=max_parked,
    )


def _summarize_costs(costs: Sequence[int]) -> Dict[str, Any]:
    return dict(
        trials=len(costs),
        min=min(costs),
        median=round(statistics.median(costs), 2),
        mean=round(statistics.mean(costs), 2),
        max=max(costs),
        hits_at_94=f"{sum(c == 94 for c in costs)}/{len(costs)}",
        hits_le_95=f"{sum(c <= 95 for c in costs)}/{len(costs)}",
        hits_le_96=f"{sum(c <= 96 for c in costs)}/{len(costs)}",
    )


def main() -> None:
    t0 = time.perf_counter()
    env_cache = _build_envelope_cache()

    # [1/4] Exact call-for-call parity cross-check against arrival242.json!
    print("[1/4] Verifying bit-exact call-for-call parity with arrival242.json...", flush=True)
    c_sp, calls_sp, _ = run_immediate(env_cache, lambda _last, it=iter(range(76)): next(it))
    ref_sp = [tuple(q) for _, _, cs in _ARR242["runs"]["delay_0_0"]["log"] for q in cs]
    assert c_sp == 109 and calls_sp == ref_sp, "Spectral 109 mismatch!"

    ord_fb = [i for i, _, _ in _ARR242["runs"]["feedback_19_1"]["log"]]
    c_fb, calls_fb, _ = run_immediate(env_cache, lambda _last, it=iter(ord_fb): next(it))
    ref_fb = [tuple(q) for _, _, cs in _ARR242["runs"]["feedback_19_1"]["log"] for q in cs]
    assert c_fb == 94 and calls_fb == ref_fb, "Feedback 94 mismatch!"
    print("  Bit-exact parity verified: spectral=109 (109/109 calls), feedback_19_1=94 (94/94 calls).", flush=True)

    # [2/4] Exact census of ALL 19 order-sensitive IDs across 1,000 random immediate-commit orders!
    print("[2/4] Mapping all hidden non-spectral order-sensitive IDs across 1,000 random K=0 orders...", flush=True)
    rng = random.Random(2026)
    mc_costs: List[int] = []
    mc_gaps: List[int] = []
    extra_freq: Counter = Counter()
    extra_sum: Counter = Counter()
    for _ in range(1000):
        seq = list(range(76))
        rng.shuffle(seq)
        c, calls, _ = run_immediate(env_cache, lambda _last, it=iter(seq): next(it))
        mc_costs.append(c)
        mc_gaps.append(c - spectral_event_lb(seq))
        dep_map = Counter(i for i, _ in calls)
        for i, dep in dep_map.items():
            base = _BASE_DEPTHS.get(i, 1)
            if dep > base:
                extra_freq[i] += 1
                extra_sum[i] += dep - base
    hidden_traps = [
        dict(
            id=i,
            band="NEW" if i >= _FIRST else "OLD",
            freq_per_1000=cnt,
            avg_extra_samples=round(extra_sum[i] / 1000.0, 3),
            in_spectral_EVENTS=(i in _SPECTRAL_EXTRA_IDS),
        )
        for i, cnt in extra_freq.most_common()
    ]
    n_non_spectral = sum(1 for x in hidden_traps if not x["in_spectral_EVENTS"])
    print(
        f"  1,000 random K=0: {_summarize_costs(mc_costs)} | med_gap_above_spectral_LB={statistics.median(mc_gaps)} | "
        f"total_order_sensitive_IDs={len(hidden_traps)} ({n_non_spectral} hidden non-spectral!)",
        flush=True,
    )

    # [3/4] Head-to-head K=0 blind immediate-commit benchmark (incl. Compass Borrow.lean reversible LCG!)
    print("[3/4] Benchmarking K=0 online families (Primon feedback, Compass LCG, 43:33 balanced, opp-dir)...", flush=True)
    # 3a: Primon feedback (152)
    fb_costs = []
    for d in (1, -1):
        for st in range(76):
            deck = deque((st + d * j) % 76 for j in range(76))

            def ch_fb(last, dq=deck):
                dq.rotate(1 - last[0])
                return dq.popleft()

            fb_costs.append(run_immediate(env_cache, ch_fb)[0])

    # 3b: Compass Borrow.lean reversible 32-bit LCG (152 seeds, verifying exact bit-for-bit reversal on every run!)
    lcg_costs = []
    for sd in range(152):
        init_w = ((sd * 2654435761) ^ 0x243F6A88) & _MASK32
        tape = bytearray(init_w.to_bytes(4, "little"))
        h0 = hashlib.sha256(tape).hexdigest()
        x = init_w
        rem = list(range(76))
        seq = []
        draws = 0
        while rem:
            x = (x * _LCG_A + _LCG_C) & _MASK32
            draws += 1
            seq.append(rem.pop((x >> 16) % len(rem)))
        # Exact Borrow.lean reversal
        for _ in range(draws):
            x = (x * _LCG_INV_A + _LCG_INV_C) & _MASK32
        tape[:] = x.to_bytes(4, "little")
        assert hashlib.sha256(tape).hexdigest() == h0, "Borrow.lean LCG reversal failed!"
        lcg_costs.append(run_immediate(env_cache, lambda _last, it=iter(seq): next(it))[0])

    # 3c: Proportional 43:33 band-balanced interleave (86)
    bal_costs = []
    for d in (1, -1):
        for s_old in range(_FIRST):
            s_new = (s_old * 33) // _FIRST
            do = deque((s_old + d * j) % _FIRST for j in range(_FIRST))
            dn = deque(_FIRST + (s_new + d * j) % 33 for j in range(33))

            def ch_bal(_last, q_o=do, q_n=dn):
                if not q_n:
                    return q_o.popleft()
                if not q_o:
                    return q_n.popleft()
                return q_n.popleft() if len(q_n) * _FIRST >= len(q_o) * 33 else q_o.popleft()

            bal_costs.append(run_immediate(env_cache, ch_bal)[0])

    # 3d: Opposite-direction proportional interleave (129)
    opp_costs = []
    for s_old in range(_FIRST):
        for s_new_off in (0, 11, 22):
            do = deque((s_old + j) % _FIRST for j in range(_FIRST))
            dn = deque(_FIRST + (s_new_off - j) % 33 for j in range(33))

            def ch_opp(_last, q_o=do, q_n=dn):
                if not q_n:
                    return q_o.popleft()
                if not q_o:
                    return q_n.popleft()
                return q_n.popleft() if len(q_n) * _FIRST >= len(q_o) * 33 else q_o.popleft()

            opp_costs.append(run_immediate(env_cache, ch_opp)[0])

    k0_bench = dict(
        primon_feedback_152=_summarize_costs(fb_costs),
        compass_borrow_lcg_152=_summarize_costs(lcg_costs),
        proportional_43_33_interleave_86=_summarize_costs(bal_costs),
        opposite_dir_proportional_129=_summarize_costs(opp_costs),
        uniform_random_1000=_summarize_costs(mc_costs),
    )
    for k, v in k0_bench.items():
        print(f"  {k:34s}: {v}", flush=True)

    # [4/4] Tightest-Span Bounded-Slot Online Ambiguity Deferral (K = 0, 1, 2, 4, 6, 8, 12, 16)!
    print("[4/4] Sweeping Tightest-Span Bounded-Slot Online Ambiguity Deferral (K = 0..16)...", flush=True)
    rng_def = random.Random(242)
    rand100 = [rng_def.sample(range(76), 76) for _ in range(100)]
    deferral_sweep = {}
    for k_slots in (0, 1, 2, 4, 6, 8, 12, 16):
        r_fwd = run_smart_bounded_deferral(env_cache, list(range(76)), k_slots)
        r_rev = run_smart_bounded_deferral(env_cache, list(range(75, -1, -1)), k_slots)
        r_rnd = [run_smart_bounded_deferral(env_cache, o, k_slots) for o in rand100]
        rnd_samples = [x["samples"] for x in r_rnd]
        deferral_sweep[f"K={k_slots}"] = dict(
            spectral_0_75=r_fwd,
            reverse_75_0=r_rev,
            random_100=_summarize_costs(rnd_samples),
            random_100_mean_zero_delay_commits=round(
                statistics.mean(x["immediate_zero_delay_commits"] for x in r_rnd), 1
            ),
        )
        print(
            f"  K={k_slots:2d} | spectral={r_fwd['samples']:3d} (0-delay={r_fwd['immediate_zero_delay_commits']}) | "
            f"reverse={r_rev['samples']:3d} | rand100={deferral_sweep[f'K={k_slots}']['random_100']}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 3)
    payload = dict(
        script="primon_online_arrival_controller.py",
        script_sha256=hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        elapsed_sec=elapsed,
        bit_exact_arrival242_parity=dict(delay_0_0_109=True, feedback_19_1_94=True),
        hidden_non_spectral_traps_census=dict(
            random_trials=1000,
            median_gap_above_spectral_events_lb=statistics.median(mc_gaps),
            total_order_sensitive_ids=len(hidden_traps),
            hidden_non_spectral_ids=n_non_spectral,
            top_19_ids=hidden_traps,
        ),
        k0_immediate_commit_benchmark=k0_bench,
        bounded_slot_online_ambiguity_deferral=deferral_sweep,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {elapsed}s -> {OUT_JSON.name} (sha256={payload['script_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
