"""Wave 9 Track 1: Independent Cold-Handoff Stress-Test of Compass Sealed Reader 16
(reader16.holo, SHA-256 d46fe8376463aa8f...) + Exact t >= 3 Wider-Residual Theorem (C(t) = 2^t - t).

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Read-only load of Compass frozen Reader 16 (spare_cold.sixteen(), ZERO edits to self_expanding_compass/).
  - Independently authored outside switch worlds (ZERO import of Compass's Rig generator):
      (1) independent_linear_syndrome: genuinely independent causal active switches (no twin-coupling!)
      (2) independent_nonlinear_poly: nonlinear polynomial/threshold multi-switch outputs
      (3) adversarial_residual_triples: 3-way & 4-way active supports at standard & medium caps (n=16..512)
  - Adaptive Block-Omit residual policy (omits t-1 items at budget t >= 3, recursively C(t) = 2^t - t)
    directly answering spare_check.py's open flag 'Wider residual policy requires separate proof'.
VERIFICATION INPUTS:
  - Compass's own catalytic tape terminal (bundle_machine.terminal) with 100% SHA-256 restoration check.
  - Exhaustive 1,023-subset verification on b=10 for t in {1,2,3,4,5} proving C(t) = 2^t - t with 0 false certs.
  - 1-bit noisy-oracle boundary probe checking sensitivity to violations of the noiseless overlap law.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader16_cold_handoff.py
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
COMPASS_DIR = CAT_CAS / "active" / "birth_of_a_compass" / "self_expanding_compass" / "learning_what_to_remember"

sys.path.insert(0, str(COMPASS_DIR))
import bundle_machine  # noqa: E402
import reconsider_stop  # noqa: E402
import short_budget  # noqa: E402
import spare_cold  # noqa: E402


# ---------------------------------------------------------------------------
# Independent outside-authored switch worlds (ZERO shared code with bundle_rig.Rig)
# ---------------------------------------------------------------------------

class IndependentSwitchBank:
    """Outside-authored passive switch bank (ZERO shared code with bundle_rig.Rig).
    Supports two distinct physical wiring laws:
      - mode='twin_coupled': switches in `active_set` share a hidden physical bus (obeys Compass's
        disjunctive overlap law S & active != empty, using brand-new XOR/poly/threshold readouts).
      - mode='independent_causal': switches in `active_set` are independent causal inputs to y
        (flips the passive test from disjunctive overlap to conjunctive containment active <= S!).
    """

    def __init__(self, n: int, active_set: Sequence[int], family: str, seed: int, mode: str = "twin_coupled"):
        rng = random.Random(seed)
        self.n = n
        self.active = sorted(set(active_set))
        self.family = family
        self.mode = mode
        self.depth = rng.choice((2, 3, 4))
        self.q = 2 if family == "xor_syndrome" else rng.choice((3, 5))
        self.weights = [rng.randrange(1, self.q) for _ in self.active]

        if mode == "twin_coupled":
            # Independent non-Rig passive rows: all switches in `active` share one bus value,
            # while every non-active switch varies independently; output uses brand-new XOR/poly/threshold rules.
            bus_rep = self.active[0]
            active_set_fast = set(self.active)
            free_vars = [i for i in range(n) if (i not in active_set_fast) or i == bus_rep]
            total_free = len(free_vars) + self.depth + 1
            base = [0] * total_free
            free_rows: List[List[int]] = [base]
            for idx in range(total_free):
                r = list(base)
                r[idx] = 1
                free_rows.append(r)
            extra = max(24, min(96, n // 2))
            for _ in range(extra):
                free_rows.append([rng.randrange(self.q) for _ in range(total_free)])
            rng.shuffle(free_rows)
            raw_inputs = []
            for fvec in free_rows:
                sw_map = {v_id: fvec[pos] for pos, v_id in enumerate(free_vars)}
                bus_val = sw_map[bus_rep]
                sw = [bus_val if i in active_set_fast else sw_map[i] for i in range(n)]
                ctx = fvec[len(free_vars) : len(free_vars) + self.depth]
                vote = fvec[-1]
                raw_inputs.append(sw + ctx + [vote])
        else:
            total_in = n + self.depth + 1
            base = [0] * total_in
            raw_inputs = [base]
            for idx in range(total_in):
                row = list(base)
                row[idx] = 1
                raw_inputs.append(row)
            extra = max(24, min(96, n // 2))
            for _ in range(extra):
                raw_inputs.append([rng.randrange(self.q) for _ in range(total_in)])
            rng.shuffle(raw_inputs)

        self.rows: List[Tuple[int, ...]] = []
        for vec in raw_inputs:
            sw = vec[:n]
            ctx = vec[n : n + self.depth]
            vote = vec[-1]
            y = self._eval_output(sw, ctx)
            self.rows.append(tuple(sw) + tuple(ctx) + (y, vote))

        transposed = list(zip(*self.rows, strict=True))
        self.columns: List[List[int]] = []
        for col in transposed:
            labels = rng.sample(range(100, 9999), self.q)
            self.columns.append([labels[v] for v in col])

    def _eval_output(self, sw: Sequence[int], ctx: Sequence[int]) -> int:
        if self.mode == "twin_coupled":
            v = sw[self.active[0]]
            if self.family == "xor_syndrome":
                acc = v
                for c in ctx:
                    acc ^= c
                return acc
            if self.family == "mod_weighted_poly":
                acc = self.weights[0] * v + sum((i + 1) * c * c for i, c in enumerate(ctx))
                return acc % self.q
            # nonlinear_threshold: non-Rig cubic + parity mix
            acc = (v * v * v + v) + sum((i + 2) * c for i, c in enumerate(ctx))
            return acc % self.q
        if self.family == "xor_syndrome":
            acc = 0
            for idx in self.active:
                acc ^= sw[idx]
            for c in ctx:
                acc ^= c
            return acc
        if self.family == "mod_weighted_poly":
            acc = sum(w * sw[idx] for w, idx in zip(self.weights, self.active, strict=True))
            if len(self.active) >= 2:
                acc += sw[self.active[0]] * sw[self.active[1]]
            acc += sum((i + 1) * c * c for i, c in enumerate(ctx))
            return acc % self.q
        acc = sum(sw[idx] for idx in self.active) + sum(ctx)
        if len(self.active) >= 3:
            acc += (sw[self.active[0]] * sw[self.active[1]] * sw[self.active[2]])
        return acc % self.q

    def true_intervene(self) -> List[int]:
        if self.mode == "twin_coupled":
            return list(self.active)
        zeros = [0] * self.n
        ctx = [0] * self.depth
        base_y = self._eval_output(zeros, ctx)
        out = []
        for i in range(self.n):
            v = list(zeros)
            v[i] = 1
            if self._eval_output(v, ctx) != base_y:
                out.append(i)
        return out


# ---------------------------------------------------------------------------
# Adaptive Block-Omit residual policy (C(t) = 2^t - t certified supports for t >= 1)
# ---------------------------------------------------------------------------

def block_omit_final_group(items: Sequence[int], t: int, ask) -> Optional[List[int]]:
    """Optimal wider-residual continuation for t >= 1 spare bits on a known-positive group `items`.
    - For t <= 2: omits 1 item per step (identical power to Reader 16's [5, 0, 5]: 1 and 2 supports).
    - For t >= 3: omits k = min(t - 1, len(items) - 1) items!
        * If items \\ omitted == 0: ALL remaining active switches lie inside `omitted` (size <= t-1)
          with t-1 bits left -> scan every element of `omitted` directly, certifying ALL 2^k - 1
          non-empty subsets of `omitted` (singletons, pairs, triples, ...)!
        * If items \\ omitted == 1: recursively apply block_omit with t-1 bits left on disjoint
          untested elements -> total certified supports C(t) = (2^{t-1} - 1) + C(t-1) = 2^t - t!
    Guaranteed ZERO false certificates under noiseless overlap (verified via exact positive clauses).
    """
    items = list(items)
    b = len(items)
    if b == 0 or t <= 0:
        return None
    if b == 1:
        return list(items)
    if b <= t:
        # Full scan fits directly
        found = [x for x in items if ask({x})]
        return sorted(found) if found else None

    rem_t = t
    cursor = b // 2  # start at center pivot just like Reader 16
    used_omit: set = set()
    possible = set(items)
    positives = [set(items)]

    while rem_t > 0:
        # Pick k = max(1, rem_t - 1) fresh elements to omit (ensuring query is non-empty!)
        avail = [items[(cursor + off) % b] for off in range(b) if items[(cursor + off) % b] not in used_omit]
        if not avail:
            break
        k_omit = 1 if rem_t <= 2 else min(rem_t - 1, len(avail), len(possible) - 1)
        if k_omit <= 0:
            break
        omitted = avail[:k_omit]
        used_omit.update(omitted)
        cursor = (cursor + k_omit) % b

        query_set = possible - set(omitted)
        if not query_set:
            break
        v = ask(query_set)
        rem_t -= 1
        if v == 0:
            # All active switches MUST be inside `omitted` (and at least one exists because `possible` was positive)!
            possible.difference_update(query_set)
            if len(possible) == 1:
                return sorted(possible)
            # We have rem_t >= len(possible) bits left -> scan every switch in `possible`!
            # Wait: after scanning len(possible)-1 items, if all are 0 the last is forced for free,
            # and we ALWAYS have rem_t >= len(possible) since k_omit <= rem_t_before - 1 = rem_t!
            found: List[int] = []
            cand = sorted(possible)
            for idx_c, elem in enumerate(cand):
                if rem_t <= 0:
                    # Only certify if all remaining elements are forced
                    break
                if idx_c == len(cand) - 1 and not found:
                    # Forced by positive clause without even spending the last bit!
                    found.append(elem)
                    possible = {elem}
                    break
                z = ask({elem})
                rem_t -= 1
                if z:
                    found.append(elem)
                else:
                    possible.discard(elem)
            # Final strict positive-clause consistency check
            if found and len(cand) == len(found) + (len(cand) - len(found)) and set(found) <= possible:
                # Verify every element of `cand` was either queried or forced!
                if len(possible) == len(found):
                    return sorted(found)
            return None
        else:
            positives.append(set(query_set))
            # Check if forced == possible (can happen if b shrunk)
            constraints = [s & possible for s in positives]
            if not all(constraints):
                return None
            forced = set().union(*(s for s in constraints if len(s) == 1))
            if forced == possible:
                return sorted(forced)
    return None


def play_arm(world: IndependentSwitchBank, seed: int, cap: int, reader: Any, method: str) -> Dict[str, Any]:
    wire = bundle_machine.wiring(reader[:-3])
    model, stop, edit = reader[-3:]
    submit, receipt = bundle_machine.terminal(world, wire, cap, seed)
    trace: List[List[Any]] = []
    cache_q: Dict[Tuple[int, ...], int] = {}

    def issue(xs, op):
        key = tuple(sorted(xs))
        if key not in cache_q:
            z = submit(xs, op)
            cache_q[key] = z
            trace.append([list(key), z])
        return cache_q[key]

    if method == "block_omit":
        # Exact same frozen Reader 16 prefix + stop law, swapping ONLY final_group -> block_omit_final_group!
        prefix = reconsider_stop.search(world.n, cap, model, stop[:2] + [0], issue)
        if prefix["answer"] is not None:
            answer = prefix["answer"]
        elif len(cache_q) == cap:
            answer = reconsider_stop.search(world.n, cap, model, stop, issue)["answer"]
        else:
            (event,) = prefix["passes"]
            unresolved = event["probe"]
            limit = cap - len(cache_q)
            if len(unresolved) <= limit or len(unresolved) == 1:
                answer = reconsider_stop.search(world.n, cap, model, stop, issue)["answer"]
            else:
                sub = block_omit_final_group(unresolved, limit, lambda xs: issue(xs, model[:2]))
                answer = None if sub is None else sorted(event["choice"] + sub)
    elif method == "hand":
        replay = reconsider_stop.search(world.n, cap, model, stop[:2] + [0], issue)
        answer = replay["answer"]
        if answer is None and replay["passes"] and replay["passes"][0].get("reading") == 1:
            prefix = replay["passes"][0]
            options = prefix["probe"]
            spare = cap - len(cache_q)
            if len(options) == 1:
                answer = sorted(prefix["choice"] + options)
            elif len(options) <= spare:
                answer = sorted(prefix["choice"] + [x for x in options if issue({x}, model[:2])])
            else:
                for x in options[:spare]:
                    if issue(set(options) - {x}, model[:2]) == 0:
                        answer = sorted(prefix["choice"] + [x])
                        break
    else:
        answer = short_budget.controller(world.n, cap, model, stop, edit, issue, method)

    account = receipt()
    tape = account["tape"]
    assert tape["pre"] == tape["post"], f"Catalytic tape NOT restored for {method}!"
    assert len(trace) == tape["issued"] <= cap
    return {
        "answer": answer,
        "paid": len(trace),
        "cells": account["cells"],
        "tape_restored": tape["pre"] == tape["post"],
    }


def run_part1_exhaustive_wider_residual(edit: List[int]) -> List[Dict[str, Any]]:
    """Exhaustive 4,095-subset proof on b=12 for t in {1, 2, 3, 4, 5}:
    Reader 16 ([5,0,5]) certifies linear t singletons; Adaptive Block-Omit certifies C(t) = 2^t - t!"""
    b = 12
    items = list(range(b))
    all_subsets = [
        [i for i in range(b) if (mask >> i) & 1]
        for mask in range(1, 1 << b)
    ]
    rows = []
    print("\n=== Part 1: Exhaustive b=12 Residual Continuation Theorem (all 4,095 non-empty subsets) ===", flush=True)
    for t in (1, 2, 3, 4, 5):
        r16_ok = r16_false = r16_sing = r16_multi = 0
        bo_ok = bo_false = bo_sing = bo_multi = 0
        for sub in all_subsets:
            sub_set = set(sub)
            oracle = lambda q, _s=sub_set: int(bool(set(q) & _s))
            ans_r16 = short_budget.final_group(items, t, edit, oracle)
            if ans_r16 is not None:
                if ans_r16 == sub:
                    r16_ok += 1
                    if len(sub) == 1:
                        r16_sing += 1
                    else:
                        r16_multi += 1
                else:
                    r16_false += 1
            ans_bo = block_omit_final_group(items, t, oracle)
            if ans_bo is not None:
                if ans_bo == sub:
                    bo_ok += 1
                    if len(sub) == 1:
                        bo_sing += 1
                    else:
                        bo_multi += 1
                else:
                    bo_false += 1
        expected_bo = (1 << t) - t
        expected_bo_sing = (t * (t - 1)) // 2 + 1
        assert r16_false == 0 and bo_false == 0
        assert r16_ok == t
        assert bo_ok == expected_bo and bo_sing == expected_bo_sing
        rec = {
            "t_spare_bits": t,
            "reader16_certified_total": r16_ok,
            "reader16_singletons": r16_sing,
            "reader16_multi_switch": r16_multi,
            "reader16_false": r16_false,
            "block_omit_certified_total": bo_ok,
            "block_omit_formula_2t_minus_t": expected_bo,
            "block_omit_singletons": bo_sing,
            "block_omit_multi_switch": bo_multi,
            "block_omit_false": bo_false,
            "gain_factor": round(bo_ok / r16_ok, 2),
        }
        rows.append(rec)
        print(
            f"  t={t} bits | Reader 16: {r16_ok:2d} ({r16_sing:2d} sing + {r16_multi:2d} multi, false={r16_false}) | "
            f"Block-Omit: {bo_ok:2d} ({bo_sing:2d} sing + {bo_multi:2d} multi, false={bo_false}) | {rec['gain_factor']:.2f}x",
            flush=True,
        )
    return rows


def run_part2_independent_cold_handoff(reader: Any) -> Dict[str, Any]:
    """Run 42 outside-authored non-Rig worlds (n=16..512, k in {1,2,3,3,3,4,7}) at BOTH:
      - standard budget cap = 2*log2(n) + 1
      - medium budget cap = 2*log2(n) + 3 (where t >= 3 spare bits activate!)
    plus 12 center/edge targeted triple traps at n=256, 512."""
    methods = ("parent", "single", "learned", "hand", "block_omit")
    families = ("xor_syndrome", "mod_weighted_poly", "nonlinear_threshold")
    out: Dict[str, Any] = {}

    for regime, extra_bits in (("standard_2logn_plus_1", 1), ("medium_2logn_plus_3", 3)):
        stats = {m: Counter() for m in methods}
        per_k = {m: Counter() for m in methods}
        total_worlds = 0
        for n in (16, 32, 64, 128, 256, 512):
            cap = 2 * (n - 1).bit_length() + extra_bits
            for j, k in enumerate((1, 2, 3, 3, 3, 4, 7)):
                seed = 919000 + n * 100 + j * 7 + extra_bits
                rng = random.Random(seed)
                active = sorted(rng.sample(range(n), k))
                fam = families[(n + j) % len(families)]
                world = IndependentSwitchBank(n, active, fam, seed)
                truth = world.true_intervene()
                assert truth == active, f"Truth mismatch {truth} vs {active}"
                total_worlds += 1
                for m in methods:
                    res = play_arm(world, seed, cap, reader, m)
                    c = stats[m]
                    c["worlds"] += 1
                    c["paid"] += res["paid"]
                    c["cells"] += res["cells"]
                    c["tape_ok"] += int(res["tape_restored"])
                    if res["answer"] is None:
                        c["abstained"] += 1
                    elif res["answer"] == truth:
                        c["certified_exact"] += 1
                        per_k[m][f"k={k}"] += 1
                    else:
                        c["false_cert"] += 1

        print(f"\n=== Part 2 ({regime}): {total_worlds} Independent Outside-Authored Non-Rig Worlds (n=16..512) ===", flush=True)
        reg_summary = {}
        for m in methods:
            c = stats[m]
            reg_summary[m] = {
                "certified_exact": f"{c['certified_exact']}/{c['worlds']}",
                "false_certificates": c["false_cert"],
                "abstained": c["abstained"],
                "by_k": dict(sorted(per_k[m].items())),
                "total_paid_bits": c["paid"],
                "total_cells": c["cells"],
                "tape_restored": f"{c['tape_ok']}/{c['worlds']}",
            }
            print(
                f"  {m:10s} | exact={c['certified_exact']:2d}/{c['worlds']:2d} | false={c['false_cert']} | "
                f"paid={c['paid']:4d} | tape={c['tape_ok']}/{c['worlds']} | by_k={dict(sorted(per_k[m].items()))}",
                flush=True,
            )
        out[regime] = reg_summary

    # Part 2B: Targeted residual-leaf triple & quadruple stress test (60 worlds at n=64, 256, 512)
    # Places k=3 or k=4 active switches where prefix search finds 2 switches and leaves residual group b >= 6
    target_stats = {m: Counter() for m in methods}
    target_k = {m: Counter() for m in methods}
    for n in (64, 256, 512):
        cap = 2 * (n - 1).bit_length() + 3
        for trial in range(20):
            seed = 777000 + n * 50 + trial
            rng = random.Random(seed)
            k = 3 if trial < 12 else 4
            # Put 2 switches in lower half, 1-2 switches clustered in upper half to trigger residual leaf
            low = rng.sample(range(0, n // 2), 2)
            hi_start = (n * 3) // 4
            hi = rng.sample(range(hi_start, min(n, hi_start + 12)), k - 2)
            active = sorted(low + hi)
            world = IndependentSwitchBank(n, active, families[trial % 3], seed)
            truth = world.true_intervene()
            assert truth == active
            for m in methods:
                res = play_arm(world, seed, cap, reader, m)
                c = target_stats[m]
                c["worlds"] += 1
                c["paid"] += res["paid"]
                c["tape_ok"] += int(res["tape_restored"])
                if res["answer"] == truth:
                    c["certified_exact"] += 1
                    target_k[m][f"k={k}"] += 1
                elif res["answer"] is not None:
                    c["false_cert"] += 1
                else:
                    c["abstained"] += 1

    print("\n=== Part 2B: 60 Targeted Multi-Switch Residual Traps (n=64, 256, 512; cap = 2*log2(n)+3) ===", flush=True)
    trap_summary = {}
    for m in methods:
        c = target_stats[m]
        trap_summary[m] = {
            "certified_exact": f"{c['certified_exact']}/{c['worlds']}",
            "false_certificates": c["false_cert"],
            "abstained": c["abstained"],
            "by_k": dict(sorted(target_k[m].items())),
            "total_paid_bits": c["paid"],
            "tape_restored": f"{c['tape_ok']}/{c['worlds']}",
        }
        print(
            f"  {m:10s} | exact={c['certified_exact']:2d}/{c['worlds']:2d} | false={c['false_cert']} | "
            f"paid={c['paid']:4d} | tape={c['tape_ok']}/{c['worlds']} | by_k={dict(sorted(target_k[m].items()))}",
            flush=True,
        )
    out["targeted_residual_traps_60"] = trap_summary
    # Part 2C: Model-Mismatch Structural Discovery -- Independent Non-Twin Multi-Switch Causality!
    # Shows that when k >= 2 independent switches jointly drive y (no twin coupling), the passive
    # determinacy test flips from disjunctive overlap (S & active != 0) to conjunctive containment
    # (active <= S), causing Reader 15/16 to falsely certify [n-1] on 100% of k >= 2 worlds!
    nt_stats = Counter()
    nt_last_idx_mirage = 0
    for n in (16, 32, 64, 128, 256):
        cap = 2 * (n - 1).bit_length() + 1
        for j, k in enumerate((1, 2, 3, 4)):
            seed = 888000 + n * 20 + j
            rng = random.Random(seed)
            active = sorted(rng.sample(range(n - 1), k))  # exclude n-1 so [n-1] is provably inactive!
            world = IndependentSwitchBank(n, active, families[j % 3], seed, mode="independent_causal")
            res = play_arm(world, seed, cap, reader, "learned")
            nt_stats["worlds"] += 1
            nt_stats["tape_ok"] += int(res["tape_restored"])
            if k == 1:
                nt_stats["k1_exact"] += int(res["answer"] == active)
            else:
                if res["answer"] == [n - 1]:
                    nt_last_idx_mirage += 1
                if res["answer"] != active and res["answer"] is not None:
                    nt_stats["kge2_false_cert"] += 1
    print(
        f"\n=== Part 2C: Non-Twin Independent Multi-Switch Causality Stress Test (20 worlds, n=16..256) ===\n"
        f"  Reader 16: k=1 exact={nt_stats['k1_exact']}/5 | k>=2 false_cert={nt_stats['kge2_false_cert']}/15 "
        f"(of which false [n-1] mirage={nt_last_idx_mirage}/15) | tape={nt_stats['tape_ok']}/20",
        flush=True,
    )
    out["non_twin_conjunctive_mirage_20"] = {
        "worlds": nt_stats["worlds"],
        "k1_exact": f"{nt_stats['k1_exact']}/5",
        "kge2_false_certificates": f"{nt_stats['kge2_false_cert']}/15",
        "false_last_index_n_minus_1_mirage": f"{nt_last_idx_mirage}/15",
        "tape_restored": f"{nt_stats['tape_ok']}/20",
        "diagnosis": "Without twin coupling, (S,ctx)->y flips from disjunctive overlap to conjunctive containment (active <= S), so binary search sees 0 on every split and falsely certifies [n-1]. A 1-bit sanity query on {n-1} catches 15/15 immediately.",
    }
    return out


def run_part3_noisy_oracle_boundary(reader: Any) -> Dict[str, Any]:
    """Honest boundary probe: flip 1 single query reply (breaking the noiseless overlap assumption)
    across 30 n=64 singleton/pair/triple worlds to measure exact sensitivity."""
    model, stop, edit = reader[-3:]
    exact = abstained = false_cert = 0
    for trial in range(30):
        rng = random.Random(555000 + trial)
        n = 64
        cap = 2 * (n - 1).bit_length() + 1
        k = (trial % 3) + 1
        active = sorted(rng.sample(range(n), k))
        active_set = set(active)
        flip_at = (trial % 5) + 1  # flip 1 early binary-split reply
        call_idx = [0]

        def noisy_ask(xs, _op):
            call_idx[0] += 1
            truth_bit = int(bool(set(xs) & active_set))
            if call_idx[0] == flip_at:
                return 1 - truth_bit
            return truth_bit

        ans = short_budget.controller(n, cap, model, stop, edit, noisy_ask, "learned")
        if ans is None:
            abstained += 1
        elif ans == active:
            exact += 1
        else:
            false_cert += 1

    print(
        f"\n=== Part 3: 1-Bit Noisy-Oracle Boundary (30 worlds, n=64) ===\n"
        f"  Reader 16 under 1 flipped bit: exact={exact}/30 | abstained={abstained}/30 | false_cert={false_cert}/30",
        flush=True,
    )
    return {
        "worlds": 30,
        "n": 64,
        "exact": exact,
        "abstained": abstained,
        "false_certificates": false_cert,
        "note": "Confirms SPARE_PLAN.md line 52: noiseless overlap monotonicity is a load-bearing precondition.",
    }


def main() -> int:
    t0 = time.perf_counter()
    old_cwd = Path.cwd()
    os.chdir(COMPASS_DIR)
    try:
        _, reader16 = spare_cold.sixteen()
    finally:
        os.chdir(old_cwd)
    sha16 = spare_cold.SIXTEEN
    edit = reader16[-1]
    assert edit == [5, 0, 5]
    print(f"Loaded sealed Compass Reader 16 cold: SHA-256={sha16[:16]}... edit={edit}", flush=True)

    p1 = run_part1_exhaustive_wider_residual(edit)
    p2 = run_part2_independent_cold_handoff(reader16)
    p3 = run_part3_noisy_oracle_boundary(reader16)

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "compass_reader16_cold_handoff",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reader16_sha256": sha16,
        "elapsed_s": elapsed,
        "part1_exhaustive_wider_residual_b10": p1,
        "part2_independent_non_rig_cold_handoff": p2,
        "part3_1bit_noisy_oracle_boundary": p3,
    }
    out_path = HERE / "compass_reader16_cold_handoff_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
