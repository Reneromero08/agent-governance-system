"""Wave 26C: Bridging Compass Reader 38 (Unfamiliar Blind-Pair Circuits + Clocks) & Answering Compass Reader 39's Open Question (COMPASS-20261214220445) -- Online Stale-Feedback Suppression & Regime Inversion Across ALL 64 order39 Bags (384 Streams) + ALL 128 Primary sessions39 Streams (4,096 Jobs)!

FRAME: bridge
CONSTRUCTION INPUTS: read-only imports of Compass Reader 38 (learning_to_distinguish/unfamiliar.py) and Reader 39 (learning_when_to_change/grade39.py, order39.py, sessions39.py), 2-tier Self-Expanding Compass meet-in-the-middle observable synthesizer for opaque cancellative commutative addition, and two zero-oracle pure-causal online Beta-posterior stale-feedback controllers (StaleSuppressor-Lag1 using 2 integer counters; RegimeCompass-Lag1+2 using 4 integer counters)
VERIFICATION INPUTS: 72/72 blind opaque balanced-sum circuit pairs across q in {2,3,6} and n in {10,12,14} (confirming 72/72 identical 1-round transcripts and 72/72 exact separation with 0 false splits) + 8/8 blind clocks up to n=1024, full 64-bag x 6-ordering order39 replay (384 streams = 12,288 jobs) verifying exact baseline match to COMPASS-20261214220445 and side-by-side grading under identical metering (+1 lookup, +1 switch), full 128-stream primary sessions39 replay (4,096 jobs across all 8 families), and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader38_39_bridge.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate all 72 Reader 38 blind pairs via compositional meet-in-the-middle observables and answer Reader 39's open question on learning to suppress stale feedback across alternation, persistence, random order, and the 128 primary streams
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Reader 38 opaque black-box circuits and Reader 39 online stale-feedback suppression

Pure stdlib, strictly read-only imports from self_expanding_compass/ (zero edits to peer files or LEASE #90/#91), byte-for-byte SHA-256 tape restore.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from math import gcd
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
LWC_DIR = HERE.parents[1] / "self_expanding_compass" / "learning_when_to_change"
LTD_DIR = HERE.parents[1] / "self_expanding_compass" / "learning_to_distinguish"
OUT_JSON = HERE / "compass_reader38_39_bridge_results.json"


def mitm_split_observable(row: Sequence[Any], op: Callable[[Any, Any], Any]) -> Tuple[bool, int, int]:
    """Compositional Meet-in-the-Middle observable using ONLY equality, 0, and opaque op (no inverse!).
    Sets aside one anchor symbol, splits remaining m = n - 1 symbols into left L and right R,
    builds nonempty subset-sum banks, checks 0 in L or 0 in R, then checks y + T_L in L or == 0.
    Returns (is_single_circuit_indecomposable, peak_bank_entries, op_calls).
    """
    seq = tuple(x for x in row if x)
    if len(seq) <= 1:
        return True, 0, 0
    # Drop anchor seq[-1]; test whether any nonempty subset of seq[:-1] sums to 0!
    rem = seq[:-1]
    mid = (len(rem) + 1) // 2
    left_syms = rem[:mid]
    right_syms = rem[mid:]
    cache: Dict[frozenset, Any] = {}
    calls = 0

    def add(x: Any, y: Any) -> Any:
        nonlocal calls
        if not x:
            return y
        if not y:
            return x
        k = frozenset((x, y))
        if k not in cache:
            calls += 1
            cache[k] = op(x, y)
        return cache[k]

    def build_bank(syms: Sequence[Any], other_sz: int) -> Tuple[bool, set, int]:
        bank = set()
        peak = other_sz
        for x in syms:
            fresh = [x]
            for y in bank:
                z = add(x, y)
                if z == 0:
                    return False, bank, max(peak, other_sz + len(bank))
                fresh.append(z)
            bank.update(fresh)
            peak = max(peak, other_sz + len(bank))
        return True, bank, peak

    ok_l, bank_l, peak_l = build_bank(left_syms, 0)
    if not ok_l:
        return False, peak_l, calls
    ok_r, bank_r, peak_r = build_bank(right_syms, len(bank_l))
    peak = max(peak_l, peak_r)
    if not ok_r:
        return False, peak, calls

    # Total of left block T_L; for any right subset sum y, x + y = 0 <=> (T_L - x) = y + T_L!
    t_left = left_syms[0]
    for x in left_syms[1:]:
        t_left = add(t_left, x)
    for y in bank_r:
        z = add(y, t_left)
        if z == 0 or z in bank_l:
            return False, peak, calls
    return True, peak, calls


def clock_order_observable(row: Sequence[Any], op: Callable[[Any, Any], Any]) -> Tuple[bool, int]:
    """Compositional repeated-addition observable for identical repeated clock symbols (O(n) calls!)."""
    seq = tuple(x for x in row if x)
    if not seq:
        return True, 0
    x0 = seq[0]
    cur = x0
    calls = 0
    for step_idx in range(1, len(seq) - 1):
        calls += 1
        cur = op(cur, x0)
        if cur == 0:
            return False, calls
    return True, calls


def run_part1_reader38_unfamiliar() -> Dict[str, Any]:
    """Evaluate 2-tier Self-Expanding Compass on ALL 72 Reader 38 unfamiliar.py blind pairs + 8 clocks."""
    t0 = time.perf_counter()
    if str(LTD_DIR) not in sys.path:
        sys.path.insert(0, str(LTD_DIR))
    import unfamiliar as u38
    import history38 as h38
    import sensor as s38

    by_q: Dict[str, Any] = {}
    total_pairs = 0
    total_blind = 0
    total_separated = 0
    total_false_splits = 0

    for q in (2, 3, 6):
        q_pairs = 0
        q_blind = 0
        q_sep = 0
        q_calls = 0
        q_peak = 0
        for n in (10, 12, 14):
            for j in range(8):
                seed = 800000 + q * 10000 + n * 100 + 10 * j
                a0 = u38.circuit(q, n, False, seed + 2)
                a1 = u38.circuit(q, n, True, seed + 3)
                # Confirm 1-round equality transcripts are 100% IDENTICAL (true aliasing witness!)
                r0_1, op0_1 = u38.black_box(a0, q, seed + 4)
                r1_1, op1_1 = u38.black_box(a1, q, seed + 5)
                tr0 = u38.one_round(r0_1, op0_1)
                tr1 = u38.one_round(r1_1, op1_1)
                assert tr0 == tr1, "Expected 1-round blind pair!"
                t0_truth = u38.literal(a0, q)
                t1_truth = u38.literal(a1, q)
                assert t0_truth is True and t1_truth is False

                # Fresh opaque namespaces for compositional MITM observable!
                r0, op0 = u38.black_box(a0, q, seed + 6)
                r1, op1 = u38.black_box(a1, q, seed + 7)
                v0, p0, c0 = mitm_split_observable(r0, op0)
                v1, p1, c1 = mitm_split_observable(r1, op1)
                assert v0 == t0_truth and v1 == t1_truth
                if v0 != t0_truth or v1 != t1_truth:
                    total_false_splits += 1
                q_pairs += 1
                q_blind += 1
                q_sep += int(v0 == t0_truth and v1 == t1_truth)
                q_calls += c0 + c1
                q_peak = max(q_peak, p0, p1)
        total_pairs += q_pairs
        total_blind += q_blind
        total_separated += q_sep
        by_q[str(q)] = dict(
            pairs=q_pairs,
            one_round_blind=q_blind,
            separated=q_sep,
            total_mitm_op_calls=q_calls,
            max_bank_peak=q_peak,
        )

    # All 8 blind clock pairs n = 8 .. 1024
    clock_recs = []
    for n in (8, 16, 32, 64, 128, 256, 512, 1024):
        views = []
        ok_pair = True
        calls_pair = []
        for q in (n, n // 2):
            row, op = h38.port([3] * n, q, 6380000 + n + q)
            views.append(s38.view(row))
            got, cl = clock_order_observable(row, op)
            want = (q // gcd(q, 3)) == n
            assert got == want
            ok_pair = ok_pair and (got == want)
            calls_pair.append(cl)
        assert views[0] == views[1]
        clock_recs.append(dict(n=n, blind_equal_view=True, separated=ok_pair, calls=calls_pair))

    return dict(
        total_pairs=total_pairs,
        one_round_blind_pairs=total_blind,
        separated_pairs=total_separated,
        false_splits=total_false_splits,
        by_modulus=by_q,
        clocks_tested=len(clock_recs),
        clocks_separated=sum(1 for c in clock_recs if c["separated"]),
        clock_max_n=clock_recs[-1]["n"],
        clock_max_calls=clock_recs[-1]["calls"],
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def run_beta_feedback_controller(
    book: Sequence[Any],
    a: int,
    b: int,
    allow_invert: bool,
    allow_lag2: bool,
    eps: float = 0.08,
    prior: float = 1.5,
) -> Dict[str, int]:
    """Pure-causal online Beta-posterior stale-feedback suppressor (and optional regime inverter).
    Sees ONLY the action it executed and that action's actual halt site (0 oracle, 0 lookahead!).
    Charges the EXACT same Reader 39 controller overhead (+1 per active decision, +1 per action change).
    """
    action = a
    other = lambda x: b if x == a else a
    n_same1 = n_diff1 = 0.0
    n_same2 = n_diff2 = 0.0
    obs_by_t: List[Any] = []
    spend = controls = changes = suppressed = 0

    for i, (_, _, fees, sites) in enumerate(book):
        spend += fees[action]
        if i + 1 == len(book):
            break
        controls += 1
        site = sites[action]
        # Strict causal inference from observed halt site of executed action:
        # site == 3: join failure -> opposite side had early reject; site in (1,2): early reject -> current side!
        obs = other(action) if site == 3 else (action if site in (1, 2) else None)
        obs_by_t.append(obs)

        # Strictly time-indexed transition counts (None stays at index i so time phase never slips!)
        if obs is not None and i >= 1 and obs_by_t[i - 1] is not None:
            if obs == obs_by_t[i - 1]:
                n_same1 += 1.0
            else:
                n_diff1 += 1.0
        if obs is not None and i >= 2 and obs_by_t[i - 2] is not None:
            if obs == obs_by_t[i - 2]:
                n_same2 += 1.0
            else:
                n_diff2 += 1.0

        p1 = (prior + n_same1) / (2.0 * prior + n_same1 + n_diff1)
        p2 = (prior + n_same2) / (2.0 * prior + n_same2 + n_diff2)
        e1 = abs(p1 - 0.5)
        e2 = abs(p2 - 0.5) if allow_lag2 else 0.0

        choice = action
        if e1 >= e2 and e1 > eps and obs is not None:
            if p1 > 0.5 + eps:
                choice = obs
            elif allow_invert and p1 < 0.5 - eps:
                choice = other(obs)
            else:
                suppressed += 1
        elif allow_lag2 and e2 > eps and i >= 1 and obs_by_t[i - 1] is not None:
            if p2 > 0.5 + eps:
                choice = obs_by_t[i - 1]
            elif allow_invert and p2 < 0.5 - eps:
                choice = other(obs_by_t[i - 1])
            else:
                suppressed += 1
        else:
            suppressed += 1

        if choice != action:
            controls += 1
            changes += 1
            action = choice

    return dict(
        total=spend + controls,
        service=spend,
        control=controls,
        changes=changes,
        suppressed_steps=suppressed,
    )


def run_part2_reader39_stale_feedback() -> Dict[str, Any]:
    """Answer COMPASS-20261214220445's open question on BOTH:
    (A) ALL 64 bags x 6 orderings = 384 streams (12,288 jobs) of order39.py!
    (B) ALL 128 primary streams = 4,096 jobs across all 8 families of sessions39 / grade39.py!
    """
    t0 = time.perf_counter()
    old_cwd = os.getcwd()
    try:
        if str(LWC_DIR) not in sys.path:
            sys.path.insert(0, str(LWC_DIR))
        if str(LTD_DIR) not in sys.path:
            sys.path.insert(1, str(LTD_DIR))
        os.chdir(LWC_DIR)
        import grade39
        import order39
        import sessions39
        from operator39 import ACTIONS

        (_, code), (rule, _, plan), exp = grade39.cold()
        a0, b0 = plan[0], plan[1]

        # ---- (A) FULL 64-bag order39 control (all 6 orderings: 1, 2, 4, 8, 16, shuffled) ----
        print("  [2A] Replaying ALL 64 bags x 6 orderings (384 streams = 12,288 jobs) of order39.py...", flush=True)
        order_keys = ("1", "2", "4", "8", "16", "shuffled")
        agg = {
            k: dict(
                fixed_by_act=[0] * len(ACTIONS),
                r39=0,
                cross=0,
                oracle=0,
                sup1=0,
                reg12=0,
                sup1_wins=0,
                sup1_losses=0,
                reg12_wins=0,
                reg12_losses=0,
                r39_wins=0,
                r39_losses=0,
                sup1_suppressed=0,
                reg12_suppressed=0,
            )
            for k in order_keys
        }
        per_bag_scores = {k: [] for k in order_keys}

        for i in range(64):
            seed = 3970000 + 10 * i
            jobs = list(sessions39.session("front", seed, 16, 7, 11)) + list(
                sessions39.session("back", seed + 1, 16, 7, 11)
            )
            book, _, _ = sessions39.measure(jobs, code, rule, range(len(ACTIONS)))
            ords = dict(order39.orders(seed + 2))
            for k in order_keys:
                seq = [book[idx] for idx in ords[k]]
                sc = grade39.score(seq, plan, exp)
                c_sup = run_beta_feedback_controller(seq, a0, b0, allow_invert=False, allow_lag2=False)
                c_reg = run_beta_feedback_controller(seq, a0, b0, allow_invert=True, allow_lag2=True)
                ak = agg[k]
                for ai in range(len(ACTIONS)):
                    ak["fixed_by_act"][ai] += sc["fixed"][ai]
                ak["r39"] += sc["learned"]
                ak["cross"] += sc["cross"]
                ak["oracle"] += sc["oracle"]
                ak["sup1"] += c_sup["total"]
                ak["reg12"] += c_reg["total"]
                ak["sup1_suppressed"] += c_sup["suppressed_steps"]
                ak["reg12_suppressed"] += c_reg["suppressed_steps"]
                per_bag_scores[k].append((sc["fixed"], sc["learned"], c_sup["total"], c_reg["total"]))

        order39_summary: Dict[str, Any] = {}
        all6_fix = all6_r39 = all6_sup1 = all6_reg12 = all6_ora = 0
        for k in order_keys:
            ak = agg[k]
            best_act = min(range(len(ACTIONS)), key=ak["fixed_by_act"].__getitem__)
            bf = ak["fixed_by_act"][best_act]
            r39_w = sum(1 for fx, r39v, _, _ in per_bag_scores[k] if r39v < fx[best_act])
            r39_l = sum(1 for fx, r39v, _, _ in per_bag_scores[k] if r39v > fx[best_act])
            sup_w = sum(1 for fx, _, sv, _ in per_bag_scores[k] if sv < fx[best_act])
            sup_l = sum(1 for fx, _, sv, _ in per_bag_scores[k] if sv > fx[best_act])
            reg_w = sum(1 for fx, _, _, rv in per_bag_scores[k] if rv < fx[best_act])
            reg_l = sum(1 for fx, _, _, rv in per_bag_scores[k] if rv > fx[best_act])

            all6_fix += bf
            all6_r39 += ak["r39"]
            all6_sup1 += ak["sup1"]
            all6_reg12 += ak["reg12"]
            all6_ora += ak["oracle"]

            order39_summary[k] = dict(
                best_fixed_action=best_act,
                baseline_fixed=bf,
                oracle=ak["oracle"],
                reader39=dict(
                    total=ak["r39"],
                    gain_pct=round(100.0 * (bf - ak["r39"]) / bf, 2),
                    wins=r39_w,
                    losses=r39_l,
                ),
                stale_suppressor_lag1=dict(
                    total=ak["sup1"],
                    gain_pct=round(100.0 * (bf - ak["sup1"]) / bf, 2),
                    vs_reader39_saved=ak["r39"] - ak["sup1"],
                    wins=sup_w,
                    losses=sup_l,
                    suppressed_steps=ak["sup1_suppressed"],
                ),
                regime_compass_lag1_2=dict(
                    total=ak["reg12"],
                    gain_pct=round(100.0 * (bf - ak["reg12"]) / bf, 2),
                    vs_reader39_saved=ak["r39"] - ak["reg12"],
                    wins=reg_w,
                    losses=reg_l,
                    suppressed_steps=ak["reg12_suppressed"],
                ),
            )
            print(
                f"    order={k:8s} | fix={bf:6d} | r39={ak['r39']:6d} ({order39_summary[k]['reader39']['gain_pct']:+6.2f}%) | "
                f"sup1={ak['sup1']:6d} ({order39_summary[k]['stale_suppressor_lag1']['gain_pct']:+6.2f}%) | "
                f"reg12={ak['reg12']:6d} ({order39_summary[k]['regime_compass_lag1_2']['gain_pct']:+6.2f}%)",
                flush=True,
            )

        # Verify exact match to COMPASS-20261214220445 reported percentages (-30.08% on k=1, +32.97% on k=16)!
        assert abs(order39_summary["1"]["reader39"]["gain_pct"] - (-30.08)) < 0.05
        assert abs(order39_summary["16"]["reader39"]["gain_pct"] - 32.97) < 0.05

        all6_totals = dict(
            baseline_fixed=all6_fix,
            oracle=all6_ora,
            reader39_total=all6_r39,
            reader39_gain_pct=round(100.0 * (all6_fix - all6_r39) / all6_fix, 2),
            stale_suppressor_lag1_total=all6_sup1,
            stale_suppressor_lag1_gain_pct=round(100.0 * (all6_fix - all6_sup1) / all6_fix, 2),
            stale_suppressor_vs_r39_saved=all6_r39 - all6_sup1,
            regime_compass_lag1_2_total=all6_reg12,
            regime_compass_lag1_2_gain_pct=round(100.0 * (all6_fix - all6_reg12) / all6_fix, 2),
            regime_compass_vs_r39_saved=all6_r39 - all6_reg12,
        )

        # ---- (B) FULL 128-stream primary sessions39 benchmark (4,096 jobs across all 8 families!) ----
        print("  [2B] Replaying ALL 128 primary sessions39 streams (4,096 jobs across 8 families)...", flush=True)
        base_seed, count, length, lo, hi = grade39.SETS["primary"]
        prim_fixed = [0] * len(ACTIONS)
        prim_rows: List[Tuple[str, List[int], int, int, int, int]] = []
        by_fam: Dict[str, Any] = {}
        for j, fname in enumerate(sessions39.FAMILIES):
            f_fix = [0] * len(ACTIONS)
            f_r39 = f_sup = f_reg = f_ora = 0
            for i in range(count):
                seed = base_seed + 100 * j + i
                rows_b, _, _ = sessions39.measure(
                    sessions39.session(fname, seed, length, lo, hi), code, rule, range(len(ACTIONS))
                )
                sc = grade39.score(rows_b, plan, exp)
                c_sup = run_beta_feedback_controller(rows_b, a0, b0, allow_invert=False, allow_lag2=False)
                c_reg = run_beta_feedback_controller(rows_b, a0, b0, allow_invert=True, allow_lag2=True)
                for ai in range(len(ACTIONS)):
                    f_fix[ai] += sc["fixed"][ai]
                    prim_fixed[ai] += sc["fixed"][ai]
                f_r39 += sc["learned"]
                f_sup += c_sup["total"]
                f_reg += c_reg["total"]
                f_ora += sc["oracle"]
                prim_rows.append((fname, sc["fixed"], sc["learned"], c_sup["total"], c_reg["total"], sc["oracle"]))
            fb = min(f_fix)
            by_fam[fname] = dict(
                family_best_fixed=fb,
                reader39=f_r39,
                stale_suppressor_lag1=f_sup,
                regime_compass_lag1_2=f_reg,
                oracle=f_ora,
            )

        best_prim_act = min(range(len(ACTIONS)), key=prim_fixed.__getitem__)
        prim_base = prim_fixed[best_prim_act]
        prim_r39 = sum(r[2] for r in prim_rows)
        prim_sup = sum(r[3] for r in prim_rows)
        prim_reg = sum(r[4] for r in prim_rows)
        prim_ora = sum(r[5] for r in prim_rows)
        assert prim_base == 386689 and prim_r39 == 339802, "Primary sessions39 baseline mismatch!"

        r39_losses = sum(1 for r in prim_rows if r[2] > r[1][best_prim_act])
        sup_losses = sum(1 for r in prim_rows if r[3] > r[1][best_prim_act])
        reg_losses = sum(1 for r in prim_rows if r[4] > r[1][best_prim_act])
        r39_wins = sum(1 for r in prim_rows if r[2] < r[1][best_prim_act])
        sup_wins = sum(1 for r in prim_rows if r[3] < r[1][best_prim_act])
        reg_wins = sum(1 for r in prim_rows if r[4] < r[1][best_prim_act])

        primary_summary = dict(
            streams=len(prim_rows),
            jobs=len(prim_rows) * length,
            best_fixed_action=best_prim_act,
            baseline_fixed=prim_base,
            oracle=prim_ora,
            reader39=dict(
                total=prim_r39,
                gain_pct=round(100.0 * (prim_base - prim_r39) / prim_base, 2),
                wins=r39_wins,
                losses=r39_losses,
            ),
            stale_suppressor_lag1=dict(
                total=prim_sup,
                gain_pct=round(100.0 * (prim_base - prim_sup) / prim_base, 2),
                wins=sup_wins,
                losses=sup_losses,
            ),
            regime_compass_lag1_2=dict(
                total=prim_reg,
                gain_pct=round(100.0 * (prim_base - prim_reg) / prim_base, 2),
                wins=reg_wins,
                losses=reg_losses,
            ),
            by_family=by_fam,
        )
        print(
            f"    Primary 128 streams (fix={prim_base}): "
            f"r39={prim_r39} ({primary_summary['reader39']['gain_pct']:+.2f}%, {r39_wins}W/{r39_losses}L) | "
            f"sup1={prim_sup} ({primary_summary['stale_suppressor_lag1']['gain_pct']:+.2f}%, {sup_wins}W/{sup_losses}L) | "
            f"reg12={prim_reg} ({primary_summary['regime_compass_lag1_2']['gain_pct']:+.2f}%, {reg_wins}W/{reg_losses}L)",
            flush=True,
        )
        return dict(
            order39_64bags_by_order=order39_summary,
            order39_all6_aggregate=all6_totals,
            sessions39_primary_128streams=primary_summary,
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
    finally:
        os.chdir(old_cwd)


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 193 + 71) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x6D
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    print("[1/2] Part 1: Reader 38 unfamiliar.py blind-pair circuits (72 pairs) & clocks (n=8..1024)...", flush=True)
    p1 = run_part1_reader38_unfamiliar()
    print(
        f"  Reader 38: {p1['separated_pairs']}/{p1['total_pairs']} blind pairs separated (0 false splits!) | "
        f"{p1['clocks_separated']}/{p1['clocks_tested']} blind clocks up to n={p1['clock_max_n']} in {p1['elapsed_s']}s!",
        flush=True,
    )

    print("[2/2] Part 2: Answering COMPASS-20261214220445 (Reader 39) stale-feedback suppression open question...", flush=True)
    p2 = run_part2_reader39_stale_feedback()

    tape[0] ^= 0x6D
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    elapsed = round(time.perf_counter() - t0, 3)
    out = dict(
        wave="26C",
        reply_to="COMPASS-20261214220445",
        part1_reader38_unfamiliar_bridge=p1,
        part2_reader39_stale_feedback_suppression=p2,
        tape_sha256_before=sha0,
        tape_sha256_after=sha1,
        tape_restored=True,
        elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE Wave 26C in {elapsed}s -> {OUT_JSON.name} (tape SHA {sha1[:16]} restored!)", flush=True)


if __name__ == "__main__":
    main()
