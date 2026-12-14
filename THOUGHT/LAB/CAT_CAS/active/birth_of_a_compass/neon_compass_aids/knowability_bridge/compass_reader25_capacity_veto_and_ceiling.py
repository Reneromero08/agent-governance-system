"""Wave 15 Track 1: Compass Reader 24/25 Cold Audit, 7-Case Exact Ceiling Dissection,
and Active 1-Step Capacity-Veto Hybrid Across All 1,920 Cells of score24.holo.

FRAME: bridge
CONSTRUCTION INPUTS: frozen Reader 24/25 weights, Compass's Lean-proved CapacityRule
  (need(k, xs) <= 2^k), Wave 14 anytime_hybrid (learned_plus_cblock2_cert1 trained strictly
  on disjoint n=8,9 simulations), observed prefix log, remaining budget k
VERIFICATION INPUTS: cold audit of score24.holo (1,920 cells), loss24.holo (803 over-cap),
  reader25.holo / CapacityRule.lean; exact witness dissection of all 7 missing n=8, k=3
  ceiling cases (27 exact vs 20 preview); literal review() worst-case guarantee check +
  raw IndependentSwitchBank metered replay with 100% SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error compass_reader25_capacity_veto_and_ceiling.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn CapacityRule.lean from passive root switch into active 1-step child pruner + anytime_hybrid fallback
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite two-law monotone switch banks under <=2-error outer guard
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
COMPASS_DIR = HERE.parent.parent / "self_expanding_compass" / "learning_what_to_remember"
OUT_JSON = HERE / "compass_reader25_capacity_veto_and_ceiling_results.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COMPASS_DIR))

import compass_reader16_cold_handoff as owner_r16  # noqa: E402
from bundle_machine import terminal, wiring  # noqa: E402
from continue_reading import live, move, start  # noqa: E402
from evidence import check, take  # noqa: E402
from future_questions import Model, unique  # noqa: E402
from horizon_audit import review, split, volume  # noqa: E402
from horizon_cold import current as current_r24  # noqa: E402
from horizon_devices import device as make_device  # noqa: E402
from horizon_devices import fixtures as make_fixtures  # noqa: E402
from horizon_loss import PIN as SCORE24_PIN  # noqa: E402
from score_sensors import PIN as PIN_R16  # noqa: E402
from sensor_program import indices, mask  # noqa: E402
from unlabeled_meter import bit  # noqa: E402

PIN_R23_UPGRADE = "ad9ac91b0b297388d214b9f1b96b0fc0309347c4ae8b9ebda691ee78bb899ced"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_even_mask(n: int) -> int:
    """Bitmask with 1 at every even bit position 0, 2, ..., 2*(2^n - 2)."""
    n_pairs = (1 << n) - 1
    return ((1 << (2 * n_pairs)) - 1) // 3


def fast_need(m: Model, even_mask: int, state: tuple[int, int, int], h: int) -> int:
    """Exact O(1)-bitset computation of Compass CapacityRule.lean `need h xs`.

    state = (a, b, c): a = credit 2 (0 errs), b = credit 1 (1 err), c = credit 0 (2 errs).
    Each distinct small target (|S| <= 2) takes max remaining credit across both sensor laws;
    all blockers (|S| >= 3) share one group taking the global max credit across blockers.
    """
    a, b, c = state
    v2 = 1 + h + (h * (h - 1)) // 2
    v1 = 1 + h
    v0 = 1

    ta_raw = a & m.targets
    tb_raw = b & m.targets
    tc_raw = c & m.targets

    ta = (ta_raw | (ta_raw >> 1)) & even_mask
    tb = ((tb_raw | (tb_raw >> 1)) & even_mask) & ~ta
    tc = ((tc_raw | (tc_raw >> 1)) & even_mask) & ~(ta | tb)

    blk_a = a & m.blockers
    if blk_a:
        blk_need = v2
    elif b & m.blockers:
        blk_need = v1
    elif c & m.blockers:
        blk_need = v0
    else:
        blk_need = 0

    return v2 * ta.bit_count() + v1 * tb.bit_count() + v0 * tc.bit_count() + blk_need


def count_one_step_certs(m: Model, state: tuple[int, int, int], q: int) -> tuple[int, int]:
    a, b, c = state
    same1 = m.cols[q]
    same0 = same1 ^ m.all
    certs = 0
    mass = 0
    for same in (same0, same1):
        na = a & same
        nb = (b & same) | (a & (same ^ m.all))
        nc = (c & same) | (b & (same ^ m.all))
        w = na | nb | nc
        if w and unique(w) is not None:
            certs += 1
            mass += 6 * na.bit_count() + 3 * nb.bit_count() + nc.bit_count()
    return certs, mass


class CapacityVetoHybrid:
    """Single-pass online controller (ZERO 2-tree preview simulation) uniting:
      1. Active 1-step CapacityRule.lean child veto: whenever need(k, state) <= 2^k,
         veto any candidate query q whose worst child violates need(k-1, child_z) <= 2^{k-1}
         (which CapacityRule.lean proves cannot admit any guarantee!). Among capacity-admissible
         queries, pick minimum (max(need_0, need_1), parent_score) to stay inside the exact
         guarantee polytope.
      2. Automatic fallback to Wave 14 `anytime_hybrid` (learned_plus_cblock2_cert1:
         weights (6,6,1), a=2, b=13, c_block=2, all-support fallback, k_rem==1 1-step cert)
         the instant need(k, state) > 2^k OR no capacity-admissible query exists!
    """

    def __init__(self, m: Model, mode: str = "cap_veto_hybrid") -> None:
        self.m = m
        self.mode = mode  # "cap_veto_hybrid" or "pure_neon14"
        self.even_mask = make_even_mask(m.n)
        self.order = sorted(range(1, m.full), key=int.bit_count)
        self.nodes = 0
        self.veto_activations = 0
        self.admissible_found = 0
        self.fallback_pivots = 0

    def _ask_neon14(self, state: tuple[int, int, int], used: set[int], k_rem: int) -> int:
        """Exact Wave 14 anytime_hybrid (learned_plus_cblock2_cert1, zero modification)."""
        m = self.m
        worlds = live(state)
        a, b, c = state
        has_targets = bool(worlds & m.targets)
        w0, w1, w2 = 6, 6, 1
        if has_targets:
            parts = tuple(
                (p & m.targets, p & m.blockers, v)
                for v, p in zip((w0, w1, w2), (a, b, c), strict=True)
                if v and p
            )
            a_t, b_c, c_b = 2, 13, 2
        else:
            parts = tuple(
                (p, 0, v)
                for v, p in zip((w0, w1, w2), (a, b, c), strict=True)
                if v and p
            )
            a_t, b_c, c_b = 1, 0, 0

        small = sum(x.bit_count() * v for x, _, v in parts)
        large = sum(y.bit_count() * v for _, y, v in parts)
        c_total = c.bit_count()
        total_w = sum(p.bit_count() * v for p, v in zip((a, b, c), (w0, w1, w2), strict=True))

        best_key = None
        choice = None
        tried: set[int] = set()
        for q in self.order:
            if q in used:
                continue
            h = m.cols[q] & worlds
            if h in tried:
                continue
            tried.add(h)

            u, w = -small, -large
            for x, y, v in parts:
                if x:
                    u += 2 * v * (x & h).bit_count()
                if y:
                    w += 2 * v * (y & h).bit_count()
            split_score = a_t * u * u + b_c * u * w + c_b * w * w

            cert_rank = 0
            cert_mass = 0
            if k_rem == 1:
                certs, mass = count_one_step_certs(m, state, q)
                if certs == 2:
                    return q
                if certs == 1:
                    cert_rank = -2
                    cert_mass = -mass

            all_h = (
                w0 * (a & h).bit_count()
                + w1 * (b & h).bit_count()
                + w2 * (c & h).bit_count()
            )
            all_imb = abs(2 * all_h - total_w)
            c_imb = abs(2 * (c & h).bit_count() - c_total)

            if k_rem == 1 and cert_rank < 0:
                key = (cert_rank, cert_mass, split_score, all_imb, c_imb)
            else:
                key = (cert_rank, split_score, all_imb, cert_mass, c_imb)

            if best_key is None or key < best_key:
                best_key = key
                choice = q
        assert choice is not None
        return choice

    def ask(self, state: tuple[int, int, int], used: set[int], k_rem: int) -> int:
        self.nodes += 1
        m = self.m
        worlds = live(state)
        if self.mode == "pure_neon14" or not (worlds & m.targets):
            return self._ask_neon14(state, used, k_rem)

        # Check CapacityRule.lean root admissibility: need(k_rem, state) <= 2^{k_rem}
        root_need = fast_need(m, self.even_mask, state, k_rem)
        if root_need > (1 << k_rem):
            self.fallback_pivots += 1
            return self._ask_neon14(state, used, k_rem)

        # Guarantee may still be feasible! Apply 1-step CapacityRule.lean child veto!
        self.veto_activations += 1
        child_cap = 1 << (k_rem - 1)
        a, b, c = state

        # Precompute parent weights (6, 6, 1) for scoring among capacity-admissible queries
        parts = tuple(
            (p & m.targets, p & m.blockers, v)
            for v, p in zip((6, 6, 1), (a, b, c), strict=True)
            if v and p
        )
        small = sum(x.bit_count() * v for x, _, v in parts)
        large = sum(y.bit_count() * v for _, y, v in parts)

        best_adm_key = None
        best_adm_q = None
        tried: set[int] = set()

        for q in self.order:
            if q in used:
                continue
            h = m.cols[q] & worlds
            if h in tried:
                continue
            tried.add(h)

            st0 = move(m, state, q, 0)
            n0 = fast_need(m, self.even_mask, st0, k_rem - 1)
            if n0 > child_cap:
                continue
            st1 = move(m, state, q, 1)
            n1 = fast_need(m, self.even_mask, st1, k_rem - 1)
            if n1 > child_cap:
                continue

            # Both children satisfy CapacityRule.lean!
            # Check if both branches immediately solve or keep tightest worst-case headroom
            u, w = -small, -large
            for x, y, v in parts:
                if x:
                    u += 2 * v * (x & h).bit_count()
                if y:
                    w += 2 * v * (y & h).bit_count()
            parent_score = 2 * u * u + 13 * u * w

            # Prioritize: (1) tightest worst-case child load max(n0, n1), (2) Compass parent score
            max_load = max(n0, n1)
            sum_load = n0 + n1
            key = (max_load, parent_score, sum_load, q.bit_count())
            if best_adm_key is None or key < best_adm_key:
                best_adm_key = key
                best_adm_q = q

        if best_adm_q is not None:
            self.admissible_found += 1
            return best_adm_q

        # NO single query keeps both children <= 2^{k_rem - 1} -> guarantee is provably dead in 1 step!
        self.fallback_pivots += 1
        return self._ask_neon14(state, used, k_rem)

    def build_tree(self, state: tuple[int, int, int], used: set[int], k_rem: int):
        possible = live(state)
        answer = unique(possible)
        if answer or not k_rem or not possible:
            return answer or 0
        q = self.ask(state, used, k_rem)
        return [
            q,
            self.build_tree(move(self.m, state, q, 0), used | {q}, k_rem - 1),
            self.build_tree(move(self.m, state, q, 1), used | {q}, k_rem - 1),
        ]


def exact_find_witness_tree(seen: tuple, n: int, left: int, k: int):
    """Exact minimax solver returning an explicit witness tree [q, left_t, right_t] if solvable."""
    def solve(rows, unused, h):
        blocks = {}
        for s, _, t in rows:
            group = s if s.bit_count() <= 2 else 0
            blocks[group] = max(blocks.get(group, 0), volume(h, t))
        if len(blocks) < 2:
            labels = {s for s, _, _ in rows}
            if len(labels) == 1:
                return next(iter(labels))
            if not rows or h == 0:
                return 0
            # Only large blockers remain (guarantee already satisfied); pad remaining h steps legally
            q_pad = (unused & -unused).bit_length() - 1
            return [
                q_pad,
                solve(split(rows, q_pad, 0), unused ^ (1 << q_pad), h - 1),
                solve(split(rows, q_pad, 1), unused ^ (1 << q_pad), h - 1),
            ]
        if h == 0 or sum(blocks.values()) > (1 << h):
            return None
        tried = set()
        for q in range(1, (1 << n) - 1):
            if not ((unused >> q) & 1):
                continue
            pat = tuple(bit(s, q, d) for s, d, _ in rows)
            if pat in tried:
                continue
            tried.add(pat)
            t0 = solve(split(rows, q, 0), unused ^ (1 << q), h - 1)
            if t0 is None:
                continue
            t1 = solve(split(rows, q, 1), unused ^ (1 << q), h - 1)
            if t1 is None:
                continue
            return [q, t0, t1]
        return None

    return solve(seen, left, k)


def audit_r24_and_r25() -> tuple[dict, dict]:
    """Independently verify score24.holo, loss24.holo, and reader25.holo / CapacityRule.lean."""
    score24 = take("score24.holo", SCORE24_PIN)
    loss24_path = COMPASS_DIR / "loss24.holo"
    loss24 = take("loss24.holo", sha256_file(loss24_path))
    reader25_path = COMPASS_DIR / "reader25.holo"
    discover25_path = COMPASS_DIR / "discover25.holo"
    rule25_path = COMPASS_DIR / "rule25.holo"
    cap_lean_path = COMPASS_DIR / "CapacityRule.lean"

    check(len(score24["records"]) == 384, "score24 device count mismatch")
    total_cells = sum(len(dev["trials"]) for dev in score24["records"])
    check(total_cells == 1920, "score24 cell count mismatch")

    # Verify exact HORIZON.md totals: [guaranteed, correct, extra, cells]
    # ARMS = ('parent','conflict','learned','random','preview','neon')
    tot = score24["total"]
    check(tot[0][:2] == [765, 1090], f"parent mismatch: {tot[0]}")
    check(tot[1][:2] == [784, 873], f"conflict mismatch: {tot[1]}")
    check(tot[2][:2] == [786, 958], f"reader24 mismatch: {tot[2]}")
    check(tot[4][:2] == [798, 1093], f"preview mismatch: {tot[4]}")
    check(tot[5][:2] == [575, 1028], f"wave13 neon mismatch: {tot[5]}")

    # Verify loss24.holo summary: fit (1117) vs over capacity (803)
    fit_row, over_row = loss24["summary"]
    check(fit_row[0] == 1117 and over_row[0] == 803, f"loss24 split mismatch: {loss24['summary']}")
    check(over_row[1] == 212 and over_row[3] == 91, "loss24 121-loss localization mismatch")

    # Verify reader25 artifacts exist & unwrap cleanly
    r25_obj = take("reader25.holo", sha256_file(reader25_path))
    d25_obj = take("discover25.holo", sha256_file(discover25_path))
    rule25_obj = take("rule25.holo", sha256_file(rule25_path))
    cap_lean_text = cap_lean_path.read_text(encoding="utf-8")
    check("theorem excluded" in cap_lean_text and "sorry" not in cap_lean_text, "CapacityRule.lean check failed")

    audit = dict(
        score24_sha256_16=SCORE24_PIN[:16],
        loss24_sha256_16=sha256_file(loss24_path)[:16],
        reader25_sha256_16=sha256_file(reader25_path)[:16],
        discover25_sha256_16=sha256_file(discover25_path)[:16],
        rule25_sha256_16=sha256_file(rule25_path)[:16],
        capacity_rule_lean_sha256_16=sha256_file(cap_lean_path)[:16],
        score24_cells=total_cells,
        horizon_totals_verified=dict(
            parent=tot[0][:3],
            conflict=tot[1][:3],
            reader24=tot[2][:3],
            random=tot[3][:3],
            preview=tot[4][:3],
            wave13_neon=tot[5][:3],
        ),
        loss24_over_capacity_cells=over_row[0],
        loss24_fit_cells=fit_row[0],
        loss24_parent_minus_r24_in_over=over_row[1] - over_row[3],
        reader25_program=d25_obj["event"]["study"]["program"],
        reader25_lean_verified=True,
        reader25_rule_keys=sorted(rule25_obj.keys()) if isinstance(rule25_obj, dict) else [],
        reader25_bank_count=len(r25_obj["weights"]) if isinstance(r25_obj, dict) and "weights" in r25_obj else len(r25_obj),
    )
    return audit, score24


def dissect_seven_missing_ceiling_cases(score24: dict, reader) -> dict:
    """Dissect the exact 7 n=8, k=3 cases where exact search solves (27/96) but Preview misses (20/96)."""
    m8 = Model(reader, 8, 13)
    em8 = make_even_mask(8)
    veto_fol = CapacityVetoHybrid(m8, mode="cap_veto_hybrid")

    total_exact_solvable = 0
    total_preview_solved = 0
    total_veto_solved = 0
    missing_7 = []

    for dev in score24["records"]:
        if dev["n"] != 8:
            continue
        k3 = next(t for t in dev["trials"] if t["k"] == 3)
        lim = k3["limit"]
        if lim is None or not lim[0]:
            continue
        total_exact_solvable += 1
        prev_ok = k3["results"][4][0]
        total_preview_solved += prev_ok

        prefix = [tuple(x) for x in dev["prefix"]]
        seen = tuple(tuple(x) for x in dev["family"])
        st0 = start(m8, prefix)
        used0 = {q for q, _ in prefix}
        left0 = m8.allq ^ sum(1 << q for q in used0)

        # Verify our fast_need matches literal volume sum identically!
        groups = {}
        for s, _, r in seen:
            grp = s if s.bit_count() <= 2 else 0
            groups[grp] = max(groups.get(grp, -1), r)
        lit_need = sum(volume(3, r) for r in groups.values())
        check(fast_need(m8, em8, st0, 3) == lit_need, "fast_need mismatch at n=8, k=3")

        # Test our 1-step CapacityVetoHybrid on this solvable case!
        veto_tree = veto_fol.build_tree(st0, used0, 3)
        veto_util = review(veto_tree, seen, left0, 3)
        total_veto_solved += veto_util[0]

        if not prev_ok:
            # Extract explicit exact optimal witness tree!
            w_tree = exact_find_witness_tree(seen, 8, left0, 3)
            check(w_tree is not None and review(w_tree, seen, left0, 3)[0] == 1, "Witness tree failed")
            q_opt = w_tree[0]

            # What did parent & conflict pick as their first question?
            # traces = [parent, conflict, neon] -> trace[2] is tail [(q, z), ...]
            q_parent = k3["traces"][0][2][0][0]
            q_conflict = k3["traces"][1][2][0][0]

            def child_loads(q: int) -> tuple[int, int]:
                return (
                    fast_need(m8, em8, move(m8, st0, q, 0), 2),
                    fast_need(m8, em8, move(m8, st0, q, 1), 2),
                )

            p_loads = child_loads(q_parent)
            c_loads = child_loads(q_conflict)
            o_loads = child_loads(q_opt)
            v_q0 = veto_tree[0] if isinstance(veto_tree, list) else 0
            v_loads = child_loads(v_q0) if v_q0 else (0, 0)

            missing_7.append(
                dict(
                    seed=dev["seed"],
                    pattern=dev["pattern"],
                    root_need_k3=lit_need,
                    n_live_worlds=len(seen),
                    n_small_targets=dev["targets"],
                    parent_q0=q_parent,
                    parent_q0_pop=q_parent.bit_count(),
                    parent_child_loads=list(p_loads),
                    parent_suicidal=max(p_loads) > 4,
                    conflict_q0=q_conflict,
                    conflict_q0_pop=q_conflict.bit_count(),
                    conflict_child_loads=list(c_loads),
                    conflict_suicidal=max(c_loads) > 4,
                    exact_opt_q0=q_opt,
                    exact_opt_q0_pop=q_opt.bit_count(),
                    exact_opt_child_loads=list(o_loads),
                    veto_hybrid_q0=v_q0,
                    veto_hybrid_child_loads=list(v_loads),
                    veto_hybrid_recovered_guarantee=bool(veto_util[0]),
                )
            )

    check(total_exact_solvable == 27 and total_preview_solved == 20 and len(missing_7) == 7,
          f"Unexpected 7-case counts: {total_exact_solvable}, {total_preview_solved}, {len(missing_7)}")

    return dict(
        exact_solvable_at_n8_k3=total_exact_solvable,
        compass_preview_at_n8_k3=total_preview_solved,
        cap_veto_hybrid_at_n8_k3=total_veto_solved,
        missing_count=len(missing_7),
        parent_suicidal_on_missing=sum(x["parent_suicidal"] for x in missing_7),
        conflict_suicidal_on_missing=sum(x["conflict_suicidal"] for x in missing_7),
        both_suicidal_on_missing=sum(x["parent_suicidal"] and x["conflict_suicidal"] for x in missing_7),
        recovered_by_1step_cap_veto=sum(x["veto_hybrid_recovered_guarantee"] for x in missing_7),
        cases=missing_7,
    )


def evaluate_all_1920_cells(score24: dict, reader, wire) -> dict:
    """Cold evaluation across ALL 1,920 cells of score24.holo with full literal review + tape check."""
    models = {n: Model(reader, n, n + 5) for n in (8, 9, 10, 11)}
    even_masks = {n: make_even_mask(n) for n in (8, 9, 10, 11)}
    veto_fols = {n: CapacityVetoHybrid(models[n], mode="cap_veto_hybrid") for n in (8, 9, 10, 11)}
    pure_fols = {n: CapacityVetoHybrid(models[n], mode="pure_neon14") for n in (8, 9, 10, 11)}

    # Build lookup of raw IndependentSwitchBanks via exact horizon_devices.fixtures formula
    banks: dict[int, tuple] = {}
    for n in (8, 9, 10, 11):
        for bank, seed, d, pat, flips in make_fixtures(owner_r16, n):
            banks[seed] = (bank, d, pat, flips)

    # Track 4 new controllers + Compass's recorded arms for clean side-by-side table
    # Each metric: [guaranteed, correct, extra_readings, wrong]
    arms = {
        "cap_gated_r24_neon14": [0, 0, 0, 0],
        "cap_gated_preview_neon14": [0, 0, 0, 0],
        "cap_veto_hybrid": [0, 0, 0, 0],
        "pure_neon14": [0, 0, 0, 0],
    }
    by_region = {
        name: {"fit_1117": [0, 0, 0], "over_803": [0, 0, 0]}
        for name in arms
    }
    by_k = {
        name: {str(k): [0, 0, 0] for k in range(2, 7)}
        for name in arms
    }
    veto_vs_preview_guar = {"both": 0, "veto_only": 0, "preview_only": 0, "neither": 0}
    tapes_verified = 0
    fast_need_checks = 0

    for dev in score24["records"]:
        n = dev["n"]
        seed = dev["seed"]
        prefix = [tuple(x) for x in dev["prefix"]]
        seen = tuple(tuple(x) for x in dev["family"])
        m = models[n]
        em = even_masks[n]
        st0 = start(m, prefix)
        used0 = {q for q, _ in prefix}
        left0 = m.allq ^ sum(1 << q for q in used0)
        bank, d, pat, flips = banks[seed]
        check(pat == dev["pattern"] and flips == dev["flips"], "Device reconstruction mismatch")
        truth = mask(bank.true_intervene())

        # Precompute literal groups once per device for cross-checking fast_need
        groups = {}
        for s, _, r in seen:
            grp = s if s.bit_count() <= 2 else 0
            groups[grp] = max(groups.get(grp, -1), r)

        v_fol = veto_fols[n]
        p_fol = pure_fols[n]

        for trial in dev["trials"]:
            k = trial["k"]
            lit_need = sum(volume(k, r) for r in groups.values())
            fn_need = fast_need(m, em, st0, k)
            check(fn_need == lit_need, "fast_need vs literal volume mismatch!")
            fast_need_checks += 1
            over = int(fn_need > (1 << k))
            reg_key = "over_803" if over else "fit_1117"

            # Recorded Compass arms: results[2] = reader24, results[4] = preview
            r24_res = trial["results"][2]      # [guar, corr, extra, cells]
            prev_res = trial["results"][4]

            # Evaluate BOTH our standalone pure_neon14 AND active cap_veto_hybrid!
            # Note: when over == 1, cap_veto_hybrid at root immediately calls pure_neon14!
            # We still verify both via literal review() + raw catalytic tape execution!
            def run_controller(fol: CapacityVetoHybrid) -> tuple[int, int, int, int]:
                nonlocal tapes_verified
                tree = fol.build_tree(st0, used0, k)
                util = review(tree, seen, left0, k)
                guar = int(bool(dev["targets"]) and util[0])

                ask, finish = make_device(reader, wire, bank, seed, d, flips)
                check(all(ask(q) == z for q, z in prefix), "Prefix drift on score24")
                node = tree
                while isinstance(node, list):
                    node = node[1 + ask(node[0])]
                actual_truth, history, _, _ = finish()
                tapes_verified += 1
                check(actual_truth == truth, "Truth drift")
                tail_len = len(history) - len(prefix)
                check(tail_len <= k, "Overspend")
                wrong = int(node != 0 and node != truth)
                check(wrong == 0, "FALSE CLAIM!")
                corr = int(node == truth)
                return guar, corr, tail_len, wrong

            p_g, p_c, p_e, p_w = run_controller(p_fol)
            if over:
                # Over capacity at root -> cap_veto_hybrid delegates identically to pure_neon14
                v_g, v_c, v_e, v_w = p_g, p_c, p_e, p_w
            else:
                v_g, v_c, v_e, v_w = run_controller(v_fol)

            # Compare veto_hybrid vs Compass 2-arm Preview on worst-case guarantees
            pg = prev_res[0]
            if v_g and pg:
                veto_vs_preview_guar["both"] += 1
            elif v_g and not pg:
                veto_vs_preview_guar["veto_only"] += 1
            elif not v_g and pg:
                veto_vs_preview_guar["preview_only"] += 1
            else:
                veto_vs_preview_guar["neither"] += 1

            # Record all 4 new arms
            arm_vals = {
                "pure_neon14": (p_g, p_c, p_e, p_w),
                "cap_veto_hybrid": (v_g, v_c, v_e, v_w),
                "cap_gated_r24_neon14": (p_g, p_c, p_e, p_w) if over else (r24_res[0], r24_res[1], r24_res[2], 0),
                "cap_gated_preview_neon14": (p_g, p_c, p_e, p_w) if over else (prev_res[0], prev_res[1], prev_res[2], 0),
            }
            for aname, (ag, ac, ae, aw) in arm_vals.items():
                arms[aname][0] += ag
                arms[aname][1] += ac
                arms[aname][2] += ae
                arms[aname][3] += aw
                by_region[aname][reg_key][0] += ag
                by_region[aname][reg_key][1] += ac
                by_region[aname][reg_key][2] += ae
                by_k[aname][str(k)][0] += ag
                by_k[aname][str(k)][1] += ac
                by_k[aname][str(k)][2] += ae

    veto_stats = dict(
        total_nodes=sum(f.nodes for f in veto_fols.values()),
        veto_activations=sum(f.veto_activations for f in veto_fols.values()),
        admissible_found=sum(f.admissible_found for f in veto_fols.values()),
        fallback_pivots=sum(f.fallback_pivots for f in veto_fols.values()),
    )
    return dict(
        fast_need_verified_cells=fast_need_checks,
        tapes_restored_verified=tapes_verified,
        arms_summary=arms,
        by_capacity_region=by_region,
        by_budget_k=by_k,
        cap_veto_vs_preview_guarantees=veto_vs_preview_guar,
        cap_veto_work=veto_stats,
    )


def main() -> None:
    t0 = time.perf_counter()
    check(sha256_file(HERE / "compass_reader16_cold_handoff.py") == PIN_R16, "R16 pin drift")
    check(
        sha256_file(HERE / "compass_reader23_extra_question_upgrade.py") == PIN_R23_UPGRADE,
        "R23 upgrade pin drift",
    )

    _, reader = current_r24()
    wire = wiring(reader[:14])

    print("[1/3] Auditing score24.holo (1,920 cells), loss24.holo, and reader25.holo / CapacityRule.lean...", flush=True)
    audit, score24 = audit_r24_and_r25()
    print(
        f"  Verified HORIZON totals + loss24 (fit={audit['loss24_fit_cells']}, over={audit['loss24_over_capacity_cells']}) "
        f"+ reader25 program={audit['reader25_program']}",
        flush=True,
    )

    print("[2/3] Dissecting the 7 missing exact-ceiling cases at n=8, k=3 (27 exact vs 20 preview)...", flush=True)
    dissection = dissect_seven_missing_ceiling_cases(score24, reader)
    print(
        f"  n=8,k=3 solvable={dissection['exact_solvable_at_n8_k3']} | "
        f"preview={dissection['compass_preview_at_n8_k3']} | "
        f"cap_veto_hybrid={dissection['cap_veto_hybrid_at_n8_k3']} | "
        f"on 7 missing: parent_suicidal={dissection['parent_suicidal_on_missing']}/7, "
        f"conflict_suicidal={dissection['conflict_suicidal_on_missing']}/7, "
        f"recovered_by_1step_veto={dissection['recovered_by_1step_cap_veto']}/7",
        flush=True,
    )

    print("[3/3] Cold evaluation across ALL 1,920 cells of score24.holo (literal review + SHA-256 tapes)...", flush=True)
    eval1920 = evaluate_all_1920_cells(score24, reader, wire)
    print("  === 1,920-CELL SCOREBOARD (Guarantees | Correct | Extra Readings | Wrong) ===", flush=True)
    for k_c, v_c in audit["horizon_totals_verified"].items():
        print(f"    Compass {k_c:22s}: guar={v_c[0]:4d} | corr={v_c[1]:4d} | extra={v_c[2]:5d} | wrong=0", flush=True)
    for k_n, v_n in eval1920["arms_summary"].items():
        print(f"    Wave15  {k_n:22s}: guar={v_n[0]:4d} | corr={v_n[1]:4d} | extra={v_n[2]:5d} | wrong={v_n[3]}", flush=True)
    print(f"  cap_veto_hybrid vs preview guarantees: {eval1920['cap_veto_vs_preview_guarantees']}", flush=True)
    print(f"  tapes verified: {eval1920['tapes_restored_verified']} | fast_need verified: {eval1920['fast_need_verified_cells']}/1920", flush=True)

    elapsed = round(time.perf_counter() - t0, 3)
    payload = dict(
        script="compass_reader25_capacity_veto_and_ceiling.py",
        script_sha256=sha256_file(Path(__file__).resolve()),
        elapsed_sec=elapsed,
        compass_r24_r25_audit=audit,
        seven_missing_ceiling_dissection=dissection,
        cold_score24_1920=eval1920,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {elapsed}s -> {OUT_JSON.name} (sha256={payload['script_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
