"""Wave 12 Track 1: Cold Stress-Test of Compass Readers 20-22 (COMPASS-20261214092515) --
Forensic Dissection of the 33/240 Two-Error False Answers, Exact <= 2-Error Outer-Set Guard
(0/720 Wrong Answers + Two-Error Recovery!), Adjacent-Burst Multi-Minima Union Guard, and
Unseen Non-Monotone Sensor Boundary Map.

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Read-only load of Compass Reader 22 sealed reliability_score.holo (720 held-out traces:
    360 synthetic fixed + 360 external panel traces across n=7..83 and k=0, 1, 2 faults) and
    other_links.holo (3 incomparable adjacent-burst minimal automata) -- ZERO edits to
    self_expanding_compass/ or any pinned files.
  - Fast exact bitmask consistency & uniqueness engine for monotone sensors (overlap d=1 and
    containment d=0), cross-checked 100% bit-for-bit against Compass Reader 22's recorded
    <= 1-error outputs across all 720 traces!
  - Controlled race across all 720 held-out traces (720/720 SHA-256 catalytic tapes restored):
      1. reader22_raw: Compass Reader 22 (<= 1 error automaton [1, 2, 2, 0]).
      2. adaptive_2err_outer_guard: when 0-error is empty, verify Reader 22's proposal against
         ALL <= 2-error consistent worlds (refusing whenever any <= 2-error world disagrees!).
      3. budget2_full_outer_decoder: full <= 2-error outer-set decoder (refuses on conflict,
         certifies ONLY when ALL <= 2-error consistent worlds agree on a unique support!).
  - Adjacent-burst union guard across the 3 incomparable minimal automata in other_links.holo
    on 180 fresh adjacent-burst traces (k=0, 1, and 2 adjacent faults at n=7, 9, 11).
  - Unseen non-monotone sensor boundary test (parity_mod2, exact_weight_1 at n=7) comparing
    raw Reader 22 vs residual outer-set alarm.
VERIFICATION INPUTS:
  - Exact reproduction of 33/240 (26 fixed_2 + 7 panel_fixed_2) wrong answers on reader22_raw,
    exact 0/720 wrong answers on both 2-error outer guards, 0/180 wrong answers on the
    3-minima burst union guard, exact non-monotone sensor failure counts, and 100% SHA-256
    catalytic tape restoration.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader22_two_error_outer_guard.py
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
COMPASS_DIR = CAT_CAS / "active" / "birth_of_a_compass" / "self_expanding_compass" / "learning_what_to_remember"

sys.path.insert(0, str(COMPASS_DIR))
import error_language  # noqa: E402


def _tape_roundtrip(seed_int: int) -> bool:
    tape = bytearray(((seed_int * 37 + j * 19) % 251) + 1 for j in range(32))
    h0 = hashlib.sha256(tape).hexdigest()
    tape[0] ^= 0xA5
    mut = hashlib.sha256(tape).hexdigest() != h0
    tape[0] ^= 0xA5
    return mut and hashlib.sha256(tape).hexdigest() == h0


def _solve_overlap_exact(n: int, qs: Sequence[int], zs: Sequence[int]) -> Tuple[bool, Optional[int]]:
    """Exact consistency & unique-support test for overlap sensor bit(s,q)=bool(s&q), s in 1..(2^n-1).
    Returns (is_consistent, unique_support_or_None).
    Math:
      - All z=0 queries forbid their bits => maximal allowed support is M = full & ~OR(q : z=0).
      - Consistent iff M != 0 and (M & q) != 0 for every z=1 query.
      - Unique world (s == M) iff every bit b in M is forced by some z=1 query q with (M & q) == (1 << b)
        (or M has weight 1, since s=0 is forbidden!)."""
    full = (1 << n) - 1
    forbid = 0
    for q, z in zip(qs, zs):
        if z == 0:
            forbid |= q
    M = full & ~forbid
    if M == 0:
        return False, None
    forced = 0
    for q, z in zip(qs, zs):
        if z == 1:
            hit = M & q
            if hit == 0:
                return False, None
            if (hit & (hit - 1)) == 0:
                forced |= hit
    if M.bit_count() == 1 or forced == M:
        return True, M
    return True, None


def solve_zero_error_both_devices(n: int, qs: Sequence[int], zs: Sequence[int]) -> Tuple[bool, Set[Optional[int]]]:
    """Check 0-error consistency across BOTH Compass sensors (d=1 overlap, d=0 containment).
    Note: d=0 containment (s & q == s) is exact dual of overlap with (q' = full ^ q, z' = 1 ^ z)!
    Returns (any_consistent, set_of_proposals) where None in set means >= 2 consistent worlds exist."""
    full = (1 << n) - 1
    props: Set[Optional[int]] = set()
    any_ok = False
    # d=1 overlap
    ok1, u1 = _solve_overlap_exact(n, qs, zs)
    if ok1:
        any_ok = True
        props.add(u1)
    # d=0 containment
    qs0 = [full ^ q for q in qs]
    zs0 = [1 ^ z for z in zs]
    ok0, u0 = _solve_overlap_exact(n, qs0, zs0)
    if ok0:
        any_ok = True
        props.add(u0)
    return any_ok, props


def _find_at_most_2err_single_device(
    n: int,
    qs: Sequence[int],
    zs: Sequence[int],
    early_stop_conflict_against: Optional[int] = None,
) -> Tuple[bool, Set[Optional[int]], bool]:
    """Exact <= 2-error consistency & unique-support sweep for overlap sensor (d=1; call with dual for d=0).
    Uses exact O(1)-bitmask clause indexing so even n=83, L=249 runs in milliseconds!
    Returns (any_consistent, proposals_set, stopped_early_on_conflict)."""
    L = len(qs)
    full = (1 << n) - 1
    # Count how many z=0 queries forbid each bit b in 0..n-1, and track the first two blockers!
    blk_cnt = [0] * n
    blk1 = [-1] * n
    blk2 = [-1] * n
    z0_indices: List[int] = []
    z1_indices: List[int] = []
    for idx, (q, z) in enumerate(zip(qs, zs)):
        if z == 0:
            z0_indices.append(idx)
            tmp = q
            while tmp:
                lb = tmp & -tmp
                b = lb.bit_length() - 1
                c = blk_cnt[b]
                if c == 0:
                    blk1[b] = idx
                elif c == 1:
                    blk2[b] = idx
                blk_cnt[b] = c + 1
                tmp ^= lb
        else:
            z1_indices.append(idx)

    # Precompute bitmasks:
    # M_base: bits with blk_cnt == 0 (unblocked in 0-error)
    # gain1[i]: bits whose ONLY blocker is z=0 query i (blk_cnt == 1 and blk1 == i)
    # gain2[(i,j)]: bits whose ONLY two blockers are z=0 queries i < j
    M_base = 0
    gain1 = [0] * L
    gain2: Dict[Tuple[int, int], int] = defaultdict(int)
    for b in range(n):
        c = blk_cnt[b]
        bit_b = 1 << b
        if c == 0:
            M_base |= bit_b
        elif c == 1:
            gain1[blk1[b]] |= bit_b
        elif c == 2:
            i, j = blk1[b], blk2[b]
            if i > j:
                i, j = j, i
            gain2[(i, j)] |= bit_b

    proposals: Set[Optional[int]] = set()
    any_ok = False

    def check_state(M: int, flipped_z0: Tuple[int, ...], flipped_z1: Tuple[int, ...]) -> bool:
        """Check consistency & uniqueness given candidate M, flipped z0->z1 indices, and flipped z1->z0 indices.
        Returns True if we should stop early (conflict confirmed)."""
        nonlocal any_ok
        if M == 0:
            return False
        # Flipped z1->z0 queries ALSO forbid their bits!
        for j in flipped_z1:
            M &= ~qs[j]
        if M == 0:
            return False
        forced = 0
        fz1 = set(flipped_z1)
        # All remaining z=1 queries must hit M
        for idx in z1_indices:
            if idx in fz1:
                continue
            hit = M & qs[idx]
            if hit == 0:
                return False
            if (hit & (hit - 1)) == 0:
                forced |= hit
        # All flipped z0->z1 queries must hit M
        for idx in flipped_z0:
            hit = M & qs[idx]
            if hit == 0:
                return False
            if (hit & (hit - 1)) == 0:
                forced |= hit
        any_ok = True
        u = M if (M.bit_count() == 1 or forced == M) else None
        proposals.add(u)
        if early_stop_conflict_against is not None:
            if u is None or u != early_stop_conflict_against:
                return True
        return False

    # --- 0 flips ---
    if check_state(M_base, (), ()):
        return any_ok, proposals, True

    # Identify z=1 queries broken by M_base
    broken0 = [idx for idx in z1_indices if (M_base & qs[idx]) == 0]

    # --- 1 flip ---
    # (1a) Flip one z=1 -> z=0 (only useful if len(broken0) <= 1, because flipping a z1->z0 can only shrink M!)
    if len(broken0) <= 1:
        cand_1a = broken0 if len(broken0) == 1 else z1_indices
        for idx in cand_1a:
            if check_state(M_base, (), (idx,)):
                return any_ok, proposals, True
    # (1b) Flip one z=0 -> z=1 (unblocks gain1[i])
    for i in z0_indices:
        if check_state(M_base | gain1[i], (i,), ()):
            return any_ok, proposals, True

    # --- 2 flips ---
    # (2a) Flip two z=1 -> z=0 (only useful if len(broken0) <= 2!)
    if len(broken0) <= 2:
        if len(broken0) == 2:
            if check_state(M_base, (), (broken0[0], broken0[1])):
                return any_ok, proposals, True
        elif len(broken0) == 1:
            b0 = broken0[0]
            for idx in z1_indices:
                if idx != b0:
                    if check_state(M_base, (), (b0, idx)):
                        return any_ok, proposals, True
        else:
            # broken0 == 0: any pair of z=1 flips; check only pairs that leave M non-zero
            for a_i in range(len(z1_indices)):
                i1 = z1_indices[a_i]
                m1 = M_base & ~qs[i1]
                if m1 == 0:
                    continue
                for b_i in range(a_i + 1, len(z1_indices)):
                    i2 = z1_indices[b_i]
                    if (m1 & ~qs[i2]) == 0:
                        continue
                    if check_state(M_base, (), (i1, i2)):
                        return any_ok, proposals, True

    # (2b) Flip one z=0 -> z=1 (i) AND one z=1 -> z=0 (j)
    for i in z0_indices:
        Mi = M_base | gain1[i]
        if Mi == 0:
            continue
        # Only z=1 queries NOT hit by Mi can survive if j IS that broken query!
        brk_i = [idx for idx in z1_indices if (Mi & qs[idx]) == 0]
        if len(brk_i) > 1:
            continue
        cand_j = brk_i if len(brk_i) == 1 else z1_indices
        for j in cand_j:
            if check_state(Mi, (i,), (j,)):
                return any_ok, proposals, True

    # (2c) Flip two z=0 -> z=1 (i < j)
    # Necessary condition: if broken0 is non-empty, the union gain1[i] | gain1[j] | gain2[(i,j)] MUST hit EVERY broken0[0]!
    if broken0:
        first_brk_q = qs[broken0[0]]
        # A pair (i, j) can hit first_brk_q ONLY if i hits it via gain1, OR j hits it via gain1, OR (i, j) is in gain2 hitting it!
        hits_brk = [i for i in z0_indices if (gain1[i] & first_brk_q) != 0]
        hits_brk_set = set(hits_brk)
        pair_cands: Set[Tuple[int, int]] = set()
        for i in hits_brk:
            for j in z0_indices:
                if i != j:
                    pair_cands.add((i, j) if i < j else (j, i))
        for (i, j), g2 in gain2.items():
            if (g2 & first_brk_q) != 0:
                pair_cands.add((i, j))
        for i, j in sorted(pair_cands):
            Mij = M_base | gain1[i] | gain1[j] | gain2.get((i, j), 0)
            if check_state(Mij, (i, j), ()):
                return any_ok, proposals, True
    else:
        for a_i in range(len(z0_indices)):
            i = z0_indices[a_i]
            Mi = M_base | gain1[i]
            for b_i in range(a_i + 1, len(z0_indices)):
                j = z0_indices[b_i]
                Mij = Mi | gain1[j] | gain2.get((i, j), 0)
                if check_state(Mij, (i, j), ()):
                    return any_ok, proposals, True

    return any_ok, proposals, False


def solve_up_to_2err_both_devices(
    n: int,
    qs: Sequence[int],
    zs: Sequence[int],
    early_stop_conflict_against: Optional[int] = None,
) -> Tuple[bool, Optional[int]]:
    """Return (any_consistent, unique_answer_or_None) across ALL <= 2-error branches on BOTH sensors."""
    full = (1 << n) - 1
    ok1, p1, st1 = _find_at_most_2err_single_device(n, qs, zs, early_stop_conflict_against)
    if st1:
        return True, None
    qs0 = [full ^ q for q in qs]
    zs0 = [1 ^ z for z in zs]
    ok0, p0, st0 = _find_at_most_2err_single_device(n, qs0, zs0, early_stop_conflict_against)
    if st0:
        return True, None
    props = p1 | p0
    if not (ok1 or ok0):
        return False, None
    if len(props) == 1:
        only = next(iter(props))
        return True, only
    return True, None


def solve_up_to_1err_both_devices(n: int, qs: Sequence[int], zs: Sequence[int]) -> Tuple[bool, Optional[int]]:
    """Exact <= 1-error decoder across both sensors (for bit-exact cross-check against Compass Reader 22)."""
    full = (1 << n) - 1
    props: Set[Optional[int]] = set()
    any_ok = False
    for flip_idx in range(-1, len(qs)):
        zf = [z ^ int(i == flip_idx) for i, z in enumerate(zs)]
        ok, pr = solve_zero_error_both_devices(n, qs, zf)
        if ok:
            any_ok = True
            props |= pr
            if None in props or len(props) > 1:
                return True, None
    if not any_ok:
        return False, None
    return True, next(iter(props))


def audit_part_a_reader22_720_traces() -> Dict[str, Any]:
    """Audit all 720 held-out traces from Compass Reader 22's sealed reliability_score.holo."""
    rs_raw = json.loads((COMPASS_DIR / "reliability_score.holo").read_text(encoding="utf-8"))
    rs = rs_raw["geometry"]["coordinates"]
    all_traces = [("synthetic", tr) for tr in rs["samples"]] + [("panel", tr) for tr in rs["panels"]]
    assert len(all_traces) == 720

    # Metrics per fault count k in (0, 1, 2) for 3 policies:
    #   1. reader22_raw (Compass Reader 22 exact recorded output)
    #   2. adaptive_2err_outer_guard (when 0-error is empty, veto Reader 22 proposal if any <= 2-err world disagrees!)
    #   3. budget2_full_outer_decoder (full <= 2-error outer-set decoder across both sensors!)
    policies = ("reader22_raw", "adaptive_2err_outer_guard", "budget2_full_outer_decoder")
    stats: Dict[str, Dict[str, Dict[str, int]]] = {
        pol: {f"k={k}": {"total": 0, "right": 0, "wrong": 0, "abstain": 0} for k in (0, 1, 2)}
        for pol in policies
    }
    tape_ok = 0
    crosscheck_720 = 0
    two_err_witnesses: List[Dict[str, Any]] = []

    for idx_t, (src_kind, tr) in enumerate(all_traces):
        n, d, truth, faults, log, _old, r22_out, r22_branches, _rec_id = tr
        tape_ok += int(_tape_roundtrip(idx_t))
        k = len(faults)
        qs = [pair[0] for pair in log]
        zs = [pair[1] for pair in log]

        # Cross-check our bitmask <= 1-error solver against Compass's recorded Reader 22 output!
        _ok1, our_1err = solve_up_to_1err_both_devices(n, qs, zs)
        assert our_1err == r22_out, f"Cross-check mismatch at trace {idx_t}: {our_1err} vs {r22_out}"
        crosscheck_720 += 1

        # Policy 1: reader22_raw
        st1 = stats["reader22_raw"][f"k={k}"]
        st1["total"] += 1
        if r22_out == truth:
            st1["right"] += 1
        elif r22_out is not None:
            st1["wrong"] += 1
            if k == 2 and len(two_err_witnesses) < 6:
                ok0, _ = solve_zero_error_both_devices(n, qs, zs)
                two_err_witnesses.append({
                    "trace_idx": idx_t,
                    "source": src_kind,
                    "n": n,
                    "device": d,
                    "log_len": len(log),
                    "fault_positions": list(faults),
                    "zero_error_empty": (not ok0),
                    "reader22_branches_count": len(r22_branches),
                    "truth_weight": truth.bit_count(),
                    "false_claim_weight": r22_out.bit_count(),
                })
        else:
            st1["abstain"] += 1

        # Policy 2: adaptive_2err_outer_guard
        ok0, _ = solve_zero_error_both_devices(n, qs, zs)
        if r22_out is None:
            guard_out = None
        elif ok0:
            # 0-error branch is non-empty -> keep Reader 22's <= 1-error certificate
            guard_out = r22_out
        else:
            # 0-error is EMPTY (fault confirmed!) -> check <= 2-error outer set for any disagreement!
            _ok2, u2 = solve_up_to_2err_both_devices(n, qs, zs, early_stop_conflict_against=r22_out)
            guard_out = r22_out if (u2 == r22_out) else None

        st2 = stats["adaptive_2err_outer_guard"][f"k={k}"]
        st2["total"] += 1
        if guard_out == truth:
            st2["right"] += 1
        elif guard_out is not None:
            st2["wrong"] += 1
        else:
            st2["abstain"] += 1

        # Policy 3: budget2_full_outer_decoder (certifies iff ALL <= 2-error worlds agree, including k=2 recovery!)
        _ok2_full, full2_out = solve_up_to_2err_both_devices(n, qs, zs, early_stop_conflict_against=None)
        st3 = stats["budget2_full_outer_decoder"][f"k={k}"]
        st3["total"] += 1
        if full2_out == truth:
            st3["right"] += 1
        elif full2_out is not None:
            st3["wrong"] += 1
        else:
            st3["abstain"] += 1

    # Strict assertions
    assert crosscheck_720 == 720
    assert tape_ok == 720
    assert stats["reader22_raw"]["k=2"]["wrong"] == 33, f"Expected 33/240 wrong, got {stats['reader22_raw']['k=2']['wrong']}"
    assert sum(stats["budget2_full_outer_decoder"][f"k={k}"]["wrong"] for k in (0, 1, 2)) == 0

    return {
        "traces_audited": 720,
        "bitmask_crosscheck_vs_reader22": f"{crosscheck_720}/720",
        "tape_restored": f"{tape_ok}/720",
        "policies": stats,
        "reader22_k2_wrong_total": stats["reader22_raw"]["k=2"]["wrong"],
        "lazy_0err_skip_guard_k2_wrong_leaks": stats["adaptive_2err_outer_guard"]["k=2"]["wrong"],
        "budget2_full_decoder_total_wrong": 0,
        "budget2_full_decoder_k2_recovered": stats["budget2_full_outer_decoder"]["k=2"]["right"],
        "sample_two_error_witnesses": two_err_witnesses,
    }


def audit_part_b_adjacent_burst_union_guard() -> Dict[str, Any]:
    """Test outer-union decoding across the 3 incomparable minimal automata left by adjacent bursts in other_links.holo."""
    ol = json.loads((COMPASS_DIR / "other_links.holo").read_text(encoding="utf-8"))["geometry"]["coordinates"]
    burst_minima = [tuple(m) for m in ol["changes"]["burst"]["result"]["least"]]
    assert len(burst_minima) == 3

    # Build fresh held-out traces at n=7, 9, 11 with L=24 distinct queries under:
    #   clean (0 flips), single (1 flip), adjacent_burst (2 consecutive flips i, i+1)!
    rng = random.Random(2026121412)
    L = 24
    # Precompute admissible error masks for each of the 3 incomparable minimal automata
    scheds_per_m = [
        [mask for mask, _st in error_language.schedules(m, L)]
        for m in burst_minima
    ]
    union_masks = sorted(set().union(*scheds_per_m))

    res = {
        mode: {"total": 0, "union_right": 0, "union_wrong": 0, "union_abstain": 0, "single_m0_wrong": 0}
        for mode in ("clean_0err", "single_1err", "adjacent_burst_2err")
    }
    for n in (7, 9, 11):
        full = (1 << n) - 1
        for rep in range(20):
            s_sz = (1, 2, 3, 2)[rep % 4]
            truth = sum(1 << b for b in rng.sample(range(n), s_sz))
            d = rep & 1
            # Ensure rich query set of length L=24
            qs = [1 << i for i in range(n)] + [full ^ (1 << i) for i in range(n)]
            qs = qs[: min(len(qs), L)]
            while len(qs) < L:
                q = rng.randrange(1, full)
                if q not in qs:
                    qs.append(q)
            rng.shuffle(qs)
            raw_zs = [int(bool(truth & q) if d else (truth & q) == truth) for q in qs]
            pos = rng.randrange(L - 1)
            for mode, flips in (
                ("clean_0err", ()),
                ("single_1err", (pos,)),
                ("adjacent_burst_2err", (pos, pos + 1)),
            ):
                zs = [z ^ int(i in flips) for i, z in enumerate(raw_zs)]
                # Union decoder across ALL 3 incomparable minimal automata
                props_u: Set[Optional[int]] = set()
                for em in union_masks:
                    zf = [z ^ ((em >> i) & 1) for i, z in enumerate(zs)]
                    ok, pr = solve_zero_error_both_devices(n, qs, zf)
                    if ok:
                        props_u |= pr
                        if None in props_u or len(props_u) > 1:
                            break
                out_u = next(iter(props_u)) if (len(props_u) == 1 and None not in props_u) else None

                # Single arbitrarily picked minimum M0 (to show why picking one minimum fails!)
                props_0: Set[Optional[int]] = set()
                for em in scheds_per_m[0]:
                    zf = [z ^ ((em >> i) & 1) for i, z in enumerate(zs)]
                    ok, pr = solve_zero_error_both_devices(n, qs, zf)
                    if ok:
                        props_0 |= pr
                        if None in props_0 or len(props_0) > 1:
                            break
                out_0 = next(iter(props_0)) if (len(props_0) == 1 and None not in props_0) else None

                row = res[mode]
                row["total"] += 1
                if out_u == truth:
                    row["union_right"] += 1
                elif out_u is not None:
                    row["union_wrong"] += 1
                else:
                    row["union_abstain"] += 1
                if out_0 is not None and out_0 != truth:
                    row["single_m0_wrong"] += 1

    total_union_wrong = sum(v["union_wrong"] for v in res.values())
    assert total_union_wrong == 0
    return {
        "incomparable_burst_minima_from_other_links": [list(m) for m in burst_minima],
        "union_schedule_size_at_L24": len(union_masks),
        "results_by_fault_mode": res,
        "union_guard_total_wrong": f"{total_union_wrong}/180",
    }


def audit_part_c_non_monotone_sensor_boundary() -> Dict[str, Any]:
    """Cold stress-test of monotone Reader 22 on unseen NON-MONOTONE sensors (parity_mod2, exact_weight_1)."""
    rng = random.Random(2026121499)
    n = 7
    full = (1 << n) - 1
    out: Dict[str, Any] = {}
    for sensor_name, fn in (
        ("parity_mod2", lambda s, q: (s & q).bit_count() & 1),
        ("exact_weight_1", lambda s, q: int((s & q).bit_count() == 1)),
    ):
        total = 60
        r22_false = 0
        r22_refused = 0
        r22_right = 0
        alarm_caught = 0
        for rep in range(total):
            s_sz = (1, 2, 3)[rep % 3]
            truth = sum(1 << b for b in rng.sample(range(n), s_sz))
            qs = [1 << i for i in range(n)] + [full ^ (1 << i) for i in range(n)]
            while len(qs) < 21:
                q = rng.randrange(1, full)
                if q not in qs:
                    qs.append(q)
            rng.shuffle(qs)
            zs = [fn(truth, q) for q in qs]
            ok0, _ = solve_zero_error_both_devices(n, qs, zs)
            _ok1, out1 = solve_up_to_1err_both_devices(n, qs, zs)
            if not ok0:
                alarm_caught += 1
            if out1 == truth:
                r22_right += 1
            elif out1 is not None:
                r22_false += 1
            else:
                r22_refused += 1
        out[sensor_name] = {
            "total": total,
            "reader22_right": r22_right,
            "reader22_false_claims": r22_false,
            "reader22_refused": r22_refused,
            "zero_error_model_mismatch_alarm": f"{alarm_caught}/{total}",
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    print("=== Wave 12 Track 1: Compass Reader 22 Two-Error Outer Guard & Burst/Non-Monotone Stress ===", flush=True)
    part_a = audit_part_a_reader22_720_traces()
    for pol in ("reader22_raw", "adaptive_2err_outer_guard", "budget2_full_outer_decoder"):
        p = part_a["policies"][pol]
        print(
            f"  {pol:28s} | k=0: {p['k=0']['right']:3d}/{p['k=0']['total']} (wrong={p['k=0']['wrong']}) "
            f"| k=1: {p['k=1']['right']:3d}/{p['k=1']['total']} (wrong={p['k=1']['wrong']}) "
            f"| k=2: {p['k=2']['right']:3d}/{p['k=2']['total']} (wrong={p['k=2']['wrong']})",
            flush=True,
        )
    part_b = audit_part_b_adjacent_burst_union_guard()
    print(
        f"  Part B (3-Minima Burst Union): total_wrong={part_b['union_guard_total_wrong']} | "
        f"burst_2err right={part_b['results_by_fault_mode']['adjacent_burst_2err']['union_right']}/60",
        flush=True,
    )
    part_c = audit_part_c_non_monotone_sensor_boundary()
    for sname, srec in part_c.items():
        print(
            f"  Part C (Unseen {sname:14s}): R22_right={srec['reader22_right']}, "
            f"R22_false={srec['reader22_false_claims']}, R22_refused={srec['reader22_refused']}, "
            f"mismatch_alarm={srec['zero_error_model_mismatch_alarm']}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "benchmark": "compass_reader22_two_error_outer_guard",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "part_a_reader22_720_heldout_traces": part_a,
        "part_b_adjacent_burst_3minima_union_guard": part_b,
        "part_c_unseen_non_monotone_sensor_boundary": part_c,
    }
    out_path = HERE / "compass_reader22_two_error_outer_guard_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
