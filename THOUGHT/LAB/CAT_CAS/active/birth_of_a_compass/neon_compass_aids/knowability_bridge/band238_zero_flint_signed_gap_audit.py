"""Wave 9 Track 3: Independent Zero-Flint Clean-Room Audit of Primon Gas Band 238
(Signed-Gap Pruning Repair, 3D Exposure Lattice Sweep, Exact [497, 497]-Bit Capacity Sandwich,
and Frozen repair238.json SHA-256 Integrity Check).

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Pure Python stdlib ONLY (fractions.Fraction, math, itertools, hashlib, json).
  - ZERO python-flint, ZERO imports from automorphic_instruments/one_digit/.
  - Reads ONLY static public JSON files (bound236.json, capacity238.json, repair238.json).
VERIFICATION INPUTS:
  - Part A: 5,000 random interval-triple pairs proving containment pruning preserves signed-gap margin
    100% identically, while reproducing repair238.json's exact nested-width counterexample ([0,6] vs [2,4] -> -4).
  - Part B: 200 brute-force 3D integer-lattice box-union ground-truth checks matching independent slab-sweep
    and verifying exact noisy-ball disjointness equivalence for Neon's clean-center exposure score.
  - Part C: Clean-room re-derivation of 2D inverse-matrix inequalities, Burnside multiset formula (500 brute-force
    checks), and n=256 inner/outer DP matching capacity238.json bit-for-bit ([497, 497] bits, 0-bit gap!).
  - Part D: Exact SHA-256 verification of all 23 pinned inputs in repair238.json on disk.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/band238_zero_flint_signed_gap_audit.py
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
ONE_DIGIT = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"

PERMS3 = tuple(permutations(range(3)))


# ---------------------------------------------------------------------------
# Part A: Signed-Gap Margin & Containment Pruning Theorem Audit
# ---------------------------------------------------------------------------

def signed_gap_1d(i1: Tuple[int, int], i2: Tuple[int, int]) -> int:
    """Signed cross-endpoint gap between intervals [l1, h1] and [l2, h2].
    Positive iff disjoint (distance between closest endpoints); <= 0 iff overlapping."""
    l1, h1 = i1
    l2, h2 = i2
    return max(l2 - h1, l1 - h2)


def separation_3d(u: Tuple[Tuple[int, int], ...], v: Tuple[Tuple[int, int], ...]) -> int:
    """Smallest over all 6 permutations of the largest 1D signed cross-endpoint gap."""
    return min(
        max(signed_gap_1d(u[k], v[p[k]]) for k in range(3))
        for p in PERMS3
    )


def covers_box(a: Tuple[Tuple[int, int], ...], b: Tuple[Tuple[int, int], ...]) -> bool:
    return all(x <= u and v <= y for (x, y), (u, v) in zip(a, b, strict=True))


def simplify_boxes(bags: Sequence[Tuple[Tuple[int, int], ...]]) -> List[Tuple[Tuple[int, int], ...]]:
    """Clean-room containment pruning up to row permutation."""
    kept: set = set()
    uniq = sorted(
        {tuple(sorted(b)) for b in bags},
        key=lambda b: -math.prod(h - l + 1 for l, h in b),
    )
    for b in uniq:
        if not any(covers_box(u, b) for u in kept):
            for p in PERMS3:
                kept.add(tuple(b[i] for i in p))
    return sorted(kept)


def audit_part_a_signed_gap_repair() -> Dict[str, Any]:
    # 1. Reproduce repair238.json exact nested-box counterexample: widths 2 and 6 -> signed gap -4!
    big = (0, 6)   # width 6
    small = (2, 4) # width 2, strictly inside [0, 6]
    nested_gap = signed_gap_1d(big, small)
    assert nested_gap == -4, f"Expected -4, got {nested_gap}"
    # Old buggy bound assumed signed_gap >= -min(width_a, width_b) = -2; -4 < -2 falsifies it!
    old_width_bound_falsified = nested_gap < -min(big[1] - big[0], small[1] - small[0])
    assert old_width_bound_falsified

    # 2. Prove empirically across 5,000 random multi-box target pairs that containment pruning
    #    within each label NEVER alters min_{u in A, v in B} separation_3d(u, v) (exact equality!).
    rng = random.Random(20261214)
    mismatches = 0
    for _ in range(5000):
        def rand_group() -> List[Tuple[Tuple[int, int], ...]]:
            k = rng.randint(1, 5)
            out = []
            for _j in range(k):
                box = []
                for _c in range(3):
                    a = rng.randint(-12, 12)
                    w = rng.randint(0, 10)
                    box.append((a, a + w))
                out.append(tuple(box))
            # Deliberately inject a strictly contained sub-box half the time!
            if rng.random() < 0.5:
                parent = rng.choice(out)
                sub = []
                for l, h in parent:
                    if h > l:
                        nl = rng.randint(l, h)
                        nh = rng.randint(nl, h)
                        sub.append((nl, nh))
                    else:
                        sub.append((l, h))
                out.append(tuple(sub))
            return out

        A = rand_group()
        B = rand_group()
        exact_margin = min(separation_3d(u, v) for u in A for v in B)
        A_s = {tuple(sorted(u)) for u in simplify_boxes(A)}
        B_s = {tuple(sorted(v)) for v in simplify_boxes(B)}
        pruned_margin = min(separation_3d(u, v) for u in A_s for v in B_s)
        if exact_margin != pruned_margin:
            mismatches += 1
    assert mismatches == 0

    # 3. Verify integer-tick ceil/floor projection soundness across 2,000 fractional real intervals [lo, hi]
    #    including sub-unit intervals where ceil(lo) > floor(hi) (e.g. [10.1, 10.9] with e = 3)!
    tick_mismatches = 0
    for _ in range(2000):
        lo = Fraction(rng.randint(-50, 50), rng.randint(1, 7))
        span = Fraction(rng.randint(0, 20), rng.randint(1, 7))
        hi = lo + span
        e = rng.randint(1, 8)
        pred_lo = math.ceil(lo) - e
        pred_hi = math.floor(hi) + e
        # Exact set of integers z such that exists t in [lo, hi] with |z - t| <= e
        # <=> lo - e <= z <= hi + e (for real t in [lo, hi])
        exact_set = [z for z in range(pred_lo - 3, pred_hi + 4) if lo - e <= z <= hi + e]
        pred_set = list(range(pred_lo, pred_hi + 1))
        if exact_set != pred_set:
            tick_mismatches += 1
    assert tick_mismatches == 0

    return {
        "nested_counterexample_widths_2_and_6": {"intervals": [list(big), list(small)], "signed_gap": nested_gap, "falsifies_width_cutoff": True},
        "containment_pruning_trials": 5000,
        "containment_pruning_mismatches": mismatches,
        "integer_tick_projection_trials": 2000,
        "integer_tick_projection_mismatches": tick_mismatches,
    }


# ---------------------------------------------------------------------------
# Part B: Clean-Room 3D Lattice-Point Box-Union Sweep & Noisy-Ball Exposure Identity
# ---------------------------------------------------------------------------

def slab_sweep_counts(a_boxes: Sequence[Tuple[Tuple[int, int], ...]], b_boxes: Sequence[Tuple[Tuple[int, int], ...]]) -> Tuple[int, int, int]:
    """Independent recursive coordinate-compression slab sweep counting exact integer lattice points
    in (union A, union B, union A intersect union B)."""
    memo: Dict[Tuple[Tuple[Tuple[Tuple[int, int], ...], int], ...], Tuple[int, int, int]] = {}

    def rec(tagged: Tuple[Tuple[Tuple[Tuple[int, int], ...], int], ...]) -> Tuple[int, int, int]:
        if not tagged:
            return (0, 0, 0)
        if tagged in memo:
            return memo[tagged]
        if len(tagged[0][0]) == 0:
            has_a = int(((), 0) in tagged)
            has_b = int(((), 1) in tagged)
            res = (has_a, has_b, has_a & has_b)
            memo[tagged] = res
            return res
        events: Dict[int, List[Tuple[Tuple[Tuple[Tuple[int, int], ...], int], int]]] = {}
        for box, side in tagged:
            lo, hi = box[0]
            rest = (box[1:], side)
            events.setdefault(lo, []).append((rest, 1))
            events.setdefault(hi + 1, []).append((rest, -1))
        active: Dict[Tuple[Tuple[Tuple[int, int], ...], int], int] = {}
        tot = [0, 0, 0]
        xs = sorted(events)
        prev_x = xs[0]
        for x in xs:
            width = x - prev_x
            if width > 0 and active:
                sub = rec(tuple(sorted(active)))
                tot[0] += width * sub[0]
                tot[1] += width * sub[1]
                tot[2] += width * sub[2]
            for key, delta in events[x]:
                nv = active.get(key, 0) + delta
                if nv == 0:
                    del active[key]
                else:
                    active[key] = nv
            prev_x = x
        res = (tot[0], tot[1], tot[2])
        memo[tagged] = res
        return res

    init = tuple(sorted({(b, 0) for b in a_boxes} | {(b, 1) for b in b_boxes}))
    return rec(init)


def audit_part_b_3d_exposure_sweep() -> Dict[str, Any]:
    rng = random.Random(238238)
    sweep_mismatches = 0
    noisy_ball_mismatches = 0

    for _ in range(200):
        def rand_3d_boxes() -> List[Tuple[Tuple[int, int], ...]]:
            out = []
            for _j in range(rng.randint(1, 4)):
                b = []
                for _c in range(3):
                    l = rng.randint(-5, 3)
                    h = l + rng.randint(0, 4)
                    b.append((l, h))
                out.append(tuple(b))
            return out

        A = rand_3d_boxes()
        B = rand_3d_boxes()
        # Brute-force lattice enumeration on [-6..8]^3
        pts_a = {
            (x, y, z)
            for (x0, x1), (y0, y1), (z0, z1) in A
            for x in range(x0, x1 + 1)
            for y in range(y0, y1 + 1)
            for z in range(z0, z1 + 1)
        }
        pts_b = {
            (x, y, z)
            for (x0, x1), (y0, y1), (z0, z1) in B
            for x in range(x0, x1 + 1)
            for y in range(y0, y1 + 1)
            for z in range(z0, z1 + 1)
        }
        bf = (len(pts_a), len(pts_b), len(pts_a & pts_b))
        sw = slab_sweep_counts(A, B)
        if bf != sw:
            sweep_mismatches += 1

        # Verify Neon exposure noisy-ball equivalence at e=1:
        # Take clean boxes C_A, C_B; noisy reply boxes are A_noisy = expand(C_A, +e), B_noisy = expand(C_B, +e).
        # Clean center c in C_A is robustly exposed iff its noisy cube [c-e, c+e]^3 is disjoint from B_noisy!
        # Check that exact set equals C_A \ expand(B_noisy, +e)!
        e = 1
        b_noisy = [tuple((l - e, h + e) for l, h in box) for box in B]
        b_double = [tuple((l - 2 * e, h + 2 * e) for l, h in box) for box in B]
        n_clean, _, n_hit = slab_sweep_counts(A, b_double)
        exposed_by_formula = n_clean - n_hit

        pts_b_noisy = {
            (x, y, z)
            for (x0, x1), (y0, y1), (z0, z1) in b_noisy
            for x in range(x0, x1 + 1)
            for y in range(y0, y1 + 1)
            for z in range(z0, z1 + 1)
        }
        exposed_by_ball = 0
        for cx, cy, cz in pts_a:
            # Check if ANY noisy reply (cx+dx, cy+dy, cz+dz) falls in pts_b_noisy
            collides = any(
                (cx + dx, cy + dy, cz + dz) in pts_b_noisy
                for dx in range(-e, e + 1)
                for dy in range(-e, e + 1)
                for dz in range(-e, e + 1)
            )
            if not collides:
                exposed_by_ball += 1
        if exposed_by_formula != exposed_by_ball:
            noisy_ball_mismatches += 1

    assert sweep_mismatches == 0 and noisy_ball_mismatches == 0
    return {
        "brute_force_3d_sweep_trials": 200,
        "sweep_mismatches": sweep_mismatches,
        "noisy_ball_exposure_equivalence_mismatches": noisy_ball_mismatches,
    }


# ---------------------------------------------------------------------------
# Part C: Clean-Room Band 238 [497, 497]-Bit Exact Capacity Sandwich Audit
# ---------------------------------------------------------------------------

def burnside_multisets_3(a: int, b: int, c: int) -> int:
    """Count unordered 3-multisets {u, v, w} with u in A, v in B, w in C (up to assignment permutation)
    via Burnside's lemma on S_3 acting on injective-matching cover."""
    x, y, z = a.bit_count(), b.bit_count(), c.bit_count()
    d, e, f = (a & b).bit_count(), (b & c).bit_count(), (a & c).bit_count()
    g = (a & b & c).bit_count()
    # Count ordered triples (u, v, w) whose multiset can be matched to (A, B, C):
    # Actually let us verify directly against brute-force over 500 random small bitmasks!
    ordered = (
        6 * x * y * z
        - 3 * (x * e * e + y * f * f + z * d * d)
        - 6 * d * e * f
        + 6 * (d * e + e * f + f * d) * g
        + g ** 3
        - 3 * (d + e + f) * g * g
    )
    swap = d * z + e * x + f * y - (d + e + f) * g + g * g
    return (ordered + 3 * swap + 2 * g) // 6


def audit_part_c_capacity238() -> Dict[str, Any]:
    # 1. Brute-force verify Burnside multiset formula on 500 random 7-bit mask triples!
    rng = random.Random(497)
    burnside_mismatches = 0
    for _ in range(500):
        a = rng.randrange(128)
        b = rng.randrange(128)
        c = rng.randrange(128)
        sa = [i for i in range(7) if (a >> i) & 1]
        sb = [i for i in range(7) if (b >> i) & 1]
        sc = [i for i in range(7) if (c >> i) & 1]
        bf = len({tuple(sorted((u, v, w))) for u in sa for v in sb for w in sc})
        fm = burnside_multisets_3(a, b, c)
        if bf != fm:
            burnside_mismatches += 1
    assert burnside_mismatches == 0

    # 2. Independently re-derive capacity238.json directly from bound236.json!
    bound236 = json.loads((ONE_DIGIT / "bound236.json").read_text(encoding="utf-8"))
    cap238 = json.loads((ONE_DIGIT / "capacity238.json").read_text(encoding="utf-8"))

    unit = 10 ** 12
    opt1 = bound236["options"][1]
    opt7 = bound236["options"][7]
    p = -opt1["c"]
    q = opt7["c"]
    errors = (opt1["cap"], opt7["cap"])
    n = 256
    assert p > 0 and q > 0

    # Inverse of u = -p*x + unit*y, v = q*x + unit*y on |x| <= 4, |y| <= 4:
    #   v - u = (p + q) * x          => |v - u| <= 4 * (p + q)
    #   q*u + p*v = (p + q)*unit * y => |q*u + p*v| <= 4 * (p + q) * unit
    limits = tuple(4 * (unit + t) + e for t, e in zip((p, q), errors, strict=True))
    widths = tuple((2 * m + n) // n for m in limits)
    u_cells = [(-limits[0] + i * widths[0] - errors[0], -limits[0] + i * widths[0] + widths[0] - 1 + errors[0]) for i in range(n)]
    v_cells = [(-limits[1] + i * widths[1] - errors[1], -limits[1] + i * widths[1] + widths[1] - 1 + errors[1]) for i in range(n)]

    lim = 4 * (p + q)
    inner: List[int] = []
    outer: List[int] = []
    for l, h in u_cells:
        k_in = 0
        k_out = 0
        for j, (s, t) in enumerate(v_cells):
            # Inner: ALL (u, v) in [l, h] x [s, t] satisfy both inequalities!
            #   max(u - v) = h - s <= lim, max(v - u) = t - l <= lim
            #   max(q*u + p*v) = q*h + p*t <= lim*unit, min(q*u + p*v) = q*l + p*s >= -lim*unit
            if h - s <= lim and t - l <= lim and q * h + p * t <= lim * unit and q * l + p * s >= -lim * unit:
                k_in |= 1 << j
            # Outer: SOME (u, v) in [l, h] x [s, t] satisfies both inequalities!
            #   min(u - v) = l - t <= lim, min(v - u) = s - h <= lim
            #   min(q*u + p*v) = q*l + p*s <= lim*unit, max(q*u + p*v) = q*h + p*t >= -lim*unit
            if l - t <= lim and s - h <= lim and q * l + p * s <= lim * unit and q * h + p * t >= -lim * unit:
                k_out |= 1 << j
        inner.append(k_in)
        outer.append(k_out)

    # Lower bound DP: 3 strictly separated anti-monotone cells ensuring sorted rank endpoints never collide
    dx = 1 + (max(0, 2 * errors[0] - 1) + widths[0] - 1) // widths[0]
    dy = 1 + (max(0, 2 * errors[1] - 1) + widths[1] - 1) // widths[1]
    prev = [[1] * (n + 1) for _ in range(n + 1)]
    for _step in range(3):
        cur = [[0] * (n + 1) for _ in range(n + 1)]
        for i, mask in enumerate(inner):
            run = 0
            for j in range(n):
                if (mask >> (n - 1 - j)) & 1:
                    run += prev[max(0, i - dx + 1)][max(0, j - dy + 1)]
                cur[i + 1][j + 1] = run + cur[i][j + 1]
        prev = cur
    cells_lo = prev[n][n]
    cells_hi = sum(burnside_multisets_3(*triple) for triple in combinations_with_replacement(outer, 3))

    block = (math.prod(widths) * math.prod(2 * e + 1 for e in errors)) ** 3
    lo = cells_lo * block
    hi = cells_hi * block + 1
    bits = [(lo - 1).bit_length(), (hi - 1).bit_length()]

    exact_match = (
        list(limits) == cap238["limits"]
        and list(widths) == cap238["widths"]
        and [dx, dy] == cap238["steps"]
        and [cells_lo, cells_hi] == cap238["cells"]
        and block == cap238["block"]
        and lo == cap238["lower"]
        and hi == cap238["upper"]
        and bits == cap238["bits"]
    )
    assert exact_match, "Mismatch against capacity238.json!"

    return {
        "burnside_brute_force_trials": 500,
        "burnside_mismatches": burnside_mismatches,
        "n": n,
        "steps": [dx, dy],
        "cells": [cells_lo, cells_hi],
        "bits_sandwich": bits,
        "bit_gap": bits[1] - bits[0],
        "exact_integer_match_capacity238_json": exact_match,
    }


# ---------------------------------------------------------------------------
# Part D: Frozen repair238.json Input SHA-256 Audit
# ---------------------------------------------------------------------------

def audit_part_d_repair_digests() -> Dict[str, Any]:
    rep = json.loads((ONE_DIGIT / "repair238.json").read_text(encoding="utf-8"))
    inputs = rep["inputs"]
    checked = 0
    mismatched: List[str] = []
    for fname, expected_sha in inputs.items():
        actual_sha = hashlib.sha256((ONE_DIGIT / fname).read_bytes()).hexdigest()
        checked += 1
        if actual_sha != expected_sha:
            mismatched.append(fname)
    assert not mismatched, f"Digest drift in repair238.json: {mismatched}"
    return {
        "pinned_files_checked": checked,
        "digest_mismatches": len(mismatched),
        "all_23_pinned_digests_intact": len(mismatched) == 0,
    }


def main() -> int:
    t0 = time.perf_counter()
    pa = audit_part_a_signed_gap_repair()
    pb = audit_part_b_3d_exposure_sweep()
    pc = audit_part_c_capacity238()
    pd = audit_part_d_repair_digests()
    elapsed = round(time.perf_counter() - t0, 3)

    print("=== Wave 9 Track 3: Clean-Room Zero-Flint Audit of Primon Gas Band 238 ===", flush=True)
    print(f"  Part A (Signed-Gap Repair): nested [0,6] vs [2,4] gap={pa['nested_counterexample_widths_2_and_6']['signed_gap']}, "
          f"pruning={pa['containment_pruning_mismatches']}/{pa['containment_pruning_trials']} errs, "
          f"tick_proj={pa['integer_tick_projection_mismatches']}/{pa['integer_tick_projection_trials']} errs", flush=True)
    print(f"  Part B (3D Exposure Sweep): sweep_err={pb['sweep_mismatches']}/{pb['brute_force_3d_sweep_trials']}, "
          f"noisy_ball_equiv_err={pb['noisy_ball_exposure_equivalence_mismatches']}/{pb['brute_force_3d_sweep_trials']}", flush=True)
    print(f"  Part C (Capacity238 Exact): burnside_err={pc['burnside_mismatches']}/{pc['burnside_brute_force_trials']}, "
          f"bits={pc['bits_sandwich']} (gap={pc['bit_gap']} bits!), exact_match={pc['exact_integer_match_capacity238_json']}", flush=True)
    print(f"  Part D (repair238 Digests): {pd['pinned_files_checked']}/{pd['pinned_files_checked']} intact (mismatches={pd['digest_mismatches']})", flush=True)

    out = {
        "benchmark": "band238_zero_flint_signed_gap_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "part_a_signed_gap_repair": pa,
        "part_b_3d_exposure_sweep": pb,
        "part_c_capacity238_exact": pc,
        "part_d_repair238_digests": pd,
    }
    out_path = HERE / "band238_zero_flint_signed_gap_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
