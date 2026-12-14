"""Independent Zero-Flint Audit of Primon Gas Bands 235 & 236 + Blind Label-Removed 89-Fault Replay
+ EIGEN_BUDDY Paired-Row vs Swapped-Column Fault Test.

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS: Raw frozen JSON artifacts from automorphic_instruments/one_digit/
  (edge235.json, bound235.json, bound236.json, panel235.json, panel236.json) with ZERO imports
  from one_digit/, ZERO flint/arb calls, and ZERO row labels passed into the replay solver.
VERIFICATION INPUTS: Exact rational arithmetic (fractions.Fraction), 45-dps mpmath check, and
  independent EIGEN_BUDDY NativeEigenCoreV2 / CatalyticCoreV2 paired-row vs swapped-column tests.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/band235_236_zero_flint_and_fault_audit.py

Directly answers PRIMONLINK-20261214065116, PRIMONWITNESS-20261214065116, and PRIMONCOST-20261214062400:
  Part A: Zero-flint audit of Band 235 interactive cost (1,601-vertex N=4 odd cycle < 10 ppm)
          and sparse rank-sampling worst case (H=1 displaced midpoint, 7/24 for d=7).
  Part B: Clean-room, label-removed replay of ALL 96 Band 236 `replay` packets (covering all 89
          original bad-link faults!) + ALL 96 fresh `balanced` triples using pure exact integers,
          explicitly separating (i) exact row-association recovery from (ii) direct direction recovery,
          AND independently reproducing Replay 38's exact common-state interval emptiness
          (x <= -0.00391377 vs x >= -0.00337106) without importing common236.py or flint!
  Part C: EIGEN_BUDDY (NativeEigenCoreV2 & CatalyticCoreV2) paired-row vs swapped-column fault test
          showing naive unverified column pairing reverses on 100% of column-rotated catalogues,
          while an unlabelled mixed-projection consistency check vetoes 100% of bad links cleanly.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import sys
import time
from fractions import Fraction as Q
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
LAB = CAT_CAS.parent
ONE_DIGIT = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"

sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.catalytic_core_v2 import CatalyticCoreV2  # noqa: E402

UNIT = 10 ** 12
LOG = 10 ** 14
SHIFT = 949_000_000
SHELL = (-4 * UNIT, 4 * UNIT)
PERMS3 = tuple(itertools.permutations(range(3)))


def _sign(v: int) -> int:
    return 1 if v > 0 else (-1 if v < 0 else 0)


# ---------------------------------------------------------------------------
# Part A: Zero-Flint Audit of Band 235 (edge235: 1601-cycle + H=1 sparse witness)
# ---------------------------------------------------------------------------

def audit_band235_edge() -> Dict[str, Any]:
    edge = json.loads((ONE_DIGIT / "edge235.json").read_text(encoding="utf-8"))
    bound = json.loads((ONE_DIGIT / "bound235.json").read_text(encoding="utf-8"))

    # 1. Rebuild the 1,601-vertex N=4 near-antipodal odd cycle from scratch
    verts = []
    for i in range(1601):
        u, v = (400 - i, 400) if i <= 800 else (-400, 1200 - i)
        s = 1 if (i % 2 == 0) else -1
        x = [-3000 + s * u, -1000 + s * v, 1000 + s * v, 3000 + s * u]
        assert x == sorted(x) and max(abs(t) for t in x) <= 4000
        # Check antipodal midpoint balances (x[k] + x[3-k])
        bal = [x[0] + x[3], x[1] + x[2]]
        assert max(abs(b) for b in bal) == 800
        verts.append(x)

    deltas = [
        max(abs(a + b) for a, b in zip(x, reversed(y)))
        for x, y in zip(verts, verts[1:] + verts[:1])
    ]
    assert deltas == [1] * 1600 + [0]
    assert len(verts) % 2 == 1  # Odd cycle => not 2-colorable!
    r = Q(1, 125)
    L = Q(max(deltas), 1000) * r / (1 - r) ** 2
    cost_q = L / (1 - L)
    cost_u = cost_q * (10 ** 18)
    price = -(-cost_u.numerator // cost_u.denominator)
    exact_match = (price == edge["cycle"]["relative"])
    cost_ppm = float(cost_q * 1_000_000)

    # 2. Sparse rank-sampling single-displaced-midpoint check (N=48, K=24 ranks, H=1 informative rank)
    ea, eb = [rd["x"]["high"]["ceiling"] * 10 ** 6 for rd in bound["readers"]]
    tol = ea + eb
    n, h = 48, 8 * UNIT // 100
    k_ranks = n // 2
    active_counts = []
    for j in range(k_ranks):
        base = [round(Q(4 * UNIT * (2 * i + 1 - n), n)) for i in range(n)]
        vals = [val + (h if min(i, n - 1 - i) == j else 0) for i, val in enumerate(base)]
        assert vals == sorted(vals) and max(abs(val) for val in vals) <= 4 * UNIT
        # Count ranks whose antipodal midpoint |x[m] + x[n-1-m]| > 2*tol (informative!)
        inf_ranks = sum(1 for m in range(k_ranks) if abs(vals[m] + vals[n - 1 - m]) > 2 * tol)
        active_counts.append(inf_ranks)
    # Coverage for d=7 out of K=24 when H=1: 1 - C(23, 7)/C(24, 7) = 7/24
    cov_d7 = Q(1) - Q(math.comb(k_ranks - 1, 7), math.comb(k_ranks, 7))
    assert cov_d7 == Q(7, 24)
    return {
        "cycle_size": len(verts),
        "odd_cycle_2_colorable": False,
        "neighbor_overlap_ppm": round(cost_ppm, 6),
        "strictly_below_10_ppm": cost_ppm < 10.0,
        "exact_match_edge235_relative": exact_match,
        "sparse_h1_all_24_positions_verified": all(c == 1 for c in active_counts),
        "sparse_d7_exact_coverage": f"{cov_d7.numerator}/{cov_d7.denominator}",
    }


# ---------------------------------------------------------------------------
# Part B: Clean-Room Zero-Flint Label-Removed Replay of Band 236 (89 Bad Links + Replay 38)
# ---------------------------------------------------------------------------

def _diff_raw(logs: List[int], j: int, pressure: bool) -> int:
    z = logs[2 * j] - logs[2 * j + 1]
    return z - _sign(z) * 2 * SHIFT if pressure else z


def _decode_axes(rows: List[List[int]], reader: Dict[str, Any], pressure: bool) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    xs, ys = [], []
    site = reader["x"]["high"]
    cx = site["ceiling"] * 10 ** 6
    for row in rows:
        xv = round(Q(_diff_raw(row, 0, pressure) * site["q"], 2 * LOG))
        xs.append((max(-4 * UNIT, xv - cx), min(4 * UNIT, xv + cx)))
        ylo, yhi = SHELL
        for k in range(3):
            path = reader["y"][k]
            raw = sum(w * _diff_raw(row, idx, pressure) for idx, w in enumerate(path["weights"], 1))
            yv = round(Q(raw, 2 * LOG))
            ylo = max(ylo, max(-4 * UNIT, yv - path["cap"]))
            yhi = min(yhi, min(4 * UNIT, yv + path["cap"]))
            assert ylo <= yhi
        ys.append((ylo, yhi))
    return xs, ys


def _decode_z(rows: List[List[int]], opt: Dict[str, Any], pressure: bool) -> List[int]:
    return [round(Q(_diff_raw(row, 0, pressure) * opt["q"], 2 * LOG)) * UNIT for row in rows]


def _rev(iv: Tuple[int, int]) -> Tuple[int, int]:
    return (-iv[1], -iv[0])


def _ov(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    return (max(a[0], b[0]), min(a[1], b[1]))


def _has_rect_matching(a_rows: List[Tuple[Tuple[int, int], Tuple[int, int]]], b_rows: List[Tuple[Tuple[int, int], Tuple[int, int]]], sign: int) -> bool:
    for p in PERMS3:
        ok = True
        for i in range(3):
            ax, ay = a_rows[i]
            bx, by = b_rows[p[i]]
            if sign == -1:
                bx, by = _rev(bx), _rev(by)
            if max(ax[0], bx[0]) > min(ax[1], bx[1]) or max(ay[0], by[0]) > min(ay[1], by[1]):
                ok = False
                break
        if ok:
            return True
    return False


def _proj_band(x: Tuple[int, int], y: Tuple[int, int], opt: Dict[str, Any]) -> Tuple[int, int]:
    a, b = sorted(u * opt["c"] for u in x)
    return a + (y[0] - opt["cap"]) * UNIT, b + (y[1] + opt["cap"]) * UNIT


def _permits_bag(bag: List[Tuple[int, int]], z: List[int]) -> bool:
    return any(all(bag[i][0] <= z[p[i]] <= bag[i][1] for i in range(3)) for p in PERMS3)


def _exact_common_x_interval(
    x_iv: Tuple[int, int],
    y_iv: Tuple[int, int],
    bands: List[Tuple[int, int, int]],
) -> Tuple[Q, Q]:
    """Exact rational Fourier-Motzkin projection onto X for:
       x_iv[0] <= X <= x_iv[1],  UNIT*y_iv[0] <= Y <= UNIT*y_iv[1],  lo <= c*X + Y <= hi."""
    x_lo = Q(x_iv[0])
    x_hi = Q(x_iv[1])
    lines = [(0, UNIT * y_iv[0], UNIT * y_iv[1])] + bands
    for c, l1, _ in lines:
        for d, _, h2 in lines:
            # Eliminating Y from l1 - c*X <= Y <= h2 - d*X gives (d - c)*X <= h2 - l1
            if c == d:
                if l1 > h2:
                    return Q(1), Q(0)
            elif d > c:
                x_hi = min(x_hi, Q(h2 - l1, d - c))
            else:
                x_lo = max(x_lo, Q(l1 - h2, c - d))
    return x_lo, x_hi


def _fits_common_state(
    rect: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    cols: List[List[Tuple[int, int, int]]],
) -> Tuple[bool, Tuple[Q, Q] | None]:
    best_witness_gap = None
    for pos_tuple in itertools.product(PERMS3, repeat=len(cols)):
        all_ok = True
        worst_conflict = None
        for row_idx in range(3):
            x_iv, y_iv = rect[row_idx]
            row_bands = [cols[m][pos_tuple[m][row_idx]] for m in range(len(cols))]
            xlo, xhi = _exact_common_x_interval(x_iv, y_iv, row_bands)
            if xlo > xhi:
                all_ok = False
                if worst_conflict is None or (xlo - xhi) < (worst_conflict[0] - worst_conflict[1]):
                    worst_conflict = (xlo, xhi)
                break
        if all_ok:
            return True, None
        if worst_conflict is not None and (
            best_witness_gap is None or (worst_conflict[0] - worst_conflict[1]) < (best_witness_gap[0] - best_witness_gap[1])
        ):
            best_witness_gap = worst_conflict
    return False, best_witness_gap


def audit_band236_label_removed() -> Dict[str, Any]:
    """Independent label-removed verification of all 96 replay packets (89 bad links) + 96 balanced triples
    + independent Fourier-Motzkin reproduction of Replay 38's common-state contradiction."""
    p235 = json.loads((ONE_DIGIT / "panel235.json").read_text(encoding="utf-8"))
    p236 = json.loads((ONE_DIGIT / "panel236.json").read_text(encoding="utf-8"))
    b235 = json.loads((ONE_DIGIT / "bound235.json").read_text(encoding="utf-8"))
    b236 = json.loads((ONE_DIGIT / "bound236.json").read_text(encoding="utf-8"))
    readers = b235["readers"]
    options = b236["options"]

    def choose_adaptive_pair(xs: List[Tuple[int, int]], ys: List[Tuple[int, int]]) -> Tuple[int, int]:
        scores = []
        for idx, opt in enumerate(options):
            bags = [[_proj_band(xs[k], ys[p[k]], opt) for k in range(3)] for p in PERMS3]
            dists = []
            for a_bag, b_bag in itertools.combinations(bags, 2):
                g = [[max(u - y, x - v) for x, y in b_bag] for u, v in a_bag]
                dists.append(min(max(g[0][i], g[1][j], g[2][k]) for i, j, k in PERMS3))
            scores.append(((sum(d > 0 for d in dists), min(dists)), idx))
        scores.sort(key=lambda t: t[0], reverse=True)
        i_best = scores[0][1]
        j_opp = max(
            (j for j, opt in enumerate(options) if opt["c"] * options[i_best]["c"] < 0),
            key=lambda j: abs(options[j]["c"]),
        )
        return i_best, j_opp

    def eval_dataset(kind: str) -> Dict[str, Any]:
        if kind == "replay":
            pkts = [
                [p235["fault"][i][0], [v[:2] for v in p235["fault"][i][1]], [v[2:] for v in p235["fault"][i][1]], r]
                for i, r in enumerate(p236["replay"])
            ]
        else:
            pkts = p236[kind]

        n_orig_reversed = 0
        n_bad_link_ident_ruled_out = 0
        n_bad_link_vetoed = 0
        n_exact_assoc_1_probe = 0
        n_dir_via_assoc_1_probe = 0
        n_direct_dir_only_1_probe = 0
        n_common_state_eliminations = 0
        replay38_detail = None

        for idx, pkt in enumerate(pkts):
            a_raw, x_raw, y_raw, bank = pkt
            ax, ay = _decode_axes(a_raw, readers[0], False)
            alice = list(zip(ax, ay))
            bx, by = _decode_axes([u + v for u, v in zip(x_raw, y_raw)], readers[1], False)

            # Orientation mask per possible Bob row association p in PERMS3 (bit 0 = +1, bit 1 = -1)
            xy_masks = [
                int(_has_rect_matching(alice, [(bx[k], by[p[k]]) for k in range(3)], 1))
                + 2 * int(_has_rect_matching(alice, [(bx[k], by[p[k]]) for k in range(3)], -1))
                for p in PERMS3
            ]
            # Naive identity-pairing trust (p = (0,1,2) = PERMS3[0])
            naive_trust = xy_masks[0]
            if naive_trust == 2:
                n_orig_reversed += 1

            # Choose best single adaptive mixed probe purely from unlabeled (bx, by)
            i_best, j_opp = choose_adaptive_pair(bx, by)
            opt1 = options[i_best]
            z1 = _decode_z(bank[i_best], opt1, False)
            bags1 = [[_proj_band(bx[k], by[p[k]], opt1) for k in range(3)] for p in PERMS3]
            surv_assoc = [p_i for p_i, bag in enumerate(bags1) if _permits_bag(bag, z1)]
            # Direction implied by surviving associations vs direct projection from Alice's boxes
            dir_via_assoc = 0
            for p_i in surv_assoc:
                dir_via_assoc |= xy_masks[p_i]
            alice_bag = [_proj_band(x, y, opt1) for x, y in alice]
            direct_dir = int(_permits_bag(alice_bag, z1)) + 2 * int(_permits_bag(alice_bag, [-u for u in z1]))

            if len(surv_assoc) == 1:
                n_exact_assoc_1_probe += 1
            if naive_trust == 2 and (0 not in surv_assoc):
                n_bad_link_ident_ruled_out += 1
            if dir_via_assoc == 1:
                n_dir_via_assoc_1_probe += 1
                if naive_trust == 2:
                    n_bad_link_vetoed += 1
            if direct_dir == 1:
                n_direct_dir_only_1_probe += 1

            # Check common-state existential quantifier across the opposite-sign pair (i_best, j_opp)
            opt2 = options[j_opp]
            z2 = _decode_z(bank[j_opp], opt2, False)
            for sgn in (1, -1):
                bxs = bx if sgn == 1 else [_rev(v) for v in bx]
                bys = by if sgn == 1 else [_rev(v) for v in by]
                col1 = [(opt1["c"], sgn * u - opt1["cap"] * UNIT, sgn * u + opt1["cap"] * UNIT) for u in z1]
                col2 = [(opt2["c"], sgn * u - opt2["cap"] * UNIT, sgn * u + opt2["cap"] * UNIT) for u in z2]
                for p_i, p in enumerate(PERMS3):
                    for a_i, al in enumerate(PERMS3):
                        rect = [(_ov(bxs[k], alice[al[k]][0]), _ov(bys[p[k]], alice[al[k]][1])) for k in range(3)]
                        if any(lo > hi for row in rect for lo, hi in row):
                            continue
                        ok1, _ = _fits_common_state(rect, [col1])
                        ok2, _ = _fits_common_state(rect, [col2])
                        if ok1 and ok2:
                            ok12, gap = _fits_common_state(rect, [col1, col2])
                            if not ok12:
                                n_common_state_eliminations += 1
                                if kind == "replay" and idx == 38 and sgn == -1 and gap is not None:
                                    # gap = (x_lo, x_hi) with x_lo > x_hi in 10^-12 units!
                                    replay38_detail = {
                                        "packet_index": 38,
                                        "orientation_tested": -1,
                                        "probe_pair": [i_best, j_opp],
                                        "survives_probe1_alone": True,
                                        "survives_probe2_alone": True,
                                        "survives_joint_common_state": False,
                                        "x_upper_bound_at_most": round(float(gap[1] / UNIT), 8),
                                        "x_lower_bound_at_least": round(float(gap[0] / UNIT), 8),
                                        "disjoint_gap": round(float((gap[0] - gap[1]) / UNIT), 8),
                                    }

        return {
            "n_packets": len(pkts),
            "naive_identity_reversed": n_orig_reversed,
            "bad_links_identity_ruled_out_1probe": f"{n_bad_link_ident_ruled_out}/{n_orig_reversed}" if n_orig_reversed else "n/a",
            "bad_links_corrected_1probe": f"{n_bad_link_vetoed}/{n_orig_reversed}" if n_orig_reversed else "n/a",
            "exact_association_recovered_1probe": f"{n_exact_assoc_1_probe}/{len(pkts)}",
            "direction_recovered_via_association_1probe": f"{n_dir_via_assoc_1_probe}/{len(pkts)}",
            "direction_recovered_direct_projection_1probe": f"{n_direct_dir_only_1_probe}/{len(pkts)}",
            "common_state_contradictions_caught": n_common_state_eliminations,
            "replay38_witness": replay38_detail,
        }

    return {
        "replay_96_with_89_bad_links": eval_dataset("replay"),
        "balanced_96_fresh_triples": eval_dataset("balanced"),
    }


# ---------------------------------------------------------------------------
# Part C: EIGEN_BUDDY Paired-Row vs Swapped-Column Fault Test
# ---------------------------------------------------------------------------

def make_balanced_triple(rng: random.Random, flip_sign: int, swap_col2: bool, noise_std: float = 0.006):
    """Exact PRIMONJOINT triple (u, 0), (0, v), (-u, -v) with fixed positive reference quadrant u, v > 0
    (matching a known Alice reference) and global frame orientation flip_sign in {+1, -1}."""
    u = rng.uniform(0.45, 0.95)
    v = rng.uniform(0.45, 0.95)
    rows_true = [(u, 0.0), (0.0, v), (-u, -v)]
    xs = [flip_sign * r[0] for r in rows_true]
    ys = [flip_sign * r[1] for r in rows_true]
    # Unlabelled mixed projection z = 0.7 * x + 1.0 * y measured on the TRUE physical rows
    # in the same frame as Bob's raw readings, then independently shuffled (anonymous!)
    zs_true = [0.7 * x + 1.0 * y + rng.gauss(0.0, noise_std) for x, y in zip(xs, ys)]
    zs_shuf = list(zs_true)
    rng.shuffle(zs_shuf)
    # Column-2 cyclic reassignment fault preserves BOTH marginals {u,0,-u} and {v,0,-v}
    # while turning the paired multiset into {(-u,0), (0,-v), (u,v)} = exact negation!
    ys_obs = [ys[(i + 1) % 3] for i in range(3)] if swap_col2 else list(ys)
    perm = [0, 1, 2]
    rng.shuffle(perm)
    pairs_obs = [(xs[i] + rng.gauss(0.0, noise_std), ys_obs[i] + rng.gauss(0.0, noise_std)) for i in perm]
    return pairs_obs, zs_shuf


def encode_triple_complex(pairs: List[Tuple[float, float]], d: int = 16) -> torch.Tensor:
    """Encode 3 rows (x_i, y_i) onto unit torus S^1^d with odd paired cross-coupling (x^2*y, x*y^2)
    so global reflection (x, y) -> (-x, -y) acts as exact complex conjugation z -> conj(z)."""
    freqs = torch.linspace(0.7, 2.5, d)
    rows = []
    for x, y in pairs:
        # Linear terms sum to 0 on balanced triples; cubic cross terms x^2*y and x*y^2 are
        # strictly odd under (x,y)->(-x,-y) and non-vanishing exclusively on the joint row (-u,-v)!
        ang = (0.6 * x + 0.6 * y + 1.8 * (x * x * y) + 1.8 * (x * y * y)) * freqs
        rows.append(torch.complex(torch.cos(ang), torch.sin(ang)))
    return torch.stack(rows, dim=0)


class MirrorOddTripleReader(nn.Module):
    def __init__(self, core_kind: str, d: int = 16, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.core_kind = core_kind
        if core_kind == "v2_native":
            self.core = NativeEigenCoreV2(d=d, heads=4, layers=2, geo_init=True)
        else:
            self.core = CatalyticCoreV2(d=d, heads=4, layers=2, rounds=2)
        self.head = nn.Linear(2 * d, 1)

    def raw_score(self, z: torch.Tensor) -> torch.Tensor:
        out = self.core(z)[0].mean(dim=1)
        feat = torch.cat([out.real, out.imag], dim=-1)
        return self.head(feat).squeeze(-1)

    def forward_odd(self, z: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.raw_score(z) - self.raw_score(z.conj()))


def mixed_link_consistent(pairs: List[Tuple[float, float]], zs_shuf: List[float], tol: float = 0.08) -> bool:
    """Verify Bob's observed pairing (x_i, y_i) matches the anonymous shuffled mixed list z_i = 0.7*x_i + y_i
    in Bob's own frame (WITHOUT flipping sign!). Swapping column 2 turns 0.7*x+y into -(0.7*x+y),
    which breaks frame-consistent matching against z_shuf and cleanly vetoes the false row link!"""
    pred_same_frame = sorted(0.7 * x + 1.0 * y for x, y in pairs)
    z_sorted = sorted(zs_shuf)
    return max(abs(a - b) for a, b in zip(pred_same_frame, z_sorted)) <= tol


def run_eigen_buddy_fault_test() -> Dict[str, Any]:
    torch.set_num_threads(1)
    rng = random.Random(23601)
    # Train on 240 clean balanced triples (flip_sign in {+1, -1})
    tr_z, tr_y = [], []
    for _ in range(240):
        sgn = rng.choice([-1, 1])
        pairs, _ = make_balanced_triple(rng, sgn, swap_col2=False, noise_std=0.005)
        tr_z.append(encode_triple_complex(pairs))
        tr_y.append(1.0 if sgn == 1 else 0.0)
    tr_z_t = torch.stack(tr_z)
    tr_y_t = torch.tensor(tr_y)

    # Held-out evaluation: 60 clean triples + 60 column-2-swapped fault triples
    te_clean = [make_balanced_triple(rng, rng.choice([-1, 1]), swap_col2=False, noise_std=0.008) for _ in range(60)]
    te_clean_lbl = []
    # Re-generate deterministically storing true labels
    rng_ev = random.Random(23699)
    clean_items = []
    fault_items = []
    for _ in range(60):
        s = rng_ev.choice([-1, 1])
        clean_items.append((s, *make_balanced_triple(rng_ev, s, swap_col2=False, noise_std=0.008)))
    for _ in range(60):
        s = rng_ev.choice([-1, 1])
        fault_items.append((s, *make_balanced_triple(rng_ev, s, swap_col2=True, noise_std=0.008)))

    out = {}
    for kind in ("v2_native", "v2_catalytic"):
        model = MirrorOddTripleReader(kind, d=16, seed=7)
        opt = torch.optim.Adam(model.parameters(), lr=0.015)
        for _ in range(90):
            opt.zero_grad()
            logits = model.forward_odd(tr_z_t)
            loss = F.binary_cross_entropy_with_logits(logits, tr_y_t)
            loss.backward()
            opt.step()

        with torch.no_grad():
            zc = torch.stack([encode_triple_complex(p) for _, p, _ in clean_items])
            zf = torch.stack([encode_triple_complex(p) for _, p, _ in fault_items])
            pc = [1 if float(v) >= 0.0 else -1 for v in model.forward_odd(zc)]
            pf = [1 if float(v) >= 0.0 else -1 for v in model.forward_odd(zf)]

        clean_acc = sum(int(p == s) for p, (s, _, _) in zip(pc, clean_items))
        clean_pass_gate = sum(int(mixed_link_consistent(pairs, zs)) for _, pairs, zs in clean_items)
        fault_naive_reversed = sum(int(p == -s) for p, (s, _, _) in zip(pf, fault_items))
        fault_vetoed_by_mixed = sum(int(not mixed_link_consistent(pairs, zs)) for _, pairs, zs in fault_items)
        fault_accepted_wrong = sum(
            int(mixed_link_consistent(pairs, zs) and p != s) for p, (s, pairs, zs) in zip(pf, fault_items)
        )
        out[kind] = {
            "clean_triples_correct": f"{clean_acc}/60",
            "clean_passed_mixed_link_gate": f"{clean_pass_gate}/60",
            "swapped_col_naive_reversed": f"{fault_naive_reversed}/60",
            "swapped_col_vetoed_by_mixed_gate": f"{fault_vetoed_by_mixed}/60",
            "swapped_col_false_accepts": f"{fault_accepted_wrong}/60",
        }
        print(
            f"[EIGEN_BUDDY {kind:12s}] clean={clean_acc}/60 (gate_pass={clean_pass_gate}/60) | "
            f"swapped_col: naive_reversed={fault_naive_reversed}/60 -> mixed_veto={fault_vetoed_by_mixed}/60 (false_accept={fault_accepted_wrong}/60)",
            flush=True,
        )
    return out


def main() -> int:
    t0 = time.perf_counter()
    print("=== Part A: Zero-Flint Audit of Band 235 (edge235 1601-cycle + H=1 sparse witness) ===", flush=True)
    part_a = audit_band235_edge()
    print(json.dumps(part_a, indent=2), flush=True)

    print("\n=== Part B: Zero-Flint Label-Removed Band 236 Audit (96 Replays / 89 Bad Links + Replay 38) ===", flush=True)
    part_b = audit_band236_label_removed()
    print(json.dumps(part_b, indent=2), flush=True)

    print("\n=== Part C: EIGEN_BUDDY Paired-Row vs Swapped-Column Fault Test ===", flush=True)
    part_c = run_eigen_buddy_fault_test()

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "band235_236_zero_flint_and_fault_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "part_a_band235_zero_flint": part_a,
        "part_b_band236_label_removed": part_b,
        "part_c_eigen_buddy_paired_fault": part_c,
    }
    out_path = HERE / "band235_236_zero_flint_and_fault_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
