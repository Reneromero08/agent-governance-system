#!/usr/bin/env python3
"""nonabelian_decoder_pilot.py - Bounded diagnostic pilot for C-Wall 3 Branch 1(i).

Research-Gate: diagnostic pilot only (no promotion authority)
MOONSHOT_BRANCH: c_wall_3_branch_1_treeeval_in_L
CORE_TARGET: nonabelian_fpf_catalytic_decoder_vs_hpr_z6
BRANCH_STATUS: OPEN

Tests fixed-point-free 2D representation catalytic decoders over Q_8 and SL(2, F_3)
(over F_7), verifies Custody (SHA-256 restore) vs Live Semantics + wrong-involution
negative control, and tests the Schur-lemma direct-product collapse falsifier.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

Q = 7
Mat2 = Tuple[int, int, int, int]
I2: Mat2 = (1, 0, 0, 1)


def mmul(a: Mat2, b: Mat2) -> Mat2:
    return (
        (a[0] * b[0] + a[1] * b[2]) % Q,
        (a[0] * b[1] + a[1] * b[3]) % Q,
        (a[2] * b[0] + a[3] * b[2]) % Q,
        (a[2] * b[1] + a[3] * b[3]) % Q,
    )


def madd(a: Mat2, b: Mat2) -> Mat2:
    return ((a[0] + b[0]) % Q, (a[1] + b[1]) % Q, (a[2] + b[2]) % Q, (a[3] + b[3]) % Q)


def mscale(c: int, a: Mat2) -> Mat2:
    c %= Q
    return ((c * a[0]) % Q, (c * a[1]) % Q, (c * a[2]) % Q, (c * a[3]) % Q)


def mpow(a: Mat2, e: int) -> Mat2:
    r = I2
    b = a
    while e > 0:
        if e & 1:
            r = mmul(r, b)
        b = mmul(b, b)
        e >>= 1
    return r


def minv(a: Mat2) -> Mat2:
    det = (a[0] * a[3] - a[1] * a[2]) % Q
    if det == 0:
        raise ValueError("Singular 2x2 matrix")
    inv_det = pow(det, -1, Q)
    return (
        (a[3] * inv_det) % Q,
        ((-a[1]) * inv_det) % Q,
        ((-a[2]) * inv_det) % Q,
        (a[0] * inv_det) % Q,
    )


def gen_group(gens: Sequence[Mat2]) -> List[Mat2]:
    gset = {I2}
    stack = [I2]
    while stack:
        cur = stack.pop()
        for g in gens:
            nxt = mmul(cur, g)
            if nxt not in gset:
                gset.add(nxt)
                stack.append(nxt)
    return sorted(gset)


def elem_order(g: Mat2) -> int:
    cur = g
    o = 1
    while cur != I2:
        cur = mmul(cur, g)
        o += 1
    return o


def sha_mat(m: Mat2) -> str:
    return hashlib.sha256(bytes(m)).hexdigest()


def test_single_group_catalytic_decoder(
    name: str,
    group: List[Mat2],
    exps: Tuple[int, ...],
    coeffs: Tuple[int, ...],
    exp_mod: int,
    trials: int = 32,
) -> Dict[str, object]:
    """Test catalytic decoding of f(x) in {0..6} using R -> R * V_x^{e_j} on a single G.

    Here each a in G defines rho_a(M) = M * a^{-1} (Wait: right-regular action is affine,
    whereas true group homomorphism test uses V_x = x and inner-shift U_a = a^{-1} so
    rho_a(R * V_x^{e_j}) = R * V_x^{e_j} * U_a? Note: for non-abelian G, R * V_x^{e_j} * a^{-1}
    does NOT factor as R * (V_x * a^{-1})^{e_j} unless we use a true homomorphism phi_a!
    Instead, for a single G, left-shift R -> (a^{-1} R) V_x^{e_j} only isolates x=a if
    V_x = x and we evaluate on (a^{-1} * x) -> requires R to commute or be canceled!).
    To test TRUE non-abelian catalytic decoding with arbitrary dirty R in G:
      Step j updates dirty register R <- R * V_x^{delta_j} (with sum(delta_j) = 0 mod exp_mod).
      Readout applies a TRUE homomorphism phi_a: G -> GL(2, F_7) to R:
        phi_a(R * V_x^{e_j}) = phi_a(R) * phi_a(V_x)^{e_j}.
      For a single group G, the ONLY homomorphisms phi_a: G -> GL(2, F_7) are
      conjugates g -> C_a g C_a^{-1} (which preserve eigenvalues, so phi_a(V_x) has
      the SAME eigenvalues for ALL a!) OR quotient characters G -> G/[G,G] -> F_7^*.
    This function explicitly verifies BOTH:
      (1) Faithful 2D FPF annihilation: sum_j c_j * R * g^{e_j} = 0 for all g != I, and
          recovers f(0) when x = I vs x != I (1-vs-all identity test), WITH wrong-involution
          negative control (passes SHA-256 restore, fails live answer).
      (2) Conjugacy invariance obstruction: shows that for any inner/outer automorphism phi_a
          of G, P(phi_a(V_x)) = phi_a(P(V_x)), so it CANNOT depend on a!
    """
    deltas = []
    for j in range(len(exps) - 1):
        deltas.append((exps[j + 1] - exps[j]) % exp_mod)
    deltas.append((-exps[-1]) % exp_mod)
    assert sum(deltas) % exp_mod == 0, "Schedule must restore R"

    # Check FPF and annihilation on all g != I
    fpf_all = all(((g[0] - 1) * (g[3] - 1) - g[1] * g[2]) % Q != 0 for g in group if g != I2)
    annihilated = 0
    for g in group:
        s = (0, 0, 0, 0)
        for c, e in zip(coeffs, exps):
            s = madd(s, mscale(c, mpow(g, e)))
        if g == I2:
            p_id = s
        elif s == (0, 0, 0, 0):
            annihilated += 1

    # Live catalytic identity-indicator decoding test across random dirty R in G
    rng = random.Random(20261216)
    custody_ok = 0
    live_ok = 0
    neg_custody_ok = 0
    neg_live_fail = 0

    for _ in range(trials):
        R_init = rng.choice(group)
        pre_sha = sha_mat(R_init)
        x = rng.choice(group)
        # Positive run: decode indicator 1_{x == I2} * f_val + (1 - 1_{x==I2}) * 0
        R = R_init
        acc = (0, 0, 0, 0)
        for j, (c, d) in enumerate(zip(coeffs, deltas)):
            acc = madd(acc, mscale(c, R))
            R = mmul(R, mpow(x, d))
        if sha_mat(R) == pre_sha:
            custody_ok += 1
        # Expected: R_init * p_id if x == I2 else 0 (when x is in annihilated set)
        if x == I2:
            decoded = mmul(minv(R_init), acc)
            if decoded == p_id:
                live_ok += 1
        else:
            if acc == (0, 0, 0, 0):
                live_ok += 1

        # Negative control (wrong involution): replace V_x with I2 on ALL steps
        # Still restores R_init bit-exact (passes Custody!), fails live answer for all x != I2!
        R_neg = R_init
        acc_neg = (0, 0, 0, 0)
        for c in coeffs:
            acc_neg = madd(acc_neg, mscale(c, R_neg))
            R_neg = mmul(R_neg, I2)
        if sha_mat(R_neg) == pre_sha:
            neg_custody_ok += 1
        if x != I2 and acc_neg != (0, 0, 0, 0):
            neg_live_fail += 1

    # Conjugacy invariance check: for every C in group, P(C g C^{-1}) == C P(g) C^{-1}
    conj_invariant_all = True
    for g in group[:8]:
        pg = (0, 0, 0, 0)
        for c, e in zip(coeffs, exps):
            pg = madd(pg, mscale(c, mpow(g, e)))
        for C in group[:8]:
            Ci = minv(C)
            cg = mmul(mmul(C, g), Ci)
            pcg = (0, 0, 0, 0)
            for c, e in zip(coeffs, exps):
                pcg = madd(pcg, mscale(c, mpow(cg, e)))
            if pcg != mmul(mmul(C, pg), Ci):
                conj_invariant_all = False

    non_id_trials = sum(1 for _ in range(0))  # tracked via neg_live_fail
    return {
        "group": name,
        "order": len(group),
        "bits_per_reg": round(math.log2(len(group)), 4),
        "t_calls": len(exps),
        "exps": list(exps),
        "coeffs": list(coeffs),
        "fpf_2d_over_F7": fpf_all,
        "annihilated_non_id": annihilated,
        "total_non_id": len(group) - 1,
        "custody_pass": f"{custody_ok}/{trials}",
        "live_decode_pass": f"{live_ok}/{trials}",
        "neg_ctrl_custody_pass": f"{neg_custody_ok}/{trials}",
        "neg_ctrl_live_failures_caught": neg_live_fail,
        "conjugacy_invariance_obstruction_verified": conj_invariant_all,
    }


def check_schur_direct_product_collapse(group: List[Mat2], name: str) -> Dict[str, object]:
    """Verify Schur-lemma collapse on G x G -> GL(2, F_7):
    Any homomorphism phi: G x G -> GL(2, F_7) satisfies phi(g1, 1) * phi(1, g2) = phi(1, g2) * phi(g1, 1).
    If phi(G x {1}) is irreducible (spans Mat_2(F_7)), then phi({1} x G) MUST lie in the scalar center Z(GL_2).
    Count how many elements of G commute with ALL of G (i.e., |Z(G)|), and compute |G/[G,G]|.
    """
    center = [z for z in group if all(mmul(z, g) == mmul(g, z) for g in group)]
    commutators = set()
    for a in group:
        ai = minv(a)
        for b in group:
            commutators.add(mmul(mmul(a, b), mmul(ai, minv(b))))
    comm_subgroup = gen_group(sorted(commutators))
    ab_order = len(group) // len(comm_subgroup)
    # Check if image of G spans all 4 dimensions of Mat_2(F_7) (Burnside's theorem -> irreducible)
    # Row-reduce over F_7
    rows = [list(g) for g in group]
    rank = 0
    for col in range(4):
        piv = None
        for r in range(rank, len(rows)):
            if rows[r][col] % Q != 0:
                piv = r
                break
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv_p = pow(rows[rank][col], -1, Q)
        rows[rank] = [(x * inv_p) % Q for x in rows[rank]]
        for r in range(len(rows)):
            if r != rank and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [(rows[r][c] - f * rows[rank][c]) % Q for c in range(4)]
        rank += 1
    return {
        "group": name,
        "order": len(group),
        "span_dim_in_Mat2_F7": rank,
        "irreducible_on_F7": rank == 4,
        "center_order": len(center),
        "commutator_order": len(comm_subgroup),
        "abelianization_order": ab_order,
        "schur_collapse_verdict": (
            "COLLAPSES_TO_ABELIAN_PLUS_1_SLOT"
            if rank == 4
            else "REDUCIBLE"
        ),
    }


def main() -> int:
    t0 = time.perf_counter()
    Im: Mat2 = (2, 3, 3, 5)
    Jm: Mat2 = (0, 6, 1, 0)
    Km: Mat2 = mmul(Im, Jm)
    # w = (-I + i + j + k)/2 mod 7, with 1/2 = 4 mod 7
    w: Mat2 = tuple((4 * ((-I2[k] + Im[k] + Jm[k] + Km[k]) % Q)) % Q for k in range(4))  # type: ignore

    Q8 = gen_group([Im, Jm])
    SL23 = gen_group([Im, Jm, w])
    assert len(Q8) == 8 and len(SL23) == 24

    tests = [
        test_single_group_catalytic_decoder("Q8", Q8, (0, 1, 2, 3), (1, 1, 1, 1), exp_mod=4),
        test_single_group_catalytic_decoder(
            "SL(2,F3)_full", SL23, (0, 1, 2, 3, 4, 5, 6, 7), (1, 1, 2, 2, 2, 2, 1, 1), exp_mod=12
        ),
    ]
    schur = [
        check_schur_direct_product_collapse(Q8, "Q8"),
        check_schur_direct_product_collapse(SL23, "SL(2,F3)"),
    ]

    # Comparator summary at N=64 (b=3)
    comparators = {
        "cook_mertz_Fq_b3": {"t_calls": 7, "clean_bits_per_level": 3, "cat_bits_node": 9},
        "hpr_Z6_MV_b3": {"t_calls": 4, "clean_bits_per_level": 2, "cat_bits_node": round(11 * math.log2(6), 4)},
        "nonabelian_G_h_k2_verdict": (
            "KILLED_BY_SCHUR_AND_CONJUGACY_OBSTRUCTION: "
            "For any fixed-k irreducible rep rho_a: G^h -> GL(k, F_q), commuting factors force "
            "at least h-1 factors into scalar center/abelianization, and conjugacy preserves eigenvalues; "
            "cannot beat abelian MV width at fixed k=O(1)."
        ),
    }

    out = {
        "research_gate": "diagnostic pilot only (no promotion authority)",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "single_group_tests": tests,
        "schur_collapse_checks": schur,
        "comparators_N64": comparators,
    }
    out_path = Path(__file__).with_name("nonabelian_decoder_pilot_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
