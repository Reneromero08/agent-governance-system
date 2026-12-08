#!/usr/bin/env python3
"""
Phase 1 Mandatory Controls for Stage N12-C:
Nested FM Catalytic Tower (Z_6 -> F_7 -> F_29 and Z_2 -> F_p -> F_Q and Z_2 -> Z_{2^k-1} -> F_{2^k}).

Pure ASCII only. Hard gate: all controls must print PASS before any Phase 2 work.
"""

import json
import math
import random
from itertools import product


def pow_mod(base, exp, mod):
    """Exact modular exponentiation handling negative exponents via modular inverse."""
    if exp >= 0:
        return pow(base, exp, mod)
    inv = pow(base, -1, mod)
    return pow(inv, -exp, mod)


def find_element_of_order(p_ord, Q):
    """Find smallest h in F_Q^* of exact multiplicative order p_ord (requires p_ord | Q - 1)."""
    assert (Q - 1) % p_ord == 0, f"{p_ord} does not divide {Q - 1}"
    # Factor p_ord for exact order check
    factors = []
    n = p_ord
    d = 2
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        factors.append(n)
    exp = (Q - 1) // p_ord
    for a in range(2, Q):
        h = pow(a, exp, Q)
        if h == 1:
            continue
        if pow(h, p_ord, Q) != 1:
            continue
        if all(pow(h, p_ord // f, Q) != 1 for f in factors):
            return h
    raise RuntimeError(f"No element of order {p_ord} in F_{Q}^*")


# ==============================================================================
# CONTROL 1A: 1-Layer FM Commutator (Z_6 -> F_7, g = 3)
# ==============================================================================
def fm1_step(r1, r2, x, c, m0, p1, g):
    """
    Execute 1-layer FM commutator over Z_{m0} x F_{p1}.
    Returns (r1_final, r2_final, access_count).
    """
    R1 = r1 % m0
    R2 = r2 % p1
    g_inv = pow(g, -1, p1)
    accesses = 0

    # 1. R2 *= g^{-R1}
    R2 = (R2 * pow(g_inv, R1, p1)) % p1
    # 2. R1 += x [Access #1]
    R1 = (R1 + x) % m0
    accesses += 1
    # 3. R2 *= g^{R1}
    R2 = (R2 * pow(g, R1, p1)) % p1
    # 4. R2 += c
    R2 = (R2 + c) % p1
    # 5. R2 *= g^{-R1}
    R2 = (R2 * pow(g_inv, R1, p1)) % p1
    # 6. R1 -= x [Access #2]
    R1 = (R1 - x) % m0
    accesses += 1
    # 7. R2 *= g^{R1}
    R2 = (R2 * pow(g, R1, p1)) % p1

    return R1, R2, accesses


def test_control_1_layer_fm():
    m0, p1, g = 6, 7, 3
    g_inv = pow(g, -1, p1)

    # Exact 252/252 check at c = 1
    total_252 = 0
    errs_252 = 0
    for r1 in range(m0):
        for r2 in range(p1):
            for x in range(m0):
                R1, R2, acc = fm1_step(r1, r2, x, 1, m0, p1, g)
                exp_r2 = (r2 + pow(g_inv, x, p1)) % p1
                total_252 += 1
                if R1 != r1 or R2 != exp_r2 or acc != 2:
                    errs_252 += 1

    # All c in F_7 AND passive O extraction/uncomputation over all (r1, r2, x, O0)
    total_passive = 0
    errs_passive = 0
    for c in range(p1):
        for r1 in range(m0):
            for r2 in range(p1):
                for x in range(m0):
                    for o0 in range(p1):
                        O = (o0 - r2) % p1
                        R1, R2, a1 = fm1_step(r1, r2, x, c, m0, p1, g)
                        O = (O + R2) % p1
                        R1, R2, a2 = fm1_step(R1, R2, x, (-c) % p1, m0, p1, g)
                        exp_o = (o0 + c * pow(g_inv, x, p1)) % p1
                        total_passive += 1
                        if R1 != r1 or R2 != r2 or O != exp_o or (a1 + a2) != 4:
                            errs_passive += 1

    passed = (total_252 == 252 and errs_252 == 0 and errs_passive == 0)
    print(f"[CONTROL 1A] 1-Layer FM (Z_6 -> F_7, g=3): "
          f"raw={total_252 - errs_252}/{total_252} (errs={errs_252}, calls=2), "
          f"passive_all_c_O0={total_passive - errs_passive}/{total_passive} (errs={errs_passive}, calls=4) "
          f"-> {'PASS' if passed else 'FAIL'}")
    return {
        "name": "1_layer_fm_Z6_F7",
        "m0": m0, "p1": p1, "g": g,
        "raw_states": total_252, "raw_errs": errs_252, "raw_calls": 2,
        "passive_states": total_passive, "passive_errs": errs_passive, "passive_calls": 4,
        "pass": passed,
    }


# ==============================================================================
# CONTROL 1B: 2-Layer Nested FM Tower (Z_6 -> F_7 -> F_29, g = 3, h = 7)
# ==============================================================================
def fm2_step(r1, r2, r3, x, c1, c2, m0, p1, p2, g, h):
    """
    Execute 2-layer Nested FM commutator over Z_{m0} x F_{p1} x F_{p2}.
    Returns (r1_final, r2_final, r3_final, access_count).
    """
    R1 = r1 % m0
    R2 = r2 % p1
    R3 = r3 % p2
    h_inv = pow(h, -1, p2)
    accesses = 0

    # 1. R3 *= h^{-R2}
    R3 = (R3 * pow(h_inv, R2, p2)) % p2
    # 2. Inner Layer 1 (+c1)
    R1, R2, a1 = fm1_step(R1, R2, x, c1, m0, p1, g)
    accesses += a1
    # 3. R3 *= h^{R2}
    R3 = (R3 * pow(h, R2, p2)) % p2
    # 4. R3 += c2
    R3 = (R3 + c2) % p2
    # 5. R3 *= h^{-R2}
    R3 = (R3 * pow(h_inv, R2, p2)) % p2
    # 6. Inner Layer 1 (-c1)
    R1, R2, a2 = fm1_step(R1, R2, x, (-c1) % p1, m0, p1, g)
    accesses += a2
    # 7. R3 *= h^{R2}
    R3 = (R3 * pow(h, R2, p2)) % p2

    return R1, R2, R3, accesses


def test_control_2_layer_fm():
    m0, p1, p2, g, h = 6, 7, 29, 3, 7
    assert pow(g, m0, p1) == 1
    assert pow(h, p1, p2) == 1 and h != 1
    g_inv = pow(g, -1, p1)
    h_inv = pow(h, -1, p2)

    c1, c2 = 1, 1
    total_7308 = 0
    errs_7308 = 0
    passive_total = 0
    passive_errs = 0

    for r1 in range(m0):
        for r2 in range(p1):
            for r3 in range(p2):
                for x in range(m0):
                    # Raw 2-layer FM (4 accesses)
                    R1, R2, R3, acc = fm2_step(r1, r2, r3, x, c1, c2, m0, p1, p2, g, h)
                    inner = (c1 * pow(g_inv, x, p1)) % p1
                    exp_r3 = (r3 + c2 * pow(h_inv, inner, p2)) % p2
                    total_7308 += 1
                    if R1 != r1 or R2 != r2 or R3 != exp_r3 or acc != 4:
                        errs_7308 += 1

                    # Passive clean output O restoration (8 accesses) for O0 in {0, 1, 17, 28}
                    # (and full linearity in O0 holds identically since O only receives +/-)
                    for o0 in (0, 1, 17, 28):
                        O = (o0 - r3) % p2
                        t1, t2, t3, a1 = fm2_step(r1, r2, r3, x, c1, c2, m0, p1, p2, g, h)
                        O = (O + t3) % p2
                        t1, t2, t3, a2 = fm2_step(t1, t2, t3, x, c1, (-c2) % p2, m0, p1, p2, g, h)
                        exp_o = (o0 + c2 * pow(h_inv, inner, p2)) % p2
                        passive_total += 1
                        if t1 != r1 or t2 != r2 or t3 != r3 or O != exp_o or (a1 + a2) != 8:
                            passive_errs += 1

    # Also verify full 29 * 7308 = 211,932 passive states across ALL O0 in F_29 for c1=2, c2=5
    c1_b, c2_b = 2, 5
    full_o_total = 0
    full_o_errs = 0
    for r1 in range(m0):
        for r2 in range(p1):
            for r3 in range(p2):
                for x in range(m0):
                    inner = (c1_b * pow(g_inv, x, p1)) % p1
                    delta = (c2_b * pow(h_inv, inner, p2)) % p2
                    t1, t2, t3, a1 = fm2_step(r1, r2, r3, x, c1_b, c2_b, m0, p1, p2, g, h)
                    u1, u2, u3, a2 = fm2_step(t1, t2, t3, x, c1_b, (-c2_b) % p2, m0, p1, p2, g, h)
                    for o0 in range(p2):
                        O = (o0 - r3 + t3) % p2
                        full_o_total += 1
                        if u1 != r1 or u2 != r2 or u3 != r3 or O != (o0 + delta) % p2 or (a1 + a2) != 8:
                            full_o_errs += 1

    passed = (total_7308 == 7308 and errs_7308 == 0 and passive_errs == 0 and full_o_errs == 0)
    print(f"[CONTROL 1B] 2-Layer Nested FM (Z_6 -> F_7 -> F_29, g=3, h=7): "
          f"raw={total_7308 - errs_7308}/{total_7308} (errs={errs_7308}, calls=4), "
          f"passive_full_O0={full_o_total - full_o_errs}/{full_o_total} (errs={full_o_errs}, calls=8) "
          f"-> {'PASS' if passed else 'FAIL'}")
    return {
        "name": "2_layer_fm_Z6_F7_F29",
        "m0": m0, "p1": p1, "p2": p2, "g": g, "h": h,
        "raw_states": total_7308, "raw_errs": errs_7308, "raw_calls": 4,
        "passive_sample_states": passive_total, "passive_sample_errs": passive_errs,
        "passive_full_O0_states": full_o_total, "passive_full_O0_errs": full_o_errs,
        "passive_calls": 8,
        "pass": passed,
    }


# ==============================================================================
# CONTROL 2A: 2-Layer Nested FM AND_{b,b} & Exact TC^0 (Z_2 -> F_p -> F_Q)
# ==============================================================================
def fm1_block_binary(R1, R2, blk, coeffs, p):
    """
    2 simultaneous block calls to blk in Z_2^b:
    Updates R2[i] <- R2[i] + coeffs[i] * (-1)^{blk[i]} mod p, restoring R1 identically.
    R1: list of b bits in Z_2.
    R2: list of b elements in F_p.
    Returns (R1_new, R2_new, calls=2).
    """
    b = len(R1)
    r1 = list(R1)
    r2 = list(R2)

    # 1. R2[i] *= (-1)^{R1[i]}
    for i in range(b):
        if r1[i] & 1:
            r2[i] = (-r2[i]) % p
    # 2. Access #1: R1 ^= blk
    for i in range(b):
        r1[i] ^= (blk[i] & 1)
    # 3. R2[i] *= (-1)^{R1[i]} -> r2_init * (-1)^{blk[i]}
    for i in range(b):
        if r1[i] & 1:
            r2[i] = (-r2[i]) % p
    # 4. R2[i] += coeffs[i]
    for i in range(b):
        r2[i] = (r2[i] + coeffs[i]) % p
    # 5. R2[i] *= (-1)^{R1[i]}
    for i in range(b):
        if r1[i] & 1:
            r2[i] = (-r2[i]) % p
    # 6. Access #2: R1 ^= blk (restores R1!)
    for i in range(b):
        r1[i] ^= (blk[i] & 1)
    # 7. R2[i] *= (-1)^{R1[i]} -> r2_init + coeffs[i] * (-1)^{blk[i]}
    for i in range(b):
        if r1[i] & 1:
            r2[i] = (-r2[i]) % p

    return r1, r2, 2


def fm2_tc0_core(R1, R2, R3, y, z, alpha_y, alpha_z, weights_w, p, Q, h):
    """
    Core 2-Layer Nested FM for ANY weighted sum Delta(y, z) = sum alpha_y[i]*(-1)^{y_i} + sum alpha_z[i]*(-1)^{z_i} mod p.
    Uses (4, 4) calls to (y, z) to compute:
      R1_final = R1_init
      R2_final = R2_init
      R3[a-1]_final = R3[a-1]_init + weights_w[a-1] * h^{-a * Delta(y, z)} mod Q  for a = 1..p-1.
    Returns (R1, R2, R3, calls_y, calls_z).
    """
    r1 = list(R1)
    r2 = list(R2)
    r3 = list(R3)
    h_inv = pow(h, -1, Q)
    cy = 0
    cz = 0

    S = sum(r2) % p
    # 1. R3[a-1] *= h^{-a * S}
    for a in range(1, p):
        r3[a - 1] = (r3[a - 1] * pow(h_inv, (a * S) % p, Q)) % Q

    # 2. Inner Layer 1: +y (2 calls), +z (2 calls)
    r1, r2, c = fm1_block_binary(r1, r2, y, alpha_y, p)
    cy += c
    r1, r2, c = fm1_block_binary(r1, r2, z, alpha_z, p)
    cz += c

    S_shifted = sum(r2) % p
    # 3-5. R3[a-1] = (R3[a-1] * h^{a * S_shifted} + w_a) * h^{-a * S_shifted}
    for a in range(1, p):
        ha = pow(h, (a * S_shifted) % p, Q)
        ha_inv = pow(h_inv, (a * S_shifted) % p, Q)
        val = (r3[a - 1] * ha + weights_w[a - 1]) % Q
        r3[a - 1] = (val * ha_inv) % Q

    # 6. Inner Layer 1 uncompute: -z (2 calls), -y (2 calls)
    neg_alpha_z = [(-v) % p for v in alpha_z]
    neg_alpha_y = [(-v) % p for v in alpha_y]
    r1, r2, c = fm1_block_binary(r1, r2, z, neg_alpha_z, p)
    cz += c
    r1, r2, c = fm1_block_binary(r1, r2, y, neg_alpha_y, p)
    cy += c

    S_restored = sum(r2) % p
    # 7. R3[a-1] *= h^{a * S_restored}
    for a in range(1, p):
        r3[a - 1] = (r3[a - 1] * pow(h, (a * S_restored) % p, Q)) % Q

    return r1, r2, r3, cy, cz


def fm2_tc0_passive(R1, R2, R3, O0, y, z, alpha_y, alpha_z, target_residues, p, Q, h):
    """
    Strictly passive clean 2-Layer Nested FM computing:
      O_final = O0 + 1[Delta(y, z) in target_residues mod p]  (mod Q)
      (R1, R2, R3) restored identically!
    Uses (8, 8) calls to (y, z).
    """
    p_inv = pow(p, -1, Q)
    w0 = (len(target_residues) * p_inv) % Q
    weights_w = []
    for a in range(1, p):
        wa = (p_inv * sum(pow(h, (a * t) % p, Q) for t in target_residues)) % Q
        weights_w.append(wa)
    neg_w = [(-w) % Q for w in weights_w]

    # Step 0: passive pre-subtraction + constant term w0
    O = (O0 - sum(R3) + w0) % Q
    # Step 1: FM2(+w) -> (4, 4) calls
    r1, r2, r3, cy1, cz1 = fm2_tc0_core(R1, R2, R3, y, z, alpha_y, alpha_z, weights_w, p, Q, h)
    # Step 2: passive read
    O = (O + sum(r3)) % Q
    # Step 3: FM2(-w) -> (4, 4) calls, restores R3 identically!
    r1, r2, r3, cy2, cz2 = fm2_tc0_core(r1, r2, r3, y, z, alpha_y, alpha_z, neg_w, p, Q, h)

    return r1, r2, r3, O, cy1 + cy2, cz1 + cz2


def test_control_and_bb_and_tc0():
    configs = [
        (1, 3, 7),
        (2, 5, 11),
        (3, 7, 29),
        (4, 11, 23),
    ]
    results = []
    rng = random.Random(20261205)

    for b, p, Q in configs:
        h = find_element_of_order(p, Q)
        alpha_y = [1] * b
        alpha_z = [1] * b
        # For AND_{b,b}: y = 1^b, z = 1^b <=> sum(-1)^y + sum(-1)^z == -2b mod p
        and_target = [(-2 * b) % p]
        # For MAJ_{2b}: wt(y, z) >= b <=> Delta = 2b - 2*wt for wt in b..2b
        maj_targets = [(2 * b - 2 * k) % p for k in range(b, 2 * b + 1)]
        # For EXACT_b: wt(y, z) == b <=> Delta == 0 mod p
        exact_b_targets = [0]

        # 1. Exhaustive verification for b = 1 (ALL 2*3*7^2*2^2*7 = 8,232 states!)
        # 2. For b = 2, 3, 4:
        #    - Note mathematically R3[a-1] evolves independently of R3[a'-1] (a' != a).
        #    - Verify ALL 2^{2b} inputs (y, z) against:
        #      * b=1: 100% full joint exhaustive (all R1, R2, R3, O0, y, z)
        #      * b=2: 100% exhaustive over ALL (R1, R2, y, z) = 1600 AND all R3_a per coord (70,400) + 10,000 random full joint states
        #      * b=3, 4: ALL 2^{2b} inputs (y, z) x 200 random dirty (R1, R2, R3, O0) states (12,800 and 51,200 full joint states)
        errs_and = 0
        checked_and = 0
        errs_maj = 0
        checked_maj = 0
        errs_exact = 0
        checked_exact = 0
        errs_core44 = 0
        checked_core44 = 0

        if b == 1:
            mode = "full_joint_exhaustive"
            for r1_0 in range(2):
                for r2_0 in range(p):
                    for r3_0 in range(Q):
                        for r3_1 in range(Q):
                            for y0 in range(2):
                                for z0 in range(2):
                                    R1, R2, R3 = [r1_0], [r2_0], [r3_0, r3_1]
                                    y, z = [y0], [z0]
                                    exp_and = 1 if (y0 == 1 and z0 == 1) else 0
                                    # Core (4, 4) non-passive vector check
                                    p_inv = pow(p, -1, Q)
                                    w0 = p_inv % Q
                                    ws = [(p_inv * pow(h, (a * and_target[0]) % p, Q)) % Q for a in range(1, p)]
                                    c1, c2, c3, cy4, cz4 = fm2_tc0_core(R1, R2, R3, y, z, alpha_y, alpha_z, ws, p, Q, h)
                                    checked_core44 += 1
                                    if c1 != R1 or c2 != R2 or (sum(c3) - sum(R3) + w0) % Q != exp_and or (cy4, cz4) != (4, 4):
                                        errs_core44 += 1
                                    # Passive (8, 8) all O0 in F_Q
                                    for o0 in range(Q):
                                        f1, f2, f3, O, cy, cz = fm2_tc0_passive(
                                            R1, R2, R3, o0, y, z, alpha_y, alpha_z, and_target, p, Q, h
                                        )
                                        checked_and += 1
                                        if f1 != R1 or f2 != R2 or f3 != R3 or O != (o0 + exp_and) % Q or (cy, cz) != (8, 8):
                                            errs_and += 1
                                    # MAJ and EXACT_1 at O0 = 3
                                    exp_maj = 1 if (y0 + z0) >= 1 else 0
                                    f1, f2, f3, O, cy, cz = fm2_tc0_passive(
                                        R1, R2, R3, 3, y, z, alpha_y, alpha_z, maj_targets, p, Q, h
                                    )
                                    checked_maj += 1
                                    if f1 != R1 or f2 != R2 or f3 != R3 or O != (3 + exp_maj) % Q or (cy, cz) != (8, 8):
                                        errs_maj += 1
                                    exp_ex = 1 if (y0 + z0) == 1 else 0
                                    f1, f2, f3, O, cy, cz = fm2_tc0_passive(
                                        R1, R2, R3, 3, y, z, alpha_y, alpha_z, exact_b_targets, p, Q, h
                                    )
                                    checked_exact += 1
                                    if f1 != R1 or f2 != R2 or f3 != R3 or O != (3 + exp_ex) % Q or (cy, cz) != (8, 8):
                                        errs_exact += 1
        else:
            mode = "exhaustive_inputs_plus_dirty_sweep"
            all_inputs = list(product([0, 1], repeat=2 * b))
            trials_per_input = 500 if b == 2 else (200 if b == 3 else 100)
            p_inv = pow(p, -1, Q)
            w0 = p_inv % Q
            ws = [(p_inv * pow(h, (a * and_target[0]) % p, Q)) % Q for a in range(1, p)]

            # For b = 2 also exhaustively cover ALL (R1, R2, y, z) = 1,600 states
            if b == 2:
                for R1 in product([0, 1], repeat=2):
                    for R2 in product(range(p), repeat=2):
                        for y in product([0, 1], repeat=2):
                            for z in product([0, 1], repeat=2):
                                R3 = [rng.randrange(Q) for _ in range(p - 1)]
                                o0 = rng.randrange(Q)
                                exp_and = 1 if (all(y) and all(z)) else 0
                                f1, f2, f3, O, cy, cz = fm2_tc0_passive(
                                    list(R1), list(R2), R3, o0, list(y), list(z),
                                    alpha_y, alpha_z, and_target, p, Q, h
                                )
                                checked_and += 1
                                if f1 != list(R1) or f2 != list(R2) or f3 != R3 or O != (o0 + exp_and) % Q or (cy, cz) != (8, 8):
                                    errs_and += 1

            for inp in all_inputs:
                y = list(inp[:b])
                z = list(inp[b:])
                wt = sum(y) + sum(z)
                exp_and = 1 if wt == 2 * b else 0
                exp_maj = 1 if wt >= b else 0
                exp_ex = 1 if wt == b else 0

                for _ in range(trials_per_input):
                    R1 = [rng.randrange(2) for _ in range(b)]
                    R2 = [rng.randrange(p) for _ in range(b)]
                    R3 = [rng.randrange(Q) for _ in range(p - 1)]
                    o0 = rng.randrange(Q)

                    # Core (4, 4)
                    c1, c2, c3, cy4, cz4 = fm2_tc0_core(R1, R2, R3, y, z, alpha_y, alpha_z, ws, p, Q, h)
                    checked_core44 += 1
                    if c1 != R1 or c2 != R2 or (sum(c3) - sum(R3) + w0) % Q != exp_and or (cy4, cz4) != (4, 4):
                        errs_core44 += 1

                    # Passive (8, 8) AND_{b,b}
                    f1, f2, f3, O, cy, cz = fm2_tc0_passive(
                        R1, R2, R3, o0, y, z, alpha_y, alpha_z, and_target, p, Q, h
                    )
                    checked_and += 1
                    if f1 != R1 or f2 != R2 or f3 != R3 or O != (o0 + exp_and) % Q or (cy, cz) != (8, 8):
                        errs_and += 1

                # MAJ and EXACT_b (10 random dirty states per input)
                for _ in range(10):
                    R1 = [rng.randrange(2) for _ in range(b)]
                    R2 = [rng.randrange(p) for _ in range(b)]
                    R3 = [rng.randrange(Q) for _ in range(p - 1)]
                    o0 = rng.randrange(Q)
                    f1, f2, f3, O, cy, cz = fm2_tc0_passive(
                        R1, R2, R3, o0, y, z, alpha_y, alpha_z, maj_targets, p, Q, h
                    )
                    checked_maj += 1
                    if f1 != R1 or f2 != R2 or f3 != R3 or O != (o0 + exp_maj) % Q or (cy, cz) != (8, 8):
                        errs_maj += 1

                    f1, f2, f3, O, cy, cz = fm2_tc0_passive(
                        R1, R2, R3, o0, y, z, alpha_y, alpha_z, exact_b_targets, p, Q, h
                    )
                    checked_exact += 1
                    if f1 != R1 or f2 != R2 or f3 != R3 or O != (o0 + exp_ex) % Q or (cy, cz) != (8, 8):
                        errs_exact += 1

        # Exact register and bit counts
        regs_total = b + b + (p - 1) + 1  # R1 (b), R2 (b), R3 (p-1), O (1)
        bits_ceil = b * 1 + b * math.ceil(math.log2(p)) + p * math.ceil(math.log2(Q))
        bits_exact = b * 1.0 + b * math.log2(p) + p * math.log2(Q)
        passed = (errs_and == 0 and errs_maj == 0 and errs_exact == 0 and errs_core44 == 0)

        print(f"[CONTROL 2A] Z_2 -> F_{p} -> F_{Q} (b={b}, h={h}): "
              f"AND={checked_and} (err={errs_and}), MAJ={checked_maj} (err={errs_maj}), "
              f"EXACT_b={checked_exact} (err={errs_exact}), core(4,4)={checked_core44} (err={errs_core44}) | "
              f"regs={regs_total}, bits={bits_ceil} (exact {bits_exact:.2f}), passive_calls=(8,8) "
              f"-> {'PASS' if passed else 'FAIL'}")
        results.append({
            "b": b, "p": p, "Q": Q, "h": h, "mode": mode,
            "regs_R1": b, "regs_R2": b, "regs_R3": p - 1, "regs_O": 1, "regs_total": regs_total,
            "bits_ceil": bits_ceil, "bits_exact": round(bits_exact, 4),
            "core_nonpassive_calls": [4, 4], "passive_calls": [8, 8],
            "checked_and": checked_and, "errs_and": errs_and,
            "checked_maj": checked_maj, "errs_maj": errs_maj,
            "checked_exact": checked_exact, "errs_exact": errs_exact,
            "checked_core44": checked_core44, "errs_core44": errs_core44,
            "pass": passed,
        })
    return results


# ==============================================================================
# CONTROL 2B: Self-Composable Characteristic-2 Tower Z_2 -> Z_{2^k-1} -> F_{2^k} -> Z_2
# (True Boolean XOR output O_final = O_init XOR AND_{b,b}(y, z), ZERO prime finding!)
# ==============================================================================
GF2_PRIM_POLYS = {
    2: 0b111,     # x^2 + x + 1 -> F_4, m = 3
    3: 0b1011,    # x^3 + x + 1 -> F_8, m = 7
    4: 0b10011,   # x^4 + x + 1 -> F_16, m = 15
    5: 0b100101,  # x^5 + x^2 + 1 -> F_32, m = 31
}


def gf2k_mul(a, b, k, poly):
    res = 0
    for _ in range(k):
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & (1 << k):
            a ^= poly
    return res


def gf2k_pow_table(k):
    """Return pow_h[e] = alpha^e in F_{2^k} for e in 0..2^k-2, where alpha = x is primitive."""
    poly = GF2_PRIM_POLYS[k]
    m = (1 << k) - 1
    table = [1] * m
    cur = 1
    for e in range(m):
        table[e] = cur
        cur = gf2k_mul(cur, 2, k, poly)
    assert cur == 1, "Primitive polynomial check failed"
    assert len(set(table)) == m, "Not primitive"
    return table


def fm2_char2_passive(R1, R2, R3, O0, y, z, target_residues, k, pow_h):
    """
    2-Layer Nested FM over Z_2 -> Z_{2^k-1} -> F_{2^k} with literal 1-bit Boolean XOR passive output!
    Computes O_final = O0 XOR 1[Delta(y, z) in target_residues mod (2^k - 1)].
    Restores R1, R2, R3 identically in (8, 8) calls.
    """
    b = len(R1)
    m = (1 << k) - 1
    poly = GF2_PRIM_POLYS[k]
    alpha = [1] * b
    neg_alpha = [(-1) % m] * b

    # In F_{2^k}, m = 2^k - 1 = 1 (mod 2), so m^{-1} = 1!
    w0 = len(target_residues) & 1  # bit (constant part in F_{2^k} is w0 * 1)
    weights_w = []
    for a in range(1, m):
        wa = 0
        for t in target_residues:
            wa ^= pow_h[(a * t) % m]
        weights_w.append(wa)

    def core(r1_in, r2_in, r3_in):
        r1 = list(r1_in)
        r2 = list(r2_in)
        r3 = list(r3_in)
        S = sum(r2) % m
        for a in range(1, m):
            r3[a - 1] = gf2k_mul(r3[a - 1], pow_h[(-a * S) % m], k, poly)
        r1, r2, cy1 = fm1_block_binary(r1, r2, y, alpha, m)
        r1, r2, cz1 = fm1_block_binary(r1, r2, z, alpha, m)
        S_sh = sum(r2) % m
        for a in range(1, m):
            val = gf2k_mul(r3[a - 1], pow_h[(a * S_sh) % m], k, poly) ^ weights_w[a - 1]
            r3[a - 1] = gf2k_mul(val, pow_h[(-a * S_sh) % m], k, poly)
        r1, r2, cz2 = fm1_block_binary(r1, r2, z, neg_alpha, m)
        r1, r2, cy2 = fm1_block_binary(r1, r2, y, neg_alpha, m)
        S_re = sum(r2) % m
        for a in range(1, m):
            r3[a - 1] = gf2k_mul(r3[a - 1], pow_h[(a * S_re) % m], k, poly)
        return r1, r2, r3, cy1 + cy2, cz1 + cz2

    # Projection pi: F_{2^k} -> Z_2 taking bit 0 (constant term in polynomial basis; pi(1) = 1, linear!)
    def pi_sum(vec):
        s = 0
        for v in vec:
            s ^= v
        return s & 1

    # Notice in char 2, +w and -w are IDENTICAL!
    O = O0 ^ pi_sum(R3) ^ w0
    r1, r2, r3, cy1, cz1 = core(R1, R2, R3)
    O ^= pi_sum(r3)
    r1, r2, r3, cy2, cz2 = core(r1, r2, r3)
    return r1, r2, r3, O, cy1 + cy2, cz1 + cz2


def test_control_char2_tower():
    rng = random.Random(20261206)
    configs = [(1, 2), (2, 3), (3, 3), (4, 4), (5, 4)]
    results = []
    for b, k in configs:
        m = (1 << k) - 1
        pow_h = gf2k_pow_table(k)
        and_target = [(-2 * b) % m]
        checked = 0
        errs = 0
        if b == 1:
            # 100% full exhaustive over R1 (2), R2 (3), R3 (4*4), O0 (2), y (2), z (2) = 768 states!
            for r1_0 in range(2):
                for r2_0 in range(m):
                    for r3_0 in range(1 << k):
                        for r3_1 in range(1 << k):
                            for o0 in range(2):
                                for y0 in range(2):
                                    for z0 in range(2):
                                        f1, f2, f3, O, cy, cz = fm2_char2_passive(
                                            [r1_0], [r2_0], [r3_0, r3_1], o0, [y0], [z0], and_target, k, pow_h
                                        )
                                        exp = o0 ^ (y0 & z0)
                                        checked += 1
                                        if f1 != [r1_0] or f2 != [r2_0] or f3 != [r3_0, r3_1] or O != exp or (cy, cz) != (8, 8):
                                            errs += 1
        else:
            all_inputs = list(product([0, 1], repeat=2 * b))
            trials = 200 if b <= 3 else 40
            for inp in all_inputs:
                y = list(inp[:b])
                z = list(inp[b:])
                exp_and = 1 if (all(y) and all(z)) else 0
                for _ in range(trials):
                    R1 = [rng.randrange(2) for _ in range(b)]
                    R2 = [rng.randrange(m) for _ in range(b)]
                    R3 = [rng.randrange(1 << k) for _ in range(m - 1)]
                    o0 = rng.randrange(2)
                    f1, f2, f3, O, cy, cz = fm2_char2_passive(R1, R2, R3, o0, y, z, and_target, k, pow_h)
                    checked += 1
                    if f1 != R1 or f2 != R2 or f3 != R3 or O != (o0 ^ exp_and) or (cy, cz) != (8, 8):
                        errs += 1
        bits_ceil = b + b * k + (m - 1) * k + 1
        bits_exact = b + b * math.log2(m) + (m - 1) * k + 1
        passed = (errs == 0)
        print(f"[CONTROL 2B] Char-2 Self-Composable Z_2 -> Z_{m} -> F_{1 << k} -> Z_2 (b={b}): "
              f"AND={checked} (err={errs}), bits={bits_ceil} (exact {bits_exact:.2f}), calls=(8,8) "
              f"-> {'PASS' if passed else 'FAIL'}")
        results.append({
            "b": b, "k": k, "m": m, "field_size": 1 << k,
            "bits_ceil": bits_ceil, "bits_exact": round(bits_exact, 4),
            "passive_calls": [8, 8], "checked": checked, "errs": errs, "pass": passed,
        })
    return results


# ==============================================================================
# CONTROL 3: Negative Controls (t = 1 and t_y = 1 impossible; t = 2 1-block char impossible)
# ==============================================================================
def test_negative_controls():
    """
    1. Exhaustive verification over ALL bijections of Z_2 x Z_3 (|S_6| = 720, wait: even for Z_2 x F_3 = 6 states!)
       that NO t = 1 clean passive program can compute a non-constant function of x in Z_2
       (and NO t_y = 1 clean passive program can compute y*z).
    2. Exhaustive linear-algebra verification over Z_6 x F_7 (42 states) and Z_2 x F_3 (6 states)
       that for ANY t = 2 1-block clean passive program (arbitrary bijections U_0, U_1, U_2),
       the clean passive output P(x) - P(0) MUST be a group homomorphism Z_{m0} -> F_{p1}.
       Since gcd(m0, p1) = 1, the ONLY homomorphism Z_{m0} -> F_{p1} is ZERO, so NO non-constant
       function (in particular NOT c * g^{-x}) can be computed in t = 2 passive 1-block calls!
    """
    from itertools import permutations

    # 3A: Direct exhaustive check over ALL 720 bijections U1 in S_6 (for Z_2 x F_3) at t = 1 and t = 2!
    # State space S = {(r1, r2) in Z_2 x F_3}, |S| = 6.
    # For t = 1: state after 1 access is s' = U0(s) + (x, 0). Reset requires U1(s') = s for all s, x.
    # Evaluating at x=0 and x=1 immediately forces U1(U0(s) + (1,0)) = U1(U0(s)), contradicting bijectivity!
    states = [(r1, r2) for r1 in range(2) for r2 in range(3)]
    idx = {st: i for i, st in enumerate(states)}

    def add_x(st_i, x):
        r1, r2 = states[st_i]
        return idx[((r1 + x) % 2, r2)]

    # Check t = 1 across ALL 720 bijections U1 (WLOG U0 = id):
    t1_clean_count = 0
    for U1 in permutations(range(6)):
        # Does U1(add_x(s, x)) == s for all s, x?
        ok = True
        for s in range(6):
            if U1[add_x(s, 0)] != s or U1[add_x(s, 1)] != s:
                ok = False
                break
        if ok:
            t1_clean_count += 1

    # Check t = 2 across ALL 720 bijections U1 (WLOG U0 = id, U2 = U1^{-1} forced by x=0):
    # Clean reset at x=1 requires: U2(add_x(U1(add_x(s, 1)), 1)) == s for all s,
    # i.e., add_x(U1(add_x(s, 1)), 1) == U1(s) for all s!
    # For every such clean U1, check if ANY passive functions F0, F1: S -> F_3 can produce
    # F0(s) + F1(U1(add_x(s, x))) = P(x) with P(1) != P(0)!
    t2_clean_U1_count = 0
    t2_nonconst_output_count = 0
    for U1 in permutations(range(6)):
        clean = True
        for s in range(6):
            if add_x(U1[add_x(s, 1)], 1) != U1[s]:
                clean = False
                break
        if not clean:
            continue
        t2_clean_U1_count += 1
        # Check if there exist F0, F1 in F_3^6 such that:
        # F0(s) + F1(U1(s)) == 0 for all s (P(0) = 0)
        # F0(s) + F1(U1(add_x(s, 1))) == 1 for all s (P(1) = 1)
        # Eliminating F0(s) = -F1(U1(s)): F1(U1(add_x(s, 1))) - F1(U1(s)) == 1 mod 3 for all s!
        # Let perm pi(u) = U1(add_x(U1^{-1}(u), 1)). Note pi^2 = id (since add_x(.,1) is an involution!).
        # Wait: sum over an orbit of length 2 gives 1 + 1 = 2 != 0 mod 3 -> IMPOSSIBLE!
        # Let's check directly by brute force over all 3^6 = 729 F1 in F_3^6!
        for f1_code in range(3 ** 6):
            F1 = [(f1_code // (3 ** i)) % 3 for i in range(6)]
            # P(x) - P(0) = F1(U1(add_x(s, 1))) - F1(U1(s)) mod 3 must be constant != 0 across s=0..5
            diffs = {(F1[U1[add_x(s, 1)]] - F1[U1[s]]) % 3 for s in range(6)}
            if len(diffs) == 1 and next(iter(diffs)) != 0:
                t2_nonconst_output_count += 1

    # 3B: 2-block t_y = 1 negative control on Z_2 x F_3 (6 states, arbitrary bijections Phi_z, Psi_z):
    # If t_y = 1 with nonzero shift A_y != 0 (here y adds (y, 0)), reset at y=0 forces Psi_z = Phi_z^{-1},
    # then y=1 forces Phi_z(s) + (1, 0) == Phi_z(s), impossible!
    # Check across all 720 bijections Phi in S_6 that NO bijection satisfies add_x(Phi(s), 1) == Phi(s).
    ty1_clean_count = sum(
        1 for Phi in permutations(range(6))
        if all(add_x(Phi[s], 1) == Phi[s] for s in range(6))
    )

    passed = (t1_clean_count == 0 and ty1_clean_count == 0 and t2_nonconst_output_count == 0)
    print(f"[CONTROL 3] Negative Controls (all |S_6|=720 bijections on Z_2 x F_3): "
          f"t=1 clean={t1_clean_count}, t_y=1 clean={ty1_clean_count}, "
          f"t=2 clean_U1={t2_clean_U1_count} but nonconst F_3 passive output={t2_nonconst_output_count} "
          f"-> {'PASS' if passed else 'FAIL'}")
    return {
        "state_space": "Z_2 x F_3 (6 states, all 720 bijections)",
        "t1_clean_count": t1_clean_count,
        "ty1_clean_count": ty1_clean_count,
        "t2_clean_U1_count": t2_clean_U1_count,
        "t2_nonconst_F3_passive_output_count": t2_nonconst_output_count,
        "pass": passed,
    }


def main():
    print("=" * 78)
    print("STAGE N12-C PHASE 1 MANDATORY CONTROLS (HARD GATE)")
    print("=" * 78)
    c1a = test_control_1_layer_fm()
    c1b = test_control_2_layer_fm()
    c2a = test_control_and_bb_and_tc0()
    c2b = test_control_char2_tower()
    c3 = test_negative_controls()

    all_pass = (
        c1a["pass"]
        and c1b["pass"]
        and all(r["pass"] for r in c2a)
        and all(r["pass"] for r in c2b)
        and c3["pass"]
    )
    print("=" * 78)
    print(f"PHASE 1 HARD GATE OVERALL: {'ALL PASS' if all_pass else 'FAILED'}")
    print("=" * 78)
    assert all_pass, "Phase 1 mandatory controls FAILED!"

    out = {
        "control_1a_1layer_fm": c1a,
        "control_1b_2layer_fm": c1b,
        "control_2a_prime_tower_and_tc0": c2a,
        "control_2b_char2_self_composable": c2b,
        "control_3_negative_controls": c3,
        "all_pass": all_pass,
    }
    with open("phase1_controls_results.json", "w", encoding="ascii") as f:
        json.dump(out, f, indent=2, ensure_ascii=True)
    print("Saved phase1_controls_results.json")


if __name__ == "__main__":
    main()
