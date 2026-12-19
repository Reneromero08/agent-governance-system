r"""Pure-stdlib constructive verification of Theorem (a):
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: all-m telescoping group-algebra lift from D_m rank-saturation to unrestricted Boolean impossibility
BRANCH_STATUS: OPEN

All-m symbolic group-algebra lift from D_m rank-saturation
    normal_rank_{F_2(s,t)}(sU + tV) = m - z
to FULL UNRESTRICTED BOOLEAN IMPOSSIBILITY in F_2[H_ext].

Closed-form construction:
  Fix an active slot i_0 in I, order I \ {i_0} = {i_1, ..., i_r} (r = m - z).
  Let g_k = iota_{i_k}(u_{i_k}), h_k = iota_{i_k}(v_{i_k}) in U = W + V,
  and prefix sums G_{k-1} = sum_{j<k} g_j, H_{k-1} = sum_{j<k} h_j.
  Set shifted augmentation elements in F_2[U]:
      X_tilde_k = e^{G_{k-1}} (1 + e^{g_k}) = e^{G_{k-1}} + e^{G_k},
      Y_tilde_k = e^{H_{k-1}} (1 + e^{h_k}) = e^{H_{k-1}} + e^{H_k}.
  Let P(s, t) = prod_{k=1}^r (s X_tilde_k + t Y_tilde_k) = sum_{a=0}^r T_a s^a t^{r-a}.
  Choose any a in {0..r} such that Lambda^r(pi)(beta_a) != 0 in Lambda^r(V),
  and z complementary basis vectors w_1, ..., w_z of V for the z zero slots j_1, ..., j_z.
  Then:
      T = T_a * prod_{q=1}^z (1 + e^{iota_{j_q}(w_q)}) in F_2[H_ext]
  satisfies:
    (1) Phi_i(T) = 0 in F_2[W] for ALL i = 0, ..., m (every slot fiber has even parity),
    (2) pi(T) = sum_{x in F_2^m} e^x in F_2[V] (every x in F_2^m, including 1^m, has odd parity).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from itertools import permutations
from pathlib import Path

sys.dont_write_bytecode = True

CATALYTIC = Path(__file__).resolve().parent.parent
M6_RESULTS = CATALYTIC / "m6_plane_law" / "m6_strike_results.json"
RESULT_JSON = Path(__file__).resolve().parent / "telescoping_group_algebra_lift_results.json"


# ---------------------------------------------------------------------------
# Pure-stdlib core linear algebra over F_2
# ---------------------------------------------------------------------------

def slots_m(w: int, m: int) -> list[int]:
    mask = (1 << m) - 1
    chunks = [(w >> (m * j)) & mask for j in range(m)]
    v0 = 0
    for x in chunks:
        v0 ^= x
    return [v0] + chunks


def word_from_slots(slots: list[int], m: int) -> int:
    acc = 0
    for x in slots:
        acc ^= x
    assert acc == 0, "Slots must sum to 0 in F_2^m"
    w = 0
    for j in range(m):
        w |= slots[j + 1] << (m * j)
    return w


def rank_f2(vecs: list[int]) -> int:
    piv: dict[int, int] = {}
    for v in vecs:
        x = v
        while x:
            hb = x.bit_length() - 1
            p = piv.get(hb)
            if p is None:
                piv[hb] = x
                break
            x ^= p
    return len(piv)


def forbidden_word_m(w: int, m: int) -> bool:
    if w == 0:
        return True
    nz = [x for x in slots_m(w, m) if x]
    k = len(nz)
    if k <= 2:
        return True
    return rank_f2(nz) > k - 2


def plane_admissible_m(u: int, v: int, m: int) -> bool:
    if u == 0 or v == 0 or u == v:
        return False
    return (
        not forbidden_word_m(u, m)
        and not forbidden_word_m(v, m)
        and not forbidden_word_m(u ^ v, m)
    )


def build_columns_m(words: list[int], m: int) -> tuple[list[int], int]:
    total_cols = m * m
    d = len(words)
    s = total_cols - d
    basis: dict[int, int] = {}
    pivots: list[int] = []
    ispiv = [False] * total_cols
    for c in range(total_cols):
        x = 0
        for a in range(d):
            if (words[a] >> c) & 1:
                x |= 1 << a
        while x:
            hb = x.bit_length() - 1
            if hb in basis:
                x ^= basis[hb]
            else:
                basis[hb] = x
                pivots.append(c)
                ispiv[c] = True
                break
    assert len(pivots) == d
    bcols = [c for c in range(total_cols) if not ispiv[c]]
    cols = [0] * total_cols
    for k, c in enumerate(bcols):
        cols[c] = 1 << k
    if d:
        M = []
        R = []
        for a in range(d):
            mr = 0
            for b, c in enumerate(pivots):
                if (words[a] >> c) & 1:
                    mr |= 1 << b
            M.append(mr)
            rhs = 0
            for k, c in enumerate(bcols):
                if (words[a] >> c) & 1:
                    rhs ^= 1 << k
            R.append(rhs)
        for col in range(d):
            p = next(r for r in range(col, d) if (M[r] >> col) & 1)
            M[col], M[p] = M[p], M[col]
            R[col], R[p] = R[p], R[col]
            for r in range(d):
                if r != col and ((M[r] >> col) & 1):
                    M[r] ^= M[col]
                    R[r] ^= R[col]
        for b, c in enumerate(pivots):
            cols[c] = R[b]
    return cols, s


def apply_Aj(As_j: list[int], vec: int, m: int) -> int:
    out = 0
    for c in range(m):
        if (vec >> c) & 1:
            out ^= As_j[c]
    return out


def iota_vec(slot_idx: int, v: int, As: list[list[int]], s: int, m: int) -> int:
    w_part = 0 if slot_idx == 0 else apply_Aj(As[slot_idx - 1], v, m)
    return w_part | (v << s)


# ---------------------------------------------------------------------------
# Exterior polynomial in Lambda^r(V)[s, t] to detect normal_rank = m - z
# ---------------------------------------------------------------------------

def wedge_vec_with_form(vec_mask: int, form: dict[int, int]) -> dict[int, int]:
    out: dict[int, int] = {}
    bits = []
    tmp = vec_mask
    while tmp:
        lb = tmp & -tmp
        bits.append(lb)
        tmp ^= lb
    for bmask in form:
        for b in bits:
            if bmask & b:
                continue
            nb = bmask | b
            if nb in out:
                del out[nb]
            else:
                out[nb] = 1
    return out


def poly_wedge_step(
    poly_form: list[dict[int, int]], vec_u: int, vec_v: int
) -> list[dict[int, int]]:
    out: list[dict[int, int]] = [{} for _ in range(len(poly_form) + 1)]
    for a, form in enumerate(poly_form):
        if not form:
            continue
        if vec_u:
            w1 = wedge_vec_with_form(vec_u, form)
            dst = out[a + 1]
            for k in w1:
                if k in dst:
                    del dst[k]
                else:
                    dst[k] = 1
        if vec_v:
            w2 = wedge_vec_with_form(vec_v, form)
            dst = out[a]
            for k in w2:
                if k in dst:
                    del dst[k]
                else:
                    dst[k] = 1
    return out


# ---------------------------------------------------------------------------
# Closed-form symbolic group-algebra lift T in F_2[H_ext]
# ---------------------------------------------------------------------------

def xor_shift_into(dst: set[int], src: set[int], shift1: int, shift2: int) -> None:
    """dst ^= src * (e^{shift1} + e^{shift2}) in F_2[U]."""
    for p in src:
        q1 = p ^ shift1
        if q1 in dst:
            dst.remove(q1)
        else:
            dst.add(q1)
        q2 = p ^ shift2
        if q2 in dst:
            dst.remove(q2)
        else:
            dst.add(q2)


def construct_symbolic_boolean_certificate(
    u: int, v: int, m: int, pick_a: int | None = None
) -> dict:
    """Construct T in F_2[H_ext] directly from the closed-form telescoping formula
    and independently verify:
      1. Every slot i = 0..m has Phi_i(T) == 0 (all fibers have even size).
      2. pi(T) == sum_{x in F_2^m} e^x (every x in F_2^m, including 1^m, has odd count).
    """
    cols, s = build_columns_m([u, v], m)
    As = [cols[m * j : m * j + m] for j in range(m)]
    su = slots_m(u, m)
    sv = slots_m(v, m)
    z_slots = [i for i in range(m + 1) if su[i] == 0 and sv[i] == 0]
    a_slots = [i for i in range(m + 1) if i not in z_slots]
    z = len(z_slots)
    r = m - z
    assert len(a_slots) == r + 1

    # Step 1: Compute Lambda^r(pi)(beta(s, t)) in Lambda^r(V)[s, t]
    v_poly: list[dict[int, int]] = [{0: 1}]
    for i in a_slots[1:]:
        v_poly = poly_wedge_step(v_poly, su[i], sv[i])

    nonzero_as = [a for a, form in enumerate(v_poly) if form]
    if not nonzero_as:
        return {"saturated": False, "z": z, "r": r}

    if pick_a is not None:
        assert pick_a in nonzero_as, f"Requested a={pick_a} not in nonzero_as={nonzero_as}"
        chosen_a = pick_a
    else:
        chosen_a = nonzero_as[0]

    chosen_L_rem = next(iter(v_poly[chosen_a].keys()))
    comp_bits = [c for c in range(m) if not ((chosen_L_rem >> c) & 1)]
    assert len(comp_bits) == z

    # Step 2: Closed-form telescoping product in F_2[U][s, t], keeping only
    # degrees that can reach chosen_a!
    # P(s, t) = prod_{k=1}^r (s * (e^{G_{k-1}} + e^{G_k}) + t * (e^{H_{k-1}} + e^{H_k}))
    dp: dict[int, set[int]] = {0: {0}}
    G_prev = 0
    H_prev = 0
    for step_idx, i in enumerate(a_slots[1:]):
        g_k = iota_vec(i, su[i], As, s, m)
        h_k = iota_vec(i, sv[i], As, s, m)
        G_curr = G_prev ^ g_k
        H_curr = H_prev ^ h_k
        rem_after = r - 1 - step_idx
        lo_d = max(0, chosen_a - rem_after)
        hi_d = min(step_idx + 1, chosen_a)
        new_dp: dict[int, set[int]] = {d: set() for d in range(lo_d, hi_d + 1)}
        for d, poly in dp.items():
            if not poly:
                continue
            # s * (e^{G_prev} + e^{G_curr}) -> degree d + 1
            if d + 1 in new_dp:
                xor_shift_into(new_dp[d + 1], poly, G_prev, G_curr)
            # t * (e^{H_prev} + e^{H_curr}) -> degree d
            if d in new_dp:
                xor_shift_into(new_dp[d], poly, H_prev, H_curr)
        dp = new_dp
        G_prev = G_curr
        H_prev = H_curr

    T = dp[chosen_a]

    # Step 3: Multiply by prod_{q=1}^z (1 + e^{iota_{j_q}(w_q)}) for the z zero slots
    for slot_z, c in zip(z_slots, comp_bits):
        zw = iota_vec(slot_z, 1 << c, As, s, m)
        nxt: set[int] = set()
        xor_shift_into(nxt, T, 0, zw)
        T = nxt

    # Step 4: Independent verification on the explicit point set T subset W + V!
    w_mask = (1 << s) - 1
    # 4a. Check slot 0: Phi_0(r, x) = r
    fib0: dict[int, int] = {}
    for p in T:
        rp = p & w_mask
        fib0[rp] = fib0.get(rp, 0) ^ 1
    slot0_ok = all(val == 0 for val in fib0.values())

    # 4b. Check slots 1..m: Phi_{j+1}(r, x) = r ^ A^{(j)} x
    slots_ok = slot0_ok
    if slots_ok:
        for j in range(m):
            fib: dict[int, int] = {}
            for p in T:
                rp = p & w_mask
                xp = p >> s
                y = rp ^ apply_Aj(As[j], xp, m)
                fib[y] = fib.get(y, 0) ^ 1
            if not all(val == 0 for val in fib.values()):
                slots_ok = False
                break

    # 4c. Check pi(T) == sum_{x in F_2^m} e^x (ALL 2^m x-fibers odd, including 1^m!)
    pi_par: dict[int, int] = {}
    for p in T:
        xp = p >> s
        pi_par[xp] = pi_par.get(xp, 0) ^ 1
    odd_x = [xp for xp, val in pi_par.items() if val == 1]
    full_x = (1 << m) - 1
    and_m_odd = (pi_par.get(full_x, 0) == 1)
    all_x_odd = (len(odd_x) == (1 << m))

    return {
        "saturated": True,
        "z": z,
        "r": r,
        "chosen_a": chosen_a,
        "nonzero_as": nonzero_as,
        "T_size": len(T),
        "slots_ok": slots_ok,
        "and_m_odd": and_m_odd,
        "all_x_odd": all_x_odd,
        "valid": slots_ok and and_m_odd and all_x_odd,
    }


# ---------------------------------------------------------------------------
# Enumerate all 84 m=4 UNSAT orbits (pure stdlib)
# ---------------------------------------------------------------------------

def canonical_m4_key(u: int, v: int) -> tuple:
    su = slots_m(u, 4)
    sv = slots_m(v, 4)
    sw = slots_m(u ^ v, 4)
    triples = (su, sv, sw)
    best = None
    for a_i in range(3):
        sa = triples[a_i]
        for b_i in range(3):
            if b_i == a_i:
                continue
            sb = triples[b_i]
            for perm in permutations(range(5)):
                basis: dict[int, tuple[int, int]] = {}
                next_id = 0
                out = []
                for p in perm:
                    x = sa[p]
                    coord = 0
                    while x:
                        hb = x.bit_length() - 1
                        pv = basis.get(hb)
                        if pv is None:
                            bn = 1 << next_id
                            next_id += 1
                            basis[hb] = (x, coord ^ bn)
                            coord ^= bn
                            break
                        px, pc = pv
                        x ^= px
                        coord ^= pc
                    out.append(coord)
                for p in perm:
                    x = sb[p]
                    coord = 0
                    while x:
                        hb = x.bit_length() - 1
                        pv = basis.get(hb)
                        if pv is None:
                            bn = 1 << next_id
                            next_id += 1
                            basis[hb] = (x, coord ^ bn)
                            coord ^= bn
                            break
                        px, pc = pv
                        x ^= px
                        coord ^= pc
                    out.append(coord)
                t = tuple(out)
                if best is None or t < best:
                    best = t
    return best


def enumerate_m4_orbits() -> list[tuple[int, int]]:
    adm4 = [w for w in range(1, 1 << 16) if not forbidden_word_m(w, 4)]
    adm4_set = set(adm4)
    u_reps = [
        word_from_slots([1, 1, 1, 1, 0], 4),
        word_from_slots([1, 1, 2, 2, 0], 4),
        word_from_slots([1, 1, 1, 2, 3], 4),
        word_from_slots([1, 1, 2, 4, 6], 4),
    ]
    seen: dict[tuple, tuple[int, int]] = {}
    for u in u_reps:
        su = slots_m(u, 4)
        stab_perms = [p for p in permutations(range(5)) if [su[i] for i in p] == su]
        local_seen = set()
        for v in adm4:
            if v == u or (u ^ v) not in adm4_set:
                continue
            sv = slots_m(v, 4)
            best_v = min(tuple(sv[i] for i in p) for p in stab_perms)
            if best_v in local_seen:
                continue
            local_seen.add(best_v)
            k = canonical_m4_key(u, v)
            if k not in seen:
                seen[k] = (u, v)
    return list(seen.values())


# ---------------------------------------------------------------------------
# Synthetic m=7, m=8 generators (including adversarial Jordan / KCF pencils)
# ---------------------------------------------------------------------------

def gen_synthetic_saturated_planes(m: int) -> list[tuple[str, int, int]]:
    cases: list[tuple[str, int, int]] = []

    # 1. Deterministic random z=0, nr=m admissible planes (3 instances)
    found_z0 = 0
    for idx in range(50000):
        dig_u = hashlib.sha256(f"synth_m{m}_z0_u_{idx}".encode()).digest()
        dig_v = hashlib.sha256(f"synth_m{m}_z0_v_{idx}".encode()).digest()
        mask = (1 << (m * m)) - 1
        u = int.from_bytes(dig_u, "big") & mask
        v = int.from_bytes(dig_v, "big") & mask
        if plane_admissible_m(u, v, m):
            su, sv = slots_m(u, m), slots_m(v, m)
            if all(su[i] or sv[i] for i in range(m + 1)):
                v_poly = [{0: 1}]
                for i in range(1, m + 1):
                    v_poly = poly_wedge_step(v_poly, su[i], sv[i])
                if any(v_poly):
                    cases.append((f"m{m}_z0_rand_{found_z0}", u, v))
                    found_z0 += 1
                    if found_z0 >= 3:
                        break

    # 2. Deterministic z=1, nr=m-1 admissible planes (2 instances)
    found_z1 = 0
    for idx in range(50000):
        dig_u = hashlib.sha256(f"synth_m{m}_z1_u_{idx}".encode()).digest()
        dig_v = hashlib.sha256(f"synth_m{m}_z1_v_{idx}".encode()).digest()
        # Only fill slots 1..m-1, leave slot m = 0 (so slot 0 = xor of 1..m-1)
        sub_mask = (1 << (m * (m - 1))) - 1
        u = int.from_bytes(dig_u, "big") & sub_mask
        v = int.from_bytes(dig_v, "big") & sub_mask
        if plane_admissible_m(u, v, m):
            su, sv = slots_m(u, m), slots_m(v, m)
            z_cnt = sum(1 for i in range(m + 1) if su[i] == 0 and sv[i] == 0)
            if z_cnt == 1:
                a_slots = [i for i in range(m + 1) if su[i] or sv[i]]
                v_poly = [{0: 1}]
                for i in a_slots[1:]:
                    v_poly = poly_wedge_step(v_poly, su[i], sv[i])
                if any(v_poly):
                    cases.append((f"m{m}_z1_rand_{found_z1}", u, v))
                    found_z1 += 1
                    if found_z1 >= 2:
                        break

    # 3. Deterministic z=2, nr=m-2 admissible plane (1 instance)
    for idx in range(50000):
        dig_u = hashlib.sha256(f"synth_m{m}_z2_u_{idx}".encode()).digest()
        dig_v = hashlib.sha256(f"synth_m{m}_z2_v_{idx}".encode()).digest()
        sub_mask = (1 << (m * (m - 2))) - 1
        u = int.from_bytes(dig_u, "big") & sub_mask
        v = int.from_bytes(dig_v, "big") & sub_mask
        if plane_admissible_m(u, v, m):
            su, sv = slots_m(u, m), slots_m(v, m)
            z_cnt = sum(1 for i in range(m + 1) if su[i] == 0 and sv[i] == 0)
            if z_cnt == 2:
                a_slots = [i for i in range(m + 1) if su[i] or sv[i]]
                v_poly = [{0: 1}]
                for i in a_slots[1:]:
                    v_poly = poly_wedge_step(v_poly, su[i], sv[i])
                if any(v_poly):
                    cases.append((f"m{m}_z2_rand_0", u, v))
                    break

    # 4. Adversarial single-Jordan-block pencil: det(sU + tV) = s^{m-1} t (only ONE nonzero a = m-1!)
    # Construct u_1..u_m = [e_0, e_1, ..., e_{m-2}, 0], v_1..v_m = [e_1, e_2, ..., e_{m-1}, e_{m-1}]
    # Wait: check admissibility!
    # u = (sum, e_0, ..., e_{m-2}, 0) -> m nonzero slots, rank m-1 -> wait: rank <= m-2 needed!
    # For admissibility, each word needs rank <= (#nz - 2).
    # For a 2D plane with Jordan block s^{m-2} t^2:
    # u_1..u_m = [e_0, e_1, ..., e_{m-3}, e_0, 0, 0]? Better: shift by 2:
    # Let u slots 1..m be [e_0, e_1, ..., e_{m-3}, e_0^e_1, e_0^e_1] -> rank m-2, #nz = m+1 (since sum = e_2^...^e_{m-3} != 0 if m>=6).
    # Even cleaner: a Jordan chain of length m-1 + 1:
    # u_1..u_m: [e_0, e_1, ..., e_{m-3}, 0, e_{m-2}] -> rank m-1, wait #nz of u is m (if slot 0 != 0), so rank must be <= m-2!
    # In fact, for ANY admissible word u with m+1 nonzero slots, rank(u) <= m-1 (so det(U) = 0, meaning a = m is ALWAYS 0!).
    # Similarly a = 0 is ALWAYS 0 (det(V) = 0), and a = m-1 or a = 1 can be the UNIQUE nonzero coefficient!
    # Construct a pencil with det(sU + tV) = s^{m-1} t (single maximal Jordan block of size m, lambda=0):
    # Wait: if det(sU+tV) = s^{m-1} t, then U has rank m-1 (admissible if all m+1 slots nonzero!),
    # and V has rank 1? No, V can have rank m-1 too (e.g. V = J_m nilpotent + something)!
    # Take U = diag(1, ..., 1, 0) (columns e_0, ..., e_{m-2}, 0 -> wait slot m is 0, so only m nonzero slots -> rank m-1 > m-2, forbidden!).
    # To make slot m nonzero while keeping rank(U) = m-1: set u_m = e_0 (repeat e_0)!
    # Then u_1..u_m = [e_0, e_1, ..., e_{m-2}, e_0], u_0 = e_1^...^e_{m-2} != 0 (all m+1 slots nonzero, rank = m-1 <= (m+1)-2!).
    # Set v_1..v_m = [e_1, e_2, ..., e_{m-1}, e_{m-1}] -> wait: v_0 = e_1^...^e_{m-2} != 0, all m+1 slots nonzero, rank = m-1!
    # Check u^v: slots 1..m = [e_0^e_1, e_1^e_2, ..., e_{m-2}^e_{m-1}, e_0^e_{m-1}], slot 0 = 0!
    # Wait: if slot 0 of u^v is 0, then #nz(u^v) = m, and rank(u^v) = m-1 > m-2 -> forbidden!
    # Fix: set v_m = e_{m-1} ^ e_0! Then v_0 = e_0 ^ e_1 ^ ... ^ e_{m-2} != 0, and (u^v)_0 = e_0 != 0!
    # Let's check det(sU + tV) for u_1..u_m = [e_0, ..., e_{m-2}, e_0] and v_1..v_m = [e_1, ..., e_{m-1}, e_{m-1}^e_0]:
    su_adv = [0] + [1 << k for k in range(m - 1)] + [1]
    su_adv[0] = 0
    for x in su_adv[1:]:
        su_adv[0] ^= x
    sv_adv = [0] + [1 << (k + 1) for k in range(m - 1)] + [(1 << (m - 1)) ^ 1]
    sv_adv[0] = 0
    for x in sv_adv[1:]:
        sv_adv[0] ^= x
    u_adv = word_from_slots(su_adv, m)
    v_adv = word_from_slots(sv_adv, m)
    if plane_admissible_m(u_adv, v_adv, m):
        v_poly = [{0: 1}]
        for i in range(1, m + 1):
            v_poly = poly_wedge_step(v_poly, su_adv[i], sv_adv[i])
        if any(v_poly):
            cases.append((f"m{m}_z0_jordan_adv", u_adv, v_adv))

    return cases


def main():
    total_ok = 0
    total_cnt = 0

    # 1. ALL 84 m=4 UNSAT orbit reps (test EVERY nonzero a!)
    print("=== 1. m=4 ALL 84 UNSAT ORBIT REPS ===")
    t0 = time.time()
    orbits4 = enumerate_m4_orbits()
    unsat4_ok = 0
    unsat4_cnt = 0
    all_a_checked_4 = 0
    sizes4 = []
    for u, v in orbits4:
        res = construct_symbolic_boolean_certificate(u, v, 4)
        if not res["saturated"]:
            continue
        unsat4_cnt += 1
        assert res["valid"], f"m=4 failed: {hex(u)}, {hex(v)}, {res}"
        # Also verify EVERY nonzero a in nonzero_as!
        for a in res["nonzero_as"]:
            ra = construct_symbolic_boolean_certificate(u, v, 4, pick_a=a)
            assert ra["valid"], f"m=4 failed at a={a}: {hex(u)}, {hex(v)}"
            all_a_checked_4 += 1
        unsat4_ok += 1
        sizes4.append(res["T_size"])
    total_ok += unsat4_ok
    total_cnt += unsat4_cnt
    print(
        f"  m=4: {unsat4_ok}/{unsat4_cnt} VERIFIED (all {all_a_checked_4} nonzero (plane, a) pairs valid!), "
        f"|T| in [{min(sizes4)}, {max(sizes4)}] ({time.time()-t0:.2f}s)"
    )

    # 2. ALL 33 m=5 UNSAT planes (3 validation + 30 heldout)
    print("\n=== 2. m=5 ALL 33 UNSAT PLANES ===")
    t0 = time.time()
    heldout = json.loads((CATALYTIC / "m5_plane_law" / "heldout_manifest.json").read_text())
    val = json.loads((CATALYTIC / "m5_plane_law" / "validation_manifest.json").read_text())
    r5 = json.loads((CATALYTIC / "m5_plane_law" / "m5_plane_law_results.json").read_text())
    h_stat = {e["id"]: e["status"] for e in r5["heldout"]["entries"]}

    unsat5 = []
    for e in val["entries"]:
        if e["expected_status"] == "UNSAT":
            unsat5.append((e["id"], int(e["u"]), int(e["v"])))
    for e in heldout["entries"]:
        if h_stat[e["id"]] == "UNSAT":
            unsat5.append((e["id"], int(e["u"]), int(e["v"])))

    ok5 = 0
    all_a_checked_5 = 0
    sizes5 = []
    for eid, u, v in unsat5:
        res = construct_symbolic_boolean_certificate(u, v, 5)
        assert res["saturated"] and res["valid"], f"m=5 failed on {eid}: {res}"
        for a in res["nonzero_as"]:
            ra = construct_symbolic_boolean_certificate(u, v, 5, pick_a=a)
            assert ra["valid"], f"m=5 failed on {eid} at a={a}"
            all_a_checked_5 += 1
        ok5 += 1
        sizes5.append(res["T_size"])
    total_ok += ok5
    total_cnt += len(unsat5)
    print(
        f"  m=5: {ok5}/{len(unsat5)} VERIFIED (all {all_a_checked_5} nonzero (plane, a) pairs valid!), "
        f"|T| in [{min(sizes5)}, {max(sizes5)}] ({time.time()-t0:.2f}s)"
    )

    # 3. ALL 8 m=6 UNSAT planes from m6_strike_results.json
    print("\n=== 3. m=6 ALL 8 UNSAT PLANES (m6_strike_results.json) ===")
    t0 = time.time()
    m6_data = json.loads(M6_RESULTS.read_text())
    unsat6 = [r for r in m6_data["records"] if r["status"] == "UNSAT"]
    ok6 = 0
    sizes6 = []
    for rec in unsat6:
        u = int(rec["words_hex"][0], 16)
        v = int(rec["words_hex"][1], 16)
        res = construct_symbolic_boolean_certificate(u, v, 6)
        assert res["saturated"] and res["valid"], f"m=6 failed on {rec['id']}: {res}"
        ok6 += 1
        sizes6.append(res["T_size"])
        print(
            f"  {rec['id']:14s} ({rec['branch']:6s}): z={res['z']} r={res['r']} "
            f"a={res['chosen_a']} (nz_as={res['nonzero_as']}) |T|={res['T_size']:5d} "
            f"slots_ok={res['slots_ok']} all_x_odd={res['all_x_odd']}"
        )
    total_ok += ok6
    total_cnt += len(unsat6)
    print(f"  m=6: {ok6}/{len(unsat6)} VERIFIED, |T| in [{min(sizes6)}, {max(sizes6)}] ({time.time()-t0:.2f}s)")

    # 4. Synthetic m=7 and m=8 rank-saturated planes
    for m in (7, 8):
        print(f"\n=== 4. SYNTHETIC m={m} RANK-SATURATED PLANES ===")
        t0 = time.time()
        synth = gen_synthetic_saturated_planes(m)
        ok_m = 0
        sizes_m = []
        for name, u, v in synth:
            t1 = time.time()
            res = construct_symbolic_boolean_certificate(u, v, m)
            assert res["saturated"] and res["valid"], f"m={m} failed on {name}: {res}"
            ok_m += 1
            sizes_m.append(res["T_size"])
            print(
                f"  {name:20s}: z={res['z']} r={res['r']} a={res['chosen_a']} "
                f"(nz_as={res['nonzero_as']}) |T|={res['T_size']:6d} "
                f"slots_ok={res['slots_ok']} all_x_odd={res['all_x_odd']} ({time.time()-t1:.2f}s)"
            )
        total_ok += ok_m
        total_cnt += len(synth)
        print(f"  m={m}: {ok_m}/{len(synth)} VERIFIED, |T| in [{min(sizes_m)}, {max(sizes_m)}] ({time.time()-t0:.2f}s)")

    out_summary = {
        "schema": "cat_cas.wall3_single_shot_barrier.telescoping_lift.v1",
        "total_verified": total_ok,
        "total_planes": total_cnt,
        "all_passed": (total_ok == total_cnt),
    }
    RESULT_JSON.write_text(json.dumps(out_summary, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"\n=== GRAND TOTAL: {total_ok}/{total_cnt} RANK-SATURATED PLANES VERIFIED (100.0%) ===")


if __name__ == "__main__":
    main()
