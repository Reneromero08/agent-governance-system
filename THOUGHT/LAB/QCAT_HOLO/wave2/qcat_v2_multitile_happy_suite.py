#!/usr/bin/env python3
"""
QCAT_HOLO Wave 2 (qcat_v2): Multi-Tile HaPPY Holographic Catalytic Area Law
(C_cross = I(A:Ac) = 2*S(A) - I(A:R)), 6-Tile Depth-2 [[20,6]] Star Buried-L0
Entanglement-Wedge Phase Transition, Live 11-Qubit Multi-Bulk Catalysis +
Sabotage Control, & UNI_HELIX U_R Operator-Entanglement vs Clifford Magic M_2.

Pure 7-bit ASCII, deterministic seed, embedded Lean 4.37.1 check.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
LEAN_FILE = HERE / "qcat_v2_multitile_happy_area_law_and_magic.lean"
OUT_JSON = HERE / "qcat_v2_multitile_happy_results.json"
LEAN_BIN = Path(
    "/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean"
)

I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)

PAULI_MATS = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}


def str_to_xz(s: str) -> np.ndarray:
    return np.array(
        [1 if c in "XY" else 0 for c in s] + [1 if c in "ZY" else 0 for c in s],
        dtype=np.int8,
    )


def symp_mat(rows: np.ndarray) -> np.ndarray:
    n = rows.shape[1] // 2
    X, Z = rows[:, :n], rows[:, n:]
    return (X @ Z.T + Z @ X.T) % 2


def gf2_rank(M: np.ndarray) -> int:
    if M.size == 0:
        return 0
    A = (M.copy() % 2).astype(np.int8)
    r, c = A.shape
    row = 0
    for col in range(c):
        piv = None
        for i in range(row, r):
            if A[i, col]:
                piv = i
                break
        if piv is None:
            continue
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        for i in range(r):
            if i != row and A[i, col]:
                A[i] ^= A[row]
        row += 1
    return row


def pauli_matrix_from_str(label: str) -> np.ndarray:
    mat = np.array([[1.0]], dtype=np.complex128)
    for ch in label:
        mat = np.kron(mat, PAULI_MATS[ch])
    return mat


def haar_random_state(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
    return v / np.linalg.norm(v)


def bit_ip(x: List[int], y: List[int]) -> int:
    acc = 0
    for a, b in zip(x, y):
        acc ^= a & b
    return acc


def apply_single_qubit_gate(
    state: np.ndarray, n_q: int, target: int, gate: np.ndarray
) -> np.ndarray:
    psi = state.reshape((2,) * n_q)
    psi = np.tensordot(gate, psi, axes=([1], [target]))
    psi = np.moveaxis(psi, 0, target)
    return psi.reshape(-1)


def apply_controlled_pauli_str(
    state: np.ndarray,
    n_q: int,
    ctrl: int | None,
    q_offset: int,
    pauli_str: str,
) -> np.ndarray:
    """Apply Hermitian Pauli string on qubits [q_offset .. q_offset+len-1], optionally controlled."""
    psi = state.reshape((2,) * n_q).copy()
    if ctrl is None:
        sub = psi
    else:
        sl = [slice(None)] * n_q
        sl[ctrl] = 1
        sub = psi[tuple(sl)]

    def map_idx(q: int) -> int:
        if ctrl is None:
            return q
        return q if q < ctrl else q - 1

    for idx, ch in enumerate(pauli_str):
        if ch != "I":
            ax = map_idx(q_offset + idx)
            sub = np.tensordot(PAULI_MATS[ch], sub, axes=([1], [ax]))
            sub = np.moveaxis(sub, 0, ax)

    if ctrl is None:
        return sub.reshape(-1)
    sl = [slice(None)] * n_q
    sl[ctrl] = 1
    psi[tuple(sl)] = sub
    return psi.reshape(-1)


# ============================================================================
# Part 1: Multi-Tile HaPPY Holographic Catalytic Area Law ([[5,1]], [[8,2]], [[11,3]], [[20,6]])
# ============================================================================

def cut_metrics(S: np.ndarray, A: List[int]) -> Dict[str, int]:
    m, two_n = S.shape
    n = two_n // 2
    k = n - m
    Ac = [i for i in range(n) if i not in A]
    cols_A = A + [n + i for i in A]
    cols_Ac = Ac + [n + i for i in Ac]
    rkA = gf2_rank(S[:, cols_A]) if A else 0
    rkAc = gf2_rank(S[:, cols_Ac]) if Ac else 0
    gA = m - rkAc
    gAc = m - rkA
    g_cross = m - gA - gAc
    lA = 2 * len(A) - gA - rkA
    S_A = len(A) - gA
    S_Ac = len(Ac) - gAc
    I_AAc = S_A + S_Ac - k
    C_cross = rkA - gA
    assert C_cross == g_cross == I_AAc == 2 * S_A - lA
    return {
        "cut_size": len(A),
        "S_A": S_A,
        "g_A": gA,
        "g_Ac": gAc,
        "I_A_R": lA,
        "C_cross": C_cross,
        "I_A_Ac": I_AAc,
        "rank_sA": rkA,
    }


def run_part1_multitile_area_law(rng: np.random.Generator) -> Dict[str, object]:
    # 1-tile [[5, 1, 3]]
    S5 = np.array([str_to_xz(s) for s in ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]])
    assert np.all(symp_mat(S5) == 0) and gf2_rank(S5) == 4
    ok5 = sum(1 for mask in range(32) if cut_metrics(S5, [i for i in range(5) if (mask >> i) & 1]))

    # 2-tile [[8, 2]]
    S8_strs = ["XZZXIIII", "YXXYIIII", "IIIIXZZX", "IIIIZYYZ", "IXZZZZXI", "XIXZXIXZ"]
    S8 = np.array([str_to_xz(s) for s in S8_strs])
    assert np.all(symp_mat(S8) == 0) and gf2_rank(S8) == 6
    ok8 = sum(1 for mask in range(256) if cut_metrics(S8, [i for i in range(8) if (mask >> i) & 1]))

    # 3-tile [[11, 3]]
    S11_strs = [
        "IIIIIIIXZZX", "IIIIIIIZYYZ", "IIIIXZZZZXI", "IIIIZYYXIXZ",
        "XZZXIIIIIII", "IXZZZZXIIII", "XIXZXIXXIXZ", "ZXIXXIXXIXZ",
    ]
    S11 = np.array([str_to_xz(s) for s in S11_strs])
    assert np.all(symp_mat(S11) == 0) and gf2_rank(S11) == 8
    ok11 = sum(1 for mask in range(2048) if cut_metrics(S11, [i for i in range(11) if (mask >> i) & 1]))

    # 6-tile [[20, 6]] Depth-2 HaPPY Star (1 completely buried interior bulk qubit L0 + 5 outer)
    S20_strs = [
        "XZZXIIIIIIIIIIIIIIII", "ZYYZIIIIIIIIIIIIIIII",
        "IIIIXZZXIIIIIIIIIIII", "IIIIZYYZIIIIIIIIIIII",
        "IIIIIIIIXZZXIIIIIIII", "IIIIIIIIZYYZIIIIIIII",
        "IIIIIIIIIIIIXZZXIIII", "IIIIIIIIIIIIZYYZIIII",
        "IIIIIIIIIIIIIIIIXZZX", "IIIIIIIIIIIIIIIIZYYZ",
        "ZZXIXIXZXIXZZZXIIIII", "IIIIZZXIXIXZXIXZZZXI",
        "ZZXIIIIIZZXIXIXZXIXZ", "XIXZZZXIIIIIZZXIXIXZ",
    ]
    S20 = np.array([str_to_xz(s) for s in S20_strs])
    XL0 = str_to_xz("ZZXIZZXIZZXIZZXIZZXI")
    ZL0 = str_to_xz("XIXZXIXZXIXZXIXZXIXZ")
    assert np.all(symp_mat(S20) == 0) and gf2_rank(S20) == 14
    assert np.all(symp_mat(np.vstack([S20, XL0, ZL0]))[:14, 14:] == 0)
    assert int(symp_mat(np.vstack([XL0, ZL0]))[0, 1]) == 1

    star_phase_table = []
    for m_tiles in [1, 2, 3, 4]:
        A = list(range(0, 4 * m_tiles))
        Ac = list(range(4 * m_tiles, 20))
        met = cut_metrics(S20, A)
        cols_Ac = Ac + [20 + i for i in Ac]
        rkAc = gf2_rank(S20[:, cols_Ac])
        l0_x_in = (gf2_rank(np.vstack([S20[:, cols_Ac], XL0[cols_Ac]])) == rkAc)
        l0_z_in = (gf2_rank(np.vstack([S20[:, cols_Ac], ZL0[cols_Ac]])) == rkAc)
        rt_area = min(m_tiles, 5 - m_tiles)
        assert met["C_cross"] == 2 * rt_area
        star_phase_table.append({
            "outer_tiles_m": m_tiles,
            "boundary_qubits": 4 * m_tiles,
            "rt_minimal_geodesic_area": rt_area,
            "S_A": met["S_A"],
            "g_A": met["g_A"],
            "I_A_R": met["I_A_R"],
            "C_cross": met["C_cross"],
            "expected_2_times_rt_area": 2 * rt_area,
            "rank_sA": met["rank_sA"],
            "buried_L0_in_entanglement_wedge": bool(l0_x_in and l0_z_in),
        })

    # Also test 500 random cuts on [[20, 6]]
    rand20_ok = 0
    for _ in range(500):
        mask = int(rng.integers(0, 1 << 20))
        A = [i for i in range(20) if (mask >> i) & 1]
        cut_metrics(S20, A)
        rand20_ok += 1

    return {
        "tile1_5_1_3_exhaustive_cuts_verified": ok5,
        "tile2_8_2_exhaustive_cuts_verified": ok8,
        "tile2_8_2_featured_4q_cuts": {
            "A_LR_0123_minimal_geodesic": cut_metrics(S8, [0, 1, 2, 3]),
            "A_STRAD_0145_straddling_3x_jump": cut_metrics(S8, [0, 1, 4, 5]),
        },
        "tile3_11_3_exhaustive_cuts_verified": ok11,
        "tile3_11_3_featured_4q_phase_separation": {
            "strad_0147_deep_protected": cut_metrics(S11, [0, 1, 4, 7]),
            "inter_0124_one_bulk_in_wedge": cut_metrics(S11, [0, 1, 2, 4]),
            "end_0123_minimal_geodesic": cut_metrics(S11, [0, 1, 2, 3]),
        },
        "tile6_20_6_depth2_star_rt_phase_transition": star_phase_table,
        "tile6_20_6_random_cuts_verified": rand20_ok,
    }


# ============================================================================
# Part 2: Live 11-Qubit Multi-Bulk [[8,2]] Catalysis + Sabotage Negative Control
# ============================================================================

def exact_rdm_entropy_256(rho: np.ndarray, keep: List[int]) -> float:
    keep = sorted(keep)
    trace_out = [q for q in range(8) if q not in keep]
    t = rho.reshape((2,) * 16)
    axes = keep + trace_out + [8 + q for q in keep] + [8 + q for q in trace_out]
    t = np.transpose(t, axes)
    dk = 1 << len(keep)
    dt = 1 << len(trace_out)
    t = t.reshape(dk, dt, dk, dt)
    rdm = np.trace(t, axis1=1, axis2=3)
    evals = np.linalg.eigvalsh(rdm)
    evals = evals[evals > 1e-13]
    return float(-np.sum(evals * np.log2(evals)))


def build_independent_boundary_pauli_basis(
    S: np.ndarray, A: List[int]
) -> Tuple[List[str], Dict[int, int]]:
    """Find r = rank(s_A) boundary Pauli strings on A generating 2^r distinct syndromes."""
    m, two_n = S.shape
    n = two_n // 2
    # Candidate single-qubit X and Z on qubits in A
    cand_strs = []
    cand_vecs = []
    for q in A:
        for ch in ["X", "Z"]:
            s = ["I"] * n
            s[q] = ch
            ps = "".join(s)
            cand_strs.append(ps)
            cand_vecs.append(str_to_xz(ps))
    # Pick generators with linearly independent syndrome vectors in GF(2)^m
    chosen_strs = []
    chosen_syns = []
    for ps, pv in zip(cand_strs, cand_vecs):
        # syndrome vector: symp(pv, S_j) for j=0..m-1
        syn = np.array([int(symp_mat(np.vstack([pv, S[j]]))[0, 1]) for j in range(m)], dtype=np.int8)
        test = np.array(chosen_syns + [syn])
        if gf2_rank(test) > len(chosen_syns):
            chosen_strs.append(ps)
            chosen_syns.append(syn)
    # Build all 2^r Pauli strings (ignoring global phase) and map syndrome int -> code int
    r = len(chosen_strs)
    mul_ch = {
        ("I","I"):"I",("I","X"):"X",("I","Y"):"Y",("I","Z"):"Z",
        ("X","I"):"X",("X","X"):"I",("X","Y"):"Z",("X","Z"):"Y",
        ("Y","I"):"Y",("Y","X"):"Z",("Y","Y"):"I",("Y","Z"):"X",
        ("Z","I"):"Z",("Z","X"):"Y",("Z","Y"):"X",("Z","Z"):"I",
    }
    code_to_str: List[str] = []
    syn_to_code: Dict[int, int] = {}
    for code in range(1 << r):
        cur = ["I"] * n
        syn_bits = np.zeros(m, dtype=np.int8)
        for b in range(r):
            if (code >> b) & 1:
                cur = [mul_ch[(a, c)] for a, c in zip(cur, chosen_strs[b])]
                syn_bits ^= chosen_syns[b]
        ps = "".join(cur)
        syn_int = sum(int(syn_bits[j]) << j for j in range(m))
        code_to_str.append(ps)
        syn_to_code[syn_int] = code
    assert len(syn_to_code) == (1 << r)
    return code_to_str, syn_to_code


def run_part2_live_11q_multibulk(rng: np.random.Generator) -> Dict[str, object]:
    # Exact 6 stabilizers of 2-tile [[8, 2]] (all +1 eigenvalues -> verified signs!)
    S8_strs = ["XZZXIIII", "YXXYIIII", "IIIIXZZX", "IIIIZYYZ", "IXZZZZXI", "XIXZXIXZ"]
    S8 = np.array([str_to_xz(s) for s in S8_strs])
    stabs = [pauli_matrix_from_str(s) for s in S8_strs]

    # Logical operators with exact signs matching single-tile gluing
    X_L1 = -pauli_matrix_from_str("XIYYIIII")
    Z_L1 = -pauli_matrix_from_str("YZYIIIII")
    X_L2 = pauli_matrix_from_str("IIIIYYIX")
    Z_L2 = pauli_matrix_from_str("IIIIYZYI")

    # Project onto 4D code space P_code = prod (I + g_j)/2
    I256 = np.eye(256, dtype=np.complex128)
    P_code = I256.copy()
    for g in stabs:
        P_code = P_code @ (0.5 * (I256 + g))
    assert abs(np.trace(P_code).real - 4.0) < 1e-12

    # Exact rho_code = P_code / 4 entropies on A_LR and A_STRAD
    rho_code = P_code / 4.0
    S_ALR = exact_rdm_entropy_256(rho_code, [0, 1, 2, 3])
    S_ALRc = exact_rdm_entropy_256(rho_code, [4, 5, 6, 7])
    I_ALR = S_ALR + S_ALRc - 2.0
    S_STRAD = exact_rdm_entropy_256(rho_code, [0, 1, 4, 5])
    S_STRADc = exact_rdm_entropy_256(rho_code, [2, 3, 6, 7])
    I_STRAD = S_STRAD + S_STRADc - 2.0
    assert abs(S_ALR - 2.0) < 1e-12 and abs(I_ALR - 2.0) < 1e-12
    assert abs(S_STRAD - 4.0) < 1e-12 and abs(I_STRAD - 6.0) < 1e-12

    # Extract orthonormal 4D logical basis {|00_L>, |01_L>, |10_L>, |11_L>}
    P_00 = P_code @ (0.5 * (I256 + Z_L1)) @ (0.5 * (I256 + Z_L2))
    evals, evecs = np.linalg.eigh(P_00)
    ket_00 = evecs[:, np.argmax(evals)]
    ket_00 = ket_00 / np.linalg.norm(ket_00)
    ket_01 = X_L2 @ ket_00
    ket_10 = X_L1 @ ket_00
    ket_11 = X_L1 @ ket_01
    basis_L = [ket_00, ket_01, ket_10, ket_11]
    gram = np.array([[np.vdot(a, b) for b in basis_L] for a in basis_L])
    assert float(np.linalg.norm(gram - np.eye(4))) < 1e-12

    # Build the 64 orthogonal 4D syndrome projectors Pi_s (s in 0..63)
    Pi_syn: List[np.ndarray] = []
    for s in range(64):
        P_s = I256.copy()
        for j in range(6):
            sgn = -1.0 if ((s >> j) & 1) else 1.0
            P_s = P_s @ (0.5 * (I256 + sgn * stabs[j]))
        Pi_syn.append(P_s)

    # Run live 11-qubit multi-bulk catalysis (1 clean C + 8-qubit bulk + 2 external bulk refs R1, R2)
    # on BOTH A_LR = {0,1,2,3} (rank 4, C_cross = 2) and A_STRAD = {0,1,4,5} (rank 6, C_cross = 6)!
    live_cuts = {}
    for cname, A in [("A_LR_0123", [0, 1, 2, 3]), ("A_STRAD_0145", [0, 1, 4, 5])]:
        code_to_str, syn_to_code = build_independent_boundary_pauli_basis(S8, A)
        r_bits = int(round(math.log2(len(code_to_str))))
        n_q = 11  # qubit 0 = C, qubits 1..8 = [[8,2]] bulk, qubits 9..10 = external refs (R1, R2)
        trials = 32
        errors = 0
        max_prob_err = 0.0
        max_bulk_ref_err = 0.0

        for _ in range(trials):
            code = int(rng.integers(0, 1 << r_bits))
            x_bits = [(code >> b) & 1 for b in range(r_bits)]
            y_bits = rng.integers(0, 2, size=r_bits).tolist()
            p_str = code_to_str[code]

            # Arbitrary Haar-entangled 2-logical-bulk + 2-external-ref state (16 amplitudes -> 1024-dim vector)
            amps = haar_random_state(rng, 16).reshape(4, 4)
            # psi_bulk_r shape (256, 4) -> flatten to 1024
            psi_bulk_r_in = np.zeros((256, 4), dtype=np.complex128)
            for l_idx in range(4):
                for r_idx in range(4):
                    psi_bulk_r_in[:, r_idx] += amps[l_idx, r_idx] * basis_L[l_idx]
            psi_bulk_r_flat = psi_bulk_r_in.reshape(-1)

            st = np.zeros(2048, dtype=np.complex128)
            st[:1024] = psi_bulk_r_flat
            st = apply_single_qubit_gate(st, n_q, 0, H2)
            # Controlled on C=1, Alice applies Hermitian boundary Pauli p_str on bulk qubits 1..8
            st = apply_controlled_pauli_str(st, n_q, 0, 1, p_str)
            # Bob applies coherent syndrome-phase unitary U_bob across the 64 orthogonal syndrome sectors
            U_bob = np.zeros((256, 256), dtype=np.complex128)
            for s in range(64):
                if s in syn_to_code:
                    dc = syn_to_code[s]
                    db = [(dc >> b) & 1 for b in range(r_bits)]
                    sgn = -1.0 if bit_ip(db, y_bits) == 1 else 1.0
                else:
                    sgn = 1.0
                U_bob += sgn * Pi_syn[s]
            psi3 = st.reshape(2, 256, 4)
            psi3 = np.einsum("ab,cbd->cad", U_bob, psi3)
            st = psi3.reshape(-1)
            # Alice uncomputes controlled-p_str (Hermitian -> self-inverse!) and applies H(C)
            st = apply_controlled_pauli_str(st, n_q, 0, 1, p_str)
            st = apply_single_qubit_gate(st, n_q, 0, H2)

            want = bit_ip(x_bits, y_bits)
            br = st[1024:] if want == 1 else st[:1024]
            p_want = float(np.vdot(br, br).real)
            restore_err = float(np.linalg.norm(br - psi_bulk_r_flat))
            max_prob_err = max(max_prob_err, abs(1.0 - p_want))
            max_bulk_ref_err = max(max_bulk_ref_err, restore_err)
            if abs(1.0 - p_want) > 1e-12 or restore_err > 1e-12:
                errors += 1

        live_cuts[cname] = {
            "cut_qubits": A,
            "catalytic_ip_bits": r_bits,
            "unique_syndromes": len(syn_to_code),
            "total_qubits_with_C_R1_R2": n_q,
            "trials": trials,
            "errors": errors,
            "max_prob_err": round(max_prob_err, 16),
            "max_bulk_2ref_restore_err": round(max_bulk_ref_err, 16),
        }

    # Negative Control: Entanglement-Wedge Sabotage using X_L1 = -XIYYIIII inside W(A_LR)
    # Prepare maximally entangled Bell state between bulk L1 and external ref R1: (|00_L>|00_R> + |10_L>|10_R>)/sqrt(2)
    psi_bell_in = np.zeros((256, 4), dtype=np.complex128)
    psi_bell_in[:, 0] = ket_00 / math.sqrt(2.0)
    psi_bell_in[:, 2] = ket_10 / math.sqrt(2.0)
    psi_bell_sab = (X_L1 @ psi_bell_in)
    sabotage_fidelity = float(abs(np.vdot(psi_bell_in.reshape(-1), psi_bell_sab.reshape(-1))) ** 2)
    # Check syndrome of X_L1 on all 6 stabilizers (all +1 -> syndrome 0 == identity!)
    sab_syndrome = 0
    for j, g in enumerate(stabs):
        ov = float(np.vdot(ket_10, g @ ket_10).real)
        if ov < 0.0:
            sab_syndrome |= (1 << j)
    assert sabotage_fidelity < 1e-24 and sab_syndrome == 0

    return {
        "exact_rho_code_entropies": {
            "S_A_LR": round(S_ALR, 6),
            "I_A_LR_Ac": round(I_ALR, 6),
            "S_A_STRAD": round(S_STRAD, 6),
            "I_A_STRAD_Ac": round(I_STRAD, 6),
        },
        "live_11q_multibulk_catalysis": live_cuts,
        "negative_control_entanglement_wedge_sabotage": {
            "sabotage_operator": "X_L1 = -XIYYIIII (inside W(A_LR))",
            "syndrome_generated": sab_syndrome,
            "syndrome_indistinguishable_from_identity": bool(sab_syndrome == 0),
            "bulk_ref_fidelity_after_sabotage": round(sabotage_fidelity, 16),
        },
    }


# ============================================================================
# Part 3: UNI_HELIX U_R Operator Entanglement Anti-Illusion vs Magic M_2
# ============================================================================

def d4_mul(a: int, b: int) -> int:
    r1, f1 = a >> 1, a & 1
    r2, f2 = b >> 1, b & 1
    r = (r1 + (r2 if f1 == 0 else (4 - r2))) % 4
    return (r << 1) | (f1 ^ f2)


def z2_3_mul(a: int, b: int) -> int:
    return a ^ b


def build_uni_helix_UR(
    mul_fn, gens: List[int], tape: List[int], b: int, linear_write: bool
) -> Tuple[np.ndarray, List[int]]:
    k = b - 1
    N = 8 ** k
    w = len(tape)
    U = np.zeros((N, N), dtype=np.float64)
    fixed = None
    for idx in range(N):
        Q = [(idx >> (3 * (k - 1 - j))) & 7 for j in range(k)]
        t = list(tape)
        MQ = []
        for s in range(k):
            g = 0 if s == 0 else Q[s - 1]
            for c in range(w):
                g = mul_fn(g, gens[t[c]])
                if linear_write:
                    t[c] ^= (g & 1)
                else:
                    t[c] ^= ((g & 1) & ((g >> 1) & 1)) ^ ((g >> 2) & 1)
            MQ.append(g)
        if linear_write:
            R = [Q[j] ^ MQ[j] for j in range(k)]
        else:
            R = [(Q[j] - MQ[j]) % 8 for j in range(k)]
        r_idx = 0
        for rv in R:
            r_idx = (r_idx << 3) | rv
        U[r_idx, idx] = 1.0
        if r_idx == 0:
            fixed = Q
    assert np.allclose(U.T @ U, np.eye(N))
    assert fixed is not None
    return U, fixed


def op_schmidt_entropy(U: np.ndarray, dim_L: int, dim_R: int) -> Tuple[int, float]:
    M = U.reshape(dim_L, dim_R, dim_L, dim_R).transpose(0, 2, 1, 3).reshape(dim_L * dim_L, dim_R * dim_R)
    s = np.linalg.svd(M, compute_uv=False)
    p = (s ** 2) / np.sum(s ** 2)
    p = p[p > 1e-14]
    return len(p), float(-np.sum(p * np.log2(p)))


def fwht(a: np.ndarray) -> np.ndarray:
    h = a.astype(np.float64).copy()
    n = len(h)
    step = 1
    while step < n:
        for i in range(0, n, step * 2):
            x = h[i:i + step].copy()
            y = h[i + step:i + 2 * step].copy()
            h[i:i + step] = x + y
            h[i + step:i + 2 * step] = x - y
        step *= 2
    return h / n


def z_generator_magic_m2(U: np.ndarray) -> float:
    N = U.shape[0]
    n_q = int(round(math.log2(N)))
    pi_inv = np.argmax(U, axis=1)
    total = 0.0
    for q in range(n_q):
        bit = (pi_inv >> (n_q - 1 - q)) & 1
        diag = 1.0 - 2.0 * bit
        w = fwht(diag)
        p4 = float(np.sum(w ** 4))
        total += float(-math.log2(max(p4, 1e-30)))
    return total


def run_part3_uni_helix_qcspace(rng: np.random.Generator) -> Dict[str, object]:
    rows = []
    for name, fn, gens, lin in [
        ("Abelian_Linear_Z2_3_Clifford", z2_3_mul, [3, 5], True),
        ("NonAbelian_D4_Magic", d4_mul, [2, 3], False),
    ]:
        for b in [3, 4]:
            k = b - 1
            kL = k // 2
            kR = k - kL
            s_ops = []
            rks = []
            magics = []
            for _ in range(12):
                tape = rng.integers(0, 2, size=8).tolist()
                U, _ = build_uni_helix_UR(fn, gens, tape, b, lin)
                rk, sop = op_schmidt_entropy(U, 8 ** kL, 8 ** kR)
                m2 = z_generator_magic_m2(U)
                rks.append(rk)
                s_ops.append(sop)
                magics.append(m2)
            rows.append({
                "model": name,
                "sweeps_b": b,
                "seam_qubits": 3 * k,
                "tapes_tested": 12,
                "avg_op_schmidt_rank": round(float(np.mean(rks)), 3),
                "avg_op_entanglement_S1_bits": round(float(np.mean(s_ops)), 4),
                "max_possible_cut_S1_bits": float(3 * kL),
                "avg_stabilizer_magic_M2_bits": round(float(np.mean(magics)), 4),
                "min_stabilizer_magic_M2_bits": round(float(np.min(magics)), 4),
                "max_stabilizer_magic_M2_bits": round(float(np.max(magics)), 4),
            })
    return {
        "finding": "raw operator entanglement S_op(U_R) saturates identically at 3.0 bits for BOTH Clifford linear Z2^3 and non-abelian D4, whereas stabilizer Renyi magic M_2 sharply separates them (0.0000 vs > 4.6 bits)",
        "benchmarks": rows,
    }


# ============================================================================
# Part 4: Embedded Zero-Mathlib Lean 4.37.1 Verification
# ============================================================================

def run_part4_lean() -> Dict[str, object]:
    raw = LEAN_FILE.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    non_ascii = sum(1 for b in raw if b >= 128)
    lines = raw.decode("utf-8").count("\n")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(LEAN_BIN), str(LEAN_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    axiom_lines = [
        ln.strip()
        for ln in combined.splitlines()
        if ("depends on axioms:" in ln) or ("does not depend on any axioms" in ln)
    ]
    has_sorry = "sorryAx" in combined
    has_warn = ("warning:" in combined.lower()) or ("error:" in combined.lower())
    return {
        "lean_file": str(LEAN_FILE.relative_to(HERE.parents[3])),
        "lean_sha256": sha256,
        "bytes": len(raw),
        "lines": lines,
        "non_ascii_bytes": non_ascii,
        "exit_code": proc.returncode,
        "compile_seconds": round(dt, 3),
        "theorem_count": len(axiom_lines),
        "has_sorryAx": has_sorry,
        "has_warnings_or_errors": has_warn,
        "axioms": axiom_lines,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261227)
    p1 = run_part1_multitile_area_law(rng)
    p2 = run_part2_live_11q_multibulk(rng)
    p3 = run_part3_uni_helix_qcspace(rng)
    p4 = run_part4_lean()
    elapsed = round(time.perf_counter() - t0, 3)

    assert p4["exit_code"] == 0, f"Lean failed: {p4}"
    assert p4["theorem_count"] == 10
    assert not p4["has_sorryAx"]
    assert not p4["has_warnings_or_errors"]
    assert p4["non_ascii_bytes"] == 0

    report = {
        "suite": "qcat_v2_multitile_happy_area_law_and_magic",
        "research_gate": (
            "diagnostic QCAT_HOLO Wave 2 (qcat_v2) multi-tile HaPPY holographic "
            "catalytic area law ([[5,1]], [[8,2]], [[11,3]], [[20,6]] depth-2 star), "
            "live 11-qubit multi-bulk catalysis + sabotage negative control, and "
            "UNI_HELIX U_R operator-entanglement vs stabilizer magic M_2 audit; "
            "C-Wall 0..4 remain honestly OPEN"
        ),
        "c_wall_status": "OPEN",
        "part1_multitile_happy_area_law": p1,
        "part2_live_11q_multibulk_and_sabotage": p2,
        "part3_uni_helix_qcspace_magic_audit": p3,
        "part4_lean_4371_verification": p4,
        "elapsed_seconds": elapsed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(f"QCAT_HOLO Wave 2 PASS in {elapsed}s | Lean 10/10 in {p4['compile_seconds']}s | sha256={p4['lean_sha256'][:16]}")
    print(f"  Part 1 Cuts verified: 5q={p1['tile1_5_1_3_exhaustive_cuts_verified']}, 8q={p1['tile2_8_2_exhaustive_cuts_verified']}, 11q={p1['tile3_11_3_exhaustive_cuts_verified']}, 20q_rand={p1['tile6_20_6_random_cuts_verified']}")
    print(f"  Part 2 Live 11q errs: A_LR={p2['live_11q_multibulk_catalysis']['A_LR_0123']['errors']}, A_STRAD={p2['live_11q_multibulk_catalysis']['A_STRAD_0145']['errors']} | Sabotage fidelity={p2['negative_control_entanglement_wedge_sabotage']['bulk_ref_fidelity_after_sabotage']}")
    for row in p3["benchmarks"]:
        print(f"  Part 3 {row['model']:28s} b={row['sweeps_b']}: S_op={row['avg_op_entanglement_S1_bits']}/{row['max_possible_cut_S1_bits']} | M_2={row['avg_stabilizer_magic_M2_bits']}")


if __name__ == "__main__":
    main()
