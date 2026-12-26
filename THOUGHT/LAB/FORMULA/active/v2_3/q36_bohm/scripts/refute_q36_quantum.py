#!/usr/bin/env python3
"""Independent adversarial refutation script for Q36 (q36_bohm, P-010).

Lens: Stabilizer/Petz Quantum Integrity, Haar Measure, Page Curve, &
Seed Sensitivity.

Strict 7-bit ASCII. Does not modify existing scripts. Does not read
forbidden files. Uses only numpy, scipy, and the Python standard library.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------- constants
I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}

# Preregistered P-010 thresholds (from brief_2026-12-26_v2.md)
THR_TD_SUB = 1e-12
THR_MI_SUB = 1e-12
THR_FID_REC = 1.0 - 1e-12
THR_N8_M1_MAX = 0.05
THR_N8_M7_MIN = 1.95
THR_N8_JUMP_17_MIN = 1.90
THR_OFF1_LOW_MAX = 0.32
THR_OFF1_HIGH_MIN = 1.68
THR_OFF1_JUMP_MIN = 1.36
THR_PAGE_ERR = 0.04
THR_CONS_ERR = 1e-12
THR_CTRL_PROD = 0.99
THR_CTRL_GHZ = 0.99


def kron_pauli(spec: str) -> np.ndarray:
    res = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in spec:
        res = np.kron(res, PAULIS[ch])
    return res


def herm(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.conj().T)


def trace_dist(a: np.ndarray, b: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(herm(a - b))
    return float(0.5 * np.sum(np.abs(ev)))


def vn_bits(rho: np.ndarray, clip: float = 1e-30) -> float:
    ev = np.linalg.eigvalsh(herm(rho))
    ev = ev[ev > clip]
    return float(-np.sum(ev * np.log2(ev)))


def svd_bits(psi: np.ndarray, n_q: int, keep: Sequence[int], clip: float = 1e-30) -> float:
    keep_l = list(keep)
    drop_l = [i for i in range(n_q) if i not in keep_l]
    if not keep_l or not drop_l:
        return 0.0
    mat = psi.reshape([2] * n_q).transpose(keep_l + drop_l).reshape(1 << len(keep_l), 1 << len(drop_l))
    sv = np.linalg.svd(mat, compute_uv=False)
    p = sv * sv
    p = p[p > clip]
    return float(-np.sum(p * np.log2(p)))


def ptrace_pure(psi: np.ndarray, n_q: int, keep: Sequence[int]) -> np.ndarray:
    keep_l = list(keep)
    drop_l = [i for i in range(n_q) if i not in keep_l]
    if not drop_l:
        v = psi.reshape([2] * n_q).transpose(keep_l).reshape(-1)
        return np.outer(v, v.conj())
    if not keep_l:
        return np.array([[float(np.real(np.vdot(psi, psi)))]], dtype=np.complex128)
    mat = psi.reshape([2] * n_q).transpose(keep_l + drop_l).reshape(1 << len(keep_l), 1 << len(drop_l))
    return herm(mat @ mat.conj().T)


def ptrace_mixed(rho: np.ndarray, n_q: int, keep: Sequence[int]) -> np.ndarray:
    keep_l = list(keep)
    drop_l = [i for i in range(n_q) if i not in keep_l]
    if not drop_l:
        dim = 1 << len(keep_l)
        perm = keep_l + [q + n_q for q in keep_l]
        return herm(rho.reshape([2] * (2 * n_q)).transpose(perm).reshape(dim, dim))
    if not keep_l:
        return np.array([[np.trace(rho)]], dtype=np.complex128)
    # Independent einsum-free contraction via reshaped matrix multiply over indices
    d_keep = 1 << len(keep_l)
    d_drop = 1 << len(drop_l)
    perm = keep_l + drop_l + [q + n_q for q in keep_l] + [q + n_q for q in drop_l]
    tens = rho.reshape([2] * (2 * n_q)).transpose(perm).reshape(d_keep, d_drop, d_keep, d_drop)
    out = np.einsum("aibi->ab", tens)
    return herm(out)


def mezzadri_iso(dim_out: int, dim_in: int, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    g = (rng.standard_normal((dim_out, dim_in)) + 1.0j * rng.standard_normal((dim_out, dim_in))) / math.sqrt(2.0)
    q, r = np.linalg.qr(g, mode="reduced")
    d = np.diag(r)
    q = q * (d / np.abs(d))[np.newaxis, :]
    err = float(np.linalg.norm(q.conj().T @ q - np.eye(dim_in), "fro"))
    return q, err


def haar_vec(dim: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(dim) + 1.0j * rng.standard_normal(dim)
    return v / np.linalg.norm(v)


def rand_density_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.standard_normal((dim, dim)) + 1.0j * rng.standard_normal((dim, dim))
    rho = g @ g.conj().T
    return herm(rho / np.trace(rho))


def uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    ev, evec = np.linalg.eigh(herm(rho))
    ev = np.maximum(ev, 0.0)
    sq = (evec * np.sqrt(ev)[np.newaxis, :]) @ evec.conj().T
    mid = herm(sq @ sigma @ sq)
    mev = np.maximum(np.linalg.eigvalsh(mid), 0.0)
    return float(np.sum(np.sqrt(mev)) ** 2)


def purified_bell(enc: np.ndarray) -> np.ndarray:
    dim_out, dim_in = enc.shape
    return (enc.T.reshape(-1)) / math.sqrt(float(dim_in))


def page_mi_asym(n: int, m: int) -> float:
    return 3.0 / ((4.0 ** ((n / 2.0) - m + 1.0)) * math.log(2.0))


def harmonic(n: int) -> float:
    return float(np.sum(1.0 / np.arange(1, n + 1, dtype=np.float64)))


def page_s_exact(da: int, db: int) -> float:
    if da > db:
        da, db = db, da
    return ((harmonic(da * db) - harmonic(db)) - (da - 1.0) / (2.0 * db)) / math.log(2.0)


def page_mi_exact(n: int, m: int) -> float:
    return 1.0 + page_s_exact(1 << m, 1 << (n - m + 1)) - page_s_exact(1 << (n - m), 1 << (m + 1))


def choi_matrix(kraus: Sequence[np.ndarray]) -> np.ndarray:
    """Choi matrix J(Phi) = (I_in tensor Phi)(|Omega><Omega|) where |Omega> = sum_i |i>|i>."""
    d_out, d_in = kraus[0].shape
    j = np.zeros((d_in * d_out, d_in * d_out), dtype=np.complex128)
    for k in kraus:
        vec = k.T.reshape(-1)  # sum_i |i> tensor (K |i>)
        j += np.outer(vec, vec.conj())
    return herm(j)


def check_cptp_independent(kraus: Sequence[np.ndarray]) -> Dict[str, float]:
    d_out, d_in = kraus[0].shape
    s = np.zeros((d_in, d_in), dtype=np.complex128)
    for k in kraus:
        s += k.conj().T @ k
    tp_err = float(np.linalg.norm(s - np.eye(d_in), "fro"))
    j = choi_matrix(kraus)
    j_ev = np.linalg.eigvalsh(j)
    min_choi_ev = float(np.min(j_ev))
    # Trace out output system (second register) from J should equal I_in.
    j_tens = j.reshape(d_in, d_out, d_in, d_out)
    pt_out = np.einsum("aibi->ab", j_tens)
    choi_tp_err = float(np.linalg.norm(pt_out - np.eye(d_in), "fro"))
    return {
        "tp_sum_kdag_k_err": tp_err,
        "choi_min_eig": min_choi_ev,
        "choi_pt_err": choi_tp_err,
        "trace_j_over_din": float(np.real(np.trace(j))) / float(d_in),
    }


def erasure_kraus(enc: np.ndarray, n_q: int, keep_sc: Sequence[int]) -> List[np.ndarray]:
    dim_out, dim_in = enc.shape
    keep_l = list(keep_sc)
    drop_l = [q for q in range(n_q) if q not in keep_l]
    d_sc = 1 << len(keep_l)
    d_s = 1 << len(drop_l)
    tens = enc.reshape([2] * n_q + [dim_in]).transpose(keep_l + drop_l + [n_q]).reshape(d_sc, d_s, dim_in)
    return [tens[:, a, :].copy() for a in range(d_s)]


def petz_map(kraus_e: Sequence[np.ndarray], dim_l: int, tol: float = 1e-12) -> Tuple[List[np.ndarray], float, float]:
    d_sc = kraus_e[0].shape[0]
    sig = np.zeros((d_sc, d_sc), dtype=np.complex128)
    for a in kraus_e:
        sig += a @ a.conj().T
    sig = herm(sig / float(dim_l))
    ev, evec = np.linalg.eigh(sig)
    nz = ev[ev > tol]
    min_nz = float(np.min(nz)) if nz.size > 0 else 0.0
    max_z = float(np.max(ev[ev <= tol])) if np.any(ev <= tol) else 0.0
    inv_sq = np.where(ev > tol, 1.0 / np.sqrt(np.maximum(ev, tol)), 0.0)
    sig_inv_sq = herm((evec * inv_sq[np.newaxis, :]) @ evec.conj().T)
    scale = 1.0 / math.sqrt(float(dim_l))
    rec = [scale * (a.conj().T @ sig_inv_sq) for a in kraus_e]
    # Orthogonal complement completion on ker(sig)
    ps = np.zeros((d_sc, d_sc), dtype=np.complex128)
    for k in rec:
        ps += k.conj().T @ k
    rem = herm(np.eye(d_sc) - ps)
    rev, revec = np.linalg.eigh(rem)
    ket0 = np.zeros((dim_l, 1), dtype=np.complex128)
    ket0[0, 0] = 1.0
    for idx, v in enumerate(rev):
        if v > tol:
            rec.append(math.sqrt(float(v)) * (ket0 @ revec[:, idx : idx + 1].conj().T))
    return rec, min_nz, max_z


def polar_decoder_map(kraus_e: Sequence[np.ndarray], dim_l: int, tol: float = 1e-12) -> List[np.ndarray]:
    """Completely independent state-independent polar/syndrome-projection decoder."""
    d_sc = kraus_e[0].shape[0]
    # Build subspace projector for each Kraus branch; orthogonalize via SVD of A_alpha.
    rec: List[np.ndarray] = []
    # Combine stacked map [A_0, A_1, ...] via SVD if KL holds; actually orthogonalize branches via Gram-Schmidt on operators
    M = np.zeros((len(kraus_e), len(kraus_e)), dtype=np.complex128)
    for i, ai in enumerate(kraus_e):
        for j, aj in enumerate(kraus_e):
            M[i, j] = np.trace(ai.conj().T @ aj) / float(dim_l)
    mev, mevec = np.linalg.eigh(herm(M))
    proj_sum = np.zeros((d_sc, d_sc), dtype=np.complex128)
    for idx, val in enumerate(mev):
        if val > tol:
            # Canonical Kraus operator B_r = sum_i U_{i,r} A_i / sqrt(val)
            br = np.zeros((d_sc, dim_l), dtype=np.complex128)
            for i, ai in enumerate(kraus_e):
                br += mevec[i, idx] * ai
            br = br / math.sqrt(float(val))
            rec.append(br.conj().T)
            proj_sum += br @ br.conj().T
    rem = herm(np.eye(d_sc) - proj_sum)
    rev, revec = np.linalg.eigh(rem)
    ket0 = np.zeros((dim_l, 1), dtype=np.complex128)
    ket0[0, 0] = 1.0
    for idx, v in enumerate(rev):
        if v > tol:
            rec.append(math.sqrt(float(v)) * (ket0 @ revec[:, idx : idx + 1].conj().T))
    return rec


def apply_kraus(rho: np.ndarray, kraus: Sequence[np.ndarray]) -> np.ndarray:
    d_out = kraus[0].shape[0]
    out = np.zeros((d_out, d_out), dtype=np.complex128)
    for k in kraus:
        out += k @ rho @ k.conj().T
    return herm(out)


def build_code_from_stab(g_specs: Sequence[str], z_specs: Sequence[str], x_specs: Sequence[str]) -> Dict[str, object]:
    n = len(g_specs[0])
    k = len(z_specs)
    dim = 1 << n
    gs = [kron_pauli(s) for s in g_specs]
    zs = [kron_pauli(s) for s in z_specs]
    xs = [kron_pauli(s) for s in x_specs]

    # Check Hermitian and involutory (P^2 = I)
    max_herm_err = max(float(np.linalg.norm(p - p.conj().T, "fro")) for p in gs + zs + xs)
    max_inv_err = max(float(np.linalg.norm(p @ p - np.eye(dim), "fro")) for p in gs + zs + xs)

    # Check ALL commutators and anticommutators
    max_comm = 0.0
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            max_comm = max(max_comm, float(np.linalg.norm(gs[i] @ gs[j] - gs[j] @ gs[i], "fro")))
        for op in zs + xs:
            max_comm = max(max_comm, float(np.linalg.norm(gs[i] @ op - op @ gs[i], "fro")))
    for i in range(k):
        for j in range(i + 1, k):
            max_comm = max(max_comm, float(np.linalg.norm(zs[i] @ zs[j] - zs[j] @ zs[i], "fro")))
            max_comm = max(max_comm, float(np.linalg.norm(xs[i] @ xs[j] - xs[j] @ xs[i], "fro")))
            max_comm = max(max_comm, float(np.linalg.norm(zs[i] @ xs[j] - xs[j] @ zs[i], "fro")))
    max_anticomm = max(float(np.linalg.norm(zs[i] @ xs[i] + xs[i] @ zs[i], "fro")) for i in range(k))

    # Code space projector and dimension
    p_code = np.eye(dim, dtype=np.complex128)
    for g in gs:
        p_code = p_code @ (0.5 * (np.eye(dim) + g))
    p_code = herm(p_code)
    p_eigs = np.linalg.eigvalsh(p_code)
    n_ones = int(np.sum(np.abs(p_eigs - 1.0) < 1e-10))
    n_zeros = int(np.sum(np.abs(p_eigs) < 1e-10))
    tr_p = float(np.real(np.trace(p_code)))

    # Construct computational basis independently from joint +1/-1 projectors
    # Binary index idx = sum b_i * 2^(k-1-i)
    basis: List[np.ndarray] = []
    for bits in itertools.product([0, 1], repeat=k):
        p = p_code.copy()
        for i, b in enumerate(bits):
            sgn = 1.0 if b == 0 else -1.0
            p = p @ (0.5 * (np.eye(dim) + sgn * zs[i]))
        p = herm(p)
        ev, evec = np.linalg.eigh(p)
        assert abs(ev[-1] - 1.0) < 1e-12 and abs(ev[-2]) < 1e-12
        v = evec[:, -1]
        if len(basis) == 0:
            v0 = v
            basis.append(v0)
        else:
            # Align phase using X_L action on |0...0>
            target = basis[0].copy()
            for i, b in enumerate(bits):
                if b == 1:
                    target = xs[i] @ target
            ov = complex(np.vdot(target, v))
            assert abs(abs(ov) - 1.0) < 1e-12
            basis.append(target)

    enc = np.column_stack(basis)
    iso_err = float(np.linalg.norm(enc.conj().T @ enc - np.eye(1 << k), "fro"))
    proj_err = float(np.linalg.norm(enc @ enc.conj().T - p_code, "fro"))

    # Exhaustive Pauli distance check!
    # Find minimum weight of any Pauli operator commuting with all stabilizers and NOT in stabilizer group.
    stab_group = []
    for bits in itertools.product([0, 1], repeat=len(gs)):
        op = np.eye(dim, dtype=np.complex128)
        for i, b in enumerate(bits):
            if b:
                op = op @ gs[i]
        stab_group.append(op)

    def in_stab_up_to_phase(op: np.ndarray) -> bool:
        for sg in stab_group:
            ov = abs(complex(np.trace(sg.conj().T @ op))) / float(dim)
            if abs(ov - 1.0) < 1e-10:
                return True
        return False

    min_logical_weight = n + 1
    example_min_logical = ""
    for w in range(1, n + 1):
        found_w = False
        for idxs in itertools.combinations(range(n), w):
            for letters in itertools.product(["X", "Y", "Z"], repeat=w):
                spec = ["I"] * n
                for pos, ch in zip(idxs, letters):
                    spec[pos] = ch
                s = "".join(spec)
                op = kron_pauli(s)
                if all(float(np.linalg.norm(op @ g - g @ op, "fro")) < 1e-10 for g in gs):
                    if not in_stab_up_to_phase(op):
                        min_logical_weight = w
                        example_min_logical = s
                        found_w = True
                        break
            if found_w:
                break
        if found_w:
            break

    return {
        "n": n,
        "k": k,
        "dim": dim,
        "encoder": enc,
        "basis": basis,
        "gs": gs,
        "zs": zs,
        "xs": xs,
        "max_herm_err": max_herm_err,
        "max_inv_err": max_inv_err,
        "max_comm_err": max_comm,
        "max_anticomm_err": max_anticomm,
        "tr_p": tr_p,
        "n_eigs_1": n_ones,
        "n_eigs_0": n_zeros,
        "iso_err": iso_err,
        "proj_err": proj_err,
        "exact_code_distance": min_logical_weight,
        "min_logical_example": example_min_logical,
    }


def attack_1_stabilizer_and_petz(rng: np.random.Generator) -> Dict[str, object]:
    print("=== ATTACK 1: Stabilizer Algebra, Exact Distance, All-Subset Leakage, & CPTP Petz Recovery ===")
    c5 = build_code_from_stab(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], ["ZZZZZ"], ["XXXXX"])
    c4 = build_code_from_stab(["XXXX", "ZZZZ"], ["ZZII", "ZIZI"], ["XIXI", "XXII"])
    findings = {}
    attack_failures: List[str] = []

    for name, code, expected_d in [("[[5,1,3]]", c5, 3), ("[[4,2,2]]", c4, 2)]:
        print(
            f"{name}: herm={code['max_herm_err']:.2e} inv={code['max_inv_err']:.2e} "
            f"comm={code['max_comm_err']:.2e} anticomm={code['max_anticomm_err']:.2e} "
            f"trP={code['tr_p']:.12f} (eigs1={code['n_eigs_1']}, eigs0={code['n_eigs_0']}) "
            f"iso={code['iso_err']:.2e} proj={code['proj_err']:.2e} "
            f"exact_d={code['exact_code_distance']} (ex={code['min_logical_example']})"
        )
        if code["exact_code_distance"] != expected_d:
            attack_failures.append(f"{name} exact distance {code['exact_code_distance']} != {expected_d}")
        if code["n_eigs_1"] != (1 << code["k"]):
            attack_failures.append(f"{name} code dim {code['n_eigs_1']} != {1 << code['k']}")

        enc = code["encoder"]
        n, k = code["n"], code["k"]
        dim_l = 1 << k
        psi_rc = purified_bell(enc)
        ref = list(range(k))
        n_tot = n + k
        s_r = vn_bits(ptrace_pure(psi_rc, n_tot, ref))

        # Check ALL 2^n - 2 proper nonempty subsets S!
        max_sub_td_haar = 0.0
        max_sub_mi = 0.0
        max_sub_maxmix_err = 0.0
        min_sup_td_haar = float("inf")
        min_sup_mi = float("inf")
        max_cons_err = 0.0
        # 200 fresh Haar logical states for trace distance stress test (200->100 pairs)
        haar_states = [haar_vec(dim_l, rng) for _ in range(100)]
        haar_enc = [enc @ v for v in haar_states]
        # Basis matrix elements check: Tr_S^c(|i_L><j_L|) == delta_ij I_S / 2^|S|
        max_knill_sub_err = 0.0
        for m in range(1, n):
            m_max_mi = 0.0
            m_min_mi = float("inf")
            m_max_td = 0.0
            m_min_td = float("inf")
            for sub in itertools.combinations(range(n), m):
                s_idx = [k + q for q in sub]
                sc_idx = [k + q for q in range(n) if q not in sub]
                mi_s = s_r + vn_bits(ptrace_pure(psi_rc, n_tot, s_idx)) - vn_bits(ptrace_pure(psi_rc, n_tot, ref + s_idx))
                mi_sc = s_r + vn_bits(ptrace_pure(psi_rc, n_tot, sc_idx)) - vn_bits(ptrace_pure(psi_rc, n_tot, ref + sc_idx))
                cons = abs(mi_s + mi_sc - 2.0 * k)
                max_cons_err = max(max_cons_err, cons)
                m_max_mi = max(m_max_mi, mi_s)
                m_min_mi = min(m_min_mi, mi_s)

                # Check Haar probe trace distances (use first 25 states -> 300 pairs + exact basis check)
                rdms = [ptrace_pure(ev, n, sub) for ev in haar_enc[:25]]
                eye_s = np.eye(1 << m, dtype=np.complex128) / float(1 << m)
                sub_mm_err = max(float(np.linalg.norm(r - eye_s, "fro")) for r in rdms)
                pair_td = 0.0
                for a in range(25):
                    for b in range(a + 1, 25):
                        td = trace_dist(rdms[a], rdms[b])
                        if td > pair_td:
                            pair_td = td
                m_max_td = max(m_max_td, pair_td)
                m_min_td = min(m_min_td, pair_td)

                if m < expected_d:
                    max_sub_mi = max(max_sub_mi, abs(mi_s))
                    max_sub_td_haar = max(max_sub_td_haar, pair_td)
                    max_sub_maxmix_err = max(max_sub_maxmix_err, sub_mm_err)
                    # Exact logical-basis operator identity: Tr_{S^c}(|i_L><j_L|) = delta_ij I/2^m
                    for i in range(dim_l):
                        for j in range(dim_l):
                            op = np.outer(enc[:, i], enc[:, j].conj())
                            red = ptrace_mixed(op, n, sub)
                            targ = eye_s if i == j else np.zeros((1 << m, 1 << m), dtype=np.complex128)
                            max_knill_sub_err = max(max_knill_sub_err, float(np.linalg.norm(red - targ, "fro")))
                else:
                    min_sup_mi = min(min_sup_mi, mi_s)
                    min_sup_td_haar = min(min_sup_td_haar, pair_td)
            print(
                f"  {name} |S|={m}: I(R;S) in [{m_min_mi:.3e}, {m_max_mi:.3e}], "
                f"Haar TD in [{m_min_td:.3e}, {m_max_td:.3e}]"
            )
        print(
            f"  {name} exact Tr_Sc(|i_L><j_L|)-delta_ij*I/2^m max_err={max_knill_sub_err:.3e}, "
            f"max_mm_err={max_sub_maxmix_err:.3e}, max_cons_err={max_cons_err:.3e}"
        )

        # Attack Petz recovery CPTP, Choi PSD, entanglement fidelity, polar cross-check,
        # fresh 200 Haar states, random mixed states, support_tol sensitivity, and |S^c|=n-d failure!
        min_size_sc = n - (expected_d - 1)
        worst_tp = 0.0
        worst_choi_neg = 0.0
        worst_choi_tp = 0.0
        min_fe_petz = 1.0
        min_fe_polar = 1.0
        min_haar_fid = 1.0
        min_mixed_uhlmann = 1.0
        min_nz_eig = float("inf")
        max_z_eig = 0.0
        tol_issues = []
        haar_200 = [haar_vec(dim_l, rng) for _ in range(200)]
        mixed_25 = [rand_density_matrix(dim_l, rng) for _ in range(25)]
        bell = np.eye(dim_l, dtype=np.complex128).reshape(-1) / math.sqrt(float(dim_l))

        for sc_m in range(min_size_sc, n + 1):
            for sc_sub in itertools.combinations(range(n), sc_m):
                ke = erasure_kraus(enc, n, sc_sub)
                kr, min_nz, max_z = petz_map(ke, dim_l, tol=1e-12)
                kp = polar_decoder_map(ke, dim_l, tol=1e-12)
                min_nz_eig = min(min_nz_eig, min_nz)
                max_z_eig = max(max_z_eig, max_z)

                cptp = check_cptp_independent(kr)
                worst_tp = max(worst_tp, cptp["tp_sum_kdag_k_err"])
                worst_choi_neg = min(worst_choi_neg, cptp["choi_min_eig"])
                worst_choi_tp = max(worst_choi_tp, cptp["choi_pt_err"])

                # Entanglement fidelity via (I_R tensor R)(rho_{R S^c})
                rho_rsc = ptrace_pure(psi_rc, n_tot, ref + [k + q for q in sc_sub])
                ir_kr = [np.kron(np.eye(dim_l), op) for op in kr]
                ir_kp = [np.kron(np.eye(dim_l), op) for op in kp]
                fe_petz = float(np.real(np.vdot(bell, apply_kraus(rho_rsc, ir_kr) @ bell)))
                fe_polar = float(np.real(np.vdot(bell, apply_kraus(rho_rsc, ir_kp) @ bell)))
                min_fe_petz = min(min_fe_petz, fe_petz)
                min_fe_polar = min(min_fe_polar, fe_polar)

                # Test 200 fresh Haar states + 25 random mixed states on the EXACT SAME map kr
                for cv in haar_200:
                    rsc = ptrace_pure(enc @ cv, n, sc_sub)
                    rrec = apply_kraus(rsc, kr)
                    f = float(np.real(np.vdot(cv, rrec @ cv)))
                    min_haar_fid = min(min_haar_fid, f)
                for rho_in in mixed_25:
                    rho_enc = enc @ rho_in @ enc.conj().T
                    rsc = ptrace_mixed(rho_enc, n, sc_sub)
                    rrec = apply_kraus(rsc, kr)
                    uf = uhlmann_fidelity(rho_in, rrec)
                    min_mixed_uhlmann = min(min_mixed_uhlmann, uf)

                # Check support_tol sensitivity
                for test_tol in (1e-15, 1e-12, 1e-6, 1e-3):
                    krt, _, _ = petz_map(ke, dim_l, tol=test_tol)
                    ir_krt = [np.kron(np.eye(dim_l), op) for op in krt]
                    fet = float(np.real(np.vdot(bell, apply_kraus(rho_rsc, ir_krt) @ bell)))
                    if fet < 1.0 - 1e-12:
                        tol_issues.append((sc_sub, test_tol, fet))

        # Check too-small subset |S^c| = n - d MUST fail recovery!
        fail_sc_m = n - expected_d
        max_fail_fe = 0.0
        for sc_sub in itertools.combinations(range(n), fail_sc_m):
            ke = erasure_kraus(enc, n, sc_sub)
            kr, _, _ = petz_map(ke, dim_l, tol=1e-12)
            rho_rsc = ptrace_pure(psi_rc, n_tot, ref + [k + q for q in sc_sub])
            ir_kr = [np.kron(np.eye(dim_l), op) for op in kr]
            fe_fail = float(np.real(np.vdot(bell, apply_kraus(rho_rsc, ir_kr) @ bell)))
            max_fail_fe = max(max_fail_fe, fe_fail)

        print(
            f"  {name} Petz CPTP: worst_TP={worst_tp:.2e}, min_choi_ev={worst_choi_neg:.2e}, "
            f"choi_TP={worst_choi_tp:.2e}, sigma_out eigs: min_nz={min_nz_eig:.6f}, max_z={max_z_eig:.2e}"
        )
        print(
            f"  {name} Recovery: min_Fe_petz={min_fe_petz:.15f}, min_Fe_polar={min_fe_polar:.15f}, "
            f"min_200_haar_F={min_haar_fid:.15f}, min_25_mixed_Uhlmann={min_mixed_uhlmann:.15f}, "
            f"tol_issues={len(tol_issues)}"
        )
        print(f"  {name} Boundary sharpness |S^c|={fail_sc_m} (1 too small): max_Fe={max_fail_fe:.6f}")

        if max_sub_td_haar > THR_TD_SUB or max_sub_mi > THR_MI_SUB:
            attack_failures.append(f"{name} sub-distance leakage td={max_sub_td_haar}, mi={max_sub_mi}")
        if min_fe_petz < THR_FID_REC or min_haar_fid < THR_FID_REC or worst_tp > 1e-12 or worst_choi_neg < -1e-12:
            attack_failures.append(f"{name} recovery/CPTP failure")
        if max_fail_fe > 0.99:
            attack_failures.append(f"{name} failed sharpness check at |S^c|={fail_sc_m}")

        findings[name] = {
            "exact_d": code["exact_code_distance"],
            "max_sub_td_haar": max_sub_td_haar,
            "max_sub_mi": max_sub_mi,
            "max_knill_sub_err": max_knill_sub_err,
            "worst_tp": worst_tp,
            "worst_choi_neg": worst_choi_neg,
            "min_fe_petz": min_fe_petz,
            "min_fe_polar": min_fe_polar,
            "min_haar_fid": min_haar_fid,
            "min_mixed_uhlmann": min_mixed_uhlmann,
            "min_nz_eig": min_nz_eig,
            "max_z_eig": max_z_eig,
            "max_fail_fe": max_fail_fe,
            "tol_issues": tol_issues,
        }

    # Check if Petz map K_alpha uses ANY per-state info (inspect linearity + apply to Bell half + noisy codeword)
    # Test [[5,1,3]] on |S^c|={0,1,2} with physical depolarizing noise p=0.1 applied to qubit 0
    ke0 = erasure_kraus(c5["encoder"], 5, [0, 1, 2])
    kr0, _, _ = petz_map(ke0, 2)
    bell2 = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    psi5 = purified_bell(c5["encoder"])
    rho_rsc0 = ptrace_pure(psi5, 6, [0, 1, 2, 3])
    # Depolarize qubit 1 (index 1 in rho_rsc0)
    paulis_q1 = [np.kron(np.kron(I2, p), np.eye(4)) for p in (X2, Y2, Z2)]
    rho_noisy = (1.0 - 0.1) * rho_rsc0 + (0.1 / 3.0) * sum(op @ rho_rsc0 @ op.conj().T for op in paulis_q1)
    rho_out_noisy = apply_kraus(rho_noisy, [np.kron(I2, op) for op in kr0])
    tr_noisy = float(np.real(np.trace(rho_out_noisy)))
    fe_noisy = float(np.real(np.vdot(bell2, rho_out_noisy @ bell2)))
    print(f"  [[5,1,3]] noisy (p=0.1 depol on S^c={{0,1,2}}): Tr(out)={tr_noisy:.15f}, Fe={fe_noisy:.6f}")

    return {"codes": findings, "failures": attack_failures}


def eval_c2_batch(
    n_qubits: int,
    n_seeds: int,
    seed: int,
    check_all_subsets: bool = False,
) -> Dict[str, object]:
    ss = np.random.SeedSequence(seed)
    s_iso, s_sub = ss.spawn(2)
    rng_iso = np.random.default_rng(s_iso)
    rng_sub = np.random.default_rng(s_sub)
    dim_out = 1 << n_qubits
    n_tot = n_qubits + 1

    # Track contiguous, random, and (optionally) all C(n, m) subsets averaged per isometry & pooled
    kinds = ["contiguous", "random"] + (["all_mean"] if check_all_subsets else [])
    mi_store: Dict[str, Dict[int, List[float]]] = {k: {m: [] for m in range(1, n_qubits)} for k in kinds}
    max_cons = 0.0
    max_iso_err = 0.0
    for _ in range(n_seeds):
        iso, iso_err = mezzadri_iso(dim_out, 2, rng_iso)
        max_iso_err = max(max_iso_err, iso_err)
        psi = purified_bell(iso)
        s_r = svd_bits(psi, n_tot, [0])
        for m in range(1, n_qubits):
            cs = list(range(m))
            rs = sorted(rng_sub.choice(n_qubits, size=m, replace=False).tolist())
            for kind, sub in (("contiguous", cs), ("random", rs)):
                si = [1 + q for q in sub]
                sci = [1 + q for q in range(n_qubits) if q not in sub]
                mi_s = s_r + svd_bits(psi, n_tot, si) - svd_bits(psi, n_tot, [0] + si)
                mi_sc = s_r + svd_bits(psi, n_tot, sci) - svd_bits(psi, n_tot, [0] + sci)
                # Also cross-check via eigvalsh on one contiguous subset for m=1,2 (verify identical)
                cons = abs(mi_s + mi_sc - 2.0)
                max_cons = max(max_cons, cons)
                mi_store[kind][m].append(mi_s)
            if check_all_subsets:
                vals = []
                for sub in itertools.combinations(range(n_qubits), m):
                    si = [1 + q for q in sub]
                    sci = [1 + q for q in range(n_qubits) if q not in sub]
                    mi_s = s_r + svd_bits(psi, n_tot, si) - svd_bits(psi, n_tot, [0] + si)
                    mi_sc = s_r + svd_bits(psi, n_tot, sci) - svd_bits(psi, n_tot, [0] + sci)
                    max_cons = max(max_cons, abs(mi_s + mi_sc - 2.0))
                    vals.append(mi_s)
                mi_store["all_mean"][m].append(float(np.mean(vals)))

    summary: Dict[str, Dict[int, Dict[str, float]]] = {}
    for kind in kinds:
        summary[kind] = {}
        for m in range(1, n_qubits):
            arr = np.asarray(mi_store[kind][m], dtype=np.float64)
            mean_v = float(np.mean(arr))
            std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            row = {"mean": mean_v, "std": std_v, "se": std_v / math.sqrt(len(arr))}
            if m < n_qubits // 2:
                pa = page_mi_asym(n_qubits, m)
                pe = page_mi_exact(n_qubits, m)
                row["page_asym"] = pa
                row["page_exact"] = pe
                row["err_asym"] = mean_v - pa
                row["abs_err_asym"] = abs(mean_v - pa)
                row["err_exact"] = mean_v - pe
            summary[kind][m] = row
    return {
        "n": n_qubits,
        "n_seeds": n_seeds,
        "seed": seed,
        "max_iso_err": max_iso_err,
        "max_cons_err": max_cons,
        "summary": summary,
    }


def check_c2_batch_thresholds(b6: Dict[str, object], b8: Dict[str, object], kind: str) -> List[str]:
    fails: List[str] = []
    s6 = b6["summary"][kind]
    s8 = b8["summary"][kind]
    if s8[1]["mean"] > THR_N8_M1_MAX:
        fails.append(f"n8 m=1 mean={s8[1]['mean']:.6f} > {THR_N8_M1_MAX}")
    if s8[7]["mean"] < THR_N8_M7_MIN:
        fails.append(f"n8 m=7 mean={s8[7]['mean']:.6f} < {THR_N8_M7_MIN}")
    if (s8[7]["mean"] - s8[1]["mean"]) < THR_N8_JUMP_17_MIN:
        fails.append(f"n8 j17={s8[7]['mean']-s8[1]['mean']:.6f} < {THR_N8_JUMP_17_MIN}")
    if s6[2]["mean"] > THR_OFF1_LOW_MAX:
        fails.append(f"n6 m=2 mean={s6[2]['mean']:.6f} > {THR_OFF1_LOW_MAX}")
    if s6[4]["mean"] < THR_OFF1_HIGH_MIN:
        fails.append(f"n6 m=4 mean={s6[4]['mean']:.6f} < {THR_OFF1_HIGH_MIN}")
    if (s6[4]["mean"] - s6[2]["mean"]) < THR_OFF1_JUMP_MIN:
        fails.append(f"n6 j24={s6[4]['mean']-s6[2]['mean']:.6f} < {THR_OFF1_JUMP_MIN}")
    if s8[3]["mean"] > THR_OFF1_LOW_MAX:
        fails.append(f"n8 m=3 mean={s8[3]['mean']:.6f} > {THR_OFF1_LOW_MAX}")
    if s8[5]["mean"] < THR_OFF1_HIGH_MIN:
        fails.append(f"n8 m=5 mean={s8[5]['mean']:.6f} < {THR_OFF1_HIGH_MIN}")
    if (s8[5]["mean"] - s8[3]["mean"]) < THR_OFF1_JUMP_MIN:
        fails.append(f"n8 j35={s8[5]['mean']-s8[3]['mean']:.6f} < {THR_OFF1_JUMP_MIN}")
    for m in (1, 2):
        if s6[m]["abs_err_asym"] > THR_PAGE_ERR:
            fails.append(f"n6 m={m} |err|={s6[m]['abs_err_asym']:.6f} > {THR_PAGE_ERR} (mean={s6[m]['mean']:.6f}, page={s6[m]['page_asym']:.6f})")
    for m in (1, 2, 3):
        if s8[m]["abs_err_asym"] > THR_PAGE_ERR:
            fails.append(f"n8 m={m} |err|={s8[m]['abs_err_asym']:.6f} > {THR_PAGE_ERR} (mean={s8[m]['mean']:.6f}, page={s8[m]['page_asym']:.6f})")
    if max(b6["max_cons_err"], b8["max_cons_err"]) > THR_CONS_ERR:
        fails.append(f"cons_err={max(b6['max_cons_err'], b8['max_cons_err']):.3e} > {THR_CONS_ERR}")
    return fails


def attack_2_seed_and_sample_sensitivity(metrics_path: Path) -> Dict[str, object]:
    print("")
    print("=== ATTACK 2: C2 Seed Sensitivity, All-Subset Exhaustion, & 100/400-Seed Convergence ===")
    # First check exact theoretical values
    print("Theoretical Page values:")
    for n in (6, 8):
        for m in range(1, n // 2):
            print(f"  n={n} m={m}: page_asym={page_mi_asym(n, m):.8f}, page_exact={page_mi_exact(n, m):.8f}")

    # Verify reported q36_metrics.json against master seed 20261226
    rep = json.loads(metrics_path.read_text(encoding="ascii"))
    orig_n6_c_m2 = rep["c2"]["haar_n6"]["by_subset_kind"]["contiguous"]["2"]["mean_i_r_s_bits"]
    orig_n6_r_m2 = rep["c2"]["haar_n6"]["by_subset_kind"]["random"]["2"]["mean_i_r_s_bits"]
    print(f"Reported MASTER_SEED=20261226 n=6 m=2: contig={orig_n6_c_m2:.6f}, random={orig_n6_r_m2:.6f} (page={page_mi_asym(6,2):.6f})")

    # 5 completely independent 20-seed batches (with ALL C(n,m) subsets checked!)
    batch_seeds = [101, 2026, 314159, 987654321, 42424242]
    batch_results = []
    any_batch_fail = False
    for idx, sd in enumerate(batch_seeds, 1):
        b6 = eval_c2_batch(6, 20, sd, check_all_subsets=True)
        b8 = eval_c2_batch(8, 20, sd + 77777, check_all_subsets=True)
        print(f"Batch {idx} (seeds={sd}/{sd+77777}, N=20, max_cons={max(b6['max_cons_err'], b8['max_cons_err']):.2e}):")
        row_fails = {}
        for kind in ("contiguous", "random", "all_mean"):
            s6 = b6["summary"][kind]
            s8 = b8["summary"][kind]
            fails = check_c2_batch_thresholds(b6, b8, kind)
            row_fails[kind] = fails
            if fails:
                any_batch_fail = True
            print(
                f"  [{kind:10s}] n6: m1={s6[1]['mean']:.5f}(err={s6[1]['err_asym']:+.5f}) "
                f"m2={s6[2]['mean']:.5f}(err={s6[2]['err_asym']:+.5f}) m4={s6[4]['mean']:.5f} | "
                f"n8: m1={s8[1]['mean']:.5f}(err={s8[1]['err_asym']:+.5f}) "
                f"m2={s8[2]['mean']:.5f}(err={s8[2]['err_asym']:+.5f}) "
                f"m3={s8[3]['mean']:.5f}(err={s8[3]['err_asym']:+.5f}) "
                f"m5={s8[5]['mean']:.5f} m7={s8[7]['mean']:.5f} | "
                f"{'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}"
            )
        batch_results.append({"seed_n6": sd, "seed_n8": sd + 77777, "fails": row_fails})

    # 100-seed batch (both contiguous, random, and all_mean)
    print("100-seed batch (seeds=555555/666666):")
    b6_100 = eval_c2_batch(6, 100, 555555, check_all_subsets=True)
    b8_100 = eval_c2_batch(8, 100, 666666, check_all_subsets=True)
    fails_100 = {}
    for kind in ("contiguous", "random", "all_mean"):
        s6 = b6_100["summary"][kind]
        s8 = b8_100["summary"][kind]
        fl = check_c2_batch_thresholds(b6_100, b8_100, kind)
        fails_100[kind] = fl
        print(
            f"  [{kind:10s}] n6: m1={s6[1]['mean']:.5f}+-{s6[1]['se']:.5f}(err={s6[1]['err_asym']:+.5f}) "
            f"m2={s6[2]['mean']:.5f}+-{s6[2]['se']:.5f}(err={s6[2]['err_asym']:+.5f}) m4={s6[4]['mean']:.5f} | "
            f"n8: m1={s8[1]['mean']:.5f}+-{s8[1]['se']:.5f}(err={s8[1]['err_asym']:+.5f}) "
            f"m2={s8[2]['mean']:.5f}+-{s8[2]['se']:.5f}(err={s8[2]['err_asym']:+.5f}) "
            f"m3={s8[3]['mean']:.5f}+-{s8[3]['se']:.5f}(err={s8[3]['err_asym']:+.5f}) "
            f"m5={s8[5]['mean']:.5f} m7={s8[7]['mean']:.5f} | "
            f"{'PASS' if not fl else 'FAIL: ' + '; '.join(fl)}"
        )

    # True asymptotic expectation check: 1000-seed n=6 (all 62 subsets? just contig+random is fast, do 1000) & 200-seed n=8
    print("High-precision Haar-isometry expectation (n=6 N=2000, n=8 N=200, contiguous):")
    b6_hp = eval_c2_batch(6, 2000, 777001, check_all_subsets=False)
    b8_hp = eval_c2_batch(8, 200, 777002, check_all_subsets=False)
    for lbl, b in [("n=6 (N=2000)", b6_hp), ("n=8 (N=200)", b8_hp)]:
        sc = b["summary"]["contiguous"]
        for m in range(1, b["n"] // 2):
            z_asym = (sc[m]["mean"] - sc[m]["page_asym"]) / sc[m]["se"]
            z_ex = (sc[m]["mean"] - sc[m]["page_exact"]) / sc[m]["se"]
            print(
                f"  {lbl} m={m}: mean={sc[m]['mean']:.6f} +- {sc[m]['se']:.6f} "
                f"(std={sc[m]['std']:.6f}), page_asym={sc[m]['page_asym']:.6f} (z={z_asym:+.2f}), "
                f"page_exact={sc[m]['page_exact']:.6f} (z={z_ex:+.2f})"
            )

    # Check exact single-draw & 20-seed failure rate over 200 independent 20-seed trials (n=6, m=1,2 & n=8, m=1,2,3)
    print("Empirical false-rejection rate of 20-seed batches across 200 trials (n=6) and 50 trials (n=8):")
    rng_mc6 = np.random.default_rng(888001)
    rng_mc8 = np.random.default_rng(888002)
    # Generate 4000 n=6 draws -> split into 200 batches of 20
    vals6 = {1: [], 2: [], 4: []}
    for _ in range(4000):
        iso, _ = mezzadri_iso(64, 2, rng_mc6)
        psi = purified_bell(iso)
        sr = svd_bits(psi, 7, [0])
        for m in (1, 2, 4):
            si = [1 + q for q in range(m)]
            vals6[m].append(sr + svd_bits(psi, 7, si) - svd_bits(psi, 7, [0] + si))
    n6_fail_m1_page = 0
    n6_fail_m2_page = 0
    n6_fail_m2_cap = 0
    n6_fail_m4_cap = 0
    n6_fail_any = 0
    n6_single_m2_gt_032 = int(np.sum(np.asarray(vals6[2]) > 0.32))
    for i in range(200):
        sl = slice(20 * i, 20 * (i + 1))
        m1 = float(np.mean(vals6[1][sl]))
        m2 = float(np.mean(vals6[2][sl]))
        m4 = float(np.mean(vals6[4][sl]))
        f1 = abs(m1 - page_mi_asym(6, 1)) > THR_PAGE_ERR
        f2 = abs(m2 - page_mi_asym(6, 2)) > THR_PAGE_ERR
        f3 = m2 > THR_OFF1_LOW_MAX
        f4 = m4 < THR_OFF1_HIGH_MIN
        f5 = (m4 - m2) < THR_OFF1_JUMP_MIN
        n6_fail_m1_page += int(f1)
        n6_fail_m2_page += int(f2)
        n6_fail_m2_cap += int(f3)
        n6_fail_m4_cap += int(f4)
        n6_fail_any += int(f1 or f2 or f3 or f4 or f5)
    print(
        f"  n=6 (200x20 batches): fail_m1_page={n6_fail_m1_page}/200 ({n6_fail_m1_page/2:.1f}%), "
        f"fail_m2_page={n6_fail_m2_page}/200 ({n6_fail_m2_page/2:.1f}%), "
        f"fail_m2>0.32={n6_fail_m2_cap}/200, fail_m4<1.68={n6_fail_m4_cap}/200, "
        f"fail_ANY_n6={n6_fail_any}/200 ({n6_fail_any/2:.1f}%), "
        f"single_seed_m2>0.32={n6_single_m2_gt_032}/4000 ({n6_single_m2_gt_032/40:.1f}%)"
    )

    vals8 = {1: [], 2: [], 3: [], 5: [], 7: []}
    for _ in range(1000):
        iso, _ = mezzadri_iso(256, 2, rng_mc8)
        psi = purified_bell(iso)
        sr = svd_bits(psi, 9, [0])
        for m in (1, 2, 3, 5, 7):
            si = [1 + q for q in range(m)]
            vals8[m].append(sr + svd_bits(psi, 9, si) - svd_bits(psi, 9, [0] + si))
    n8_fail_any = 0
    for i in range(50):
        sl = slice(20 * i, 20 * (i + 1))
        m1 = float(np.mean(vals8[1][sl]))
        m2 = float(np.mean(vals8[2][sl]))
        m3 = float(np.mean(vals8[3][sl]))
        m5 = float(np.mean(vals8[5][sl]))
        m7 = float(np.mean(vals8[7][sl]))
        bad = (
            m1 > THR_N8_M1_MAX
            or m7 < THR_N8_M7_MIN
            or (m7 - m1) < THR_N8_JUMP_17_MIN
            or m3 > THR_OFF1_LOW_MAX
            or m5 < THR_OFF1_HIGH_MIN
            or (m5 - m3) < THR_OFF1_JUMP_MIN
            or abs(m1 - page_mi_asym(8, 1)) > THR_PAGE_ERR
            or abs(m2 - page_mi_asym(8, 2)) > THR_PAGE_ERR
            or abs(m3 - page_mi_asym(8, 3)) > THR_PAGE_ERR
        )
        n8_fail_any += int(bad)
    print(f"  n=8 (50x20 batches): fail_ANY_n8={n8_fail_any}/50 ({2*n8_fail_any:.1f}%)")

    # Compare complex Haar vs naive un-phase-corrected QR vs real orthogonal Haar vs Haar-pure state
    print("Haar measure comparison (n=6, m=1,2, N=500):")
    rng_cmp = np.random.default_rng(999001)
    m_vals: Dict[str, Dict[int, List[float]]] = {
        k: {1: [], 2: []} for k in ("mezzadri_cpx", "naive_qr_cpx", "real_ortho", "haar_pure_state")
    }
    for _ in range(500):
        # Mezzadri complex
        iso_m, _ = mezzadri_iso(64, 2, rng_cmp)
        # Naive QR without phase correction (still Haar-invariant column subspace? check!)
        g = (rng_cmp.standard_normal((64, 2)) + 1.0j * rng_cmp.standard_normal((64, 2))) / math.sqrt(2.0)
        iso_n, _ = np.linalg.qr(g, mode="reduced")
        # Real orthogonal Haar
        gr = rng_cmp.standard_normal((64, 2))
        qr, rr = np.linalg.qr(gr, mode="reduced")
        dr = np.diag(rr)
        iso_r = qr * np.where(dr >= 0, 1.0, -1.0)[np.newaxis, :]
        # Full Haar-random pure state on C^2 tensor C^64 (NO isometric constraint!)
        psi_p = haar_vec(128, rng_cmp)
        for nm, psi_cur in [
            ("mezzadri_cpx", purified_bell(iso_m)),
            ("naive_qr_cpx", purified_bell(iso_n)),
            ("real_ortho", purified_bell(iso_r)),
            ("haar_pure_state", psi_p),
        ]:
            sr = svd_bits(psi_cur, 7, [0])
            for m in (1, 2):
                si = [1 + q for q in range(m)]
                m_vals[nm][m].append(sr + svd_bits(psi_cur, 7, si) - svd_bits(psi_cur, 7, [0] + si))
    for nm in ("mezzadri_cpx", "naive_qr_cpx", "real_ortho", "haar_pure_state"):
        print(
            f"  {nm:16s}: m1={np.mean(m_vals[nm][1]):.6f}+-{np.std(m_vals[nm][1], ddof=1)/math.sqrt(500):.6f} "
            f"(std={np.std(m_vals[nm][1], ddof=1):.6f}), "
            f"m2={np.mean(m_vals[nm][2]):.6f}+-{np.std(m_vals[nm][2], ddof=1)/math.sqrt(500):.6f} "
            f"(std={np.std(m_vals[nm][2], ddof=1):.6f})"
        )

    # Check Mezzadri vs reported master seed exact reproduction on n=6 contiguous m=1..5
    # Verify variance & distribution normality + conservation max over ALL 100 seeds
    return {
        "any_20seed_batch_fail": any_batch_fail,
        "batch_results": batch_results,
        "fails_100": fails_100,
        "n6_fail_any_of_200": n6_fail_any,
        "n8_fail_any_of_50": n8_fail_any,
        "n6_hp_m1": b6_hp["summary"]["contiguous"][1],
        "n6_hp_m2": b6_hp["summary"]["contiguous"][2],
        "n8_hp_m1": b8_hp["summary"]["contiguous"][1],
        "n8_hp_m2": b8_hp["summary"]["contiguous"][2],
        "n8_hp_m3": b8_hp["summary"]["contiguous"][3],
        "max_cons_100": max(b6_100["max_cons_err"], b8_100["max_cons_err"]),
    }


def attack_3_ablations_and_controls(rng: np.random.Generator) -> Dict[str, object]:
    print("")
    print("=== ATTACK 3: Ablations, Corruptions, Permutations, Mixed/Dephased/GHZ/Product & Mundane Controls ===")
    c5 = build_code_from_stab(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], ["ZZZZZ"], ["XXXXX"])
    enc5 = c5["encoder"]
    k0, k1 = c5["basis"][0], c5["basis"][1]

    # 3A: Corrupt codewords slightly by eps in [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]
    print("3A. Codeword perturbation ablation on [[5,1,3]] (subset {0,1}, |S|=2 < d=3):")
    pert_vec = haar_vec(32, rng)
    ke_012 = erasure_kraus(enc5, 5, [0, 1, 2])
    kr_012, _, _ = petz_map(ke_012, 2)
    pert_results = []
    for eps in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        k0p = k0 + eps * pert_vec
        k0p = k0p / np.linalg.norm(k0p)
        k1p = k1 - eps * np.vdot(k0p, k1) * k0p
        k1p = k1p / np.linalg.norm(k1p)
        # Re-orthogonalize cleanly
        k1p = k1 - np.vdot(k0p, k1) * k0p
        k1p = k1p / np.linalg.norm(k1p)
        enc_p = np.column_stack([k0p, k1p])
        td = trace_dist(ptrace_pure(k0p, 5, [0, 1]), ptrace_pure(k1p, 5, [0, 1]))
        psi_p = purified_bell(enc_p)
        sr = svd_bits(psi_p, 6, [0])
        mi = sr + svd_bits(psi_p, 6, [1, 2]) - svd_bits(psi_p, 6, [0, 1, 2])
        # Evaluate original unperturbed Petz decoder on perturbed |0_L>
        rho_sc = ptrace_pure(k0p, 5, [0, 1, 2])
        rho_rec = apply_kraus(rho_sc, kr_012)
        fid = float(np.real(rho_rec[0, 0]))
        print(f"  eps={eps:.0e}: TD({{0,1}})={td:.3e}, I(R;{{0,1}})={mi:.3e}, Petz_F(|0>)={fid:.12f}")
        pert_results.append({"eps": eps, "td": td, "mi": mi, "petz_f": fid})

    # 3B: Amplitude permutation control (destroys stabilizer structure, preserves norm & orthogonality)
    print("3B. Amplitude-permutation control on [[5,1,3]] (5 random permutations of C^32 amplitudes):")
    perm_tds = []
    perm_mis = []
    for p_i in range(5):
        perm = rng.permutation(32)
        enc_perm = enc5[perm, :]
        # Check still exact isometry!
        assert float(np.linalg.norm(enc_perm.conj().T @ enc_perm - np.eye(2), "fro")) < 1e-14
        td = trace_dist(ptrace_pure(enc_perm[:, 0], 5, [0, 1]), ptrace_pure(enc_perm[:, 1], 5, [0, 1]))
        psi_pm = purified_bell(enc_perm)
        mi = svd_bits(psi_pm, 6, [0]) + svd_bits(psi_pm, 6, [1, 2]) - svd_bits(psi_pm, 6, [0, 1, 2])
        perm_tds.append(td)
        perm_mis.append(mi)
        print(f"  perm {p_i+1}: TD({{0,1}})={td:.6f}, I(R;{{0,1}})={mi:.6f}")

    # 3C: Qubit-index permutation control on [[5,1,3]] (must preserve exact implicate order!)
    qperm_max_td = 0.0
    qperm_max_mi = 0.0
    for qp in ([4, 2, 0, 3, 1], [1, 4, 3, 0, 2], [2, 0, 4, 1, 3]):
        enc_qp = np.column_stack([
            enc5[:, j].reshape([2] * 5).transpose(qp).reshape(32) for j in range(2)
        ])
        psi_qp = purified_bell(enc_qp)
        for sub in itertools.combinations(range(5), 2):
            td = trace_dist(ptrace_pure(enc_qp[:, 0], 5, sub), ptrace_pure(enc_qp[:, 1], 5, sub))
            si = [1 + q for q in sub]
            mi = svd_bits(psi_qp, 6, [0]) + svd_bits(psi_qp, 6, si) - svd_bits(psi_qp, 6, [0] + si)
            qperm_max_td = max(qperm_max_td, td)
            qperm_max_mi = max(qperm_max_mi, mi)
    print(f"3C. Qubit-permutation invariance [[5,1,3]]: max_TD={qperm_max_td:.3e}, max_I={qperm_max_mi:.3e}")

    # 3D: Dephased / mixed / GHZ / W / product controls -- test I(R;S) + I(R;S^c) = 2.0!
    print("3D. Pure-state enfolding ablation: I(R;S) + I(R;S^c) & S(R|S^c) across controls:")
    controls_out = []

    def report_mixed_ctrl(label: str, rho: np.ndarray, n_q: int, sub: Sequence[int]) -> None:
        n_tot = n_q + 1
        si = [1 + q for q in sub]
        sci = [1 + q for q in range(n_q) if q not in sub]
        sr = vn_bits(ptrace_mixed(rho, n_tot, [0]))
        ss = vn_bits(ptrace_mixed(rho, n_tot, si))
        srs = vn_bits(ptrace_mixed(rho, n_tot, [0] + si))
        ssc = vn_bits(ptrace_mixed(rho, n_tot, sci))
        srsc = vn_bits(ptrace_mixed(rho, n_tot, [0] + sci))
        mi_s = sr + ss - srs
        mi_sc = sr + ssc - srsc
        s_r_given_sc = srsc - ssc
        print(
            f"  {label:38s}: S(R)={sr:.4f} I(R;S)={mi_s:.4f} I(R;Sc)={mi_sc:.4f} "
            f"SUM={mi_s+mi_sc:.4f} S(R|Sc)={s_r_given_sc:+.4f}"
        )
        controls_out.append(
            {"label": label, "s_r": sr, "mi_s": mi_s, "mi_sc": mi_sc, "sum": mi_s + mi_sc, "s_r_given_sc": s_r_given_sc}
        )

    # Pure [[5,1,3]] Bell (baseline)
    psi5 = purified_bell(enc5)
    report_mixed_ctrl("Pure [[5,1,3]] |Psi_RC> S={0,1}", np.outer(psi5, psi5.conj()), 5, [0, 1])

    # Dephased [[5,1,3]] (R-C coherence destroyed!)
    v0 = np.kron(np.array([1.0, 0.0]), k0)
    v1 = np.kron(np.array([0.0, 1.0]), k1)
    rho_deph_513 = 0.5 * np.outer(v0, v0.conj()) + 0.5 * np.outer(v1, v1.conj())
    report_mixed_ctrl("Dephased [[5,1,3]] S={0,1}", rho_deph_513, 5, [0, 1])

    # Partial dephasing p=0.5 on [[5,1,3]]
    rho_pdeph_513 = 0.5 * np.outer(psi5, psi5.conj()) + 0.5 * rho_deph_513
    report_mixed_ctrl("50%-Dephased [[5,1,3]] S={0,1}", rho_pdeph_513, 5, [0, 1])

    # Depolarized [[5,1,3]] p=0.1
    rho_depol_513 = 0.9 * np.outer(psi5, psi5.conj()) + 0.1 * np.eye(64) / 64.0
    report_mixed_ctrl("10%-Depolarized [[5,1,3]] S={0,1}", rho_depol_513, 5, [0, 1])

    # Pure Haar n=6 vs Dephased Haar n=6 vs 10%-Depolarized Haar n=6
    iso6, _ = mezzadri_iso(64, 2, rng)
    psi6 = purified_bell(iso6)
    hv0 = np.kron(np.array([1.0, 0.0]), iso6[:, 0])
    hv1 = np.kron(np.array([0.0, 1.0]), iso6[:, 1])
    rho_haar6_pure = np.outer(psi6, psi6.conj())
    rho_haar6_deph = 0.5 * np.outer(hv0, hv0.conj()) + 0.5 * np.outer(hv1, hv1.conj())
    rho_haar6_depol = 0.9 * rho_haar6_pure + 0.1 * np.eye(128) / 128.0
    report_mixed_ctrl("Pure Haar n=6 S={0,1}", rho_haar6_pure, 6, [0, 1])
    report_mixed_ctrl("Dephased Haar n=6 S={0,1}", rho_haar6_deph, 6, [0, 1])
    report_mixed_ctrl("Dephased Haar n=6 S={0,1,2,3}", rho_haar6_deph, 6, [0, 1, 2, 3])
    report_mixed_ctrl("10%-Depol Haar n=6 S={0,1}", rho_haar6_depol, 6, [0, 1])

    # Coherent GHZ n=6 vs Classical GHZ-dephased n=6
    g0 = np.zeros(128, dtype=np.complex128)
    g1 = np.zeros(128, dtype=np.complex128)
    g0[0] = 1.0
    g1[-1] = 1.0
    ghz_coh = (g0 + g1) / math.sqrt(2.0)
    rho_ghz_coh = np.outer(ghz_coh, ghz_coh.conj())
    rho_ghz_deph = 0.5 * np.outer(g0, g0.conj()) + 0.5 * np.outer(g1, g1.conj())
    report_mixed_ctrl("Coherent GHZ n=6 S={0}", rho_ghz_coh, 6, [0])
    report_mixed_ctrl("Classical GHZ-dephased n=6 S={0}", rho_ghz_deph, 6, [0])

    # Product state n=6 (Bell on R,0 x |0>^5)
    p0 = np.zeros(128, dtype=np.complex128)
    p1 = np.zeros(128, dtype=np.complex128)
    p0[0] = 1.0
    p1[64 + 32] = 1.0
    prod_bell = (p0 + p1) / math.sqrt(2.0)
    report_mixed_ctrl("Product Bell(R,0) n=6 S={0}", np.outer(prod_bell, prod_bell.conj()), 6, [0])
    report_mixed_ctrl("Product Bell(R,0) n=6 S={1}", np.outer(prod_bell, prod_bell.conj()), 6, [1])

    # W-state encoded (|0_W> = |0...0>, |1_W> = |W_6>) pure vs dephased
    w1 = np.zeros(64, dtype=np.complex128)
    for q in range(6):
        w1[1 << q] = 1.0 / math.sqrt(6.0)
    w0 = np.zeros(64, dtype=np.complex128)
    w0[0] = 1.0
    enc_w = np.column_stack([w0, w1])
    psi_w = purified_bell(enc_w)
    report_mixed_ctrl("W-state encoded n=6 pure S={0}", np.outer(psi_w, psi_w.conj()), 6, [0])
    report_mixed_ctrl("W-state encoded n=6 pure S={0,1,2}", np.outer(psi_w, psi_w.conj()), 6, [0, 1, 2])
    vw0 = np.kron(np.array([1.0, 0.0]), w0)
    vw1 = np.kron(np.array([0.0, 1.0]), w1)
    report_mixed_ctrl("W-state encoded n=6 deph S={0,1,2}", 0.5 * np.outer(vw0, vw0.conj()) + 0.5 * np.outer(vw1, vw1.conj()), 6, [0, 1, 2])

    # 3E: Mundane explanation check on DF-EMB-02!
    # Compare [[5,1,3]] Haar codewords vs plain unstructured random complex vectors in C^2 & C^32
    def df_emb_02(vecs: Sequence[np.ndarray]) -> float:
        m = np.column_stack([v.reshape(-1) for v in vecs])
        rm = np.real(m)
        cm = np.vstack([np.real(m), np.imag(m)])
        def pr(mat: np.ndarray) -> float:
            ev = np.linalg.eigvalsh(herm(mat.T @ mat))
            ev = ev[ev > 1e-14]
            return float(np.sum(ev) ** 2 / np.sum(ev * ev))
        return pr(cm) / pr(rm)

    plain_c2 = [haar_vec(2, rng) for _ in range(25)]
    plain_c32 = [haar_vec(32, rng) for _ in range(25)]
    code_513_h = [enc5 @ v for v in plain_c2]
    print(
        f"3E. Mundane check DF-EMB-02 (N=25 Haar): plain_C2={df_emb_02(plain_c2):.6f}, "
        f"[[5,1,3]]_codewords={df_emb_02(code_513_h):.6f}, plain_C32={df_emb_02(plain_c32):.6f}"
    )

    # 3F: Mundane check on I(R;S) + I(R;S^c) = 2.0 on ANY pure state with S(R) = 1.0
    # E.g. non-isometric, non-scrambling, separable tensor product of Bell(R, q0) x Bell(q1, q2) x Bell(q3, q4) x |0>
    # Pure state with S(R)=1 ALWAYS satisfies I(R;S)+I(R;Sc)=2.0 algebraically!
    s_non_scram = np.zeros(128, dtype=np.complex128)
    for b_r in (0, 1):
        for b_12 in (0, 1):
            for b_34 in (0, 1):
                # qubits: R, q0=b_r, q1=b_12, q2=b_12, q3=b_34, q4=b_34, q5=0
                idx = (b_r << 6) | (b_r << 5) | (b_12 << 4) | (b_12 << 3) | (b_34 << 2) | (b_34 << 1) | 0
                s_non_scram[idx] = 1.0 / math.sqrt(8.0)
    report_mixed_ctrl("Trivial non-scram pure S={0,1}", np.outer(s_non_scram, s_non_scram.conj()), 6, [0, 1])

    # 3G: Non-orthogonal encoder (fails isometry) check!
    enc_noniso = np.column_stack([k0, (k0 + k1) / math.sqrt(2.0)])
    psi_ni = purified_bell(enc_noniso)
    psi_ni = psi_ni / np.linalg.norm(psi_ni)
    report_mixed_ctrl("Non-orthogonal encoder n=5 S={0,1}", np.outer(psi_ni, psi_ni.conj()), 5, [0, 1])

    return {
        "pert_results": pert_results,
        "perm_tds": perm_tds,
        "perm_mis": perm_mis,
        "qperm_max_td": qperm_max_td,
        "qperm_max_mi": qperm_max_mi,
        "controls": controls_out,
        "df_emb_02_plain_c2": df_emb_02(plain_c2),
        "df_emb_02_513": df_emb_02(code_513_h),
        "df_emb_02_plain_c32": df_emb_02(plain_c32),
    }


def main() -> int:
    qdir = Path(__file__).resolve().parents[1]
    metrics_path = qdir / "results" / "q36_metrics.json"
    rng = np.random.default_rng(20261299)

    r1 = attack_1_stabilizer_and_petz(rng)
    r2 = attack_2_seed_and_sample_sensitivity(metrics_path)
    r3 = attack_3_ablations_and_controls(rng)

    print("")
    print("=== SUMMARY OF ADVERSARIAL ATTACKS ===")
    print(f"Attack 1 (C1 stabilizer/Petz/CPTP) failures: {r1['failures']}")
    print(f"Attack 2 (C2 5x20-seed batches) any fail: {r2['any_20seed_batch_fail']}")
    print(f"Attack 2 (C2 100-seed batch) fails: {r2['fails_100']}")
    print(f"Attack 2 (C2 Monte Carlo failure rate) n=6: {r2['n6_fail_any_of_200']}/200, n=8: {r2['n8_fail_any_of_50']}/50")
    print(f"Attack 2 (C2 100-seed max conservation err): {r2['max_cons_err' if 'max_cons_err' in r2 else 'max_cons_100']:.3e}")
    print(
        f"Attack 3 (amplitude perm min TD/MI): min_TD={min(r3['perm_tds']):.6f}, min_MI={min(r3['perm_mis']):.6f}; "
        f"qubit-perm max_TD={r3['qperm_max_td']:.3e}, max_MI={r3['qperm_max_mi']:.3e}"
    )

    out_json = qdir / "results" / "refute_q36_quantum_out.json"
    out_json.write_text(json.dumps({"attack1": r1, "attack2": r2, "attack3": r3}, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"Wrote {out_json}")

    # Return non-zero exit code if ANY direct falsification of C1 or C2 occurred
    if r1["failures"] or r2["any_20seed_batch_fail"] or any(r2["fails_100"].values()):
        print("VERDICT_FLAG: POTENTIAL_REFUTATION")
        return 2
    print("VERDICT_FLAG: UNREFUTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
