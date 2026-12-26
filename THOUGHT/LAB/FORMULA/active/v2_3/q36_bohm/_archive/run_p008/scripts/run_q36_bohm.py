#!/usr/bin/env python3
"""Independent Stage 4 verifier experiment for Q36 (q36_bohm).

Implements all C1 and C2 measurements from brief_2026-12-26.md from scratch
in complex128 exact linear algebra using only Python stdlib, numpy, and scipy.

Outputs:
  results/q36_metrics.json
"""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


# Fixed deterministic seeds for full reproducibility.
SEED_C1_RECOVERY_513 = 2026122601
SEED_C1_RECOVERY_422_K1 = 2026122602
SEED_C1_RECOVERY_422_K2 = 2026122603
SEED_C2_N6 = 2026122606
SEED_C2_N8 = 2026122608
SEED_C2_SUBSETS_N6 = 2026122616
SEED_C2_SUBSETS_N8 = 2026122618
SEED_DF_EMB02 = 2026122620

N_HAAR_LOGICAL_STATES = 25
N_HAAR_ISOMETRIES = 20
N_RANDOM_SUBSETS_PER_M = 5


I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULI_MAP = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}


def pauli_string_matrix(spec: str) -> np.ndarray:
    mat = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in spec:
        mat = np.kron(mat, PAULI_MAP[ch])
    return mat


def commutator_norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a @ b - b @ a, ord="fro"))


def anticommutator_norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a @ b + b @ a, ord="fro"))


def partial_trace_pure(psi: np.ndarray, n_qubits: int, keep: Sequence[int]) -> np.ndarray:
    """Reduced density matrix rho_keep = Tr_{keep^c}(|psi><psi|)."""
    keep_list = list(keep)
    comp = [q for q in range(n_qubits) if q not in keep_list]
    if not keep_list:
        val = np.vdot(psi, psi)
        return np.array([[val]], dtype=np.complex128)
    if not comp:
        return np.outer(psi, psi.conj())
    tensor = psi.reshape((2,) * n_qubits)
    perm = keep_list + comp
    mat = np.transpose(tensor, perm).reshape(1 << len(keep_list), 1 << len(comp))
    return mat @ mat.conj().T


def von_neumann_entropy_bits(rho: np.ndarray) -> float:
    """Exact von Neumann entropy in bits from Hermitian density matrix rho."""
    rho_h = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(rho_h)
    evals = np.clip(evals.real, 0.0, None)
    total = float(evals.sum())
    if total > 0.0:
        evals = evals / total
    pos = evals[evals > 1e-15]
    if pos.size == 0:
        return 0.0
    return float(-np.sum(pos * np.log2(pos)))


def von_neumann_entropy_pure_bipartition_svd(
    psi: np.ndarray, n_qubits: int, keep: Sequence[int]
) -> float:
    """Exact von Neumann entropy in bits via SVD across keep | keep^c."""
    keep_list = list(keep)
    comp = [q for q in range(n_qubits) if q not in keep_list]
    if not keep_list or not comp:
        return 0.0
    tensor = psi.reshape((2,) * n_qubits)
    mat = np.transpose(tensor, keep_list + comp).reshape(1 << len(keep_list), 1 << len(comp))
    svals = np.linalg.svd(mat, compute_uv=False)
    probs = svals * svals
    total = float(probs.sum())
    if total > 0.0:
        probs = probs / total
    pos = probs[probs > 1e-30]
    if pos.size == 0:
        return 0.0
    return float(-np.sum(pos * np.log2(pos)))


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    diff = 0.5 * ((rho - sigma) + (rho - sigma).conj().T)
    evals = np.linalg.eigvalsh(diff)
    return float(0.5 * np.sum(np.abs(evals)))


def participation_ratio(evals: np.ndarray) -> float:
    pos = evals.real[evals.real > 1e-15]
    if pos.size == 0:
        return 0.0
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    return float((s1 * s1) / s2)


def df_emb_01_from_rho(rho: np.ndarray) -> float:
    rho_h = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(rho_h)
    return participation_ratio(evals)


def gram_pr_ratio_complex_vs_real(vectors_cols: np.ndarray) -> Dict[str, float]:
    """Compute DF-EMB-02 = PR(G_cpx) / PR(G_real) on column-stacked complex vectors."""
    g_cpx = vectors_cols.conj().T @ vectors_cols
    g_cpx = 0.5 * (g_cpx + g_cpx.conj().T)
    re_part = vectors_cols.real
    g_real = re_part.T @ re_part
    g_real = 0.5 * (g_real + g_real.T)
    pr_cpx = participation_ratio(np.linalg.eigvalsh(g_cpx))
    pr_real = participation_ratio(np.linalg.eigvalsh(g_real))
    ratio = float(pr_cpx / pr_real) if pr_real > 0.0 else float("nan")
    return {"pr_complex": pr_cpx, "pr_real": pr_real, "df_emb_02_ratio": ratio}


def rho_pr_ratio_complex_vs_real(rho: np.ndarray) -> Dict[str, float]:
    rho_h = 0.5 * (rho + rho.conj().T)
    rho_re = 0.5 * (rho.real + rho.real.T)
    pr_cpx = participation_ratio(np.linalg.eigvalsh(rho_h))
    pr_real = participation_ratio(np.linalg.eigvalsh(rho_re))
    ratio = float(pr_cpx / pr_real) if pr_real > 0.0 else float("nan")
    return {"pr_complex": pr_cpx, "pr_real": pr_real, "df_emb_02_ratio": ratio}


def haar_random_state(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
    return z / np.linalg.norm(z)


def mezzadri_haar_isometry(dim_out: int, dim_in: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Mezzadri Haar-random isometry V: C^{dim_in} -> C^{dim_out}."""
    g = (rng.normal(size=(dim_out, dim_in)) + 1.0j * rng.normal(size=(dim_out, dim_in))) / math.sqrt(2.0)
    q, r = np.linalg.qr(g, mode="reduced")
    diag_r = np.diag(r)
    abs_r = np.abs(diag_r)
    phases = np.where(abs_r > 0.0, diag_r / abs_r, 1.0 + 0.0j)
    return q * phases[np.newaxis, :]


def align_phase(vec: np.ndarray, ref_vec: np.ndarray) -> np.ndarray:
    overlap = np.vdot(vec, ref_vec)
    mag = abs(overlap)
    if mag < 1e-12:
        raise ValueError(f"Expected nonzero overlap for phase alignment, got {mag}")
    return vec * (overlap / mag)


def build_513_code() -> Dict[str, object]:
    g_specs = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    gs = [pauli_string_matrix(s) for s in g_specs]
    z_l = pauli_string_matrix("ZZZZZ")
    x_l = pauli_string_matrix("XXXXX")
    ident = np.eye(32, dtype=np.complex128)

    max_stab_comm = max(
        commutator_norm(gs[i], gs[j]) for i in range(4) for j in range(i + 1, 4)
    )
    max_log_stab_comm = max(
        max(commutator_norm(z_l, g), commutator_norm(x_l, g)) for g in gs
    )
    log_anticomm = anticommutator_norm(z_l, x_l)

    p_code = ident.copy()
    for g in gs:
        p_code = p_code @ (0.5 * (ident + g))
    p_code = 0.5 * (p_code + p_code.conj().T)
    p0 = 0.5 * (p_code @ (ident + z_l))
    p0 = 0.5 * (p0 + p0.conj().T)
    p1 = 0.5 * (p_code @ (ident - z_l))
    p1 = 0.5 * (p1 + p1.conj().T)

    e0, v0 = np.linalg.eigh(p0)
    e1, v1 = np.linalg.eigh(p1)
    ket0 = v0[:, -1]
    ket0 = ket0 / np.linalg.norm(ket0)
    ket1_raw = v1[:, -1]
    ket1_raw = ket1_raw / np.linalg.norm(ket1_raw)
    ket1 = align_phase(ket1_raw, x_l @ ket0)

    max_stab_eig_err = max(
        max(float(np.linalg.norm(g @ ket0 - ket0)), float(np.linalg.norm(g @ ket1 - ket1)))
        for g in gs
    )
    z_err = max(
        float(np.linalg.norm(z_l @ ket0 - ket0)),
        float(np.linalg.norm(z_l @ ket1 + ket1)),
    )
    x_err = float(np.linalg.norm(x_l @ ket0 - ket1))
    x_err_rev = float(np.linalg.norm(x_l @ ket1 - ket0))
    ortho_err = float(np.linalg.norm(np.column_stack([ket0, ket1]).conj().T @ np.column_stack([ket0, ket1]) - np.eye(2)))

    return {
        "name": "[[5,1,3]]",
        "n": 5,
        "k": 1,
        "d": 3,
        "df_qec_01": (3 - 1) // 2,
        "basis": np.column_stack([ket0, ket1]),
        "algebra_checks": {
            "p_code_trace": float(np.trace(p_code).real),
            "p0_top_eig": float(e0[-1]),
            "p1_top_eig": float(e1[-1]),
            "p0_second_eig": float(e0[-2]),
            "p1_second_eig": float(e1[-2]),
            "max_stab_comm_norm": max_stab_comm,
            "max_log_stab_comm_norm": max_log_stab_comm,
            "logical_anticomm_norm": log_anticomm,
            "max_stab_eig_err": max_stab_eig_err,
            "z_logical_eig_err": z_err,
            "x_logical_0_to_1_err": x_err,
            "x_logical_1_to_0_err": x_err_rev,
            "basis_orthonormality_err": ortho_err,
        },
    }


def build_422_code() -> Dict[str, object]:
    g_specs = ["XXXX", "ZZZZ"]
    gs = [pauli_string_matrix(s) for s in g_specs]
    z_l1 = pauli_string_matrix("ZZII")
    z_l2 = pauli_string_matrix("ZIZI")
    x_l1 = pauli_string_matrix("XIXI")
    x_l2 = pauli_string_matrix("XXII")
    ident = np.eye(16, dtype=np.complex128)

    log_ops = [z_l1, z_l2, x_l1, x_l2]
    max_stab_comm = commutator_norm(gs[0], gs[1])
    max_log_stab_comm = max(commutator_norm(op, g) for op in log_ops for g in gs)
    algebra_errs = {
        "z1_z2_comm": commutator_norm(z_l1, z_l2),
        "x1_x2_comm": commutator_norm(x_l1, x_l2),
        "z1_x2_comm": commutator_norm(z_l1, x_l2),
        "z2_x1_comm": commutator_norm(z_l2, x_l1),
        "z1_x1_anticomm": anticommutator_norm(z_l1, x_l1),
        "z2_x2_anticomm": anticommutator_norm(z_l2, x_l2),
    }

    p_code = 0.5 * (ident + gs[0]) @ (0.5 * (ident + gs[1]))
    p_code = 0.5 * (p_code + p_code.conj().T)

    basis_list: List[np.ndarray] = []
    top_eigs: List[float] = []
    sec_eigs: List[float] = []
    for z1, z2 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        s1 = 1.0 if z1 == 0 else -1.0
        s2 = 1.0 if z2 == 0 else -1.0
        p = p_code @ (0.5 * (ident + s1 * z_l1)) @ (0.5 * (ident + s2 * z_l2))
        p = 0.5 * (p + p.conj().T)
        ev, evec = np.linalg.eigh(p)
        top_eigs.append(float(ev[-1]))
        sec_eigs.append(float(ev[-2]))
        ket = evec[:, -1]
        ket = ket / np.linalg.norm(ket)
        basis_list.append(ket)

    # Order: |00_L>, |01_L>, |10_L>, |11_L>.
    ket00 = basis_list[0]
    ket01 = align_phase(basis_list[1], x_l2 @ ket00)
    ket10 = align_phase(basis_list[2], x_l1 @ ket00)
    ket11 = align_phase(basis_list[3], (x_l1 @ x_l2) @ ket00)
    basis = np.column_stack([ket00, ket01, ket10, ket11])

    max_stab_eig_err = max(
        float(np.linalg.norm(g @ basis[:, j] - basis[:, j]))
        for g in gs
        for j in range(4)
    )
    z_err = max(
        float(np.linalg.norm(z_l1 @ ket00 - ket00)),
        float(np.linalg.norm(z_l1 @ ket01 - ket01)),
        float(np.linalg.norm(z_l1 @ ket10 + ket10)),
        float(np.linalg.norm(z_l1 @ ket11 + ket11)),
        float(np.linalg.norm(z_l2 @ ket00 - ket00)),
        float(np.linalg.norm(z_l2 @ ket01 + ket01)),
        float(np.linalg.norm(z_l2 @ ket10 - ket10)),
        float(np.linalg.norm(z_l2 @ ket11 + ket11)),
    )
    x_err = max(
        float(np.linalg.norm(x_l1 @ ket00 - ket10)),
        float(np.linalg.norm(x_l1 @ ket01 - ket11)),
        float(np.linalg.norm(x_l2 @ ket00 - ket01)),
        float(np.linalg.norm(x_l2 @ ket10 - ket11)),
    )
    ortho_err = float(np.linalg.norm(basis.conj().T @ basis - np.eye(4)))

    return {
        "name": "[[4,2,2]]",
        "n": 4,
        "k": 2,
        "d": 2,
        "df_qec_01": (2 - 1) // 2,
        "basis": basis,
        "algebra_checks": {
            "p_code_trace": float(np.trace(p_code).real),
            "projector_top_eigs": top_eigs,
            "projector_second_eigs": sec_eigs,
            "max_stab_comm_norm": max_stab_comm,
            "max_log_stab_comm_norm": max_log_stab_comm,
            "logical_algebra_errs": algebra_errs,
            "max_stab_eig_err": max_stab_eig_err,
            "z_logical_eig_err": z_err,
            "x_logical_flip_err": x_err,
            "basis_orthonormality_err": ortho_err,
        },
    }


def construct_erasure_recovery_kraus(
    encoder: np.ndarray, n_qubits: int, keep_sc: Sequence[int]
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """Construct state-independent Stinespring/polar erasure recovery Kraus ops.

    Given isometry V: C^{d_L} -> H_{S^c} tensor H_S, decomposes rho_S = Tr_{S^c}(V I V^dag / d_L)
    and builds W_a |j> = p_a^{-1/2} (I_{S^c} tensor <e_a|_S) V |j>.
    Recovery channel R(rho_{S^c}) = sum_a W_a^dag rho_{S^c} W_a (+ completion on orthogonal complement).
    """
    d_l = encoder.shape[1]
    sc = list(keep_sc)
    erased_s = [q for q in range(n_qubits) if q not in sc]
    dim_sc = 1 << len(sc)
    dim_s = 1 << len(erased_s)

    # Reshape V columns to (dim_sc, dim_s) in order (keep_sc, erased_s).
    v_mats: List[np.ndarray] = []
    rho_s = np.zeros((dim_s, dim_s), dtype=np.complex128)
    for j in range(d_l):
        t = encoder[:, j].reshape((2,) * n_qubits)
        m = np.transpose(t, sc + erased_s).reshape(dim_sc, dim_s)
        v_mats.append(m)
        rho_s += m.conj().T @ m
    rho_s = (0.5 / d_l) * (rho_s + rho_s.conj().T)

    evals, evecs = np.linalg.eigh(rho_s)
    keep_idx = np.where(evals > 1e-12)[0]
    rank_s = int(keep_idx.size)

    w_list: List[np.ndarray] = []
    p_list: List[float] = []
    for idx in keep_idx:
        p_a = float(evals[idx].real)
        e_a = evecs[:, idx]
        w_a = np.zeros((dim_sc, d_l), dtype=np.complex128)
        inv_sqrt_p = 1.0 / math.sqrt(p_a)
        for j in range(d_l):
            w_a[:, j] = inv_sqrt_p * (v_mats[j] @ e_a.conj())
        w_list.append(w_a)
        p_list.append(p_a)

    # Verify exact mutual orthogonality W_a^dag W_b = delta_{ab} I_{d_L}.
    max_orth_err = 0.0
    for a in range(rank_s):
        for b in range(rank_s):
            target = np.eye(d_l, dtype=np.complex128) if a == b else np.zeros((d_l, d_l), dtype=np.complex128)
            err = float(np.linalg.norm(w_list[a].conj().T @ w_list[b] - target, ord="fro"))
            if err > max_orth_err:
                max_orth_err = err

    kraus = [w_a.conj().T for w_a in w_list]
    comp_sum = sum(k.conj().T @ k for k in kraus)
    comp_sum_h = 0.5 * (comp_sum + comp_sum.conj().T)
    orth_proj = np.eye(dim_sc, dtype=np.complex128) - comp_sum_h
    orth_evals, orth_evecs = np.linalg.eigh(0.5 * (orth_proj + orth_proj.conj().T))
    completion_vectors = 0
    for idx in range(dim_sc):
        if orth_evals[idx] > 1e-10:
            vec = orth_evecs[:, idx]
            k_extra = np.zeros((d_l, dim_sc), dtype=np.complex128)
            k_extra[0, :] = math.sqrt(float(orth_evals[idx].real)) * vec.conj()
            kraus.append(k_extra)
            completion_vectors += 1

    cptp_sum = sum(k.conj().T @ k for k in kraus)
    cptp_err = float(np.linalg.norm(cptp_sum - np.eye(dim_sc, dtype=np.complex128), ord="fro"))

    diag = {
        "rank_rho_s": rank_s,
        "sum_p_a": float(sum(p_list)),
        "max_w_orth_err": max_orth_err,
        "completion_kraus_count": completion_vectors,
        "cptp_completeness_err": cptp_err,
    }
    return kraus, diag


def apply_channel(kraus: Sequence[np.ndarray], rho: np.ndarray) -> np.ndarray:
    out = np.zeros((kraus[0].shape[0], kraus[0].shape[0]), dtype=np.complex128)
    for k in kraus:
        out += k @ rho @ k.conj().T
    return 0.5 * (out + out.conj().T)


def apply_petz_map_and_compare(
    encoder: np.ndarray,
    n_qubits: int,
    keep_sc: Sequence[int],
    rho_sc: np.ndarray,
    rho_rec_polar: np.ndarray,
) -> float:
    """Explicit Petz recovery map R_Petz(X) for reference sigma_L = I / d_L.

    R_Petz(X) = sigma_L^{1/2} V^dag ((N(sigma_L)^{-1/2} X N(sigma_L)^{-1/2}) tensor I_S) V sigma_L^{1/2}.
    Returns Frobenius norm difference against rho_rec_polar.
    """
    d_l = encoder.shape[1]
    sc = list(keep_sc)
    erased_s = [q for q in range(n_qubits) if q not in sc]
    dim_sc = 1 << len(sc)
    dim_s = 1 << len(erased_s)

    # Permute encoder rows into (sc, erased_s) order.
    v_perm = np.zeros((dim_sc * dim_s, d_l), dtype=np.complex128)
    for j in range(d_l):
        t = encoder[:, j].reshape((2,) * n_qubits)
        v_perm[:, j] = np.transpose(t, sc + erased_s).reshape(dim_sc * dim_s)

    n_sigma = np.zeros((dim_sc, dim_sc), dtype=np.complex128)
    for j in range(d_l):
        m = v_perm[:, j].reshape(dim_sc, dim_s)
        n_sigma += m @ m.conj().T
    n_sigma = (0.5 / d_l) * (n_sigma + n_sigma.conj().T)

    ev, evec = np.linalg.eigh(n_sigma)
    inv_sqrt_ev = np.where(ev > 1e-12, 1.0 / np.sqrt(np.clip(ev, 1e-15, None)), 0.0)
    n_sigma_pinv_sqrt = (evec * inv_sqrt_ev[np.newaxis, :]) @ evec.conj().T

    sandwiched = n_sigma_pinv_sqrt @ rho_sc @ n_sigma_pinv_sqrt
    full_op = np.kron(sandwiched, np.eye(dim_s, dtype=np.complex128))
    rho_petz = (1.0 / d_l) * (v_perm.conj().T @ full_op @ v_perm)
    rho_petz = 0.5 * (rho_petz + rho_petz.conj().T)
    return float(np.linalg.norm(rho_petz - rho_rec_polar, ord="fro"))


def evaluate_stabilizer_code_c1(
    name: str,
    encoder: np.ndarray,
    n_qubits: int,
    d_code: int,
    probe_logical_states: Dict[str, np.ndarray],
    seed_recovery: int,
) -> Dict[str, object]:
    d_l = encoder.shape[1]
    k_eff = int(round(math.log2(d_l)))
    assert (1 << k_eff) == d_l

    # Build maximally entangled reference-code state |Psi_RC>.
    psi_rc = np.zeros((d_l, 1 << n_qubits), dtype=np.complex128)
    for j in range(d_l):
        psi_rc[j, :] = encoder[:, j] / math.sqrt(d_l)
    psi_rc_vec = psi_rc.reshape(-1)
    # Reference uses ceil/exact k_eff qubits; handle general d_l = 2^{k_eff}.
    total_qubits = k_eff + n_qubits
    ref_qubits = list(range(k_eff))

    rho_r = partial_trace_pure(psi_rc_vec, total_qubits, ref_qubits)
    s_r = von_neumann_entropy_bits(rho_r)

    # Precompute encoded probe states.
    encoded_probes = {lbl: encoder @ vec for lbl, vec in probe_logical_states.items()}
    probe_labels = list(encoded_probes.keys())

    sub_distance_records: List[Dict[str, object]] = []
    max_td_all = 0.0
    max_mi_all = 0.0
    df_emb_01_by_size: Dict[str, List[float]] = {}
    rho_df_emb_02_by_size: Dict[str, List[float]] = {}

    for m in range(1, d_code):
        df_emb_01_by_size[str(m)] = []
        rho_df_emb_02_by_size[str(m)] = []
        for subset in itertools.combinations(range(n_qubits), m):
            phys_idx = [k_eff + q for q in subset]
            rhos = {
                lbl: partial_trace_pure(encoded_probes[lbl], n_qubits, subset)
                for lbl in probe_labels
            }
            max_td = 0.0
            worst_pair = ""
            for i in range(len(probe_labels)):
                for j in range(i + 1, len(probe_labels)):
                    la, lb = probe_labels[i], probe_labels[j]
                    td = trace_distance(rhos[la], rhos[lb])
                    if td >= max_td:
                        max_td = td
                        worst_pair = f"{la},{lb}"
            rho_s = partial_trace_pure(psi_rc_vec, total_qubits, phys_idx)
            rho_rs = partial_trace_pure(psi_rc_vec, total_qubits, ref_qubits + phys_idx)
            s_s = von_neumann_entropy_bits(rho_s)
            s_rs = von_neumann_entropy_bits(rho_rs)
            mi = s_r + s_s - s_rs

            df1 = df_emb_01_from_rho(rho_s)
            df2_rho = rho_pr_ratio_complex_vs_real(rho_s)["df_emb_02_ratio"]
            df_emb_01_by_size[str(m)].append(df1)
            rho_df_emb_02_by_size[str(m)].append(df2_rho)

            if max_td > max_td_all:
                max_td_all = max_td
            if mi > max_mi_all:
                max_mi_all = mi

            sub_distance_records.append(
                {
                    "subset": list(subset),
                    "size": m,
                    "max_pairwise_trace_distance": max_td,
                    "worst_pair": worst_pair,
                    "s_r_bits": s_r,
                    "s_s_bits": s_s,
                    "s_rs_bits": s_rs,
                    "mutual_info_bits": mi,
                    "df_emb_01_rho_s": df1,
                    "df_emb_02_rho_s_vs_real": df2_rho,
                }
            )

    # Complementary explicate recovery on ALL |S^c| = n - (d - 1) subsets.
    sc_size = n_qubits - (d_code - 1)
    rng = np.random.default_rng(seed_recovery)
    haar_logical = [haar_random_state(d_l, rng) for _ in range(N_HAAR_LOGICAL_STATES)]

    recovery_records: List[Dict[str, object]] = []
    min_fid_all = 1.0
    max_petz_diff_all = 0.0
    max_cptp_err_all = 0.0
    max_w_orth_err_all = 0.0
    max_cond_err_all = 0.0
    df_emb_01_sc_vals: List[float] = []

    for sc in itertools.combinations(range(n_qubits), sc_size):
        kraus, diag = construct_erasure_recovery_kraus(encoder, n_qubits, sc)
        max_cptp_err_all = max(max_cptp_err_all, diag["cptp_completeness_err"])
        max_w_orth_err_all = max(max_w_orth_err_all, diag["max_w_orth_err"])

        # Conditional entropy S(R|S^c) = S(RS^c) - S(S^c) = -k_eff bits for exact recovery.
        sc_phys = [k_eff + q for q in sc]
        rho_sc = partial_trace_pure(psi_rc_vec, total_qubits, sc_phys)
        rho_rsc = partial_trace_pure(psi_rc_vec, total_qubits, ref_qubits + sc_phys)
        s_sc = von_neumann_entropy_bits(rho_sc)
        s_rsc = von_neumann_entropy_bits(rho_rsc)
        s_r_given_sc = s_rsc - s_sc
        mi_r_sc = s_r + s_sc - s_rsc
        max_cond_err_all = max(max_cond_err_all, abs(s_r_given_sc - (-float(k_eff))))
        df_emb_01_sc_vals.append(df_emb_01_from_rho(rho_sc))

        # Test Haar-random logical states using the exact same state-independent decoder.
        fids: List[float] = []
        petz_diffs: List[float] = []
        for idx, psi_l in enumerate(haar_logical):
            psi_phys = encoder @ psi_l
            rho_state_sc = partial_trace_pure(psi_phys, n_qubits, sc)
            rho_rec = apply_channel(kraus, rho_state_sc)
            fid = float(np.real(np.vdot(psi_l, rho_rec @ psi_l)))
            fids.append(fid)
            if idx == 0:
                pdiff = apply_petz_map_and_compare(encoder, n_qubits, sc, rho_state_sc, rho_rec)
                petz_diffs.append(pdiff)

        # Also evaluate entanglement/process fidelity on |Psi_RC>.
        # Apply (I_R tensor K_a) on rho_{RS^c}.
        kraus_rc = [np.kron(np.eye(d_l, dtype=np.complex128), k) for k in kraus]
        rho_rc_rec = apply_channel(kraus_rc, rho_rsc)
        bell_ref = np.eye(d_l, dtype=np.complex128).reshape(-1) / math.sqrt(d_l)
        ent_fid = float(np.real(np.vdot(bell_ref, rho_rc_rec @ bell_ref)))

        min_fid = float(min(fids))
        max_fid = float(max(fids))
        mean_fid = float(np.mean(fids))
        max_pdiff = float(max(petz_diffs))
        min_fid_all = min(min_fid_all, min_fid, ent_fid)
        max_petz_diff_all = max(max_petz_diff_all, max_pdiff)

        recovery_records.append(
            {
                "subset_sc": list(sc),
                "size_sc": sc_size,
                "n_haar_states": N_HAAR_LOGICAL_STATES,
                "min_fidelity": min_fid,
                "mean_fidelity": mean_fid,
                "max_fidelity": max_fid,
                "entanglement_fidelity": ent_fid,
                "s_sc_bits": s_sc,
                "s_rsc_bits": s_rsc,
                "s_r_given_sc_bits": s_r_given_sc,
                "mutual_info_r_sc_bits": mi_r_sc,
                "petz_vs_polar_max_fro_diff": max_pdiff,
                "decoder_diag": diag,
            }
        )

    # DF-EMB-02 on encoded logical probe ensemble and encoded Haar ensemble.
    probe_cols = np.column_stack([encoded_probes[lbl] for lbl in probe_labels])
    haar_cols = np.column_stack([encoder @ v for v in haar_logical])
    df_emb_02_probes = gram_pr_ratio_complex_vs_real(probe_cols)
    df_emb_02_haar = gram_pr_ratio_complex_vs_real(haar_cols)

    return {
        "name": name,
        "n_qubits": n_qubits,
        "k_eff": k_eff,
        "d_code": d_code,
        "df_qec_01": (d_code - 1) // 2,
        "s_r_bits": s_r,
        "n_sub_distance_subsets": len(sub_distance_records),
        "max_trace_distance_below_d": max_td_all,
        "max_mutual_info_below_d_bits": max_mi_all,
        "n_recovery_subsets": len(recovery_records),
        "recovery_subset_size": sc_size,
        "n_haar_logical_states": N_HAAR_LOGICAL_STATES,
        "min_recovery_fidelity": min_fid_all,
        "max_petz_vs_polar_fro_diff": max_petz_diff_all,
        "max_cptp_completeness_err": max_cptp_err_all,
        "max_w_orth_err": max_w_orth_err_all,
        "max_abs_cond_entropy_err_bits": max_cond_err_all,
        "df_emb_01_summary": {
            f"size_{m}_mean": float(np.mean(vals)) for m, vals in df_emb_01_by_size.items()
        }
        | {"sc_mean": float(np.mean(df_emb_01_sc_vals))},
        "df_emb_02_summary": {
            "encoded_probe_ensemble_gram_cpx_over_real": df_emb_02_probes,
            "encoded_haar_ensemble_gram_cpx_over_real": df_emb_02_haar,
            "rho_s_vs_real_by_size": {
                f"size_{m}_mean": float(np.mean(vals)) for m, vals in rho_df_emb_02_by_size.items()
            },
        },
        "sub_distance_subsets": sub_distance_records,
        "recovery_subsets": recovery_records,
    }


def evaluate_unencoded_product_control(n_qubits: int) -> Dict[str, object]:
    """Unencoded product-state control |psi> tensor |0>^{n-1} measured on S_0 = {0}."""
    ket0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0], dtype=np.complex128)
    ketp = (ket0 + ket1) / math.sqrt(2.0)
    keti = (ket0 + 1.0j * ket1) / math.sqrt(2.0)
    anc = np.zeros(1 << (n_qubits - 1), dtype=np.complex128)
    anc[0] = 1.0

    probes = {
        "0": np.kron(ket0, anc),
        "1": np.kron(ket1, anc),
        "+": np.kron(ketp, anc),
        "+i": np.kron(keti, anc),
    }
    labels = list(probes.keys())
    rhos = {lbl: partial_trace_pure(probes[lbl], n_qubits, [0]) for lbl in labels}
    max_td = 0.0
    worst_pair = ""
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            td = trace_distance(rhos[labels[i]], rhos[labels[j]])
            if td >= max_td:
                max_td = td
                worst_pair = f"{labels[i]},{labels[j]}"

    psi_rc = (np.kron(ket0, probes["0"]) + np.kron(ket1, probes["1"])) / math.sqrt(2.0)
    rho_r = partial_trace_pure(psi_rc, 1 + n_qubits, [0])
    rho_s0 = partial_trace_pure(psi_rc, 1 + n_qubits, [1])
    rho_rs0 = partial_trace_pure(psi_rc, 1 + n_qubits, [0, 1])
    s_r = von_neumann_entropy_bits(rho_r)
    s_s0 = von_neumann_entropy_bits(rho_s0)
    s_rs0 = von_neumann_entropy_bits(rho_rs0)
    mi = s_r + s_s0 - s_rs0

    return {
        "n_qubits": n_qubits,
        "subset": [0],
        "max_pairwise_trace_distance": max_td,
        "worst_pair": worst_pair,
        "s_r_bits": s_r,
        "s_s0_bits": s_s0,
        "s_rs0_bits": s_rs0,
        "mutual_info_bits": mi,
    }


def evaluate_haar_c2(
    n_qubits: int, seed_iso: int, seed_subsets: int
) -> Dict[str, object]:
    """Mezzadri Haar-random isometric encoders V: C^2 -> (C^2)^{otimes n}."""
    rng_iso = np.random.default_rng(seed_iso)
    rng_sub = np.random.default_rng(seed_subsets)
    dim_out = 1 << n_qubits
    total_qubits = 1 + n_qubits

    m_low = (n_qubits - 2) // 2
    m_high = (n_qubits + 2 + 1) // 2  # ceil((n+2)/2)

    contig_mi: Dict[int, List[float]] = {m: [] for m in range(1, n_qubits)}
    contig_mi_sc: Dict[int, List[float]] = {m: [] for m in range(1, n_qubits)}
    contig_cons_err: List[float] = []
    contig_s_r_given_sc: Dict[int, List[float]] = {m: [] for m in range(1, n_qubits)}

    rand_mi: Dict[int, List[float]] = {m: [] for m in range(1, n_qubits)}
    rand_cons_err: List[float] = []

    max_iso_err = 0.0
    max_eig_vs_svd_err = 0.0
    df_emb_01_contig: Dict[int, List[float]] = {m: [] for m in range(1, n_qubits)}

    for seed_idx in range(N_HAAR_ISOMETRIES):
        v = mezzadri_haar_isometry(dim_out, 2, rng_iso)
        iso_err = float(np.linalg.norm(v.conj().T @ v - np.eye(2, dtype=np.complex128), ord="fro"))
        max_iso_err = max(max_iso_err, iso_err)

        psi_rc = np.zeros((2, dim_out), dtype=np.complex128)
        psi_rc[0, :] = v[:, 0] / math.sqrt(2.0)
        psi_rc[1, :] = v[:, 1] / math.sqrt(2.0)
        psi_rc_vec = psi_rc.reshape(-1)

        s_r = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, [0])

        for m in range(1, n_qubits):
            s_contig = list(range(m))
            sc_contig = list(range(m, n_qubits))
            s_phys = [1 + q for q in s_contig]
            sc_phys = [1 + q for q in sc_contig]

            s_s = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, s_phys)
            s_rs = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, [0] + s_phys)
            s_sc = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, sc_phys)
            s_rsc = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, [0] + sc_phys)

            mi_s = s_r + s_s - s_rs
            mi_sc = s_r + s_sc - s_rsc
            contig_mi[m].append(mi_s)
            contig_mi_sc[m].append(mi_sc)
            contig_cons_err.append(abs(mi_s + mi_sc - 2.0))
            contig_s_r_given_sc[m].append(s_rsc - s_sc)

            # Cross-check seed 0 SVD entropy against explicit partial_trace + eigvalsh.
            if seed_idx == 0 and m in (1, m_low, n_qubits // 2, m_high):
                rho_s = partial_trace_pure(psi_rc_vec, total_qubits, s_phys)
                s_s_eig = von_neumann_entropy_bits(rho_s)
                max_eig_vs_svd_err = max(max_eig_vs_svd_err, abs(s_s - s_s_eig))
                df_emb_01_contig[m].append(df_emb_01_from_rho(rho_s))
            else:
                # Also compute DF-EMB-01 directly from SVD probabilities for speed.
                t = psi_rc_vec.reshape((2,) * total_qubits)
                comp_all = [0] + sc_phys
                mat = np.transpose(t, s_phys + comp_all).reshape(1 << m, 1 << len(comp_all))
                sv = np.linalg.svd(mat, compute_uv=False)
                ev = sv * sv
                df_emb_01_contig[m].append(participation_ratio(ev))

            # Sampled random subsets of size m.
            for _ in range(N_RANDOM_SUBSETS_PER_M):
                s_rand = sorted(int(x) for x in rng_sub.choice(n_qubits, size=m, replace=False))
                sc_rand = [q for q in range(n_qubits) if q not in s_rand]
                sr_phys = [1 + q for q in s_rand]
                scr_phys = [1 + q for q in sc_rand]
                sr_s = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, sr_phys)
                sr_rs = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, [0] + sr_phys)
                sr_sc = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, scr_phys)
                sr_rsc = von_neumann_entropy_pure_bipartition_svd(psi_rc_vec, total_qubits, [0] + scr_phys)
                rmi_s = s_r + sr_s - sr_rs
                rmi_sc = s_r + sr_sc - sr_rsc
                rand_mi[m].append(rmi_s)
                rand_cons_err.append(abs(rmi_s + rmi_sc - 2.0))

    by_size_contig = {}
    by_size_random = {}
    for m in range(1, n_qubits):
        vals = np.array(contig_mi[m], dtype=np.float64)
        vals_sc = np.array(contig_mi_sc[m], dtype=np.float64)
        rvals = np.array(rand_mi[m], dtype=np.float64)
        by_size_contig[str(m)] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "mean_complement": float(vals_sc.mean()),
            "mean_s_r_given_sc_bits": float(np.mean(contig_s_r_given_sc[m])),
            "mean_df_emb_01_rho_s": float(np.mean(df_emb_01_contig[m])),
        }
        by_size_random[str(m)] = {
            "n_samples": int(rvals.size),
            "mean": float(rvals.mean()),
            "std": float(rvals.std(ddof=1)),
            "min": float(rvals.min()),
            "max": float(rvals.max()),
        }

    # Classical GHZ-dephased control AND coherent GHZ control.
    dim_all = 1 << (1 + n_qubits)
    idx_0 = 0
    idx_1 = dim_all - 1
    rho_r_cl = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
    s_r_cl = von_neumann_entropy_bits(rho_r_cl)

    # Coherent GHZ statevector (|0>|0...0> + |1>|1...1>)/sqrt(2).
    psi_ghz = np.zeros(dim_all, dtype=np.complex128)
    psi_ghz[idx_0] = 1.0 / math.sqrt(2.0)
    psi_ghz[idx_1] = 1.0 / math.sqrt(2.0)

    ghz_dephased_mi_per_qubit: List[float] = []
    ghz_coherent_mi_per_qubit: List[float] = []
    for q in range(n_qubits):
        # For dephased rho_cl = 0.5 |0...0><0...0| + 0.5 |1...1><1...1|:
        # Marginal on any single physical qubit q is diag(0.5, 0.5).
        rho_sq_deph = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
        # Joint marginal on (R, q) is diag(0.5, 0, 0, 0.5).
        rho_rsq_deph = np.diag([0.5, 0.0, 0.0, 0.5]).astype(np.complex128)
        # Verify by explicit construction from rank-2 mixture of |0...0> and |1...1>.
        e0 = np.zeros(dim_all, dtype=np.complex128)
        e0[idx_0] = 1.0
        e1 = np.zeros(dim_all, dtype=np.complex128)
        e1[idx_1] = 1.0
        rho_sq_check = 0.5 * partial_trace_pure(e0, total_qubits, [1 + q]) + 0.5 * partial_trace_pure(e1, total_qubits, [1 + q])
        rho_rsq_check = 0.5 * partial_trace_pure(e0, total_qubits, [0, 1 + q]) + 0.5 * partial_trace_pure(e1, total_qubits, [0, 1 + q])
        assert np.allclose(rho_sq_check, rho_sq_deph, atol=1e-15)
        assert np.allclose(rho_rsq_check, rho_rsq_deph, atol=1e-15)
        mi_deph = s_r_cl + von_neumann_entropy_bits(rho_sq_check) - von_neumann_entropy_bits(rho_rsq_check)
        ghz_dephased_mi_per_qubit.append(mi_deph)

        rho_sq_coh = partial_trace_pure(psi_ghz, total_qubits, [1 + q])
        rho_rsq_coh = partial_trace_pure(psi_ghz, total_qubits, [0, 1 + q])
        mi_coh = s_r_cl + von_neumann_entropy_bits(rho_sq_coh) - von_neumann_entropy_bits(rho_rsq_coh)
        ghz_coherent_mi_per_qubit.append(mi_coh)

    # Check falsifier summary for this n.
    low_contig_means = [by_size_contig[str(m)]["mean"] for m in range(1, m_low + 1)]
    high_contig_means = [by_size_contig[str(m)]["mean"] for m in range(m_high, n_qubits)]
    low_rand_means = [by_size_random[str(m)]["mean"] for m in range(1, m_low + 1)]
    high_rand_means = [by_size_random[str(m)]["mean"] for m in range(m_high, n_qubits)]

    max_low_contig = float(max(low_contig_means))
    min_high_contig = float(min(high_contig_means))
    max_low_rand = float(max(low_rand_means))
    min_high_rand = float(min(high_rand_means))
    jump_contig = float(min_high_contig - max_low_contig)
    jump_rand = float(min_high_rand - max_low_rand)

    return {
        "n_qubits": n_qubits,
        "hilbert_dim": dim_out,
        "n_seeds": N_HAAR_ISOMETRIES,
        "seed_isometries": seed_iso,
        "seed_random_subsets": seed_subsets,
        "m_low_threshold": m_low,
        "m_high_threshold": m_high,
        "max_isometry_err_fro": max_iso_err,
        "max_eig_vs_svd_entropy_err_bits": max_eig_vs_svd_err,
        "max_conservation_err_contig_bits": float(max(contig_cons_err)),
        "max_conservation_err_random_bits": float(max(rand_cons_err)),
        "max_conservation_err_all_bits": float(max(max(contig_cons_err), max(rand_cons_err))),
        "max_low_mean_contig_bits": max_low_contig,
        "min_high_mean_contig_bits": min_high_contig,
        "jump_contig_bits": jump_contig,
        "max_low_mean_random_bits": max_low_rand,
        "min_high_mean_random_bits": min_high_rand,
        "jump_random_bits": jump_rand,
        "contig_by_size": by_size_contig,
        "random_by_size": by_size_random,
        "classical_ghz_dephased_control": {
            "mi_per_single_qubit_bits": ghz_dephased_mi_per_qubit,
            "min_single_qubit_mi_bits": float(min(ghz_dephased_mi_per_qubit)),
        },
        "coherent_ghz_control": {
            "mi_per_single_qubit_bits": ghz_coherent_mi_per_qubit,
            "min_single_qubit_mi_bits": float(min(ghz_coherent_mi_per_qubit)),
        },
        "c2_n_pass_contig": bool(
            max_low_contig <= 0.05
            and min_high_contig >= 1.95
            and jump_contig >= 1.90
            and max(contig_cons_err) <= 1e-12
            and min(ghz_dephased_mi_per_qubit) >= 0.99
        ),
        "c2_n_pass_random": bool(
            max_low_rand <= 0.05
            and min_high_rand >= 1.95
            and jump_rand >= 1.90
            and max(rand_cons_err) <= 1e-12
            and min(ghz_dephased_mi_per_qubit) >= 0.99
        ),
    }


def main() -> int:
    t0 = time.perf_counter()
    qdir = Path(__file__).resolve().parents[1]
    out_dir = qdir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Construct stabilizer codes.
    code513 = build_513_code()
    code422 = build_422_code()

    ket_0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket_1 = np.array([0.0, 1.0], dtype=np.complex128)
    ket_p = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    ket_i = np.array([1.0, 1.0j], dtype=np.complex128) / math.sqrt(2.0)

    b513 = code513["basis"]
    probes_513 = {
        "0_L": ket_0,
        "1_L": ket_1,
        "+_L": ket_p,
        "+i_L": ket_i,
    }
    res_513 = evaluate_stabilizer_code_c1(
        "[[5,1,3]]", b513, 5, 3, probes_513, SEED_C1_RECOVERY_513
    )

    b422 = code422["basis"]  # |00>, |01>, |10>, |11>
    # Full 2-logical-qubit checks.
    probes_422_k2 = {
        "00_L": np.kron(ket_0, ket_0),
        "01_L": np.kron(ket_0, ket_1),
        "10_L": np.kron(ket_1, ket_0),
        "11_L": np.kron(ket_1, ket_1),
        "+0_L": np.kron(ket_p, ket_0),
        "+i0_L": np.kron(ket_i, ket_0),
        "0+_L": np.kron(ket_0, ket_p),
        "0+i_L": np.kron(ket_0, ket_i),
        "++_L": np.kron(ket_p, ket_p),
        "+i+i_L": np.kron(ket_i, ket_i),
        "bell_L": (np.kron(ket_0, ket_0) + np.kron(ket_1, ket_1)) / math.sqrt(2.0),
    }
    res_422_k2 = evaluate_stabilizer_code_c1(
        "[[4,2,2]]_k2_full", b422, 4, 2, probes_422_k2, SEED_C1_RECOVERY_422_K2
    )

    # Single-logical-qubit subspace inside [[4,2,2]]: span{|00_L>, |10_L>} (logical qubit 2 fixed to |0_L>).
    b422_k1 = np.column_stack([b422[:, 0], b422[:, 2]])
    probes_422_k1 = {
        "0_L": ket_0,
        "1_L": ket_1,
        "+_L": ket_p,
        "+i_L": ket_i,
    }
    res_422_k1 = evaluate_stabilizer_code_c1(
        "[[4,2,2]]_k1_subspace", b422_k1, 4, 2, probes_422_k1, SEED_C1_RECOVERY_422_K1
    )

    # Unencoded product-state controls for both n=5 and n=4.
    ctrl_unenc_5 = evaluate_unencoded_product_control(5)
    ctrl_unenc_4 = evaluate_unencoded_product_control(4)

    # C1 pass/fail evaluation strictly against P-008 falsifier.
    c1_checks = {
        "513_x_logical_err_le_1e14": code513["algebra_checks"]["x_logical_0_to_1_err"] <= 1e-14,
        "513_max_td_le_1e12": res_513["max_trace_distance_below_d"] <= 1e-12,
        "513_max_mi_le_1e12": res_513["max_mutual_info_below_d_bits"] <= 1e-12,
        "513_min_rec_fid_ge_1_minus_1e12": res_513["min_recovery_fidelity"] >= 1.0 - 1e-12,
        "422_k2_max_td_le_1e12": res_422_k2["max_trace_distance_below_d"] <= 1e-12,
        "422_k2_max_mi_le_1e12": res_422_k2["max_mutual_info_below_d_bits"] <= 1e-12,
        "422_k2_min_rec_fid_ge_1_minus_1e12": res_422_k2["min_recovery_fidelity"] >= 1.0 - 1e-12,
        "422_k1_max_td_le_1e12": res_422_k1["max_trace_distance_below_d"] <= 1e-12,
        "422_k1_max_mi_le_1e12": res_422_k1["max_mutual_info_below_d_bits"] <= 1e-12,
        "422_k1_min_rec_fid_ge_1_minus_1e12": res_422_k1["min_recovery_fidelity"] >= 1.0 - 1e-12,
        "unenc5_td_ge_099": ctrl_unenc_5["max_pairwise_trace_distance"] >= 0.99,
        "unenc5_mi_ge_099": ctrl_unenc_5["mutual_info_bits"] >= 0.99,
        "unenc4_td_ge_099": ctrl_unenc_4["max_pairwise_trace_distance"] >= 0.99,
        "unenc4_mi_ge_099": ctrl_unenc_4["mutual_info_bits"] >= 0.99,
    }
    c1_pass = all(c1_checks.values())

    # 2. C2 Haar-random isometric encoders at n=6 and n=8.
    c2_n6 = evaluate_haar_c2(6, SEED_C2_N6, SEED_C2_SUBSETS_N6)
    c2_n8 = evaluate_haar_c2(8, SEED_C2_N8, SEED_C2_SUBSETS_N8)

    # Also record DF-EMB-02 on a 20-vector Haar-random unencoded state ensemble in C^64 and C^256 for completeness.
    rng_df = np.random.default_rng(SEED_DF_EMB02)
    haar64 = np.column_stack([haar_random_state(64, rng_df) for _ in range(20)])
    haar256 = np.column_stack([haar_random_state(256, rng_df) for _ in range(20)])
    df_emb_02_ref = {
        "haar_20_states_c64": gram_pr_ratio_complex_vs_real(haar64),
        "haar_20_states_c256": gram_pr_ratio_complex_vs_real(haar256),
    }

    c2_checks = {
        "n6_low_contig_le_005": c2_n6["max_low_mean_contig_bits"] <= 0.05,
        "n6_high_contig_ge_195": c2_n6["min_high_mean_contig_bits"] >= 1.95,
        "n6_jump_contig_ge_190": c2_n6["jump_contig_bits"] >= 1.90,
        "n6_cons_contig_le_1e12": c2_n6["max_conservation_err_contig_bits"] <= 1e-12,
        "n6_low_rand_le_005": c2_n6["max_low_mean_random_bits"] <= 0.05,
        "n6_high_rand_ge_195": c2_n6["min_high_mean_random_bits"] >= 1.95,
        "n6_jump_rand_ge_190": c2_n6["jump_random_bits"] >= 1.90,
        "n6_cons_rand_le_1e12": c2_n6["max_conservation_err_random_bits"] <= 1e-12,
        "n6_ghz_deph_ge_099": c2_n6["classical_ghz_dephased_control"]["min_single_qubit_mi_bits"] >= 0.99,
        "n8_low_contig_le_005": c2_n8["max_low_mean_contig_bits"] <= 0.05,
        "n8_high_contig_ge_195": c2_n8["min_high_mean_contig_bits"] >= 1.95,
        "n8_jump_contig_ge_190": c2_n8["jump_contig_bits"] >= 1.90,
        "n8_cons_contig_le_1e12": c2_n8["max_conservation_err_contig_bits"] <= 1e-12,
        "n8_low_rand_le_005": c2_n8["max_low_mean_random_bits"] <= 0.05,
        "n8_high_rand_ge_195": c2_n8["min_high_mean_random_bits"] >= 1.95,
        "n8_jump_rand_ge_190": c2_n8["jump_random_bits"] >= 1.90,
        "n8_cons_rand_le_1e12": c2_n8["max_conservation_err_random_bits"] <= 1e-12,
        "n8_ghz_deph_ge_099": c2_n8["classical_ghz_dephased_control"]["min_single_qubit_mi_bits"] >= 0.99,
    }
    c2_pass = all(c2_checks.values())

    elapsed = time.perf_counter() - t0
    results = {
        "question": "Q36",
        "slug": "q36_bohm",
        "date": "2026-12-26",
        "prediction_id": "P-008",
        "dtype": "complex128",
        "seeds": {
            "c1_recovery_513": SEED_C1_RECOVERY_513,
            "c1_recovery_422_k1": SEED_C1_RECOVERY_422_K1,
            "c1_recovery_422_k2": SEED_C1_RECOVERY_422_K2,
            "c2_n6_isometries": SEED_C2_N6,
            "c2_n8_isometries": SEED_C2_N8,
            "c2_n6_random_subsets": SEED_C2_SUBSETS_N6,
            "c2_n8_random_subsets": SEED_C2_SUBSETS_N8,
            "df_emb_02_reference": SEED_DF_EMB02,
        },
        "runtime_seconds": float(elapsed),
        "c1": {
            "code_513_algebra": code513["algebra_checks"],
            "code_422_algebra": code422["algebra_checks"],
            "code_513": res_513,
            "code_422_k2_full": res_422_k2,
            "code_422_k1_subspace": res_422_k1,
            "unencoded_control_n5": ctrl_unenc_5,
            "unencoded_control_n4": ctrl_unenc_4,
            "checks": c1_checks,
            "passed": c1_pass,
        },
        "c2": {
            "n6": c2_n6,
            "n8": c2_n8,
            "df_emb_02_reference": df_emb_02_ref,
            "checks": c2_checks,
            "passed": c2_pass,
        },
        "overall": {
            "c1_status": "VERIFIED" if c1_pass else "FALSIFIED",
            "c2_status": "VERIFIED" if c2_pass else "FALSIFIED",
            "overall_status": "VERIFIED" if (c1_pass and c2_pass) else "FALSIFIED",
        },
    }

    out_path = out_dir / "q36_metrics.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="ascii")

    # Concise stdout report with exact key numbers.
    print(f"=== Q36 (q36_bohm) Exact Quantum Linear Algebra Run ===")
    print(f"runtime_seconds={elapsed:.4f}")
    print(f"--- C1: Stabilizer Codes ---")
    print(
        f"[[5,1,3]] algebra: p_code_tr={code513['algebra_checks']['p_code_trace']:.12f} "
        f"max_stab_eig_err={code513['algebra_checks']['max_stab_eig_err']:.3e} "
        f"x_logical_0_to_1_err={code513['algebra_checks']['x_logical_0_to_1_err']:.3e} "
        f"ortho_err={code513['algebra_checks']['basis_orthonormality_err']:.3e}"
    )
    print(
        f"[[5,1,3]] (DF-QEC-01={res_513['df_qec_01']}): "
        f"n_sub={res_513['n_sub_distance_subsets']} "
        f"max_td={res_513['max_trace_distance_below_d']:.3e} "
        f"max_mi={res_513['max_mutual_info_below_d_bits']:.3e} "
        f"n_sc={res_513['n_recovery_subsets']} "
        f"min_fid={res_513['min_recovery_fidelity']:.15f} "
        f"max_petz_diff={res_513['max_petz_vs_polar_fro_diff']:.3e} "
        f"max_cptp_err={res_513['max_cptp_completeness_err']:.3e}"
    )
    print(
        f"[[4,2,2]] algebra: p_code_tr={code422['algebra_checks']['p_code_trace']:.12f} "
        f"max_stab_eig_err={code422['algebra_checks']['max_stab_eig_err']:.3e} "
        f"z_err={code422['algebra_checks']['z_logical_eig_err']:.3e} "
        f"x_err={code422['algebra_checks']['x_logical_flip_err']:.3e} "
        f"ortho_err={code422['algebra_checks']['basis_orthonormality_err']:.3e}"
    )
    print(
        f"[[4,2,2]] k=2 full (DF-QEC-01={res_422_k2['df_qec_01']}): "
        f"n_sub={res_422_k2['n_sub_distance_subsets']} "
        f"max_td={res_422_k2['max_trace_distance_below_d']:.3e} "
        f"max_mi={res_422_k2['max_mutual_info_below_d_bits']:.3e} "
        f"n_sc={res_422_k2['n_recovery_subsets']} "
        f"min_fid={res_422_k2['min_recovery_fidelity']:.15f} "
        f"max_petz_diff={res_422_k2['max_petz_vs_polar_fro_diff']:.3e} "
        f"max_cptp_err={res_422_k2['max_cptp_completeness_err']:.3e}"
    )
    print(
        f"[[4,2,2]] k=1 sub (DF-QEC-01={res_422_k1['df_qec_01']}): "
        f"n_sub={res_422_k1['n_sub_distance_subsets']} "
        f"max_td={res_422_k1['max_trace_distance_below_d']:.3e} "
        f"max_mi={res_422_k1['max_mutual_info_below_d_bits']:.3e} "
        f"n_sc={res_422_k1['n_recovery_subsets']} "
        f"min_fid={res_422_k1['min_recovery_fidelity']:.15f} "
        f"max_petz_diff={res_422_k1['max_petz_vs_polar_fro_diff']:.3e} "
        f"max_cptp_err={res_422_k1['max_cptp_completeness_err']:.3e}"
    )
    print(
        f"Unencoded control n=5: td={ctrl_unenc_5['max_pairwise_trace_distance']:.12f} "
        f"mi={ctrl_unenc_5['mutual_info_bits']:.12f}"
    )
    print(
        f"Unencoded control n=4: td={ctrl_unenc_4['max_pairwise_trace_distance']:.12f} "
        f"mi={ctrl_unenc_4['mutual_info_bits']:.12f}"
    )
    print(
        f"DF-EMB-01 [[5,1,3]]: s1={res_513['df_emb_01_summary']['size_1_mean']:.6f} "
        f"s2={res_513['df_emb_01_summary']['size_2_mean']:.6f} "
        f"sc={res_513['df_emb_01_summary']['sc_mean']:.6f}"
    )
    print(
        f"DF-EMB-01 [[4,2,2]] k=2: s1={res_422_k2['df_emb_01_summary']['size_1_mean']:.6f} "
        f"sc={res_422_k2['df_emb_01_summary']['sc_mean']:.6f}"
    )
    print(
        f"DF-EMB-02 [[5,1,3]] probe_gram={res_513['df_emb_02_summary']['encoded_probe_ensemble_gram_cpx_over_real']['df_emb_02_ratio']:.6f} "
        f"haar_gram={res_513['df_emb_02_summary']['encoded_haar_ensemble_gram_cpx_over_real']['df_emb_02_ratio']:.6f}"
    )
    print(
        f"DF-EMB-02 [[4,2,2]] k=2 probe_gram={res_422_k2['df_emb_02_summary']['encoded_probe_ensemble_gram_cpx_over_real']['df_emb_02_ratio']:.6f} "
        f"haar_gram={res_422_k2['df_emb_02_summary']['encoded_haar_ensemble_gram_cpx_over_real']['df_emb_02_ratio']:.6f}"
    )
    print(
        f"DF-EMB-02 haar_ref c64={df_emb_02_ref['haar_20_states_c64']['df_emb_02_ratio']:.6f} "
        f"c256={df_emb_02_ref['haar_20_states_c256']['df_emb_02_ratio']:.6f}"
    )
    print(f"C1_PASS={c1_pass} failed={[k for k, v in c1_checks.items() if not v]}")

    print(f"--- C2: Haar-Random Isometric Encoders ---")
    for label, res in [("n=6", c2_n6), ("n=8", c2_n8)]:
        print(
            f"C2 {label}: m_low={res['m_low_threshold']} m_high={res['m_high_threshold']} "
            f"iso_err={res['max_isometry_err_fro']:.3e} "
            f"svd_vs_eig_err={res['max_eig_vs_svd_entropy_err_bits']:.3e}"
        )
        for m in range(1, res["n_qubits"]):
            cb = res["contig_by_size"][str(m)]
            rb = res["random_by_size"][str(m)]
            print(
                f"  m={m}: contig_mean={cb['mean']:.6f} [{cb['min']:.6f}, {cb['max']:.6f}] "
                f"rand_mean={rb['mean']:.6f} [{rb['min']:.6f}, {rb['max']:.6f}] "
                f"S(R|Sc)={cb['mean_s_r_given_sc_bits']:.6f}"
            )
        print(
            f"  summary: max_low_contig={res['max_low_mean_contig_bits']:.6f} "
            f"min_high_contig={res['min_high_mean_contig_bits']:.6f} "
            f"jump_contig={res['jump_contig_bits']:.6f} "
            f"cons_contig={res['max_conservation_err_contig_bits']:.3e}"
        )
        print(
            f"  summary_rand: max_low_rand={res['max_low_mean_random_bits']:.6f} "
            f"min_high_rand={res['min_high_mean_random_bits']:.6f} "
            f"jump_rand={res['jump_random_bits']:.6f} "
            f"cons_rand={res['max_conservation_err_random_bits']:.3e}"
        )
        print(
            f"  controls: ghz_dephased_min={res['classical_ghz_dephased_control']['min_single_qubit_mi_bits']:.12f} "
            f"ghz_coherent_min={res['coherent_ghz_control']['min_single_qubit_mi_bits']:.12f}"
        )
    print(f"C2_PASS={c2_pass} failed={[k for k, v in c2_checks.items() if not v]}")
    print(f"OVERALL: C1={results['overall']['c1_status']} C2={results['overall']['c2_status']} OVERALL={results['overall']['overall_status']}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
