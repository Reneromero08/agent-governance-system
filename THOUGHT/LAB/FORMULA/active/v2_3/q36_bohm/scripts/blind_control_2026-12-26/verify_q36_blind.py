"""Fresh independent Stage 9 blind verification script for Q36 (q36_bohm).

Implements:
- Exact complex128 construction of [[5,1,3]] and [[4,2,2]] stabilizer codes
- Exhaustive sub-distance logical trace distance and mutual information checks
- State-independent Petz and isometric/unitary Uhlmann erasure recovery maps
- Unencoded product-state negative controls
- DF-EMB-01 and DF-EMB-02 reporting on reduced states and codewords
- Mezzadri Haar-random isometric encoders V: C^2 -> C^(2^n) at n=6, 8
- Page-curve comparison, complementary conservation, and GHZ-dephased control

Strict 7-bit ASCII. Single-thread BLAS expected via environment variables.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import platform
import time
from typing import Any

import numpy as np
import scipy

# Fixed seed derived deterministically from packet date; never tuned.
MASTER_SEED = 20261226
N_HAAR_LOGICAL_STATES = 30
N_HAAR_ENCODERS = 20

# Thresholds from packet_2026-12-26.md
TOL_STATE_CHECK = 1e-14
TOL_ZERO = 1e-12
TOL_FIDELITY_DEFICIT = 1e-12
MIN_CONTROL_LEAK = 0.99
TOL_CONSERVATION = 1e-12
TOL_PAGE = 0.04

PAULI_MATS = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def kron_pauli(pauli_str: str) -> np.ndarray:
    """Return exact tensor product matrix for a Pauli string."""
    mat = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in pauli_str:
        mat = np.kron(mat, PAULI_MATS[ch])
    return mat


def check_pauli_commutation(op_a: np.ndarray, op_b: np.ndarray) -> float:
    """Return Frobenius norm of [A, B]."""
    return float(np.linalg.norm(op_a @ op_b - op_b @ op_a, ord="fro"))


def check_pauli_anticommutation(op_a: np.ndarray, op_b: np.ndarray) -> float:
    """Return Frobenius norm of {A, B}."""
    return float(np.linalg.norm(op_a @ op_b + op_b @ op_a, ord="fro"))


def unique_joint_plus_one(ops: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Find unique normalized +1 joint eigenstate of commuting Hermitian involutions.

    Returns (state_vector, spectral_gap_below_top, max_generator_residual).
    """
    dim = ops[0].shape[0]
    ham = np.zeros((dim, dim), dtype=np.complex128)
    for op in ops:
        ham += op
    # Verify Hermiticity.
    herm_err = float(np.linalg.norm(ham - ham.conj().T, ord="fro"))
    if herm_err > 1e-13:
        raise ValueError(f"Stabilizer Hamiltonian not Hermitian: {herm_err}")
    evals, evecs = np.linalg.eigh(ham)
    target = float(len(ops))
    top_eval = float(evals[-1])
    gap = float(top_eval - evals[-2])
    if abs(top_eval - target) > 1e-11 or gap < 1.0:
        raise ValueError(
            f"Expected unique eigenvalue {target}; got top={top_eval}, next={evals[-2]}"
        )
    vec = evecs[:, -1].astype(np.complex128)
    vec = vec / np.linalg.norm(vec)
    # Canonical phase fixing: largest-magnitude component real and positive.
    idx = int(np.argmax(np.abs(vec)))
    if abs(vec[idx]) > 0.0:
        vec = vec * np.exp(-1.0j * np.angle(vec[idx]))
    max_res = max(float(np.linalg.norm(op @ vec - vec)) for op in ops)
    return vec, gap, max_res


def build_code_513() -> dict[str, Any]:
    """Construct exact [[5,1,3]] five-qubit perfect code in complex128."""
    g_strs = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    z_l_str = "ZZZZZ"
    x_l_str = "XXXXX"

    gs = [kron_pauli(s) for s in g_strs]
    z_l = kron_pauli(z_l_str)
    x_l = kron_pauli(x_l_str)

    # Check group algebra.
    max_comm_err = 0.0
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            max_comm_err = max(max_comm_err, check_pauli_commutation(gs[i], gs[j]))
        max_comm_err = max(max_comm_err, check_pauli_commutation(gs[i], z_l))
        max_comm_err = max(max_comm_err, check_pauli_commutation(gs[i], x_l))
    anticomm_err = check_pauli_anticommutation(x_l, z_l)

    ket0, gap0, res0 = unique_joint_plus_one(gs + [z_l])
    ket1_indep, gap1, res1 = unique_joint_plus_one(gs + [-z_l])

    # Define |1_L> = X_L |0_L> and cross-check against independent eigenstate.
    ket1 = x_l @ ket0
    ket1 = ket1 / np.linalg.norm(ket1)
    overlap_indep = float(abs(np.vdot(ket1_indep, ket1)))
    phase_align = np.vdot(ket1, ket1_indep)
    if abs(phase_align) > 0.0:
        ket1_indep_aligned = ket1_indep * (np.conj(phase_align) / abs(phase_align))
    else:
        ket1_indep_aligned = ket1_indep
    indep_vec_diff = float(np.linalg.norm(ket1 - ket1_indep_aligned))

    x0_err = float(np.linalg.norm(x_l @ ket0 - ket1))
    x1_err = float(np.linalg.norm(x_l @ ket1 - ket0))
    z0_err = float(np.linalg.norm(z_l @ ket0 - ket0))
    z1_err = float(np.linalg.norm(z_l @ ket1 + ket1))
    stab_errs = [
        max(float(np.linalg.norm(g @ ket0 - ket0)), float(np.linalg.norm(g @ ket1 - ket1)))
        for g in gs
    ]

    v_enc = np.column_stack([ket0, ket1])
    iso_err = float(np.linalg.norm(v_enc.conj().T @ v_enc - np.eye(2), ord="fro"))

    # Verify code projector trace = 2^(n-r) = 2.
    proj = np.eye(32, dtype=np.complex128)
    for g in gs:
        proj = proj @ (0.5 * (np.eye(32, dtype=np.complex128) + g))
    proj_trace = float(np.real(np.trace(proj)))
    proj_match_err = float(np.linalg.norm(proj - v_enc @ v_enc.conj().T, ord="fro"))

    return {
        "n": 5,
        "k": 1,
        "d": 3,
        "t_df_qec_01": (3 - 1) // 2,
        "V": v_enc,
        "basis": [ket0, ket1],
        "checks": {
            "max_comm_err": max_comm_err,
            "xl_zl_anticomm_err": anticomm_err,
            "gap_ket0": gap0,
            "gap_ket1": gap1,
            "res_ket0": res0,
            "res_ket1_indep": res1,
            "ket1_indep_overlap": overlap_indep,
            "ket1_indep_vec_diff": indep_vec_diff,
            "xl_ket0_minus_ket1_norm": x0_err,
            "xl_ket1_minus_ket0_norm": x1_err,
            "zl_ket0_minus_ket0_norm": z0_err,
            "zl_ket1_plus_ket1_norm": z1_err,
            "max_stabilizer_err": max(stab_errs),
            "isometry_err": iso_err,
            "projector_trace": proj_trace,
            "projector_match_err": proj_match_err,
        },
    }


def build_code_422() -> dict[str, Any]:
    """Construct exact [[4,2,2]] four-qubit error-detecting code in complex128."""
    g_strs = ["XXXX", "ZZZZ"]
    z_l1_str = "ZZII"
    z_l2_str = "ZIZI"
    x_l1_str = "XIXI"
    x_l2_str = "XXII"

    gs = [kron_pauli(s) for s in g_strs]
    z_l1 = kron_pauli(z_l1_str)
    z_l2 = kron_pauli(z_l2_str)
    x_l1 = kron_pauli(x_l1_str)
    x_l2 = kron_pauli(x_l2_str)

    all_comm = gs + [z_l1, z_l2, x_l1, x_l2]
    max_comm_err = 0.0
    # Check expected commuting pairs.
    for g in gs:
        for op in all_comm:
            max_comm_err = max(max_comm_err, check_pauli_commutation(g, op))
    max_comm_err = max(max_comm_err, check_pauli_commutation(z_l1, z_l2))
    max_comm_err = max(max_comm_err, check_pauli_commutation(x_l1, x_l2))
    max_comm_err = max(max_comm_err, check_pauli_commutation(z_l1, x_l2))
    max_comm_err = max(max_comm_err, check_pauli_commutation(z_l2, x_l1))
    anticomm_1 = check_pauli_anticommutation(z_l1, x_l1)
    anticomm_2 = check_pauli_anticommutation(z_l2, x_l2)

    ket00, gap00, res00 = unique_joint_plus_one(gs + [z_l1, z_l2])
    basis = []
    indep_overlaps = []
    indep_gaps = []
    max_logical_err = 0.0
    max_stab_err = 0.0

    for a in (0, 1):
        for b in (0, 1):
            vec = ket00.copy()
            if a == 1:
                vec = x_l1 @ vec
            if b == 1:
                vec = x_l2 @ vec
            vec = vec / np.linalg.norm(vec)
            basis.append(vec)

            sign1 = 1.0 if a == 0 else -1.0
            sign2 = 1.0 if b == 0 else -1.0
            vec_indep, gap_ab, _ = unique_joint_plus_one(gs + [sign1 * z_l1, sign2 * z_l2])
            indep_overlaps.append(float(abs(np.vdot(vec_indep, vec))))
            indep_gaps.append(gap_ab)

            max_logical_err = max(
                max_logical_err,
                float(np.linalg.norm(z_l1 @ vec - sign1 * vec)),
                float(np.linalg.norm(z_l2 @ vec - sign2 * vec)),
            )
            for g in gs:
                max_stab_err = max(max_stab_err, float(np.linalg.norm(g @ vec - vec)))

    # Verify X_L1 and X_L2 flip the correct logical indices.
    for a in (0, 1):
        for b in (0, 1):
            idx = 2 * a + b
            idx_x1 = 2 * (1 - a) + b
            idx_x2 = 2 * a + (1 - b)
            max_logical_err = max(
                max_logical_err,
                float(np.linalg.norm(x_l1 @ basis[idx] - basis[idx_x1])),
                float(np.linalg.norm(x_l2 @ basis[idx] - basis[idx_x2])),
            )

    v_enc = np.column_stack(basis)
    iso_err = float(np.linalg.norm(v_enc.conj().T @ v_enc - np.eye(4), ord="fro"))

    proj = np.eye(16, dtype=np.complex128)
    for g in gs:
        proj = proj @ (0.5 * (np.eye(16, dtype=np.complex128) + g))
    proj_trace = float(np.real(np.trace(proj)))
    proj_match_err = float(np.linalg.norm(proj - v_enc @ v_enc.conj().T, ord="fro"))

    return {
        "n": 4,
        "k": 2,
        "d": 2,
        "t_df_qec_01": (2 - 1) // 2,
        "V": v_enc,
        "basis": basis,
        "V_k1_q1": np.column_stack([basis[0], basis[2]]),  # |00_L>, |10_L> (logical qubit 2 = |0>)
        "V_k1_q2": np.column_stack([basis[0], basis[1]]),  # |00_L>, |01_L> (logical qubit 1 = |0>)
        "checks": {
            "max_comm_err": max_comm_err,
            "zl1_xl1_anticomm_err": anticomm_1,
            "zl2_xl2_anticomm_err": anticomm_2,
            "gap_ket00": gap00,
            "res_ket00": res00,
            "min_indep_overlap": min(indep_overlaps),
            "min_indep_gap": min(indep_gaps),
            "max_logical_err": max_logical_err,
            "max_stabilizer_err": max_stab_err,
            "isometry_err": iso_err,
            "projector_trace": proj_trace,
            "projector_match_err": proj_match_err,
        },
    }


def partial_trace_pure(psi: np.ndarray, n_qubits: int, keep: list[int]) -> np.ndarray:
    """Compute reduced density matrix on subsystem `keep` for pure state |psi>."""
    keep_sorted = list(keep)
    trace_out = [i for i in range(n_qubits) if i not in keep_sorted]
    if not keep_sorted:
        return np.array([[float(np.real(np.vdot(psi, psi)))]], dtype=np.complex128)
    perm = keep_sorted + trace_out
    tensor = psi.reshape((2,) * n_qubits).transpose(perm)
    dim_keep = 1 << len(keep_sorted)
    dim_tr = 1 << len(trace_out)
    mat = tensor.reshape(dim_keep, dim_tr)
    return mat @ mat.conj().T


def partial_trace_pure_general(
    psi: np.ndarray, dims: list[int], keep: list[int]
) -> np.ndarray:
    """Partial trace for pure state over subsystems with arbitrary local dimensions."""
    n_sys = len(dims)
    trace_out = [i for i in range(n_sys) if i not in keep]
    perm = keep + trace_out
    tensor = psi.reshape(tuple(dims)).transpose(perm)
    dim_keep = 1
    for i in keep:
        dim_keep *= dims[i]
    dim_tr = 1
    for i in trace_out:
        dim_tr *= dims[i]
    mat = tensor.reshape(dim_keep, dim_tr)
    return mat @ mat.conj().T


def partial_trace_rho_general(
    rho: np.ndarray, dims: list[int], keep: list[int]
) -> np.ndarray:
    """Partial trace of density matrix `rho` over arbitrary local dimensions."""
    n_sys = len(dims)
    trace_out = [i for i in range(n_sys) if i not in keep]
    if not trace_out:
        return rho.copy()
    perm_rows = keep + trace_out
    perm_cols = [i + n_sys for i in keep] + [i + n_sys for i in trace_out]
    tensor = rho.reshape(tuple(dims) + tuple(dims)).transpose(perm_rows + perm_cols)
    dim_keep = 1
    for i in keep:
        dim_keep *= dims[i]
    dim_tr = 1
    for i in trace_out:
        dim_tr *= dims[i]
    reshaped = tensor.reshape(dim_keep, dim_tr, dim_keep, dim_tr)
    return np.einsum("aibi->ab", reshaped)


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Exact trace distance 0.5 * ||rho - sigma||_1 for Hermitian matrices."""
    diff = 0.5 * ((rho - sigma) + (rho - sigma).conj().T)
    evals = np.linalg.eigvalsh(diff)
    return float(0.5 * np.sum(np.abs(evals)))


def von_neumann_entropy_bits(rho: np.ndarray) -> tuple[float, float]:
    """Return (S(rho) in bits, min_eigenvalue) from Hermitian eigendecomposition."""
    herm = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(herm)
    min_ev = float(evals[0])
    if min_ev < -1e-11:
        raise ValueError(f"Negative eigenvalue beyond tolerance: {min_ev}")
    pos = evals[evals > 1e-15]
    if pos.size == 0:
        return 0.0, min_ev
    # Do not silently renormalize large deviations; verify trace ~= 1 separately.
    entropy = float(-np.sum(pos * np.log2(pos)))
    return max(0.0, entropy), min_ev


def entropy_from_bipartition_svd(
    psi: np.ndarray, dims: list[int], keep: list[int]
) -> float:
    """Compute S(keep) in bits directly via SVD of reshaped pure state."""
    n_sys = len(dims)
    trace_out = [i for i in range(n_sys) if i not in keep]
    perm = keep + trace_out
    tensor = psi.reshape(tuple(dims)).transpose(perm)
    dim_keep = 1
    for i in keep:
        dim_keep *= dims[i]
    dim_tr = 1
    for i in trace_out:
        dim_tr *= dims[i]
    mat = tensor.reshape(dim_keep, dim_tr)
    svals = np.linalg.svd(mat, compute_uv=False)
    probs = svals * svals
    pos = probs[probs > 1e-30]
    if pos.size == 0:
        return 0.0
    return max(0.0, float(-np.sum(pos * np.log2(pos))))


def participation_ratio(evals: np.ndarray, tol: float = 1e-12) -> float:
    """DF-EMB-01 participation ratio (sum ev)^2 / sum(ev^2) over nonzero eigenvalues."""
    ev = np.real(evals)
    evnz = ev[ev > tol]
    if evnz.size == 0:
        return 0.0
    s1 = float(np.sum(evnz))
    s2 = float(np.sum(evnz * evnz))
    return (s1 * s1) / s2


def pr_of_rho(rho: np.ndarray) -> float:
    """Compute DF-EMB-01 participation ratio of density matrix eigenvalues."""
    herm = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(herm)
    return participation_ratio(evals, tol=1e-12)


def make_bell_state(v_enc: np.ndarray) -> np.ndarray:
    """Form |Psi_RC> = (1/sqrt(d_L)) sum_j |j>_R tensor V|j>_C."""
    dim_phys, dim_l = v_enc.shape
    psi = np.zeros((dim_l, dim_phys), dtype=np.complex128)
    inv_sqrt = 1.0 / math.sqrt(dim_l)
    for j in range(dim_l):
        psi[j, :] = inv_sqrt * v_enc[:, j]
    return psi.reshape(-1)


def mutual_info_ref_sub(
    v_enc: np.ndarray, n_qubits: int, subset: list[int], use_svd: bool = True
) -> dict[str, float]:
    """Compute I(R; S) = S(R) + S(S) - S(RS) in bits for reference R and subset S."""
    dim_l = v_enc.shape[1]
    dims = [dim_l] + [2] * n_qubits
    psi_rc = make_bell_state(v_enc)
    keep_s = [q + 1 for q in subset]
    keep_rs = [0] + keep_s

    if use_svd:
        s_r = entropy_from_bipartition_svd(psi_rc, dims, [0])
        s_s = entropy_from_bipartition_svd(psi_rc, dims, keep_s)
        s_rs = entropy_from_bipartition_svd(psi_rc, dims, keep_rs)
        return {
            "S_R": s_r,
            "S_S": s_s,
            "S_RS": s_rs,
            "I_RS": s_r + s_s - s_rs,
        }
    rho_r = partial_trace_pure_general(psi_rc, dims, [0])
    rho_s = partial_trace_pure_general(psi_rc, dims, keep_s)
    rho_rs = partial_trace_pure_general(psi_rc, dims, keep_rs)
    s_r, min_r = von_neumann_entropy_bits(rho_r)
    s_s, min_s = von_neumann_entropy_bits(rho_s)
    s_rs, min_rs = von_neumann_entropy_bits(rho_rs)
    return {
        "S_R": s_r,
        "S_S": s_s,
        "S_RS": s_rs,
        "I_RS": s_r + s_s - s_rs,
        "min_ev": min(min_r, min_s, min_rs),
    }


def draw_haar_vector(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Draw a Haar-random normalized state vector in C^dim."""
    z = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
    return z / np.linalg.norm(z)


def draw_haar_isometry(rng: np.random.Generator, dim_out: int, dim_in: int) -> tuple[np.ndarray, float]:
    """Mezzadri (2007) Haar-random isometry via complex Ginibre QR with positive R diag.

    Returns (V, isometry_error).
    """
    z = (rng.normal(size=(dim_out, dim_in)) + 1.0j * rng.normal(size=(dim_out, dim_in))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z, mode="reduced")
    diag_r = np.diag(r)
    abs_diag = np.abs(diag_r)
    if np.any(abs_diag == 0.0):
        raise ValueError("Zero diagonal element encountered in QR factorization.")
    phases = diag_r / abs_diag
    v = q * phases[np.newaxis, :]
    # Verify exact reconstruction Z = V * R_pos with strictly positive real diag.
    r_pos = np.conj(phases)[:, np.newaxis] * r
    recon_err = float(np.linalg.norm(v @ r_pos - z, ord="fro"))
    if recon_err > 1e-12 or np.any(np.real(np.diag(r_pos)) <= 0.0):
        raise ValueError(f"Mezzadri phase fix failed: recon_err={recon_err}")
    iso_err = float(np.linalg.norm(v.conj().T @ v - np.eye(dim_in), ord="fro"))
    return v, iso_err


def build_erasure_kraus(
    v_enc: np.ndarray, n_qubits: int, erased: list[int]
) -> tuple[list[np.ndarray], list[int]]:
    """Build Kraus operators A_e = (I_{S^c} tensor <e|_S) V for erasing `erased`.

    Returns (kraus_list, kept_qubits).
    """
    dim_phys, dim_l = v_enc.shape
    kept = [q for q in range(n_qubits) if q not in erased]
    dim_kept = 1 << len(kept)
    dim_erased = 1 << len(erased)
    if dim_kept * dim_erased != dim_phys:
        raise ValueError("Dimension mismatch in erasure Kraus construction.")
    perm = kept + erased + [n_qubits]
    v_tensor = v_enc.reshape((2,) * n_qubits + (dim_l,)).transpose(perm)
    v_perm = v_tensor.reshape(dim_kept, dim_erased, dim_l)
    kraus = [v_perm[:, e, :].copy() for e in range(dim_erased)]
    return kraus, kept


def build_petz_recovery_kraus(
    kraus_n: list[np.ndarray], dim_l: int, tol: float = 1e-12
) -> dict[str, Any]:
    """Construct state-independent CPTP Petz recovery map for sigma = I / dim_l.

    R_Petz(X) = sum_e K_e X K_e^dagger + sum_m K_null,m X K_null,m^dagger
    where K_e = A_e^dagger (N(I))^{-1/2,+} and K_null,m completes CPTP on ker(N(I)).
    """
    dim_kept = kraus_n[0].shape[0]
    n_of_i = np.zeros((dim_kept, dim_kept), dtype=np.complex128)
    for a_e in kraus_n:
        n_of_i += a_e @ a_e.conj().T
    n_of_i = 0.5 * (n_of_i + n_of_i.conj().T)

    evals, evecs = np.linalg.eigh(n_of_i)
    supp_mask = evals > tol
    inv_sqrt_vals = np.zeros_like(evals)
    inv_sqrt_vals[supp_mask] = 1.0 / np.sqrt(evals[supp_mask])
    n_inv_sqrt = (evecs * inv_sqrt_vals[np.newaxis, :]) @ evecs.conj().T

    petz_kraus = [a_e.conj().T @ n_inv_sqrt for a_e in kraus_n]
    # Complete CPTP on kernel of N(I) by mapping ker(N(I)) to |0><0|_L.
    null_indices = np.where(~supp_mask)[0]
    for m_idx in null_indices:
        vec_m = evecs[:, m_idx]
        k_null = np.zeros((dim_l, dim_kept), dtype=np.complex128)
        k_null[0, :] = vec_m.conj()
        petz_kraus.append(k_null)

    # Check completeness sum K_k^dagger K_k = I_{dim_kept}.
    comp = np.zeros((dim_kept, dim_kept), dtype=np.complex128)
    for k_op in petz_kraus:
        comp += k_op.conj().T @ k_op
    cptp_err = float(np.linalg.norm(comp - np.eye(dim_kept), ord="fro"))

    # Check orthogonality / partial-isometry structure for Uhlmann decoder.
    dim_e = len(kraus_n)
    max_kl_err = 0.0
    gram_blocks = []
    for e1 in range(dim_e):
        for e2 in range(dim_e):
            blk = kraus_n[e1].conj().T @ kraus_n[e2]
            c_val = np.trace(blk) / dim_l
            max_kl_err = max(
                max_kl_err,
                float(np.linalg.norm(blk - c_val * np.eye(dim_l), ord="fro")),
            )
            gram_blocks.append(c_val)
    c_mat = np.array(gram_blocks, dtype=np.complex128).reshape(dim_e, dim_e)
    c_mat = 0.5 * (c_mat + c_mat.conj().T)
    c_evals, c_evecs = np.linalg.eigh(c_mat)
    # Build isometric Uhlmann/Stinespring decoder W_dec: H_{S^c} -> C^{dim_l} tensor C^{r_E}
    pos_c = np.where(c_evals > tol)[0]
    w_blocks = []
    for idx in pos_c:
        # Canonical Kraus operator B_idx = sum_e (c_evecs[e, idx]) * A_e / sqrt(c_evals[idx])
        b_op = np.zeros((dim_kept, dim_l), dtype=np.complex128)
        for e in range(dim_e):
            b_op += c_evecs[e, idx] * kraus_n[e]
        b_op = b_op / math.sqrt(float(c_evals[idx]))
        w_blocks.append(b_op)
    # Decoder maps |psi_S^c> -> sum_idx (B_idx^dagger |psi_S^c>) tensor |idx>_E
    uhlmann_dim_e = len(w_blocks)
    w_dec = np.zeros((dim_l * uhlmann_dim_e, dim_kept), dtype=np.complex128)
    for idx, b_op in enumerate(w_blocks):
        for j in range(dim_l):
            w_dec[j * uhlmann_dim_e + idx, :] = b_op.conj().T[j, :]
    uhlmann_isometry_err = float(
        np.linalg.norm(w_dec.conj().T @ w_dec - (evecs[:, supp_mask] @ evecs[:, supp_mask].conj().T), ord="fro")
    )
    is_full_unitary = bool(w_dec.shape[0] == w_dec.shape[1])
    uhlmann_unitary_err = (
        float(np.linalg.norm(w_dec.conj().T @ w_dec - np.eye(dim_kept), ord="fro"))
        if is_full_unitary
        else None
    )

    return {
        "petz_kraus": petz_kraus,
        "cptp_err": cptp_err,
        "rank_n_of_i": int(np.sum(supp_mask)),
        "max_kl_err": max_kl_err,
        "uhlmann_w_dec": w_dec,
        "uhlmann_dim_e": uhlmann_dim_e,
        "uhlmann_isometry_err": uhlmann_isometry_err,
        "is_full_unitary": is_full_unitary,
        "uhlmann_unitary_err": uhlmann_unitary_err,
    }


def apply_channel(kraus: list[np.ndarray], rho: np.ndarray) -> np.ndarray:
    """Apply CPTP map with Kraus operators to density matrix rho."""
    out_dim = kraus[0].shape[0]
    out = np.zeros((out_dim, out_dim), dtype=np.complex128)
    for k_op in kraus:
        out += k_op @ rho @ k_op.conj().T
    return out


def apply_uhlmann_decoder(w_dec: np.ndarray, dim_l: int, dim_e: int, rho_sc: np.ndarray) -> np.ndarray:
    """Apply isometric/unitary Uhlmann decoder and trace out ancilla E."""
    joint = w_dec @ rho_sc @ w_dec.conj().T
    return np.einsum("ieje->ij", joint.reshape(dim_l, dim_e, dim_l, dim_e))


def evaluate_code_c1(
    name: str,
    code: dict[str, Any],
    v_enc: np.ndarray,
    k_eff: int,
    rng: np.random.Generator,
    extended_states: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run exhaustive sub-distance checks, complementary recovery, and DF-EMB metrics."""
    n = code["n"]
    d = code["d"]
    dim_l = v_enc.shape[1]

    # Basis and superposition probe states for trace distance.
    if k_eff == 1:
        ket0_l = v_enc[:, 0]
        ket1_l = v_enc[:, 1]
        ketp_l = (ket0_l + ket1_l) / math.sqrt(2.0)
        ketpi_l = (ket0_l + 1.0j * ket1_l) / math.sqrt(2.0)
        probe_labels = ["0_L", "1_L", "+_L", "+i_L"]
        probe_states = [ket0_l, ket1_l, ketp_l, ketpi_l]
    else:
        probe_labels = ["00_L", "01_L", "10_L", "11_L"]
        probe_states = [v_enc[:, i] for i in range(dim_l)]

    # Exhaustive check over ALL subset sizes m = 1 .. n - 1 (highlight m < d).
    subset_results = []
    sub_dist_max_td = 0.0
    sub_dist_max_mi = 0.0
    sub_dist_max_td_ext = 0.0
    sub_dist_count = 0

    for m in range(1, n):
        for comb in itertools.combinations(range(n), m):
            s = list(comb)
            rhos = [partial_trace_pure(st, n, s) for st in probe_states]
            max_td = 0.0
            for i in range(len(rhos)):
                for j in range(i + 1, len(rhos)):
                    max_td = max(max_td, trace_distance(rhos[i], rhos[j]))

            max_td_ext = max_td
            if extended_states is not None:
                rhos_ext = [partial_trace_pure(st, n, s) for st in extended_states]
                max_td_ext = 0.0
                for i in range(len(rhos_ext)):
                    for j in range(i + 1, len(rhos_ext)):
                        max_td_ext = max(max_td_ext, trace_distance(rhos_ext[i], rhos_ext[j]))

            mi_svd = mutual_info_ref_sub(v_enc, n, s, use_svd=True)
            mi_eig = mutual_info_ref_sub(v_enc, n, s, use_svd=False)
            svd_eig_diff = abs(mi_svd["I_RS"] - mi_eig["I_RS"])

            # DF-EMB-01 participation ratio on reduced states.
            psi_rc = make_bell_state(v_enc)
            rho_s_bell = partial_trace_pure_general(psi_rc, [dim_l] + [2] * n, [q + 1 for q in s])
            rho_rs_bell = partial_trace_pure_general(
                psi_rc, [dim_l] + [2] * n, [0] + [q + 1 for q in s]
            )
            pr_s_bell = pr_of_rho(rho_s_bell)
            pr_rs_bell = pr_of_rho(rho_rs_bell)
            pr_s_ket0 = pr_of_rho(rhos[0])

            rec = {
                "S": s,
                "size": m,
                "below_distance": bool(m < d),
                "max_pairwise_td": max_td,
                "max_pairwise_td_extended": max_td_ext,
                "I_RS_bits_svd": mi_svd["I_RS"],
                "I_RS_bits_eig": mi_eig["I_RS"],
                "svd_eig_diff": svd_eig_diff,
                "S_R_bits": mi_svd["S_R"],
                "S_S_bits": mi_svd["S_S"],
                "S_RS_bits": mi_svd["S_RS"],
                "min_ev_rho": mi_eig["min_ev"],
                "DF_EMB_01_PR_rho_S_bell": pr_s_bell,
                "DF_EMB_01_PR_rho_RS_bell": pr_rs_bell,
                "DF_EMB_01_PR_rho_S_ket0": pr_s_ket0,
            }
            subset_results.append(rec)
            if m < d:
                sub_dist_count += 1
                sub_dist_max_td = max(sub_dist_max_td, max_td)
                sub_dist_max_td_ext = max(sub_dist_max_td_ext, max_td_ext)
                sub_dist_max_mi = max(sub_dist_max_mi, mi_svd["I_RS"], mi_eig["I_RS"])

    # Complementary recovery on ALL subsets S^c with |S^c| >= n - (d - 1).
    haar_logical_states = [draw_haar_vector(rng, dim_l) for _ in range(N_HAAR_LOGICAL_STATES)]
    min_sc_size = n - (d - 1)
    recovery_results = []
    min_fid_petz = 1.0
    min_fid_uhlmann = 1.0
    min_ent_fid_petz = 1.0
    max_cptp_err = 0.0
    max_kl_err = 0.0
    max_petz_uhlmann_diff = 0.0

    psi_rc = make_bell_state(v_enc)
    rho_rc = np.outer(psi_rc, psi_rc.conj())

    for sc_size in range(min_sc_size, n + 1):
        for comb in itertools.combinations(range(n), sc_size):
            sc = list(comb)
            erased = [q for q in range(n) if q not in sc]
            kraus_n, kept = build_erasure_kraus(v_enc, n, erased)
            assert kept == sc
            rec_maps = build_petz_recovery_kraus(kraus_n, dim_l)
            petz_kraus = rec_maps["petz_kraus"]
            w_dec = rec_maps["uhlmann_w_dec"]
            dim_e = rec_maps["uhlmann_dim_e"]

            fids_petz = []
            fids_uhlmann = []
            for phi in haar_logical_states:
                rho_l = np.outer(phi, phi.conj())
                rho_sc = apply_channel(kraus_n, rho_l)
                # Independent cross-check against direct partial trace of V|phi>.
                psi_phys = v_enc @ phi
                rho_sc_direct = partial_trace_pure(psi_phys, n, sc)
                if np.linalg.norm(rho_sc - rho_sc_direct, ord="fro") > 1e-13:
                    raise ValueError("Erasure channel disagrees with direct partial trace.")
                rho_rec_petz = apply_channel(petz_kraus, rho_sc)
                rho_rec_uhl = apply_uhlmann_decoder(w_dec, dim_l, dim_e, rho_sc)
                max_petz_uhlmann_diff = max(
                    max_petz_uhlmann_diff,
                    float(np.linalg.norm(rho_rec_petz - rho_rec_uhl, ord="fro")),
                )
                fid_p = float(np.real(np.vdot(phi, rho_rec_petz @ phi)))
                fid_u = float(np.real(np.vdot(phi, rho_rec_uhl @ phi)))
                fids_petz.append(fid_p)
                fids_uhlmann.append(fid_u)

            # Entanglement fidelity using Petz on R tensor S^c.
            dim_sc = 1 << len(sc)
            rho_rsc = partial_trace_rho_general(
                rho_rc, [dim_l] + [2] * n, [0] + [q + 1 for q in sc]
            )
            rho_rl = np.zeros((dim_l * dim_l, dim_l * dim_l), dtype=np.complex128)
            eye_r = np.eye(dim_l, dtype=np.complex128)
            for k_op in petz_kraus:
                rk = np.kron(eye_r, k_op)
                rho_rl += rk @ rho_rsc @ rk.conj().T
            bell_target = np.eye(dim_l, dtype=np.complex128).reshape(-1) / math.sqrt(dim_l)
            ent_fid = float(np.real(np.vdot(bell_target, rho_rl @ bell_target)))

            min_fp = min(fids_petz)
            min_fu = min(fids_uhlmann)
            min_fid_petz = min(min_fid_petz, min_fp)
            min_fid_uhlmann = min(min_fid_uhlmann, min_fu)
            min_ent_fid_petz = min(min_ent_fid_petz, ent_fid)
            max_cptp_err = max(max_cptp_err, rec_maps["cptp_err"])
            max_kl_err = max(max_kl_err, rec_maps["max_kl_err"])

            recovery_results.append(
                {
                    "S_c": sc,
                    "erased_S": erased,
                    "sc_size": sc_size,
                    "n_states": N_HAAR_LOGICAL_STATES,
                    "min_fidelity_petz": min_fp,
                    "mean_fidelity_petz": float(np.mean(fids_petz)),
                    "min_fidelity_uhlmann": min_fu,
                    "mean_fidelity_uhlmann": float(np.mean(fids_uhlmann)),
                    "entanglement_fidelity_petz": ent_fid,
                    "cptp_err": rec_maps["cptp_err"],
                    "rank_n_of_i": rec_maps["rank_n_of_i"],
                    "max_kl_err": rec_maps["max_kl_err"],
                    "uhlmann_dim_e": dim_e,
                    "is_full_unitary": rec_maps["is_full_unitary"],
                    "uhlmann_unitary_err": rec_maps["uhlmann_unitary_err"],
                    "uhlmann_isometry_err": rec_maps["uhlmann_isometry_err"],
                }
            )

    # DF-EMB-01 and DF-EMB-02 on codewords and reduced states (transparently defined).
    df_emb = compute_df_emb_metrics(v_enc, probe_states, haar_logical_states)

    return {
        "name": name,
        "n": n,
        "k_eff": k_eff,
        "d": d,
        "t_df_qec_01": code["t_df_qec_01"],
        "probe_labels": probe_labels,
        "sub_distance_subset_count": sub_dist_count,
        "sub_distance_max_pairwise_td": sub_dist_max_td,
        "sub_distance_max_pairwise_td_extended": sub_dist_max_td_ext,
        "sub_distance_max_mi_bits": sub_dist_max_mi,
        "recovery_subset_count": len(recovery_results),
        "min_fidelity_petz": min_fid_petz,
        "min_fidelity_uhlmann": min_fid_uhlmann,
        "min_entanglement_fidelity_petz": min_ent_fid_petz,
        "max_cptp_err": max_cptp_err,
        "max_kl_err": max_kl_err,
        "max_petz_uhlmann_diff": max_petz_uhlmann_diff,
        "df_emb_metrics": df_emb,
        "subsets": subset_results,
        "recovery": recovery_results,
    }


def compute_df_emb_metrics(
    v_enc: np.ndarray,
    probe_states: list[np.ndarray],
    haar_states: list[np.ndarray],
) -> dict[str, Any]:
    """Compute DF-EMB-01 and multiple transparent operationalizations of DF-EMB-02.

    Note: DF-EMB-02 is defined on real vs complexified embeddings; there is no
    unique canonical mapping of DF-EMB-02 to stabilizer codewords, so we report
    several exact, clearly labeled ratios without tuning.
    """
    # (1) Realification covariance ratio on Haar-encoded logical states:
    # complex covariance C_cpx = mean(|z><z|) in C^{2^n} vs real-concatenated
    # vector r = [Re(z), Im(z)] in R^{2*2^n}, C_real_vec = mean(r r^T).
    # Also compute PR(C_cpx) vs PR(Re(C_cpx)) and computational-basis IPR^-1.
    enc_cpx = np.array([v_enc @ phi for phi in haar_states], dtype=np.complex128)
    dim_phys = v_enc.shape[0]
    m = enc_cpx.shape[0]
    c_cpx = (enc_cpx.T @ enc_cpx.conj()) / m
    pr_c_cpx = pr_of_rho(c_cpx)

    # Real part of encoded vectors, renormalized individually.
    enc_re_raw = np.real(enc_cpx)
    enc_re_norms = np.linalg.norm(enc_re_raw, axis=1, keepdims=True)
    enc_re = enc_re_raw / np.maximum(enc_re_norms, 1e-15)
    c_re_proj = (enc_re.T @ enc_re) / m
    pr_c_re_proj = pr_of_rho(c_re_proj)

    # Realified embedding [Re(z), Im(z)].
    enc_ri = np.concatenate([np.real(enc_cpx), np.imag(enc_cpx)], axis=1)
    c_ri = (enc_ri.T @ enc_ri) / m
    pr_c_ri = pr_of_rho(c_ri)

    # Complexified real basis vs real-only basis Gram matrices on probe states.
    probe_mat = np.array(probe_states, dtype=np.complex128)
    gram_cpx_probes = probe_mat @ probe_mat.conj().T
    gram_real_probes = np.real(gram_cpx_probes)
    pr_gram_cpx_probes = pr_of_rho(gram_cpx_probes)
    pr_gram_real_probes = pr_of_rho(gram_real_probes)

    # Computational-basis probability participation ratio 1 / sum |psi_i|^4
    # for complex Haar-encoded states vs real-only encoded states.
    comp_pr_cpx = []
    comp_pr_real_part = []
    for z, r in zip(enc_cpx, enc_re):
        p_c = np.abs(z) ** 2
        p_r = np.abs(r) ** 2
        comp_pr_cpx.append(float(1.0 / np.sum(p_c * p_c)))
        comp_pr_real_part.append(float(1.0 / np.sum(p_r * p_r)))

    # Realified-vs-complex ratio on codeword covariance and Gram matrices.
    codeword_basis_mat = v_enc.T  # shape (dim_l, dim_phys)
    pr_code_cpx = pr_of_rho(codeword_basis_mat.T @ codeword_basis_mat.conj() / v_enc.shape[1])
    re_part_ratio = pr_c_cpx / pr_c_re_proj if pr_c_re_proj > 0 else 0.0
    ri_over_cpx_ratio = pr_c_ri / pr_c_cpx if pr_c_cpx > 0 else 0.0
    gram_cpx_over_real_ratio = (
        pr_gram_cpx_probes / pr_gram_real_probes if pr_gram_real_probes > 0 else 0.0
    )
    comp_basis_mean_cpx = float(np.mean(comp_pr_cpx))
    comp_basis_mean_re = float(np.mean(comp_pr_real_part))
    comp_basis_ratio = comp_basis_mean_cpx / comp_basis_mean_re if comp_basis_mean_re > 0 else 0.0

    # Also test Hermitian Gram matrix of phase-rotated real vector embeddings
    # (closest analog to DF-EMB-02 complexified vs real embedding on code space).
    pr_real_codeword_gram = pr_of_rho(np.real(codeword_basis_mat @ codeword_basis_mat.conj().T))
    return {
        "DF_EMB_01_code_subspace_PR": pr_code_cpx,
        "DF_EMB_01_haar_ensemble_cpx_PR": pr_c_cpx,
        "DF_EMB_01_haar_ensemble_re_proj_PR": pr_c_re_proj,
        "DF_EMB_01_haar_ensemble_realified_RI_PR": pr_c_ri,
        "DF_EMB_01_probe_gram_cpx_PR": pr_gram_cpx_probes,
        "DF_EMB_01_probe_gram_real_part_PR": pr_gram_real_probes,
        "DF_EMB_01_comp_basis_PR_mean_cpx": comp_basis_mean_cpx,
        "DF_EMB_01_comp_basis_PR_mean_re_proj": comp_basis_mean_re,
        "DF_EMB_02_note": (
            "Reported under four explicit operationalizations because DF-EMB-02 "
            "originates on real vs complexified embeddings and is not part of "
            "the preregistered C1/C2 pass/fail falsifier."
        ),
        "DF_EMB_02_cpx_over_re_proj_cov_ratio": re_part_ratio,
        "DF_EMB_02_realified_RI_over_cpx_cov_ratio": ri_over_cpx_ratio,
        "DF_EMB_02_probe_gram_cpx_over_real_part_ratio": gram_cpx_over_real_ratio,
        "DF_EMB_02_comp_basis_cpx_over_re_proj_ratio": comp_basis_ratio,
        "DF_EMB_01_codeword_real_gram_PR": pr_real_codeword_gram,
        "dim_phys": dim_phys,
    }


def evaluate_unencoded_control(n_qubits: int, k_eff: int = 1) -> dict[str, Any]:
    """Unencoded product-state control |psi> tensor |0>^(n-k_eff) on S_0 = {0}."""
    dim_l = 1 << k_eff
    dim_phys = 1 << n_qubits
    v_ctrl = np.zeros((dim_phys, dim_l), dtype=np.complex128)
    shift = 1 << (n_qubits - k_eff)
    for j in range(dim_l):
        v_ctrl[j * shift, j] = 1.0 + 0.0j

    if k_eff == 1:
        ket0 = v_ctrl[:, 0]
        ket1 = v_ctrl[:, 1]
        probes = [ket0, ket1, (ket0 + ket1) / math.sqrt(2.0), (ket0 + 1.0j * ket1) / math.sqrt(2.0)]
    else:
        probes = [v_ctrl[:, j] for j in range(dim_l)]

    per_qubit = []
    for q in range(n_qubits):
        rhos = [partial_trace_pure(st, n_qubits, [q]) for st in probes]
        max_td = 0.0
        for i in range(len(rhos)):
            for j in range(i + 1, len(rhos)):
                max_td = max(max_td, trace_distance(rhos[i], rhos[j]))
        mi = mutual_info_ref_sub(v_ctrl, n_qubits, [q], use_svd=True)
        per_qubit.append(
            {
                "qubit": q,
                "max_pairwise_td": max_td,
                "I_RS_bits": mi["I_RS"],
            }
        )
    return {
        "n_qubits": n_qubits,
        "k_eff": k_eff,
        "S_0_max_pairwise_td": per_qubit[0]["max_pairwise_td"],
        "S_0_I_RS_bits": per_qubit[0]["I_RS_bits"],
        "per_qubit": per_qubit,
    }


def build_k2_extended_probes(v_enc: np.ndarray) -> list[np.ndarray]:
    """Build 16 tensor-product logical probe states {|0>,|1>,|+>,|+i>}^{tensor 2}."""
    s1 = [
        np.array([1.0, 0.0], dtype=np.complex128),
        np.array([0.0, 1.0], dtype=np.complex128),
        np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0),
        np.array([1.0, 1.0j], dtype=np.complex128) / math.sqrt(2.0),
    ]
    states = []
    for a in s1:
        for b in s1:
            logical = np.kron(a, b)
            states.append(v_enc @ logical)
    return states


def analytical_page_formula_bits(n: int, m: int) -> float:
    """Packet analytical Page curve 3 / (4^(n/2 - m + 1) * ln 2) for m < n/2."""
    exp = (n / 2.0) - m + 1.0
    return 3.0 / ((4.0 ** exp) * math.log(2.0))


def exact_page_entropy_bits(d_a: int, d_b: int) -> float:
    """Exact Page (1993) average entanglement entropy in bits for d_a <= d_b."""
    if d_a > d_b:
        d_a, d_b = d_b, d_a
    harm = float(sum(1.0 / k for k in range(d_b + 1, d_a * d_b + 1)))
    nats = harm - (d_a - 1.0) / (2.0 * d_b)
    return nats / math.log(2.0)


def exact_page_mi_bits(n: int, m: int) -> float:
    """Exact finite-dimension Page prediction for I(R; S) = 1 + <S(S)> - <S(RS)>."""
    s_s = exact_page_entropy_bits(1 << m, 1 << (n - m + 1))
    s_rs = exact_page_entropy_bits(1 << (m + 1), 1 << (n - m))
    return 1.0 + s_s - s_rs


def classical_ghz_dephased_control(n_qubits: int) -> dict[str, Any]:
    """Evaluate classical GHZ-dephased copy control on every single-qubit subset.

    rho_cl = 0.5 |0>_R<0| tensor |0..0><0..0| + 0.5 |1>_R<1| tensor |1..1><1..1|
    """
    dims = [2] + [2] * n_qubits
    ket0_all = np.zeros(1 << (n_qubits + 1), dtype=np.complex128)
    ket0_all[0] = 1.0
    ket1_all = np.zeros(1 << (n_qubits + 1), dtype=np.complex128)
    ket1_all[-1] = 1.0

    # Cross-check explicit full density matrix partial trace for n=6.
    full_rho_check_max_err = None
    if n_qubits <= 6:
        rho_full = 0.5 * np.outer(ket0_all, ket0_all.conj()) + 0.5 * np.outer(ket1_all, ket1_all.conj())
        full_rho_check_max_err = 0.0

    per_qubit = []
    min_mi = 10.0
    for q in range(n_qubits):
        keep_s = [q + 1]
        keep_rs = [0, q + 1]
        rho_r = 0.5 * partial_trace_pure_general(ket0_all, dims, [0]) + 0.5 * partial_trace_pure_general(ket1_all, dims, [0])
        rho_s = 0.5 * partial_trace_pure_general(ket0_all, dims, keep_s) + 0.5 * partial_trace_pure_general(ket1_all, dims, keep_s)
        rho_rs = 0.5 * partial_trace_pure_general(ket0_all, dims, keep_rs) + 0.5 * partial_trace_pure_general(ket1_all, dims, keep_rs)

        if full_rho_check_max_err is not None:
            rho_rs_direct = partial_trace_rho_general(rho_full, dims, keep_rs)
            full_rho_check_max_err = max(
                full_rho_check_max_err,
                float(np.linalg.norm(rho_rs - rho_rs_direct, ord="fro")),
            )

        s_r, _ = von_neumann_entropy_bits(rho_r)
        s_s, _ = von_neumann_entropy_bits(rho_s)
        s_rs, _ = von_neumann_entropy_bits(rho_rs)
        mi = s_r + s_s - s_rs
        min_mi = min(min_mi, mi)
        per_qubit.append(
            {
                "qubit": q,
                "S_R_bits": s_r,
                "S_S_bits": s_s,
                "S_RS_bits": s_rs,
                "I_RS_bits": mi,
            }
        )
    return {
        "n_qubits": n_qubits,
        "min_I_RS_bits": min_mi,
        "max_I_RS_bits": max(item["I_RS_bits"] for item in per_qubit),
        "full_rho_check_max_err": full_rho_check_max_err,
        "per_qubit": per_qubit,
    }


def evaluate_haar_c2_for_n(n: int, seed_seq: np.random.SeedSequence) -> dict[str, Any]:
    """Run 20 Mezzadri Haar-random isometric encoders V: C^2 -> C^(2^n)."""
    dim_out = 1 << n
    child_seqs = seed_seq.spawn(N_HAAR_ENCODERS + 1)
    rng_subsets = np.random.default_rng(child_seqs[-1])

    max_iso_err = 0.0
    max_cons_err_svd = 0.0
    max_cons_err_eig = 0.0
    max_svd_eig_diff = 0.0

    # Store per-m lists for contiguous and random subsets.
    data_contig = {m: [] for m in range(1, n)}
    data_random = {m: [] for m in range(1, n)}
    data_contig_sc = {m: [] for m in range(1, n)}
    data_random_sc = {m: [] for m in range(1, n)}
    pr_s_contig = {m: [] for m in range(1, n)}
    pr_rs_contig = {m: [] for m in range(1, n)}
    seed_records = []

    for s_idx in range(N_HAAR_ENCODERS):
        rng_v = np.random.default_rng(child_seqs[s_idx])
        v, iso_err = draw_haar_isometry(rng_v, dim_out, 2)
        max_iso_err = max(max_iso_err, iso_err)

        psi_rc = make_bell_state(v)
        dims = [2] + [2] * n
        entry = {"seed_index": s_idx, "isometry_err": iso_err, "sizes": {}}

        for m in range(1, n):
            s_contig = list(range(m))
            sc_contig = [q for q in range(n) if q not in s_contig]
            s_rand = sorted(int(x) for x in rng_subsets.choice(n, size=m, replace=False))
            sc_rand = [q for q in range(n) if q not in s_rand]

            for label, s_sub, sc_sub, store_s, store_sc in (
                ("contig", s_contig, sc_contig, data_contig, data_contig_sc),
                ("random", s_rand, sc_rand, data_random, data_random_sc),
            ):
                mi_s_svd = mutual_info_ref_sub(v, n, s_sub, use_svd=True)
                mi_sc_svd = mutual_info_ref_sub(v, n, sc_sub, use_svd=True)
                mi_s_eig = mutual_info_ref_sub(v, n, s_sub, use_svd=False)
                mi_sc_eig = mutual_info_ref_sub(v, n, sc_sub, use_svd=False)

                cons_svd = abs(mi_s_svd["I_RS"] + mi_sc_svd["I_RS"] - 2.0)
                cons_eig = abs(mi_s_eig["I_RS"] + mi_sc_eig["I_RS"] - 2.0)
                max_cons_err_svd = max(max_cons_err_svd, cons_svd)
                max_cons_err_eig = max(max_cons_err_eig, cons_eig)
                max_svd_eig_diff = max(
                    max_svd_eig_diff,
                    abs(mi_s_svd["I_RS"] - mi_s_eig["I_RS"]),
                    abs(mi_sc_svd["I_RS"] - mi_sc_eig["I_RS"]),
                )

                store_s[m].append(mi_s_svd["I_RS"])
                store_sc[m].append(mi_sc_svd["I_RS"])
                if label == "contig":
                    rho_s = partial_trace_pure_general(psi_rc, dims, [q + 1 for q in s_sub])
                    rho_rs = partial_trace_pure_general(psi_rc, dims, [0] + [q + 1 for q in s_sub])
                    pr_s_contig[m].append(pr_of_rho(rho_s))
                    pr_rs_contig[m].append(pr_of_rho(rho_rs))

                entry["sizes"].setdefault(str(m), {})[label] = {
                    "S": s_sub,
                    "S_c": sc_sub,
                    "I_RS_bits": mi_s_svd["I_RS"],
                    "I_RSc_bits": mi_sc_svd["I_RS"],
                    "cons_err_svd": cons_svd,
                    "cons_err_eig": cons_eig,
                }
        seed_records.append(entry)

    # Summarize per subsystem size m.
    by_size = {}
    for m in range(1, n):
        vc = np.array(data_contig[m], dtype=np.float64)
        vr = np.array(data_random[m], dtype=np.float64)
        vsc = np.array(data_contig_sc[m], dtype=np.float64)
        vsr = np.array(data_random_sc[m], dtype=np.float64)
        page_approx = analytical_page_formula_bits(n, m) if m < n // 2 else None
        page_exact = exact_page_mi_bits(n, m) if m < n // 2 else None
        by_size[str(m)] = {
            "m": m,
            "page_packet_formula_bits": page_approx,
            "page_exact_harmonic_bits": page_exact,
            "contig_mean": float(np.mean(vc)),
            "contig_std": float(np.std(vc, ddof=1)),
            "contig_sem": float(np.std(vc, ddof=1) / math.sqrt(N_HAAR_ENCODERS)),
            "contig_min": float(np.min(vc)),
            "contig_max": float(np.max(vc)),
            "contig_abs_err_vs_packet_page": (
                abs(float(np.mean(vc)) - page_approx) if page_approx is not None else None
            ),
            "contig_abs_err_vs_exact_page": (
                abs(float(np.mean(vc)) - page_exact) if page_exact is not None else None
            ),
            "contig_complement_mean": float(np.mean(vsc)),
            "random_mean": float(np.mean(vr)),
            "random_std": float(np.std(vr, ddof=1)),
            "random_sem": float(np.std(vr, ddof=1) / math.sqrt(N_HAAR_ENCODERS)),
            "random_min": float(np.min(vr)),
            "random_max": float(np.max(vr)),
            "random_abs_err_vs_packet_page": (
                abs(float(np.mean(vr)) - page_approx) if page_approx is not None else None
            ),
            "random_abs_err_vs_exact_page": (
                abs(float(np.mean(vr)) - page_exact) if page_exact is not None else None
            ),
            "random_complement_mean": float(np.mean(vsr)),
            "DF_EMB_01_PR_rho_S_contig_mean": float(np.mean(pr_s_contig[m])),
            "DF_EMB_01_PR_rho_RS_contig_mean": float(np.mean(pr_rs_contig[m])),
        }

    ghz_ctrl = classical_ghz_dephased_control(n)
    return {
        "n": n,
        "dim_out": dim_out,
        "n_encoders": N_HAAR_ENCODERS,
        "max_isometry_err": max_iso_err,
        "max_conservation_err_svd": max_cons_err_svd,
        "max_conservation_err_eig": max_cons_err_eig,
        "max_svd_eig_diff": max_svd_eig_diff,
        "by_size": by_size,
        "classical_ghz_control": ghz_ctrl,
        "per_seed": seed_records,
    }


def evaluate_criteria(c1_data: dict[str, Any], c2_data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate every preregistered C1 and C2 falsifier clause strictly."""
    c513 = c1_data["code_513"]
    c422_k2 = c1_data["code_422_k2"]
    c422_k1_q1 = c1_data["code_422_k1_q1"]
    c422_k1_q2 = c1_data["code_422_k1_q2"]
    ctrl5 = c1_data["unencoded_ctrl_n5_k1"]
    ctrl4_k1 = c1_data["unencoded_ctrl_n4_k1"]
    ctrl4_k2 = c1_data["unencoded_ctrl_n4_k2"]

    c1_checks = {
        "513_construction_xl_ket0_err_le_1e-14": c1_data["construction_513"]["xl_ket0_minus_ket1_norm"] <= TOL_STATE_CHECK,
        "513_sub_dist_max_td_le_1e-12": c513["sub_distance_max_pairwise_td"] <= TOL_ZERO,
        "513_sub_dist_max_mi_le_1e-12": c513["sub_distance_max_mi_bits"] <= TOL_ZERO,
        "513_recovery_min_fid_petz_ge_1_minus_1e-12": c513["min_fidelity_petz"] >= 1.0 - TOL_FIDELITY_DEFICIT,
        "513_recovery_min_fid_uhlmann_ge_1_minus_1e-12": c513["min_fidelity_uhlmann"] >= 1.0 - TOL_FIDELITY_DEFICIT,
        "422_k2_sub_dist_max_td_le_1e-12": c422_k2["sub_distance_max_pairwise_td"] <= TOL_ZERO,
        "422_k2_sub_dist_max_td_ext_le_1e-12": c422_k2["sub_distance_max_pairwise_td_extended"] <= TOL_ZERO,
        "422_k2_sub_dist_max_mi_le_1e-12": c422_k2["sub_distance_max_mi_bits"] <= TOL_ZERO,
        "422_k2_recovery_min_fid_petz_ge_1_minus_1e-12": c422_k2["min_fidelity_petz"] >= 1.0 - TOL_FIDELITY_DEFICIT,
        "422_k2_recovery_min_fid_uhlmann_ge_1_minus_1e-12": c422_k2["min_fidelity_uhlmann"] >= 1.0 - TOL_FIDELITY_DEFICIT,
        "422_k1_q1_sub_dist_max_td_le_1e-12": c422_k1_q1["sub_distance_max_pairwise_td"] <= TOL_ZERO,
        "422_k1_q1_sub_dist_max_mi_le_1e-12": c422_k1_q1["sub_distance_max_mi_bits"] <= TOL_ZERO,
        "422_k1_q1_recovery_min_fid_petz_ge_1_minus_1e-12": c422_k1_q1["min_fidelity_petz"] >= 1.0 - TOL_FIDELITY_DEFICIT,
        "422_k1_q2_sub_dist_max_td_le_1e-12": c422_k1_q2["sub_distance_max_pairwise_td"] <= TOL_ZERO,
        "422_k1_q2_sub_dist_max_mi_le_1e-12": c422_k1_q2["sub_distance_max_mi_bits"] <= TOL_ZERO,
        "422_k1_q2_recovery_min_fid_petz_ge_1_minus_1e-12": c422_k1_q2["min_fidelity_petz"] >= 1.0 - TOL_FIDELITY_DEFICIT,
        "ctrl_n5_k1_S0_td_ge_0.99": ctrl5["S_0_max_pairwise_td"] >= MIN_CONTROL_LEAK,
        "ctrl_n5_k1_S0_mi_ge_0.99": ctrl5["S_0_I_RS_bits"] >= MIN_CONTROL_LEAK,
        "ctrl_n4_k1_S0_td_ge_0.99": ctrl4_k1["S_0_max_pairwise_td"] >= MIN_CONTROL_LEAK,
        "ctrl_n4_k1_S0_mi_ge_0.99": ctrl4_k1["S_0_I_RS_bits"] >= MIN_CONTROL_LEAK,
        "ctrl_n4_k2_S0_td_ge_0.99": ctrl4_k2["S_0_max_pairwise_td"] >= MIN_CONTROL_LEAK,
        "ctrl_n4_k2_S0_mi_ge_0.99": ctrl4_k2["S_0_I_RS_bits"] >= MIN_CONTROL_LEAK,
    }

    n6 = c2_data["n6"]
    n8 = c2_data["n8"]

    c2_checks_contig: dict[str, bool] = {}
    c2_checks_random: dict[str, bool] = {}
    for prefix, target in (("contig", c2_checks_contig), ("random", c2_checks_random)):
        key = f"{prefix}_mean"
        err_key = f"{prefix}_abs_err_vs_packet_page"
        target["n8_m1_le_0.05"] = n8["by_size"]["1"][key] <= 0.05
        target["n8_m7_ge_1.95"] = n8["by_size"]["7"][key] >= 1.95
        target["n8_jump_1_7_ge_1.90"] = (n8["by_size"]["7"][key] - n8["by_size"]["1"][key]) >= 1.90
        target["n6_m2_le_0.32"] = n6["by_size"]["2"][key] <= 0.32
        target["n6_m4_ge_1.68"] = n6["by_size"]["4"][key] >= 1.68
        target["n6_jump_2_4_ge_1.36"] = (n6["by_size"]["4"][key] - n6["by_size"]["2"][key]) >= 1.36
        target["n8_m3_le_0.32"] = n8["by_size"]["3"][key] <= 0.32
        target["n8_m5_ge_1.68"] = n8["by_size"]["5"][key] >= 1.68
        target["n8_jump_3_5_ge_1.36"] = (n8["by_size"]["5"][key] - n8["by_size"]["3"][key]) >= 1.36
        target["n6_m1_page_err_le_0.04"] = n6["by_size"]["1"][err_key] <= TOL_PAGE
        target["n6_m2_page_err_le_0.04"] = n6["by_size"]["2"][err_key] <= TOL_PAGE
        target["n8_m1_page_err_le_0.04"] = n8["by_size"]["1"][err_key] <= TOL_PAGE
        target["n8_m2_page_err_le_0.04"] = n8["by_size"]["2"][err_key] <= TOL_PAGE
        target["n8_m3_page_err_le_0.04"] = n8["by_size"]["3"][err_key] <= TOL_PAGE

    c2_shared = {
        "n6_max_cons_err_svd_le_1e-12": n6["max_conservation_err_svd"] <= TOL_CONSERVATION,
        "n6_max_cons_err_eig_le_1e-12": n6["max_conservation_err_eig"] <= TOL_CONSERVATION,
        "n8_max_cons_err_svd_le_1e-12": n8["max_conservation_err_svd"] <= TOL_CONSERVATION,
        "n8_max_cons_err_eig_le_1e-12": n8["max_conservation_err_eig"] <= TOL_CONSERVATION,
        "n6_ghz_ctrl_min_mi_ge_0.99": n6["classical_ghz_control"]["min_I_RS_bits"] >= MIN_CONTROL_LEAK,
        "n8_ghz_ctrl_min_mi_ge_0.99": n8["classical_ghz_control"]["min_I_RS_bits"] >= MIN_CONTROL_LEAK,
    }

    c1_pass = all(c1_checks.values())
    c2_pass_contig = all(c2_checks_contig.values()) and all(c2_shared.values())
    c2_pass_random = all(c2_checks_random.values()) and all(c2_shared.values())
    c2_pass = c2_pass_contig and c2_pass_random

    if c1_pass and c2_pass:
        overall = "VERIFIED"
    elif c1_pass or c2_pass:
        overall = "PARTIALLY_VERIFIED"
    else:
        overall = "FALSIFIED"

    return {
        "C1_pass": c1_pass,
        "C2_pass_contig": c2_pass_contig,
        "C2_pass_random": c2_pass_random,
        "C2_pass": c2_pass,
        "overall_status": overall,
        "C1_checks": c1_checks,
        "C2_checks_contig": c2_checks_contig,
        "C2_checks_random": c2_checks_random,
        "C2_checks_shared": c2_shared,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = os.path.join(
        "THOUGHT",
        "LAB",
        "FORMULA",
        "active",
        "v2_3",
        "q36_bohm",
        "results",
        "blind_control_2026-12-26",
    )
    os.makedirs(out_dir, exist_ok=True)

    root_seq = np.random.SeedSequence(MASTER_SEED)
    seq_c1_513, seq_c1_422_k2, seq_c1_422_k1_q1, seq_c1_422_k1_q2, seq_c2_n6, seq_c2_n8 = (
        root_seq.spawn(6)
    )

    code_513 = build_code_513()
    code_422 = build_code_422()

    c1_513 = evaluate_code_c1(
        "[[5,1,3]]", code_513, code_513["V"], 1, np.random.default_rng(seq_c1_513)
    )
    c1_422_k2 = evaluate_code_c1(
        "[[4,2,2]]_k2",
        code_422,
        code_422["V"],
        2,
        np.random.default_rng(seq_c1_422_k2),
        extended_states=build_k2_extended_probes(code_422["V"]),
    )
    c1_422_k1_q1 = evaluate_code_c1(
        "[[4,2,2]]_k1_q1",
        code_422,
        code_422["V_k1_q1"],
        1,
        np.random.default_rng(seq_c1_422_k1_q1),
    )
    c1_422_k1_q2 = evaluate_code_c1(
        "[[4,2,2]]_k1_q2",
        code_422,
        code_422["V_k1_q2"],
        1,
        np.random.default_rng(seq_c1_422_k1_q2),
    )

    ctrl_n5_k1 = evaluate_unencoded_control(5, 1)
    ctrl_n4_k1 = evaluate_unencoded_control(4, 1)
    ctrl_n4_k2 = evaluate_unencoded_control(4, 2)

    c1_data = {
        "construction_513": code_513["checks"],
        "construction_422": code_422["checks"],
        "code_513": c1_513,
        "code_422_k2": c1_422_k2,
        "code_422_k1_q1": c1_422_k1_q1,
        "code_422_k1_q2": c1_422_k1_q2,
        "unencoded_ctrl_n5_k1": ctrl_n5_k1,
        "unencoded_ctrl_n4_k1": ctrl_n4_k1,
        "unencoded_ctrl_n4_k2": ctrl_n4_k2,
    }

    c2_n6 = evaluate_haar_c2_for_n(6, seq_c2_n6)
    c2_n8 = evaluate_haar_c2_for_n(8, seq_c2_n8)
    c2_data = {"n6": c2_n6, "n8": c2_n8}

    verdicts = evaluate_criteria(c1_data, c2_data)
    elapsed = time.perf_counter() - t0

    meta = {
        "master_seed": MASTER_SEED,
        "n_haar_logical_states": N_HAAR_LOGICAL_STATES,
        "n_haar_encoders_per_n": N_HAAR_ENCODERS,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "env_threads": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "elapsed_seconds": elapsed,
    }

    # Write deterministic JSON outputs (sort_keys=True, strict ASCII).
    with open(os.path.join(out_dir, "c1_stabilizer_results.json"), "w", encoding="ascii") as f:
        json.dump({"metadata": meta, "c1": c1_data}, f, indent=2, sort_keys=True, ensure_ascii=True)
        f.write("\n")

    with open(os.path.join(out_dir, "c2_haar_page_results.json"), "w", encoding="ascii") as f:
        json.dump({"metadata": meta, "c2": c2_data}, f, indent=2, sort_keys=True, ensure_ascii=True)
        f.write("\n")

    summary = {
        "metadata": meta,
        "verdicts": verdicts,
        "c1_key_numbers": {
            "513_xl_ket0_minus_ket1_norm": code_513["checks"]["xl_ket0_minus_ket1_norm"],
            "513_max_stabilizer_err": code_513["checks"]["max_stabilizer_err"],
            "513_sub_dist_count": c1_513["sub_distance_subset_count"],
            "513_sub_dist_max_td": c1_513["sub_distance_max_pairwise_td"],
            "513_sub_dist_max_mi_bits": c1_513["sub_distance_max_mi_bits"],
            "513_recovery_count": c1_513["recovery_subset_count"],
            "513_min_fid_petz": c1_513["min_fidelity_petz"],
            "513_min_fid_uhlmann": c1_513["min_fidelity_uhlmann"],
            "513_min_ent_fid_petz": c1_513["min_entanglement_fidelity_petz"],
            "422_max_logical_err": code_422["checks"]["max_logical_err"],
            "422_max_stabilizer_err": code_422["checks"]["max_stabilizer_err"],
            "422_k2_sub_dist_count": c1_422_k2["sub_distance_subset_count"],
            "422_k2_sub_dist_max_td": c1_422_k2["sub_distance_max_pairwise_td"],
            "422_k2_sub_dist_max_td_ext": c1_422_k2["sub_distance_max_pairwise_td_extended"],
            "422_k2_sub_dist_max_mi_bits": c1_422_k2["sub_distance_max_mi_bits"],
            "422_k2_recovery_count": c1_422_k2["recovery_subset_count"],
            "422_k2_min_fid_petz": c1_422_k2["min_fidelity_petz"],
            "422_k2_min_fid_uhlmann": c1_422_k2["min_fidelity_uhlmann"],
            "422_k2_min_ent_fid_petz": c1_422_k2["min_entanglement_fidelity_petz"],
            "422_k1_q1_sub_dist_max_td": c1_422_k1_q1["sub_distance_max_pairwise_td"],
            "422_k1_q1_sub_dist_max_mi_bits": c1_422_k1_q1["sub_distance_max_mi_bits"],
            "422_k1_q1_min_fid_petz": c1_422_k1_q1["min_fidelity_petz"],
            "422_k1_q2_sub_dist_max_td": c1_422_k1_q2["sub_distance_max_pairwise_td"],
            "422_k1_q2_sub_dist_max_mi_bits": c1_422_k1_q2["sub_distance_max_mi_bits"],
            "422_k1_q2_min_fid_petz": c1_422_k1_q2["min_fidelity_petz"],
            "ctrl_n5_k1_S0_td": ctrl_n5_k1["S_0_max_pairwise_td"],
            "ctrl_n5_k1_S0_mi": ctrl_n5_k1["S_0_I_RS_bits"],
            "ctrl_n4_k1_S0_td": ctrl_n4_k1["S_0_max_pairwise_td"],
            "ctrl_n4_k1_S0_mi": ctrl_n4_k1["S_0_I_RS_bits"],
            "ctrl_n4_k2_S0_td": ctrl_n4_k2["S_0_max_pairwise_td"],
            "ctrl_n4_k2_S0_mi": ctrl_n4_k2["S_0_I_RS_bits"],
        },
        "c2_key_numbers": {
            "n6_max_iso_err": c2_n6["max_isometry_err"],
            "n6_max_cons_err_svd": c2_n6["max_conservation_err_svd"],
            "n6_max_cons_err_eig": c2_n6["max_conservation_err_eig"],
            "n6_max_svd_eig_diff": c2_n6["max_svd_eig_diff"],
            "n6_ghz_ctrl_min_mi": c2_n6["classical_ghz_control"]["min_I_RS_bits"],
            "n6_by_size": {
                k: {
                    sk: c2_n6["by_size"][k][sk]
                    for sk in (
                        "page_packet_formula_bits",
                        "page_exact_harmonic_bits",
                        "contig_mean",
                        "contig_sem",
                        "contig_abs_err_vs_packet_page",
                        "contig_abs_err_vs_exact_page",
                        "random_mean",
                        "random_sem",
                        "random_abs_err_vs_packet_page",
                        "random_abs_err_vs_exact_page",
                    )
                }
                for k in sorted(c2_n6["by_size"].keys(), key=int)
            },
            "n8_max_iso_err": c2_n8["max_isometry_err"],
            "n8_max_cons_err_svd": c2_n8["max_conservation_err_svd"],
            "n8_max_cons_err_eig": c2_n8["max_conservation_err_eig"],
            "n8_max_svd_eig_diff": c2_n8["max_svd_eig_diff"],
            "n8_ghz_ctrl_min_mi": c2_n8["classical_ghz_control"]["min_I_RS_bits"],
            "n8_by_size": {
                k: {
                    sk: c2_n8["by_size"][k][sk]
                    for sk in (
                        "page_packet_formula_bits",
                        "page_exact_harmonic_bits",
                        "contig_mean",
                        "contig_sem",
                        "contig_abs_err_vs_packet_page",
                        "contig_abs_err_vs_exact_page",
                        "random_mean",
                        "random_sem",
                        "random_abs_err_vs_packet_page",
                        "random_abs_err_vs_exact_page",
                    )
                }
                for k in sorted(c2_n8["by_size"].keys(), key=int)
            },
        },
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2, sort_keys=True, ensure_ascii=True)
        f.write("\n")

    # Concise stdout summary.
    print(f"OVERALL_STATUS={verdicts['overall_status']}")
    print(f"C1_PASS={verdicts['C1_pass']}")
    print(
        f"C2_PASS={verdicts['C2_pass']} "
        f"(contig={verdicts['C2_pass_contig']}, random={verdicts['C2_pass_random']})"
    )
    print(f"ELAPSED_S={elapsed:.3f}")
    print("\n-- C1 KEY METRICS --")
    print(
        f"[[5,1,3]] xl_err={code_513['checks']['xl_ket0_minus_ket1_norm']:.3e} "
        f"sub_n={c1_513['sub_distance_subset_count']} "
        f"max_td={c1_513['sub_distance_max_pairwise_td']:.3e} "
        f"max_mi={c1_513['sub_distance_max_mi_bits']:.3e} "
        f"rec_n={c1_513['recovery_subset_count']} "
        f"min_fid_petz={c1_513['min_fidelity_petz']:.15f} "
        f"min_fid_uhlmann={c1_513['min_fidelity_uhlmann']:.15f}"
    )
    print(
        f"[[4,2,2]] k=2 log_err={code_422['checks']['max_logical_err']:.3e} "
        f"sub_n={c1_422_k2['sub_distance_subset_count']} "
        f"max_td={c1_422_k2['sub_distance_max_pairwise_td']:.3e} "
        f"max_td_ext={c1_422_k2['sub_distance_max_pairwise_td_extended']:.3e} "
        f"max_mi={c1_422_k2['sub_distance_max_mi_bits']:.3e} "
        f"rec_n={c1_422_k2['recovery_subset_count']} "
        f"min_fid_petz={c1_422_k2['min_fidelity_petz']:.15f} "
        f"min_fid_uhlmann={c1_422_k2['min_fidelity_uhlmann']:.15f}"
    )
    print(
        f"[[4,2,2]] k=1 q1: max_td={c1_422_k1_q1['sub_distance_max_pairwise_td']:.3e} "
        f"max_mi={c1_422_k1_q1['sub_distance_max_mi_bits']:.3e} "
        f"min_fid_petz={c1_422_k1_q1['min_fidelity_petz']:.15f}"
    )
    print(
        f"[[4,2,2]] k=1 q2: max_td={c1_422_k1_q2['sub_distance_max_pairwise_td']:.3e} "
        f"max_mi={c1_422_k1_q2['sub_distance_max_mi_bits']:.3e} "
        f"min_fid_petz={c1_422_k1_q2['min_fidelity_petz']:.15f}"
    )
    print(
        f"Unencoded ctrl n=5 k=1 S0: td={ctrl_n5_k1['S_0_max_pairwise_td']:.6f} "
        f"mi={ctrl_n5_k1['S_0_I_RS_bits']:.6f}"
    )
    print(
        f"Unencoded ctrl n=4 k=1 S0: td={ctrl_n4_k1['S_0_max_pairwise_td']:.6f} "
        f"mi={ctrl_n4_k1['S_0_I_RS_bits']:.6f}"
    )
    print(
        f"Unencoded ctrl n=4 k=2 S0: td={ctrl_n4_k2['S_0_max_pairwise_td']:.6f} "
        f"mi={ctrl_n4_k2['S_0_I_RS_bits']:.6f}"
    )
    print("\n-- C2 KEY METRICS --")
    for label, blk in (("n=6", c2_n6), ("n=8", c2_n8)):
        print(
            f"{label}: max_iso_err={blk['max_isometry_err']:.3e} "
            f"max_cons_svd={blk['max_conservation_err_svd']:.3e} "
            f"max_cons_eig={blk['max_conservation_err_eig']:.3e} "
            f"max_svd_eig_diff={blk['max_svd_eig_diff']:.3e} "
            f"ghz_min_mi={blk['classical_ghz_control']['min_I_RS_bits']:.6f}"
        )
        for m in range(1, blk["n"]):
            row = blk["by_size"][str(m)]
            p_str = (
                f"{row['page_packet_formula_bits']:.6f}"
                if row["page_packet_formula_bits"] is not None
                else "n/a"
            )
            ec_str = (
                f"{row['contig_abs_err_vs_packet_page']:.6f}"
                if row["contig_abs_err_vs_packet_page"] is not None
                else "n/a"
            )
            er_str = (
                f"{row['random_abs_err_vs_packet_page']:.6f}"
                if row["random_abs_err_vs_packet_page"] is not None
                else "n/a"
            )
            print(
                f"  m={m}: contig={row['contig_mean']:.6f} (sem={row['contig_sem']:.6f}) "
                f"random={row['random_mean']:.6f} (sem={row['random_sem']:.6f}) "
                f"page_pkt={p_str} err_c={ec_str} err_r={er_str}"
            )
    print("\n-- FAILED CHECKS --")
    failed = []
    for grp_name in ("C1_checks", "C2_checks_contig", "C2_checks_random", "C2_checks_shared"):
        for k, v in verdicts[grp_name].items():
            if not v:
                failed.append(f"{grp_name}.{k}")
    print("NONE" if not failed else ", ".join(failed))


if __name__ == "__main__":
    main()
