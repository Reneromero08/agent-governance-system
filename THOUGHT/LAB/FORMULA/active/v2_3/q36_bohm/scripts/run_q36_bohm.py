#!/usr/bin/env python3
"""Fresh Stage 4 verification script for Q36 (q36_bohm, prediction P-010).

Implements exact complex128 linear algebra for:
- C1: [[5,1,3]] five-qubit perfect stabilizer code and [[4,2,2]] four-qubit
  error-detecting stabilizer code: exhaustive sub-distance trace distance,
  quantum mutual information I(R; S), state-independent Petz/Knill-Laflamme
  complementary recovery across >= 20 Haar-random logical states, unencoded
  product-state negative control, and DF-EMB-01 / DF-EMB-02 diagnostics.
- C2: 20 Mezzadri Haar-random isometric encoders V: C^2 -> (C^2)^n at n=6 and
  n=8, Page-theorem curve comparison 3/(4^(n/2-m+1)*ln 2) for all m < n/2,
  n=8 |S|=1 vs 7 jump, 1-qubit-offset jumps (n=6: 2 vs 4; n=8: 3 vs 5), exact
  complementary conservation I(R; S) + I(R; S^c) = 2.0 bits, and classical
  GHZ-dephased copy negative control on every single-qubit subset.

Uses only numpy, scipy, and the Python standard library. Strict 7-bit ASCII.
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
MASTER_SEED = 20261226
N_HAAR_LOGICAL_STATES = 25
N_HAAR_ISOMETRIES = 20
EIG_CLIP = 1e-30

I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULI_MAP = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}

# Preregistered P-010 thresholds
THR_TRACE_DIST_SUB = 1e-12
THR_MI_SUB = 1e-12
THR_RECOVERY_FID = 1.0 - 1e-12
THR_CTRL_PRODUCT_TD = 0.99
THR_CTRL_PRODUCT_MI = 0.99
THR_N8_M1_MAX = 0.05
THR_N8_M7_MIN = 1.95
THR_N8_JUMP_17_MIN = 1.90
THR_OFFSET1_LOW_MAX = 0.32
THR_OFFSET1_HIGH_MIN = 1.68
THR_OFFSET1_JUMP_MIN = 1.36
THR_PAGE_ERR_MAX = 0.04
THR_CONSERVATION_ERR = 1e-12
THR_CTRL_GHZ_MI = 0.99


# ----------------------------------------------------------- quantum helpers
def pauli_op(spec: str) -> np.ndarray:
    """Exact Kronecker product for a Pauli string such as 'XZZXI'."""
    out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in spec:
        out = np.kron(out, PAULI_MAP[ch])
    return out


def hermitian_sym(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + mat.conj().T)


def joint_plus_one_projector(operators: Sequence[np.ndarray]) -> np.ndarray:
    dim = operators[0].shape[0]
    proj = np.eye(dim, dtype=np.complex128)
    for op in operators:
        proj = proj @ (0.5 * (np.eye(dim, dtype=np.complex128) + op))
    return hermitian_sym(proj)


def unique_plus_one_state(operators: Sequence[np.ndarray]) -> Tuple[np.ndarray, float]:
    """Return normalized unique +1 joint eigenstate and projector rank error."""
    proj = joint_plus_one_projector(operators)
    trace_val = float(np.real(np.trace(proj)))
    evals, evecs = np.linalg.eigh(proj)
    vec = evecs[:, -1]
    # Canonical phase: largest-magnitude component real and positive.
    idx = int(np.argmax(np.abs(vec)))
    if abs(vec[idx]) > 0.0:
        vec = vec * np.exp(-1.0j * np.angle(vec[idx]))
    vec = vec / np.linalg.norm(vec)
    rank_err = abs(trace_val - 1.0)
    max_eig_err = abs(float(evals[-1]) - 1.0)
    second_eig = float(evals[-2]) if len(evals) >= 2 else 0.0
    err = max(rank_err, max_eig_err, abs(second_eig))
    return vec, err


def rdm_from_pure(psi: np.ndarray, n_qubits: int, keep: Sequence[int]) -> np.ndarray:
    """Reduced density matrix on subsystem `keep` from pure statevector `psi`."""
    keep_list = list(keep)
    if len(keep_list) == 0:
        norm2 = float(np.real(np.vdot(psi, psi)))
        return np.array([[norm2]], dtype=np.complex128)
    drop_list = [i for i in range(n_qubits) if i not in keep_list]
    if len(drop_list) == 0:
        vec = psi.reshape(-1)
        if keep_list != list(range(n_qubits)):
            vec = psi.reshape([2] * n_qubits).transpose(keep_list).reshape(-1)
        return np.outer(vec, vec.conj())
    tensor = psi.reshape([2] * n_qubits)
    perm = keep_list + drop_list
    mat = tensor.transpose(perm).reshape(1 << len(keep_list), 1 << len(drop_list))
    return hermitian_sym(mat @ mat.conj().T)


def rdm_from_mixed(rho: np.ndarray, n_qubits: int, keep: Sequence[int]) -> np.ndarray:
    """Exact partial trace of density matrix `rho` onto qubits `keep`."""
    keep_list = list(keep)
    drop_list = [i for i in range(n_qubits) if i not in keep_list]
    if len(drop_list) == 0:
        if keep_list == list(range(n_qubits)):
            return hermitian_sym(rho)
        tens = rho.reshape([2] * (2 * n_qubits))
        perm = keep_list + [q + n_qubits for q in keep_list]
        dim = 1 << len(keep_list)
        return hermitian_sym(tens.transpose(perm).reshape(dim, dim))
    if len(keep_list) == 0:
        return np.array([[np.trace(rho)]], dtype=np.complex128)
    # Sequentially trace out dropped qubits from highest index to lowest.
    cur = rho.reshape([2] * (2 * n_qubits))
    cur_n = n_qubits
    for q in sorted(drop_list, reverse=True):
        cur = np.trace(cur, axis1=q, axis2=q + cur_n)
        cur_n -= 1
    remaining = [i for i in range(n_qubits) if i not in drop_list]
    if remaining != keep_list:
        pos = [remaining.index(q) for q in keep_list]
        perm = pos + [p + cur_n for p in pos]
        cur = cur.transpose(perm)
    dim = 1 << len(keep_list)
    return hermitian_sym(cur.reshape(dim, dim))


def vn_entropy_bits(rho: np.ndarray) -> Tuple[float, float]:
    """Von Neumann entropy in bits and most negative eigenvalue diagnostic."""
    evals = np.linalg.eigvalsh(hermitian_sym(rho))
    min_eig = float(np.min(evals))
    pos = evals[evals > EIG_CLIP]
    ent = float(-np.sum(pos * np.log2(pos)))
    return ent, min_eig


def svd_entropy_bits(psi: np.ndarray, n_qubits: int, keep: Sequence[int]) -> float:
    """Cross-check von Neumann entropy via Schmidt singular values."""
    keep_list = list(keep)
    drop_list = [i for i in range(n_qubits) if i not in keep_list]
    if not keep_list or not drop_list:
        return 0.0
    mat = psi.reshape([2] * n_qubits).transpose(keep_list + drop_list).reshape(
        1 << len(keep_list), 1 << len(drop_list)
    )
    sv = np.linalg.svd(mat, compute_uv=False)
    p = sv * sv
    p = p[p > EIG_CLIP]
    return float(-np.sum(p * np.log2(p)))


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    diff = hermitian_sym(rho - sigma)
    evals = np.linalg.eigvalsh(diff)
    return float(0.5 * np.sum(np.abs(evals)))


def participation_ratio(evals: np.ndarray) -> float:
    """DF-EMB-01: (sum ev)^2 / sum(ev^2) over nonzero positive eigenvalues."""
    ev = np.asarray(evals, dtype=np.float64)
    ev = ev[ev > 1e-14]
    if ev.size == 0:
        return 0.0
    s1 = float(np.sum(ev))
    s2 = float(np.sum(ev * ev))
    return (s1 * s1) / s2


def df_emb_02_from_vectors(vectors: Sequence[np.ndarray]) -> Dict[str, float]:
    """Compute DF-EMB-02 = PR(complexified [Re; Im]) / PR(real Re) on vectors."""
    mat = np.column_stack([np.asarray(v, dtype=np.complex128).reshape(-1) for v in vectors])
    real_mat = np.real(mat)
    cpx_realified = np.vstack([np.real(mat), np.imag(mat)])
    # Gram matrices have identical nonzero eigenvalues to covariance matrices.
    g_real = hermitian_sym(real_mat.T @ real_mat)
    g_cpx_real = hermitian_sym(cpx_realified.T @ cpx_realified)
    g_herm = hermitian_sym(mat.conj().T @ mat)
    pr_real = participation_ratio(np.linalg.eigvalsh(g_real))
    pr_cpx_realified = participation_ratio(np.linalg.eigvalsh(g_cpx_real))
    pr_herm = participation_ratio(np.linalg.eigvalsh(g_herm))
    ratio = pr_cpx_realified / pr_real if pr_real > 0.0 else float("nan")
    return {
        "pr_real_embedding": pr_real,
        "pr_complexified_embedding": pr_cpx_realified,
        "pr_hermitian_gram": pr_herm,
        "df_emb_02_ratio": ratio,
    }


def mezzadri_haar_isometry(
    dim_out: int, dim_in: int, rng: np.random.Generator
) -> Tuple[np.ndarray, float]:
    """Exact Mezzadri (2007) Haar-random isometry V: C^{dim_in} -> C^{dim_out}."""
    ginibre = (
        rng.standard_normal((dim_out, dim_in))
        + 1.0j * rng.standard_normal((dim_out, dim_in))
    ) / math.sqrt(2.0)
    q, r = np.linalg.qr(ginibre, mode="reduced")
    diag = np.diag(r)
    mags = np.abs(diag)
    if np.any(mags == 0.0):
        raise RuntimeError("Degenerate diagonal entry in Ginibre QR")
    phases = diag / mags
    iso = q * phases[np.newaxis, :]
    iso_err = float(np.linalg.norm(iso.conj().T @ iso - np.eye(dim_in, dtype=np.complex128), "fro"))
    return iso, iso_err


def haar_random_state(dim: int, rng: np.random.Generator) -> np.ndarray:
    vec = rng.standard_normal(dim) + 1.0j * rng.standard_normal(dim)
    return vec / np.linalg.norm(vec)


def build_purified_bell(encoder: np.ndarray) -> np.ndarray:
    """Build |Psi_RC> = sum_{j=0}^{d_L-1} |j>_R tensor V|j>_C / sqrt(d_L)."""
    dim_out, dim_in = encoder.shape
    psi = np.zeros(dim_in * dim_out, dtype=np.complex128)
    inv_sqrt = 1.0 / math.sqrt(float(dim_in))
    for j in range(dim_in):
        psi[j * dim_out : (j + 1) * dim_out] = inv_sqrt * encoder[:, j]
    return psi


def erasure_kraus_operators(
    encoder: np.ndarray, n_qubits: int, keep_sc: Sequence[int]
) -> Tuple[List[np.ndarray], float]:
    """Kraus operators A_alpha: C^{d_L} -> H_{S^c} of Tr_S(V (.) V^dagger)."""
    dim_out, dim_in = encoder.shape
    keep_list = list(keep_sc)
    drop_list = [q for q in range(n_qubits) if q not in keep_list]
    d_sc = 1 << len(keep_list)
    d_s = 1 << len(drop_list)
    if d_sc * d_s != dim_out:
        raise RuntimeError("Dimension mismatch in erasure Kraus construction")
    kraus: List[np.ndarray] = []
    # Permute encoder output axes to [S^c, S].
    perm = keep_list + drop_list
    tens = encoder.reshape([2] * n_qubits + [dim_in]).transpose(perm + [n_qubits]).reshape(
        d_sc, d_s, dim_in
    )
    for alpha in range(d_s):
        kraus.append(tens[:, alpha, :].copy())
    # Verify Knill-Laflamme condition: A_alpha^dagger A_beta = c_{ab} I_L.
    ident_l = np.eye(dim_in, dtype=np.complex128)
    kl_err = 0.0
    for a_op in kraus:
        for b_op in kraus:
            prod = a_op.conj().T @ b_op
            c_ab = np.trace(prod) / float(dim_in)
            err = float(np.linalg.norm(prod - c_ab * ident_l, "fro"))
            if err > kl_err:
                kl_err = err
    return kraus, kl_err


def build_petz_recovery_map(
    kraus_e: Sequence[np.ndarray], dim_l: int, support_tol: float = 1e-12
) -> Tuple[List[np.ndarray], float]:
    """Explicit state-independent Petz recovery channel on H_{S^c} -> C^{d_L}.

    With maximally mixed logical reference sigma_L = I_{d_L} / d_L:
        sigma_out = E(sigma_L) = (1/d_L) sum_alpha A_alpha A_alpha^dagger
        P_sigma(X) = sigma_L^{1/2} E^dagger( sigma_out^{-1/2} X sigma_out^{-1/2} ) sigma_L^{1/2}
    plus exact trace-preserving orthogonal-complement Kraus completion on ker(sigma_out).
    """
    d_sc = kraus_e[0].shape[0]
    sigma_out = np.zeros((d_sc, d_sc), dtype=np.complex128)
    for a_op in kraus_e:
        sigma_out += a_op @ a_op.conj().T
    sigma_out = hermitian_sym(sigma_out / float(dim_l))
    evals, evecs = np.linalg.eigh(sigma_out)
    inv_sqrt_vals = np.where(evals > support_tol, 1.0 / np.sqrt(np.maximum(evals, support_tol)), 0.0)
    sigma_inv_sqrt = hermitian_sym((evecs * inv_sqrt_vals[np.newaxis, :]) @ evecs.conj().T)
    scale = 1.0 / math.sqrt(float(dim_l))

    rec_kraus: List[np.ndarray] = []
    for a_op in kraus_e:
        # K_alpha = sigma_L^{1/2} A_alpha^dagger sigma_out^{-1/2}
        k_op = scale * (a_op.conj().T @ sigma_inv_sqrt)
        rec_kraus.append(k_op)

    # Complete on the kernel of sigma_out so sum K^dagger K = I_{S^c}.
    p_sum = np.zeros((d_sc, d_sc), dtype=np.complex128)
    for k_op in rec_kraus:
        p_sum += k_op.conj().T @ k_op
    rem = hermitian_sym(np.eye(d_sc, dtype=np.complex128) - p_sum)
    rem_evals, rem_evecs = np.linalg.eigh(rem)
    ket0 = np.zeros((dim_l, 1), dtype=np.complex128)
    ket0[0, 0] = 1.0
    for idx, val in enumerate(rem_evals):
        if val > support_tol:
            u = rem_evecs[:, idx : idx + 1]
            rec_kraus.append(math.sqrt(float(val)) * (ket0 @ u.conj().T))

    tp_sum = np.zeros((d_sc, d_sc), dtype=np.complex128)
    for k_op in rec_kraus:
        tp_sum += k_op.conj().T @ k_op
    tp_err = float(np.linalg.norm(tp_sum - np.eye(d_sc, dtype=np.complex128), "fro"))
    return rec_kraus, tp_err


def apply_channel(rho: np.ndarray, kraus: Sequence[np.ndarray]) -> np.ndarray:
    d_out = kraus[0].shape[0]
    out = np.zeros((d_out, d_out), dtype=np.complex128)
    for k_op in kraus:
        out += k_op @ rho @ k_op.conj().T
    return hermitian_sym(out)


def harmonic_number(n: int) -> float:
    return float(np.sum(1.0 / np.arange(1, n + 1, dtype=np.float64)))


def page_entropy_exact_bits(d_a: int, d_b: int) -> float:
    """Exact Page (1993) mean entropy E[S(A)] in bits for d_a <= d_b."""
    if d_a > d_b:
        d_a, d_b = d_b, d_a
    s_nats = (harmonic_number(d_a * d_b) - harmonic_number(d_b)) - (d_a - 1.0) / (2.0 * d_b)
    return s_nats / math.log(2.0)


def page_mi_analytical_bits(n_qubits: int, m_size: int) -> float:
    """Brief-specified analytical Page curve: 3 / (4^(n/2 - m + 1) * ln 2)."""
    exponent = (n_qubits / 2.0) - m_size + 1.0
    return 3.0 / ((4.0 ** exponent) * math.log(2.0))


def page_mi_exact_pure_bits(n_qubits: int, m_size: int) -> float:
    """Exact finite-size Page E[I(R; S)] for an unconstrained Haar pure state on R x C."""
    d_r = 2
    d_s = 1 << m_size
    d_sc = 1 << (n_qubits - m_size)
    e_r = page_entropy_exact_bits(d_r, d_s * d_sc)
    e_s = page_entropy_exact_bits(d_s, d_r * d_sc)
    e_sc = page_entropy_exact_bits(d_sc, d_r * d_s)
    return e_r + e_s - e_sc


def page_mi_isometric_leading_bits(n_qubits: int, m_size: int) -> float:
    """Leading-order Haar-isometry (rho_R = I_2/2) E[I(R; S)]: 3*(4^m - 1)/(4*2^n*ln 2)."""
    return (3.0 * ((4.0 ** m_size) - 1.0)) / (4.0 * (2.0 ** n_qubits) * math.log(2.0))


def assumed_ratio_envelope_bits(m_size: int, n_qubits: int) -> float:
    """Q36 FormalGen assumed rational mean-leakage envelope: 3 * (m / n)^2."""
    frac = float(m_size) / float(n_qubits)
    return 3.0 * frac * frac


def commutator_norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a @ b - b @ a, "fro"))


def anticommutator_norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a @ b + b @ a, "fro"))


# --------------------------------------------------------------- code builds
def build_five_qubit_code() -> Dict[str, object]:
    g_specs = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    z_spec = "ZZZZZ"
    x_spec = "XXXXX"
    gs = [pauli_op(s) for s in g_specs]
    zl = pauli_op(z_spec)
    xl = pauli_op(x_spec)

    # Check stabilizer and logical algebra.
    max_comm_err = 0.0
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            max_comm_err = max(max_comm_err, commutator_norm(gs[i], gs[j]))
        max_comm_err = max(max_comm_err, commutator_norm(gs[i], zl))
        max_comm_err = max(max_comm_err, commutator_norm(gs[i], xl))
    xl_zl_anticomm_err = anticommutator_norm(xl, zl)

    ket0, err0 = unique_plus_one_state(gs + [zl])
    ket1_proj, err1 = unique_plus_one_state(gs + [-zl])
    ket1 = xl @ ket0
    ket1 = ket1 / np.linalg.norm(ket1)
    # Check X_L |0_L> matches the -Z_L eigenstate up to phase and is exact +1 for all stabilizers.
    xl_action_err = float(np.linalg.norm(xl @ ket0 - ket1))
    proj_overlap_err = abs(1.0 - abs(complex(np.vdot(ket1_proj, ket1))))
    stab_errs = []
    for g in gs:
        stab_errs.append(float(np.linalg.norm(g @ ket0 - ket0)))
        stab_errs.append(float(np.linalg.norm(g @ ket1 - ket1)))
    stab_errs.append(float(np.linalg.norm(zl @ ket0 - ket0)))
    stab_errs.append(float(np.linalg.norm(zl @ ket1 + ket1)))
    ortho_err = abs(complex(np.vdot(ket0, ket1)))
    # Verify stabilizer projector trace equals 2 (k=1 logical qubit).
    p_stab = joint_plus_one_projector(gs)
    encoder = np.column_stack([ket0, ket1])
    code_proj_err = float(np.linalg.norm(encoder @ encoder.conj().T - p_stab, "fro"))

    return {
        "name": "[[5,1,3]]",
        "n": 5,
        "k": 1,
        "d": 3,
        "t_df_qec_01": (3 - 1) // 2,
        "generators": g_specs,
        "logical_z": [z_spec],
        "logical_x": [x_spec],
        "encoder": encoder,
        "ket0": ket0,
        "ket1": ket1,
        "algebra_checks": {
            "max_commutator_fro_err": max_comm_err,
            "xl_zl_anticommutator_fro_err": xl_zl_anticomm_err,
            "ket0_unique_proj_err": err0,
            "ket1_unique_proj_err": err1,
            "xl_ket0_eq_ket1_norm_err": xl_action_err,
            "ket1_vs_neg_zl_phase_overlap_err": proj_overlap_err,
            "max_eigenstate_residual": max(stab_errs),
            "orthogonality_err": ortho_err,
            "stabilizer_projector_trace": float(np.real(np.trace(p_stab))),
            "code_projector_fro_err": code_proj_err,
        },
    }


def build_four_qubit_code() -> Dict[str, object]:
    g_specs = ["XXXX", "ZZZZ"]
    z_specs = ["ZZII", "ZIZI"]
    x_specs = ["XIXI", "XXII"]
    gs = [pauli_op(s) for s in g_specs]
    zs = [pauli_op(s) for s in z_specs]
    xs = [pauli_op(s) for s in x_specs]

    max_comm_err = 0.0
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            max_comm_err = max(max_comm_err, commutator_norm(gs[i], gs[j]))
        for op in zs + xs:
            max_comm_err = max(max_comm_err, commutator_norm(gs[i], op))
    max_comm_err = max(max_comm_err, commutator_norm(zs[0], zs[1]))
    max_comm_err = max(max_comm_err, commutator_norm(xs[0], xs[1]))
    max_comm_err = max(max_comm_err, commutator_norm(zs[0], xs[1]))
    max_comm_err = max(max_comm_err, commutator_norm(zs[1], xs[0]))
    max_anticomm_err = max(anticommutator_norm(zs[0], xs[0]), anticommutator_norm(zs[1], xs[1]))

    ket00, err00 = unique_plus_one_state(gs + [zs[0], zs[1]])
    # Logical basis ordered as |00>, |01>, |10>, |11> using X_L1 (bit 0) and X_L2 (bit 1).
    ket01 = xs[1] @ ket00
    ket10 = xs[0] @ ket00
    ket11 = xs[0] @ (xs[1] @ ket00)
    basis = [ket00, ket01, ket10, ket11]
    labels = ["00", "01", "10", "11"]

    max_res = 0.0
    proj_errs = []
    for (b1, b2), vec in [( (0, 0), ket00), ((0, 1), ket01), ((1, 0), ket10), ((1, 1), ket11)]:
        s1 = 1.0 if b1 == 0 else -1.0
        s2 = 1.0 if b2 == 0 else -1.0
        _, pe = unique_plus_one_state(gs + [s1 * zs[0], s2 * zs[1]])
        proj_errs.append(pe)
        for g in gs:
            max_res = max(max_res, float(np.linalg.norm(g @ vec - vec)))
        max_res = max(max_res, float(np.linalg.norm(zs[0] @ vec - s1 * vec)))
        max_res = max(max_res, float(np.linalg.norm(zs[1] @ vec - s2 * vec)))

    encoder = np.column_stack(basis)
    ortho_err = float(np.linalg.norm(encoder.conj().T @ encoder - np.eye(4, dtype=np.complex128), "fro"))
    p_stab = joint_plus_one_projector(gs)
    code_proj_err = float(np.linalg.norm(encoder @ encoder.conj().T - p_stab, "fro"))

    return {
        "name": "[[4,2,2]]",
        "n": 4,
        "k": 2,
        "d": 2,
        "t_df_qec_01": (2 - 1) // 2,
        "generators": g_specs,
        "logical_z": z_specs,
        "logical_x": x_specs,
        "labels": labels,
        "encoder": encoder,
        "basis": basis,
        "algebra_checks": {
            "max_commutator_fro_err": max_comm_err,
            "max_anticommutator_fro_err": max_anticomm_err,
            "ket00_unique_proj_err": err00,
            "max_basis_unique_proj_err": max(proj_errs),
            "max_eigenstate_residual": max_res,
            "orthonormality_fro_err": ortho_err,
            "stabilizer_projector_trace": float(np.real(np.trace(p_stab))),
            "code_projector_fro_err": code_proj_err,
        },
    }


# --------------------------------------------------------------- C1 analysis
def evaluate_code_c1(
    encoder: np.ndarray,
    n_qubits: int,
    k_logical: int,
    distance: int,
    probe_vectors: Dict[str, np.ndarray],
    rng_haar: np.random.Generator,
    label: str,
) -> Dict[str, object]:
    """Exhaustive sub-distance trace distance, I(R; S), and Petz recovery."""
    dim_l = 1 << k_logical
    psi_rc = build_purified_bell(encoder)
    n_tot = n_qubits + k_logical
    # Qubit indices in psi_rc: reference R is [0..k-1], physical code C is [k..k+n-1].
    ref_idx = list(range(k_logical))
    phys_offset = k_logical

    rho_r = rdm_from_pure(psi_rc, n_tot, ref_idx)
    s_r, min_eig_r = vn_entropy_bits(rho_r)
    max_neg_eig = min_eig_r

    # Sub-distance subsets: all S with 1 <= |S| < d.
    sub_records = []
    max_td = 0.0
    max_mi = 0.0
    max_cons_err = 0.0
    max_svd_diff = 0.0
    probe_names = list(probe_vectors.keys())
    target_cons = 2.0 * float(k_logical)

    for size in range(1, distance):
        for subset in itertools.combinations(range(n_qubits), size):
            s_idx = [phys_offset + q for q in subset]
            sc_qubits = [q for q in range(n_qubits) if q not in subset]
            sc_idx = [phys_offset + q for q in sc_qubits]

            # Pairwise trace distances across probe states.
            rdms = {nm: rdm_from_pure(probe_vectors[nm], n_qubits, subset) for nm in probe_names}
            pair_max_td = 0.0
            for i in range(len(probe_names)):
                for j in range(i + 1, len(probe_names)):
                    td = trace_distance(rdms[probe_names[i]], rdms[probe_names[j]])
                    if td > pair_max_td:
                        pair_max_td = td

            # Exact mutual information via reduced density matrices.
            rho_s = rdm_from_pure(psi_rc, n_tot, s_idx)
            rho_sc = rdm_from_pure(psi_rc, n_tot, sc_idx)
            rho_rs = rdm_from_pure(psi_rc, n_tot, ref_idx + s_idx)
            rho_rsc = rdm_from_pure(psi_rc, n_tot, ref_idx + sc_idx)

            s_s, e_s = vn_entropy_bits(rho_s)
            s_sc, e_sc = vn_entropy_bits(rho_sc)
            s_rs, e_rs = vn_entropy_bits(rho_rs)
            s_rsc, e_rsc = vn_entropy_bits(rho_rsc)
            max_neg_eig = min(max_neg_eig, e_s, e_sc, e_rs, e_rsc)

            mi_s = s_r + s_s - s_rs
            mi_sc = s_r + s_sc - s_rsc
            cons_err = abs((mi_s + mi_sc) - target_cons)
            s_r_given_sc = s_rsc - s_sc

            # SVD cross-check.
            mi_s_svd = (
                svd_entropy_bits(psi_rc, n_tot, ref_idx)
                + svd_entropy_bits(psi_rc, n_tot, s_idx)
                - svd_entropy_bits(psi_rc, n_tot, ref_idx + s_idx)
            )
            max_svd_diff = max(max_svd_diff, abs(mi_s - mi_s_svd))

            pr_s = participation_ratio(np.linalg.eigvalsh(rho_s))
            pr_s_real = participation_ratio(np.linalg.eigvalsh(np.real(rho_s)))

            max_td = max(max_td, pair_max_td)
            max_mi = max(max_mi, abs(mi_s))
            max_cons_err = max(max_cons_err, cons_err)
            sub_records.append(
                {
                    "subset": list(subset),
                    "size": size,
                    "max_pairwise_trace_distance": pair_max_td,
                    "i_r_s_bits": mi_s,
                    "i_r_sc_bits": mi_sc,
                    "conservation_err_bits": cons_err,
                    "s_r_given_sc_bits": s_r_given_sc,
                    "df_emb_01_rho_s": pr_s,
                    "df_emb_01_re_rho_s": pr_s_real,
                }
            )

    # Complementary recovery across ALL S^c with |S^c| >= n - (d - 1).
    haar_logical = [haar_random_state(dim_l, rng_haar) for _ in range(N_HAAR_LOGICAL_STATES)]
    min_size_sc = n_qubits - (distance - 1)
    recovery_records = []
    min_fid = 1.0
    max_rec_td = 0.0
    max_kl_err = 0.0
    max_tp_err = 0.0
    min_ent_fid = 1.0

    for sc_size in range(min_size_sc, n_qubits + 1):
        for sc_subset in itertools.combinations(range(n_qubits), sc_size):
            kraus_e, kl_err = erasure_kraus_operators(encoder, n_qubits, sc_subset)
            kraus_r, tp_err = build_petz_recovery_map(kraus_e, dim_l)

            sub_min_fid = 1.0
            sub_max_td = 0.0
            for cvec in haar_logical:
                enc_vec = encoder @ cvec
                rho_sc_state = rdm_from_pure(enc_vec, n_qubits, sc_subset)
                rho_rec = apply_channel(rho_sc_state, kraus_r)
                fid = float(np.real(np.vdot(cvec, rho_rec @ cvec)))
                td_rec = trace_distance(rho_rec, np.outer(cvec, cvec.conj()))
                if fid < sub_min_fid:
                    sub_min_fid = fid
                if td_rec > sub_max_td:
                    sub_max_td = td_rec

            # Entanglement fidelity of (I_R tensor R_{S^c -> L}) on |Psi_{RS^c}>.
            psi_rsc_tensor = rdm_from_pure(
                psi_rc, n_tot, ref_idx + [phys_offset + q for q in sc_subset]
            )
            eye_r = np.eye(dim_l, dtype=np.complex128)
            kraus_ir = [np.kron(eye_r, k_op) for k_op in kraus_r]
            rho_rl_rec = apply_channel(psi_rsc_tensor, kraus_ir)
            bell_vec = np.eye(dim_l, dtype=np.complex128).reshape(-1) / math.sqrt(float(dim_l))
            ent_fid = float(np.real(np.vdot(bell_vec, rho_rl_rec @ bell_vec)))

            min_fid = min(min_fid, sub_min_fid)
            max_rec_td = max(max_rec_td, sub_max_td)
            max_kl_err = max(max_kl_err, kl_err)
            max_tp_err = max(max_tp_err, tp_err)
            min_ent_fid = min(min_ent_fid, ent_fid)
            recovery_records.append(
                {
                    "sc_subset": list(sc_subset),
                    "sc_size": sc_size,
                    "n_haar_states": N_HAAR_LOGICAL_STATES,
                    "min_recovery_fidelity": sub_min_fid,
                    "max_recovery_trace_distance": sub_max_td,
                    "entanglement_fidelity": ent_fid,
                    "knill_laflamme_fro_err": kl_err,
                    "petz_tp_completeness_fro_err": tp_err,
                }
            )

    # DF-EMB-02 on probe vectors and Haar codewords.
    encoded_haar = [encoder @ cvec for cvec in haar_logical]
    df_emb_02_probes = df_emb_02_from_vectors([probe_vectors[nm] for nm in probe_names])
    df_emb_02_haar = df_emb_02_from_vectors(encoded_haar)
    basis_cols = [encoder[:, j] for j in range(dim_l)]
    df_emb_02_basis = df_emb_02_from_vectors(basis_cols)

    return {
        "label": label,
        "n": n_qubits,
        "k": k_logical,
        "d": distance,
        "t_df_qec_01": (distance - 1) // 2,
        "s_r_bits": s_r,
        "n_subdistance_subsets": len(sub_records),
        "n_complementary_subsets": len(recovery_records),
        "n_haar_states_per_complement": N_HAAR_LOGICAL_STATES,
        "max_subdistance_trace_distance": max_td,
        "max_subdistance_mi_bits": max_mi,
        "max_conservation_err_bits": max_cons_err,
        "max_svd_eigvalsh_mi_diff": max_svd_diff,
        "min_eigenvalue_seen": max_neg_eig,
        "min_recovery_fidelity": min_fid,
        "max_recovery_trace_distance": max_rec_td,
        "min_entanglement_fidelity": min_ent_fid,
        "max_knill_laflamme_fro_err": max_kl_err,
        "max_petz_tp_completeness_fro_err": max_tp_err,
        "df_emb_02_probe_states": df_emb_02_probes,
        "df_emb_02_haar_codewords": df_emb_02_haar,
        "df_emb_02_logical_basis": df_emb_02_basis,
        "subdistance_subsets": sub_records,
        "complementary_recovery": recovery_records,
    }


def unencoded_product_control(n_qubits: int) -> Dict[str, object]:
    """Unencoded product state |psi> tensor |0>^(n-1) probed on S_0 = {0}."""
    ancilla = np.zeros(1 << (n_qubits - 1), dtype=np.complex128)
    ancilla[0] = 1.0
    q0 = np.array([1.0, 0.0], dtype=np.complex128)
    q1 = np.array([0.0, 1.0], dtype=np.complex128)
    qp = (q0 + q1) / math.sqrt(2.0)
    qi = (q0 + 1.0j * q1) / math.sqrt(2.0)
    probes = {
        "0": np.kron(q0, ancilla),
        "1": np.kron(q1, ancilla),
        "+": np.kron(qp, ancilla),
        "+i": np.kron(qi, ancilla),
    }
    names = list(probes.keys())
    rdms = {nm: rdm_from_pure(probes[nm], n_qubits, [0]) for nm in names}
    max_td = 0.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            max_td = max(max_td, trace_distance(rdms[names[i]], rdms[names[j]]))

    # Pure Bell pair on (R, S_0) tensor |0>^(n-1).
    encoder = np.column_stack([probes["0"], probes["1"]])
    psi_rc = build_purified_bell(encoder)
    n_tot = n_qubits + 1
    rho_r = rdm_from_pure(psi_rc, n_tot, [0])
    rho_s0 = rdm_from_pure(psi_rc, n_tot, [1])
    rho_rs0 = rdm_from_pure(psi_rc, n_tot, [0, 1])
    rho_sc = rdm_from_pure(psi_rc, n_tot, list(range(2, n_tot)))
    rho_rsc = rdm_from_pure(psi_rc, n_tot, [0] + list(range(2, n_tot)))
    s_r, _ = vn_entropy_bits(rho_r)
    s_s0, _ = vn_entropy_bits(rho_s0)
    s_rs0, _ = vn_entropy_bits(rho_rs0)
    s_sc, _ = vn_entropy_bits(rho_sc)
    s_rsc, _ = vn_entropy_bits(rho_rsc)
    mi_s0 = s_r + s_s0 - s_rs0
    mi_sc = s_r + s_sc - s_rsc
    pr_s0_bell = participation_ratio(np.linalg.eigvalsh(rho_s0))
    pr_s0_pure = participation_ratio(np.linalg.eigvalsh(rdms["0"]))

    return {
        "n": n_qubits,
        "subset": [0],
        "max_pairwise_trace_distance": max_td,
        "i_r_s0_bits": mi_s0,
        "i_r_sc_bits": mi_sc,
        "s_r_given_sc_bits": s_rsc - s_sc,
        "df_emb_01_rho_s0_pure_probe": pr_s0_pure,
        "df_emb_01_rho_s0_bell": pr_s0_bell,
    }


def classical_ghz_dephased_control(n_qubits: int) -> Dict[str, object]:
    """rho_cl = 0.5 |0><0|_R x |0...0><0...0| + 0.5 |1><1|_R x |1...1><1...1|."""
    dim_c = 1 << n_qubits
    n_tot = n_qubits + 1
    ket0 = np.zeros(2 * dim_c, dtype=np.complex128)
    ket1 = np.zeros(2 * dim_c, dtype=np.complex128)
    ket0[0] = 1.0
    ket1[2 * dim_c - 1] = 1.0
    # Construct mixed state in the exact (n+1)-qubit Hilbert space without shortcuts.
    # For n=8, 2^9 = 512 so rho is 512x512 complex128 (4 MB) -- fast and exact.
    rho_cl = 0.5 * np.outer(ket0, ket0.conj()) + 0.5 * np.outer(ket1, ket1.conj())
    rho_r = rdm_from_mixed(rho_cl, n_tot, [0])
    s_r, _ = vn_entropy_bits(rho_r)

    per_qubit = []
    min_mi = float("inf")
    max_mi = float("-inf")
    for q in range(n_qubits):
        s_idx = [1 + q]
        sc_idx = [1 + j for j in range(n_qubits) if j != q]
        rho_s = rdm_from_mixed(rho_cl, n_tot, s_idx)
        rho_rs = rdm_from_mixed(rho_cl, n_tot, [0] + s_idx)
        rho_sc = rdm_from_mixed(rho_cl, n_tot, sc_idx)
        rho_rsc = rdm_from_mixed(rho_cl, n_tot, [0] + sc_idx)
        s_s, _ = vn_entropy_bits(rho_s)
        s_rs, _ = vn_entropy_bits(rho_rs)
        s_sc, _ = vn_entropy_bits(rho_sc)
        s_rsc, _ = vn_entropy_bits(rho_rsc)
        mi_s = s_r + s_s - s_rs
        mi_sc = s_r + s_sc - s_rsc
        min_mi = min(min_mi, mi_s)
        max_mi = max(max_mi, mi_s)
        per_qubit.append(
            {
                "qubit": q,
                "i_r_s_bits": mi_s,
                "i_r_sc_bits": mi_sc,
                "s_r_given_sc_bits": s_rsc - s_sc,
                "df_emb_01_rho_s": participation_ratio(np.linalg.eigvalsh(rho_s)),
            }
        )

    return {
        "n": n_qubits,
        "min_single_qubit_mi_bits": min_mi,
        "max_single_qubit_mi_bits": max_mi,
        "per_qubit": per_qubit,
    }


# --------------------------------------------------------------- C2 analysis
def evaluate_haar_ensemble_c2(
    n_qubits: int,
    rng_iso: np.random.Generator,
    rng_sub: np.random.Generator,
) -> Dict[str, object]:
    dim_out = 1 << n_qubits
    n_tot = n_qubits + 1
    max_iso_err = 0.0
    max_cons_err = 0.0
    max_svd_diff = 0.0
    min_eig_seen = 0.0

    # Store per-(kind, m) arrays across the 20 Haar draws.
    data: Dict[str, Dict[int, Dict[str, List[float]]]] = {
        kind: {
            m: {"mi_s": [], "mi_sc": [], "cons_err": [], "s_r_given_sc": [], "pr_s": []}
            for m in range(1, n_qubits)
        }
        for kind in ("contiguous", "random")
    }
    petz_fe_below_half: Dict[int, List[float]] = {m: [] for m in range(1, n_qubits // 2)}
    petz_lb_slack_below_half: Dict[int, List[float]] = {m: [] for m in range(1, n_qubits // 2)}
    bell2 = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    eye2 = np.eye(2, dtype=np.complex128)

    for _seed_idx in range(N_HAAR_ISOMETRIES):
        iso, iso_err = mezzadri_haar_isometry(dim_out, 2, rng_iso)
        max_iso_err = max(max_iso_err, iso_err)
        psi_rc = build_purified_bell(iso)
        rho_r = rdm_from_pure(psi_rc, n_tot, [0])
        s_r, e_r = vn_entropy_bits(rho_r)
        min_eig_seen = min(min_eig_seen, e_r)
        svd_s_r = svd_entropy_bits(psi_rc, n_tot, [0])

        for m in range(1, n_qubits):
            contig_s = list(range(m))
            rand_s = sorted(rng_sub.choice(n_qubits, size=m, replace=False).tolist())
            for kind, subset in (("contiguous", contig_s), ("random", rand_s)):
                s_idx = [1 + q for q in subset]
                sc_qubits = [q for q in range(n_qubits) if q not in subset]
                sc_idx = [1 + q for q in sc_qubits]

                rho_s = rdm_from_pure(psi_rc, n_tot, s_idx)
                rho_sc = rdm_from_pure(psi_rc, n_tot, sc_idx)
                rho_rs = rdm_from_pure(psi_rc, n_tot, [0] + s_idx)
                rho_rsc = rdm_from_pure(psi_rc, n_tot, [0] + sc_idx)

                s_s, e_s = vn_entropy_bits(rho_s)
                s_sc, e_sc = vn_entropy_bits(rho_sc)
                s_rs, e_rs = vn_entropy_bits(rho_rs)
                s_rsc, e_rsc = vn_entropy_bits(rho_rsc)
                min_eig_seen = min(min_eig_seen, e_s, e_sc, e_rs, e_rsc)

                mi_s = s_r + s_s - s_rs
                mi_sc = s_r + s_sc - s_rsc
                cons_err = abs((mi_s + mi_sc) - 2.0)
                s_r_given_sc = s_rsc - s_sc
                pr_s = participation_ratio(np.linalg.eigvalsh(rho_s))

                mi_s_svd = (
                    svd_s_r
                    + svd_entropy_bits(psi_rc, n_tot, s_idx)
                    - svd_entropy_bits(psi_rc, n_tot, [0] + s_idx)
                )
                max_svd_diff = max(max_svd_diff, abs(mi_s - mi_s_svd))
                max_cons_err = max(max_cons_err, cons_err)

                if kind == "contiguous" and m < n_qubits // 2:
                    kraus_e, _ = erasure_kraus_operators(iso, n_qubits, sc_qubits)
                    kraus_r, _ = build_petz_recovery_map(kraus_e, 2)
                    rho_rl = apply_channel(rho_rsc, [np.kron(eye2, k_op) for k_op in kraus_r])
                    fe = float(np.real(np.vdot(bell2, rho_rl @ bell2)))
                    petz_fe_below_half[m].append(fe)
                    petz_lb_slack_below_half[m].append(fe - (1.0 - 1.5 * mi_s))

                bucket = data[kind][m]
                bucket["mi_s"].append(mi_s)
                bucket["mi_sc"].append(mi_sc)
                bucket["cons_err"].append(cons_err)
                bucket["s_r_given_sc"].append(s_r_given_sc)
                bucket["pr_s"].append(pr_s)

    summary_by_kind: Dict[str, Dict[str, Dict[str, object]]] = {}
    max_page_err_by_kind: Dict[str, float] = {}
    min_petz_lb_slack_all = float("inf")
    min_env_mean_slack_all = float("inf")
    for kind in ("contiguous", "random"):
        rows: Dict[str, Dict[str, object]] = {}
        max_page_err = 0.0
        for m in range(1, n_qubits):
            arr = np.asarray(data[kind][m]["mi_s"], dtype=np.float64)
            arr_sc = np.asarray(data[kind][m]["mi_sc"], dtype=np.float64)
            arr_cond = np.asarray(data[kind][m]["s_r_given_sc"], dtype=np.float64)
            arr_cons = np.asarray(data[kind][m]["cons_err"], dtype=np.float64)
            arr_pr = np.asarray(data[kind][m]["pr_s"], dtype=np.float64)
            mean_mi = float(np.mean(arr))
            std_mi = float(np.std(arr, ddof=1))
            se_mi = std_mi / math.sqrt(float(N_HAAR_ISOMETRIES))

            row: Dict[str, object] = {
                "m": m,
                "mean_i_r_s_bits": mean_mi,
                "std_i_r_s_bits": std_mi,
                "se_i_r_s_bits": se_mi,
                "min_i_r_s_bits": float(np.min(arr)),
                "max_i_r_s_bits": float(np.max(arr)),
                "mean_i_r_sc_bits": float(np.mean(arr_sc)),
                "mean_s_r_given_sc_bits": float(np.mean(arr_cond)),
                "max_conservation_err_bits": float(np.max(arr_cons)),
                "mean_df_emb_01_rho_s": float(np.mean(arr_pr)),
            }
            if m < n_qubits / 2.0:
                p_asym = page_mi_analytical_bits(n_qubits, m)
                p_exact_pure = page_mi_exact_pure_bits(n_qubits, m)
                p_iso_lead = page_mi_isometric_leading_bits(n_qubits, m)
                env_val = assumed_ratio_envelope_bits(m, n_qubits)
                p_err = abs(mean_mi - p_asym)
                p_exact_err = abs(mean_mi - p_exact_pure)
                p_iso_err = abs(mean_mi - p_iso_lead)
                max_page_err = max(max_page_err, p_err)
                row["page_analytical_bits"] = p_asym
                row["page_exact_pure_bits"] = p_exact_pure
                row["page_isometric_leading_bits"] = p_iso_lead
                row["assumed_ratio_envelope_bits"] = env_val
                row["abs_err_vs_page_analytical_bits"] = p_err
                row["abs_err_vs_page_exact_pure_bits"] = p_exact_err
                row["abs_err_vs_page_isometric_leading_bits"] = p_iso_err
                if kind == "contiguous":
                    fe_arr = np.asarray(petz_fe_below_half[m], dtype=np.float64)
                    sl_arr = np.asarray(petz_lb_slack_below_half[m], dtype=np.float64)
                    min_sl = float(np.min(sl_arr))
                    min_petz_lb_slack_all = min(min_petz_lb_slack_all, min_sl)
                    min_env_mean_slack_all = min(min_env_mean_slack_all, env_val - mean_mi)
                    row["mean_petz_entanglement_fidelity"] = float(np.mean(fe_arr))
                    row["min_petz_entanglement_fidelity"] = float(np.min(fe_arr))
                    row["min_petz_barnum_knill_lb_slack"] = min_sl
            elif m > n_qubits / 2.0:
                p_asym_comp = 2.0 - page_mi_analytical_bits(n_qubits, n_qubits - m)
                p_exact_comp = 2.0 - page_mi_exact_pure_bits(n_qubits, n_qubits - m)
                p_iso_comp = 2.0 - page_mi_isometric_leading_bits(n_qubits, n_qubits - m)
                row["page_analytical_comp_bits"] = p_asym_comp
                row["page_exact_pure_comp_bits"] = p_exact_comp
                row["page_isometric_leading_comp_bits"] = p_iso_comp
                row["abs_err_vs_page_analytical_comp_bits"] = abs(mean_mi - p_asym_comp)
                row["abs_err_vs_page_exact_pure_comp_bits"] = abs(mean_mi - p_exact_comp)
                row["abs_err_vs_page_isometric_leading_comp_bits"] = abs(mean_mi - p_iso_comp)
            rows[str(m)] = row
        summary_by_kind[kind] = rows
        max_page_err_by_kind[kind] = max_page_err

    return {
        "n": n_qubits,
        "hilbert_dim": dim_out,
        "n_isometries": N_HAAR_ISOMETRIES,
        "max_isometry_fro_err": max_iso_err,
        "max_conservation_err_bits": max_cons_err,
        "max_svd_eigvalsh_mi_diff": max_svd_diff,
        "min_eigenvalue_seen": min_eig_seen,
        "max_page_err_below_half_bits": max_page_err_by_kind,
        "min_petz_barnum_knill_lb_slack": min_petz_lb_slack_all,
        "min_assumed_envelope_mean_slack": min_env_mean_slack_all,
        "by_subset_kind": summary_by_kind,
    }


def main() -> int:
    qdir = Path(__file__).resolve().parents[1]
    results_dir = qdir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ss = np.random.SeedSequence(MASTER_SEED)
    seed_5, seed_4_k2, seed_4_k1a, seed_4_k1b, seed_iso6, seed_sub6, seed_iso8, seed_sub8 = ss.spawn(8)
    rng_5 = np.random.default_rng(seed_5)
    rng_4_k2 = np.random.default_rng(seed_4_k2)
    rng_4_k1a = np.random.default_rng(seed_4_k1a)
    rng_4_k1b = np.random.default_rng(seed_4_k1b)
    rng_iso6 = np.random.default_rng(seed_iso6)
    rng_sub6 = np.random.default_rng(seed_sub6)
    rng_iso8 = np.random.default_rng(seed_iso8)
    rng_sub8 = np.random.default_rng(seed_sub8)

    # -------------------------------------------------------- build codes
    code5 = build_five_qubit_code()
    code4 = build_four_qubit_code()

    # Probe states for [[5,1,3]]
    k0, k1 = code5["ket0"], code5["ket1"]
    probes5 = {
        "0_L": k0,
        "1_L": k1,
        "+_L": (k0 + k1) / math.sqrt(2.0),
        "+i_L": (k0 + 1.0j * k1) / math.sqrt(2.0),
    }
    c1_513 = evaluate_code_c1(code5["encoder"], 5, 1, 3, probes5, rng_5, "[[5,1,3]]")

    # Probe states for [[4,2,2]] full k=2
    b00, b01, b10, b11 = code4["basis"]
    probes4_k2 = {
        "00_L": b00,
        "01_L": b01,
        "10_L": b10,
        "11_L": b11,
        "++_L": 0.5 * (b00 + b01 + b10 + b11),
        "+i+i_L": 0.5 * (b00 + 1.0j * b01 + 1.0j * b10 - b11),
        "Phi+_L": (b00 + b11) / math.sqrt(2.0),
        "Phi+i_L": (b00 + 1.0j * b11) / math.sqrt(2.0),
    }
    c1_422_k2 = evaluate_code_c1(code4["encoder"], 4, 2, 2, probes4_k2, rng_4_k2, "[[4,2,2]]_k2")

    # Subspace k=1 checks for [[4,2,2]]: span{|00_L>, |11_L>} and span{|00_L>, |10_L>}
    enc4_k1a = np.column_stack([b00, b11])
    probes4_k1a = {
        "0_L": b00,
        "1_L": b11,
        "+_L": (b00 + b11) / math.sqrt(2.0),
        "+i_L": (b00 + 1.0j * b11) / math.sqrt(2.0),
    }
    c1_422_k1_00_11 = evaluate_code_c1(enc4_k1a, 4, 1, 2, probes4_k1a, rng_4_k1a, "[[4,2,2]]_k1_00_11")

    enc4_k1b = np.column_stack([b00, b10])
    probes4_k1b = {
        "0_L": b00,
        "1_L": b10,
        "+_L": (b00 + b10) / math.sqrt(2.0),
        "+i_L": (b00 + 1.0j * b10) / math.sqrt(2.0),
    }
    c1_422_k1_00_10 = evaluate_code_c1(enc4_k1b, 4, 1, 2, probes4_k1b, rng_4_k1b, "[[4,2,2]]_k1_00_10")

    # Separate deterministic stream so prior spawn(8) draws remain unchanged.
    rng_4_k1c = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 42201]))
    enc4_k1c = np.column_stack([b00, b01])
    probes4_k1c = {
        "0_L": b00,
        "1_L": b01,
        "+_L": (b00 + b01) / math.sqrt(2.0),
        "+i_L": (b00 + 1.0j * b01) / math.sqrt(2.0),
    }
    c1_422_k1_00_01 = evaluate_code_c1(enc4_k1c, 4, 1, 2, probes4_k1c, rng_4_k1c, "[[4,2,2]]_k1_00_01")

    # Unencoded product-state controls
    ctrl_prod_n5 = unencoded_product_control(5)
    ctrl_prod_n4 = unencoded_product_control(4)

    # C2 Haar isometric ensembles
    c2_n6 = evaluate_haar_ensemble_c2(6, rng_iso6, rng_sub6)
    c2_n8 = evaluate_haar_ensemble_c2(8, rng_iso8, rng_sub8)

    # Classical GHZ-dephased controls
    ctrl_ghz_n6 = classical_ghz_dephased_control(6)
    ctrl_ghz_n8 = classical_ghz_dephased_control(8)

    # ------------------------------------------------- evaluate falsifiers
    c1_checks = {
        "513_sub_td_ok": c1_513["max_subdistance_trace_distance"] <= THR_TRACE_DIST_SUB,
        "513_sub_mi_ok": c1_513["max_subdistance_mi_bits"] <= THR_MI_SUB,
        "513_recovery_ok": c1_513["min_recovery_fidelity"] >= THR_RECOVERY_FID,
        "513_xl_ok": code5["algebra_checks"]["xl_ket0_eq_ket1_norm_err"] <= 1e-14,
        "422_k2_sub_td_ok": c1_422_k2["max_subdistance_trace_distance"] <= THR_TRACE_DIST_SUB,
        "422_k2_sub_mi_ok": c1_422_k2["max_subdistance_mi_bits"] <= THR_MI_SUB,
        "422_k2_recovery_ok": c1_422_k2["min_recovery_fidelity"] >= THR_RECOVERY_FID,
        "422_k1_00_11_sub_td_ok": c1_422_k1_00_11["max_subdistance_trace_distance"] <= THR_TRACE_DIST_SUB,
        "422_k1_00_11_sub_mi_ok": c1_422_k1_00_11["max_subdistance_mi_bits"] <= THR_MI_SUB,
        "422_k1_00_11_recovery_ok": c1_422_k1_00_11["min_recovery_fidelity"] >= THR_RECOVERY_FID,
        "422_k1_00_10_sub_td_ok": c1_422_k1_00_10["max_subdistance_trace_distance"] <= THR_TRACE_DIST_SUB,
        "422_k1_00_10_sub_mi_ok": c1_422_k1_00_10["max_subdistance_mi_bits"] <= THR_MI_SUB,
        "422_k1_00_10_recovery_ok": c1_422_k1_00_10["min_recovery_fidelity"] >= THR_RECOVERY_FID,
        "422_k1_00_01_sub_td_ok": c1_422_k1_00_01["max_subdistance_trace_distance"] <= THR_TRACE_DIST_SUB,
        "422_k1_00_01_sub_mi_ok": c1_422_k1_00_01["max_subdistance_mi_bits"] <= THR_MI_SUB,
        "422_k1_00_01_recovery_ok": c1_422_k1_00_01["min_recovery_fidelity"] >= THR_RECOVERY_FID,
        "ctrl_prod_n5_td_ok": ctrl_prod_n5["max_pairwise_trace_distance"] >= THR_CTRL_PRODUCT_TD,
        "ctrl_prod_n5_mi_ok": ctrl_prod_n5["i_r_s0_bits"] >= THR_CTRL_PRODUCT_MI,
        "ctrl_prod_n4_td_ok": ctrl_prod_n4["max_pairwise_trace_distance"] >= THR_CTRL_PRODUCT_TD,
        "ctrl_prod_n4_mi_ok": ctrl_prod_n4["i_r_s0_bits"] >= THR_CTRL_PRODUCT_MI,
    }
    c1_passed = all(c1_checks.values())

    c2_checks: Dict[str, bool] = {}
    jump_summary: Dict[str, Dict[str, float]] = {}
    for kind in ("contiguous", "random"):
        n8_rows = c2_n8["by_subset_kind"][kind]
        n6_rows = c2_n6["by_subset_kind"][kind]
        n8_m1 = float(n8_rows["1"]["mean_i_r_s_bits"])
        n8_m7 = float(n8_rows["7"]["mean_i_r_s_bits"])
        n8_j17 = n8_m7 - n8_m1
        n6_m2 = float(n6_rows["2"]["mean_i_r_s_bits"])
        n6_m4 = float(n6_rows["4"]["mean_i_r_s_bits"])
        n6_j24 = n6_m4 - n6_m2
        n8_m3 = float(n8_rows["3"]["mean_i_r_s_bits"])
        n8_m5 = float(n8_rows["5"]["mean_i_r_s_bits"])
        n8_j35 = n8_m5 - n8_m3
        jump_summary[kind] = {
            "n8_m1": n8_m1,
            "n8_m7": n8_m7,
            "n8_jump_1_7": n8_j17,
            "n6_m2": n6_m2,
            "n6_m4": n6_m4,
            "n6_jump_2_4": n6_j24,
            "n8_m3": n8_m3,
            "n8_m5": n8_m5,
            "n8_jump_3_5": n8_j35,
            "n6_max_page_err": float(c2_n6["max_page_err_below_half_bits"][kind]),
            "n8_max_page_err": float(c2_n8["max_page_err_below_half_bits"][kind]),
        }
        c2_checks[f"{kind}_n8_m1_ok"] = n8_m1 <= THR_N8_M1_MAX
        c2_checks[f"{kind}_n8_m7_ok"] = n8_m7 >= THR_N8_M7_MIN
        c2_checks[f"{kind}_n8_jump_1_7_ok"] = n8_j17 >= THR_N8_JUMP_17_MIN
        c2_checks[f"{kind}_n6_m2_ok"] = n6_m2 <= THR_OFFSET1_LOW_MAX
        c2_checks[f"{kind}_n6_m4_ok"] = n6_m4 >= THR_OFFSET1_HIGH_MIN
        c2_checks[f"{kind}_n6_jump_2_4_ok"] = n6_j24 >= THR_OFFSET1_JUMP_MIN
        c2_checks[f"{kind}_n8_m3_ok"] = n8_m3 <= THR_OFFSET1_LOW_MAX
        c2_checks[f"{kind}_n8_m5_ok"] = n8_m5 >= THR_OFFSET1_HIGH_MIN
        c2_checks[f"{kind}_n8_jump_3_5_ok"] = n8_j35 >= THR_OFFSET1_JUMP_MIN
        c2_checks[f"{kind}_n6_page_ok"] = c2_n6["max_page_err_below_half_bits"][kind] <= THR_PAGE_ERR_MAX
        c2_checks[f"{kind}_n8_page_ok"] = c2_n8["max_page_err_below_half_bits"][kind] <= THR_PAGE_ERR_MAX

    max_c2_cons = max(c2_n6["max_conservation_err_bits"], c2_n8["max_conservation_err_bits"])
    c2_checks["conservation_ok"] = max_c2_cons <= THR_CONSERVATION_ERR
    c2_checks["ctrl_ghz_n6_ok"] = ctrl_ghz_n6["min_single_qubit_mi_bits"] >= THR_CTRL_GHZ_MI
    c2_checks["ctrl_ghz_n8_ok"] = ctrl_ghz_n8["min_single_qubit_mi_bits"] >= THR_CTRL_GHZ_MI
    c2_passed = all(c2_checks.values())

    overall_status = "VERIFIED" if (c1_passed and c2_passed) else (
        "PARTIALLY_VERIFIED" if (c1_passed or c2_passed) else "FALSIFIED"
    )

    payload = {
        "question": "Q36",
        "slug": "q36_bohm",
        "prediction_id": "P-010",
        "date": "2026-12-26",
        "dtype": "complex128",
        "master_seed": MASTER_SEED,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "c1": {
            "passed": c1_passed,
            "checks": c1_checks,
            "code_513_algebra": code5["algebra_checks"],
            "code_422_algebra": code4["algebra_checks"],
            "code_513": c1_513,
            "code_422_k2": c1_422_k2,
            "code_422_k1_00_11": c1_422_k1_00_11,
            "code_422_k1_00_10": c1_422_k1_00_10,
            "code_422_k1_00_01": c1_422_k1_00_01,
            "df_qec_01_513": int(code5["t_df_qec_01"]),
            "df_qec_01_422": int(code4["t_df_qec_01"]),
            "control_product_n5": ctrl_prod_n5,
            "control_product_n4": ctrl_prod_n4,
        },
        "c2": {
            "passed": c2_passed,
            "checks": c2_checks,
            "jump_summary": jump_summary,
            "max_conservation_err_bits": max_c2_cons,
            "haar_n6": c2_n6,
            "haar_n8": c2_n8,
            "control_ghz_n6": ctrl_ghz_n6,
            "control_ghz_n8": ctrl_ghz_n8,
        },
        "overall_status": overall_status,
    }

    out_path = results_dir / "q36_metrics.json"
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="ascii",
    )

    # ------------------------------------------------------- print summary
    print("=== Q36 (q36_bohm, P-010) Exact complex128 Verification ===")
    print(f"master_seed={MASTER_SEED}, dtype=complex128, n_haar_states={N_HAAR_LOGICAL_STATES}, n_haar_isometries={N_HAAR_ISOMETRIES}")
    print("")
    print("--- C1: Stabilizer Code Algebra ---")
    a5 = code5["algebra_checks"]
    a4 = code4["algebra_checks"]
    print(
        f"[[5,1,3]] (t=DF-QEC-01=1): max_comm={a5['max_commutator_fro_err']:.3e}, "
        f"xl_zl_anticomm={a5['xl_zl_anticommutator_fro_err']:.3e}, "
        f"xl_ket0_eq_ket1={a5['xl_ket0_eq_ket1_norm_err']:.3e}, "
        f"tr_P={a5['stabilizer_projector_trace']:.12f}, "
        f"proj_err={a5['code_projector_fro_err']:.3e}"
    )
    print(
        f"[[4,2,2]] (t=DF-QEC-01=0, d=2): max_comm={a4['max_commutator_fro_err']:.3e}, "
        f"max_anticomm={a4['max_anticommutator_fro_err']:.3e}, "
        f"max_res={a4['max_eigenstate_residual']:.3e}, "
        f"ortho_err={a4['orthonormality_fro_err']:.3e}, "
        f"tr_P={a4['stabilizer_projector_trace']:.12f}, "
        f"proj_err={a4['code_projector_fro_err']:.3e}"
    )
    print("")
    print("--- C1: Exhaustive Sub-Distance & Petz Complementary Recovery ---")
    for res in (c1_513, c1_422_k2, c1_422_k1_00_11, c1_422_k1_00_10, c1_422_k1_00_01):
        print(
            f"{res['label']:20s}: sub_sets={res['n_subdistance_subsets']:2d}, "
            f"max_td={res['max_subdistance_trace_distance']:.3e}, "
            f"max_I={res['max_subdistance_mi_bits']:.3e}, "
            f"cons_err={res['max_conservation_err_bits']:.3e}, "
            f"sc_sets={res['n_complementary_subsets']:2d}, "
            f"min_F={res['min_recovery_fidelity']:.15f}, "
            f"min_Fe={res['min_entanglement_fidelity']:.15f}, "
            f"max_KL={res['max_knill_laflamme_fro_err']:.3e}, "
            f"max_TP={res['max_petz_tp_completeness_fro_err']:.3e}, "
            f"svd_diff={res['max_svd_eigvalsh_mi_diff']:.3e}"
        )
        print(
            f"  DF-EMB-02: probes={res['df_emb_02_probe_states']['df_emb_02_ratio']:.6f} "
            f"(cpx={res['df_emb_02_probe_states']['pr_complexified_embedding']:.6f}/"
            f"real={res['df_emb_02_probe_states']['pr_real_embedding']:.6f}), "
            f"haar={res['df_emb_02_haar_codewords']['df_emb_02_ratio']:.6f} "
            f"(cpx={res['df_emb_02_haar_codewords']['pr_complexified_embedding']:.6f}/"
            f"real={res['df_emb_02_haar_codewords']['pr_real_embedding']:.6f}), "
            f"basis={res['df_emb_02_logical_basis']['df_emb_02_ratio']:.6f}"
        )
    print(
        f"Unencoded product n=5 S0={{0}}: max_td={ctrl_prod_n5['max_pairwise_trace_distance']:.12f}, "
        f"I(R;S0)={ctrl_prod_n5['i_r_s0_bits']:.12f}, "
        f"DF-EMB-01(pure)={ctrl_prod_n5['df_emb_01_rho_s0_pure_probe']:.6f}, "
        f"DF-EMB-01(bell)={ctrl_prod_n5['df_emb_01_rho_s0_bell']:.6f}"
    )
    print(
        f"Unencoded product n=4 S0={{0}}: max_td={ctrl_prod_n4['max_pairwise_trace_distance']:.12f}, "
        f"I(R;S0)={ctrl_prod_n4['i_r_s0_bits']:.12f}, "
        f"DF-EMB-01(pure)={ctrl_prod_n4['df_emb_01_rho_s0_pure_probe']:.6f}, "
        f"DF-EMB-01(bell)={ctrl_prod_n4['df_emb_01_rho_s0_bell']:.6f}"
    )
    print(f"C1 passed={c1_passed}")
    print("")
    print("--- C2: Mezzadri Haar Isometric Enfolding & Page Scaling ---")
    for res in (c2_n6, c2_n8):
        print(
            f"n={res['n']} (dim={res['hilbert_dim']}): max_iso_err={res['max_isometry_fro_err']:.3e}, "
            f"max_cons_err={res['max_conservation_err_bits']:.3e}, "
            f"max_svd_diff={res['max_svd_eigvalsh_mi_diff']:.3e}, "
            f"min_eig={res['min_eigenvalue_seen']:.3e}"
        )
        for kind in ("contiguous", "random"):
            print(f"  subset_kind={kind}:")
            for m in range(1, res["n"]):
                row = res["by_subset_kind"][kind][str(m)]
                extra = ""
                if "page_analytical_bits" in row:
                    extra = (
                        f" | page_asym={row['page_analytical_bits']:.6f}"
                        f" err={row['abs_err_vs_page_analytical_bits']:.6f}"
                        f" | page_iso={row['page_isometric_leading_bits']:.6f}"
                        f" err_iso={row['abs_err_vs_page_isometric_leading_bits']:.6f}"
                        f" | page_pure={row['page_exact_pure_bits']:.6f}"
                        f" env={row['assumed_ratio_envelope_bits']:.6f}"
                    )
                    if "mean_petz_entanglement_fidelity" in row:
                        extra += (
                            f" | petz_Fe_mean={row['mean_petz_entanglement_fidelity']:.5f}"
                            f" min={row['min_petz_entanglement_fidelity']:.5f}"
                            f" lb_slack={row['min_petz_barnum_knill_lb_slack']:+.5f}"
                        )
                elif "page_analytical_comp_bits" in row:
                    extra = (
                        f" | 2-page_asym={row['page_analytical_comp_bits']:.6f}"
                        f" | 2-page_iso={row['page_isometric_leading_comp_bits']:.6f}"
                    )
                print(
                    f"    m={m}: mean={row['mean_i_r_s_bits']:.6f} std={row['std_i_r_s_bits']:.6f} "
                    f"cons_err={row['max_conservation_err_bits']:.3e} "
                    f"S(R|Sc)={row['mean_s_r_given_sc_bits']:.6f} "
                    f"DF01={row['mean_df_emb_01_rho_s']:.4f}{extra}"
                )
    for kind in ("contiguous", "random"):
        js = jump_summary[kind]
        print(
            f"Jumps [{kind}]: n8(1->7)={js['n8_m1']:.6f}->{js['n8_m7']:.6f} (jump={js['n8_jump_1_7']:.6f}); "
            f"n6(2->4)={js['n6_m2']:.6f}->{js['n6_m4']:.6f} (jump={js['n6_jump_2_4']:.6f}); "
            f"n8(3->5)={js['n8_m3']:.6f}->{js['n8_m5']:.6f} (jump={js['n8_jump_3_5']:.6f}); "
            f"max_page_err n6={js['n6_max_page_err']:.6f}, n8={js['n8_max_page_err']:.6f}"
        )
    print(
        f"GHZ-dephased n=6: min_I={ctrl_ghz_n6['min_single_qubit_mi_bits']:.12f}, "
        f"max_I={ctrl_ghz_n6['max_single_qubit_mi_bits']:.12f}, "
        f"S(R|Sc)={ctrl_ghz_n6['per_qubit'][0]['s_r_given_sc_bits']:.12f}"
    )
    print(
        f"GHZ-dephased n=8: min_I={ctrl_ghz_n8['min_single_qubit_mi_bits']:.12f}, "
        f"max_I={ctrl_ghz_n8['max_single_qubit_mi_bits']:.12f}, "
        f"S(R|Sc)={ctrl_ghz_n8['per_qubit'][0]['s_r_given_sc_bits']:.12f}"
    )
    print(f"C2 passed={c2_passed}")
    print(f"Overall earned status: {overall_status}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
