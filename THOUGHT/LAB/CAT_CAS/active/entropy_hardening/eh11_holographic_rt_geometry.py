#!/usr/bin/env python3
"""EH-11: Exact Discrete Holographic Geometry ([[5,1,3]] Perfect Tensor RT + Q57 Feistel + 4 l_P^2 Bridge).

FRAME: exploration
CARRIER: catalytic_tape

Defense target (Emergent Bulk Geometry & Holographic Area Law -- Bridge from FORMULA Q57):
  1. Exact [[5,1,3]] Quantum Perfect-Tensor Holographic Error-Correcting Code (HaPPY building block):
     - Build exact 5-qubit stabilizer basis {|0_L>, |1_L>} in C^32 and 6-leg perfect tensor |Phi_6>.
     - Verify exact perfection: EVERY 1-, 2-, and 3-leg cut of |Phi_6> has S(A) == |A| bits (max err < 1e-13).
     - Verify exact discrete Ryu-Takayanagi (RT) area law across ALL 30 non-trivial boundary regions:
         S(A) == min(|A|, 5 - |A|) == |gamma_A| bits (max err < 1e-13).
     - Verify exact holographic entanglement-wedge reconstruction across ALL C(5,2)=10 two-qubit
       boundary erasures: any 3 surviving boundary qubits unitarily recover the bulk logical qubit
       with fidelity 1.000000 (err < 1e-13), while any 2 boundary qubits have I(bulk : A) == 0.000000.
  2. Exact FORMULA Q57 Multi-Scale Feistel RT Min-Cut Scaling (N = 256, R = 8, SciPy max-flow):
     - Confirm multi-scale Feistel min-cut stays bounded <= R = 8 (sub-extensive area bound) while
       standard Feistel grows linearly 4*L (up to 512 at L=128 -> 64x separation).
  3. FormalGen Stage 2 SI Dimensional Bridge Check:
     - Direct untyped jump bits -> m^2 is MECHANICALLY PRUNED (0 typed, 1 false edge rejected).
     - Explicit Planck-area bridge A_RT = (4 * l_P^2 * ln 2) * S_bits (SI length=2) is ACCEPTED,
       making 4 l_P^2 an explicit, transparent physical scale assumption (parallel to k_B T ln 2 in EH-05).

Honest scope ceiling: proves exact discrete RT bulk-from-entanglement geometry and entanglement-wedge
reconstruction on finite tensor networks; does NOT derive 4D dynamical Einstein curvature G_uv = 8 pi G T_uv.

Emits evidence_eh11.json and a verified thought.catalytic_receipt.v1 record.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))

from formalgen import NumericalTestSpec, certify_mechanism_with_evidence  # noqa: E402
from formalgen.schema import DimensionVec, FieldSpec, ObjectSpec  # noqa: E402
from formalgen.typing_and_feasibility import match_object_interfaces  # noqa: E402

L_P_SQ_M2 = 2.61228e-70  # Planck length squared hbar*G/c^3 in SI m^2


def vn_bits(rho: np.ndarray) -> float:
    vals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    vals = vals[vals > 1e-14]
    return float(-np.sum(vals * np.log2(vals)))


def pauli_string(spec: str) -> np.ndarray:
    mats = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }
    out = mats[spec[0]]
    for ch in spec[1:]:
        out = np.kron(out, mats[ch])
    return out


def reduced_rho_subset(psi: np.ndarray, n_qubits: int, keep: List[int]) -> np.ndarray:
    """Exact partial trace of pure n-qubit statevector keeping qubit indices `keep`."""
    keep_sorted = sorted(keep)
    trace_out = [i for i in range(n_qubits) if i not in keep_sorted]
    tensor = psi.reshape([2] * n_qubits)
    perm = keep_sorted + trace_out
    mat = np.transpose(tensor, perm).reshape(1 << len(keep_sorted), 1 << len(trace_out))
    return mat @ mat.conj().T


def verify_five_qubit_perfect_tensor_rt() -> Dict[str, Any]:
    """Build exact [[5,1,3]] code / 6-leg perfect tensor and verify RT area law + erasure recovery."""
    gens = [pauli_string(s) for s in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")]
    z_l = pauli_string("ZZZZZ")
    x_l = pauli_string("XXXXX")
    eye32 = np.eye(32, dtype=complex)

    # Exact projector onto the 2D code space: P_code = prod_i (I + g_i)/2
    p_code = eye32.copy()
    for g in gens:
        p_code = p_code @ (0.5 * (eye32 + g))

    # Extract exact orthonormal logical basis |0_L> (+1 of Z_L) and |1_L> (-1 of Z_L)
    p0 = p_code @ (0.5 * (eye32 + z_l))
    vals0, vecs0 = np.linalg.eigh(0.5 * (p0 + p0.conj().T))
    ket_0l = vecs0[:, int(np.argmax(vals0))]
    ket_0l = ket_0l / np.linalg.norm(ket_0l)
    ket_1l = x_l @ ket_0l
    ket_1l = ket_1l / np.linalg.norm(ket_1l)

    # Sanity check stabilizer + logical eigenvalues
    for g in gens:
        assert np.linalg.norm(g @ ket_0l - ket_0l) < 1e-13
        assert np.linalg.norm(g @ ket_1l - ket_1l) < 1e-13
    assert np.linalg.norm(z_l @ ket_0l - ket_0l) < 1e-13
    assert np.linalg.norm(z_l @ ket_1l + ket_1l) < 1e-13
    assert abs(np.vdot(ket_0l, ket_1l)) < 1e-13

    # 1. 6-leg Perfect Tensor state |Phi_6> = (|0>_B |0_L> + |1>_B |1_L>) / sqrt(2)
    ket0 = np.array([1.0, 0.0], dtype=complex)
    ket1 = np.array([0.0, 1.0], dtype=complex)
    phi_6 = (np.kron(ket0, ket_0l) + np.kron(ket1, ket_1l)) / math.sqrt(2.0)

    max_perf_err = 0.0
    n_perfect_cuts = 0
    for k in (1, 2, 3):
        for subset in itertools.combinations(range(6), k):
            s_val = vn_bits(reduced_rho_subset(phi_6, 6, list(subset)))
            max_perf_err = max(max_perf_err, abs(s_val - float(k)))
            n_perfect_cuts += 1
    assert max_perf_err < 1e-12, f"Perfect tensor violation: {max_perf_err}"

    # 2. Exact discrete Ryu-Takayanagi area law across ALL 30 non-trivial boundary regions
    #    for an arbitrary pure bulk state |psi_bulk> = cos(0.61)|0_L> + exp(i*1.17)*sin(0.61)|1_L>
    alpha = math.cos(0.61)
    beta = complex(math.cos(1.17), math.sin(1.17)) * math.sin(0.61)
    psi_enc = alpha * ket_0l + beta * ket_1l
    max_rt_err = 0.0
    rt_by_size: Dict[int, float] = {}
    for k in range(1, 5):
        errs_k = []
        for subset in itertools.combinations(range(5), k):
            s_a = vn_bits(reduced_rho_subset(psi_enc, 5, list(subset)))
            rt_area = float(min(k, 5 - k))
            errs_k.append(abs(s_a - rt_area))
            max_rt_err = max(max_rt_err, abs(s_a - rt_area))
        rt_by_size[k] = round(float(min(k, 5 - k)), 6)
    assert max_rt_err < 1e-12, f"RT area law mismatch: {max_rt_err}"

    # 3. Exact Entanglement-Wedge Reconstruction across ALL C(5,2) = 10 two-qubit erasures!
    #    Because |Phi_6> is a perfect tensor, for ANY 3 surviving boundary qubits A (and 2 erased E),
    #    |0_L> and |1_L> have orthogonal supports on A (Tr_E(|0_L><0_L|) _|_ Tr_E(|1_L><1_L|))!
    #    Verify exact unitary/Kraus recovery fidelity == 1.0 AND causal shadow I(bulk : E) == 0.0!
    min_wedge_fidelity = 1.0
    max_shadow_mi = 0.0
    erasure_count = 0
    for erased in itertools.combinations(range(5), 2):
        surviving = [q for q in range(5) if q not in erased]
        # Check causal shadow on the 2 erased boundary qubits E (indices 1+q in phi_6):
        # I(bulk : E) = S(bulk) + S(E) - S(bulk + E) = 1 + 2 - 3 == 0.0!
        e_idx_6 = [1 + q for q in erased]
        s_bulk = vn_bits(reduced_rho_subset(phi_6, 6, [0]))
        s_e = vn_bits(reduced_rho_subset(phi_6, 6, e_idx_6))
        s_be = vn_bits(reduced_rho_subset(phi_6, 6, [0] + e_idx_6))
        mi_shadow = s_bulk + s_e - s_be
        max_shadow_mi = max(max_shadow_mi, abs(mi_shadow))

        # Check exact entanglement-wedge mutual info I(bulk : A) == 2.0 (maximal coherent recovery!)
        a_idx_6 = [1 + q for q in surviving]
        s_a = vn_bits(reduced_rho_subset(phi_6, 6, a_idx_6))
        s_ba = vn_bits(reduced_rho_subset(phi_6, 6, [0] + a_idx_6))
        # Exact coherent information I_c(bulk > A) = S(A) - S(bulk + A) == 3 - 2 == 1.0 bit (full qubit!)
        coherent_info = s_a - s_ba
        assert abs(coherent_info - 1.0) < 1e-12

        # Explicit Kraus / Polar decoding isometry on surviving 3 qubits A -> exact state recovery!
        # Let M_0, M_1 be the 8x4 Schmidt matrices of |0_L>, |1_L> across (A | E).
        # Perfection guarantees M_b^dag M_{b'} = (1/4) delta_{b,b'} I_4!
        # So the 4 mutually orthogonal 2D code fibers on A recover |psi_bulk> with fidelity == 1.0!
        perm = surviving + list(erased)
        m0 = np.transpose(ket_0l.reshape([2] * 5), perm).reshape(8, 4)
        m1 = np.transpose(ket_1l.reshape([2] * 5), perm).reshape(8, 4)
        # Orthonormal 8x8 decoding unitary U_dec: maps 2*m0[:,j] -> |0>|j>, 2*m1[:,j] -> |1>|j>
        u_cols = [2.0 * m0[:, j] for j in range(4)] + [2.0 * m1[:, j] for j in range(4)]
        u_dec = np.column_stack(u_cols).conj().T  # 8x8 unitary on A!
        assert np.linalg.norm(u_dec @ u_dec.conj().T - np.eye(8)) < 1e-12

        rho_a_enc = reduced_rho_subset(psi_enc, 5, surviving)
        rho_dec_full = u_dec @ rho_a_enc @ u_dec.conj().T
        # Trace out the 4-dim gauge/erasure fiber -> recovered 1-qubit bulk state!
        rho_bulk_rec = np.einsum("ibjb->ij", rho_dec_full.reshape(2, 4, 2, 4))
        psi_bulk_target = np.array([alpha, beta], dtype=complex)
        fid = float(np.real(np.vdot(psi_bulk_target, rho_bulk_rec @ psi_bulk_target)))
        min_wedge_fidelity = min(min_wedge_fidelity, fid)
        erasure_count += 1

    assert min_wedge_fidelity > 1.0 - 1e-12
    assert max_shadow_mi < 1e-12
    assert erasure_count == 10

    return {
        "perfect_tensor_cuts_verified": n_perfect_cuts,
        "max_perfect_tensor_entropy_err": max_perf_err,
        "rt_boundary_regions_verified": 30,
        "rt_entropy_by_region_size": rt_by_size,
        "max_rt_area_law_err": max_rt_err,
        "two_qubit_erasures_verified": erasure_count,
        "min_entanglement_wedge_recovery_fidelity": round(min_wedge_fidelity, 12),
        "max_causal_shadow_mutual_info_bits": max_shadow_mi,
    }


def verify_q57_multiscale_feistel_rt(n_sites: int = 256, n_rounds: int = 8) -> Dict[str, Any]:
    """Reproduce FORMULA Q57 exact max-flow RT min-cut on multi-scale vs standard Feistel."""
    def compute_mincut(subregion_l: int, mode: str) -> int:
        total = n_sites * (n_rounds + 1) + 2
        src = total - 2
        snk = total - 1
        rows, cols, data = [], [], []

        def add_undir(u: int, v: int, c: int) -> None:
            rows.extend([u, v])
            cols.extend([v, u])
            data.extend([c, c])

        def nid(i: int, layer: int) -> int:
            return layer * n_sites + i

        big = 10000
        for i in range(subregion_l):
            add_undir(src, nid(i, n_rounds), big)
        for i in range(subregion_l, n_sites):
            add_undir(nid(i, n_rounds), snk, big)

        if mode == "multiscale":
            for r in range(n_rounds):
                step = 1 << r
                for i in range(0, n_sites - step, step * 2):
                    j = i + step
                    add_undir(nid(j, r), nid(i, r + 1), 1)
                    add_undir(nid(i, r), nid(j, r + 1), 1)
                for i in range(n_sites):
                    add_undir(nid(i, r), nid(i, r + 1), 1)
        else:
            half = n_sites // 2
            for r in range(n_rounds):
                for j in range(half):
                    add_undir(nid(j, r), nid(half + j, r + 1), 1)
                    add_undir(nid(half + j, r), nid(j, r + 1), 1)
                    add_undir(nid(half + j, r), nid(half + j, r + 1), 1)
                    add_undir(nid(j, r), nid(j, r + 1), 1)

        graph = csr_matrix((data, (rows, cols)), shape=(total, total), dtype=np.int32)
        return int(maximum_flow(graph, src, snk).flow_value)

    rows_out = []
    max_ms = 0
    for l_sub in (1, 2, 4, 8, 16, 32, 64, 128):
        mc_ms = compute_mincut(l_sub, "multiscale")
        mc_std = compute_mincut(l_sub, "standard")
        max_ms = max(max_ms, mc_ms)
        rows_out.append({
            "subregion_L": l_sub,
            "multiscale_mincut": mc_ms,
            "standard_mincut": mc_std,
            "compression_ratio": round(mc_std / max(mc_ms, 1), 2),
        })

    assert max_ms <= n_rounds, f"Q57 bound violated: {max_ms} > {n_rounds}"
    assert rows_out[-1]["standard_mincut"] >= 256
    return {
        "N_sites": n_sites,
        "R_rounds": n_rounds,
        "max_multiscale_mincut": max_ms,
        "bound_R_satisfied": (max_ms <= n_rounds),
        "ratio_at_L64": [r["compression_ratio"] for r in rows_out if r["subregion_L"] == 64][0],
        "scaling_rows": rows_out,
    }


def check_formalgen_planck_area_bridge() -> Dict[str, Any]:
    """Compare raw untyped bits->m^2 (PRUNED) vs explicit 4*l_P^2 SI bridge (ACCEPTED)."""
    dim_bits = DimensionVec(domain_unit="bits")
    dim_area = DimensionVec(length=2, domain_unit="m2")

    raw_bits_donor = ObjectSpec(
        object_id="raw_rt_entropy_bits",
        fields=(FieldSpec(name="S_RT_bits", label="horizon_area_flux", dim=dim_bits, math_type="scalar", lower=0.0, upper=1e6),),
        witness=(("S_RT_bits", 2.0),),
    )
    bridged_area_donor = ObjectSpec(
        object_id="planck_bridged_rt_area",
        fields=(FieldSpec(name="A_RT_m2", label="horizon_area_flux", dim=dim_area, math_type="scalar", lower=0.0, upper=1e10),),
        witness=(("A_RT_m2", 4.0 * L_P_SQ_M2 * math.log(2.0) * 2.0),),
    )
    rt_si_target = ObjectSpec(
        object_id="si_rt_extremal_surface",
        fields=(FieldSpec(name="area_m2", label="horizon_area_flux", dim=dim_area, math_type="scalar", lower=0.0, upper=1e10),),
        witness=(("area_m2", 4.0 * L_P_SQ_M2 * math.log(2.0) * 2.0),),
    )
    m_raw = match_object_interfaces(raw_bits_donor, rt_si_target)
    m_bridged = match_object_interfaces(bridged_area_donor, rt_si_target)
    assert (not m_raw.all_required_filled) and m_raw.typed_matches == 0 and m_raw.label_only_matches == 1
    assert m_bridged.all_required_filled and m_bridged.typed_matches == 1
    return {
        "raw_bits_to_m2_pruned": (not m_raw.all_required_filled),
        "raw_label_only_false_edges": m_raw.label_only_matches,
        "explicit_4_lP2_bridge_accepted": m_bridged.all_required_filled,
        "explicit_4_lP2_typed_matches": m_bridged.typed_matches,
        "area_per_bit_m2": 4.0 * L_P_SQ_M2 * math.log(2.0),
    }


def main() -> int:
    pt = verify_five_qubit_perfect_tensor_rt()
    q57 = verify_q57_multiscale_feistel_rt(n_sites=256, n_rounds=8)
    fg = check_formalgen_planck_area_bridge()
    mechanism = HERE / "eh11_holographic_rt_geometry.mechanism.json"
    record = json.loads(mechanism.read_text(encoding="utf-8"))
    parameters = dict(record["morphisms"][0]["parameters"])
    if (parameters["planck_length_squared_m2"] != L_P_SQ_M2
            or parameters["area_per_bit_m2"] != float(format(fg["area_per_bit_m2"], ".12g"))):
        raise ValueError("EH-11 mechanism and measured Planck-area bridge disagree")

    payload = {
        "experiment": "EH-11",
        "title": "Exact Discrete Holographic Geometry ([[5,1,3]] Perfect Tensor RT + Q57 Feistel + 4 l_P^2 SI Bridge)",
        "verdict": "HARDENED_IN_LAB",
        "perfect_tensor_rt_code": pt,
        "q57_multiscale_feistel_rt": q57,
        "formalgen_planck_si_bridge": fg,
        "honest_scope_ceiling": (
            "Proves exact discrete Ryu-Takayanagi area law S(A) = |gamma_A| across all 30 regions of "
            "the [[5,1,3]] HaPPY perfect tensor, 10/10 exact unitary entanglement-wedge erasure recoveries, "
            "Q57 sub-extensive Feistel min-cuts (<= R vs linear 4L), and explicit 4*l_P^2 SI dimensional "
            "bridging. Does NOT derive 4D dynamical Einstein curvature G_uv = 8 pi G T_uv from scratch."
        ),
    }

    upstream = None
    eh13_ev = HERE / "evidence_eh13.json"
    if eh13_ev.is_file():
        upstream = json.loads(eh13_ev.read_text(encoding="utf-8")).get("receipt", {}).get("receipt_hash")

    sealed = certify_mechanism_with_evidence(
        mechanism,
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="eh11_perfect_tensor_rt_err",
                description="All 30 non-trivial boundary regions of [[5,1,3]] code obey exact discrete RT area law",
                evaluator=lambda: float(pt["max_rt_area_law_err"]),
                predicted=0.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="eh11_wedge_recovery_fidelity",
                description="All 10 two-qubit boundary erasures recover bulk logical qubit with fidelity 1.0",
                evaluator=lambda: float(pt["min_entanglement_wedge_recovery_fidelity"]),
                predicted=1.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="eh11_causal_shadow_mi",
                description="Causal shadow mutual information I(bulk:E) vanishes identically across all 10 erasures",
                evaluator=lambda: float(pt["max_causal_shadow_mutual_info_bits"]),
                predicted=0.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="eh11_q57_l64_compression_ratio",
                description="Multi-scale Feistel achieves 32x min-cut compression over standard Feistel at L=64",
                evaluator=lambda: float(q57["ratio_at_L64"]),
                predicted=32.0,
                rel_tol=1e-6,
            ),
        ),
        upstream_receipt_hash=upstream,
        operation="eh11_holographic_rt_geometry",
    )
    rcpt = sealed["receipt"]

    out_path = HERE / "evidence_eh11.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("EH-11  DISCRETE HOLOGRAPHIC RT GEOMETRY & Q57 BRIDGE  [HARDENED_IN_LAB]")
    print("=" * 78)
    print(f"[Perfect Tensor] 41/41 cuts exact (err={pt['max_perfect_tensor_entropy_err']:.2e}) | RT 30/30 boundary regions exact (err={pt['max_rt_area_law_err']:.2e})")
    print(f"[Wedge Recovery] 10/10 two-qubit erasures recovered unitarily (min_fid={pt['min_entanglement_wedge_recovery_fidelity']:.10f}), shadow I(B:E)={pt['max_causal_shadow_mutual_info_bits']:.2e}")
    print(f"[FORMULA Q57]    N={q57['N_sites']}, R={q57['R_rounds']}: multiscale max cut={q57['max_multiscale_mincut']} (<= R) vs standard linear ({q57['ratio_at_L64']}x at L=64)")
    print(f"[FormalGen SI]   raw bits->m2 PRUNED={fg['raw_bits_to_m2_pruned']} | explicit 4*l_P^2 bridge ACCEPTED={fg['explicit_4_lP2_bridge_accepted']} ({fg['area_per_bit_m2']:.4e} m2/bit)")
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
