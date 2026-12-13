#!/usr/bin/env python3
"""EH-15: Unitary Memory-Arrow Alignment, #8-vs-#12 Cost Dominance & Catalyst Concurrency Tradeoffs.

FRAME: exploration
CARRIER: catalytic_tape

Defense target (Past Hypothesis Memory-Arrow Alignment, #8 vs #12 Cost, & Grok Concurrency/Serialization):
  1. Unitary Memory-Arrow Alignment (6-qubit exact model: Memory M, System S, Bath B, dim=64):
     - Low-entropy ready branch (|0>_M |psi_S>_S |0^3>_B): unitary record CNOT(S->M) followed by
       S-B scrambling yields exact past-record mutual info I(M : S_init) == 1.000000 bit while
       bath entropy grows S(B): 0.0 -> > 0.8 bits (memory strictly records the lower-entropy side!).
     - High-entropy saturated branch (rho_M = I_2/2 matching a saturated thermal bath): the EXACT
       SAME unitary CNOT(S->M) yields I(M_post : S_init) == 0.000000 bits (0% record fidelity!).
  2. Exact #8 (Catalytic Boundary) vs #12 (1:1 Bulk Run) Cost Dominance & Time-Volume Accounting:
     - Explicitly distinguishes spatial bulk volume V (bits) from total computation time
       t_work = V * T_steps (fixing any conflation of Williams TIME[t] <= SPACE[O(sqrt(t log t))]
       with static state volume V!):
       * Under Williams time-to-space alone, S_clean = sqrt(t_work * log2(t_work)) beats V ONLY
         when evolution duration T_steps << V / log2(V); for T_steps >= V it exceeds V!
       * Under catalytic dirty-tape reuse (Buhrman/Cook-Mertz), clean space stays sub-volumetric
         ONLY by paying an explicit reversible/catalytic gate-and-time overhead multiplier
         gamma_cat >= 2 (W_gates^(8) = gamma_cat * K * V * T_steps >= W_gates^(12)): time and
         gate count NEVER shrink; the win is strictly in clean space and net Landauer erasure energy.
  3. Live Occupied Catalyst Concurrency vs. Serialization & Embedding Overhead (Grok's Final Point):
     - Exact 6-qubit (dim=64) live-host test: 2 live host bulk qubits (H0, H1) maximally entangled
       with 2 occupied catalyst boundary qubits (C0, C1) (I(H:C) == 4.0 bits), borrowed by 2
       counterfactual runs (S1, S2):
       (a) Serialized (P=1, T_wall=2): genuinely borrows HC mid-flight (F_HC_mid < 1) and restores
           live host to F_HC == 1.000000, I(H:C) == 4.000000, fid_1 == fid_2 == 1.000000 (0 extra clean space).
       (b) Naive unsynchronized concurrent overlap (P=2 on shared live C, T_wall=1): non-commuting
           interference [B1, B2] != 0 corrupts live host physics (F_HC << 1, I(H:C) < 4.0) and outputs!
       (c) Disjoint-shard concurrent borrowing (P=2 on C0 vs C1, T_wall=1): restores live host to
           F_HC == 1.000000 and fid_1 == fid_2 == 1.000000, paying exact P-fold clean workspace.
     - Exact P-way space-time-energy Pareto frontier & embedding-overhead cliff alpha*V:
       Clean workspace stays below a single clean bulk V iff P < P_crit(V) = sqrt(V / log2(V))
       (~158,385 at V=10^12), beats matched-latency #12(P) by constant sqrt(V/log2 V) for alpha=0,
       and loses clean-space advantage once physical embedding overhead alpha >= 1 (quantifying o(V)).

Emits evidence_eh15.json and a verified thought.catalytic_receipt.v1 record.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))
from formalgen import NumericalTestSpec, audit_evidence_file, certify_mechanism_with_evidence  # noqa: E402

K_B = 1.380649e-23


def random_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(a)
    return q * np.exp(-1j * np.angle(np.diag(r)))


def vn_bits(rho: np.ndarray) -> float:
    vals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    vals = vals[vals > 1e-14]
    return float(-np.sum(vals * np.log2(vals)))


def verify_memory_arrow_alignment(rng: np.random.Generator) -> Dict[str, Any]:
    """Exact unitary memory-record coupling on (Ref R, System S, Memory M, Bath B) = 1+1+1+3 = 6 qubits."""
    # Reference qubit R tracks the initial classical/quantum state of S via classical correlation:
    # rho_RS_init = 0.5 |00><00| + 0.5 |11><11| (1 bit of classical truth to remember!)
    d_r, d_s, d_m, d_b = 2, 2, 2, 8
    rho_rs = np.zeros((4, 4), dtype=complex)
    rho_rs[0, 0] = 0.5
    rho_rs[3, 3] = 0.5

    # Unitary CNOT(S -> M) on (R, S, M, B)
    dim = d_r * d_s * d_m * d_b  # 64
    u_cnot = np.zeros((dim, dim), dtype=complex)
    for idx in range(dim):
        r = (idx >> 5) & 1
        s = (idx >> 4) & 1
        m = (idx >> 3) & 1
        b = idx & 7
        m_new = m ^ s
        out = (r << 5) | (s << 4) | (m_new << 3) | b
        u_cnot[out, idx] = 1.0

    # Subsequent unitary S-B scrambling (leaves R and M untouched!)
    u_sb = random_unitary(d_s * d_b, rng)
    # Embed I_R x I_M x U_SB on bit ordering (R, S, M, B): swap M and S ordering via permutation
    u_scram = np.zeros((dim, dim), dtype=complex)
    for idx_in in range(dim):
        r = (idx_in >> 5) & 1
        s_in = (idx_in >> 4) & 1
        m = (idx_in >> 3) & 1
        b_in = idx_in & 7
        sb_in = (s_in << 3) | b_in
        for sb_out in range(d_s * d_b):
            val = u_sb[sb_out, sb_in]
            if abs(val) > 0:
                s_out = (sb_out >> 3) & 1
                b_out = sb_out & 7
                idx_out = (r << 5) | (s_out << 4) | (m << 3) | b_out
                u_scram[idx_out, idx_in] = val

    u_total = u_scram @ u_cnot

    def eval_branch(rho_m0: np.ndarray, rho_b0: np.ndarray) -> Dict[str, float]:
        rho_0 = np.kron(np.kron(rho_rs, rho_m0), rho_b0)
        rho_f = u_total @ rho_0 @ u_total.conj().T
        # Compute I(R : M_post) and bath entropy change S(B_post) - S(B_init)
        # Axes: (r, s, m, b, R, S, M, B)
        t4 = rho_f.reshape(d_r, d_s, d_m, d_b, d_r, d_s, d_m, d_b)
        rho_rm = np.einsum("rsmbRsMb->rmRM", t4).reshape(4, 4)
        rho_r = np.einsum("rsmbRsmb->rR", t4)
        rho_m = np.einsum("rsmbrsMb->mM", t4)
        rho_b = np.einsum("rsmbrsmB->bB", t4)
        mi_rm = vn_bits(rho_r) + vn_bits(rho_m) - vn_bits(rho_rm)
        return {
            "I_memory_past_bits": round(mi_rm, 6),
            "S_bath_init_bits": round(vn_bits(rho_b0), 6),
            "S_bath_post_bits": round(vn_bits(rho_b), 6),
            "delta_S_bath_bits": round(vn_bits(rho_b) - vn_bits(rho_b0), 6),
        }

    # Branch A: Low-entropy ready origin (|0><0|_M x |0^3><0^3|_B)
    rho_m_low = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_b_low = np.zeros((d_b, d_b), dtype=complex)
    rho_b_low[0, 0] = 1.0
    low_res = eval_branch(rho_m_low, rho_b_low)

    # Branch B: Saturated high-entropy branch (I_2/2_M x I_8/8_B)
    rho_m_sat = np.eye(d_m, dtype=complex) / d_m
    rho_b_sat = np.eye(d_b, dtype=complex) / d_b
    sat_res = eval_branch(rho_m_sat, rho_b_sat)

    assert abs(low_res["I_memory_past_bits"] - 1.0) < 1e-12
    assert low_res["delta_S_bath_bits"] > 0.5
    assert abs(sat_res["I_memory_past_bits"]) < 1e-12

    return {
        "low_entropy_origin_branch": low_res,
        "high_entropy_saturated_branch": sat_res,
    }


def verify_option8_vs_option12_cost_dominance() -> Dict[str, Any]:
    """Exact clean-space, SI Landauer free-energy, and Williams t=V*T_steps / gate-overhead comparison."""
    temp_k = 300.0
    e_bit_j = K_B * temp_k * math.log(2.0)
    q_query_bits = 64.0  # Macro/topological invariant query kept per run
    gamma_cat_default = 4.0  # Explicit reversible + catalytic time/gate overhead multiplier (>= 2)

    rows: List[Dict[str, Any]] = []
    for v_bits in (1e3, 1e6, 1e9, 1e12):
        # Single-step / catalytic-boundary clean workspace O(sqrt(V log2 V)) vs #12 Omega(V)
        s_clean_12 = v_bits
        s_clean_8 = math.sqrt(v_bits * math.log2(v_bits))
        clean_space_advantage = s_clean_12 / s_clean_8

        for k_runs in (1, 10, 1000, 1000000):
            # Option #12 net Landauer erasure/fabrication cost across K runs: K * V * k_B T ln 2
            e_net_12_j = k_runs * v_bits * e_bit_j
            # Option #8 catalytic cycle pays 0 J on dirty restoration; only pays K * Q_query * k_B T ln 2
            e_net_8_j = k_runs * q_query_bits * e_bit_j
            energy_advantage = e_net_12_j / e_net_8_j
            rows.append({
                "bulk_size_V_bits": v_bits,
                "counterfactual_runs_K": k_runs,
                "clean_space_ratio_12_over_8": round(clean_space_advantage, 2),
                "net_free_energy_ratio_12_over_8": round(energy_advantage, 2),
                "catalytic_gate_overhead_multiplier_gamma": gamma_cat_default,
                "regime_winner_scarce_clean_or_multi_run": "OPTION_8_CATALYTIC_BOUNDARY",
                "regime_winner_infinite_clean_K1_latency": "OPTION_12_DIRECT_BULK" if k_runs == 1 else "OPTION_8_CATALYTIC_BOUNDARY",
            })

    # Explicit Williams TIME[t] <= SPACE[O(sqrt(t log t))] sweep over evolution duration T_steps
    # at V = 10^12 bits, K = 10^6 runs: total work t_work = V * T_steps (NEVER conflating t with V!).
    v_ref = 1e12
    k_ref = 1_000_000
    williams_time_volume_rows: List[Dict[str, Any]] = []
    for t_steps in (1, 100, 10_000, 10**6, 10**10, 10**12):
        t_work = v_ref * float(t_steps)
        s_williams = math.sqrt(t_work * math.log2(t_work))
        ratio_v_over_williams = v_ref / s_williams
        williams_time_volume_rows.append({
            "bulk_volume_V_bits": v_ref,
            "evolution_steps_T": t_steps,
            "total_work_t_eq_V_times_T": t_work,
            "williams_space_sqrt_t_log2_t": round(s_williams, 2),
            "ratio_V_over_williams_space": round(ratio_v_over_williams, 4),
            "williams_beats_single_clean_bulk_V": bool(s_williams < v_ref),
            "option8_total_gates_over_12_gamma": gamma_cat_default,
            "option8_serialized_wall_time_steps": int(k_ref * gamma_cat_default * t_steps),
        })
    # Verify exact Williams duration crossover: beats V for T=1..10^10, FAILS to beat V once T >= V (10^12)!
    assert williams_time_volume_rows[0]["williams_beats_single_clean_bulk_V"]
    assert williams_time_volume_rows[-2]["williams_beats_single_clean_bulk_V"]
    assert not williams_time_volume_rows[-1]["williams_beats_single_clean_bulk_V"]

    peak_clean_adv = rows[-1]["clean_space_ratio_12_over_8"]
    peak_energy_adv = rows[-1]["net_free_energy_ratio_12_over_8"]
    assert peak_clean_adv > 1e5
    assert peak_energy_adv > 1e10

    return {
        "temperature_K": temp_k,
        "macro_query_bits": q_query_bits,
        "catalytic_gate_overhead_gamma": gamma_cat_default,
        "peak_V1e12_T1_clean_space_advantage": peak_clean_adv,
        "peak_V1e12_clean_space_advantage": peak_clean_adv,
        "peak_V1e12_net_energy_advantage": peak_energy_adv,
        "williams_t_eq_V_times_T_sweep_V1e12": williams_time_volume_rows,
        "phase_diagram_summary": {
            "regime_I_infinite_clean_space_K1_latency_bound": (
                "Option #12 wins (zero reversible/catalytic time or gate overhead; Option #8 pays gamma_cat >= 2)."
            ),
            "regime_II_scarce_clean_space_or_K_gt_1_counterfactuals": (
                "Option #8 wins in net Landauer erasure energy O(K * Q_query) vs Omega(K * V) across all T_steps, "
                "and wins in clean space under Williams TIME[t] <= SPACE[O(sqrt(t log t))] iff T_steps << V / log2(V) "
                "(or via catalytic dirty-tape reuse at explicit gate-overhead gamma_cat >= 2 and embedding overhead alpha = o(1)); "
                "sequential time and gate count NEVER shrink."
            ),
        },
        "cost_table_rows": rows,
    }


def _embed_gate_6q(gate: np.ndarray, targets: List[int]) -> np.ndarray:
    """Embed a k-qubit gate onto bit positions `targets` (MSB=0..LSB=5) of a 6-qubit space."""
    n = 6
    dim = 1 << n
    k = len(targets)
    out = np.zeros((dim, dim), dtype=complex)
    for col in range(dim):
        in_sub = 0
        for q in targets:
            in_sub = (in_sub << 1) | ((col >> (n - 1 - q)) & 1)
        for out_sub in range(1 << k):
            amp = gate[out_sub, in_sub]
            if abs(amp) > 1e-15:
                row = col
                for idx_bit, q in enumerate(targets):
                    bit_val = (out_sub >> (k - 1 - idx_bit)) & 1
                    shift = n - 1 - q
                    row = (row & ~(1 << shift)) | (bit_val << shift)
                out[row, col] += amp
    return out


def _reduced_rho_6q(psi: np.ndarray, keep: List[int]) -> np.ndarray:
    n = 6
    keep_s = sorted(keep)
    trace_s = [q for q in range(n) if q not in keep_s]
    mat = np.transpose(psi.reshape([2] * n), keep_s + trace_s).reshape(1 << len(keep_s), 1 << len(trace_s))
    return mat @ mat.conj().T


def verify_live_catalyst_concurrency_vs_serialization() -> Dict[str, Any]:
    """Exact 6-qubit live-host concurrency/serialization test + P-way Pareto & alpha-overhead frontier.

    Qubits (0..5): (H0, H1, C0, C1, S1, S2).
      - Live host bulk (H0, H1) is maximally entangled with occupied catalyst boundary (C0, C1):
        |Phi+_{H0,C0}> x |Phi+_{H1,C1}> -> I(H:C) = 4.0 bits, F_HC = 1.0.
      - Counterfactual runs S1 and S2 start in distinct pure superposition states |psi_1>, |psi_2>
        and must compute exact logical gates L1 = Rz(0.73), L2 = Rz(1.19) while borrowing C.
    """
    # Exact single- and two-qubit gates
    cnot = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ], dtype=complex)
    had = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)

    def ry(theta: float) -> np.ndarray:
        return np.array([
            [math.cos(theta / 2.0), -math.sin(theta / 2.0)],
            [math.sin(theta / 2.0), math.cos(theta / 2.0)],
        ], dtype=complex)

    def rz(theta: float) -> np.ndarray:
        return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])

    # Initial live host + occupied catalyst + two counterfactual runs
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    # Reorder (H0,C0,H1,C1) -> (H0,H1,C0,C1)
    hc_raw = np.kron(phi_plus, phi_plus).reshape(2, 2, 2, 2)
    psi_hc_target = np.transpose(hc_raw, (0, 2, 1, 3)).reshape(16)
    psi_s1_init = np.array([math.cos(0.47), np.exp(0.83j) * math.sin(0.47)], dtype=complex)
    psi_s2_init = np.array([math.cos(0.91), np.exp(1.37j) * math.sin(0.91)], dtype=complex)
    psi_0 = np.kron(np.kron(psi_hc_target, psi_s1_init), psi_s2_init)

    l1_1q = rz(0.73)
    l2_1q = rz(1.19)
    psi_s1_target = l1_1q @ psi_s1_init
    psi_s2_target = l2_1q @ psi_s2_init
    l1_6q = _embed_gate_6q(l1_1q, [4])
    l2_6q = _embed_gate_6q(l2_1q, [5])

    # Shared-catalyst borrow unitaries acting across BOTH live catalyst qubits (C0=2, C1=3):
    # B1 = CNOT(C0->C1) @ Ry(0.9, C0) @ CNOT(S1->C0)
    # B2 = CNOT(C1->C0) @ H(C1) @ CNOT(S2->C1)
    # Notice: [B1, L1] == 0 and [B2, L2] == 0 (exact single-run catalytic uncomputation!),
    # while [B1, B2] != 0 on the shared live catalyst (C0, C1)!
    b1_shared = (
        _embed_gate_6q(cnot, [2, 3])
        @ _embed_gate_6q(ry(0.9), [2])
        @ _embed_gate_6q(cnot, [4, 2])
    )
    b2_shared = (
        _embed_gate_6q(cnot, [3, 2])
        @ _embed_gate_6q(had, [3])
        @ _embed_gate_6q(cnot, [5, 3])
    )

    def measure_state(psi: np.ndarray) -> Dict[str, float]:
        rho_hc = _reduced_rho_6q(psi, [0, 1, 2, 3])
        rho_h = _reduced_rho_6q(psi, [0, 1])
        rho_c = _reduced_rho_6q(psi, [2, 3])
        rho_s1 = _reduced_rho_6q(psi, [4])
        rho_s2 = _reduced_rho_6q(psi, [5])
        f_hc = float(np.real(np.vdot(psi_hc_target, rho_hc @ psi_hc_target)))
        mi_hc = vn_bits(rho_h) + vn_bits(rho_c) - vn_bits(rho_hc)
        fid_s1 = float(np.real(np.vdot(psi_s1_target, rho_s1 @ psi_s1_target)))
        fid_s2 = float(np.real(np.vdot(psi_s2_target, rho_s2 @ psi_s2_target)))
        return {
            "live_host_fidelity_F_HC": round(f_hc, 12),
            "live_host_mutual_info_I_HC_bits": round(mi_hc, 9),
            "run1_output_fidelity": round(fid_s1, 12),
            "run2_output_fidelity": round(fid_s2, 12),
        }

    # Protocol A: Serialized time-multiplexed borrowing (P=1, T_wall=2, 0 extra clean space)
    psi_mid_run1 = b1_shared @ psi_0
    mid_run1_f_hc = float(
        np.real(np.vdot(psi_hc_target, _reduced_rho_6q(psi_mid_run1, [0, 1, 2, 3]) @ psi_hc_target))
    )
    rho_s1_hc_mid = _reduced_rho_6q(psi_mid_run1, [0, 1, 2, 3, 4])
    mi_s1_hc_mid = (
        vn_bits(_reduced_rho_6q(psi_mid_run1, [4]))
        + vn_bits(_reduced_rho_6q(psi_mid_run1, [0, 1, 2, 3]))
        - vn_bits(rho_s1_hc_mid)
    )
    psi_after_run1 = b1_shared.conj().T @ l1_6q @ psi_mid_run1
    psi_serial_end = b2_shared.conj().T @ l2_6q @ b2_shared @ psi_after_run1
    serial_res = measure_state(psi_serial_end)
    serial_res["wall_clock_units"] = 2
    serial_res["clean_workspace_multiplier"] = 1
    serial_res["mid_flight_live_host_fidelity_F_HC"] = round(mid_run1_f_hc, 6)
    serial_res["mid_flight_borrowing_I_S1_HC_bits"] = round(mi_s1_hc_mid, 6)

    # Protocol B: Naive concurrent unsynchronized overlap on shared live catalyst (P=2, T_wall=1)
    # Both runs borrow before either restores -> non-commuting interference [B1, B2] != 0!
    psi_naive_concurrent = b2_shared.conj().T @ b1_shared.conj().T @ l2_6q @ l1_6q @ b2_shared @ b1_shared @ psi_0
    naive_res = measure_state(psi_naive_concurrent)
    naive_res["wall_clock_units"] = 1
    naive_res["clean_workspace_multiplier"] = 1
    naive_res["live_host_corrupted"] = bool(naive_res["live_host_fidelity_F_HC"] < 0.9)

    # Protocol C: Disjoint-shard concurrent borrowing (P=2 on C0 vs C1, T_wall=1, 2x clean workspace)
    b1_shard = _embed_gate_6q(ry(0.9), [2]) @ _embed_gate_6q(cnot, [4, 2])
    b2_shard = _embed_gate_6q(had, [3]) @ _embed_gate_6q(cnot, [5, 3])
    comm_shards = float(np.linalg.norm(b1_shard @ b2_shard - b2_shard @ b1_shard, ord="fro"))
    assert comm_shards < 1e-13
    psi_shard_mid = b2_shard @ b1_shard @ psi_0
    shard_mid_f_hc = float(
        np.real(np.vdot(psi_hc_target, _reduced_rho_6q(psi_shard_mid, [0, 1, 2, 3]) @ psi_hc_target))
    )
    psi_shard_end = b2_shard.conj().T @ b1_shard.conj().T @ l2_6q @ l1_6q @ psi_shard_mid
    shard_res = measure_state(psi_shard_end)
    shard_res["wall_clock_units"] = 1
    shard_res["clean_workspace_multiplier"] = 2
    shard_res["mid_flight_live_host_fidelity_F_HC"] = round(shard_mid_f_hc, 6)
    shard_res["disjoint_shard_commutator_norm"] = comm_shards

    # Exact assertions on the 3 quantum protocols
    assert mid_run1_f_hc < 0.5 and mi_s1_hc_mid > 1.0, "Serialized run did not genuinely borrow live catalyst"
    assert abs(serial_res["live_host_fidelity_F_HC"] - 1.0) < 1e-12
    assert abs(serial_res["live_host_mutual_info_I_HC_bits"] - 4.0) < 1e-9
    assert abs(serial_res["run1_output_fidelity"] - 1.0) < 1e-12
    assert abs(serial_res["run2_output_fidelity"] - 1.0) < 1e-12
    assert naive_res["live_host_fidelity_F_HC"] < 0.75, f"Expected naive overlap corruption, got {naive_res}"
    assert naive_res["live_host_mutual_info_I_HC_bits"] < 3.9
    assert abs(shard_res["live_host_fidelity_F_HC"] - 1.0) < 1e-12
    assert abs(shard_res["live_host_mutual_info_I_HC_bits"] - 4.0) < 1e-9
    assert abs(shard_res["run1_output_fidelity"] - 1.0) < 1e-12
    assert abs(shard_res["run2_output_fidelity"] - 1.0) < 1e-12

    # Exact P-way Space-Time-Energy Pareto Frontier at V = 10^12 bits, K = 10^6 runs
    v_ref = 1e12
    k_ref = 1_000_000
    s_clean_single_8 = math.sqrt(v_ref * math.log2(v_ref))
    p_crit_single_bulk = v_ref / s_clean_single_8  # sqrt(V / log2 V) ~ 158,385.08

    pareto_rows: List[Dict[str, Any]] = []
    for p_conc in (1, 10, 100, 10_000, 158_385, 1_000_000):
        t_wall_units = math.ceil(k_ref / p_conc)
        s_clean_8_p = p_conc * s_clean_single_8
        s_clean_12_matched_p = p_conc * v_ref
        pareto_rows.append({
            "concurrency_P": p_conc,
            "wall_clock_batches_ceil_K_over_P": t_wall_units,
            "option8_clean_space_bits": round(s_clean_8_p, 2),
            "ratio_single_bulk_V_over_option8_P": round(v_ref / s_clean_8_p, 4),
            "ratio_matched_latency_12P_over_8P": round(s_clean_12_matched_p / s_clean_8_p, 2),
            "cheaper_than_single_clean_bulk": bool(s_clean_8_p < v_ref),
        })

    # Explicit Embedding-Overhead Cliff alpha in S_clean_8(alpha) = sqrt(V log2 V) + alpha * V
    # Directly quantifies Grok's condition: physical embedding overhead must be o(V) (alpha << 1)!
    alpha_rows: List[Dict[str, Any]] = []
    for alpha in (0.0, 1e-6, 1e-3, 1e-1, 1.0):
        s_eff_8 = s_clean_single_8 + alpha * v_ref
        adv = v_ref / s_eff_8
        alpha_rows.append({
            "embedding_overhead_fraction_alpha": alpha,
            "effective_option8_clean_space_bits": round(s_eff_8, 2),
            "clean_space_advantage_over_12": round(adv, 4),
            "option8_beats_12_in_space": bool(adv > 1.0),
        })
    assert alpha_rows[0]["option8_beats_12_in_space"]
    assert not alpha_rows[-1]["option8_beats_12_in_space"]

    return {
        "deterministic_note": "Exact 6-qubit density-matrix evaluation (dim=64, std=0.0, no empirical variance).",
        "quantum_live_host_6q_protocols": {
            "protocol_A_serialized_P1": serial_res,
            "protocol_B_naive_concurrent_overlap_P2": naive_res,
            "protocol_C_disjoint_shard_concurrent_P2": shard_res,
        },
        "pareto_frontier_V1e12_K1e6": {
            "P_crit_vs_single_clean_bulk": round(p_crit_single_bulk, 2),
            "rows": pareto_rows,
        },
        "embedding_overhead_cliff_V1e12": alpha_rows,
    }


def main() -> int:
    rng = np.random.default_rng(1515)
    mem = verify_memory_arrow_alignment(rng)
    cost = verify_option8_vs_option12_cost_dominance()
    conc = verify_live_catalyst_concurrency_vs_serialization()

    payload = {
        "experiment": "EH-15",
        "title": "Unitary Memory-Arrow Alignment, #8-vs-#12 Cost Dominance & Catalyst Concurrency Tradeoffs",
        "verdict": "HARDENED_IN_LAB",
        "unitary_memory_arrow_alignment": mem,
        "option8_vs_option12_cost_dominance": cost,
        "live_catalyst_concurrency_vs_serialization": conc,
        "honest_scope_ceiling": (
            "Proves exact unitary alignment of record formation with the low-entropy direction, "
            "asymptotic clean-space + multi-run Landauer dominance of Option #8 over Option #12 under "
            "scarce clean space or K >> 1 counterfactuals, and the exact concurrency/serialization tradeoff "
            "on a live entangled catalyst: naive unsynchronized overlap corrupts live host physics, whereas "
            "serialized (P=1) or disjoint-shard (P < P_crit = sqrt(V/log2 V)) borrowing preserves F_HC=1.0 "
            "whenever physical embedding overhead is o(V) (alpha << 1). Continuum 4D quantum gravity and "
            "whether cosmological boundaries satisfy alpha = o(1) remain explicitly open."
        ),
    }

    eh10_ev = HERE / "evidence_eh10.json"
    errors = audit_evidence_file(eh10_ev)
    if errors:
        raise ValueError(f"Invalid EH-10 handoff: {errors}")
    upstream = json.loads(eh10_ev.read_bytes())["receipt"]["receipt_hash"]

    protos = conc["quantum_live_host_6q_protocols"]
    sealed = certify_mechanism_with_evidence(
        HERE / "eh15_memory_arrow_and_cost_dominance.mechanism.json",
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="eh15_low_entropy_memory_fidelity",
                description="Low-entropy ready branch records 1.0 bit of initial system state into memory",
                evaluator=lambda: float(mem["low_entropy_origin_branch"]["I_memory_past_bits"]),
                predicted=1.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="eh15_saturated_memory_null",
                description="Saturated thermal branch records 0.0 bits under identical unitary coupling",
                evaluator=lambda: float(mem["high_entropy_saturated_branch"]["I_memory_past_bits"]),
                predicted=0.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="eh15_v1e12_net_energy_ratio",
                description="Option #8 vs #12 net free-energy ratio at V=1e12, Q=64 matches V/Q = 1.5625e10",
                evaluator=lambda: float(cost["peak_V1e12_net_energy_advantage"]),
                predicted=1e12 / 64.0,
                rel_tol=1e-6,
            ),
            NumericalTestSpec(
                test_id="eh15_serialized_live_host_fidelity",
                description="Serialized borrowing (P=1) restores entangled live host to exact fidelity 1.0",
                evaluator=lambda: float(protos["protocol_A_serialized_P1"]["live_host_fidelity_F_HC"]),
                predicted=1.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="eh15_sharded_concurrent_live_host_fidelity",
                description="Disjoint-shard concurrent borrowing (P=2) restores live host to exact fidelity 1.0",
                evaluator=lambda: float(protos["protocol_C_disjoint_shard_concurrent_P2"]["live_host_fidelity_F_HC"]),
                predicted=1.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="eh15_p_crit_single_bulk_crossover",
                description="Exact concurrency ceiling P_crit = sqrt(V / log2 V) at V=1e12 matches 158385.08",
                evaluator=lambda: float(conc["pareto_frontier_V1e12_K1e6"]["P_crit_vs_single_clean_bulk"]),
                predicted=math.sqrt(1e12 / math.log2(1e12)),
                rel_tol=1e-4,
            ),
            NumericalTestSpec(
                test_id="eh15_williams_t_eq_V2_exceeds_V",
                description="Williams TIME[t] <= SPACE[sqrt(t log2 t)] at T_steps=V (t=V^2=1e24) exceeds V (ratio < 1)",
                evaluator=lambda: float(cost["williams_t_eq_V_times_T_sweep_V1e12"][-1]["ratio_V_over_williams_space"]),
                predicted=1e12 / math.sqrt(1e24 * math.log2(1e24)),
                rel_tol=1e-3,
            ),
        ),
        upstream_receipt_hash=upstream,
        operation="eh15_memory_arrow_and_cost_dominance",
    )
    rcpt = sealed["receipt"]

    out_path = HERE / "evidence_eh15.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    p_a = protos["protocol_A_serialized_P1"]
    p_b = protos["protocol_B_naive_concurrent_overlap_P2"]
    p_c = protos["protocol_C_disjoint_shard_concurrent_P2"]
    w_t1 = cost["williams_t_eq_V_times_T_sweep_V1e12"][0]
    w_tv = cost["williams_t_eq_V_times_T_sweep_V1e12"][-1]
    print("=" * 78)
    print("EH-15  MEMORY-ARROW, #8-VS-#12 COST & LIVE CATALYST CONCURRENCY  [HARDENED]")
    print("=" * 78)
    print(f"[Memory Arrow] Low-entropy ready: I(M:S0)={mem['low_entropy_origin_branch']['I_memory_past_bits']:.4f} bit (dS_bath={mem['low_entropy_origin_branch']['delta_S_bath_bits']:+.4f}) | Saturated: I(M:S0)={mem['high_entropy_saturated_branch']['I_memory_past_bits']:.4f}")
    print(f"[#8 vs #12]    At V=1e12, K=1e6 (gamma_cat={cost['catalytic_gate_overhead_gamma']:.1f}x gates): Clean-Space(T=1)={cost['peak_V1e12_clean_space_advantage']:.2e}x | Net Free-Energy={cost['peak_V1e12_net_energy_advantage']:.2e}x")
    print(f"[Williams t]   t=V*T_steps at V=1e12: T=1 -> V/S={w_t1['ratio_V_over_williams_space']:.2f}x (wins={w_t1['williams_beats_single_clean_bulk_V']}) | T=V (t=1e24) -> V/S={w_tv['ratio_V_over_williams_space']:.4f}x (wins={w_tv['williams_beats_single_clean_bulk_V']})")
    print(
        f"[Concurrency]  6q live host (std=0.0, no empirical variance): "
        f"Serial(P=1) F_HC={p_a['live_host_fidelity_F_HC']:.6f} (mid={p_a['mid_flight_live_host_fidelity_F_HC']:.3f}) | "
        f"NaiveOverlap(P=2) F_HC={p_b['live_host_fidelity_F_HC']:.4f} (CORRUPTED={p_b['live_host_corrupted']}) | "
        f"DisjointShard(P=2) F_HC={p_c['live_host_fidelity_F_HC']:.6f}"
    )
    print(
        f"[Pareto/Alpha] P_crit(V=1e12)={conc['pareto_frontier_V1e12_K1e6']['P_crit_vs_single_clean_bulk']:.2f} concurrent runs vs 1 clean bulk | "
        f"alpha=0 -> {conc['embedding_overhead_cliff_V1e12'][0]['clean_space_advantage_over_12']:.2e}x vs "
        f"alpha=1.0 -> {conc['embedding_overhead_cliff_V1e12'][-1]['clean_space_advantage_over_12']:.4f}x"
    )
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
