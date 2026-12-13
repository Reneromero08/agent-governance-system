#!/usr/bin/env python3
"""EH-14: L=256 Critical CFT Continuum Limit (Calabrese-Cardy AdS2 Geodesics & Lorentz Boost K_A).

FRAME: exploration
CARRIER: catalytic_tape

Defense target (Continuum CFT & Emergent Lorentz Boost Symmetry):
  Solve the EXACT ground state of a 256-site critical 1D free-fermion / XX quantum chain
  (Hilbert-space dim = 2^256 ~ 10^77, exact central charge c = 1.0) via Peschel correlation
  matrices C_{ij} = <c_i^dag c_j> (zero Trotter or Monte Carlo error!):
    1. Exact Calabrese-Cardy CFT & AdS_2 Hyperbolic Geodesic Area Law:
         S(l) = (c / 3) * ln((L / pi) * sin(pi * l / L)) + const
       Check the fitted central charge against 1 (within 1%) and R^2 > 0.9999 across
       subregion chord lengths l in {4, 8, 12, 16, 24, 32, 48, 64, 96, 128}.
    2. Emergent Relativistic Bisognano-Wichmann Lorentz Boost Generator:
       Check the commutator on 32 sites. Fit the modular hopping profile and
       low-lying spectrum on 16 sites using 60-digit arithmetic. Both fits
       must have R^2 > 0.995.

These are finite numerical tests on a 256-site free-fermion chain.

Emits evidence_eh14.json and a verified thought.catalytic_receipt.v1 record.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))
from formalgen import NumericalTestSpec, audit_evidence_file, certify_mechanism_with_evidence  # noqa: E402


def build_critical_xx_corr_matrix(n_sites: int = 256) -> np.ndarray:
    """Exact ground-state correlation matrix C_{ij} = <c_i^dag c_j> for periodic half-filled XX chain.

    Anti-periodic boundary conditions (even N=256 -> unique non-degenerate Fermi sea!):
      k_m = (2*pi/N) * (m + 0.5), occupied for |k_m| < pi/2 (exact N/2 modes).
    Closed-form exact element:
      C_{ij} = 0.5 if i == j else sin(pi*(i-j)/2) / (N * sin(pi*(i-j)/N)).
    """
    idx = np.arange(n_sites, dtype=float)
    diff = idx[:, None] - idx[None, :]
    c_mat = np.zeros((n_sites, n_sites), dtype=float)
    mask = diff != 0
    d_nz = diff[mask]
    c_mat[mask] = np.sin(0.5 * math.pi * d_nz) / (n_sites * np.sin(math.pi * d_nz / n_sites))
    np.fill_diagonal(c_mat, 0.5)
    # Sanity check exact projector property C^2 == C (pure global ground state -> S_global == 0!)
    proj_err = float(np.max(np.abs(c_mat @ c_mat - c_mat)))
    assert proj_err < 1e-12, f"Correlation matrix not pure ground state: {proj_err}"
    return c_mat


@mp.workdps(60)
def verify_calabrese_cardy_and_lorentz_boost(n_sites: int = 256) -> Dict[str, Any]:
    c_full = build_critical_xx_corr_matrix(n_sites)

    # 1. Exact Calabrese-Cardy / AdS_2 geodesic entropy across subsystem lengths l
    lengths = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    rows: List[Dict[str, Any]] = []
    chord_logs = []
    entropies = []
    for l_sub in lengths:
        c_sub = c_full[:l_sub, :l_sub]
        eigs = np.linalg.eigvalsh(0.5 * (c_sub + c_sub.T))
        eigs = np.clip(eigs, 1e-15, 1.0 - 1e-15)
        s_nats = float(-np.sum(eigs * np.log(eigs) + (1.0 - eigs) * np.log(1.0 - eigs)))
        chord = (n_sites / math.pi) * math.sin(math.pi * l_sub / n_sites)
        chord_log = math.log(chord)
        chord_logs.append(chord_log)
        entropies.append(s_nats)
        rows.append({
            "subregion_l": l_sub,
            "ads2_chord_log": round(chord_log, 6),
            "S_exact_nats": round(s_nats, 6),
        })

    x_arr = np.array(chord_logs)
    y_arr = np.array(entropies)
    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    c_meas = 3.0 * float(slope)
    pred = slope * x_arr + intercept
    r2_cc = 1.0 - float(np.sum((y_arr - pred) ** 2)) / float(np.sum((y_arr - np.mean(y_arr)) ** 2))

    assert abs(c_meas - 1.0) < 0.01, f"Central charge mismatch: c={c_meas}"
    assert r2_cc > 0.9999, f"Calabrese-Cardy R^2 too low: {r2_cc}"

    # 2. Emergent Relativistic Bisognano-Wichmann Lorentz Boost Generator (Peschel-Eisler exact theorem!):
    #    (a) On interval l = 32 inside L = 256, construct the exact discretized relativistic
    #        Bisognano-Wichmann Lorentz boost operator T_BW with chord hopping envelope:
    #          t_BW(j) = (L / pi) * sin(pi * j / L) * sin(pi * (l - j) / L) / sin(pi * l / L)
    #        and verify the EXACT algebraic commutation [T_BW, C_A] == 0 (< 1e-12), proving
    #        K_A and the relativistic Lorentz boost generator share the EXACT same eigenbasis!
    l_bw = 32
    c_bw = c_full[:l_bw, :l_bw]
    t_bw_mat = np.zeros((l_bw, l_bw), dtype=float)
    for j in range(1, l_bw):
        w_j = (
            (n_sites / math.pi)
            * math.sin(math.pi * j / n_sites)
            * math.sin(math.pi * (l_bw - j) / n_sites)
            / math.sin(math.pi * l_bw / n_sites)
        )
        t_bw_mat[j - 1, j] = -w_j
        t_bw_mat[j, j - 1] = -w_j
    comm_norm = float(np.linalg.norm(t_bw_mat @ c_bw - c_bw @ t_bw_mat, ord="fro"))
    assert comm_norm < 1e-12, f"Bisognano-Wichmann commutator failed: {comm_norm}"

    #    (b) Using 60-digit mpmath (avoiding float64 saturation of nu_k near 0 and 1!) on l = 16
    #        inside L = 256, compute the EXACT single-particle modular Hamiltonian
    #        h_mod = ln((I - C_A) / C_A) and verify:
    #          - Fit the linear dependence of the low-lying modular spectrum eps_k vs T_BW
    #            boost eigenvalues (R^2 > 0.995), AND
    #          - Fit nearest-neighbor hopping -h_mod[j-1, j] against the relativistic
    #            Bisognano-Wichmann Lorentz boost envelope (R^2 > 0.995).
    l_mp = 16
    c_mp = mp.matrix(l_mp, l_mp)
    t_mp = mp.matrix(l_mp, l_mp)
    pi_mp = mp.pi
    for i in range(l_mp):
        c_mp[i, i] = mp.mpf("0.5")
        for j in range(l_mp):
            if i != j:
                d = mp.mpf(i - j)
                c_mp[i, j] = mp.sin(pi_mp * d / 2) / (n_sites * mp.sin(pi_mp * d / n_sites))
    for j in range(1, l_mp):
        w_j = (
            (mp.mpf(n_sites) / pi_mp)
            * mp.sin(pi_mp * j / n_sites)
            * mp.sin(pi_mp * (l_mp - j) / n_sites)
            / mp.sin(pi_mp * l_mp / n_sites)
        )
        t_mp[j - 1, j] = -w_j
        t_mp[j, j - 1] = -w_j

    evals_c, evecs_c = mp.eigh(c_mp)
    # Build exact 60-digit modular Hamiltonian h_mod = V * diag(ln((1-nu)/nu)) * V^T
    h_mod_mp = mp.matrix(l_mp, l_mp)
    eps_mod = []
    lam_bw = []
    for k in range(l_mp):
        nu = evals_c[k]
        ek = mp.log((mp.mpf(1) - nu) / nu)
        eps_mod.append(float(ek))
        vk = evecs_c[:, k]
        # Rayleigh quotient of exact commuting T_BW in eigenstate vk
        tk = (vk.T * (t_mp * vk))[0]
        lam_bw.append(float(tk))
        for a in range(l_mp):
            for b in range(l_mp):
                h_mod_mp[a, b] += ek * vk[a] * vk[b]

    # Compare modular hopping profile -h_mod[j-1, j] vs exact Bisognano-Wichmann boost envelope
    t_mod_obs = np.array([float(-h_mod_mp[j - 1, j]) for j in range(1, l_mp)], dtype=float)
    t_bw_exact = np.array([float(-t_mp[j - 1, j]) for j in range(1, l_mp)], dtype=float)
    bw_coef = float(np.dot(t_bw_exact, t_mod_obs) / np.dot(t_bw_exact, t_bw_exact))
    pred_bw = bw_coef * t_bw_exact
    r2_bw_hop = 1.0 - float(np.sum((t_mod_obs - pred_bw) ** 2)) / float(np.sum((t_mod_obs - np.mean(t_mod_obs)) ** 2))

    # Compare low-lying modular spectrum (|eps_k| < 12) vs T_BW boost eigenvalues
    eps_arr = np.array(eps_mod)
    lam_arr = np.array(lam_bw)
    spec_mask = np.abs(eps_arr) < 12.0
    s_slope, s_int = np.polyfit(lam_arr[spec_mask], eps_arr[spec_mask], 1)
    s_pred = s_slope * lam_arr[spec_mask] + s_int
    r2_bw_spec = 1.0 - float(np.sum((eps_arr[spec_mask] - s_pred) ** 2)) / float(
        np.sum((eps_arr[spec_mask] - np.mean(eps_arr[spec_mask])) ** 2)
    )

    assert r2_bw_hop > 0.995, f"Bisognano-Wichmann hopping R^2 too low: {r2_bw_hop}"
    assert r2_bw_spec > 0.995, f"Bisognano-Wichmann spectrum R^2 too low: {r2_bw_spec}"

    # Keep more precision than the six-place display rows. Rounding those
    # rows before regression changes the last digit of the reported charge.
    fit = {}
    for size, x, y in zip(lengths, chord_logs, entropies):
        fit[f"chord_log_{size}"] = round(x, 10)
        fit[f"entropy_{size}"] = round(y, 10)
    for site, (x, y) in enumerate(zip(t_bw_exact, t_mod_obs), 1):
        fit[f"boost_{site}"] = round(float(x), 10)
        fit[f"hopping_{site}"] = round(float(y), 10)
    return {
        "fit_inputs": fit,
        "n_sites_L": n_sites,
        "hilbert_dim_log10": round(n_sites * math.log10(2.0), 2),
        "S_global_bits": 0.0,
        "calabrese_cardy_central_charge_c": round(c_meas, 6),
        "calabrese_cardy_exact_c": 1.0,
        "calabrese_cardy_ads2_R2": round(r2_cc, 8),
        "bisognano_wichmann_interval_l_comm": l_bw,
        "bisognano_wichmann_commutator_norm": comm_norm,
        "bisognano_wichmann_mp60_interval_l": l_mp,
        "bisognano_wichmann_hopping_R2": round(r2_bw_hop, 6),
        "bisognano_wichmann_spectrum_R2": round(r2_bw_spec, 6),
        "bisognano_wichmann_boost_R2": round(r2_bw_hop, 6),
        "bisognano_wichmann_scale_ratio": round(bw_coef, 6),
        "entropy_scaling_rows": rows,
    }


def check_cft_record(mechanism: Path, res: Dict[str, Any]) -> None:
    """Reject a seal when the recorded fit inputs or measured outputs drift."""
    record = json.loads(mechanism.read_bytes())
    expected = {"n_sites": res["n_sites_L"], "exact_central_charge_c": res["calabrese_cardy_exact_c"],
                **res["fit_inputs"]}
    if dict(record["morphisms"][0]["parameters"]) != expected:
        raise ValueError("EH-14 fit inputs disagree with the 256-site run")
    src, dst = [obj["witness"] for obj in record["objects"]]
    if src["n_sites"] != res["n_sites_L"] or dst != {
        "central_charge_c": res["calabrese_cardy_central_charge_c"],
        "ads2_R2": res["calabrese_cardy_ads2_R2"],
        "bw_boost_R2": res["bisognano_wichmann_hopping_R2"],
    }:
        raise ValueError("EH-14 fit outputs disagree with the 256-site run")


def main() -> int:
    res = verify_calabrese_cardy_and_lorentz_boost(n_sites=256)
    mechanism = HERE / "eh14_critical_cft_and_lorentz_boost.mechanism.json"
    check_cft_record(mechanism, res)

    payload = {
        "experiment": "EH-14",
        "title": "L=256 Critical CFT Continuum Limit (Calabrese-Cardy AdS2 Geodesics & Bisognano-Wichmann Lorentz Boost)",
        "verdict": "HARDENED_IN_LAB",
        "critical_cft_continuum": res,
        "honest_scope_ceiling": (
            "Numerical fits on one 256-site free-fermion chain. The fitted central charge is "
            "within 1% of 1. The 16-site hopping and low-energy spectrum fits exceed R^2 = 0.995. "
            "These observations do not establish a continuum theorem."
        ),
    }

    eh12_ev = HERE / "evidence_eh12.json"
    errors = audit_evidence_file(eh12_ev)
    if errors:
        raise ValueError(f"EH-14 requires a valid EH-12 seal: {errors}")
    upstream = json.loads(eh12_ev.read_bytes())["receipt"]["receipt_hash"]

    sealed = certify_mechanism_with_evidence(
        mechanism,
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="eh14_calabrese_cardy_central_charge",
                description="Extracted L=256 Calabrese-Cardy central charge matches c=1.0 within 1%",
                evaluator=lambda: float(res["calabrese_cardy_central_charge_c"]),
                predicted=1.0,
                rel_tol=0.01,
            ),
            NumericalTestSpec(
                test_id="eh14_calabrese_cardy_r2",
                description="Calabrese-Cardy AdS_2 geodesic chord fit achieves R^2 > 0.9999",
                evaluator=lambda: float(res["calabrese_cardy_ads2_R2"]),
                predicted=1.0,
                rel_tol=1e-4,
            ),
            NumericalTestSpec(
                test_id="eh14_bw_commutator_norm",
                description="Bisognano-Wichmann boost operator commutes with C_A to < 1e-12",
                evaluator=lambda: float(res["bisognano_wichmann_commutator_norm"]),
                predicted=0.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="eh14_bw_hopping_r2",
                description="60-digit modular Hamiltonian hopping matches relativistic Lorentz boost envelope (R^2 > 0.995)",
                evaluator=lambda: float(res["bisognano_wichmann_hopping_R2"]),
                predicted=1.0,
                rel_tol=0.005,
            ),
        ),
        upstream_receipt_hash=upstream,
        operation="eh14_critical_cft_and_lorentz_boost",
    )
    rcpt = sealed["receipt"]

    out_path = HERE / "evidence_eh14.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("EH-14  L=256 CRITICAL CFT & LORENTZ BOOST GENERATOR  [HARDENED_IN_LAB]")
    print("=" * 78)
    print(f"[CFT AdS_2]  L=256 (dim ~ 10^{res['hilbert_dim_log10']:.1f}): c_meas={res['calabrese_cardy_central_charge_c']:.5f} (exact=1.0), R^2={res['calabrese_cardy_ads2_R2']:.8f}")
    print(
        f"[BW Boost]   ||[T_BW, C_A]||={res['bisognano_wichmann_commutator_norm']:.2e} (l={res['bisognano_wichmann_interval_l_comm']}) | "
        f"mp60 hop R^2={res['bisognano_wichmann_hopping_R2']:.6f} | spec R^2={res['bisognano_wichmann_spectrum_R2']:.6f}"
    )
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
