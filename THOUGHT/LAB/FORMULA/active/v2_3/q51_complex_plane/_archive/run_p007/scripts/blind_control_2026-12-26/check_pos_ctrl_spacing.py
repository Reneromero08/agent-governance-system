#!/usr/bin/env python3
"""Diagnostic check of positive-control eigenvalue spacing sensitivity for Q51.

Imports the exact blind detector functions from run_q51_blind.py and evaluates
synthetic complex-covariant realifications (N=512, D=128, d_cpx=64) across
eigenvalue decay rates exp(-alpha * k) to distinguish finite-sample Wishart
repulsion at alpha=0.20 from detector correctness.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import run_q51_blind as q51

OUT_JSON = (
    q51.REPO_ROOT
    / "THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/"
    "results/blind_control_2026-12-26/pos_ctrl_spacing_check.json"
)


def make_synth_cpx(alpha: float, n: int = 512, d: int = 128, seed: int = 2026122699) -> np.ndarray:
    d_cpx = d // 2
    rng = np.random.default_rng(seed)
    eigs_true = np.exp(-alpha * np.arange(d_cpx, dtype=np.float64))
    w_u = q51.haar_unitary(d_cpx, rng)
    g = (
        rng.standard_normal((n, d_cpx)) + 1j * rng.standard_normal((n, d_cpx))
    ) / math.sqrt(2.0)
    z_c = (g * np.sqrt(eigs_true)[None, :]) @ w_u.conj().T
    x_real = np.hstack([z_c.real, z_c.imag])
    q_rot = q51.haar_orthogonal(d, rng)
    return x_real @ q_rot.T


def main() -> int:
    rows = []
    for i, alpha in enumerate([0.20, 0.40, 0.60, 0.80]):
        x = make_synth_cpx(alpha=alpha, n=512, d=128, seed=2026122690 + i)
        entry: dict[str, object] = {"alpha": alpha}
        for norm_flag, tag in [(True, "l2_normalized"), (False, "unnormalized")]:
            c1 = q51.evaluate_c1(x, null_seed=2026122700 + 2 * i + int(norm_flag), n_null=100, normalize=norm_flag)
            c2 = q51.evaluate_c2_commutator(
                x,
                split_seed=2026122720 + 2 * i + int(norm_flag),
                jrand_seed=2026122740 + 2 * i + int(norm_flag),
                subspace_dim=32,
                n_null=100,
                normalize=norm_flag,
            )
            df = q51.evaluate_df_emb(
                x,
                null_seed=2026122760 + 2 * i + int(norm_flag),
                n_null=100,
                normalize=norm_flag,
            )
            ha = c2["forward_A_to_B"]["half_a_basis"]
            po = c2["forward_A_to_B"]["pooled_basis"]
            entry[tag] = {
                "c1_pairing_index": c1["real"]["pairing_index"],
                "c1_med_g": c1["real"]["median_g"],
                "c1_med_h": c1["real"]["median_h"],
                "c1_null_mean": c1["null"]["mean"],
                "c1_excess": c1["excess"],
                "c1_p_emp": c1["p_emp"],
                "c2_half_a_err_train": ha["err_train"],
                "c2_half_a_err_holdout": ha["err_holdout"],
                "c2_half_a_rand_mean": ha["err_rand_mean"],
                "c2_half_a_rel_reduction": ha["rel_reduction"],
                "c2_half_a_p_emp": ha["p_emp"],
                "c2_pooled_rel_reduction": po["rel_reduction"],
                "c2_pooled_p_emp": po["p_emp"],
                "df_emb_02_pca": df["df_emb_02_pca_vs_null"]["real"],
                "df_emb_02_null_mean": df["df_emb_02_pca_vs_null"]["null_mean"],
                "df_emb_02_rel_excess": df["df_emb_02_pca_vs_null"]["rel_excess"],
            }
            print(
                f"alpha={alpha:.2f} [{tag:13s}] "
                f"pi={c1['real']['pairing_index']:.3f} (p={c1['p_emp']:.4f}) "
                f"red_ha={100*ha['rel_reduction']:+.2f}% red_po={100*po['rel_reduction']:+.2f}% "
                f"DF02={df['df_emb_02_pca_vs_null']['real']:.4f} "
                f"(null={df['df_emb_02_pca_vs_null']['null_mean']:.4f})"
            )
        rows.append(entry)

    # Also test N=512 paired block spectrum with 16 distinct eigenvalues (each multiplicity 2 in R)
    # Wait: that is exactly the top 32 subspace! Also test well-separated alpha=0.60 with unnormalized vs L2.
    # And also verify exact analytical covariance (population limit: N -> inf, no noise).
    d_cpx = 64
    eigs_pop = np.exp(-0.20 * np.arange(d_cpx, dtype=np.float64))
    lam_pop = np.repeat(eigs_pop, 2)
    g_pop = np.log(lam_pop[0:30:2] / lam_pop[1:30:2])
    h_pop = np.log(lam_pop[1:30:2] / lam_pop[2:31:2])
    pop_check = {
        "alpha": 0.20,
        "exact_population_med_g": float(np.median(g_pop)),
        "exact_population_med_h": float(np.median(h_pop)),
        "exact_population_pairing_index": float(np.median(h_pop) / max(np.median(g_pop), 1e-12)),
        "exact_population_commutator_error": 0.0,
    }
    print(f"population alpha=0.20: med_g={pop_check['exact_population_med_g']:.2e}, med_h={pop_check['exact_population_med_h']:.4f}, pi={pop_check['exact_population_pairing_index']:.2e}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="ascii") as f:
        json.dump({"spacing_sweep": rows, "population_limit": pop_check}, f, indent=2, ensure_ascii=True)
        f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
