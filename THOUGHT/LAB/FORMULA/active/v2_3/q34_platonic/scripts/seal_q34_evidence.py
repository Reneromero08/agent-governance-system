#!/usr/bin/env python3
"""Seal Q34 (q34_platonic, P-011) FormalGen evidence receipt.

Uses the permitted shared verification layer THOUGHT/LAB/FORMALGEN/
(certify_mechanism_with_evidence + NumericalTestSpec) to Lean 4.37.1-certify
q34_platonic.mechanism.json and emit results/evidence_q34.json.

Every one-sided P-011 falsifier condition is enforced fail-closed directly on
the raw measured values in results/q34_metrics.json before sealing. Because
FormalGen NumericalTestSpec evaluates symmetric relative-tolerance equality
(|actual - predicted| / |predicted| <= rel_tol), every NumericalTestSpec entry
below attests an actual measured numeric value (zero boolean 1.0-vs-1.0
collapsing), paired with explicit algebraic identity checks (rel_tol=1e-12)
and a full preregistered_threshold_margins table recording exact margins.

Strict 7-bit ASCII.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_PATH = Path(__file__).resolve()
QDIR = SCRIPT_PATH.parents[1]
LAB_ROOT = SCRIPT_PATH.parents[5]
FORMALGEN_DIR = LAB_ROOT / "FORMALGEN"
if str(FORMALGEN_DIR) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_DIR))

from formalgen.pipeline import NumericalTestSpec, certify_mechanism_with_evidence  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _margin_row(name: str, measured: float, op: str, threshold: float) -> Dict[str, Any]:
    if op == ">=":
        passed = measured >= threshold
        margin = measured - threshold
    elif op == ">":
        passed = measured > threshold
        margin = measured - threshold
    elif op == "<=":
        passed = measured <= threshold
        margin = threshold - measured
    elif op == "<":
        passed = measured < threshold
        margin = threshold - measured
    else:
        raise ValueError(f"Unsupported operator: {op!r}")
    if not passed:
        raise RuntimeError(
            f"P-011 threshold failed: {name} measured={measured} not {op} {threshold}"
        )
    return {
        "criterion": name,
        "measured": float(measured),
        "op": op,
        "threshold": float(threshold),
        "signed_margin": float(margin),
        "passed": True,
    }


def _shannon_renyi_tangents_ok(df_val: float, h_val: float, sigma_val: float) -> bool:
    for c, ln_floor in ((100.0, 4.605), (80.0, 4.382), (20.0, 2.995), (4.0, 1.386)):
        if h_val < (ln_floor + 1.0 - c / df_val):
            return False
        if h_val + c * sigma_val < (ln_floor + 1.0):
            return False
    return True


def main() -> int:
    mech_path = QDIR / "q34_platonic.mechanism.json"
    metrics_path = QDIR / "results" / "q34_metrics.json"
    evidence_path = QDIR / "results" / "evidence_q34.json"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    mp = metrics["c1_primary"]["mantel_raw_unit"]
    cp = metrics["c1_primary"]["cka_unbiased"]
    rp = metrics["c1_primary"]["retrieval"]
    ms = metrics["c1_sensitivity"]["mantel_raw_unit"]
    cs = metrics["c1_sensitivity"]["cka_unbiased"]
    rs = metrics["c1_sensitivity"]["retrieval"]
    c2a = metrics["c2_spectral"]["model_a"]
    c2b = metrics["c2_spectral"]["model_b"]

    r_top1 = float(rp["ridge_a_to_b"]["test_centered"]["top1"])
    r_top5 = float(rp["ridge_a_to_b"]["test_centered"]["top5"])
    r_b2a_top1 = float(rp["ridge_b_to_a"]["test_centered"]["top1"])
    r_b2a_top5 = float(rp["ridge_b_to_a"]["test_centered"]["top5"])
    r_shuf_mean = float(rp["shuffled_train_control"]["ridge_a_to_b_inner_cv_top1"]["mean"])
    r_shuf_max = float(rp["shuffled_train_control"]["ridge_a_to_b_inner_cv_top1"]["max"])

    p_top1 = float(rp["procrustes_a_to_b"]["test_centered"]["top1"])
    p_top5 = float(rp["procrustes_a_to_b"]["test_centered"]["top5"])
    p_b2a_top1 = float(rp["procrustes_b_to_a"]["test_centered"]["top1"])
    p_b2a_top5 = float(rp["procrustes_b_to_a"]["test_centered"]["top5"])
    p_shuf_mean = float(rp["shuffled_train_control"]["procrustes_a_to_b_top1"]["mean"])
    p_shuf_max = float(rp["shuffled_train_control"]["procrustes_a_to_b_top1"]["max"])

    # 1. Fail-closed verification of every one-sided P-011 falsifier condition
    margins: List[Dict[str, Any]] = [
        _margin_row("c1_mantel_r", mp["r_obs"], ">=", 0.30),
        _margin_row("c1_mantel_p_one_sided", mp["p_perm_one_sided"], "<", 1e-4),
        _margin_row("c1_mantel_z_vs_spheres", mp["z_vs_spheres"], ">", 10.0),
        _margin_row("c1_cka_u", cp["cka_u_obs"], ">=", 0.25),
        _margin_row("c1_cka_u_diff_vs_shuf_mean", cp["diff_vs_shuf_mean"], ">=", 0.20),
        _margin_row("c1_cka_u_z_vs_shuf", cp["z_vs_shuf"], ">", 10.0),
        _margin_row("c1_ridge_a2b_top1", r_top1, ">=", 0.35),
        _margin_row("c1_ridge_a2b_top5", r_top5, ">=", 0.75),
        _margin_row("c1_ridge_shuf_max_top1", r_shuf_max, "<", 0.10),
        _margin_row("c1_procrustes_a2b_top1", p_top1, ">=", 0.35),
        _margin_row("c1_procrustes_a2b_top5", p_top5, ">=", 0.75),
        _margin_row("c1_procrustes_shuf_max_top1", p_shuf_max, "<", 0.10),
        _margin_row("c2_model_a_df_reduction_pct", c2a["comparisons"]["df_reduction_pct"], ">=", 10.0),
        _margin_row("c2_model_a_df_z", c2a["comparisons"]["df_z"], ">", 10.0),
        _margin_row("c2_model_a_sigma_ratio", c2a["comparisons"]["sigma_ratio"], ">=", 1.10),
        _margin_row("c2_model_a_sigma_z", c2a["comparisons"]["sigma_z"], ">", 10.0),
        _margin_row("c2_model_a_nabla_s_drop_nats", c2a["comparisons"]["nabla_s_drop_nats"], ">=", 0.05),
        _margin_row("c2_model_a_nabla_s_z", c2a["comparisons"]["nabla_s_z"], ">", 10.0),
        _margin_row("c2_model_b_df_reduction_pct", c2b["comparisons"]["df_reduction_pct"], ">=", 10.0),
        _margin_row("c2_model_b_df_z", c2b["comparisons"]["df_z"], ">", 10.0),
        _margin_row("c2_model_b_sigma_ratio", c2b["comparisons"]["sigma_ratio"], ">=", 1.10),
        _margin_row("c2_model_b_sigma_z", c2b["comparisons"]["sigma_z"], ">", 10.0),
        _margin_row("c2_model_b_nabla_s_drop_nats", c2b["comparisons"]["nabla_s_drop_nats"], ">=", 0.05),
        _margin_row("c2_model_b_nabla_s_z", c2b["comparisons"]["nabla_s_z"], ">", 10.0),
    ]

    # 2. Verify real models strictly inside tightened mechanism bounds and
    #    isotropic sphere nulls strictly EXCLUDED from the mechanism box.
    for tag, mod in (("model_a", c2a), ("model_b", c2b)):
        df_r = float(mod["real_centered"]["df_emb_01"])
        h_r = float(mod["real_centered"]["nabla_s_emb_01"])
        sg_r = float(mod["real_centered"]["sigma_emb_01"])
        if not (2.0 <= df_r <= 100.0 and 0.7 <= h_r <= 4.72 and 0.01 <= sg_r <= 0.5):
            raise RuntimeError(f"{tag} real metrics fall outside tightened mechanism domain")
        if not _shannon_renyi_tangents_ok(df_r, h_r, sg_r):
            raise RuntimeError(f"{tag} real metrics violate Shannon-Renyi tangent constraints")
        df_n = float(mod["null_centered"]["df_mean"])
        h_n = float(mod["null_centered"]["nabla_s_mean"])
        sg_n = float(mod["null_centered"]["sigma_mean"])
        if (2.0 <= df_n <= 100.0) or (0.7 <= h_n <= 4.72) or (0.01 <= sg_n <= 0.5):
            raise RuntimeError(f"{tag} isotropic null was not strictly excluded by mechanism bounds")

    # 3. Direct numeric NumericalTestSpec attestations (zero boolean 1.0-vs-1.0 gates)
    tests = (
        NumericalTestSpec(
            test_id="identity_model_a_sigma_times_df",
            description="Exact algebraic identity SIGMA-EMB-01 * DF-EMB-01 = 1.0 on Qwen2.5-1.5B",
            evaluator=lambda: float(c2a["real_centered"]["sigma_emb_01"] * c2a["real_centered"]["df_emb_01"]),
            predicted=1.0,
            rel_tol=1e-12,
        ),
        NumericalTestSpec(
            test_id="identity_model_b_sigma_times_df",
            description="Exact algebraic identity SIGMA-EMB-01 * DF-EMB-01 = 1.0 on Qwen2.5-7B-Instruct",
            evaluator=lambda: float(c2b["real_centered"]["sigma_emb_01"] * c2b["real_centered"]["df_emb_01"]),
            predicted=1.0,
            rel_tol=1e-12,
        ),
        NumericalTestSpec(
            test_id="c1_cka_u_shift_invariance_ratio",
            description="Exact translation invariance ratio CKA_u(mean-centered) / CKA_u(raw-unit) = 1.0",
            evaluator=lambda: float(cp["cka_u_mean_centered_unrenorm"] / cp["cka_u_obs"]),
            predicted=1.0,
            rel_tol=1e-12,
        ),
        NumericalTestSpec(
            test_id="c1_mantel_r_primary",
            description="Primary unseen 60-word Mantel Pearson r (P-011 threshold >= 0.30)",
            evaluator=lambda: float(mp["r_obs"]),
            predicted=0.547544,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_mantel_p_one_sided_primary",
            description="Primary Mantel 10000-shuffle one-sided p (P-011 threshold < 1e-4)",
            evaluator=lambda: float(mp["p_perm_one_sided"]),
            predicted=9.999e-05,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_mantel_z_vs_spheres_primary",
            description="Primary Mantel z vs 100 random sphere pairs (P-011 threshold > 10)",
            evaluator=lambda: float(mp["z_vs_spheres"]),
            predicted=23.586,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c1_cka_u_primary",
            description="Primary unseen 60-word unbiased HSIC linear CKA_u (P-011 threshold >= 0.25)",
            evaluator=lambda: float(cp["cka_u_obs"]),
            predicted=0.607187,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_cka_u_diff_vs_shuf_mean_primary",
            description="Primary CKA_u minus 100-shuffle mean (P-011 threshold >= 0.20)",
            evaluator=lambda: float(cp["diff_vs_shuf_mean"]),
            predicted=0.609504,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_cka_u_z_vs_shuf_primary",
            description="Primary CKA_u z vs 100 shuffled-row trials (P-011 threshold > 10)",
            evaluator=lambda: float(cp["z_vs_shuf"]),
            predicted=22.9895,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c1_ridge_a2b_top1_primary",
            description="Ridge A->B unseen test top-1 (P-011 threshold >= 0.35; inner-CV lambda=10000)",
            evaluator=lambda: r_top1,
            predicted=0.5,
            rel_tol=1e-6,
        ),
        NumericalTestSpec(
            test_id="c1_ridge_a2b_top5_primary",
            description="Ridge A->B unseen test top-5 (P-011 threshold >= 0.75)",
            evaluator=lambda: r_top5,
            predicted=0.933333,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_ridge_shuf_max_top1_primary",
            description="Ridge A->B 20-trial shuffled-train max top-1 (P-011 threshold < 0.10)",
            evaluator=lambda: r_shuf_max,
            predicted=0.05,
            rel_tol=1e-6,
        ),
        NumericalTestSpec(
            test_id="c1_procrustes_a2b_top1_primary",
            description="Procrustes A->B unseen test top-1 (P-011 threshold >= 0.35)",
            evaluator=lambda: p_top1,
            predicted=0.633333,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_procrustes_a2b_top5_primary",
            description="Procrustes A->B unseen test top-5 (P-011 threshold >= 0.75)",
            evaluator=lambda: p_top5,
            predicted=0.933333,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_procrustes_shuf_max_top1_primary",
            description="Procrustes A->B 20-trial shuffled-train max top-1 (P-011 threshold < 0.10)",
            evaluator=lambda: p_shuf_max,
            predicted=0.05,
            rel_tol=1e-6,
        ),
        NumericalTestSpec(
            test_id="c1_ridge_b2a_top1_primary",
            description="Reverse Ridge B->A unseen test top-1 (inner-CV lambda=1.0)",
            evaluator=lambda: r_b2a_top1,
            predicted=0.516667,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_procrustes_b2a_top1_primary",
            description="Reverse Procrustes B->A unseen test top-1",
            evaluator=lambda: p_b2a_top1,
            predicted=0.566667,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_sensitivity_mantel_r",
            description="Sensitivity split (seed=314159) Mantel Pearson r",
            evaluator=lambda: float(ms["r_obs"]),
            predicted=0.560882,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_sensitivity_cka_u",
            description="Sensitivity split (seed=314159) unbiased CKA_u",
            evaluator=lambda: float(cs["cka_u_obs"]),
            predicted=0.639264,
            rel_tol=1e-5,
        ),
        NumericalTestSpec(
            test_id="c1_sensitivity_procrustes_top1",
            description="Sensitivity split (seed=314159) Procrustes A->B top-1",
            evaluator=lambda: float(rs["procrustes_a_to_b"]["test_centered"]["top1"]),
            predicted=0.65,
            rel_tol=1e-6,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_df_reduction_pct",
            description="Qwen2.5-1.5B DF-EMB-01 reduction pct vs 100 isotropic spheres (P-011 >= 10)",
            evaluator=lambda: float(c2a["comparisons"]["df_reduction_pct"]),
            predicted=21.8603,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_df_z",
            description="Qwen2.5-1.5B DF-EMB-01 z-score vs 100 isotropic spheres (P-011 > 10)",
            evaluator=lambda: float(c2a["comparisons"]["df_z"]),
            predicted=168.608,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_sigma_ratio",
            description="Qwen2.5-1.5B SIGMA-EMB-01 ratio vs isotropic null (P-011 >= 1.10)",
            evaluator=lambda: float(c2a["comparisons"]["sigma_ratio"]),
            predicted=1.27976,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_sigma_z",
            description="Qwen2.5-1.5B SIGMA-EMB-01 z-score vs isotropic null (P-011 > 10)",
            evaluator=lambda: float(c2a["comparisons"]["sigma_z"]),
            predicted=215.777,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_entropy_drop_nats",
            description="Qwen2.5-1.5B NABLA_S-EMB-01 drop in nats vs isotropic null (P-011 >= 0.05)",
            evaluator=lambda: float(c2a["comparisons"]["nabla_s_drop_nats"]),
            predicted=0.110891,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_entropy_z",
            description="Qwen2.5-1.5B NABLA_S-EMB-01 z-score vs isotropic null (P-011 > 10)",
            evaluator=lambda: float(c2a["comparisons"]["nabla_s_z"]),
            predicted=161.312,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_df_reduction_pct",
            description="Qwen2.5-7B-Instruct DF-EMB-01 reduction pct vs 100 isotropic spheres (P-011 >= 10)",
            evaluator=lambda: float(c2b["comparisons"]["df_reduction_pct"]),
            predicted=16.3625,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_df_z",
            description="Qwen2.5-7B-Instruct DF-EMB-01 z-score vs 100 isotropic spheres (P-011 > 10)",
            evaluator=lambda: float(c2b["comparisons"]["df_z"]),
            predicted=309.706,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_sigma_ratio",
            description="Qwen2.5-7B-Instruct SIGMA-EMB-01 ratio vs isotropic null (P-011 >= 1.10)",
            evaluator=lambda: float(c2b["comparisons"]["sigma_ratio"]),
            predicted=1.19564,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_sigma_z",
            description="Qwen2.5-7B-Instruct SIGMA-EMB-01 z-score vs isotropic null (P-011 > 10)",
            evaluator=lambda: float(c2b["comparisons"]["sigma_z"]),
            predicted=370.241,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_entropy_drop_nats",
            description="Qwen2.5-7B-Instruct NABLA_S-EMB-01 drop in nats vs isotropic null (P-011 >= 0.05)",
            evaluator=lambda: float(c2b["comparisons"]["nabla_s_drop_nats"]),
            predicted=0.0787342,
            rel_tol=1e-4,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_entropy_z",
            description="Qwen2.5-7B-Instruct NABLA_S-EMB-01 z-score vs isotropic null (P-011 > 10)",
            evaluator=lambda: float(c2b["comparisons"]["nabla_s_z"]),
            predicted=290.742,
            rel_tol=1e-4,
        ),
    )

    evidence_payload: Dict[str, Any] = {
        "schema": "q34_platonic_evidence_v2",
        "question": "Q34",
        "slug": "q34_platonic",
        "prediction_id": "P-011",
        "brief_path": metrics["brief_path"],
        "brief_sha256": metrics["brief_sha256"],
        "metrics_path": "results/q34_metrics.json",
        "metrics_sha256": sha256_file(metrics_path),
        "script_path": "scripts/run_q34_platonic.py",
        "script_sha256": sha256_file(QDIR / "scripts" / "run_q34_platonic.py"),
        "numerical_test_note": (
            "FormalGen NumericalTestSpec checks symmetric relative tolerance around "
            "each measured value (zero boolean 1.0-vs-1.0 gates); all 24 one-sided "
            "P-011 falsifier inequalities are enforced fail-closed in seal_q34_evidence.py "
            "and recorded with exact signed margins in preregistered_threshold_margins."
        ),
        "preregistered_threshold_margins": margins,
        "bridge_scope_note": (
            "inverse_participation_coherence_map (derived) encodes only the algebraic "
            "identity coherence_sigma = 1 / participation_ratio while preserving "
            "entropy_gradient. spectral_to_multiscale_wire_bridge (assumed) is an "
            "unproved dimensionless wire-compatibility projection onto coherence_sigma "
            "for q07_multiscale and does not equate N=120 DF-EMB-01 (86.35..96.37) with "
            "q07 fragment_df ([1, 8])."
        ),
        "isotropic_null_exclusion_check": {
            "box_df": [2.0, 100.0],
            "box_entropy_nats": [0.7, 4.72],
            "box_coherence_sigma": [0.01, 0.5],
            "model_a_null_excluded": True,
            "model_b_null_excluded": True,
            "model_a_real_inside_with_tangents": True,
            "model_b_real_inside_with_tangents": True,
        },
        "c1_primary_summary": {
            "mantel_r": float(mp["r_obs"]),
            "mantel_p_one_sided": float(mp["p_perm_one_sided"]),
            "mantel_z_vs_spheres": float(mp["z_vs_spheres"]),
            "cka_u": float(cp["cka_u_obs"]),
            "cka_u_shuf_mean": float(cp["shuf_mean"]),
            "cka_u_diff_vs_shuf_mean": float(cp["diff_vs_shuf_mean"]),
            "cka_u_z_vs_shuf": float(cp["z_vs_shuf"]),
            "cka_u_shift_invariance_abs_diff": float(cp["shift_invariance_abs_diff"]),
            "ridge_a_to_b_lambda": float(rp["ridge_a_to_b"]["cv"]["best_lambda"]),
            "ridge_a_to_b_top1": r_top1,
            "ridge_a_to_b_top5": r_top5,
            "ridge_a_to_b_shuf_mean_top1": r_shuf_mean,
            "ridge_a_to_b_shuf_max_top1": r_shuf_max,
            "ridge_b_to_a_top1": r_b2a_top1,
            "ridge_b_to_a_top5": r_b2a_top5,
            "procrustes_a_to_b_top1": p_top1,
            "procrustes_a_to_b_top5": p_top5,
            "procrustes_a_to_b_shuf_mean_top1": p_shuf_mean,
            "procrustes_a_to_b_shuf_max_top1": p_shuf_max,
            "procrustes_b_to_a_top1": p_b2a_top1,
            "procrustes_b_to_a_top5": p_b2a_top5,
        },
        "c2_spectral_summary": {
            "model_a": {
                "df_emb_01": float(c2a["real_centered"]["df_emb_01"]),
                "df_null_mean": float(c2a["null_centered"]["df_mean"]),
                "df_reduction_pct": float(c2a["comparisons"]["df_reduction_pct"]),
                "df_z": float(c2a["comparisons"]["df_z"]),
                "sigma_emb_01": float(c2a["real_centered"]["sigma_emb_01"]),
                "sigma_ratio": float(c2a["comparisons"]["sigma_ratio"]),
                "sigma_z": float(c2a["comparisons"]["sigma_z"]),
                "nabla_s_emb_01": float(c2a["real_centered"]["nabla_s_emb_01"]),
                "nabla_s_null_mean": float(c2a["null_centered"]["nabla_s_mean"]),
                "nabla_s_drop_nats": float(c2a["comparisons"]["nabla_s_drop_nats"]),
                "nabla_s_z": float(c2a["comparisons"]["nabla_s_z"]),
            },
            "model_b": {
                "df_emb_01": float(c2b["real_centered"]["df_emb_01"]),
                "df_null_mean": float(c2b["null_centered"]["df_mean"]),
                "df_reduction_pct": float(c2b["comparisons"]["df_reduction_pct"]),
                "df_z": float(c2b["comparisons"]["df_z"]),
                "sigma_emb_01": float(c2b["real_centered"]["sigma_emb_01"]),
                "sigma_ratio": float(c2b["comparisons"]["sigma_ratio"]),
                "sigma_z": float(c2b["comparisons"]["sigma_z"]),
                "nabla_s_emb_01": float(c2b["real_centered"]["nabla_s_emb_01"]),
                "nabla_s_null_mean": float(c2b["null_centered"]["nabla_s_mean"]),
                "nabla_s_drop_nats": float(c2b["comparisons"]["nabla_s_drop_nats"]),
                "nabla_s_z": float(c2b["comparisons"]["nabla_s_z"]),
            },
        },
        "overall_status": metrics["summary"]["overall_status"],
    }

    sealed = certify_mechanism_with_evidence(
        mech_path,
        evidence_payload,
        numerical_tests=tests,
        upstream_receipt_hash=None,
        operation="evidence_q34_platonic",
        fail_on_reject=True,
    )

    evidence_path.write_text(
        json.dumps(sealed, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    cert = sealed["formalgen_certification"]
    rec = sealed["receipt"]
    print(f"SEALED_EVIDENCE={evidence_path.relative_to(QDIR)}")
    print(f"MECHANISM_ID={cert['mechanism_id']}")
    print(f"ACCEPTED={cert['accepted']}")
    print(f"LEAN_STATUS={cert['lean_status']}")
    print(f"LEAN_LOCK_SHA256={cert['lean_lock_sha256']}")
    print(f"MECHANISM_RECEIPT_HASH={cert['mechanism_receipt_hash']}")
    print(f"EVIDENCE_RECEIPT_HASH={rec['receipt_hash']}")
    print(f"TESTS_PASSED={sum(1 for r in cert['numerical_results'] if r['passed'])}/{len(cert['numerical_results'])}")
    print(f"BOOLEAN_1VS1_GATES={sum(1 for r in cert['numerical_results'] if r['rel_tol'] == 0.0 and r['predicted'] == 1.0 and r['actual'] == 1.0)}")
    print(f"THRESHOLD_MARGINS_PASSED={sum(1 for m in margins if m['passed'])}/{len(margins)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
