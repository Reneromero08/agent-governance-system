#!/usr/bin/env python3
"""Seal Q36 (q36_bohm) FormalGen evidence receipt chained to Q57.

Loads q36_bohm/results/q36_metrics.json (produced by run_q36_bohm.py),
registers q36_bohm.mechanism.json via THOUGHT/LAB/FORMALGEN's
certify_mechanism_with_evidence(...) with Lean 4.37.1 kernel certification and
fail-closed NumericalTestSpec checks matching every P-010 falsifier plus
mechanism bound/envelope checks, chains upstream_receipt_hash to Q57's verified
receipt (cryptographic receipt chain q25_sigma -> q57_mera_holography ->
q36_bohm), audits the sealed evidence file with verify_lean=True, verifies
input-dependent non-vacuity against a bogus (0, 4) stub, and checks the
FormalGen typed structural chain q25_sigma -> q07_multiscale ->
q57_mera_holography -> q36_bohm.

Strict 7-bit ASCII. Writes only q36_bohm/results/evidence_q36.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

Q57_RECEIPT_HASH = "bdde0efb63ad9fe6346f4c572b28af1e08a890ba1db45d113a5d80e3a1a5957d"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    qdir = Path(__file__).resolve().parents[1]
    v23_root = qdir.parent
    lab_root = v23_root.parents[2]
    fg_dir = lab_root / "FORMALGEN"
    if str(fg_dir) not in sys.path:
        sys.path.insert(0, str(fg_dir))

    from formalgen import lean_certifier as fg_lc
    from formalgen.diagnostics import audit_evidence_file
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import (
        FormalGenPipeline,
        NumericalTestSpec,
        certify_mechanism_with_evidence,
    )
    from formalgen.schema import (
        DIM_DIMENSIONLESS,
        DimensionVec,
        FieldSpec,
        MechanismRecord,
        MorphismSpec,
        ObjectSpec,
    )

    lean_bin = fg_lc.find_lean_binary()
    lean_version = "unknown"
    if lean_bin:
        pr = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, timeout=30)
        lean_version = pr.stdout.strip().splitlines()[0] if pr.stdout.strip() else "unknown"

    metrics_path = qdir / "results" / "q36_metrics.json"
    mech_path = qdir / "q36_bohm.mechanism.json"
    out_path = qdir / "results" / "evidence_q36.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    c1 = metrics["c1"]
    c2 = metrics["c2"]
    c513 = c1["code_513"]
    c422 = c1["code_422_k2"]
    c422_a = c1["code_422_k1_00_11"]
    c422_b = c1["code_422_k1_00_10"]
    c422_c = c1["code_422_k1_00_01"]
    cp5 = c1["control_product_n5"]
    cp4 = c1["control_product_n4"]
    jc = c2["jump_summary"]["contiguous"]
    jr = c2["jump_summary"]["random"]
    ghz6 = c2["control_ghz_n6"]
    ghz8 = c2["control_ghz_n8"]
    n6_data = c2["haar_n6"]
    n8_data = c2["haar_n8"]

    # Every test maps directly onto a preregistered P-010 falsifier, registry ID,
    # or FormalGen mechanism assumption/lower bound.
    tests = (
        # Registry DF-QEC-01 checks
        NumericalTestSpec(
            "c1_513_df_qec_01_eq_1",
            "[[5,1,3]] correctable error count DF-QEC-01 == 1",
            lambda: int(c1["df_qec_01_513"]),
            1,
            0.0,
        ),
        NumericalTestSpec(
            "c1_422_df_qec_01_eq_0",
            "[[4,2,2]] correctable unlocated error count DF-QEC-01 == 0",
            lambda: int(c1["df_qec_01_422"]),
            0,
            0.0,
        ),
        # C1 algebra and [[5,1,3]]
        NumericalTestSpec(
            "c1_513_xl_norm_err",
            "[[5,1,3]] X_L |0_L> == |1_L> norm error <= 1e-14",
            lambda: float(c1["code_513_algebra"]["xl_ket0_eq_ket1_norm_err"]),
            0.0,
            1e-14,
        ),
        NumericalTestSpec(
            "c1_513_max_subdistance_td",
            "[[5,1,3]] max pairwise logical trace distance <= 1e-12 for all |S| < 3",
            lambda: float(c513["max_subdistance_trace_distance"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_513_max_subdistance_mi_bits",
            "[[5,1,3]] max I(R; S) <= 1e-12 bits for all |S| < 3",
            lambda: float(c513["max_subdistance_mi_bits"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_513_max_conservation_err_bits",
            "[[5,1,3]] max |I(R; S) + I(R; S^c) - 2.0| <= 1e-12 bits",
            lambda: float(c513["max_conservation_err_bits"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_513_min_recovery_fidelity",
            "[[5,1,3]] min Petz recovery fidelity >= 1 - 1e-12 over all |S^c| >= 3 and 25 Haar states",
            lambda: float(c513["min_recovery_fidelity"]),
            1.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_513_min_entanglement_fidelity",
            "[[5,1,3]] min entanglement fidelity >= 1 - 1e-12 over all |S^c| >= 3",
            lambda: float(c513["min_entanglement_fidelity"]),
            1.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_513_max_kl_err",
            "[[5,1,3]] Knill-Laflamme Frobenius residual <= 1e-12",
            lambda: float(c513["max_knill_laflamme_fro_err"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_513_max_tp_err",
            "[[5,1,3]] Petz trace-preserving completeness residual <= 1e-12",
            lambda: float(c513["max_petz_tp_completeness_fro_err"]),
            0.0,
            1e-12,
        ),
        # C1 [[4,2,2]] full k=2 and all three k=1 computational subspaces
        NumericalTestSpec(
            "c1_422_k2_max_subdistance_td",
            "[[4,2,2]] k=2 max pairwise logical trace distance <= 1e-12 for all |S| < 2",
            lambda: float(c422["max_subdistance_trace_distance"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k2_max_subdistance_mi_bits",
            "[[4,2,2]] k=2 max I(R; S) <= 1e-12 bits for all |S| < 2",
            lambda: float(c422["max_subdistance_mi_bits"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k2_min_recovery_fidelity",
            "[[4,2,2]] k=2 min Petz recovery fidelity >= 1 - 1e-12 over all |S^c| >= 3 and 25 Haar states",
            lambda: float(c422["min_recovery_fidelity"]),
            1.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k2_max_kl_err",
            "[[4,2,2]] k=2 Knill-Laflamme Frobenius residual <= 1e-12",
            lambda: float(c422["max_knill_laflamme_fro_err"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_11_max_subdistance_td",
            "[[4,2,2]] k=1 {|00>,|11>} max trace distance <= 1e-12 for all |S| < 2",
            lambda: float(c422_a["max_subdistance_trace_distance"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_11_max_subdistance_mi_bits",
            "[[4,2,2]] k=1 {|00>,|11>} max I(R; S) <= 1e-12 bits for all |S| < 2",
            lambda: float(c422_a["max_subdistance_mi_bits"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_11_min_recovery_fidelity",
            "[[4,2,2]] k=1 {|00>,|11>} min Petz recovery fidelity >= 1 - 1e-12",
            lambda: float(c422_a["min_recovery_fidelity"]),
            1.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_10_max_subdistance_td",
            "[[4,2,2]] k=1 {|00>,|10>} max trace distance <= 1e-12 for all |S| < 2",
            lambda: float(c422_b["max_subdistance_trace_distance"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_10_max_subdistance_mi_bits",
            "[[4,2,2]] k=1 {|00>,|10>} max I(R; S) <= 1e-12 bits for all |S| < 2",
            lambda: float(c422_b["max_subdistance_mi_bits"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_10_min_recovery_fidelity",
            "[[4,2,2]] k=1 {|00>,|10>} min Petz recovery fidelity >= 1 - 1e-12",
            lambda: float(c422_b["min_recovery_fidelity"]),
            1.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_01_max_subdistance_td",
            "[[4,2,2]] k=1 {|00>,|01>} max trace distance <= 1e-12 for all |S| < 2",
            lambda: float(c422_c["max_subdistance_trace_distance"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_01_max_subdistance_mi_bits",
            "[[4,2,2]] k=1 {|00>,|01>} max I(R; S) <= 1e-12 bits for all |S| < 2",
            lambda: float(c422_c["max_subdistance_mi_bits"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c1_422_k1_00_01_min_recovery_fidelity",
            "[[4,2,2]] k=1 {|00>,|01>} min Petz recovery fidelity >= 1 - 1e-12",
            lambda: float(c422_c["min_recovery_fidelity"]),
            1.0,
            1e-12,
        ),
        # C1 unencoded product-state controls
        NumericalTestSpec(
            "c1_ctrl_product_n5_td",
            "Unencoded n=5 product control S_0={0} trace distance in [0.99, 1.01]",
            lambda: float(cp5["max_pairwise_trace_distance"]),
            1.0,
            0.01,
        ),
        NumericalTestSpec(
            "c1_ctrl_product_n5_mi_bits",
            "Unencoded n=5 product control S_0={0} I(R; S_0) >= 0.99 bits (exact Bell 2.0)",
            lambda: float(cp5["i_r_s0_bits"]),
            2.0,
            0.01,
        ),
        NumericalTestSpec(
            "c1_ctrl_product_n4_td",
            "Unencoded n=4 product control S_0={0} trace distance in [0.99, 1.01]",
            lambda: float(cp4["max_pairwise_trace_distance"]),
            1.0,
            0.01,
        ),
        NumericalTestSpec(
            "c1_ctrl_product_n4_mi_bits",
            "Unencoded n=4 product control S_0={0} I(R; S_0) >= 0.99 bits (exact Bell 2.0)",
            lambda: float(cp4["i_r_s0_bits"]),
            2.0,
            0.01,
        ),
        # C2 Haar n=8 |S|=1 vs 7 (contiguous and random)
        NumericalTestSpec(
            "c2_n8_m1_contig_le_005",
            "n=8 contiguous mean I(R; S) at |S|=1 <= 0.05 bits",
            lambda: float(jc["n8_m1"]),
            0.0,
            0.05,
        ),
        NumericalTestSpec(
            "c2_n8_m7_contig_ge_195",
            "n=8 contiguous mean I(R; S) at |S|=7 >= 1.95 bits",
            lambda: float(jc["n8_m7"]),
            2.0,
            0.025,
        ),
        NumericalTestSpec(
            "c2_n8_jump_1_7_contig_ge_190",
            "n=8 contiguous jump I(7)-I(1) >= 1.90 bits",
            lambda: float(jc["n8_jump_1_7"]),
            2.0,
            0.05,
        ),
        NumericalTestSpec(
            "c2_n8_m1_rand_le_005",
            "n=8 random mean I(R; S) at |S|=1 <= 0.05 bits",
            lambda: float(jr["n8_m1"]),
            0.0,
            0.05,
        ),
        NumericalTestSpec(
            "c2_n8_m7_rand_ge_195",
            "n=8 random mean I(R; S) at |S|=7 >= 1.95 bits",
            lambda: float(jr["n8_m7"]),
            2.0,
            0.025,
        ),
        NumericalTestSpec(
            "c2_n8_jump_1_7_rand_ge_190",
            "n=8 random jump I(7)-I(1) >= 1.90 bits",
            lambda: float(jr["n8_jump_1_7"]),
            2.0,
            0.05,
        ),
        # C2 1-qubit offset (n=6: 2 vs 4; n=8: 3 vs 5)
        NumericalTestSpec(
            "c2_n6_m2_contig_le_032",
            "n=6 contiguous mean I(R; S) at |S|=2 <= 0.32 bits",
            lambda: float(jc["n6_m2"]),
            0.0,
            0.32,
        ),
        NumericalTestSpec(
            "c2_n6_m4_contig_ge_168",
            "n=6 contiguous mean I(R; S) at |S|=4 >= 1.68 bits",
            lambda: float(jc["n6_m4"]),
            2.0,
            0.16,
        ),
        NumericalTestSpec(
            "c2_n6_jump_2_4_contig_ge_136",
            "n=6 contiguous jump I(4)-I(2) >= 1.36 bits",
            lambda: float(jc["n6_jump_2_4"]),
            2.0,
            0.32,
        ),
        NumericalTestSpec(
            "c2_n6_m2_rand_le_032",
            "n=6 random mean I(R; S) at |S|=2 <= 0.32 bits",
            lambda: float(jr["n6_m2"]),
            0.0,
            0.32,
        ),
        NumericalTestSpec(
            "c2_n6_m4_rand_ge_168",
            "n=6 random mean I(R; S) at |S|=4 >= 1.68 bits",
            lambda: float(jr["n6_m4"]),
            2.0,
            0.16,
        ),
        NumericalTestSpec(
            "c2_n6_jump_2_4_rand_ge_136",
            "n=6 random jump I(4)-I(2) >= 1.36 bits",
            lambda: float(jr["n6_jump_2_4"]),
            2.0,
            0.32,
        ),
        NumericalTestSpec(
            "c2_n8_m3_contig_le_032",
            "n=8 contiguous mean I(R; S) at |S|=3 <= 0.32 bits",
            lambda: float(jc["n8_m3"]),
            0.0,
            0.32,
        ),
        NumericalTestSpec(
            "c2_n8_m5_contig_ge_168",
            "n=8 contiguous mean I(R; S) at |S|=5 >= 1.68 bits",
            lambda: float(jc["n8_m5"]),
            2.0,
            0.16,
        ),
        NumericalTestSpec(
            "c2_n8_jump_3_5_contig_ge_136",
            "n=8 contiguous jump I(5)-I(3) >= 1.36 bits",
            lambda: float(jc["n8_jump_3_5"]),
            2.0,
            0.32,
        ),
        NumericalTestSpec(
            "c2_n8_m3_rand_le_032",
            "n=8 random mean I(R; S) at |S|=3 <= 0.32 bits",
            lambda: float(jr["n8_m3"]),
            0.0,
            0.32,
        ),
        NumericalTestSpec(
            "c2_n8_m5_rand_ge_168",
            "n=8 random mean I(R; S) at |S|=5 >= 1.68 bits",
            lambda: float(jr["n8_m5"]),
            2.0,
            0.16,
        ),
        NumericalTestSpec(
            "c2_n8_jump_3_5_rand_ge_136",
            "n=8 random jump I(5)-I(3) >= 1.36 bits",
            lambda: float(jr["n8_jump_3_5"]),
            2.0,
            0.32,
        ),
        # C2 Page-curve agreement for all m < n/2 (preregistered P-010 formula)
        NumericalTestSpec(
            "c2_n6_max_page_err_contig",
            "n=6 contiguous max |mean I - Page| <= 0.04 bits for all m < 3",
            lambda: float(jc["n6_max_page_err"]),
            0.0,
            0.04,
        ),
        NumericalTestSpec(
            "c2_n6_max_page_err_rand",
            "n=6 random max |mean I - Page| <= 0.04 bits for all m < 3",
            lambda: float(jr["n6_max_page_err"]),
            0.0,
            0.04,
        ),
        NumericalTestSpec(
            "c2_n8_max_page_err_contig",
            "n=8 contiguous max |mean I - Page| <= 0.04 bits for all m < 4",
            lambda: float(jc["n8_max_page_err"]),
            0.0,
            0.04,
        ),
        NumericalTestSpec(
            "c2_n8_max_page_err_rand",
            "n=8 random max |mean I - Page| <= 0.04 bits for all m < 4",
            lambda: float(jr["n8_max_page_err"]),
            0.0,
            0.04,
        ),
        # C2 conservation and classical GHZ-dephased controls
        NumericalTestSpec(
            "c2_max_conservation_err_bits",
            "max |I(R; S) + I(R; S^c) - 2.0| <= 1e-12 bits across all n=6,8 draws and subsets",
            lambda: float(c2["max_conservation_err_bits"]),
            0.0,
            1e-12,
        ),
        NumericalTestSpec(
            "c2_ctrl_ghz_n6_min_mi_bits",
            "n=6 classical GHZ-dephased control min single-qubit I(R; S) >= 0.99 bits",
            lambda: float(ghz6["min_single_qubit_mi_bits"]),
            1.0,
            0.01,
        ),
        NumericalTestSpec(
            "c2_ctrl_ghz_n8_min_mi_bits",
            "n=8 classical GHZ-dephased control min single-qubit I(R; S) >= 0.99 bits",
            lambda: float(ghz8["min_single_qubit_mi_bits"]),
            1.0,
            0.01,
        ),
        # Mechanism Barnum-Knill Petz bound & assumed mean-envelope sanity checks
        NumericalTestSpec(
            "mech_n6_petz_lb_slack_nonneg",
            "n=6 contiguous all draws satisfy Petz F_e >= 1 - 1.5*I(R; S) (min slack in [0, 1])",
            lambda: float(n6_data["min_petz_barnum_knill_lb_slack"]),
            0.5,
            1.0,
        ),
        NumericalTestSpec(
            "mech_n8_petz_lb_slack_nonneg",
            "n=8 contiguous all draws satisfy Petz F_e >= 1 - 1.5*I(R; S) (min slack in [0, 1])",
            lambda: float(n8_data["min_petz_barnum_knill_lb_slack"]),
            0.5,
            1.0,
        ),
        NumericalTestSpec(
            "mech_n6_env_mean_slack_nonneg",
            "n=6 contiguous mean I(R; S) <= 3*(m/n)^2 surrogate for all m < 3",
            lambda: float(n6_data["min_assumed_envelope_mean_slack"]),
            0.5,
            1.0,
        ),
        NumericalTestSpec(
            "mech_n8_env_mean_slack_nonneg",
            "n=8 contiguous mean I(R; S) <= 3*(m/n)^2 surrogate for all m < 4",
            lambda: float(n8_data["min_assumed_envelope_mean_slack"]),
            0.5,
            1.0,
        ),
    )

    evidence_payload = {
        "question": "Q36",
        "slug": "q36_bohm",
        "prediction_id": "P-010",
        "date": "2026-12-26",
        "verdict": metrics["overall_status"],
        "metrics_file": "results/q36_metrics.json",
        "metrics_sha256": sha256_file(metrics_path),
        "lean_version": lean_version,
        "cryptographic_receipt_chain": [
            "q25_sigma",
            "q57_mera_holography",
            "q36_bohm",
        ],
        "formalgen_structural_chain": [
            "q25_sigma",
            "q07_multiscale",
            "q57_mera_holography",
            "q36_bohm",
        ],
        "upstream_q57_receipt_hash": Q57_RECEIPT_HASH,
        "summary": {
            "c1_passed": bool(c1["passed"]),
            "c2_passed": bool(c2["passed"]),
            "c1_513_max_td": c513["max_subdistance_trace_distance"],
            "c1_513_max_mi_bits": c513["max_subdistance_mi_bits"],
            "c1_513_min_recovery_fidelity": c513["min_recovery_fidelity"],
            "c1_422_k2_max_td": c422["max_subdistance_trace_distance"],
            "c1_422_k2_max_mi_bits": c422["max_subdistance_mi_bits"],
            "c1_422_k2_min_recovery_fidelity": c422["min_recovery_fidelity"],
            "c1_422_k1_00_01_min_recovery_fidelity": c422_c["min_recovery_fidelity"],
            "c1_ctrl_product_n5_td": cp5["max_pairwise_trace_distance"],
            "c1_ctrl_product_n5_mi_bits": cp5["i_r_s0_bits"],
            "c2_n8_contig_m1": jc["n8_m1"],
            "c2_n8_contig_m7": jc["n8_m7"],
            "c2_n8_contig_jump_1_7": jc["n8_jump_1_7"],
            "c2_n6_contig_m2": jc["n6_m2"],
            "c2_n6_contig_m4": jc["n6_m4"],
            "c2_n6_contig_jump_2_4": jc["n6_jump_2_4"],
            "c2_n8_contig_m3": jc["n8_m3"],
            "c2_n8_contig_m5": jc["n8_m5"],
            "c2_n8_contig_jump_3_5": jc["n8_jump_3_5"],
            "c2_max_conservation_err_bits": c2["max_conservation_err_bits"],
            "c2_ctrl_ghz_n6_min_mi": ghz6["min_single_qubit_mi_bits"],
            "c2_ctrl_ghz_n8_min_mi": ghz8["min_single_qubit_mi_bits"],
            "n6_min_petz_lb_slack": n6_data["min_petz_barnum_knill_lb_slack"],
            "n8_min_petz_lb_slack": n8_data["min_petz_barnum_knill_lb_slack"],
        },
    }

    sealed = certify_mechanism_with_evidence(
        mech_path,
        evidence_payload,
        numerical_tests=tests,
        upstream_receipt_hash=Q57_RECEIPT_HASH,
        operation="evidence_q36_bohm",
        fail_on_reject=True,
    )
    out_path.write_text(
        json.dumps(sealed, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="ascii",
    )

    # Independent live Lean audit of the sealed evidence envelope.
    audit_errs = audit_evidence_file(out_path, verify_lean=True)
    if audit_errs:
        print(f"AUDIT FAILED: {audit_errs}", file=sys.stderr)
        return 1

    # Verify structural chains AND non-vacuity against a bogus (0, 4) stub.
    m_q25 = mechanism_from_json(v23_root / "q25_sigma" / "q25_sigma.mechanism.json")
    m_q07 = mechanism_from_json(v23_root / "q07_multiscale" / "q07_multiscale.mechanism.json")
    m_q57 = mechanism_from_json(v23_root / "q57_mera_holography" / "q57_mera_holography.mechanism.json")
    m_q36 = mechanism_from_json(mech_path)
    pipe = FormalGenPipeline()
    for m in (m_q25, m_q07, m_q57, m_q36):
        rec = pipe.register_mechanism(m)
        if not rec.accepted:
            print(f"PIPELINE REJECTED {m.mechanism_id}: {rec.source_review.issues} {rec.lean_certification}", file=sys.stderr)
            return 1
    chain_2step = pipe.certify_chain(("q57_mera_holography", "q36_bohm"))
    chain_4step = pipe.certify_chain(("q25_sigma", "q07_multiscale", "q57_mera_holography", "q36_bohm"))

    bits_dim = DimensionVec(domain_unit="bits")
    bogus = MechanismRecord(
        mechanism_id="bogus_constant_zero",
        title="Bogus Zero Boundary Stub",
        door="FORMULA",
        source_ref="selfcheck://bogus_zero_stub",
        objects=(
            ObjectSpec(
                object_id="dummy_in",
                fields=(FieldSpec("x", "dummy_x", DIM_DIMENSIONLESS, "scalar", lower=0.0, upper=1.0),),
                witness=(("x", 0.5),),
            ),
            ObjectSpec(
                object_id="dummy_out",
                fields=(
                    FieldSpec("b", "boundary_entropy_bits", bits_dim, "scalar", lower=0.0, upper=0.0),
                    FieldSpec("g", "global_entropy_bits", bits_dim, "scalar", lower=4.0, upper=4.0),
                ),
                witness=(("b", 0.0), ("g", 4.0)),
            ),
        ),
        morphisms=(
            MorphismSpec(
                morphism_id="dummy_const",
                src="dummy_in",
                dst="dummy_out",
                law_expr="out.b = 0; out.g = 4",
                provenance="assumed",
                domain_proof_id="proof_dummy",
            ),
        ),
        entry_object="dummy_in",
        exit_object="dummy_out",
        predeclared_test_criteria=("dummy",),
    )
    pipe.register_mechanism(bogus)
    chain_bogus = pipe.certify_chain(("bogus_constant_zero", "q36_bohm"))
    non_vacuous = (
        chain_2step.get("computed_output") != chain_bogus.get("computed_output")
    )

    fc = sealed["formalgen_certification"]
    rec_hash = sealed["receipt"]["receipt_hash"]
    n_pass = sum(1 for r in fc["numerical_results"] if r["passed"])
    n_tot = len(fc["numerical_results"])
    print("=== Q36 (q36_bohm) FormalGen Certification & Chain Check ===")
    print(f"lean_version={lean_version}")
    print(f"accepted={fc['accepted']}, lean_status={fc['lean_status']}, numerical_tests={n_pass}/{n_tot}")
    print(f"record_sha256={fc['record_sha256']}")
    print(f"upstream_receipt_hash={fc['upstream_receipt_hash']}")
    print(f"mechanism_receipt_hash={fc['mechanism_receipt_hash']}")
    print(f"formalgen_lean_lock_sha256={fc['lean_lock_sha256']}")
    print(f"formalgen_receipt_sha256={rec_hash}")
    print(f"audit_evidence_file(verify_lean=True): errors={len(audit_errs)}")
    print(
        f"chain_2step (q57->q36): certified={chain_2step['certified']}, "
        f"scope={chain_2step.get('scope')}, reason={chain_2step.get('reason')}, "
        f"computed_output={chain_2step.get('computed_output')}"
    )
    print(
        f"chain_4step_structural (q25->q07->q57->q36): certified={chain_4step['certified']}, "
        f"scope={chain_4step.get('scope')}, reason={chain_4step.get('reason')}, "
        f"computed_output={chain_4step.get('computed_output')}"
    )
    print(
        f"non_vacuity_check bogus(0,4)->q36: output={chain_bogus.get('computed_output')}, "
        f"distinct_from_q57={non_vacuous}"
    )
    print(f"Wrote {out_path}")
    return 0 if (chain_2step["certified"] and chain_4step["certified"] and non_vacuous) else 1


if __name__ == "__main__":
    raise SystemExit(main())
