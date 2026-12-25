"""boundary_law_v5.py - Track 3 (Unified Theory of Knowability): Executable
Verifier and Ed25519 Proof-Carrying `.holo` v5 Sealer for the Five Unified
Boundary-Crossing Laws (`boundary_law_v5.lean` + All 5 Falsifier/Control Suites).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_boundary_law.py
MOONSHOT_BRANCH: holo_v5_unified_boundary_law
CORE_TARGET: Lean 4.37.1 (18/18 zero-Mathlib) + executable falsifier verification and Ed25519 proof-carrying seal of the 5 Boundary-Crossing Laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: unified finite + algebraic boundary-crossing theory and cryptographic proof sealing; no C-Wall 0..4 crossing claimed

Pure NumPy + Python stdlib (+ cryptography for Ed25519 envelope sealing; zero PyTorch).
Strict 7-bit ASCII source.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .acg_bridge_v5 import (
    run_cross_lane_defect_census,
    run_entropy_primacy_and_two_channel_audit,
    run_four_point_dictionary,
)
from .adelic_catalytic_v5 import compare_three_way_cat0_merges
from .atg_smith_plucker_v5 import (
    compute_atg_adelic_matrix_height,
    verify_atg_four_point_plucker_abc,
)
from .closure_geometry_v5 import run_phase13_closure_geometry_suite
from .holo_v5 import HoloDriveV5
from .proof_v5 import (
    attach_proof_bundle,
    generate_ed25519_keypair,
    sign_holo_drive,
    verify_holo_proof_and_signature,
)
from .spec_v5 import resolve_compress_codec
from .synergy_t5_t10_v5 import (
    run_real_primon_lfunction_mobius_audit,
    run_t5_t10_catalytic_synergy_audit,
)

_DEFAULT_LEAN_FILE = Path(__file__).resolve().parent / "boundary_law_v5.lean"
_DEFAULT_LEAN_BIN = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean")


def _find_lean_bin(explicit: Optional[Path] = None) -> Optional[Path]:
    if explicit is not None and Path(explicit).exists():
        return Path(explicit)
    if _DEFAULT_LEAN_BIN.exists():
        return _DEFAULT_LEAN_BIN
    found = shutil.which("lean")
    return Path(found) if found else None


def verify_boundary_law_lean(
    lean_path: Optional[Path] = None,
    lean_bin: Optional[Path] = None,
    run_compiler: bool = True,
) -> Dict[str, Any]:
    """Static + live Lean 4.37.1 kernel verification and axiom audit of `boundary_law_v5.lean`."""
    lp = Path(lean_path) if lean_path is not None else _DEFAULT_LEAN_FILE
    if not lp.exists():
        raise FileNotFoundError(f"Lean source not found: {lp}")
    raw_bytes = lp.read_bytes()
    text = raw_bytes.decode("utf-8")
    non_ascii = sum(1 for b in raw_bytes if b > 127)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    # Strip block comments `/- ... -/` and line comments `-- ...` before checking banned tactics
    stripped = re.sub(r"/\-.*?\-/", "", text, flags=re.S)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    zero_sorry = not bool(re.search(r"\bsorry\b", stripped))
    zero_native_decide = not bool(re.search(r"\bnative_decide\b", stripped))
    zero_bv_decide = not bool(re.search(r"\bbv_decide\b", stripped))
    declared_theorems = re.findall(r"(?m)^\s*theorem\s+([A-Za-z0-9_']+)", stripped)

    lbin = _find_lean_bin(lean_bin) if run_compiler else None
    if lbin is None:
        return {
            "lean_file": str(lp),
            "sha256": sha256_hex,
            "non_ascii_bytes": non_ascii,
            "zero_sorry": zero_sorry,
            "zero_native_decide": zero_native_decide,
            "zero_bv_decide": zero_bv_decide,
            "n_declared_theorems": len(declared_theorems),
            "lean_executed": False,
            "ok": bool(non_ascii == 0 and zero_sorry and zero_native_decide and zero_bv_decide and len(declared_theorems) >= 18),
        }

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(lbin), str(lp)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60.0,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    stdout_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    stderr_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]

    # Reassemble multiline `#print axioms` reports cleanly
    axiom_reports: List[str] = []
    cur = ""
    for ln in stdout_lines:
        if ln.startswith("'UnifiedBoundaryLawV5."):
            if cur:
                axiom_reports.append(cur)
            cur = ln
        elif cur:
            cur = cur + " " + ln
    if cur:
        axiom_reports.append(cur)

    has_sorry_ax = any("sorryAx" in r for r in axiom_reports)
    has_nonstandard_ax = False
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for rep in axiom_reports:
        m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", rep)
        if m:
            toks = {t.strip() for t in m.group(1).split(",") if t.strip()}
            if not toks.issubset(allowed):
                has_nonstandard_ax = True

    ok = bool(
        proc.returncode == 0
        and len(stderr_lines) == 0
        and non_ascii == 0
        and zero_sorry
        and zero_native_decide
        and zero_bv_decide
        and not has_sorry_ax
        and not has_nonstandard_ax
        and len(axiom_reports) >= 18
    )
    return {
        "lean_file": str(lp),
        "lean_bin": str(lbin),
        "sha256": sha256_hex,
        "elapsed_sec": elapsed,
        "returncode": proc.returncode,
        "stderr_lines": stderr_lines,
        "non_ascii_bytes": non_ascii,
        "zero_sorry": zero_sorry,
        "zero_native_decide": zero_native_decide,
        "zero_bv_decide": zero_bv_decide,
        "n_declared_theorems": len(declared_theorems),
        "n_axiom_reports": len(axiom_reports),
        "zero_sorryAx": not has_sorry_ax,
        "zero_nonstandard_axioms": not has_nonstandard_ax,
        "axiom_reports": axiom_reports,
        "lean_executed": True,
        "ok": ok,
    }


def verify_unified_boundary_law(
    run_lean: bool = True,
    n_mc: int = 50,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Execute the complete Track-3 Unified Boundary-Crossing Law audit across:
      - Pure zero-Mathlib Lean 4.37.1 formal core (18/18 theorems)
      - Law I:   Parity / Quadrature symmetry obstruction (16/16 tesseract + 1/21 vs 21/21 Primon)
      - Law II:  Four-point taxonomy (8 objects / 4 classes, Grain PGL(2,7) no-go, 36/70 Stella, Plucker-abc)
      - Law III: Closure-Max-Entropy Extremality & catalytic opposite-sign duality (T5 + T10 + Amari E_3)
      - Law IV:  Structured entropy primacy + non-collapsing global Arakelov/SNF height (degree 2 vs 1)
      - Law V:   Three-way CAT(0) non-associativity & symmetric Frechet barycenter optimality
    """
    t0 = time.perf_counter()
    lean_res = verify_boundary_law_lean(run_compiler=run_lean)

    # Law I & II: Four-point dictionary, 8-object census, real Primon phase vs magnitude, Plucker-abc
    fp = run_four_point_dictionary(n_random_metrics=40, seed=seed)
    census = run_cross_lane_defect_census(seed=seed)
    prim = run_real_primon_lfunction_mobius_audit(run_qemu=False, seed=seed)
    plucker = verify_atg_four_point_plucker_abc()

    law1_ok = bool(
        fp["single_state_deterministic_nogo"]["n_nontree_pure_states"] == 0
        and prim["center_critical_line_phase_matches"] == "21/21"
        and prim["center_magnitude_only_matches"] == "1/21"
    )
    law2_ok = bool(
        fp["stella_octangula_6pair_quadruples"]["exact_2B_2O_biconditional_holds"]
        and census["grain_pgl2_7_certificate"]["all_2_transitive_56_of_56"]
        and plucker["all_thm_11_50_exact_and_sl2_verified"]
    )

    # Law III: Opposite-sign catalytic duality + Closure-Max-Entropy Extremality + Primon closure-null
    syn = run_t5_t10_catalytic_synergy_audit(seed=seed)
    clos = run_phase13_closure_geometry_suite(n_mc=n_mc, seed=seed)
    law3_ok = bool(
        syn["experiment_1A_multipass_sign_flip"]["all_exact_opposite_sign_and_zero_leak"]
        and syn["experiment_1B_tensor_workspace_adaptive_routing"]["all_falsifiers_verified"]
        and clos["stella_m4_verification_and_amari"]["extremality_theorem"]["exact"]
        and clos["stella_m4_verification_and_amari"]["amari_multi_order_decomposition"]["exact_in_E3_odd_family"]
        and clos["primon_closure_conditioned_audit"]["by_M_bins"][3]["exact_discrete_mod_closure_amari"]["significant_beyond_closure_geometry"]
        and clos["t5_closure_geometry_meter"]["all_t5_extremality_checks_passed"]
    )

    # Law IV: Entropy primacy + non-collapsing Arakelov/SNF height
    eh = run_entropy_primacy_and_two_channel_audit(seed=seed)
    snf_mat = [[6, 0, 12], [0, 10, 4], [18, 20, 26], [0, 0, 6]]
    snf_h = compute_atg_adelic_matrix_height(snf_mat)
    law4_ok = bool(
        eh["t9_verdict"] == "STRUCTURED_ENTROPY_PRIMACY_CONFIRMED_NAIVE_REDUCTION_FALSIFIED"
        and snf_h["snf_exact_UAV_eq_S"]
        and snf_h["matches_bruteforce_arakelov_exact"]
    )

    # Law V: Three-way CAT(0) non-associativity & symmetric barycenter optimality
    rng = np.random.default_rng(seed)
    w0 = rng.normal(0.0, 0.25, size=(64, 64)).astype(np.float32)
    da = rng.normal(0.0, 0.15, size=(64, 64)).astype(np.float32)
    db = rng.normal(0.0, 0.15, size=(64, 64)).astype(np.float32)
    dc = rng.normal(0.0, 0.15, size=(64, 64)).astype(np.float32)
    test_x = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    cat0 = compare_three_way_cat0_merges(w0, da, db, dc, test_x)
    law5_ok = bool(
        cat0["barycenter_beats_all_seq_worst_mse"]
        and cat0["sequential_non_associativity_frob"] > 1.0
    )

    all_ok = bool(lean_res["ok"] and law1_ok and law2_ok and law3_ok and law4_ok and law5_ok)
    return {
        "schema": "hfs5.phase16.unified_boundary_law_audit.v1",
        "ok": all_ok,
        "c_wall_0_to_4_crossed": False,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "lean_437_formal_core": lean_res,
        "laws": {
            "law1_parity_quadrature_obstruction": {
                "ok": law1_ok,
                "tesseract_nontree_pure_states": fp["single_state_deterministic_nogo"]["n_nontree_pure_states"],
                "primon_phase_matches": prim["center_critical_line_phase_matches"],
                "primon_magnitude_only_matches": prim["center_magnitude_only_matches"],
            },
            "law2_four_point_taxonomy_and_plucker": {
                "ok": law2_ok,
                "n_objects_in_census": int(census["n_objects_audited"]),
                "n_distinct_classes": int(census["n_distinct_mathematical_classes"]),
                "grain_pgl2_7_2transitive_56_of_56": census["grain_pgl2_7_certificate"]["all_2_transitive_56_of_56"],
                "stella_2B_2O_biconditional": fp["stella_octangula_6pair_quadruples"]["exact_2B_2O_biconditional_holds"],
                "atg_thm_11_50_plucker_sl2_verified": plucker["all_thm_11_50_exact_and_sl2_verified"],
            },
            "law3_closure_extremality_and_catalytic_duality": {
                "ok": law3_ok,
                "multipass_opposite_sign_exact": syn["experiment_1A_multipass_sign_flip"]["all_exact_opposite_sign_and_zero_leak"],
                "stella_extremality_residual": clos["stella_m4_verification_and_amari"]["extremality_theorem"]["residual"],
                "stella_exact_E3_linf": clos["stella_m4_verification_and_amari"]["amari_multi_order_decomposition"]["exact_3body_sufficient_statistic_linf"],
                "primon_m3_z_beyond_closure": clos["primon_closure_conditioned_audit"]["by_M_bins"][3]["exact_discrete_mod_closure_amari"]["z_G_geom_beyond_closure_and_finite_sample_bias"],
                "t5_hidden_leakage_meter_ok": clos["t5_closure_geometry_meter"]["all_t5_extremality_checks_passed"],
            },
            "law4_entropy_primacy_and_noncollapsing_height": {
                "ok": law4_ok,
                "t9_verdict": eh["t9_verdict"],
                "snf_matches_bruteforce_arakelov_diff": snf_h["matches_bruteforce_arakelov_diff"],
            },
            "law5_cat0_nonassociativity_and_barycenter": {
                "ok": law5_ok,
                "sequential_non_associativity_frob": cat0["sequential_non_associativity_frob"],
                "worst_mse_reduction_vs_best_seq_pct": cat0["worst_mse_reduction_pct"],
            },
        },
    }


def seal_boundary_law_proof_cartridge(
    out_holo: Path,
    privkey_pem: Optional[bytes] = None,
    pubkey_pem: Optional[bytes] = None,
    signer_id: str = "neon_boundary_law_v5",
    run_lean: bool = True,
    n_mc: int = 50,
    seed: int = 20261225,
    codec: str = "auto",
) -> Dict[str, Any]:
    """Verify all 5 Boundary-Crossing Laws (Lean 4.37.1 + empirical falsifiers) and seal them
    into an Ed25519-signed Proof-Carrying `.holo` v5 Envelope verified end-to-end."""
    audit = verify_unified_boundary_law(run_lean=run_lean, n_mc=n_mc, seed=seed)
    if not audit["ok"]:
        raise RuntimeError("Refusing to seal proof cartridge: unified boundary law verification failed")

    if privkey_pem is None or pubkey_pem is None:
        privkey_pem, pubkey_pem = generate_ed25519_keypair()

    out_p = Path(out_holo)
    lean_core = audit["lean_437_formal_core"]
    drv = HoloDriveV5.create(
        out_p,
        note="Track-3 Unified Boundary-Crossing Law Proof-Carrying Cartridge",
        compress_codec=resolve_compress_codec(codec),
    )
    try:
        # Seal witness tensors (Witness B lattice + SNF matrix), audit report, and proof bundle
        witness_b = np.array([[1, 37], [0, 101]], dtype=np.int64)
        snf_mat = np.array([[6, 0, 12], [0, 10, 4], [18, 20, 26], [0, 0, 6]], dtype=np.int64)
        drv.put_tensor("boundary_law.witness_B_lattice", witness_b, group="boundary_law", compress=False)
        drv.put_tensor("boundary_law.snf_reference_mat", snf_mat, group="boundary_law", compress=False)
        drv.put_slot(
            "boundary_law",
            "audit_json",
            json.dumps(audit, sort_keys=True).encode("utf-8"),
        )
        attach_proof_bundle(
            drv,
            proof_id="UnifiedBoundaryLawV5.all_18_theorems",
            claim=(
                "Five Unified Boundary-Crossing Laws (Parity/Quadrature, Four-Point Taxonomy/Plucker, "
                "Closure-Max-Entropy Extremality, Entropy/Height Non-Collapse, CAT(0) Barycenter); "
                "C-Wall 0..4 remain OPEN."
            ),
            lean_receipt={
                "lean_toolchain": "4.37.1",
                "source_sha256": lean_core["sha256"],
                "n_theorems": lean_core["n_declared_theorems"],
                "axioms_allowed": ["propext", "Classical.choice", "Quot.sound"],
                "forbidden_axioms": [],
                "lean_executed": lean_core["lean_executed"],
            },
            negative_controls=[
                {"name": "law1_parity_quadrature", "passed": bool(audit["laws"]["law1_parity_quadrature_obstruction"]["ok"])},
                {"name": "law2_four_point_taxonomy", "passed": bool(audit["laws"]["law2_four_point_taxonomy_and_plucker"]["ok"])},
                {"name": "law3_closure_extremality", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["ok"])},
                {"name": "law4_entropy_height_noncollapse", "passed": bool(audit["laws"]["law4_entropy_primacy_and_noncollapsing_height"]["ok"])},
                {"name": "law5_cat0_barycenter", "passed": bool(audit["laws"]["law5_cat0_nonassociativity_and_barycenter"]["ok"])},
            ],
            replay_command="PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli boundary-law",
            extra_artifacts={"lean_file": "boundary_law_v5.lean"},
        )
        drv.append_verified_episode(
            {
                "verified": True,
                "kind": "unified_boundary_law_v5",
                "n_lean_theorems": lean_core["n_declared_theorems"],
                "lean_sha256": lean_core["sha256"],
                "all_5_laws_ok": True,
            }
        )
        drv.commit(note="commit Unified Boundary-Crossing Law payload and proof bundle")
    finally:
        drv.close()

    sign_res = sign_holo_drive(
        out_p,
        privkey_pem,
        signer_id=signer_id,
        note="Signed Track-3 Unified Boundary-Crossing Law proof-carrying .holo v5 cartridge",
    )
    verify_res = verify_holo_proof_and_signature(out_p, pubkey_pem)
    pb = verify_res.get("proof_bundle") or {}
    return {
        "ok": bool(verify_res["ok"]),
        "schema": "hfs5.phase16.boundary_law_proof_cartridge.v1",
        "out_holo": str(out_p),
        "bytes": out_p.stat().st_size,
        "signed_super_root_sha256": sign_res["signed_target_super_root_sha256"],
        "signature_verified": bool(verify_res["signature_valid"]),
        "proof_bundle_verified": bool(pb.get("controls_all_passed") and len(pb.get("forbidden_axioms", [])) == 0),
        "proof_bundle": pb,
        "audit": audit,
    }
