#!/usr/bin/env python3
"""Round-2 adversarial re-audit for Q36 (q36_bohm, P-010) after remediation.

Checks every Round-1 severe defect and attacks the new mechanism laws:
1. Non-vacuous input-dependent bridge `3*(b/g)^2`: distinct outputs across
   q57->q36, bogus_constant_zero(0,4)->q36, bogus_quarter(1,4)->q36, and
   boundary (1.6,4.0)->q36; checks upper-envelope validity vs Q36 C1/C2 means
   and vs 4000-draw population means (and checks edge case n=4, m=1 outside Q36).
2. Derived morphism `complement_recovery_and_purity_bound`: zero guard/domain
   mismatch across [0.0, 0.48] x [1.0, 1.0]; exact Schmidt purity identity
   S(R|S^c) = I(R;S) - S(R); analytical & empirical audit of
   F_e(R_Petz) >= F_e(R_opt)^2 >= 2^(-2*I) >= 1 - 2*ln(2)*I >= 1 - 1.5*I across
   Haar n=6,8 (both contiguous and random, 200 draws each), n=4 (200 draws),
   plus adversarial non-Haar amplitude-damping, dephasing, and random-bias
   isometric encoders across I(R; S) in (0, 0.48].
3. Entry domain b <= 0.40*g, wire relabeling `logical_mutual_info_bits`,
   exit box [0.28, 1.0] x [-1.0, -0.52], linear equality
   restoration_fidelity + 1.5*conditional_entropy_bits == -0.5, exact Lean 4.37.1
   obligations emitted by `record_obligations`, and `audit_evidence_file(..., verify_lean=True)`.
4. `page_mi_exact_pure_bits`, `page_mi_isometric_leading_bits`, `[[4,2,2]]`
   k=1 {|00>,|01>}, `56/56` NumericalTestSpec checks & metrics linkage,
   `Lean 4.35` docstring removal, and receipt/structural chain separation.

Never reads VERDICT.md, v2_2/, or QCAT_HOLO/. Does not modify existing files.
Strict 7-bit ASCII.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

QDIR = Path(__file__).resolve().parents[1]
V23_ROOT = QDIR.parent
LAB_ROOT = V23_ROOT.parents[2]
FG_DIR = LAB_ROOT / "FORMALGEN"
RUN_SCRIPT = QDIR / "scripts" / "run_q36_bohm.py"
SEAL_SCRIPT = QDIR / "scripts" / "seal_q36_evidence.py"
MECH_PATH = QDIR / "q36_bohm.mechanism.json"
METRICS_PATH = QDIR / "results" / "q36_metrics.json"
EVIDENCE_PATH = QDIR / "results" / "evidence_q36.json"

I2 = np.eye(2, dtype=np.complex128)
BELL2 = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run_module():
    spec = importlib.util.spec_from_file_location("q36_r2_audit", str(RUN_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def indep_svd_ent_bits(psi: np.ndarray, n: int, keep: List[int]) -> float:
    drop = [i for i in range(n) if i not in keep]
    if not keep or not drop:
        return 0.0
    mat = psi.reshape([2] * n).transpose(keep + drop).reshape(1 << len(keep), 1 << len(drop))
    sv = np.linalg.svd(mat, compute_uv=False)
    p = sv * sv
    p = p[p > 0.0]
    return float(-np.sum(p * np.log2(p)))


def petz_fe_and_mi(mod, iso: np.ndarray, n_qubits: int, subset_s: List[int]) -> Tuple[float, float, float, float, float]:
    """Return (I(R;S), S(R|S^c), F_e(Petz), tp_err, F_Uhlmann(rho_RS, rho_R x rho_S))."""
    sc = [q for q in range(n_qubits) if q not in subset_s]
    psi = mod.build_purified_bell(iso)
    n_tot = n_qubits + 1
    s_idx = [1 + q for q in subset_s]
    sc_idx = [1 + q for q in sc]

    s_r = indep_svd_ent_bits(psi, n_tot, [0])
    s_s = indep_svd_ent_bits(psi, n_tot, s_idx)
    s_sc = indep_svd_ent_bits(psi, n_tot, sc_idx)
    s_rs = indep_svd_ent_bits(psi, n_tot, [0] + s_idx)
    s_rsc = indep_svd_ent_bits(psi, n_tot, [0] + sc_idx)
    mi_s = s_r + s_s - s_rs
    s_r_given_sc = s_rsc - s_sc

    # Uhlmann fidelity F(rho_RS, rho_R x rho_S)
    rho_r = mod.rdm_from_pure(psi, n_tot, [0])
    rho_s = mod.rdm_from_pure(psi, n_tot, s_idx)
    rho_rs = mod.rdm_from_pure(psi, n_tot, [0] + s_idx)
    sigma_prod = np.kron(rho_r, rho_s)
    ev_sig, U_sig = np.linalg.eigh(mod.hermitian_sym(sigma_prod))
    ev_sig = np.maximum(ev_sig, 0.0)
    sqrt_sig = (U_sig * np.sqrt(ev_sig)[np.newaxis, :]) @ U_sig.conj().T
    mid = mod.hermitian_sym(sqrt_sig @ rho_rs @ sqrt_sig)
    ev_mid = np.maximum(np.linalg.eigvalsh(mid), 0.0)
    f_uhl = float(np.sum(np.sqrt(ev_mid)) ** 2)

    # Exact Petz recovery map (sigma_L = I_2/2)
    ke, _ = mod.erasure_kraus_operators(iso, n_qubits, sc)
    kr, tp_err = mod.build_petz_recovery_map(ke, 2)
    rho_rsc = mod.rdm_from_pure(psi, n_tot, [0] + sc_idx)
    rho_rl = mod.apply_channel(rho_rsc, [np.kron(I2, k_op) for k_op in kr])
    fe = float(np.real(np.vdot(BELL2, rho_rl @ BELL2)))
    return mi_s, s_r_given_sc, fe, tp_err, f_uhl


def parse_seal_test_specs() -> List[Tuple[str, float, float]]:
    tree = ast.parse(SEAL_SCRIPT.read_text(encoding="ascii"))
    specs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "NumericalTestSpec":
            tid = ast.literal_eval(node.args[0])
            pred = float(ast.literal_eval(node.args[3]))
            tol = float(ast.literal_eval(node.args[4]))
            specs.append((tid, pred, tol))
    return specs


def main() -> int:
    mod = load_run_module()
    if str(FG_DIR) not in sys.path:
        sys.path.insert(0, str(FG_DIR))
    from formalgen import equations as fg_eq
    from formalgen import lean_certifier as fg_lc
    from formalgen.diagnostics import audit_evidence_file
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import FormalGenPipeline
    from formalgen.schema import (
        DIM_DIMENSIONLESS,
        DimensionVec,
        FieldSpec,
        MechanismRecord,
        MorphismSpec,
        ObjectSpec,
    )
    from formalgen.typing_and_feasibility import point_in_domain, rational

    severe: List[str] = []
    notes: List[str] = []

    mech = mechanism_from_json(MECH_PATH)
    ev = json.loads(EVIDENCE_PATH.read_text(encoding="ascii"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="ascii"))
    fc = ev["formalgen_certification"]
    obj_map = mech.object_map()

    print("=" * 72)
    print("R2-A: FORMALGEN MECHANISM, NON-VACUITY, DOMAIN, SEAL & CHAIN AUDIT")
    print("=" * 72)

    # 1. Toolchain, docstring cleanup, live Lean audit, digests
    lean_bin = fg_lc.find_lean_binary()
    lean_ver = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    seal_text = SEAL_SCRIPT.read_text(encoding="ascii")
    has_435 = "Lean 4.35" in seal_text or "4.35" in seal_text
    ev_errs = audit_evidence_file(EVIDENCE_PATH, verify_lean=True)
    rec_sha_ok = (fc["record_sha256"] == mech.sha256())
    met_sha_ok = (ev["metrics_sha256"] == sha256_file(METRICS_PATH))
    lean_ver_ok = (ev.get("lean_version") == lean_ver and "4.37.1" in lean_ver)
    print(f"[R2-1] lean_version={lean_ver} (matches evidence={lean_ver_ok})")
    print(f"[R2-1] seal_q36_evidence.py mentions '4.35'={has_435}")
    print(f"[R2-1] audit_evidence_file(verify_lean=True) errors={len(ev_errs)} {ev_errs}")
    print(f"[R2-1] record_sha256_ok={rec_sha_ok}, metrics_sha256_ok={met_sha_ok}, lean_lock={fc['lean_lock_sha256']}")
    if has_435 or ev_errs or not rec_sha_ok or not met_sha_ok or not lean_ver_ok:
        severe.append("SEAL_OR_DOC_FAIL")

    # 2. Receipt chain vs structural chain
    ev_q57 = json.loads((V23_ROOT / "q57_mera_holography" / "results" / "evidence_q57.json").read_text(encoding="utf-8"))
    ev_q25 = json.loads((V23_ROOT / "q25_sigma" / "results" / "evidence_q25.json").read_text(encoding="utf-8"))
    ev_q07 = json.loads((V23_ROOT / "q07_multiscale" / "results" / "evidence_q07.json").read_text(encoding="utf-8"))
    q36_to_q57 = (fc["upstream_receipt_hash"] == ev_q57["receipt"]["receipt_hash"])
    q57_to_q25 = (ev_q57["formalgen_certification"]["upstream_receipt_hash"] == ev_q25["receipt"]["receipt_hash"])
    q07_to_q25 = (ev_q07["formalgen_certification"]["upstream_receipt_hash"] == ev_q25["receipt"]["receipt_hash"])
    print(f"[R2-2] cryptographic_receipt_chain={ev.get('cryptographic_receipt_chain')} (q36->q57={q36_to_q57}, q57->q25={q57_to_q25}, q07->q25={q07_to_q25})")
    print(f"[R2-2] formalgen_structural_chain={ev.get('formalgen_structural_chain')}")
    q57_stale = (ev_q57.get("upstream_q25_receipt_hash", "") != ev_q25["receipt"]["receipt_hash"])
    if q57_stale:
        notes.append("NON_Q36_RESIDUAL: evidence_q57.json upstream_q25_receipt_hash remains stale (outside Q36 files)")
    if not (q36_to_q57 and q57_to_q25 and ev.get("cryptographic_receipt_chain") == ["q25_sigma", "q57_mera_holography", "q36_bohm"]):
        severe.append("RECEIPT_CHAIN_MISMATCH")

    # 3. Exact Lean point obligations (verify quadratic & Barnum-Knill formulas are kernel-checked)
    ob = fg_eq.record_obligations(mech)
    lean_pt = ob.lean(mech.sha256())
    pt_lock = fg_lc.equation_lock_sha256(lean_pt)
    print(f"[R2-3] in _FINITE_MODELS={'q36_bohm' in fg_eq._FINITE_MODELS}, evaluated_laws={ob.evaluated_laws}, opaque={ob.opaque_laws}, unresolved={ob.unresolved}")
    print(f"[R2-3] lean_lock match={pt_lock == fc['lean_lock_sha256']}, checks_count={len(ob.checks)}")
    print("[R2-3] Key Lean arithmetic checks emitted:")
    for i, c in enumerate(ob.checks):
        if any(tok in c for tok in ("^", "/", "-61", "119", "3 / 64", "3 / 2", "1 / 2")):
            print(f"       ({i:02d}) {c}")
    # Check mechanization honesty note in mechanism assumptions
    m2 = mech.morphism_map()["complement_recovery_and_purity_bound"]
    honest_note = any("not registered in equations._FINITE_MODELS" in a for a in m2.assumptions)
    print(f"[R2-3] mechanism discloses non-mechanization in _FINITE_MODELS={honest_note}")
    if pt_lock != fc["lean_lock_sha256"] or ob.opaque_laws or ob.unresolved or not honest_note:
        severe.append("LEAN_OBLIGATION_ISSUE")

    # 4. Non-vacuity test: q57->q36 vs bogus(0,4), bogus(1,4), bogus(1.6,4)
    m_q25 = mechanism_from_json(V23_ROOT / "q25_sigma" / "q25_sigma.mechanism.json")
    m_q07 = mechanism_from_json(V23_ROOT / "q07_multiscale" / "q07_multiscale.mechanism.json")
    m_q57 = mechanism_from_json(V23_ROOT / "q57_mera_holography" / "q57_mera_holography.mechanism.json")
    pipe = FormalGenPipeline()
    for mm in (m_q25, m_q07, m_q57, mech):
        rec = pipe.register_mechanism(mm)
        assert rec.accepted, f"Rejected {mm.mechanism_id}: {rec.source_review.issues}"
    c2 = pipe.certify_chain(("q57_mera_holography", "q36_bohm"))
    c4 = pipe.certify_chain(("q25_sigma", "q07_multiscale", "q57_mera_holography", "q36_bohm"))

    bits_dim = DimensionVec(domain_unit="bits")
    def make_stub(mid: str, b: float, g: float) -> MechanismRecord:
        return MechanismRecord(
            mechanism_id=mid, title=mid, door="FORMULA", source_ref=f"audit://{mid}",
            objects=(
                ObjectSpec("di", (FieldSpec("x", "dummy_x", DIM_DIMENSIONLESS, "scalar", lower=0.0, upper=1.0),), witness=(("x", 0.5),)),
                ObjectSpec("do", (
                    FieldSpec("b", "boundary_entropy_bits", bits_dim, "scalar", lower=b, upper=b),
                    FieldSpec("g", "global_entropy_bits", bits_dim, "scalar", lower=g, upper=g),
                ), witness=(("b", b), ("g", g))),
            ),
            morphisms=(MorphismSpec("dc", "di", "do", f"out.b = {b}; out.g = {g}", "assumed", "p"),),
            entry_object="di", exit_object="do", predeclared_test_criteria=("stub",),
        )

    stubs = [("bogus_0_4", 0.0, 4.0), ("bogus_1_4", 1.0, 4.0), ("bogus_16_4", 1.6, 4.0), ("bogus_2_64", 2.0, 64.0)]
    stub_outs = {}
    for sid, b, g in stubs:
        pipe.register_mechanism(make_stub(sid, b, g))
        res = pipe.certify_chain((sid, "q36_bohm"))
        stub_outs[sid] = (res["certified"], res.get("computed_output"))
    print(f"[R2-4] q57->q36: certified={c2['certified']}, output={c2.get('computed_output')}")
    print(f"[R2-4] q25->q07->q57->q36: certified={c4['certified']}, output={c4.get('computed_output')}")
    for sid, val in stub_outs.items():
        print(f"[R2-4] {sid}->q36: certified={val[0]}, output={val[1]}")
    # Verify exact rational values for q57 (1, 32): I = 3/1024, C = -1021/1024, F = 2039/2048
    expected_q57 = {"conditional_entropy_bits": "-1021/1024", "restoration_fidelity": "2039/2048"}
    distinct_ok = (
        c2["certified"] and c4["certified"]
        and c2["computed_output"] == expected_q57
        and c2["computed_output"] != stub_outs["bogus_0_4"][1]
        and c2["computed_output"] != stub_outs["bogus_1_4"][1]
        and c2["computed_output"] != stub_outs["bogus_16_4"][1]
        and stub_outs["bogus_0_4"][1] == {"conditional_entropy_bits": "-1", "restoration_fidelity": "1"}
        and stub_outs["bogus_16_4"][1] == {"conditional_entropy_bits": "-13/25", "restoration_fidelity": "7/25"}
    )
    print(f"[R2-4] non_vacuous_distinct_outputs_ok={distinct_ok}")
    if not distinct_ok:
        severe.append("VACUOUS_OR_WRONG_CHAIN_OUTPUT")
    notes.append("NOTE_RATIO_INVARIANCE: bogus_2_64 (b/g=1/32) yields same output as q57 (1/32), expected because morphism 1 is a function of ratio b/g")
    # Also verify q57 itself still fixes feistel_rounds=[2.0,2.0] and ignores coherence_sigma (outside Q36)
    notes.append("NOTE_Q57_UPSTREAM: q57_mera_holography still fixes feistel_rounds=2.0 with optional coherence_sigma (unchanged, outside Q36 scope)")

    # 5. Entry domain, wire labels, exit box, equality constraint, guard/domain soundness
    entry_obj = obj_map["holographic_enfolding_input"]
    mid_obj = obj_map["implicate_code_distance_state"]
    exit_obj = obj_map["implicate_explicate_recovery_state"]
    print("[R2-5] Entry domain checks (b in [0,8], g in [4,128], b <= 0.40*g):")
    required_in = [
        ("[[4,2,2]] m=1", 1.0, 4.0),
        ("[[5,1,3]] m=1", 1.0, 5.0),
        ("[[5,1,3]] m=2", 2.0, 5.0),
        ("Haar n=6 m=1", 1.0, 6.0),
        ("Haar n=6 m=2", 2.0, 6.0),
        ("Haar n=8 m=1", 1.0, 8.0),
        ("Haar n=8 m=2", 2.0, 8.0),
        ("Haar n=8 m=3", 3.0, 8.0),
        ("Q57 (1,32)", 1.0, 32.0),
        ("Q57 (4,32)", 4.0, 32.0),
        ("Q57 (4,128)", 4.0, 128.0),
    ]
    for lbl, b, g in required_in:
        ok = point_in_domain(entry_obj, {"boundary_entropy_bits": rational(b), "global_entropy_bits": rational(g)})
        print(f"       {lbl:14s} ({b}, {g}) ratio={b/g:.4f} -> in_domain={ok}")
        if not ok:
            severe.append(f"ENTRY_DOMAIN_REJECTS_{lbl}")
    # Out-of-regime rejection check (half-system b/g = 0.50 MUST be rejected)
    half_ok = point_in_domain(entry_obj, {"boundary_entropy_bits": rational(4.0), "global_entropy_bits": rational(8.0)})
    print(f"       half-cut (4,8) ratio=0.5000 -> in_domain={half_ok} (must be False)")
    if half_ok:
        severe.append("ENTRY_DOMAIN_ACCEPTS_HALF_CUT")

    leak_f = mid_obj.field_map()["logical_leakage_bits"]
    ent_f = mid_obj.field_map()["logical_entropy_bits"]
    fid_f = exit_obj.field_map()["restoration_fidelity"]
    cond_f = exit_obj.field_map()["conditional_entropy_bits"]
    print(f"[R2-5] mid wire label={leak_f.label!r}, box=[{leak_f.lower}, {leak_f.upper}] x [{ent_f.lower}, {ent_f.upper}]")
    print(f"[R2-5] exit box: fid=[{fid_f.lower}, {fid_f.upper}], cond=[{cond_f.lower}, {cond_f.upper}], linear_constraints={[(list(c.coeffs), c.sense, c.rhs) for c in exit_obj.linear_constraints]}")
    if leak_f.label != "logical_mutual_info_bits" or fid_f.lower != 0.28 or cond_f.upper != -0.52:
        severe.append("SCHEMA_RELABEL_OR_BOX_MISMATCH")

    # Exhaustive grid test of morphism 2 guards & output domain across [0.0, 0.48] x {1.0}
    grid_vals = [0.0, 1e-15, 0.001, 0.0148904716134451, 0.046875, 0.05, 0.1, 0.25, 0.35, 0.4799999, 0.48]
    guard_fails = 0
    for iv in grid_vals:
        pt = {"logical_leakage_bits": rational(iv), "logical_entropy_bits": rational(1.0)}
        assert point_in_domain(mid_obj, pt)
        try:
            ob_t = fg_eq.Obligations()
            out_pt = ob_t.evaluate(m2, pt, exit_obj, record=mech)
            ob_t.guards(m2, pt, out_pt)
            assert point_in_domain(exit_obj, out_pt)
        except Exception as exc:
            print(f"       FAIL m2@{iv}: {exc}")
            guard_fails += 1
    print(f"[R2-5] morphism 2 guard+domain sweep across {len(grid_vals)} points in [0, 0.48]x{{1}}: fails={guard_fails}")
    if guard_fails:
        severe.append("M2_GUARD_OR_DOMAIN_FAIL")

    # Also test morphism 1 across b/g in [0, 0.40] boundaries
    m1 = mech.morphism_map()["holographic_cut_to_subdistance_code"]
    m1_fails = 0
    for b, g in ((0.0, 4.0), (1.0, 4.0), (1.6, 4.0), (1.0, 5.0), (2.0, 5.0), (1.0, 8.0), (8.0, 20.0), (8.0, 128.0)):
        pt = {"boundary_entropy_bits": rational(b), "global_entropy_bits": rational(g)}
        assert point_in_domain(entry_obj, pt)
        try:
            ob_t = fg_eq.Obligations()
            out_pt = ob_t.evaluate(m1, pt, mid_obj, record=mech)
            ob_t.guards(m1, pt, out_pt)
            assert point_in_domain(mid_obj, out_pt)
        except Exception as exc:
            print(f"       FAIL m1@({b},{g}): {exc}")
            m1_fails += 1
    print(f"[R2-5] morphism 1 guard+domain sweep across 8 boundary points: fails={m1_fails}")
    if m1_fails:
        severe.append("M1_GUARD_OR_DOMAIN_FAIL")

    # Witness feasibility
    for oid, obj in obj_map.items():
        w = {k: rational(v) for k, v in obj.witness}
        if not point_in_domain(obj, w):
            severe.append(f"INFEASIBLE_WITNESS_{oid}")

    # 6. Check 56/56 NumericalTestSpec checks & exact linkage to q36_metrics.json
    ast_specs = parse_seal_test_specs()
    ev_res = {r["test_id"]: r for r in fc["numerical_results"]}
    print(f"[R2-6] NumericalTestSpec count: AST={len(ast_specs)}, evidence={len(ev_res)}, all_passed={all(r['passed'] for r in fc['numerical_results'])}")
    if len(ast_specs) != 56 or len(ev_res) != 56 or not all(r["passed"] for r in fc["numerical_results"]):
        severe.append("TEST_COUNT_OR_PASS_MISMATCH")
    # Check Round-1 omitted tests are now present
    needed_ids = [
        "c1_513_df_qec_01_eq_1", "c1_422_df_qec_01_eq_0",
        "c1_513_max_kl_err", "c1_513_max_tp_err", "c1_513_max_conservation_err_bits",
        "c1_422_k1_00_01_max_subdistance_td", "c1_422_k1_00_01_max_subdistance_mi_bits", "c1_422_k1_00_01_min_recovery_fidelity",
        "mech_n6_petz_lb_slack_nonneg", "mech_n8_petz_lb_slack_nonneg",
        "mech_n6_env_mean_slack_nonneg", "mech_n8_env_mean_slack_nonneg",
    ]
    missing_ids = [x for x in needed_ids if x not in ev_res]
    print(f"[R2-6] Round-1 omitted tests now missing={missing_ids}")
    if missing_ids:
        severe.append(f"MISSING_TESTS_{missing_ids}")

    # Verify metrics.json values directly match evidence_q36.json for new tests
    c1m = metrics["c1"]
    c2m = metrics["c2"]
    new_map = {
        "c1_513_df_qec_01_eq_1": float(c1m["df_qec_01_513"]),
        "c1_422_df_qec_01_eq_0": float(c1m["df_qec_01_422"]),
        "c1_513_max_kl_err": float(c1m["code_513"]["max_knill_laflamme_fro_err"]),
        "c1_513_max_tp_err": float(c1m["code_513"]["max_petz_tp_completeness_fro_err"]),
        "c1_513_max_conservation_err_bits": float(c1m["code_513"]["max_conservation_err_bits"]),
        "c1_422_k1_00_01_max_subdistance_td": float(c1m["code_422_k1_00_01"]["max_subdistance_trace_distance"]),
        "c1_422_k1_00_01_max_subdistance_mi_bits": float(c1m["code_422_k1_00_01"]["max_subdistance_mi_bits"]),
        "c1_422_k1_00_01_min_recovery_fidelity": float(c1m["code_422_k1_00_01"]["min_recovery_fidelity"]),
        "mech_n6_petz_lb_slack_nonneg": float(c2m["haar_n6"]["min_petz_barnum_knill_lb_slack"]),
        "mech_n8_petz_lb_slack_nonneg": float(c2m["haar_n8"]["min_petz_barnum_knill_lb_slack"]),
        "mech_n6_env_mean_slack_nonneg": float(c2m["haar_n6"]["min_assumed_envelope_mean_slack"]),
        "mech_n8_env_mean_slack_nonneg": float(c2m["haar_n8"]["min_assumed_envelope_mean_slack"]),
    }
    diffs = [(k, ev_res[k]["actual"], v) for k, v in new_map.items() if abs(ev_res[k]["actual"] - v) > 0.0]
    print(f"[R2-6] new tests evidence-vs-metrics diffs={diffs}")
    if diffs:
        severe.append("METRICS_EVIDENCE_DIFF")

    print("")
    print("=" * 72)
    print("R2-B: MATHEMATICAL, EMPIRICAL & ADVERSARIAL BOUND ATTACKS")
    print("=" * 72)

    # 7. Check `page_mi_exact_pure_bits` & `page_mi_isometric_leading_bits` formulas & values
    for n_q in (6, 8):
        for m in range(1, n_q // 2):
            row_c = c2m[f"haar_n{n_q}"]["by_subset_kind"]["contiguous"][str(m)]
            row_r = c2m[f"haar_n{n_q}"]["by_subset_kind"]["random"][str(m)]
            e_r_ind = mod.page_entropy_exact_bits(2, 1 << n_q)
            e_s_ind = mod.page_entropy_exact_bits(1 << m, 1 << (n_q - m + 1))
            e_sc_ind = mod.page_entropy_exact_bits(1 << (n_q - m), 1 << (m + 1))
            p_pure_ind = e_r_ind + e_s_ind - e_sc_ind
            p_iso_ind = (3.0 * (4.0 ** m - 1.0)) / (4.0 * (2.0 ** n_q) * math.log(2.0))
            env_ind = 3.0 * (float(m) / float(n_q)) ** 2
            assert abs(row_c["page_exact_pure_bits"] - p_pure_ind) < 1e-15
            assert abs(row_c["page_isometric_leading_bits"] - p_iso_ind) < 1e-15
            assert abs(row_c["assumed_ratio_envelope_bits"] - env_ind) < 1e-15
            sc_ok = (row_c["mean_i_r_s_bits"] <= env_ind) and (row_r["mean_i_r_s_bits"] <= env_ind)
            print(
                f"[R2-7] n={n_q} m={m}: mean_c={row_c['mean_i_r_s_bits']:.6f}, mean_r={row_r['mean_i_r_s_bits']:.6f} | "
                f"page_pure={p_pure_ind:.6f}, page_iso={p_iso_ind:.6f} (err_c={row_c['abs_err_vs_page_isometric_leading_bits']:.6f}) | "
                f"env={env_ind:.6f} (both<=env: {sc_ok})"
            )
            if not sc_ok:
                severe.append(f"ENVELOPE_VIOLATED_N{n_q}_M{m}")

    # 8. Stress-test Barnum-Knill / Renyi bound:
    #    F_e(R_Petz) >= F_U(rho_RS, rho_R x rho_S)^2 >= 2^(-2*I) >= 1 - 2*ln(2)*I >= 1 - 1.5*I
    #    AND exact Schmidt purity S(R|S^c) = I(R;S) - S(R)
    #    across: (a) 200 Haar n=6 (contiguous & random), (b) 200 Haar n=8 (contiguous & random),
    #            (c) 200 Haar n=4 m=1, (d) adversarial parametric encoders (amplitude damping, dephasing, biased Ginibre)!
    rng = np.random.default_rng(2026122699)
    worst_schmidt_err = 0.0
    worst_bk_slack = float("inf")
    worst_2ln2_slack = float("inf")
    worst_exp_slack = float("inf")
    worst_uhl_slack = float("inf")
    worst_ratio = 0.0
    worst_tp = 0.0
    max_mi_tested_in_dom = 0.0
    n_tests = 0

    def record(mi: float, srsc: float, fe: float, tp: float, f_uhl: float, tag: str) -> None:
        nonlocal worst_schmidt_err, worst_bk_slack, worst_2ln2_slack, worst_exp_slack, worst_uhl_slack, worst_ratio, worst_tp, max_mi_tested_in_dom, n_tests
        n_tests += 1
        worst_schmidt_err = max(worst_schmidt_err, abs(srsc - (mi - 1.0)))
        worst_tp = max(worst_tp, tp)
        worst_uhl_slack = min(worst_uhl_slack, f_uhl - (2.0 ** (-mi)))
        worst_exp_slack = min(worst_exp_slack, fe - (2.0 ** (-2.0 * mi)))
        worst_2ln2_slack = min(worst_2ln2_slack, fe - (1.0 - 2.0 * math.log(2.0) * mi))
        sl = fe - (1.0 - 1.5 * mi)
        worst_bk_slack = min(worst_bk_slack, sl)
        if mi > 1e-12:
            worst_ratio = max(worst_ratio, (1.0 - fe) / mi)
        if mi <= 0.48:
            max_mi_tested_in_dom = max(max_mi_tested_in_dom, mi)
        if sl < -1e-12 or fe < (2.0 ** (-2.0 * mi)) - 1e-12 or f_uhl < (2.0 ** (-mi)) - 1e-12:
            severe.append(f"BOUND_VIOLATION_{tag}: mi={mi:.6f}, fe={fe:.6f}, f_uhl={f_uhl:.6f}")

    # (a) Haar n=6, 200 draws, contiguous & random m=1,2
    env_pop_check = {}
    for n_q in (6, 8):
        dim_out = 1 << n_q
        mi_buckets = {m: [] for m in range(1, n_q // 2)}
        for _ in range(200):
            iso, _ = mod.mezzadri_haar_isometry(dim_out, 2, rng)
            for m in range(1, n_q // 2):
                sc_c = list(range(m))
                sc_r = sorted(rng.choice(n_q, size=m, replace=False).tolist())
                mi_c, srsc_c, fe_c, tp_c, fu_c = petz_fe_and_mi(mod, iso, n_q, sc_c)
                record(mi_c, srsc_c, fe_c, tp_c, fu_c, f"haar_n{n_q}_c_m{m}")
                mi_r, srsc_r, fe_r, tp_r, fu_r = petz_fe_and_mi(mod, iso, n_q, sc_r)
                record(mi_r, srsc_r, fe_r, tp_r, fu_r, f"haar_n{n_q}_r_m{m}")
                mi_buckets[m].append(mi_c)
                mi_buckets[m].append(mi_r)
        for m in range(1, n_q // 2):
            env_val = 3.0 * (float(m) / float(n_q)) ** 2
            mm_val = float(np.mean(mi_buckets[m]))
            env_pop_check[(n_q, m)] = (mm_val, env_val, mm_val <= env_val)

    # (b) Haar n=4 m=1 (200 draws; note n=4 m=1 ratio=0.25 -> env=0.1875 < mean ~0.203!)
    mi_n4_m1 = []
    for _ in range(200):
        iso, _ = mod.mezzadri_haar_isometry(16, 2, rng)
        mi_4, srsc_4, fe_4, tp_4, fu_4 = petz_fe_and_mi(mod, iso, 4, [0])
        record(mi_4, srsc_4, fe_4, tp_4, fu_4, "haar_n4_m1")
        mi_n4_m1.append(mi_4)
    n4_mean = float(np.mean(mi_n4_m1))
    n4_env = 3.0 * (0.25 ** 2)
    notes.append(f"ASSUMED_ENVELOPE_OUT_OF_SCOPE_N4: n=4 m=1 Haar mean={n4_mean:.5f} exceeds 3*(1/4)^2={n4_env:.5f} (honestly scoped in mechanism assumptions to Q36 n=6,8 & C1 stabilizers)")

    # (c) Adversarial non-Haar 2-qubit isometric encoders (S={0}, S^c={1}):
    #     1) Amplitude damping V|0>=|00>, V|1>=sqrt(p)|10>+sqrt(1-p)|01>
    #     2) Pure Z-dephasing V|0>=|00>, V|1>=sqrt(p)|11>+sqrt(1-p)|01>
    #     3) Depolarizing-like / Pauli-mixed (n=3, S={0,1}, S^c={2})
    #     4) Biased/near-rank-1 random isometries (n=2, 300 draws)
    for p in np.concatenate([np.logspace(-6, -1, 15), np.linspace(0.1, 0.99, 20)]):
        # Amplitude damping (n=2)
        v_ad = np.zeros((4, 2), dtype=np.complex128)
        v_ad[0, 0] = 1.0  # |00>
        v_ad[1, 1] = math.sqrt(1.0 - p)  # |01>
        v_ad[2, 1] = math.sqrt(p)  # |10>
        mi, srsc, fe, tp, fu = petz_fe_and_mi(mod, v_ad, 2, [0])
        record(mi, srsc, fe, tp, fu, f"ad_p={p:.2e}")
        # Dephasing-like (n=2)
        v_dp = np.zeros((4, 2), dtype=np.complex128)
        v_dp[0, 0] = 1.0  # |00>
        v_dp[1, 1] = math.sqrt(1.0 - p)  # |01>
        v_dp[3, 1] = math.sqrt(p)  # |11>
        mi, srsc, fe, tp, fu = petz_fe_and_mi(mod, v_dp, 2, [0])
        record(mi, srsc, fe, tp, fu, f"dp_p={p:.2e}")
        # Symmetric bit-flip-like leakage (n=2): V|0>=sqrt(1-p/2)|00>+sqrt(p/2)|10>, V|1>=sqrt(1-p/2)|01>+sqrt(p/2)|11>
        v_sym = np.zeros((4, 2), dtype=np.complex128)
        v_sym[0, 0] = math.sqrt(1.0 - p / 2.0)
        v_sym[2, 0] = math.sqrt(p / 2.0)
        v_sym[1, 1] = math.sqrt(1.0 - p / 2.0)
        v_sym[3, 1] = math.sqrt(p / 2.0)
        mi, srsc, fe, tp, fu = petz_fe_and_mi(mod, v_sym, 2, [0])
        record(mi, srsc, fe, tp, fu, f"sym_p={p:.2e}")
        # Antisymmetric leakage V|0>=sqrt(1-p)|00>+sqrt(p)|10>, V|1>=sqrt(1-p)|01>-sqrt(p)|11>
        v_anti = np.zeros((4, 2), dtype=np.complex128)
        v_anti[0, 0] = math.sqrt(1.0 - p)
        v_anti[2, 0] = math.sqrt(p)
        v_anti[1, 1] = math.sqrt(1.0 - p)
        v_anti[3, 1] = -math.sqrt(p)
        mi, srsc, fe, tp, fu = petz_fe_and_mi(mod, v_anti, 2, [0])
        record(mi, srsc, fe, tp, fu, f"anti_p={p:.2e}")

    # (d) 300 random non-Haar biased isometries on n=2 (S={0}) and n=3 (S={0})
    for n_q in (2, 3):
        dim_o = 1 << n_q
        for _ in range(300):
            # Vary scale bias across basis states to probe corner geometries
            scale = np.exp(rng.uniform(-4.0, 4.0, size=(dim_o, 1)))
            g_mat = scale * (rng.standard_normal((dim_o, 2)) + 1.0j * rng.standard_normal((dim_o, 2)))
            q, r = np.linalg.qr(g_mat, mode="reduced")
            iso = q * (np.diag(r) / np.abs(np.diag(r)))[np.newaxis, :]
            mi, srsc, fe, tp, fu = petz_fe_and_mi(mod, iso, n_q, [0])
            record(mi, srsc, fe, tp, fu, f"biased_n{n_q}")

    # (e) C1 exact stabilizers also obey bound (with equality 1.0 at I=0)
    print(f"[R2-8] Tested {n_tests} isometric instances (Haar n=4,6,8 + AD/DP/Sym/Anti + 600 biased non-Haar):")
    print(f"       max_mi_in_[0,0.48]={max_mi_tested_in_dom:.6f}")
    print(f"       max |S(R|S^c) - (I - 1)| = {worst_schmidt_err:.3e}")
    print(f"       max Petz TP error        = {worst_tp:.3e}")
    print(f"       min (F_Uhl - 2^-I)       = {worst_uhl_slack:+.6e}")
    print(f"       min (F_e - 2^(-2I))      = {worst_exp_slack:+.6e}")
    print(f"       min (F_e - (1-2ln2*I))   = {worst_2ln2_slack:+.6e}")
    print(f"       min (F_e - (1-1.5*I))    = {worst_bk_slack:+.6e}")
    print(f"       max (1 - F_e) / I(R;S)   = {worst_ratio:.6f} (bound cap = 1.500000; 2*ln2 = {2*math.log(2):.6f})")
    print(f"[R2-8] 400-draw Haar envelope checks (n=6,8): {env_pop_check}")
    print(f"[R2-8] n=4 m=1 out-of-scope note: mean={n4_mean:.5f} vs 3*(1/4)^2={n4_env:.5f}")

    # (f) Also test [[5,1,3]] |S^c|=2 (I=2.0 -> lower bound 1 - 3.0 = -2.0, trivially satisfied)
    code5 = mod.build_five_qubit_code()
    mi_5_s3, srsc_5_s3, fe_5_s3, tp_5_s3, fu_5_s3 = petz_fe_and_mi(mod, code5["encoder"], 5, [2, 3, 4])
    print(f"[R2-8] [[5,1,3]] |S|=3 (|S^c|=2): I={mi_5_s3:.6f}, S(R|S^c)={srsc_5_s3:.6f}, F_e={fe_5_s3:.6f}, F_Uhl={fu_5_s3:.6f}")

    print("")
    print("=" * 72)
    print(f"SEVERE_COUNT={len(severe)}, NOTES_COUNT={len(notes)}")
    for s in severe:
        print(f"  SEVERE: {s}")
    for nt in notes:
        print(f"  NOTE:   {nt}")
    print("=" * 72)
    return 2 if severe else 0


if __name__ == "__main__":
    raise SystemExit(main())
