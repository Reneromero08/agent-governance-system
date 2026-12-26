#!/usr/bin/env python3
"""Independent adversarial refutation & FormalGen audit for Q36 (q36_bohm, P-010).

Lens: Implementation Audit & FormalGen q57->q36 Mechanism/Provenance/Domain/Tolerance
Audit, plus full statistical/ablation/mundane-control attack suite.

Never reads VERDICT.md, v2_2/, or QCAT_HOLO/. Does not modify existing files.
Strict 7-bit ASCII.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run_module():
    spec = importlib.util.spec_from_file_location("q36_under_audit", str(RUN_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def indep_pauli(spec: str) -> np.ndarray:
    res = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in spec:
        res = np.kron(res, PAULIS[ch])
    return res


def indep_rdm_pure_einsum(psi: np.ndarray, n: int, keep: Sequence[int]) -> np.ndarray:
    """Independent partial trace via explicit einsum indices (MSB = qubit 0)."""
    keep_l = list(keep)
    if not keep_l:
        return np.array([[np.vdot(psi, psi)]], dtype=np.complex128)
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert n + len(keep_l) <= len(letters)
    ket_idx = [letters[i] for i in range(n)]
    bra_idx = list(ket_idx)
    out_bra = []
    next_i = n
    for q in keep_l:
        bra_idx[q] = letters[next_i]
        out_bra.append(letters[next_i])
        next_i += 1
    out_ket = [ket_idx[q] for q in keep_l]
    expr = "".join(ket_idx) + "," + "".join(bra_idx) + "->" + "".join(out_ket + out_bra)
    t = psi.reshape([2] * n)
    rho_t = np.einsum(expr, t, t.conj())
    d = 1 << len(keep_l)
    return rho_t.reshape(d, d)


def indep_rdm_mixed_einsum(rho: np.ndarray, n: int, keep: Sequence[int]) -> np.ndarray:
    """Independent mixed-state partial trace via explicit einsum indices."""
    keep_l = list(keep)
    if not keep_l:
        return np.array([[np.trace(rho)]], dtype=np.complex128)
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert 2 * n <= len(letters)
    ket_idx = [letters[i] for i in range(n)]
    bra_idx = [letters[n + i] for i in range(n)]
    for q in range(n):
        if q not in keep_l:
            bra_idx[q] = ket_idx[q]
    out_ket = [ket_idx[q] for q in keep_l]
    out_bra = [bra_idx[q] for q in keep_l]
    expr = "".join(ket_idx + bra_idx) + "->" + "".join(out_ket + out_bra)
    t = rho.reshape([2] * (2 * n))
    d = 1 << len(keep_l)
    return np.einsum(expr, t).reshape(d, d)


def indep_svd_ent_bits(psi: np.ndarray, n: int, keep: Sequence[int]) -> float:
    keep_l = list(keep)
    drop_l = [i for i in range(n) if i not in keep_l]
    if not keep_l or not drop_l:
        return 0.0
    t = psi.reshape([2] * n).transpose(keep_l + drop_l)
    mat = t.reshape(1 << len(keep_l), 1 << len(drop_l))
    sv = np.linalg.svd(mat, compute_uv=False)
    p = sv * sv
    p = p[p > 0.0]
    return float(-np.sum(p * np.log2(p)))


def textbook_513_codewords() -> Tuple[np.ndarray, np.ndarray]:
    """Explicit Laflamme et al. (1996) / Nielsen & Chuang (10.55) 16-term basis."""
    terms_0 = [
        (+1, "00000"), (+1, "10010"), (+1, "01001"), (+1, "10100"),
        (+1, "01010"), (-1, "11011"), (-1, "00110"), (-1, "11000"),
        (-1, "11101"), (-1, "00011"), (-1, "11110"), (-1, "01111"),
        (-1, "10001"), (-1, "01100"), (-1, "10111"), (+1, "00101"),
    ]
    k0 = np.zeros(32, dtype=np.complex128)
    for sign, bits in terms_0:
        k0[int(bits, 2)] = sign / 4.0
    terms_1 = [
        (+1, "11111"), (+1, "01101"), (+1, "10110"), (+1, "01011"),
        (+1, "10101"), (-1, "00100"), (-1, "11001"), (-1, "00111"),
        (-1, "00010"), (-1, "11100"), (-1, "00001"), (-1, "10000"),
        (-1, "01110"), (-1, "10011"), (-1, "01000"), (+1, "11010"),
    ]
    k1 = np.zeros(32, dtype=np.complex128)
    for sign, bits in terms_1:
        k1[int(bits, 2)] = sign / 4.0
    return k0, k1


def textbook_422_codewords() -> List[np.ndarray]:
    def ket(bits_list):
        v = np.zeros(16, dtype=np.complex128)
        for b in bits_list:
            v[int(b, 2)] = 1.0 / math.sqrt(len(bits_list))
        return v
    # Ordered for Z_L1=ZZII, Z_L2=ZIZI, X_L1=XIXI, X_L2=XXII
    return [
        ket(["0000", "1111"]),  # |00_L>
        ket(["0011", "1100"]),  # |01_L> = X_L2 |00_L>
        ket(["1010", "0101"]),  # |10_L> = X_L1 |00_L>
        ket(["0110", "1001"]),  # |11_L> = X_L1 X_L2 |00_L>
    ]


def parse_seal_test_specs() -> List[Tuple[str, float, float]]:
    """Parse NumericalTestSpec(test_id, desc, eval, predicted, rel_tol) via AST."""
    tree = ast.parse(SEAL_SCRIPT.read_text(encoding="ascii"))
    specs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "NumericalTestSpec":
            tid = ast.literal_eval(node.args[0])
            pred = float(ast.literal_eval(node.args[3]))
            tol = float(ast.literal_eval(node.args[4]))
            specs.append((tid, pred, tol))
    return specs


def audit_formalgen_section(mod) -> Dict[str, object]:
    print("=" * 72)
    print("PART A: FORMALGEN MECHANISM, PROVENANCE, DOMAIN, TOLERANCE & CHAIN AUDIT")
    print("=" * 72)
    findings: List[str] = []

    if str(FG_DIR) not in sys.path:
        sys.path.insert(0, str(FG_DIR))
    from formalgen import equations as fg_eq
    from formalgen import lean_certifier as fg_lc
    from formalgen.diagnostics import audit_evidence_file
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import FormalGenPipeline, run_numerical_test, NumericalTestSpec
    from formalgen.schema import (
        DIM_DIMENSIONLESS,
        DimensionVec,
        FieldSpec,
        MechanismRecord,
        MorphismSpec,
        ObjectSpec,
        sha256_record,
    )
    from formalgen.typing_and_feasibility import point_in_domain, rational

    # A1: Lean binary & toolchain version check
    lean_bin = fg_lc.find_lean_binary()
    pinned_ver = fg_lc.pinned_lean_version()
    actual_ver = None
    if lean_bin:
        pr = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, timeout=30)
        actual_ver = pr.stdout.strip().splitlines()[0] if pr.stdout.strip() else pr.stderr.strip()
    seal_doc = SEAL_SCRIPT.read_text(encoding="ascii")
    seal_mentions_435 = "Lean 4.35" in seal_doc
    print(f"[A1] lean_binary={lean_bin}")
    print(f"[A1] pinned_lean_version={pinned_ver}")
    print(f"[A1] actual_lean_version={actual_ver}")
    print(f"[A1] seal_q36_evidence.py mentions 'Lean 4.35'={seal_mentions_435}")
    if seal_mentions_435 and pinned_ver != "4.35":
        findings.append(
            f"DOC_DRIFT: seal_q36_evidence.py docstring says 'Lean 4.35' while toolchain is {pinned_ver} ({actual_ver})"
        )

    # A2: Live seal audit & digest verification
    ev_errs = audit_evidence_file(EVIDENCE_PATH, verify_lean=True)
    ev = json.loads(EVIDENCE_PATH.read_text(encoding="ascii"))
    fc = ev["formalgen_certification"]
    metrics_sha_actual = sha256_file(METRICS_PATH)
    metrics_sha_match = (ev["metrics_sha256"] == metrics_sha_actual)
    mech = mechanism_from_json(MECH_PATH)
    rec_sha_actual = mech.sha256()
    rec_sha_match = (fc["record_sha256"] == rec_sha_actual)
    print(f"[A2] audit_evidence_file(verify_lean=True) errors={len(ev_errs)} {ev_errs}")
    print(f"[A2] metrics_sha256 match={metrics_sha_match} ({metrics_sha_actual})")
    print(f"[A2] record_sha256 match={rec_sha_match} ({rec_sha_actual})")
    print(f"[A2] lean_lock_sha256={fc['lean_lock_sha256']}")
    print(f"[A2] receipt_hash={ev['receipt']['receipt_hash']}")
    if ev_errs:
        findings.append(f"SEAL_FAIL: {ev_errs}")

    # A3: Upstream receipt hash chain verification (Q25 -> Q07 -> Q57 -> Q36)
    ev_q57 = json.loads((V23_ROOT / "q57_mera_holography" / "results" / "evidence_q57.json").read_text(encoding="utf-8"))
    ev_q07 = json.loads((V23_ROOT / "q07_multiscale" / "results" / "evidence_q07.json").read_text(encoding="utf-8"))
    ev_q25 = json.loads((V23_ROOT / "q25_sigma" / "results" / "evidence_q25.json").read_text(encoding="utf-8"))
    q57_rh = ev_q57["receipt"]["receipt_hash"]
    q07_rh = ev_q07["receipt"]["receipt_hash"]
    q25_rh = ev_q25["receipt"]["receipt_hash"]
    q36_up = fc["upstream_receipt_hash"]
    q57_up = ev_q57["formalgen_certification"]["upstream_receipt_hash"]
    q57_up_q25 = ev_q57.get("upstream_q25_receipt_hash", "")
    q07_up = ev_q07["formalgen_certification"]["upstream_receipt_hash"]
    q25_up = ev_q25["formalgen_certification"]["upstream_receipt_hash"]
    print(f"[A3] q36.upstream == q57.receipt_hash: {q36_up == q57_rh} ({q36_up})")
    print(f"[A3] q57.upstream == q07.receipt_hash: {q57_up == q07_rh} (q57_up={q57_up}, q07_rh={q07_rh})")
    print(f"[A3] q57.upstream_q25 == q25.receipt_hash: {q57_up_q25 == q25_rh} (q57_up_q25={q57_up_q25}, q25_rh={q25_rh})")
    print(f"[A3] q07.upstream == q25.receipt_hash: {q07_up == q25_rh} (q07_up={q07_up})")
    print(f"[A3] q25.upstream={q25_up!r}")
    if q36_up != q57_rh:
        findings.append("CHAIN_HASH_MISMATCH: q36 upstream_receipt_hash != q57 receipt_hash")
    if q57_up != q07_rh:
        findings.append(
            f"UPSTREAM_CHAIN_MISMATCH: q57.upstream_receipt_hash ({q57_up[:12]}) != q07.receipt_hash ({q07_rh[:12]}); "
            f"q57 chains directly to q25 ({q25_rh[:12]}), bypassing q07, while q36 claims q25->q07->q57->q36 receipt chain"
        )
    if q57_up_q25 != q25_rh:
        findings.append(
            f"STALE_UPSTREAM_FIELD: evidence_q57.json upstream_q25_receipt_hash ({q57_up_q25[:12]}) != q25.receipt_hash ({q25_rh[:12]})"
        )
    if q07_up != q25_rh:
        findings.append(
            f"UPSTREAM_CHAIN_MISMATCH: q07.upstream_receipt_hash ({q07_up[:12]}) != q25.receipt_hash ({q25_rh[:12]})"
        )

    # A4: Inspect EXACT Lean obligations actually proved for q36_bohm
    in_finite_models = "q36_bohm" in fg_eq._FINITE_MODELS
    ob = fg_eq.record_obligations(mech)
    lean_skel, skel_lock = fg_lc.generate_mechanism_lean(mech)
    lean_pt = ob.lean(rec_sha_actual)
    pt_lock = fg_lc.equation_lock_sha256(lean_pt)
    print(f"[A4] q36_bohm in equations._FINITE_MODELS: {in_finite_models}")
    print(f"[A4] evaluated_laws={ob.evaluated_laws}")
    print(f"[A4] opaque_laws={ob.opaque_laws}")
    print(f"[A4] unresolved={ob.unresolved}")
    print(f"[A4] supplements_keys={list(ob.supplements.keys())}")
    print(f"[A4] model_assumptions={ob.model_assumptions}")
    print(f"[A4] checks_count={len(ob.checks)}")
    print(f"[A4] pt_lock==evidence.lean_lock_sha256: {pt_lock == fc['lean_lock_sha256']}")
    print("[A4] EXACT Lean point obligations checked by `decide +kernel`:")
    for idx, chk in enumerate(ob.checks):
        print(f"       ({idx:02d}) {chk}")
    if not in_finite_models and not ob.supplements:
        findings.append(
            "LEAN_PROVES_TRIVIAL_RATIONAL_POINT_ONLY: q36_bohm is NOT in _FINITE_MODELS and has NO Lean supplements; "
            "lean_kernel_verified proves only rational arithmetic at one point (0,1)->(-1,1), zero quantum/code/Petz/Schmidt theorems"
        )

    # Also check skeleton Lean proof content
    skel_has_exact_domain_ok = "exact f.domain_ok x hx" in lean_skel
    print(f"[A4] skeleton uses tautological `exact f.domain_ok x hx`: {skel_has_exact_domain_ok}")
    # Check domain_proof_id resolution anywhere in FORMALGEN
    proof_ids = [m.domain_proof_id for m in mech.morphisms]
    print(f"[A4] mechanism domain_proof_ids={proof_ids}")
    fg_hits = {}
    for pid in proof_ids:
        hits = []
        for p in sorted(FG_DIR.rglob("*")):
            if p.is_file() and p.suffix in (".py", ".lean", ".json"):
                if pid in p.read_text(encoding="utf-8", errors="ignore"):
                    hits.append(str(p.relative_to(FG_DIR)))
        fg_hits[pid] = hits
    print(f"[A4] domain_proof_id hits inside FORMALGEN: {fg_hits}")
    if all(len(v) == 0 for v in fg_hits.values()):
        findings.append(
            "UNBACKED_DOMAIN_PROOF_IDS: neither proof_q36_holographic_subdistance_bridge nor "
            "proof_q36_purity_complementarity_petz_recovery exists in FORMALGEN"
        )

    # A5: Provenance, guard & domain-soundness audit
    print("[A5] Morphism provenance & guard audit:")
    obj_map = mech.object_map()
    for m in mech.morphisms:
        print(f"       {m.morphism_id}: {m.src} -> {m.dst} | provenance={m.provenance!r} | law={m.law_expr!r} | guards={list(m.nonzero_guards)}")
    # Test morphism 2 across implicate_code_distance_state's declared domain [0.0, 0.05] x [1.0, 2.0]
    m2 = mech.morphism_map()["exact_decoupling_complement_recovery"]
    mid_obj = obj_map["implicate_code_distance_state"]
    exit_obj = obj_map["implicate_explicate_recovery_state"]
    metrics = json.loads(METRICS_PATH.read_text(encoding="ascii"))
    n8_m1_actual = float(metrics["c2"]["jump_summary"]["contiguous"]["n8_m1"])
    test_points = [
        ("exact_k1", {"logical_leakage_bits": 0.0, "logical_entropy_bits": 1.0}),
        ("exact_k2", {"logical_leakage_bits": 0.0, "logical_entropy_bits": 2.0}),
        ("haar_n8_m1_actual", {"logical_leakage_bits": n8_m1_actual, "logical_entropy_bits": 1.0}),
        ("domain_max_leak", {"logical_leakage_bits": 0.05, "logical_entropy_bits": 1.0}),
    ]
    for label, pt in test_points:
        rat_pt = {k: rational(v) for k, v in pt.items()}
        in_dom = point_in_domain(mid_obj, rat_pt)
        guard_err = None
        try:
            ob_t = fg_eq.Obligations()
            out_pt = ob_t.evaluate(m2, rat_pt, exit_obj, record=mech)
            ob_t.guards(m2, rat_pt, out_pt)
        except Exception as exc:
            guard_err = f"{type(exc).__name__}: {exc}"
        print(f"       m2@{label} {pt}: in_domain={in_dom}, guard_err={guard_err}")
        if in_dom and guard_err is not None:
            findings.append(
                f"GUARD_EXCLUDES_DOMAIN_POINT: exact_decoupling_complement_recovery rejects {label} {pt} "
                f"even though it lies inside implicate_code_distance_state's declared domain [0, 0.05]x[1, 2]"
            )

    # Check holographic_enfolding_input domain coverage of Q36's own C1 and C2 points
    entry_obj = obj_map["holographic_enfolding_input"]
    q36_code_points = [
        ("[[4,2,2]] m=1", 1.0, 4.0),
        ("[[5,1,3]] m=1", 1.0, 5.0),
        ("[[5,1,3]] m=2", 2.0, 5.0),
        ("Haar n=6 m=1", 1.0, 6.0),
        ("Haar n=6 m=2", 2.0, 6.0),
        ("Haar n=8 m=1", 1.0, 8.0),
        ("Haar n=8 m=2", 2.0, 8.0),
        ("Haar n=8 m=3", 3.0, 8.0),
        ("Q57 min (1,32)", 1.0, 32.0),
        ("Q57 max (4,32)", 4.0, 32.0),
        ("Q57 (4,128)", 4.0, 128.0),
        ("Bogus (0,4)", 0.0, 4.0),
        ("Bogus (8,64)", 8.0, 64.0),
    ]
    print("[A5] Entry domain holographic_enfolding_input (b in [0,8], g in [4,128], b <= 0.125*g):")
    for label, b, g in q36_code_points:
        ok = point_in_domain(entry_obj, {"boundary_entropy_bits": rational(b), "global_entropy_bits": rational(g)})
        print(f"       {label:16s} ({b}, {g}): ratio={b/g:.4f} -> in_domain={ok}")
    if not point_in_domain(entry_obj, {"boundary_entropy_bits": rational(1.0), "global_entropy_bits": rational(5.0)}):
        findings.append(
            "DOMAIN_EXCLUDES_C1_STABILIZER_CODES: holographic_enfolding_input (b <= 0.125*g) excludes "
            "[[4,2,2]] (1/4=0.25) and [[5,1,3]] (1/5=0.20, 2/5=0.40) and Haar n=6 (1/6=0.167)"
        )

    # Check wire label semantics and field box widths
    leak_field = mid_obj.field_map()["logical_leakage_bits"]
    ent_field = mid_obj.field_map()["logical_entropy_bits"]
    cond_field = exit_obj.field_map()["conditional_entropy_bits"]
    print(f"[A5] logical_leakage_bits wire label={leak_field.label!r} (semantic conflation: I(R;S) vs S(S))")
    print(f"[A5] logical_entropy_bits box=[{ent_field.lower}, {ent_field.upper}] vs morphism1 constant output=1")
    print(f"[A5] conditional_entropy_bits box=[{cond_field.lower}, {cond_field.upper}] vs linear constraint <= 0.0")
    if leak_field.label == "boundary_entropy_bits":
        findings.append(
            "SEMANTIC_WIRE_CONFLATION: implicate_code_distance_state.logical_leakage_bits (I(R;S), ~0..0.05 bits) "
            "reuses wire label 'boundary_entropy_bits' (S(S), e.g. 1..2 bits on [[5,1,3]])"
        )
    if cond_field.upper == 4.0:
        findings.append(
            "OVERWIDE_FIELD_BOX: implicate_explicate_recovery_state.conditional_entropy_bits declares upper=4.0 "
            "while linear_constraint caps it at <= 0.0 and morphism output is hardcoded to -1.0"
        )

    # Check witness feasibility for all 3 objects
    for oid, obj in obj_map.items():
        w = {k: rational(v) for k, v in obj.witness}
        print(f"[A5] witness {oid}: {dict(obj.witness)} -> feasible={point_in_domain(obj, w)}")

    # A6: Non-vacuity test of q57 -> q36 AND 4-step chain with varied inputs & dummy upstream
    print("[A6] Non-vacuity & constant-map attack on q57_mera_holography -> q36_bohm:")
    m_q25 = mechanism_from_json(V23_ROOT / "q25_sigma" / "q25_sigma.mechanism.json")
    m_q07 = mechanism_from_json(V23_ROOT / "q07_multiscale" / "q07_multiscale.mechanism.json")
    m_q57 = mechanism_from_json(V23_ROOT / "q57_mera_holography" / "q57_mera_holography.mechanism.json")
    pipe = FormalGenPipeline()
    for mm in (m_q25, m_q07, m_q57, mech):
        rec = pipe.register_mechanism(mm)
        assert rec.accepted, f"Rejected {mm.mechanism_id}: {rec.source_review.issues}"
    c2 = pipe.certify_chain(("q57_mera_holography", "q36_bohm"))
    c4 = pipe.certify_chain(("q25_sigma", "q07_multiscale", "q57_mera_holography", "q36_bohm"))
    print(f"       chain q57->q36: certified={c2['certified']}, output={c2.get('computed_output')}, scope={c2.get('scope')}")
    print(f"       chain q25->q07->q57->q36: certified={c4['certified']}, output={c4.get('computed_output')}, scope={c4.get('scope')}")
    # Register a completely bogus classical dummy mechanism outputting (0.0, 4.0)
    bits_dim = DimensionVec(domain_unit="bits")
    bogus = MechanismRecord(
        mechanism_id="bogus_constant_zero",
        title="Bogus Zero Boundary Stub",
        door="FORMULA",
        source_ref="adversarial://bogus_stub",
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
    bogus_rec = pipe.register_mechanism(bogus)
    c_bogus = pipe.certify_chain(("bogus_constant_zero", "q36_bohm"))
    print(f"       bogus(0,4)->q36: accepted={bogus_rec.accepted}, certified={c_bogus['certified']}, output={c_bogus.get('computed_output')}")
    # Check Q36 output across 4 distinct boundary inputs directly
    q36_direct_outputs = set()
    for b, g in ((0.0, 4.0), (1.0, 8.0), (1.0, 32.0), (4.0, 32.0), (8.0, 64.0)):
        ob_d = fg_eq.Obligations()
        s1 = ob_d.evaluate(mech.morphisms[0], {"boundary_entropy_bits": rational(b), "global_entropy_bits": rational(g)}, mech.object_map()["implicate_code_distance_state"], record=mech)
        s2 = ob_d.evaluate(mech.morphisms[1], s1, mech.object_map()["implicate_explicate_recovery_state"], record=mech)
        q36_direct_outputs.add((float(s2["conditional_entropy_bits"]), float(s2["restoration_fidelity"])))
    print(f"       distinct outputs across 5 diverse valid inputs: {q36_direct_outputs}")
    if c_bogus["certified"] and len(q36_direct_outputs) == 1:
        findings.append(
            "VACUOUS_CONSTANT_BRIDGE: holographic_cut_to_subdistance_code ignores both inputs (boundary_entropy_bits, global_entropy_bits) "
            "and maps ANY upstream stub outputting (0..8, 4..128) with b<=0.125*g to the exact same constant (-1.0, 1.0); "
            "bogus_constant_zero->q36_bohm is Lean-certified identically to q57->q36"
        )

    # Also check Q25->Q07->Q57 information flow
    print(f"       q57 entry feistel_rounds bounds: [{m_q57.object_map()['multiscale_feistel_depth'].field_map()['feistel_rounds'].lower}, {m_q57.object_map()['multiscale_feistel_depth'].field_map()['feistel_rounds'].upper}] (fixed constant 2.0)")
    print(f"       q57 entry coherence_sigma required={m_q57.object_map()['multiscale_feistel_depth'].field_map()['coherence_sigma'].required}")
    print(f"       q57 chain_proof bindings={c4['chain_proof']['bindings']}")
    print(f"       q57 chain_proof exact_states={c4['chain_proof']['exact_states']}")

    # A7: NumericalTestSpec tolerance audit vs P-010 falsifiers & metrics match
    print("[A7] NumericalTestSpec tolerances vs P-010 falsifiers:")
    ast_specs = parse_seal_test_specs()
    ev_results = {r["test_id"]: r for r in fc["numerical_results"]}
    print(f"       AST specs count={len(ast_specs)}, evidence results count={len(ev_results)}")
    expected_intervals = {
        "c1_513_xl_norm_err": (-1e-14, 1e-14),
        "c1_513_max_subdistance_td": (-1e-12, 1e-12),
        "c1_513_max_subdistance_mi_bits": (-1e-12, 1e-12),
        "c1_513_min_recovery_fidelity": (1.0 - 1e-12, 1.0 + 1e-12),
        "c1_513_min_entanglement_fidelity": (1.0 - 1e-12, 1.0 + 1e-12),
        "c1_422_k2_max_subdistance_td": (-1e-12, 1e-12),
        "c1_422_k2_max_subdistance_mi_bits": (-1e-12, 1e-12),
        "c1_422_k2_min_recovery_fidelity": (1.0 - 1e-12, 1.0 + 1e-12),
        "c1_422_k2_max_kl_err": (-1e-12, 1e-12),
        "c1_422_k1_00_11_max_subdistance_td": (-1e-12, 1e-12),
        "c1_422_k1_00_11_max_subdistance_mi_bits": (-1e-12, 1e-12),
        "c1_422_k1_00_11_min_recovery_fidelity": (1.0 - 1e-12, 1.0 + 1e-12),
        "c1_422_k1_00_10_max_subdistance_td": (-1e-12, 1e-12),
        "c1_422_k1_00_10_max_subdistance_mi_bits": (-1e-12, 1e-12),
        "c1_422_k1_00_10_min_recovery_fidelity": (1.0 - 1e-12, 1.0 + 1e-12),
        "c1_ctrl_product_n5_td": (0.99, 1.01),
        "c1_ctrl_product_n5_mi_bits": (1.98, 2.02),  # tighter than >= 0.99
        "c1_ctrl_product_n4_td": (0.99, 1.01),
        "c1_ctrl_product_n4_mi_bits": (1.98, 2.02),
        "c2_n8_m1_contig_le_005": (-0.05, 0.05),
        "c2_n8_m7_contig_ge_195": (1.95, 2.05),
        "c2_n8_jump_1_7_contig_ge_190": (1.90, 2.10),
        "c2_n8_m1_rand_le_005": (-0.05, 0.05),
        "c2_n8_m7_rand_ge_195": (1.95, 2.05),
        "c2_n8_jump_1_7_rand_ge_190": (1.90, 2.10),
        "c2_n6_m2_contig_le_032": (-0.32, 0.32),
        "c2_n6_m4_contig_ge_168": (1.68, 2.32),
        "c2_n6_jump_2_4_contig_ge_136": (1.36, 2.64),
        "c2_n6_m2_rand_le_032": (-0.32, 0.32),
        "c2_n6_m4_rand_ge_168": (1.68, 2.32),
        "c2_n6_jump_2_4_rand_ge_136": (1.36, 2.64),
        "c2_n8_m3_contig_le_032": (-0.32, 0.32),
        "c2_n8_m5_contig_ge_168": (1.68, 2.32),
        "c2_n8_jump_3_5_contig_ge_136": (1.36, 2.64),
        "c2_n8_m3_rand_le_032": (-0.32, 0.32),
        "c2_n8_m5_rand_ge_168": (1.68, 2.32),
        "c2_n8_jump_3_5_rand_ge_136": (1.36, 2.64),
        "c2_n6_max_page_err_contig": (-0.04, 0.04),
        "c2_n6_max_page_err_rand": (-0.04, 0.04),
        "c2_n8_max_page_err_contig": (-0.04, 0.04),
        "c2_n8_max_page_err_rand": (-0.04, 0.04),
        "c2_max_conservation_err_bits": (-1e-12, 1e-12),
        "c2_ctrl_ghz_n6_min_mi_bits": (0.99, 1.01),
        "c2_ctrl_ghz_n8_min_mi_bits": (0.99, 1.01),
    }
    tol_mismatches = []
    for tid, pred, tol in ast_specs:
        r = ev_results[tid]
        scale = abs(pred) if pred != 0.0 else 1.0
        lo, hi = pred - tol * scale, pred + tol * scale
        exp_lo, exp_hi = expected_intervals[tid]
        if abs(lo - exp_lo) > 1e-15 or abs(hi - exp_hi) > 1e-15:
            tol_mismatches.append((tid, (lo, hi), (exp_lo, exp_hi)))
        assert r["passed"] is True
        assert abs(r["predicted"] - pred) == 0.0 and abs(r["rel_tol"] - tol) == 0.0
    print(f"       tolerance mismatches vs P-010 falsifiers: {len(tol_mismatches)} {tol_mismatches}")
    # Check direct linkage between q36_metrics.json and evidence_q36.json actual values
    c1m = metrics["c1"]
    c2m = metrics["c2"]
    checks_map = {
        "c1_513_xl_norm_err": c1m["code_513_algebra"]["xl_ket0_eq_ket1_norm_err"],
        "c1_513_max_subdistance_td": c1m["code_513"]["max_subdistance_trace_distance"],
        "c1_513_max_subdistance_mi_bits": c1m["code_513"]["max_subdistance_mi_bits"],
        "c1_513_min_recovery_fidelity": c1m["code_513"]["min_recovery_fidelity"],
        "c1_513_min_entanglement_fidelity": c1m["code_513"]["min_entanglement_fidelity"],
        "c1_422_k2_max_subdistance_td": c1m["code_422_k2"]["max_subdistance_trace_distance"],
        "c1_422_k2_max_subdistance_mi_bits": c1m["code_422_k2"]["max_subdistance_mi_bits"],
        "c1_422_k2_min_recovery_fidelity": c1m["code_422_k2"]["min_recovery_fidelity"],
        "c1_422_k2_max_kl_err": c1m["code_422_k2"]["max_knill_laflamme_fro_err"],
        "c1_422_k1_00_11_max_subdistance_td": c1m["code_422_k1_00_11"]["max_subdistance_trace_distance"],
        "c1_422_k1_00_11_max_subdistance_mi_bits": c1m["code_422_k1_00_11"]["max_subdistance_mi_bits"],
        "c1_422_k1_00_11_min_recovery_fidelity": c1m["code_422_k1_00_11"]["min_recovery_fidelity"],
        "c1_422_k1_00_10_max_subdistance_td": c1m["code_422_k1_00_10"]["max_subdistance_trace_distance"],
        "c1_422_k1_00_10_max_subdistance_mi_bits": c1m["code_422_k1_00_10"]["max_subdistance_mi_bits"],
        "c1_422_k1_00_10_min_recovery_fidelity": c1m["code_422_k1_00_10"]["min_recovery_fidelity"],
        "c1_ctrl_product_n5_td": c1m["control_product_n5"]["max_pairwise_trace_distance"],
        "c1_ctrl_product_n5_mi_bits": c1m["control_product_n5"]["i_r_s0_bits"],
        "c1_ctrl_product_n4_td": c1m["control_product_n4"]["max_pairwise_trace_distance"],
        "c1_ctrl_product_n4_mi_bits": c1m["control_product_n4"]["i_r_s0_bits"],
        "c2_n8_m1_contig_le_005": c2m["jump_summary"]["contiguous"]["n8_m1"],
        "c2_n8_m7_contig_ge_195": c2m["jump_summary"]["contiguous"]["n8_m7"],
        "c2_n8_jump_1_7_contig_ge_190": c2m["jump_summary"]["contiguous"]["n8_jump_1_7"],
        "c2_n8_m1_rand_le_005": c2m["jump_summary"]["random"]["n8_m1"],
        "c2_n8_m7_rand_ge_195": c2m["jump_summary"]["random"]["n8_m7"],
        "c2_n8_jump_1_7_rand_ge_190": c2m["jump_summary"]["random"]["n8_jump_1_7"],
        "c2_n6_m2_contig_le_032": c2m["jump_summary"]["contiguous"]["n6_m2"],
        "c2_n6_m4_contig_ge_168": c2m["jump_summary"]["contiguous"]["n6_m4"],
        "c2_n6_jump_2_4_contig_ge_136": c2m["jump_summary"]["contiguous"]["n6_jump_2_4"],
        "c2_n6_m2_rand_le_032": c2m["jump_summary"]["random"]["n6_m2"],
        "c2_n6_m4_rand_ge_168": c2m["jump_summary"]["random"]["n6_m4"],
        "c2_n6_jump_2_4_rand_ge_136": c2m["jump_summary"]["random"]["n6_jump_2_4"],
        "c2_n8_m3_contig_le_032": c2m["jump_summary"]["contiguous"]["n8_m3"],
        "c2_n8_m5_contig_ge_168": c2m["jump_summary"]["contiguous"]["n8_m5"],
        "c2_n8_jump_3_5_contig_ge_136": c2m["jump_summary"]["contiguous"]["n8_jump_3_5"],
        "c2_n8_m3_rand_le_032": c2m["jump_summary"]["random"]["n8_m3"],
        "c2_n8_m5_rand_ge_168": c2m["jump_summary"]["random"]["n8_m5"],
        "c2_n8_jump_3_5_rand_ge_136": c2m["jump_summary"]["random"]["n8_jump_3_5"],
        "c2_n6_max_page_err_contig": c2m["jump_summary"]["contiguous"]["n6_max_page_err"],
        "c2_n6_max_page_err_rand": c2m["jump_summary"]["random"]["n6_max_page_err"],
        "c2_n8_max_page_err_contig": c2m["jump_summary"]["contiguous"]["n8_max_page_err"],
        "c2_n8_max_page_err_rand": c2m["jump_summary"]["random"]["n8_max_page_err"],
        "c2_max_conservation_err_bits": c2m["max_conservation_err_bits"],
        "c2_ctrl_ghz_n6_min_mi_bits": c2m["control_ghz_n6"]["min_single_qubit_mi_bits"],
        "c2_ctrl_ghz_n8_min_mi_bits": c2m["control_ghz_n8"]["min_single_qubit_mi_bits"],
    }
    val_diffs = [
        (k, ev_results[k]["actual"], float(v))
        for k, v in checks_map.items()
        if abs(ev_results[k]["actual"] - float(v)) > 0.0
    ]
    print(f"       evidence actual vs q36_metrics.json diffs: {len(val_diffs)} {val_diffs}")
    # Check audit_evidence_file gap: mutated copy of evidence_q36.json with altered metrics_file SHA?
    # Note: we do not write files; test in memory note: _check_seal checks payload SHA, not external metrics file.
    print("       note: seal omits tests for DF-QEC-01 t value, [[5,1,3]] KL/TP err, [[5,1,3]] conservation err, [[4,2,2]] k1 {|00>,|01>}")
    # Check if evidence_q36.json has any non-numeric or missing test gaps
    print(f"[A] Findings count: {len(findings)}")
    return {"findings": findings}


def audit_implementation_section(mod) -> Dict[str, object]:
    print("")
    print("=" * 72)
    print("PART B: INDEPENDENT IMPLEMENTATION, EIGENVALUE, SAMPLER & ATTACK AUDIT")
    print("=" * 72)
    findings: List[str] = []
    rng = np.random.default_rng(1337)

    # B1: Partial trace bit-ordering audit against independent einsum on asymmetric states
    max_pure_err = 0.0
    max_mixed_err = 0.0
    for n in (4, 5):
        psi = rng.standard_normal(1 << n) + 1.0j * rng.standard_normal(1 << n)
        psi /= np.linalg.norm(psi)
        # Asymmetric mixed state: convex combo of 3 random pure states
        rho = np.zeros((1 << n, 1 << n), dtype=np.complex128)
        for w in (0.5, 0.3, 0.2):
            v = rng.standard_normal(1 << n) + 1.0j * rng.standard_normal(1 << n)
            v /= np.linalg.norm(v)
            rho += w * np.outer(v, v.conj())
        for keep in ([0], [n - 1], [1, 3], [n - 1, 0, 2], list(reversed(range(n)))):
            r1 = mod.rdm_from_pure(psi, n, keep)
            r2 = indep_rdm_pure_einsum(psi, n, keep)
            max_pure_err = max(max_pure_err, float(np.linalg.norm(r1 - r2, "fro")))
            m1 = mod.rdm_from_mixed(rho, n, keep)
            m2 = indep_rdm_mixed_einsum(rho, n, keep)
            max_mixed_err = max(max_mixed_err, float(np.linalg.norm(m1 - m2, "fro")))
    print(f"[B1] partial trace vs independent einsum: max_pure_err={max_pure_err:.3e}, max_mixed_err={max_mixed_err:.3e}")
    assert max_pure_err < 1e-14 and max_mixed_err < 1e-14

    # B2: Stabilizer codewords vs textbook Laflamme [[5,1,3]] and Bell [[4,2,2]] + Pauli KL
    code5 = mod.build_five_qubit_code()
    code4 = mod.build_four_qubit_code()
    tk0, tk1 = textbook_513_codewords()
    ov5_0 = abs(complex(np.vdot(tk0, code5["ket0"])))
    ov5_1 = abs(complex(np.vdot(tk1, code5["ket1"])))
    # Check relative phase between textbook (|0>, |1>) and run_q36_bohm (|0>, |1>)
    ph0 = complex(np.vdot(tk0, code5["ket0"]))
    ph1 = complex(np.vdot(tk1, code5["ket1"]))
    rel_ph_err5 = abs(ph0 - ph1)
    # Wait: check sign of X_L = XXXXX on Laflamme ket0 vs ket1
    xl_tk_err = float(np.linalg.norm(indep_pauli("XXXXX") @ tk0 - tk1))
    print(f"[B2] [[5,1,3]] vs Laflamme textbook: |<0|0>|={ov5_0:.15f}, |<1|1>|={ov5_1:.15f}, rel_phase_diff={rel_ph_err5:.3e}, X_L_tk_err={xl_tk_err:.3e}")
    tb4 = textbook_422_codewords()
    ov4 = [abs(complex(np.vdot(tb4[i], code4["basis"][i]))) for i in range(4)]
    print(f"[B2] [[4,2,2]] vs textbook basis overlaps: {[round(x, 15) for x in ov4]}")

    # Check ALL Pauli errors of weight <= 2 for [[5,1,3]] and weight == 3 counterexample
    enc5 = code5["encoder"]
    max_kl_w2 = 0.0
    max_kl_w3 = 0.0
    for w in (1, 2):
        for idxs in itertools.combinations(range(5), w):
            for ops in itertools.product("XYZ", repeat=w):
                spec = ["I"] * 5
                for q, ch in zip(idxs, ops):
                    spec[q] = ch
                E = indep_pauli("".join(spec))
                M = enc5.conj().T @ E @ enc5
                c = 0.5 * np.trace(M)
                max_kl_w2 = max(max_kl_w2, float(np.linalg.norm(M - c * np.eye(2), "fro")))
    for idxs in itertools.combinations(range(5), 3):
        for ops in itertools.product("XYZ", repeat=3):
            spec = ["I"] * 5
            for q, ch in zip(idxs, ops):
                spec[q] = ch
            E = indep_pauli("".join(spec))
            M = enc5.conj().T @ E @ enc5
            c = 0.5 * np.trace(M)
            max_kl_w3 = max(max_kl_w3, float(np.linalg.norm(M - c * np.eye(2), "fro")))
    print(f"[B2] [[5,1,3]] exhaustive Pauli KL: max_wt<=2={max_kl_w2:.3e} (105 ops), max_wt=3={max_kl_w3:.6f} (must be >0)")

    # Check [[4,2,2]] ALL weight-1 (12 ops), ALL weight-2 (54 ops), and missing k=1 {|00>,|01>}
    enc4 = code4["encoder"]
    max_kl4_w1 = 0.0
    max_kl4_w2 = 0.0
    for w, store in ((1, "w1"), (2, "w2")):
        for idxs in itertools.combinations(range(4), w):
            for ops in itertools.product("XYZ", repeat=w):
                spec = ["I"] * 4
                for q, ch in zip(idxs, ops):
                    spec[q] = ch
                E = indep_pauli("".join(spec))
                M = enc4.conj().T @ E @ enc4
                c = 0.25 * np.trace(M)
                err = float(np.linalg.norm(M - c * np.eye(4), "fro"))
                if store == "w1":
                    max_kl4_w1 = max(max_kl4_w1, err)
                else:
                    max_kl4_w2 = max(max_kl4_w2, err)
    # Also test [[4,2,2]] k=1 {|00>,|01>} and 5 random k=1 subspaces + |S|=2 ablation
    b00, b01, b10, b11 = code4["basis"]
    enc4_01 = np.column_stack([b00, b01])
    psi4_01 = mod.build_purified_bell(enc4_01)
    max_mi_422_01_s1 = max(
        indep_svd_ent_bits(psi4_01, 5, [0]) + indep_svd_ent_bits(psi4_01, 5, [1 + q]) - indep_svd_ent_bits(psi4_01, 5, [0, 1 + q])
        for q in range(4)
    )
    max_mi_422_01_s2 = max(
        indep_svd_ent_bits(psi4_01, 5, [0]) + indep_svd_ent_bits(psi4_01, 5, [1 + a, 1 + b]) - indep_svd_ent_bits(psi4_01, 5, [0, 1 + a, 1 + b])
        for a, b in itertools.combinations(range(4), 2)
    )
    psi4_k2 = mod.build_purified_bell(enc4)
    min_mi_422_k2_s2 = min(
        indep_svd_ent_bits(psi4_k2, 6, [0, 1]) + indep_svd_ent_bits(psi4_k2, 6, [2 + a, 2 + b]) - indep_svd_ent_bits(psi4_k2, 6, [0, 1, 2 + a, 2 + b])
        for a, b in itertools.combinations(range(4), 2)
    )
    max_mi_422_k2_s2 = max(
        indep_svd_ent_bits(psi4_k2, 6, [0, 1]) + indep_svd_ent_bits(psi4_k2, 6, [2 + a, 2 + b]) - indep_svd_ent_bits(psi4_k2, 6, [0, 1, 2 + a, 2 + b])
        for a, b in itertools.combinations(range(4), 2)
    )
    print(f"[B2] [[4,2,2]] exhaustive Pauli KL: max_wt=1={max_kl4_w1:.3e}, max_wt=2={max_kl4_w2:.6f}")
    print(f"[B2] [[4,2,2]] k=1 {{|00>,|01>}} |S|=1 max I={max_mi_422_01_s1:.3e}, |S|=2 max I={max_mi_422_01_s2:.6f}")
    print(f"[B2] [[4,2,2]] k=2 |S|=2 ablation: min I={min_mi_422_k2_s2:.6f}, max I={max_mi_422_k2_s2:.6f} (bits, out of 4)")

    # B3: Ablation: Petz recovery below code distance ([[5,1,3]] |S^c|=2, [[4,2,2]] |S^c|=2)
    # and eigenvalue/trace check on ALL Petz outputs and controls
    k5_s2, _ = mod.erasure_kraus_operators(enc5, 5, [0, 1])
    kr5_s2, tp5_s2 = mod.build_petz_recovery_map(k5_s2, 2)
    haar2 = [mod.haar_random_state(2, rng) for _ in range(25)]
    fids_5_sc2 = [float(np.real(np.vdot(v, mod.apply_channel(mod.rdm_from_pure(enc5 @ v, 5, [0, 1]), kr5_s2) @ v))) for v in haar2]
    # Check full PSD and trace on valid [[5,1,3]] |S^c|=3 Petz outputs
    min_petz_eig = 0.0
    max_petz_tr_err = 0.0
    min_sigma_eig = 0.0
    for sc in itertools.combinations(range(5), 3):
        ke, _ = mod.erasure_kraus_operators(enc5, 5, sc)
        sigma_out = sum(a @ a.conj().T for a in ke) / 2.0
        min_sigma_eig = min(min_sigma_eig, float(np.min(np.linalg.eigvalsh(mod.hermitian_sym(sigma_out)))))
        kr, _ = mod.build_petz_recovery_map(ke, 2)
        for v in haar2:
            rrec = mod.apply_channel(mod.rdm_from_pure(enc5 @ v, 5, sc), kr)
            ev = np.linalg.eigvalsh(rrec)
            min_petz_eig = min(min_petz_eig, float(np.min(ev)))
            max_petz_tr_err = max(max_petz_tr_err, abs(float(np.real(np.trace(rrec))) - 1.0))
    print(f"[B3] [[5,1,3]] |S^c|=2 ablation: mean_F={np.mean(fids_5_sc2):.6f}, min_F={np.min(fids_5_sc2):.6f} (TP_err={tp5_s2:.3e})")
    print(f"[B3] [[5,1,3]] |S^c|=3 Petz output audit: min_eig={min_petz_eig:.3e}, max_tr_err={max_petz_tr_err:.3e}, min_sigma_out_eig={min_sigma_eig:.3e}")

    # B4: Eigenvalue clamping audit (EIG_CLIP = 1e-30) on controls and Haar draws
    dim_c6 = 64
    ket0_6 = np.zeros(2 * dim_c6, dtype=np.complex128); ket0_6[0] = 1.0
    ket1_6 = np.zeros(2 * dim_c6, dtype=np.complex128); ket1_6[-1] = 1.0
    rho_ghz6 = 0.5 * np.outer(ket0_6, ket0_6.conj()) + 0.5 * np.outer(ket1_6, ket1_6.conj())
    ghz_min_eig = min(
        float(np.min(np.linalg.eigvalsh(indep_rdm_mixed_einsum(rho_ghz6, 7, [0, 1]))))
        for _ in [0]
    )
    # Check eigenvalues of Haar n=8 RDMs for any hidden negative eigenvalues or (0, 1e-30] mass
    rng_eig = np.random.default_rng(4242)
    worst_neg = 0.0
    dropped_pos_sum = 0.0
    for _ in range(20):
        iso, _ = mod.mezzadri_haar_isometry(256, 2, rng_eig)
        psi = mod.build_purified_bell(iso)
        for m in range(1, 8):
            for idx in (list(range(1, 1 + m)), [0] + list(range(1, 1 + m))):
                rho = mod.rdm_from_pure(psi, 9, idx)
                ev = np.linalg.eigvalsh(rho)
                worst_neg = min(worst_neg, float(np.min(ev)))
                small_pos = ev[(ev > 0.0) & (ev <= mod.EIG_CLIP)]
                if small_pos.size:
                    dropped_pos_sum += float(np.sum(small_pos))
    print(f"[B4] EIG_CLIP={mod.EIG_CLIP:.1e} audit: ghz6_rs_min_eig={ghz_min_eig:.3e}, haar_n8_worst_neg_eig={worst_neg:.3e}, dropped_pos_sum={dropped_pos_sum:.3e}")

    # B5: DF-EMB-02 formula audit & mundane alternative explanation test
    # Compare df_emb_02_from_vectors against direct covariance (M M^T / N) and unencoded qubit!
    vecs_513 = [enc5 @ mod.haar_random_state(2, rng) for _ in range(25)]
    df_513 = mod.df_emb_02_from_vectors(vecs_513)
    mat = np.column_stack(vecs_513)
    cov_real = (mat.real @ mat.real.T) / 25.0
    cpx_r = np.vstack([mat.real, mat.imag])
    cov_cpx = (cpx_r @ cpx_r.T) / 25.0
    pr_real_cov = mod.participation_ratio(np.linalg.eigvalsh(mod.hermitian_sym(cov_real)))
    pr_cpx_cov = mod.participation_ratio(np.linalg.eigvalsh(mod.hermitian_sym(cov_cpx)))
    cov_diff = max(abs(df_513["pr_real_embedding"] - pr_real_cov), abs(df_513["pr_complexified_embedding"] - pr_cpx_cov))
    # Unencoded product qubit |psi> tensor |0>^4
    anc = np.zeros(16, dtype=np.complex128); anc[0] = 1.0
    unenc_ratios = []
    phase_rot_ratios = []
    real_only_ratios = []
    for _ in range(50):
        unenc_vecs = [np.kron(mod.haar_random_state(2, rng), anc) for _ in range(25)]
        unenc_ratios.append(mod.df_emb_02_from_vectors(unenc_vecs)["df_emb_02_ratio"])
        enc_vecs = [enc5 @ mod.haar_random_state(2, rng) for _ in range(25)]
        phase_rot_ratios.append(mod.df_emb_02_from_vectors([np.exp(1.0j * 0.7) * v for v in enc_vecs])["df_emb_02_ratio"])
        real_vecs = []
        for _j in range(25):
            r = rng.standard_normal(2); r /= np.linalg.norm(r)
            real_vecs.append(np.kron(r.astype(np.complex128), anc))
        real_only_ratios.append(mod.df_emb_02_from_vectors(real_vecs)["df_emb_02_ratio"])
    # Check global phase gauge sensitivity on [[5,1,3]]
    print(f"[B5] DF-EMB-02 Gram vs covariance diff={cov_diff:.3e}")
    print(f"[B5] DF-EMB-02 mundane control (50 seeds, N=25 states):")
    print(f"       UNENCODED |psi>x|0>^4: mean={np.mean(unenc_ratios):.4f}, std={np.std(unenc_ratios):.4f}, range=[{np.min(unenc_ratios):.4f}, {np.max(unenc_ratios):.4f}]")
    print(f"       [[5,1,3]] phase*e^(0.7i): mean={np.mean(phase_rot_ratios):.4f}, std={np.std(phase_rot_ratios):.4f}")
    print(f"       Real-only unencoded: mean={np.mean(real_only_ratios):.4f} (exact 1.0)")
    # Compare with metrics.json [[5,1,3]] haar ratio
    metrics = json.loads(METRICS_PATH.read_text(encoding="ascii"))
    rep_ratio = metrics["c1"]["code_513"]["df_emb_02_haar_codewords"]["df_emb_02_ratio"]
    print(f"       Reported [[5,1,3]] haar DF-EMB-02={rep_ratio:.4f} (indistinguishable from unencoded qubit!)")
    findings.append(
        f"MUNDANE_DF_EMB_02: reported [[5,1,3]] DF-EMB-02={rep_ratio:.4f} matches unencoded product qubit "
        f"|psi>x|0>^4 mean={np.mean(unenc_ratios):.4f}+/-{np.std(unenc_ratios):.4f}; it measures complex-vs-real rank doubling of N=25 Haar vectors in C^d, NOT QEC enfolding (diagnostic only, not a C1/C2 falsifier)"
    )

    # B6: Duplicate subset check in run_q36_bohm.py random sampler (exact replay of MASTER_SEED)
    ss = np.random.SeedSequence(mod.MASTER_SEED)
    _, _, _, _, _, seed_sub6, _, seed_sub8 = ss.spawn(8)
    for n_q, s_sub in ((6, seed_sub6), (8, seed_sub8)):
        r = np.random.default_rng(s_sub)
        per_m = {m: [] for m in range(1, n_q)}
        for _ in range(mod.N_HAAR_ISOMETRIES):
            for m in range(1, n_q):
                per_m[m].append(tuple(sorted(r.choice(n_q, size=m, replace=False).tolist())))
        dup_info = {m: len(v) - len(set(v)) for m, v in per_m.items()}
        total_possible = {m: math.comb(n_q, m) for m in range(1, n_q)}
        print(f"[B6] random subset duplicates across 20 independent draws n={n_q}: dups={dup_info}, C(n,m)={total_possible}")

    # B7: Mezzadri Haar isometry verification (isotropy / 2nd & 4th moments)
    rng_h = np.random.default_rng(9999)
    overlaps0 = []
    ov01 = []
    d_h = 16
    n_h = 5000
    for _ in range(n_h):
        iso, _ = mod.mezzadri_haar_isometry(d_h, 2, rng_h)
        overlaps0.append(abs(iso[0, 0]) ** 2)
        ov01.append(abs(iso[0, 1]) ** 2)
    arr0 = np.asarray(overlaps0)
    # Exact Haar: E[|u_0|^2] = 1/d, E[|u_0|^4] = 2/(d(d+1))
    e2_th = 1.0 / d_h
    e4_th = 2.0 / (d_h * (d_h + 1.0))
    print(f"[B7] Mezzadri Haar moment check (d={d_h}, N={n_h}): E[p]={arr0.mean():.6f} (th={e2_th:.6f}), E[p^2]={np.mean(arr0**2):.6f} (th={e4_th:.6f})")

    # B8: INVESTIGATE -5.7 sigma Page discrepancy & FULL 200-SEED SENSITIVITY SWEEP!!
    print("[B8] Running 200 independent 20-draw seeds (4000 Haar isometries per n) at n=6 and n=8...")
    rng_big = np.random.default_rng(20260101)
    n_seeds = 200
    draws_per_seed = 20
    results_b8 = {}
    for n_q in (6, 8):
        dim_out = 1 << n_q
        all_mi = {m: np.empty((n_seeds, draws_per_seed), dtype=np.float64) for m in range(1, n_q)}
        for s_i in range(n_seeds):
            for d_i in range(draws_per_seed):
                iso, _ = mod.mezzadri_haar_isometry(dim_out, 2, rng_big)
                psi = mod.build_purified_bell(iso)
                # Reference S(R) = 1.0 exact for isometry; compute via SVD for all m
                for m in range(1, n_q):
                    s_s = indep_svd_ent_bits(psi, n_q + 1, list(range(1, 1 + m)))
                    s_rs = indep_svd_ent_bits(psi, n_q + 1, [0] + list(range(1, 1 + m)))
                    all_mi[m][s_i, d_i] = 1.0 + s_s - s_rs
        print(f"  n={n_q} (4000 draws total; 200 seeds of N=20):")
        for m in range(1, n_q // 2):
            vals = all_mi[m].reshape(-1)
            seed_means = all_mi[m].mean(axis=1)
            p_asym = mod.page_mi_analytical_bits(n_q, m)
            p_exact = mod.page_mi_exact_bits(n_q, m)
            pop_mean = float(vals.mean())
            pop_std = float(vals.std(ddof=1))
            pop_se = pop_std / math.sqrt(vals.size)
            z_vs_asym = (pop_mean - p_asym) / pop_se
            z_vs_exact = (pop_mean - p_exact) / pop_se
            fail_004 = int(np.sum(np.abs(seed_means - p_asym) > 0.04))
            print(
                f"    m={m}: pop_mean={pop_mean:.6f}+/-{pop_se:.6f} (std={pop_std:.6f}), "
                f"page_asym={p_asym:.6f} (z={z_vs_asym:+.2f}), page_exact={p_exact:.6f} (z={z_vs_exact:+.2f}), "
                f"seed_mean_range=[{seed_means.min():.5f}, {seed_means.max():.5f}], "
                f"P(|err|>0.04)={fail_004}/{n_seeds}"
            )
            results_b8[(n_q, m)] = (seed_means, p_asym, p_exact, pop_mean, pop_se, fail_004)
        # Check P-010 threshold failure rates across the 200 seeds
        if n_q == 6:
            sm2 = all_mi[2].mean(axis=1)
            sm4 = all_mi[4].mean(axis=1)
            sm1 = all_mi[1].mean(axis=1)
            p1, p2 = mod.page_mi_analytical_bits(6, 1), mod.page_mi_analytical_bits(6, 2)
            f_m2 = int(np.sum(sm2 > 0.32))
            f_m4 = int(np.sum(sm4 < 1.68))
            f_j24 = int(np.sum((sm4 - sm2) < 1.36))
            f_page6 = int(np.sum((np.abs(sm1 - p1) > 0.04) | (np.abs(sm2 - p2) > 0.04)))
            print(f"    n=6 seed fail rates (/200): m2>0.32:{f_m2}, m4<1.68:{f_m4}, jump<1.36:{f_j24}, page_err>0.04:{f_page6}")
            if f_page6 > 0 or f_m2 > 0 or f_m4 > 0 or f_j24 > 0:
                findings.append(
                    f"SEED_SENSITIVITY_N6: across 200 independent 20-draw seeds, P-010 n=6 fails: "
                    f"page_err>0.04={f_page6}/200, m2>0.32={f_m2}/200, m4<1.68={f_m4}/200, jump<1.36={f_j24}/200"
                )
        else:
            sm1 = all_mi[1].mean(axis=1)
            sm2 = all_mi[2].mean(axis=1)
            sm3 = all_mi[3].mean(axis=1)
            sm5 = all_mi[5].mean(axis=1)
            sm7 = all_mi[7].mean(axis=1)
            p1 = mod.page_mi_analytical_bits(8, 1)
            p2 = mod.page_mi_analytical_bits(8, 2)
            p3 = mod.page_mi_analytical_bits(8, 3)
            f_m1 = int(np.sum(sm1 > 0.05))
            f_m7 = int(np.sum(sm7 < 1.95))
            f_j17 = int(np.sum((sm7 - sm1) < 1.90))
            f_m3 = int(np.sum(sm3 > 0.32))
            f_m5 = int(np.sum(sm5 < 1.68))
            f_j35 = int(np.sum((sm5 - sm3) < 1.36))
            f_page8 = int(np.sum((np.abs(sm1 - p1) > 0.04) | (np.abs(sm2 - p2) > 0.04) | (np.abs(sm3 - p3) > 0.04)))
            print(
                f"    n=8 seed fail rates (/200): m1>0.05:{f_m1}, m7<1.95:{f_m7}, j17<1.90:{f_j17}, "
                f"m3>0.32:{f_m3}, m5<1.68:{f_m5}, j35<1.36:{f_j35}, page_err>0.04:{f_page8}"
            )
            if any(x > 0 for x in (f_m1, f_m7, f_j17, f_m3, f_m5, f_j35, f_page8)):
                findings.append(
                    f"SEED_SENSITIVITY_N8: across 200 independent 20-draw seeds, P-010 n=8 fails: "
                    f"m3>0.32={f_m3}/200, m5<1.68={f_m5}/200, j35<1.36={f_j35}/200, page_err>0.04={f_page8}/200"
                )

    # Check the original q36_metrics.json seed=20261226 z-score against TRUE population mean & std!
    metrics = json.loads(METRICS_PATH.read_text(encoding="ascii"))
    print("  Original seed=20261226 comparison against 4000-draw population (and reported 20-draw SE):")
    for n_q in (6, 8):
        for kind in ("contiguous", "random"):
            for m in range(1, n_q // 2):
                row = metrics["c2"][f"haar_n{n_q}"]["by_subset_kind"][kind][str(m)]
                rep_mean = row["mean_i_r_s_bits"]
                rep_se = row["se_i_r_s_bits"]
                _, p_asym, p_exact, pop_mean, pop_se, _ = results_b8[(n_q, m)]
                pop_std_20 = pop_se * math.sqrt(4000.0) / math.sqrt(20.0)
                z_rep_vs_pop = (rep_mean - pop_mean) / pop_std_20
                z_self = (rep_mean - p_exact) / rep_se
                print(
                    f"    n={n_q} {kind:10s} m={m}: rep={rep_mean:.6f} (rep_SE={rep_se:.6f}), "
                    f"pop_mean={pop_mean:.6f} (pop_SE20={pop_std_20:.6f}), "
                    f"z_vs_pop={z_rep_vs_pop:+.2f}, z_self_vs_page_exact={z_self:+.2f}"
                )

    # B8b: Direct proof of Haar-isometry vs Haar-pure-state Page curve mismatch!
    print("[B8b] Haar-isometry vs Haar-pure-state exact comparison (N=4000 each):")
    rng_cmp = np.random.default_rng(20260202)
    for n_q in (6, 8):
        dim_rc = 1 << (n_q + 1)
        pure_mis = {m: [] for m in range(1, n_q // 2)}
        for _ in range(4000):
            psi_p = mod.haar_random_state(dim_rc, rng_cmp)
            s_r_p = indep_svd_ent_bits(psi_p, n_q + 1, [0])
            for m in range(1, n_q // 2):
                s_s_p = indep_svd_ent_bits(psi_p, n_q + 1, list(range(1, 1 + m)))
                s_rs_p = indep_svd_ent_bits(psi_p, n_q + 1, [0] + list(range(1, 1 + m)))
                pure_mis[m].append(s_r_p + s_s_p - s_rs_p)
        for m in range(1, n_q // 2):
            arr_p = np.asarray(pure_mis[m], dtype=np.float64)
            p_mean = float(arr_p.mean())
            p_se = float(arr_p.std(ddof=1) / math.sqrt(arr_p.size))
            _, p_asym, p_exact, iso_mean, iso_se, _ = results_b8[(n_q, m)]
            # True Page mutual info for Haar pure state includes E_Page[S(R)]
            e_sr_page = mod.page_entropy_exact_bits(2, 1 << n_q)
            p_pure_true = e_sr_page + mod.page_entropy_exact_bits(1 << m, 1 << (n_q - m + 1)) - mod.page_entropy_exact_bits(1 << (m + 1), 1 << (n_q - m))
            iso_pred = (3.0 * (4.0 ** m - 1.0)) / (4.0 * (2.0 ** n_q) * math.log(2.0))
            rel_bias = (iso_mean - p_asym) / p_asym
            print(
                f"    n={n_q} m={m}: iso_mean={iso_mean:.6f} vs 3*(4^m-1)/(4*2^n*ln2)={iso_pred:.6f} | "
                f"pure_mean={p_mean:.6f}+/-{p_se:.6f} vs true_pure_Page={p_pure_true:.6f} | "
                f"reported_page_exact={p_exact:.6f}, reported_page_asym={p_asym:.6f} (iso bias={rel_bias*100:+.2f}%)"
            )
            if abs(iso_mean - p_asym) / iso_se > 10.0 and abs(rel_bias) > 0.05:
                findings.append(
                    f"ISOMETRIC_VS_PURE_PAGE_BIAS: n={n_q} m={m} Haar isometry mean={iso_mean:.6f} is {rel_bias*100:+.2f}% "
                    f"(z={(iso_mean-p_asym)/iso_se:+.1f}) from page_mi_analytical_bits={p_asym:.6f} "
                    f"and matches 3*(4^m-1)/(4*2^n*ln2)={iso_pred:.6f}, because V is an exact isometry (rho_R=I/2), not a Haar pure state on R x C"
                )

    # B9: Direct test of Petz recovery fidelity on Haar n=8, m=1 (|S^c|=7)
    # Attacks Q36 mechanism's claim F=1 on logical_leakage_bits in [0, 0.05]!
    rng_p = np.random.default_rng(777)
    fids_n8_sc7 = []
    efids_n8_sc7 = []
    mis_n8_m1 = []
    for _ in range(20):
        iso, _ = mod.mezzadri_haar_isometry(256, 2, rng_p)
        psi = mod.build_purified_bell(iso)
        mi1 = 1.0 + indep_svd_ent_bits(psi, 9, [1]) - indep_svd_ent_bits(psi, 9, [0, 1])
        ke, _ = mod.erasure_kraus_operators(iso, 8, list(range(1, 8)))
        kr, _ = mod.build_petz_recovery_map(ke, 2)
        psi_rsc = mod.rdm_from_pure(psi, 9, [0] + list(range(2, 9)))
        kr_ir = [np.kron(I2, k) for k in kr]
        rho_rl = mod.apply_channel(psi_rsc, kr_ir)
        bell = np.eye(2, dtype=np.complex128).reshape(-1) / math.sqrt(2.0)
        ef = float(np.real(np.vdot(bell, rho_rl @ bell)))
        mis_n8_m1.append(mi1)
        efids_n8_sc7.append(ef)
    print(f"[B9] Haar n=8, m=1 (|S^c|=7) actual Petz entanglement fidelity: mean_I={np.mean(mis_n8_m1):.6f}, mean_Fe={np.mean(efids_n8_sc7):.6f}, min_Fe={np.min(efids_n8_sc7):.6f} (NOT 1.0!)")
    if np.min(efids_n8_sc7) < 0.9999:
        findings.append(
            f"MECHANISM_FIDELITY_FALSE_ON_HAAR_DOMAIN: on Haar n=8 m=1 (mean I={np.mean(mis_n8_m1):.5f} in [0, 0.05]), "
            f"Petz entanglement fidelity is mean={np.mean(efids_n8_sc7):.6f}, min={np.min(efids_n8_sc7):.6f}, NOT 1.0"
        )

    # B10: Coherent GHZ & shallow-product controls (non-Haar negative controls)
    ket0 = np.zeros(1 << 9, dtype=np.complex128); ket0[0] = 1.0
    ket1 = np.zeros(1 << 9, dtype=np.complex128); ket1[-1] = 1.0
    psi_cghz = (ket0 + ket1) / math.sqrt(2.0)
    cghz_mis = [
        1.0 + indep_svd_ent_bits(psi_cghz, 9, list(range(1, 1 + m))) - indep_svd_ent_bits(psi_cghz, 9, [0] + list(range(1, 1 + m)))
        for m in range(1, 8)
    ]
    print(f"[B10] Coherent GHZ n=8 I(R;S) across m=1..7: {[round(x, 6) for x in cghz_mis]} (flat 1.0 bit, zero jump)")
    # Check classical dephased GHZ via independent formula
    rho_dghz = 0.5 * np.outer(ket0, ket0.conj()) + 0.5 * np.outer(ket1, ket1.conj())
    r_s = indep_rdm_mixed_einsum(rho_dghz, 9, [1])
    r_rs = indep_rdm_mixed_einsum(rho_dghz, 9, [0, 1])
    ev_s = np.linalg.eigvalsh(r_s); ev_s = ev_s[ev_s > 0]
    ev_rs = np.linalg.eigvalsh(r_rs); ev_rs = ev_rs[ev_rs > 0]
    mi_dghz = 1.0 + float(-np.sum(ev_s * np.log2(ev_s))) - float(-np.sum(ev_rs * np.log2(ev_rs)))
    print(f"[B10] Dephased GHZ n=8 independent I(R;S_0)={mi_dghz:.12f}")

    # B11: Exact deterministic reproduction check of run_q36_bohm.py key metrics
    ss2 = np.random.SeedSequence(mod.MASTER_SEED)
    s5, _, _, _, si6, ss6, si8, ss8 = ss2.spawn(8)
    rep_c2_n6 = mod.evaluate_haar_ensemble_c2(6, np.random.default_rng(si6), np.random.default_rng(ss6))
    rep_c2_n8 = mod.evaluate_haar_ensemble_c2(8, np.random.default_rng(si8), np.random.default_rng(ss8))
    diff_n6 = abs(rep_c2_n6["by_subset_kind"]["contiguous"]["2"]["mean_i_r_s_bits"] - metrics["c2"]["haar_n6"]["by_subset_kind"]["contiguous"]["2"]["mean_i_r_s_bits"])
    diff_n8 = abs(rep_c2_n8["by_subset_kind"]["contiguous"]["1"]["mean_i_r_s_bits"] - metrics["c2"]["haar_n8"]["by_subset_kind"]["contiguous"]["1"]["mean_i_r_s_bits"])
    print(f"[B11] deterministic reproduction diff: n6_m2={diff_n6:.3e}, n8_m1={diff_n8:.3e}")
    assert diff_n6 == 0.0 and diff_n8 == 0.0

    # B12: Threshold margin check on original seed=20261226
    jc = metrics["c2"]["jump_summary"]["contiguous"]
    jr = metrics["c2"]["jump_summary"]["random"]
    print("[B12] Original seed=20261226 P-010 margins:")
    print(f"       n8_m1 <= 0.05: contig={jc['n8_m1']:.5f} (margin={0.05-jc['n8_m1']:.5f}), rand={jr['n8_m1']:.5f} (margin={0.05-jr['n8_m1']:.5f})")
    print(f"       n8_m7 >= 1.95: contig={jc['n8_m7']:.5f} (margin={jc['n8_m7']-1.95:.5f}), rand={jr['n8_m7']:.5f} (margin={jr['n8_m7']-1.95:.5f})")
    print(f"       n6_m2 <= 0.32: contig={jc['n6_m2']:.5f} (margin={0.32-jc['n6_m2']:.5f}), rand={jr['n6_m2']:.5f} (margin={0.32-jr['n6_m2']:.5f})")
    print(f"       n6_m4 >= 1.68: contig={jc['n6_m4']:.5f} (margin={jc['n6_m4']-1.68:.5f}), rand={jr['n6_m4']:.5f} (margin={jr['n6_m4']-1.68:.5f})")
    print(f"       n8_m3 <= 0.32: contig={jc['n8_m3']:.5f} (margin={0.32-jc['n8_m3']:.5f}), rand={jr['n8_m3']:.5f} (margin={0.32-jr['n8_m3']:.5f})")
    print(f"       n8_m5 >= 1.68: contig={jc['n8_m5']:.5f} (margin={jc['n8_m5']-1.68:.5f}), rand={jr['n8_m5']:.5f} (margin={jr['n8_m5']-1.68:.5f})")
    print(f"       max_page_err <= 0.04: n6c={jc['n6_max_page_err']:.5f}, n6r={jr['n6_max_page_err']:.5f}, n8c={jc['n8_max_page_err']:.5f}, n8r={jr['n8_max_page_err']:.5f}")

    print(f"[B] Findings count: {len(findings)}")
    return {"findings": findings}


def main() -> int:
    mod = load_run_module()
    res_a = audit_formalgen_section(mod)
    res_b = audit_implementation_section(mod)
    all_findings = res_a["findings"] + res_b["findings"]
    print("")
    print("=" * 72)
    print(f"SUMMARY OF ALL FINDINGS ({len(all_findings)} items)")
    print("=" * 72)
    for i, f in enumerate(all_findings, 1):
        print(f"{i}. {f}")
    # Return nonzero if any formalgen/domain/vacuity/seed-sensitivity refutation triggered
    severe_prefixes = (
        "SEAL_FAIL",
        "CHAIN_HASH_MISMATCH",
        "UPSTREAM_CHAIN_MISMATCH",
        "LEAN_PROVES_TRIVIAL_RATIONAL_POINT_ONLY",
        "GUARD_EXCLUDES_DOMAIN_POINT",
        "DOMAIN_EXCLUDES_C1_STABILIZER_CODES",
        "VACUOUS_CONSTANT_BRIDGE",
        "MECHANISM_FIDELITY_FALSE_ON_HAAR_DOMAIN",
        "SEED_SENSITIVITY_",
        "ISOMETRIC_VS_PURE_PAGE_BIAS",
    )
    severe = [f for f in all_findings if f.startswith(severe_prefixes)]
    print("")
    print(f"SEVERE_COUNT={len(severe)}")
    return 2 if severe else 0


if __name__ == "__main__":
    raise SystemExit(main())
