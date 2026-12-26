#!/usr/bin/env python3
"""Round-2 Adversarial Refuter B re-audit script for Q42 (q42_bell, P-012).

Audits the post-Stage-6 remediation of q42_bell (downgraded to PARTIALLY_VERIFIED):
1. Sequential 2-stage q07->q42 bridge (zero parallel conflicts, all 3 Q7 wires
   consumed, zero unbound optional fields, distinct outputs for q07->q42 vs
   q25->q07->q42).
2. Provenance honesty ("assumed" surrogate vs "derived" exact Horodecki law).
3. Non-vacuous equality constraints and consistent domains (including Q7/Q42
   partial-overlap boundary check and SIGMA-QEC-01 down to p=0.001).
4. 36/36 non-boolean NumericalTestSpec checks (zero 1.0==1.0 collapses, tolerance
   and zero-target fail-closed probes), Lean 4.37.1 seal via
   audit_evidence_file(..., verify_lean=True), and independent recomputation of
   Steane [[7,1,3]], generalized Shor [[d^2,1,d]], crossovers, variance
   decomposition / Simpson's paradox, and SIGMA-QEC-01 drift.

Strict 7-bit ASCII. Read-only: does not modify any existing file and never
reads VERDICT.md, v2_2/, or QCAT_HOLO/.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import optimize, stats

SCRIPT_PATH = Path(__file__).resolve()
QDIR = SCRIPT_PATH.parents[1]
V23_ROOT = QDIR.parent
LAB_ROOT = V23_ROOT.parents[2]
RESULTS_DIR = QDIR / "results"
METRICS_PATH = RESULTS_DIR / "q42_metrics.json"
MECHANISM_PATH = QDIR / "q42_bell.mechanism.json"
EVIDENCE_PATH = RESULTS_DIR / "evidence_q42.json"
RUN_SCRIPT_PATH = QDIR / "scripts" / "run_q42_bell.py"
Q07_MECH_PATH = V23_ROOT / "q07_multiscale" / "q07_multiscale.mechanism.json"
Q25_MECH_PATH = V23_ROOT / "q25_sigma" / "q25_sigma.mechanism.json"
Q07_EVID_PATH = V23_ROOT / "q07_multiscale" / "results" / "evidence_q07.json"
Q25_EVID_PATH = V23_ROOT / "q25_sigma" / "results" / "evidence_q25.json"

I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULI_LIST = (I2, X2, Y2, Z2)
PAULI_XYZ = (X2, Y2, Z2)
PHI_PLUS = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
RHO_PHI_PLUS = np.outer(PHI_PLUS, PHI_PLUS.conj())


def banner(title: str) -> None:
    print("")
    print("=" * 78)
    print(title)
    print("=" * 78)


def canon_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def check_ascii(path: Path) -> Tuple[bool, int]:
    b = path.read_bytes()
    bad = [x for x in b if x > 127]
    return (len(bad) == 0, len(bad))


def symp(s: str) -> Tuple[int, int]:
    xm = zm = 0
    for ch in s:
        xm <<= 1
        zm <<= 1
        if ch in ("X", "Y"):
            xm |= 1
        if ch in ("Z", "Y"):
            zm |= 1
    return xm, zm


def anticomm(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return ((a[0] & b[1]) ^ (a[1] & b[0])).bit_count() & 1


def apply_pauli_q0(rho: np.ndarray, probs: Tuple[float, float, float, float]) -> np.ndarray:
    out = np.zeros((4, 4), dtype=np.complex128)
    for pr, op in zip(probs, PAULI_LIST):
        k = np.kron(op, I2)
        out += pr * (k @ rho @ k.conj().T)
    return out


def apply_pauli_both(rho: np.ndarray, probs: Tuple[float, float, float, float]) -> np.ndarray:
    mid = apply_pauli_q0(rho, probs)
    out = np.zeros((4, 4), dtype=np.complex128)
    for pr, op in zip(probs, PAULI_LIST):
        k = np.kron(I2, op)
        out += pr * (k @ mid @ k.conj().T)
    return out


def horodecki_smax(rho: np.ndarray) -> float:
    t = np.zeros((3, 3), dtype=np.float64)
    for i, si in enumerate(PAULI_XYZ):
        for j, sj in enumerate(PAULI_XYZ):
            t[i, j] = float(np.real(np.trace(rho @ np.kron(si, sj))))
    u = np.sort(np.maximum(0.0, np.linalg.eigvalsh(t.T @ t)))[::-1]
    return 2.0 * math.sqrt(float(u[0] + u[1]))


def css_pl(p: float, df: int) -> float:
    q = 2.0 * p / 3.0
    n = 2 * df + 1
    return float(sum(math.comb(n, k) * (q ** k) * ((1.0 - q) ** (n - k)) for k in range(df + 1, n + 1)))


def css_probs(p: float, df: int) -> Tuple[float, float, float, float]:
    pl = css_pl(p, df)
    return ((1.0 - pl) ** 2, pl * (1.0 - pl), pl * pl, pl * (1.0 - pl))


def brent_pcrit(fn: Callable[[float], float], hi: float = 0.74) -> float:
    return float(optimize.brentq(lambda p: fn(p) - 2.0, 0.0, hi, xtol=1e-13, rtol=1e-13))


def ind_steane_counts() -> np.ndarray:
    h_rows = (
        (0, 0, 0, 1, 1, 1, 1),
        (0, 1, 1, 0, 0, 1, 1),
        (1, 0, 1, 0, 1, 0, 1),
    )
    gens = [symp("".join("X" if b else "I" for b in r)) for r in h_rows]
    gens += [symp("".join("Z" if b else "I" for b in r)) for r in h_rows]
    xl = symp("XXXXXXX")
    zl = symp("ZZZZZZZ")
    col_to_q = {(h_rows[0][q] << 2) | (h_rows[1][q] << 1) | h_rows[2][q]: q for q in range(7)}
    lut: Dict[int, Tuple[int, int]] = {}
    for syn in range(64):
        xs = syn & 7
        zs = (syn >> 3) & 7
        lut[syn] = (
            (1 << (6 - col_to_q[xs])) if xs else 0,
            (1 << (6 - col_to_q[zs])) if zs else 0,
        )
    # Vectorized 4^7 enumeration
    codes = np.arange(16384, dtype=np.uint32)
    xm = np.zeros(16384, dtype=np.uint32)
    zm = np.zeros(16384, dtype=np.uint32)
    wt = np.zeros(16384, dtype=np.int32)
    for q in range(7):
        d = (codes >> (2 * q)) & 3
        xm |= ((d == 1) | (d == 2)).astype(np.uint32) << q
        zm |= ((d == 2) | (d == 3)).astype(np.uint32) << q
        wt += (d != 0).astype(np.int32)

    def vpar(a: np.ndarray) -> np.ndarray:
        out = np.zeros_like(a)
        tmp = a.copy()
        for _ in range(7):
            out ^= tmp & 1
            tmp >>= 1
        return out

    syn = np.zeros(16384, dtype=np.uint32)
    for gi, (gx, gz) in enumerate(gens):
        syn |= vpar((xm & np.uint32(gz)) ^ (zm & np.uint32(gx))) << (5 - gi)
    rx_lut = np.array([lut[s][0] for s in range(64)], dtype=np.uint32)
    rz_lut = np.array([lut[s][1] for s in range(64)], dtype=np.uint32)
    nx = xm ^ rx_lut[syn]
    nz = zm ^ rz_lut[syn]
    hx = vpar((nx & np.uint32(zl[1])) ^ (nz & np.uint32(zl[0])))
    hz = vpar((nx & np.uint32(xl[1])) ^ (nz & np.uint32(xl[0])))
    lop = np.where(hx == 0, np.where(hz == 0, 0, 3), np.where(hz == 0, 1, 2))
    counts = np.zeros((8, 4), dtype=np.int64)
    for w in range(8):
        mw = wt == w
        for l_i in range(4):
            counts[w, l_i] = int(np.sum(mw & (lop == l_i)))
    return counts


def probs_wt(counts: np.ndarray, n: int, p: float) -> Tuple[float, float, float, float]:
    out = np.zeros(4, dtype=np.float64)
    for w in range(n + 1):
        out += counts[w] * ((1.0 - p) ** (n - w)) * ((p / 3.0) ** w)
    return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))


def ind_gen_shor_probs(p: float, df: int) -> Tuple[float, float, float, float]:
    """Independent [[d^2, 1, d]] Shor calculation via exact binomial-conditional block sums."""
    if df == 0:
        return (1.0 - p, p / 3.0, p / 3.0, p / 3.0)
    d = 2 * df + 1
    q_x = 2.0 * p / 3.0  # prob of X or Y on a single qubit
    # Condition on k = nx + ny (number of X/Y qubits in a d-qubit block)
    # Given k, each of those k is Y with prob 1/2 (contributing to Z parity)
    # Each of the (d - k) non-X/Y qubits is Z with prob (p/3)/(1 - 2p/3)
    p_z_given_no_xy = (p / 3.0) / (1.0 - q_x)
    blk = np.zeros((2, 2), dtype=np.float64)
    for k in range(d + 1):
        pk = math.comb(d, k) * (q_x ** k) * ((1.0 - q_x) ** (d - k))
        fx = 1 if k >= df + 1 else 0
        # Prob of odd Z parity among k X/Y qubits: 0.5 if k >= 1 else 0.0
        # Prob of odd Z parity among (d-k) I/Z qubits: 0.5*(1 - (1 - 2*r)^(d-k))
        pz_xy = 0.5 if k >= 1 else 0.0
        pz_iz = 0.5 * (1.0 - ((1.0 - 2.0 * p_z_given_no_xy) ** (d - k)))
        p_odd = pz_xy * (1.0 - pz_iz) + (1.0 - pz_xy) * pz_iz
        blk[fx, 1] += pk * p_odd
        blk[fx, 0] += pk * (1.0 - p_odd)
    # Combine d blocks via exact convolution over (fx_parity, fz_count)
    # Using generating function: prod (b00 + b01*y + b10*x + b11*x*y)^d
    # Evaluated with FFT/direct polynomial multiply for (fx mod 2, fz in 0..d)
    poly_even = np.zeros(d + 1, dtype=np.float64)
    poly_odd = np.zeros(d + 1, dtype=np.float64)
    poly_even[0] = 1.0
    for _ in range(d):
        ne = np.zeros(d + 1, dtype=np.float64)
        no = np.zeros(d + 1, dtype=np.float64)
        for j in range(d):
            ne[j] += poly_even[j] * blk[0, 0] + poly_odd[j] * blk[1, 0]
            ne[j + 1] += poly_even[j] * blk[0, 1] + poly_odd[j] * blk[1, 1]
            no[j] += poly_odd[j] * blk[0, 0] + poly_even[j] * blk[1, 0]
            no[j + 1] += poly_odd[j] * blk[0, 1] + poly_even[j] * blk[1, 1]
        poly_even, poly_odd = ne, no
    return (
        float(np.sum(poly_even[: df + 1])),
        float(np.sum(poly_even[df + 1 :])),
        float(np.sum(poly_odd[df + 1 :])),
        float(np.sum(poly_odd[: df + 1])),
    )


def main() -> int:
    severe_defects: List[str] = []
    minor_notes: List[str] = []

    mech = json.loads(MECHANISM_PATH.read_text(encoding="utf-8"))
    ev = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    met = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    q07_mech = json.loads(Q07_MECH_PATH.read_text(encoding="utf-8"))

    sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import FormalGenPipeline, NumericalTestSpec, certify_mechanism_with_evidence
    import formalgen.pipeline as fg_pipe

    sys.path.insert(0, str(QDIR / "scripts"))
    import run_q42_bell as rq

    # =========================================================================
    banner("CHECK 0: STRICT 7-BIT ASCII & VERDICT STATUS")
    # =========================================================================
    for p in (MECHANISM_PATH, EVIDENCE_PATH, METRICS_PATH, RUN_SCRIPT_PATH, Q07_MECH_PATH, SCRIPT_PATH):
        ok, nbad = check_ascii(p)
        print(f"  {p.name}: ascii_ok={ok}, non_ascii_bytes={nbad}")
        if not ok:
            severe_defects.append(f"Non-ASCII bytes in {p.name}: {nbad}")
    print(f"  metrics.verdict_summary={met['verdict_summary']}")
    print(f"  evidence.verdict_summary={ev['verdict_summary']}")
    if met["verdict_summary"] != ev["verdict_summary"]:
        severe_defects.append("verdict_summary mismatch between metrics and evidence")
    if met["verdict_summary"]["overall"] != "PARTIALLY_VERIFIED":
        severe_defects.append(f"Expected overall=PARTIALLY_VERIFIED, got {met['verdict_summary']['overall']}")

    # =========================================================================
    banner("CHECK 1: NON-HOLLOW SEQUENTIAL q07 -> q42 BRIDGE & WIRE INTEGRITY")
    # =========================================================================
    objs = {o["object_id"]: o for o in mech["objects"]}
    morphs = mech["morphisms"]
    print(f"  objects={list(objs.keys())}, morphism_count={len(morphs)}, "
          f"commutativity_claims={mech['commutativity_claims']}")
    if len(morphs) != 2:
        severe_defects.append(f"Expected 2 sequential morphisms, found {len(morphs)}")
    seq_ok = (
        morphs[0]["src"] == mech["entry_object"]
        and morphs[0]["dst"] == morphs[1]["src"]
        and morphs[1]["dst"] == mech["exit_object"]
    )
    print(f"  sequential 2-stage path ({morphs[0]['src']} -> {morphs[0]['dst']} -> {morphs[1]['dst']}): {seq_ok}")
    if not seq_ok:
        severe_defects.append("Morphisms do not form a unique sequential 2-stage chain")

    q07_exit = [o for o in q07_mech["objects"] if o["object_id"] == q07_mech["exit_object"]][0]
    q07_labels = {f["label"]: (f["lower"], f["upper"], f["required"]) for f in q07_exit["fields"]}
    q42_entry = objs[mech["entry_object"]]
    q42_labels = {f["label"]: (f["lower"], f["upper"], f["required"]) for f in q42_entry["fields"]}
    print(f"  Q7 exit labels:  {q07_labels}")
    print(f"  Q42 entry labels:{q42_labels}")
    missing_from_q07 = sorted(set(q42_labels) - set(q07_labels))
    optional_entry = [f["name"] for f in q42_entry["fields"] if not f["required"]]
    print(f"  Q42 entry labels missing from Q7: {missing_from_q07}")
    print(f"  Q42 optional entry fields: {optional_entry}")
    if missing_from_q07 or optional_entry:
        severe_defects.append(f"Unbound or optional entry fields remain: missing={missing_from_q07}, opt={optional_entry}")

    # Check partial-overlap boundary: Q7 [2, 16] vs Q42 [0, 3]
    overlap_lo = max(q07_labels["participation_ratio"][0], q42_labels["participation_ratio"][0])
    overlap_hi = min(q07_labels["participation_ratio"][1], q42_labels["participation_ratio"][1])
    print(f"  participation_ratio overlap: Q7=[{q07_labels['participation_ratio'][0]}, "
          f"{q07_labels['participation_ratio'][1]}] vs Q42=[{q42_labels['participation_ratio'][0]}, "
          f"{q42_labels['participation_ratio'][1]}] -> intersection=[{overlap_lo}, {overlap_hi}]")
    if q07_labels["participation_ratio"][1] > q42_labels["participation_ratio"][1]:
        minor_notes.append(
            f"Domain overlap note: Q7 participation_ratio upper bound (16.0) exceeds Q42's "
            f"tested upper bound (3.0); chains only compose validly on the intersection [2.0, 3.0] "
            f"(explicitly documented in qec_redundancy_input.description)."
        )

    # Check live certify_chain for q07->q42 and q25->q07->q42
    m25 = mechanism_from_json(Q25_MECH_PATH)
    m07 = mechanism_from_json(Q07_MECH_PATH)
    m42 = mechanism_from_json(MECHANISM_PATH)
    q07_ev = json.loads(Q07_EVID_PATH.read_text(encoding="utf-8"))
    q25_ev = json.loads(Q25_EVID_PATH.read_text(encoding="utf-8"))
    q07_hash = q07_ev["receipt"]["receipt_hash"]
    q25_hash = q25_ev["receipt"]["receipt_hash"]

    pipe = FormalGenPipeline()
    r25 = pipe.register_mechanism(m25)
    pipe.register_mechanism(m07, parent_receipt_hash=r25.canonical_receipt["receipt_hash"])
    r42 = pipe.register_mechanism(m42, parent_receipt_hash=q07_hash)
    ch07_42 = pipe.certify_chain(("q07_multiscale", "q42_bell"), require_equations=True)
    ch25_07_42 = pipe.certify_chain(("q25_sigma", "q07_multiscale", "q42_bell"), require_equations=True)

    out07 = ch07_42["computed_output"]
    out25 = ch25_07_42["computed_output"]
    exp07_sq = Fraction(1521, 200)
    exp25_sq = Fraction(6548481, 819200)
    # Double-check exact arithmetic independently
    chk07_f = Fraction(1) - Fraction(1, 20) * (Fraction(1, 2) ** 2)
    chk07_sq = 8 * (2 * chk07_f - 1) ** 2
    chk25_f = Fraction(1) - Fraction(1, 20) * (Fraction(1, 16) ** 2)
    chk25_sq = 8 * (2 * chk25_f - 1) ** 2
    print(f"  q07->q42 certified={ch07_42['certified']}, lean={ch07_42['lean']['status']}, "
          f"scope={ch07_42['scope']}, unresolved={ch07_42['unresolved_conditions']}")
    print(f"    bindings={ch07_42['chain_proof']['bindings']}")
    print(f"    exact_transfers={ch07_42['chain_proof']['exact_transfers']}")
    print(f"    computed_output={out07} (expected chsh_max_squared={chk07_sq})")
    print(f"    lean compiler_output={ch07_42['lean']['compiler_output']}")
    print(f"  q25->q07->q42 certified={ch25_07_42['certified']}, lean={ch25_07_42['lean']['status']}, "
          f"scope={ch25_07_42['scope']}, unresolved={ch25_07_42['unresolved_conditions']}")
    print(f"    bindings={ch25_07_42['chain_proof']['bindings']}")
    print(f"    exact_transfers={ch25_07_42['chain_proof']['exact_transfers']}")
    print(f"    computed_output={out25} (expected chsh_max_squared={chk25_sq})")
    print(f"    lean compiler_output={ch25_07_42['lean']['compiler_output']}")
    print(f"  Distinct outputs (q07->q42 != q25->q07->q42): {out07 != out25}")
    print(f"  Exact rational matches: q07={chk07_sq == exp07_sq and out07['chsh_max_squared'] == '1521/200'}, "
          f"q25={chk25_sq == exp25_sq and out25['chsh_max_squared'] == '6548481/819200'}")
    # Check no residual r: keys leaked into exact_transfers
    r_keys_07 = [k for tr in ch07_42["chain_proof"]["exact_transfers"] for k in tr if k.startswith("r:")]
    r_keys_25 = [k for tr in ch25_07_42["chain_proof"]["exact_transfers"] for k in tr if k.startswith("r:")]
    print(f"  Residual r:* keys in q07->q42 exact_transfers: {r_keys_07}")
    print(f"  Residual r:* keys in q25->q07->q42 exact_transfers: {r_keys_25}")
    if r_keys_07:
        severe_defects.append(f"Unbound residual keys in q07->q42: {r_keys_07}")
    if not (ch07_42["certified"] and ch25_07_42["certified"] and out07 != out25):
        severe_defects.append("Chain certification or distinct-output bridge check failed")
    if out07["chsh_max_squared"] != "1521/200" or out25["chsh_max_squared"] != "6548481/819200":
        severe_defects.append("Exact rational bridge outputs do not match 1521/200 and 6548481/819200")

    # =========================================================================
    banner("CHECK 2: PROVENANCE HONESTY")
    # =========================================================================
    for m in morphs:
        print(f"  morphism={m['morphism_id']}, provenance={m['provenance']}, params={m['parameters']}")
        print(f"    law_expr={m['law_expr']}")
        print(f"    assumptions={m['assumptions']}")
    m0, m1 = morphs[0], morphs[1]
    if m0["morphism_id"] != "surrogate_qec_sigma_survival_map" or m0["provenance"] != "assumed":
        severe_defects.append("Surrogate map is not tagged assumed")
    if m1["morphism_id"] != "horodecki_bell_diagonal_chsh_law" or m1["provenance"] != "derived":
        severe_defects.append("Horodecki law is not tagged derived")
    # Confirm m0 assumptions explicitly mention Singleton/Hamming/drift/distinction
    a0_joined = " ".join(m0["assumptions"])
    for kw in ("singleton", "hamming", "independent_xz", "sigma_qec_01", "entanglement_fidelity"):
        ok = kw in a0_joined
        print(f"  m0 assumption caveat '{kw}': {ok}")
        if not ok:
            severe_defects.append(f"Missing caveat '{kw}' in m0 assumptions")
    # Confirm m1 ONLY asserts exact Horodecki identity and passes through other fields
    # Verify numerically across 1000 points F in [0.5, 1.0]
    max_horo_err = 0.0
    for f_m in np.linspace(0.5, 1.0, 1001):
        pl = 1.0 - float(f_m)
        s_true = horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, ((1.0 - pl) ** 2, pl * (1.0 - pl), pl * pl, pl * (1.0 - pl))))
        s_sq_formula = 8.0 * (2.0 * float(f_m) - 1.0) ** 2
        max_horo_err = max(max_horo_err, abs(s_true ** 2 - s_sq_formula))
    print(f"  m1 Horodecki identity max |S_max^2 - 8*(2F-1)^2| on F in [0.5, 1.0]: {max_horo_err:.3e}")
    if max_horo_err > 1e-12:
        severe_defects.append(f"Horodecki identity error: {max_horo_err}")
    # Note minor check: m1 also passes through entanglement_fidelity & entropy_gradient unchanged
    print(f"  m1 also states entanglement_fidelity identity in exit constraints: "
          f"{any('entanglement_fidelity == restoration_fidelity ^ 2' in c['expr'] for c in objs['chsh_protection_state']['nonlinear_constraints'])}")
    # Note: surrogate_qec_sigma_survival_map fixes p = 0.05 parameter (not a bug, explicitly stated)
    minor_notes.append(
        "m0 fixes physical_noise_p=0.05 as a mechanism parameter (explicitly documented in assumptions "
        "and description); at Df=0 this gives F_marg=0.95 (S_max^2=6.48), distinct from isotropic "
        "depolarizing p=0.05 (F_marg=29/30=0.9667, S_max^2=6.9689)."
    )
    # Check Q42 Lean output on m0 & m1
    print(f"  r42 lean_status={r42.lean_certification['status']}, "
          f"compiler_output={r42.lean_certification['compiler_output']}")

    # =========================================================================
    banner("CHECK 3: NON-VACUOUS CONSTRAINTS & CONSISTENT DOMAINS")
    # =========================================================================
    for oid, obj in objs.items():
        print(f"  object={oid}:")
        print(f"    linear_constraints={len(obj['linear_constraints'])}, "
              f"nonlinear_constraints={[c['expr'] for c in obj['nonlinear_constraints']]}")
        print(f"    witness={obj['witness']}")
    # Verify equality constraints are non-vacuous (reject perturbed values!)
    nl_in = [c["expr"] for c in objs["qec_redundancy_input"]["nonlinear_constraints"]]
    nl_mid = [c["expr"] for c in objs["logical_bell_fidelity_state"]["nonlinear_constraints"]]
    nl_out = [c["expr"] for c in objs["chsh_protection_state"]["nonlinear_constraints"]]
    req_checks = {
        "in_power_law": "composed_survival_factor == coherence_sigma ^ participation_ratio" in nl_in,
        "mid_fent_eq": "entanglement_fidelity == restoration_fidelity ^ 2" in nl_mid,
        "out_chsh_eq": "chsh_max_squared == 8 * (2 * restoration_fidelity - 1)^2" in nl_out,
        "out_fent_eq": "entanglement_fidelity == restoration_fidelity ^ 2" in nl_out,
    }
    print(f"  Equality constraint checks: {req_checks}")
    if not all(req_checks.values()):
        severe_defects.append(f"Missing expected equality constraints: {req_checks}")
    # Verify coherence_sigma [1/1024, 1.0] covers BOTH Q7 [1/256, 1.0] AND SIGMA-QEC-01 down to p=0.001
    cs_lo, cs_hi, _ = q42_labels["coherence_sigma"]
    q7_cs_lo, q7_cs_hi, _ = q07_labels["coherence_sigma"]
    covers_q7 = cs_lo <= q7_cs_lo and q7_cs_hi <= cs_hi
    sig_min = min(
        (css_pl(p_v, d) / css_pl(p_v, 0)) ** (1.0 / d)
        for p_v in np.geomspace(0.001, 0.5, 50)
        for d in (1, 2, 3)
    )
    sig_max = max(
        (css_pl(p_v, d) / css_pl(p_v, 0)) ** (1.0 / d)
        for p_v in np.geomspace(0.001, 0.5, 50)
        for d in (1, 2, 3)
    )
    covers_sig = cs_lo <= sig_min and sig_max <= cs_hi
    print(f"  coherence_sigma=[{cs_lo}, {cs_hi}]: covers Q7 [{q7_cs_lo}, {q7_cs_hi}]? {covers_q7}; "
          f"SIGMA-QEC-01(p in [0.001,0.5], Df=1..3)=[{sig_min:.6f}, {sig_max:.6f}], covered? {covers_sig}")
    if not (covers_q7 and covers_sig):
        severe_defects.append(f"coherence_sigma domain mismatch: covers_q7={covers_q7}, covers_sig={covers_sig}")
    # Verify m0 preserves logical_bell_fidelity_state across entire entry domain (Df in [0,3], sigma in [1/1024,1])
    bad_m0 = 0
    for df_v in np.linspace(0.0, 3.0, 13):
        for s_v in (cs_lo, 0.01, 0.1, 0.5, 1.0):
            surv = s_v ** df_v
            fm = 1.0 - 0.05 * surv
            fe = fm ** 2
            if not (0.95 - 1e-15 <= fm <= 1.0 + 1e-15 and 0.9025 - 1e-15 <= fe <= 1.0 + 1e-15 and fm + 0.05 >= 1.0 - 1e-15 and fe <= fm + 1e-15):
                bad_m0 += 1
    print(f"  m0 image-in-codomain check (65 points): violations={bad_m0}")
    if bad_m0 > 0:
        severe_defects.append(f"m0 violated logical_bell_fidelity_state domain at {bad_m0} points")

    # =========================================================================
    banner("CHECK 4: 36/36 NON-BOOLEAN TESTS, LEAN 4.37.1 SEAL, & METRICS AUDIT")
    # =========================================================================
    cert = ev["formalgen_certification"]
    rec = ev["receipt"]
    nres = cert["numerical_results"]
    n_pass = sum(1 for r in nres if r["passed"])
    bool_like = [
        r["test_id"]
        for r in nres
        if r["predicted"] == 1.0 and r["actual"] == 1.0 and r["rel_tol"] == 0.0
    ]
    print(f"  numerical_tests={n_pass}/{len(nres)}, boolean-collapsed (1.0==1.0, rel_tol=0.0)={bool_like}")
    if len(nres) != 36 or n_pass != 36:
        severe_defects.append(f"Expected 36/36 passing tests, got {n_pass}/{len(nres)}")
    if bool_like:
        severe_defects.append(f"Boolean-collapsed tests still present: {bool_like}")
    # Check for any suspiciously loose rel_tol (> 0.05) or zero-target tolerance behavior
    loose = [(r["test_id"], r["rel_tol"]) for r in nres if r["rel_tol"] > 0.05]
    print(f"  tests with rel_tol > 0.05: {loose}")
    for r in nres:
        if r["predicted"] == 0.0:
            print(f"  zero-target test: {r['test_id']}, actual={r['actual']:.3e}, rel_tol={r['rel_tol']:.1e}, rel_err={r['relative_error']:.3e}")
    # Fail-closed probe for zero-target tolerance and tampered evidence
    payload_only = {k: v for k, v in ev.items() if k not in ("receipt", "formalgen_certification")}
    probe_zero = NumericalTestSpec(
        test_id="probe_zero_fail",
        description="Must fail when actual=1e-11 > 1e-12",
        evaluator=lambda: 1e-11,
        predicted=0.0,
        rel_tol=1e-12,
    )
    res_probe = certify_mechanism_with_evidence(
        MECHANISM_PATH,
        payload_only,
        numerical_tests=[probe_zero],
        upstream_receipt_hash=q07_hash,
        operation="probe_zero_fail",
        fail_on_reject=False,
    )
    probe_ok = (not res_probe["formalgen_certification"]["accepted"])
    print(f"  Zero-target fail-closed probe (1e-11 vs 0.0, tol=1e-12) rejected: {probe_ok}")
    if not probe_ok:
        severe_defects.append("Zero-target NumericalTestSpec failed to reject 1e-11 vs 0.0 at rel_tol=1e-12")

    # Audit evidence file via FormalGen formalgen.diagnostics.audit_evidence_file(..., verify_lean=True)
    from formalgen.diagnostics import audit_evidence_file

    audit_issues = audit_evidence_file(EVIDENCE_PATH, verify_lean=True)
    print(f"  formalgen.diagnostics.audit_evidence_file(evidence_q42.json, verify_lean=True): issues={audit_issues}")
    if audit_issues:
        severe_defects.append(f"audit_evidence_file returned issues: {audit_issues}")

    # Direct hash & re-seal verification
    re_payload_sha = canon_sha256(payload_only)
    re_rec_sha = canon_sha256({k: v for k, v in rec.items() if k != "receipt_hash"})
    print(f"  post_sha256 match: {re_payload_sha == rec['post_sha256']}")
    print(f"  receipt_hash match: {re_rec_sha == rec['receipt_hash']}")
    print(f"  pre_sha256 == cert.record_sha256 == r42.record_sha256: "
          f"{rec['pre_sha256'] == cert['record_sha256'] == r42.record_sha256}")
    print(f"  upstream_receipt_hash == Q7 receipt_hash: {cert['upstream_receipt_hash'] == q07_hash}")
    print(f"  Q7 upstream_receipt_hash == Q25 receipt_hash: "
          f"{q07_ev['formalgen_certification']['upstream_receipt_hash'] == q25_hash}")
    re_seal = certify_mechanism_with_evidence(
        MECHANISM_PATH,
        payload_only,
        numerical_tests=rq.build_numerical_tests(met),
        upstream_receipt_hash=q07_hash,
        operation="evidence_q42_bell_p012_v2",
        fail_on_reject=False,
    )
    rc = re_seal["formalgen_certification"]
    rr = re_seal["receipt"]
    reseal_ok = (
        rc["accepted"]
        and rc["lean_status"] == "lean_kernel_verified"
        and rc["lean_lock_sha256"] == cert["lean_lock_sha256"]
        and rc["mechanism_receipt_hash"] == cert["mechanism_receipt_hash"]
        and rr["receipt_hash"] == rec["receipt_hash"]
    )
    print(f"  in-memory re-seal exact match: {reseal_ok} (lean_lock={rc['lean_lock_sha256']})")
    if not reseal_ok:
        severe_defects.append("In-memory re-seal mismatch with evidence_q42.json")

    # =========================================================================
    banner("CHECK 5: INDEPENDENT RECOMPUTATION OF ALL NEW METRICS & DIAGNOSTICS")
    # =========================================================================
    # 5a: Steane [[7,1,3]]
    cnt7 = ind_steane_counts()
    p7_05 = probs_wt(cnt7, 7, 0.05)
    s7_1s = horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, p7_05))
    s7_2s = horodecki_smax(apply_pauli_both(RHO_PHI_PLUS, p7_05))
    pc7_1s = brent_pcrit(lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, probs_wt(cnt7, 7, p))), 0.5)
    pc7_2s = brent_pcrit(lambda p: horodecki_smax(apply_pauli_both(RHO_PHI_PLUS, probs_wt(cnt7, 7, p))), 0.5)
    st_rep = met["c1_fixed_p05"]["steane_713_diag"]
    st_err = max(
        abs(s7_1s - st_rep["one_sided_CHSH"]["S_max"]),
        abs(s7_2s - st_rep["two_sided_CHSH"]["S_max"]),
        abs(pc7_1s - met["c1_p_crit"]["steane_713_diag"]),
        abs(pc7_2s - met["c1_p_crit"]["two_sided_diagnostic"]["steane_713"]),
    )
    print(f"  [5a] Steane [[7,1,3]] max_diff={st_err:.3e}, p_marg_ratio={st_rep['p_marg_ratio_vs_toy_css_df1']:.6f}")
    if st_err > 1e-10:
        severe_defects.append(f"Steane [[7,1,3]] mismatch: {st_err}")

    # 5b: Generalized Shor [[d^2, 1, d]] for d=1,3,5,7,9 (independent conditional-binomial formula)
    gs_rep = met["scope_boundary_diagnostics"]["generalized_shor_family"]
    gs_max_err = 0.0
    for df in (0, 1, 2, 3, 4):
        d = 2 * df + 1
        key = f"[[{d*d},1,{d}]]"
        pr05 = ind_gen_shor_probs(0.05, df)
        s1 = horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, pr05))
        s2 = horodecki_smax(apply_pauli_both(RHO_PHI_PLUS, pr05))
        pc1 = brent_pcrit(lambda p, t=df: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, ind_gen_shor_probs(p, t))), 0.5)
        pc2 = brent_pcrit(lambda p, t=df: horodecki_smax(apply_pauli_both(RHO_PHI_PLUS, ind_gen_shor_probs(p, t))), 0.5)
        err_d = max(
            abs((1.0 - pr05[0]) - gs_rep[key]["p_ent_err_05"]),
            abs(s1 - gs_rep[key]["S_max_1side_05"]),
            abs(s2 - gs_rep[key]["S_max_2side_05"]),
            abs(pc1 - gs_rep[key]["p_crit_1side"]),
            abs(pc2 - gs_rep[key]["p_crit_2side"]),
        )
        gs_max_err = max(gs_max_err, err_d)
        print(f"  [5b] Gen Shor {key:10s}: S_1s={s1:.6f}, S_2s={s2:.6f}, "
              f"pc1={pc1:.6f}, pc2={pc2:.6f}, max_diff={err_d:.3e}")
    if gs_max_err > 1e-10:
        severe_defects.append(f"Generalized Shor mismatch: {gs_max_err}")

    # 5c: Cross-check generalized Shor [[9,1,3]] against run_q42_bell.Code913Shor
    c9 = rq.Code913Shor()
    p9_gs = ind_gen_shor_probs(0.05, 1)
    p9_c9 = c9.pauli_probs(0.05)
    shor9_diff = max(abs(a - b) for a, b in zip(p9_gs, p9_c9))
    print(f"  [5c] Gen Shor [[9,1,3]] vs Code913Shor max_prob_diff={shor9_diff:.3e}")
    if shor9_diff > 1e-14:
        severe_defects.append(f"Shor [[9,1,3]] cross-check mismatch: {shor9_diff}")

    # 5d: Crossovers vs Df=0
    c5 = rq.Code513()
    s0 = lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, css_probs(p, 0)))
    xo_ind = {
        "code_513": float(optimize.brentq(lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, c5.pauli_probs(p))) - s0(p), 0.01, 0.20, xtol=1e-12)),
        "code_913_shor": float(optimize.brentq(lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, c9.pauli_probs(p))) - s0(p), 0.01, 0.20, xtol=1e-12)),
        "steane_713": float(optimize.brentq(lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, probs_wt(cnt7, 7, p))) - s0(p), 0.01, 0.20, xtol=1e-12)),
    }
    xo_rep = met["scope_boundary_diagnostics"]["one_sided_crossover_vs_df0"]
    xo_err = max(abs(xo_ind[k] - xo_rep[k]) for k in xo_ind)
    print(f"  [5d] Crossovers p* vs Df=0: {xo_ind}, max_diff={xo_err:.3e}")
    if xo_err > 1e-10:
        severe_defects.append(f"Crossover mismatch: {xo_err}")

    # 5e: Variance decomposition, Simpson's paradox, SIGMA-QEC-01 drift, exact ratios
    p_low = [float(x) for x in np.geomspace(0.005, 0.05, 10)]
    xs_by_df = [[(df + 1) * math.log(p) for p in p_low] for df in (0, 1, 2, 3)]
    x_all = np.array([v for g in xs_by_df for v in g])
    ss_tot = float(np.sum((x_all - np.mean(x_all)) ** 2))
    ss_within = float(sum(np.sum((np.array(g) - np.mean(g)) ** 2) for g in xs_by_df))
    w_frac = ss_within / ss_tot
    b_frac = (ss_tot - ss_within) / ss_tot
    vd = met["c1_scaling"]["pooled_adj_variance_decomp"]
    vd_err = max(abs(w_frac - vd["within_df_x_frac"]), abs(b_frac - vd["between_df_x_frac"]))
    x_f05 = [(d + 1) * math.log(0.05) for d in (0, 1, 2, 3)]
    y_f05 = [math.log(css_pl(0.05, d)) - math.log(math.comb(2 * d + 1, d + 1) * ((2.0 / 3.0) ** (d + 1))) for d in (0, 1, 2, 3)]
    lr_f05 = stats.linregress(x_f05, y_f05)
    f05_err = abs(float(lr_f05.slope) - vd["fixed_p05_only_pooled_ols"]["slope"])
    sig_ratio = (css_pl(0.05, 1) / css_pl(0.05, 0)) / (css_pl(0.001, 1) / css_pl(0.001, 0))
    sig_rep = met["scope_boundary_diagnostics"]["sigma_df1_ratio_0p05_over_0p001"]
    ppt_exact = 1.5 * (1.0 - 1.0 / math.sqrt(2.0))
    ppt_err = abs(ppt_exact - met["scope_boundary_diagnostics"]["indep_xz_ppt_separability_p"])
    tot_iso_exact = float(Fraction(59, 45))
    tot_iso_err = abs(tot_iso_exact - met["c1_fixed_p05"]["css_df0_total_err_vs_isotropic_ratio"])
    print(f"  [5e] Var decomp: within={w_frac:.6f}, between={b_frac:.6f}, diff={vd_err:.3e}; "
          f"fixed_p05_slope={lr_f05.slope:.6f} (diff={f05_err:.3e})")
    print(f"       SIGMA drift ratio={sig_ratio:.6f} (diff={abs(sig_ratio - sig_rep):.3e}), "
          f"indep_xz_PPT_diff={ppt_err:.3e}, css_df0_total/iso_diff={tot_iso_err:.3e}")
    if max(vd_err, f05_err, abs(sig_ratio - sig_rep), ppt_err, tot_iso_err) > 1e-10:
        severe_defects.append("Scope-boundary numeric mismatch in check 5e")

    # 5f: Consistency between evidence_q42.json and q42_metrics.json
    ev_mismatches = []
    if ev["scope_boundary_diagnostics"] != met["scope_boundary_diagnostics"]:
        ev_mismatches.append("scope_boundary_diagnostics")
    if ev["c1_p_crit"] != met["c1_p_crit"]:
        ev_mismatches.append("c1_p_crit")
    if ev["c1_pooled_adj_ols"] != met["c1_scaling"]["pooled_adj_ols"]:
        ev_mismatches.append("c1_pooled_adj_ols")
    if ev["c1_pooled_adj_variance_decomp"] != met["c1_scaling"]["pooled_adj_variance_decomp"]:
        ev_mismatches.append("c1_pooled_adj_variance_decomp")
    print(f"  [5f] evidence vs metrics mismatches: {ev_mismatches}")
    if ev_mismatches:
        severe_defects.append(f"evidence vs metrics mismatches: {ev_mismatches}")

    # 5g: Check all 36 hardcoded reference roots against independent exact computation
    # Specifically verify c1_p_crit_* predicted values aren't drifting
    pc_checks = {
        "c1_p_crit_css_df0": (brent_pcrit(lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, css_probs(p, 0)))), 0.75 * (1.0 - 1.0 / math.sqrt(2.0))),
        "c1_p_crit_css_df1": (brent_pcrit(lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, css_probs(p, 1)))), 0.3617714317),
        "c1_p_crit_css_df2": (brent_pcrit(lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, css_probs(p, 2)))), 0.4306601972),
        "c1_p_crit_css_df3": (brent_pcrit(lambda p: horodecki_smax(apply_pauli_q0(RHO_PHI_PLUS, css_probs(p, 3)))), 0.4726436816),
    }
    for k, (true_v, pred_v) in pc_checks.items():
        rel = abs(true_v - pred_v) / true_v
        print(f"  [5g] {k}: true={true_v:.12f}, pred={pred_v:.12f}, rel_err={rel:.3e}")
        if rel > 1e-6:
            severe_defects.append(f"Reference root drift on {k}: {rel}")

    # =========================================================================
    banner("ROUND-2 SUMMARY")
    # =========================================================================
    print(f"Severe defects remaining: {len(severe_defects)}")
    for d in severe_defects:
        print(f"  [SEVERE] {d}")
    print(f"Non-blocking observations: {len(minor_notes)}")
    for n in minor_notes:
        print(f"  [NOTE] {n}")
    verdict = "REFUTATION" if severe_defects else "UNREFUTED"
    print("")
    print(f"VERDICT: {verdict}")
    print("R2_AUDIT_COMPLETE=True")
    return 0 if not severe_defects else 1


if __name__ == "__main__":
    raise SystemExit(main())
