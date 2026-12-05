#!/usr/bin/env python3
"""
Standalone Verification & Hygiene Audit for Stage N12-B:
  Door B Master-Key Closure (Lean 4.35.0) & *-Algebra / Structured Matrix-Operator Probe.

Checks:
  1. Required deliverables present inside n12_door_b_star_algebra/.
  2. Strict 100% pure ASCII audit across all non-.lean text/code/data files.
  3. Zero-Mathlib Lean 4.35.0 hygiene audit (zero sorry/admit/axiom/native_decide/unsafe).
  4. AxiomAudit output verification (all 23 non-vacuous theorems, standard axioms only).
  5. Sequential leaf-only leanchecker receipt verification (all 10 modules, exit 0, RSS < 6 GiB).
  6. evidence_n12_star_doorb.json consistency verification.
  7. Independent live exact-Q algebraic re-verification of:
     - PosCtrl1 (NC finite differences t=4 -> X^3 at m=5, 6)
     - PosCtrl2 (m=1 commutative t=4 -> X^5 exact Q polynomial identity)
     - Theorem A exact 4-step catalytic multiplicative-access compilation over M_5(Q)
     - Theorem B cyclic shift trace non-vacuity tr((eps * P_5)^5) = 5 * eps^5
     - Theorem C symmetric block-diagonal cut S_sym(c) closure under {+, *, R^T, diag, Hadamard}
     - Tier 2 conj-only 5-register exact-Q program on Jordan J_6 (1-diag PASS vs dense FAIL)
     - Tier 3 const-S + diag exact-Q program on arbitrary dense M_5(Q) (X^4, restored identically)

Strictly pure ASCII. Exits 0 iff FAIL == 0.
"""

import glob
import json
import os
import random
import re
import sys
from fractions import Fraction


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PASS_COUNT = 0
FAIL_COUNT = 0


def check(cond, msg):
    global PASS_COUNT, FAIL_COUNT
    if cond:
        PASS_COUNT += 1
        print(f"  [PASS] {msg}")
    else:
        FAIL_COUNT += 1
        print(f"  [FAIL] {msg}")


def strip_lean_comments(src):
    """Remove /- ... -/ block comments (nested) and -- ... line comments from Lean source."""
    out = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        if depth > 0:
            if src[i:i + 2] == "/-":
                depth += 1
                i += 2
            elif src[i:i + 2] == "-/":
                depth -= 1
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        elif in_str:
            out.append(src[i])
            if src[i] == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
            else:
                if src[i] == '"':
                    in_str = False
                i += 1
        else:
            if src[i:i + 2] == "/-":
                depth += 1
                i += 2
            elif src[i:i + 2] == "--":
                while i < n and src[i] != "\n":
                    i += 1
            elif src[i] == '"':
                in_str = True
                out.append(src[i])
                i += 1
            else:
                out.append(src[i])
                i += 1
    return "".join(out)


def mat_mul_Q(A, B):
    m = len(A)
    return [[sum(A[i][r] * B[r][j] for r in range(m)) for j in range(m)] for i in range(m)]


def mat_add_Q(A, B, c=Fraction(1)):
    m = len(A)
    return [[A[i][j] + c * B[i][j] for j in range(m)] for i in range(m)]


def mat_conj_Q(A, s):
    m = len(A)
    return [[A[(i + s) % m][(j + s) % m] for j in range(m)] for i in range(m)]


def mat_T_Q(A):
    m = len(A)
    return [[A[j][i] for j in range(m)] for i in range(m)]


def mat_diag_Q(A):
    m = len(A)
    return [[A[i][j] if i == j else Fraction(0) for j in range(m)] for i in range(m)]


def mat_had_Q(A, B):
    m = len(A)
    return [[A[i][j] * B[i][j] for j in range(m)] for i in range(m)]


def mat_zero_Q(m):
    return [[Fraction(0) for _ in range(m)] for _ in range(m)]


def mat_pow_Q(A, k):
    m = len(A)
    res = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
    for _ in range(k):
        res = mat_mul_Q(res, A)
    return res


def section1_files_and_ascii():
    print("\n=== 1. REQUIRED FILES & PURE-ASCII AUDIT ===")
    required = [
        "FINDINGS_N12_STAR_DOORB.md",
        "evidence_n12_star_doorb.json",
        "verify_n12_star_doorb.py",
        ".gitignore",
        "lean_proofs/lean-toolchain",
        "lean_proofs/lakefile.toml",
        "lean_proofs/CatalyticN12.lean",
        "lean_proofs/AxiomAudit.lean",
        "lean_proofs/axiom_audit_output.txt",
        "lean_proofs/leanchecker_receipt.txt",
        "lean_proofs/CatalyticN12/Ring.lean",
        "lean_proofs/CatalyticN12/Mat.lean",
        "lean_proofs/CatalyticN12/NCProgram.lean",
        "lean_proofs/CatalyticN12/Barrier.lean",
        "lean_proofs/CatalyticN12/FiniteDiff.lean",
        "lean_proofs/CatalyticN12/TruncPoly.lean",
        "lean_proofs/CatalyticN12/MulBarrier.lean",
        "lean_proofs/CatalyticN12/TraceBarrier.lean",
        "lean_proofs/CatalyticN12/StarBarrier.lean",
    ]
    missing = [p for p in required if not os.path.isfile(os.path.join(BASE_DIR, p))]
    check(len(missing) == 0, f"All {len(required)} required deliverables exist (missing={missing})")

    ascii_exts = {".md", ".py", ".json", ".txt", ".c", ".h", ".toml"}
    bad_ascii = []
    scanned = 0
    for root, dirs, files in os.walk(BASE_DIR):
        dirs[:] = [d for d in dirs if d not in (".lake", "__pycache__", ".git")]
        for fn in sorted(files):
            _, ext = os.path.splitext(fn)
            if ext.lower() in ascii_exts or fn in (".gitignore", "lean-toolchain"):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, BASE_DIR)
                raw = open(full, "rb").read()
                scanned += 1
                non_ascii = [(idx, b) for idx, b in enumerate(raw) if b > 127]
                if non_ascii:
                    bad_ascii.append((rel, len(non_ascii), non_ascii[:3]))
    check(len(bad_ascii) == 0, f"Strict pure-ASCII check across {scanned} non-.lean files (violations={bad_ascii})")


def section2_lean_hygiene():
    print("\n=== 2. ZERO-MATHLIB LEAN 4.35.0 HYGIENE AUDIT ===")
    tc = open(os.path.join(BASE_DIR, "lean_proofs/lean-toolchain"), "r", encoding="ascii").read().strip()
    check(tc == "leanprover/lean4:v4.35.0", f"lean-toolchain pinned to v4.35.0 (got {tc!r})")

    lf = open(os.path.join(BASE_DIR, "lean_proofs/lakefile.toml"), "r", encoding="ascii").read()
    check("mathlib" not in lf.lower(), "lakefile.toml has ZERO Mathlib dependency")
    check("autoImplicit = false" in lf, "lakefile.toml enforces autoImplicit = false")

    lean_paths = sorted(glob.glob(os.path.join(BASE_DIR, "lean_proofs/**/*.lean"), recursive=True))
    lean_paths = [p for p in lean_paths if "/.lake/" not in p.replace("\\", "/")]
    check(len(lean_paths) == 11, f"Found all 11 Lean source files (got {len(lean_paths)})")

    forbidden_patterns = [
        ("sorry", re.compile(r"\bsorry\b")),
        ("admit", re.compile(r"\badmit\b")),
        ("native_decide", re.compile(r"\bnative_decide\b")),
        ("implemented_by", re.compile(r"\bimplemented_by\b")),
        ("unsafe", re.compile(r"\bunsafe\b")),
        ("axiom_decl", re.compile(r"^\s*axiom\s+", re.MULTILINE)),
    ]
    violations = []
    for p in lean_paths:
        rel = os.path.relpath(p, BASE_DIR)
        code = strip_lean_comments(open(p, "r", encoding="utf-8").read())
        for name, pat in forbidden_patterns:
            if pat.search(code):
                violations.append((rel, name))
        if "import Mathlib" in code:
            violations.append((rel, "import_Mathlib"))
    check(len(violations) == 0, f"Zero sorry/admit/axiom/native_decide/unsafe/Mathlib in all Lean code (violations={violations})")

    # Verify class NRing and class KAlg definitions in Ring.lean do NOT assume mul_comm
    ring_code = strip_lean_comments(
        open(os.path.join(BASE_DIR, "lean_proofs/CatalyticN12/Ring.lean"), "r", encoding="utf-8").read()
    )
    m_nring = re.search(r"class NRing\b.*?(?=\n\s*\n|\nclass |\nnamespace )", ring_code, re.DOTALL)
    m_kalg = re.search(r"class KAlg\b.*?(?=\n\s*\n|\nclass |\nnamespace )", ring_code, re.DOTALL)
    check(m_nring is not None and m_kalg is not None
          and ("mul_comm" not in m_nring.group(0))
          and ("mul_comm" not in m_kalg.group(0)),
          "NRing and KAlg class definitions in Ring.lean have NO mul_comm assumption (genuinely non-commutative)")


def section3_axiom_and_leanchecker():
    print("\n=== 3. AXIOM AUDIT & SEQUENTIAL LEAF-ONLY LEANCHECKER AUDIT ===")
    ax_path = os.path.join(BASE_DIR, "lean_proofs/axiom_audit_output.txt")
    txt = open(ax_path, "r", encoding="ascii").read()
    entries = []
    cur = None
    for line in txt.splitlines():
        if line.startswith("'"):
            if cur is not None:
                entries.append(cur)
            cur = line
        elif cur is not None and line.startswith(" "):
            cur += " " + line.strip()
    if cur is not None:
        entries.append(cur)

    allowed = {"propext", "Classical.choice", "Quot.sound"}
    thms = {}
    bad_ax = []
    for ent in entries:
        m = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", ent)
        if not m:
            bad_ax.append(("parse_err", ent))
            continue
        name = m.group(1)
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        thms[name] = axs
        if not set(axs).issubset(allowed):
            bad_ax.append((name, axs))

    must_have = [
        "CatalyticN12.Barrier.passive_nc_barrier_universal",
        "CatalyticN12.Barrier.nonpassive_nc_pure_power_barrier_universal",
        "CatalyticN12.MulBarrier.mulAccess_passive_barrier_universal",
        "CatalyticN12.MulBarrier.mulAccess_passive_barrier_2t",
        "CatalyticN12.MulBarrier.mulAccess_passive_regMulOutput_barrier",
        "CatalyticN12.MulBarrier.mulAccess_nonpassive_pure_power_barrier_universal",
        "CatalyticN12.MulBarrier.mulAccess_nonpassive_pure_power_barrier_2t",
        "CatalyticN12.MulBarrier.mulAccess_t1_achieves_x1",
        "CatalyticN12.MulBarrier.mulAccess_t1_cannot_reach_x2",
        "CatalyticN12.MulBarrier.mulAccess_t2_cannot_reach_x4",
        "CatalyticN12.TraceBarrier.trace_passive_barrier",
        "CatalyticN12.TraceBarrier.trace_passive_barrier_universal",
        "CatalyticN12.TraceBarrier.nonvac_circShift_trace_nonzero",
        "CatalyticN12.TraceBarrier.traceFdProg_accessCount",
        "CatalyticN12.TraceBarrier.traceFdProg_correct_mat",
        "CatalyticN12.TraceBarrier.nonvac_trace_t4_no_trX4",
        "CatalyticN12.StarBarrier.star_passive_barrier",
        "CatalyticN12.StarBarrier.star_passive_barrier_universal",
        "CatalyticN12.StarBarrier.star_nonpassive_pure_power_barrier",
        "CatalyticN12.StarBarrier.star_nonpassive_pure_power_barrier_universal",
        "CatalyticN12.StarBarrier.nonvac_star_ops_nontrivial",
        "CatalyticN12.StarBarrier.nonvac_star_passive_t4_no_x4",
        "CatalyticN12.StarBarrier.nonvac_star_nonpassive_t4_no_x4",
    ]
    missing_thms = [t for t in must_have if t not in thms]
    check(len(missing_thms) == 0 and len(thms) == 23,
          f"AxiomAudit covers all 23 non-vacuous theorems (count={len(thms)}, missing={missing_thms})")
    check("CatalyticN12.MulBarrier.mulAccess_passive_mulOutput_external_barrier" not in thms,
          "Vacuous mulAccess_passive_mulOutput_external_barrier removed from AxiomAudit")
    check(len(bad_ax) == 0,
          f"All 23 theorems depend ONLY on subsets of {{propext, Classical.choice, Quot.sound}} (bad={bad_ax})")

    lc_path = os.path.join(BASE_DIR, "lean_proofs/leanchecker_receipt.txt")
    lc_txt = open(lc_path, "r", encoding="ascii").read()
    expected_mods = [
        "CatalyticN12.Ring",
        "CatalyticN12.Mat",
        "CatalyticN12.NCProgram",
        "CatalyticN12.Barrier",
        "CatalyticN12.FiniteDiff",
        "CatalyticN12.TruncPoly",
        "CatalyticN12.MulBarrier",
        "CatalyticN12.TraceBarrier",
        "CatalyticN12.StarBarrier",
        "AxiomAudit",
    ]
    found_mods = {}
    cur_m = None
    for line in lc_txt.splitlines():
        m1 = re.match(r"^--- Module: ([^\s]+) ---$", line)
        if m1:
            cur_m = m1.group(1)
            continue
        m2 = re.match(r"^exit_code=(\d+) max_rss_kb=(\d+) elapsed=([^\s]+)$", line)
        if m2 and cur_m is not None:
            found_mods[cur_m] = (int(m2.group(1)), int(m2.group(2)))
            cur_m = None

    check(list(found_mods.keys()) == expected_mods,
          f"leanchecker receipt checked all 10 leaf submodules sequentially (got {len(found_mods)})")
    check("CatalyticN12" not in found_mods,
          "leanchecker receipt confirms NO bare top-level package prefix CatalyticN12")
    all_ok = all(ec == 0 for ec, _ in found_mods.values())
    peak_kb = max(rss for _, rss in found_mods.values())
    check(all_ok and peak_kb < 6 * 1024 * 1024,
          f"All 10 leaf submodules exit_code=0 with peak RSS={peak_kb} KB ({peak_kb / (1024*1024):.3f} GiB < 6 GiB)")


def section4_evidence_json():
    print("\n=== 4. EVIDENCE JSON CONSISTENCY CHECK ===")
    ev_path = os.path.join(BASE_DIR, "evidence_n12_star_doorb.json")
    ev = json.load(open(ev_path, "r", encoding="ascii"))

    check(ev["stage"] == "N12-B", "Evidence stage is N12-B")
    check(ev["lean_verification"]["theorems_audited_count"] == 23
          and ev["lean_verification"]["leanchecker_all_passed"],
          "Evidence Lean metadata matches 23 non-vacuous theorems and 100% leaf leanchecker pass")

    ctrls = ev["part2_mandatory_controls"]
    check(ctrls["hard_gate_passed"] is True, "Mandatory controls hard gate = PASS")
    c2 = ctrls["controls_from_part2"]
    check(c2["pos1_fd_x3_t4_m5"]["feasible"] and c2["pos1_fd_x3_t4_m6"]["feasible"],
          "PosCtrl1 (X^3 at t=4, m=5,6) PASS in evidence JSON")
    check(c2["pos2_m1_star_x5_t4"]["feasible"] and c2["pos2_m1_star_x5_t4"]["fresh_verified"],
          "PosCtrl2 (m=1 *-algebra X^5 at t=4) PASS in evidence JSON")
    check(ctrls["pos3_calibrated_polarized_X4_m1_free"]["feasible"]
          and ctrls["pos3_calibrated_polarized_X4_m1_star"]["feasible"],
          "PosCtrl3 (m=1 calibrated polarized X^4 at t=4) PASS in evidence JSON")
    check(c2["neg1_t2_x1_m5"]["feasible"] and (not c2["neg1_t2_x2_m5"]["feasible"])
          and c2["neg1_t2_x1_m6"]["feasible"] and (not c2["neg1_t2_x2_m6"]["feasible"]),
          "NegCtrl1 (t=2 capped at X^1, m=5,6) PASS in evidence JSON")
    check((not c2["neg2_free_x4_t4_m5"]["feasible"]) and (not c2["neg2_free_x4_t4_m6"]["feasible"]),
          "NegCtrl2 (free NC X^4 infeasible at t=4, m=5,6) PASS in evidence JSON")

    # Verify zero hits for *-algebra/diag/had and general-matrix conj
    p = ev["part2_probes"]
    for k, v in p["graded_weight2_X4_equispaced"].items():
        assert not v["feasible"], f"Unexpected hit in {k}"
    for k, v in p["graded_weight2_X5_homogeneous"].items():
        assert not v["feasible"], f"Unexpected hit in {k}"
    check(True, "All *-algebra/diag/had/free X^4 & X^5 probes at m=5,6 report feasible=False")

    cal = p["calibrated_polarized_X4_m5_m6"]
    check(cal["m5_conj_wshift_s0m1"]["feasible"] and cal["m5_conj_wshift_s0m1"]["fresh_verified"],
          "Calibrated conj-only hits X^4 on 1-diagonal wshift (m=5)")
    check((not cal["m5_conj_two_offdiag_s0m1"]["feasible"])
          and (not cal["m5_conj_general_s0m1"]["feasible"])
          and (not cal["m6_conj_general_s0m1"]["feasible"])
          and (not cal["m5_star_general"]["feasible"])
          and (not cal["m6_star_general"]["feasible"])
          and (not cal["m5_had_general"]["feasible"])
          and (not cal["m6_had_general"]["feasible"]),
          "Calibrated polarized X^4 returns feasible=False for two_offdiag & general M_5, M_6 (star, had, conj)")

    const_s = p["const_S_plus_diag_exact_Q_general_dense"]["exact_Q_checks"]
    check(len(const_s) == 6 and all(c["exact_Q_verified"] and c["restored_identically"] for c in const_s),
          f"const-S + diag exact-Q checks all PASS (count={len(const_s)}: X^4 m=5..8, X^5 m=5..6)")

    conj_q = p["conj_only_exact_Q_wshift_and_jordan"]
    pos_q = [c for c in conj_q if c["init_kind"] == "single_diagonal"]
    neg_q = [c for c in conj_q if c["init_kind"] == "arbitrary_dense"]
    check(len(pos_q) == 11 and all(c["restored_identically"] and c["output_matches_X_deg"] for c in pos_q),
          f"conj-only 5-reg exact-Q passes all 11 single-diagonal wshift/Jordan checks (m=5..10)")
    check(len(neg_q) == 1 and neg_q[0]["restored_identically"] and (not neg_q[0]["output_matches_X_deg"]),
          "conj-only 5-reg exact-Q negative control confirms dense init breaks output (restored=True, match=False)")


def section5_independent_live_exact_Q():
    print("\n=== 5. INDEPENDENT LIVE EXACT-Q ALGEBRAIC RE-VERIFICATION ===")
    rng = random.Random(20261205)

    # 5a. PosCtrl1: NC finite differences t=4 -> X^3 over M_5(Q) and M_6(Q)
    # 6 * X^3 = sum_{k=0}^3 (-1)^{3-k} C(3,k) (U + k*X)^3  with c = (-1, 3, -3, 1)/6
    for m in (5, 6):
        U0 = [[Fraction(rng.randint(-3, 3)) for _ in range(m)] for _ in range(m)]
        X = [[Fraction(rng.randint(-3, 3)) for _ in range(m)] for _ in range(m)]
        U = [list(r) for r in U0]
        O = mat_zero_Q(m)
        coeffs = [Fraction(-1, 6), Fraction(3, 6), Fraction(-3, 6), Fraction(1, 6)]
        deltas = [Fraction(1), Fraction(1), Fraction(1), Fraction(-3)]
        for k in range(4):
            O = mat_add_Q(O, mat_pow_Q(U, 3), coeffs[k])
            U = mat_add_Q(U, X, deltas[k])
        check(U == U0 and O == mat_pow_Q(X, 3),
              f"Live exact-Q PosCtrl1: NC finite differences t=4 -> X^3 on random M_{m}(Q)")

    # 5b. PosCtrl2: m=1 exact Q sol5 identity for X^5 at t=4 on b=[0,1,2,4], c=[3,-8,6,-1]
    sol5 = [
        (0, 0, Fraction(83, 128)), (0, 1, Fraction(35, 64)), (0, 2, Fraction(15, 128)),
        (1, 0, Fraction(-23, 3)),  (1, 1, Fraction(5, 2)),   (1, 2, Fraction(-5, 16)),
        (2, 0, Fraction(11, 4)),   (2, 1, Fraction(5, 4)),   (2, 2, Fraction(15, 64)),
        (3, 0, Fraction(1, 96)),                             (3, 2, Fraction(-5, 128)),
    ]
    b_path = [Fraction(0), Fraction(1), Fraction(2), Fraction(4)]
    c_fd = [Fraction(3), Fraction(-8), Fraction(6), Fraction(-1)]
    ok_m1 = True
    for _ in range(10):
        u0 = Fraction(rng.randint(-5, 5))
        v0 = Fraction(rng.randint(-5, 5))
        x = Fraction(rng.randint(-5, 5))
        v = v0
        out_val = Fraction(0)
        for k in range(4):
            uk = u0 + b_path[k] * x
            for kk, j, cf in sol5:
                if kk == k:
                    out_val += cf * (v ** j) * (uk ** (5 - 2 * j))
            v = v + c_fd[k] * (uk ** 2)
        if v != v0 or out_val != x ** 5:
            ok_m1 = False
    check(ok_m1, "Live exact-Q PosCtrl2: m=1 t=4 clean program computes X^5 identically on 10 random tuples")

    # 5c. Theorem A exact catalytic 4-instruction compilation over M_5(Q) with arbitrary T0
    m = 5
    R = [[Fraction(rng.randint(-2, 2)) for _ in range(m)] for _ in range(m)]
    P1 = [[Fraction(rng.randint(-2, 2)) for _ in range(m)] for _ in range(m)]
    Q1 = [[Fraction(rng.randint(-2, 2)) for _ in range(m)] for _ in range(m)]
    P2 = [[Fraction(rng.randint(-2, 2)) for _ in range(m)] for _ in range(m)]
    Q2 = [[Fraction(rng.randint(-2, 2)) for _ in range(m)] for _ in range(m)]
    X = [[Fraction(rng.randint(-2, 2)) for _ in range(m)] for _ in range(m)]
    T0 = [[Fraction(rng.randint(-5, 5)) for _ in range(m)] for _ in range(m)]

    def B(Z):
        return mat_add_Q(mat_mul_Q(mat_mul_Q(P1, Z), Q1), mat_mul_Q(mat_mul_Q(P2, Z), Q2))

    # Direct multiplicative access: R' = R + B(X)
    R_direct = mat_add_Q(R, B(X))
    # Compiled 4-step catalytic sequence with arbitrary T0 (2 additive accesses to X):
    R_c = [list(r) for r in R]
    T_c = [list(r) for r in T0]
    R_c = mat_add_Q(R_c, B(T_c), Fraction(-1))
    T_c = mat_add_Q(T_c, X, Fraction(1))
    R_c = mat_add_Q(R_c, B(T_c), Fraction(1))
    T_c = mat_add_Q(T_c, X, Fraction(-1))
    check(R_c == R_direct and T_c == T0,
          "Live exact-Q Theorem A: 4-step catalytic compilation exact for arbitrary T0 over M_5(Q)")

    # 5d. Theorem B cyclic shift trace non-vacuity: tr(P_5^5) = 5
    P5 = [[Fraction(1 if j == (i + 1) % 5 else 0) for j in range(5)] for i in range(5)]
    P5_5 = mat_pow_Q(P5, 5)
    tr_val = sum(P5_5[i][i] for i in range(5))
    check(tr_val == Fraction(5), f"Live exact-Q Theorem B: tr(P_5^5) = {tr_val} (nonzero over Q)")

    # 5e. Theorem C symmetric block-diagonal cut S_sym(cut) closure under {+, *, R^T, diag, Hadamard}
    # and non-closure under conj(S R S^{-1})!
    cut = 2
    def in_sym_cut(A):
        for i in range(5):
            for j in range(5):
                if (i <= cut < j) or (j <= cut < i):
                    if A[i][j] != 0:
                        return False
        return True

    def rand_in_sym_cut():
        A = mat_zero_Q(5)
        for i in range(5):
            for j in range(5):
                if not ((i <= cut < j) or (j <= cut < i)):
                    A[i][j] = Fraction(rng.randint(-3, 3))
        return A

    A1, A2 = rand_in_sym_cut(), rand_in_sym_cut()
    closed = (
        in_sym_cut(mat_add_Q(A1, A2))
        and in_sym_cut(mat_mul_Q(A1, A2))
        and in_sym_cut(mat_T_Q(A1))
        and in_sym_cut(mat_diag_Q(A1))
        and in_sym_cut(mat_had_Q(A1, A2))
    )
    # Check conj breaks S_sym(cut) on a block-0 matrix with entry (2, 2) or (0, 2)
    E02 = mat_zero_Q(5)
    E02[0][2] = Fraction(1)  # in S_sym(2) since 0 <= 2 and 2 <= 2
    # S E02 S^{-1} puts entry at (4, 1) -> 1 <= 2 < 4 (crosses cut!)
    breaks_conj = in_sym_cut(E02) and (not in_sym_cut(mat_conj_Q(E02, 1)))
    check(closed and breaks_conj,
          "Live exact-Q Theorem C: S_sym(2) closed under {+, *, R^T, diag, Hadamard}, broken by S R S^{-1}")

    # 5f. Live exact-Q spot check of Tier 2 (conj-only on J_6) & Tier 3 (const-S + diag dense M_5)
    from phase3_calibrated_conj_and_evidence import run_exact_Q_conj_only_wshift, run_exact_Q_const_S_dense
    c_j6_1d = run_exact_Q_conj_only_wshift(6, 5, use_jordan=True, dense_init=False, seed=314)
    c_j6_dn = run_exact_Q_conj_only_wshift(6, 5, use_jordan=True, dense_init=True, seed=314)
    check(c_j6_1d["restored_identically"] and c_j6_1d["output_matches_X_deg"],
          "Live exact-Q Tier 2: conj-only 5-reg hits X^5 on Jordan J_6 with 1-diag catalytic init")
    check(c_j6_dn["restored_identically"] and (not c_j6_dn["output_matches_X_deg"]),
          "Live exact-Q Tier 2: conj-only 5-reg FAILS on Jordan J_6 when catalytic init is arbitrary dense")

    cs_m5 = run_exact_Q_const_S_dense(5, 4, seed_val=555)
    check(cs_m5["exact_Q_verified"] and cs_m5["restored_identically"],
          "Live exact-Q Tier 3: const-S + diag hits X^4 at t=4 on arbitrary dense M_5(Q) (restored=True)")


def main():
    print("=" * 78)
    print("STAGE N12-B STANDALONE VERIFICATION & HYGIENE AUDIT")
    print("=" * 78)
    section1_files_and_ascii()
    section2_lean_hygiene()
    section3_axiom_and_leanchecker()
    section4_evidence_json()
    section5_independent_live_exact_Q()
    print("\n" + "=" * 78)
    print(f"SUMMARY: PASS = {PASS_COUNT}, FAIL = {FAIL_COUNT}")
    print("=" * 78)
    sys.exit(0 if FAIL_COUNT == 0 else 1)


if __name__ == "__main__":
    main()
