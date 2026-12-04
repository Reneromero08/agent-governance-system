#!/usr/bin/env python3
"""
Emit all Stage N10 Track T1 Lean 4.35.0 proof modules directly from verified `witnesses_t1.json`
(zero manual transcription, zero Mathlib, zero `sorry`, zero `native_decide`).

Generates ALL FOUR certified records:
  - lean_proofs/CatalyticT1/FourRegM4SL2.lean    (prog4reg_m4_sl2_t6_x11, D = 2^19 * 3^7 * 29)
  - lean_proofs/CatalyticT1/FiveRegM4ParT6.lean  (prog5reg_m4_par_t6_x13, D = 2^16 * 3^3 * 5^2 * 7)
  - lean_proofs/CatalyticT1/FiveRegM4SL3T6.lean  (prog5reg_m4_sl3_t6_x13, D = 2^17 * 3^8 * 5^3 * 17 * 31 * 37)
  - lean_proofs/CatalyticT1/FiveRegM4ParT8.lean  (prog5reg_m4_par_t8_x23, D = 2^39 * 3^8 * 5^5 * 7^3 * 13)
  - lean_proofs/CatalyticT1/NonVacuity.lean
  - lean_proofs/CatalyticT1.lean
  - lean_proofs/AxiomAudit.lean

Uses step-by-step `exec5PolyAux_append` chaining for `FiveRegM4SL3T6` and `FiveRegM4ParT8`
so Lean 4.35.0 clears its kernel WHNF cache after every step, keeping peak RAM well under 6 GiB!
"""
import json
import pathlib
from collections import defaultdict
import sympy as sp

HERE = pathlib.Path(__file__).resolve().parent
LEAN_ROOT = HERE / "lean_proofs"
LEAN_DIR = LEAN_ROOT / "CatalyticT1"


def write_if_changed(path: pathlib.Path, content: str):
    if path.exists() and path.read_text() == content:
        return False
    path.write_text(content)
    return True


def fmt_int(z: int) -> str:
    return f"({z})" if z < 0 else str(z)


def fmt_terms2(terms) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c})" for a, b, c in terms) + "]"


def fmt_terms3(terms) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c}, {cf})" for a, b, c, cf in terms) + "]"


def fmt_terms4(terms) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c}, {d}, {cf})" for a, b, c, d, cf in terms) + "]"


def fmt_poly5_chunk(items) -> str:
    return "[" + ", ".join(
        f"(\u27e8{m[0]}, {m[1]}, {m[2]}, {m[3]}, {m[4]}\u27e9, {cf})" for m, cf in items
    ) + "]"


def emit_chunked_list(prefix: str, ty: str, items, fmt_fn, chunk_size: int = 32):
    if not items:
        return [f"private def {prefix} : {ty} := []"]
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    if len(chunks) == 1:
        return [f"private def {prefix} : {ty} := {fmt_fn(chunks[0])}"]
    out = []
    names = []
    for ci, ch in enumerate(chunks):
        nm = f"{prefix}_c{ci}"
        names.append(nm)
        out.append(f"private def {nm} : {ty} := {fmt_fn(ch)}")
    out.append(f"private def {prefix} : {ty} := " + " ++ ".join(names))
    return out


def find_small_good_prime(D: int):
    p = 5
    while True:
        if sp.isprime(p) and (D % p) != 0:
            inv = pow(D % p, p - 2, p)
            return p, inv
        p += 2


# =============================================================================
# Exact Python mirror of Poly5 canonical state progression (matching Mon5.cmp!)
# =============================================================================
def p5_add(a, b, s=1):
    r = dict(a)
    if s == 0:
        return r
    for k, v in b.items():
        nv = r.get(k, 0) + s * v
        if nv:
            r[k] = nv
        else:
            r.pop(k, None)
    return r


def p5_mul(a, b):
    r = defaultdict(int)
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            r[(k1[0]+k2[0], k1[1]+k2[1], k1[2]+k2[2], k1[3]+k2[3], k1[4]+k2[4])] += v1 * v2
    return {k: v for k, v in r.items() if v}


def p5_pow(p, e):
    res = {(0, 0, 0, 0, 0): 1}
    b = p
    while e:
        if e & 1:
            res = p5_mul(res, b)
        b = p5_mul(b, b)
        e >>= 1
    return res


def p5_sorted(d):
    return sorted(d.items())


def compute_5reg_step_states(w, kind):
    """Replay step-by-step in exact Z[x, r1, r2, r3, r4] matching `exec5PolyAux`."""
    po = {}
    p1 = {(0, 1, 0, 0, 0): 1}
    p2 = {(0, 0, 1, 0, 0): 1}
    p3 = {(0, 0, 0, 1, 0): 1}
    p4 = {(0, 0, 0, 0, 1): 1}
    X = {(1, 0, 0, 0, 0): 1}
    states = [(p5_sorted(po), p5_sorted(p1), p5_sorted(p2), p5_sorted(p3), p5_sorted(p4))]

    for st in w["steps"]:
        alpha = int(st["alpha"])
        if kind == "par":
            hs = [int(st["H_half_quads"][vj][0][1]) if st["H_half_quads"][vj] else 0 for vj in range(3)]
            p1_sq = p5_mul(p1, p1)
            p2 = p5_add(p2, p1_sq, hs[0])
            p3 = p5_add(p3, p1_sq, hs[1])
            p4 = p5_add(p4, p1_sq, hs[2])
        elif kind == "sl3":
            h_terms = st["H_half_quads"][0]
            dh = {}
            for a, b, c, cf in h_terms:
                term = {(0, 0, 0, 0, 0): int(cf)}
                if a: term = p5_mul(term, p5_pow(p1, a))
                if b: term = p5_mul(term, p5_pow(p2, b))
                if c: term = p5_mul(term, p5_pow(p3, c))
                dh = p5_add(dh, term)
            p4 = p5_add(p4, dh)
        else:
            raise ValueError(kind)

        # Output update
        F = st["F"]
        mx = [max((tm[j] for tm in F), default=0) for j in range(4)]
        ps = [p1, p2, p3, p4]
        pows = []
        for j in range(4):
            lst = [{(0, 0, 0, 0, 0): 1}]
            for _ in range(mx[j]):
                lst.append(p5_mul(lst[-1], ps[j]))
            pows.append(lst)
        for a, b, c, d, cf in F:
            if cf == 0:
                continue
            mon = {(0, 0, 0, 0, 0): 1}
            if a: mon = p5_mul(mon, pows[0][a])
            if b: mon = p5_mul(mon, pows[1][b])
            if c: mon = p5_mul(mon, pows[2][c])
            if d: mon = p5_mul(mon, pows[3][d])
            po = p5_add(po, mon, int(cf))

        # Second half-shear + input access
        if kind == "par":
            p2 = p5_add(p2, p1_sq, hs[0])
            p3 = p5_add(p3, p1_sq, hs[1])
            p4 = p5_add(p4, p1_sq, hs[2])
            p1 = p5_add(p1, X, alpha)
        elif kind == "sl3":
            p4 = p5_add(p4, dh)
            q2 = int(st["sl_ratios"][1])
            q3 = int(st["sl_ratios"][2])
            p2 = p5_add(p2, p1, -q2)
            p3 = p5_add(p3, p1, -q3)
            p1 = p5_add(p1, X, alpha)
            p2 = p5_add(p2, p1, q2)
            p3 = p5_add(p3, p1, q3)

        states.append((p5_sorted(po), p5_sorted(p1), p5_sorted(p2), p5_sorted(p3), p5_sorted(p4)))

    N = int(w["degree"])
    D = int(w["D"])
    assert states[-1] == (
        [((N, 0, 0, 0, 0), D)],
        [((0, 1, 0, 0, 0), 1)],
        [((0, 0, 1, 0, 0), 1)],
        [((0, 0, 0, 1, 0), 1)],
        [((0, 0, 0, 0, 1), 1)],
    ), f"Step state mirror mismatch for {w['name']}!"
    return states


def emit_four_reg_m4_sl2(w):
    D = int(w["D"])
    N = int(w["degree"])
    t = int(w["t"])
    lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticT1.Poly4",
        "",
        "/-!",
        "# Stage N10-T1 `r = 4` Graded-Triangular `SL_2(\u2124)` Weight-`(1,1,2)` Record:",
        f"`x^{N} \u2208 RP^{{pass}}_R(4, {t})` (`log_11 6 \u2248 0.747222 < 3/4`, `1/2 m^4 + 9/2 m^2` scalars)",
        "",
        f"Minimal denominator `D = {D} = 2^19 * 3^7 * 29` (exact bad primes `{{2, 3, 29}}`).",
        "Beats Stage N8-B `prog8_d2_x13` (`0.810714`) and Donahue `prog5_x7` (`0.827087`) at identical `1/2 m^4` leading cost.",
        "-/",
        "",
        "namespace CatalyticT1",
        "",
        "universe u",
        "",
    ]
    step_lines = []
    for st in w["steps"]:
        k = int(st["k"])
        assert st["pivot_axis"] == 0
        h_terms = [(a, b, cf) for a, b, cf in st["H_half_quads"][0]]
        q = int(st["sl_ratios"][1])
        alpha = int(st["alpha"])
        lines.extend(emit_chunked_list(f"f4_sl2_{k}", "List (Nat \u00d7 Nat \u00d7 Nat \u00d7 Int)", st["F"], fmt_terms3))
        step_lines.append(
            f"  step4SL2Quad {fmt_terms2(h_terms)} f4_sl2_{k} {fmt_int(q)} {fmt_int(alpha)}"
        )
    lines.append("")
    lines.append("def prog4reg_m4_sl2_t6_x11 : List Pass4PassiveInstr :=")
    lines.append(" ++\n".join(step_lines))
    lines.append("")
    lines.append(f"theorem prog4reg_m4_sl2_t6_x11_accesses : Pass4PassiveProg.accesses prog4reg_m4_sl2_t6_x11 = {t} := rfl")
    lines.append("")
    lines.append("set_option maxRecDepth 65536 in")
    lines.append("set_option maxHeartbeats 2000000 in")
    lines.append("private theorem prog4reg_m4_sl2_t6_x11_cert :")
    lines.append("    exec4Poly prog4reg_m4_sl2_t6_x11 =")
    lines.append(f"      ([(\u27e8{N}, 0, 0, 0\u27e9, {D})], [(\u27e80, 1, 0, 0\u27e9, 1)], [(\u27e80, 0, 1, 0\u27e9, 1)], [(\u27e80, 0, 0, 1\u27e9, 1)]) := rfl")
    lines.append("")
    lines.append("theorem four_reg_m4_sl2_6call_x11 {R : Type u} [CRing R]")
    lines.append(f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :")
    lines.append(f"    Pass4PassiveProg.accesses (Pass4PassiveProg.scaleOut invD prog4reg_m4_sl2_t6_x11) = {t} \u2227")
    lines.append("    \u2200 x o u v w : R,")
    lines.append("      Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut invD prog4reg_m4_sl2_t6_x11) (o, u, v, w) =")
    lines.append(f"        (o + CRing.pow x {N}, u, v, w) :=")
    lines.append("  \u27e8by rw [Pass4PassiveProg.scaleOut_accesses]; exact prog4reg_m4_sl2_t6_x11_accesses,")
    lines.append(f"   fun x o u v w => exec4Poly_certifies_monic prog4reg_m4_sl2_t6_x11 {N} {D} prog4reg_m4_sl2_t6_x11_cert invD hinv x o u v w\u27e9")
    lines.append("")
    lines.append("end CatalyticT1")
    write_if_changed(LEAN_DIR / "FourRegM4SL2.lean", "\n".join(lines) + "\n")


def emit_five_reg_m4_par_t6(w):
    D = int(w["D"])
    N = int(w["degree"])
    t = int(w["t"])
    lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticT1.Poly5",
        "",
        "/-!",
        f"# Stage N10-T1 `r = 5` Graded-Triangular Weight-`(1,2,2,2)` Record: `x^{N} \u2208 RP^{{pass}}_R(5, {t})`",
        "",
        f"Parallel quadratic shears (`3/2 m^4 + 9/2 m^2` scalars, `log_{N} {t} \u2248 {w['exponent']}`).",
        f"Minimal denominator `D = {D} = 2^16 * 3^3 * 5^2 * 7` (exact bad primes `{{2, 3, 5, 7}}`).",
        "Strictly inside Vinciguerra Def. 2.2 passive-output register model; verified over arbitrary `CRing R`.",
        "-/",
        "",
        "namespace CatalyticT1",
        "",
        "universe u",
        "",
    ]
    step_lines = []
    for st in w["steps"]:
        k = int(st["k"])
        hs = [int(st["H_half_quads"][vj][0][1]) if st["H_half_quads"][vj] else 0 for vj in range(3)]
        alpha = int(st["alpha"])
        lines.extend(emit_chunked_list(f"f5_par6_{k}", "List (Nat \u00d7 Nat \u00d7 Nat \u00d7 Nat \u00d7 Int)", st["F"], fmt_terms4))
        step_lines.append(
            f"  step5ParQuad {fmt_int(hs[0])} {fmt_int(hs[1])} {fmt_int(hs[2])} f5_par6_{k} {fmt_int(alpha)}"
        )
    lines.append("")
    lines.append("def prog5reg_m4_par_t6_x13 : List Pass5PassiveInstr :=")
    lines.append(" ++\n".join(step_lines))
    lines.append("")
    lines.append(f"theorem prog5reg_m4_par_t6_x13_accesses : Pass5PassiveProg.accesses prog5reg_m4_par_t6_x13 = {t} := rfl")
    lines.append("")
    lines.append("set_option maxRecDepth 131072 in")
    lines.append("set_option maxHeartbeats 4000000 in")
    lines.append("private theorem prog5reg_m4_par_t6_x13_cert :")
    lines.append("    exec5Poly prog5reg_m4_par_t6_x13 =")
    lines.append(
        f"      ([(\u27e8{N}, 0, 0, 0, 0\u27e9, {D})], [(\u27e80, 1, 0, 0, 0\u27e9, 1)], [(\u27e80, 0, 1, 0, 0\u27e9, 1)],\n"
        f"       [(\u27e80, 0, 0, 1, 0\u27e9, 1)], [(\u27e80, 0, 0, 0, 1\u27e9, 1)]) := rfl"
    )
    lines.append("")
    lines.append("theorem five_reg_m4_par_6call_x13 {R : Type u} [CRing R]")
    lines.append(f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :")
    lines.append(f"    Pass5PassiveProg.accesses (Pass5PassiveProg.scaleOut invD prog5reg_m4_par_t6_x13) = {t} \u2227")
    lines.append("    \u2200 x o r1 r2 r3 r4 : R,")
    lines.append("      Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut invD prog5reg_m4_par_t6_x13) (o, r1, r2, r3, r4) =")
    lines.append(f"        (o + CRing.pow x {N}, r1, r2, r3, r4) :=")
    lines.append("  \u27e8by rw [Pass5PassiveProg.scaleOut_accesses]; exact prog5reg_m4_par_t6_x13_accesses,")
    lines.append(f"   fun x o r1 r2 r3 r4 => exec5Poly_certifies_monic prog5reg_m4_par_t6_x13 {N} {D} prog5reg_m4_par_t6_x13_cert invD hinv x o r1 r2 r3 r4\u27e9")
    lines.append("")
    lines.append("end CatalyticT1")
    write_if_changed(LEAN_DIR / "FiveRegM4ParT6.lean", "\n".join(lines) + "\n")


def compute_5reg_blocks_par_split(w):
    """Build 32 low-RAM sub-blocks (4 d-bucketed .addOut chunks per step) for FiveRegM4ParT8."""
    po = {}
    p1 = {(0, 1, 0, 0, 0): 1}
    p2 = {(0, 0, 1, 0, 0): 1}
    p3 = {(0, 0, 0, 1, 0): 1}
    p4 = {(0, 0, 0, 0, 1): 1}
    X = {(1, 0, 0, 0, 0): 1}
    states = [(p5_sorted(po), p5_sorted(p1), p5_sorted(p2), p5_sorted(p3), p5_sorted(p4))]
    blocks = []  # list of (label, kind_info, F_chunk)

    for st in w["steps"]:
        k = int(st["k"])
        alpha = int(st["alpha"])
        hs = [int(st["H_half_quads"][vj][0][1]) if st["H_half_quads"][vj] else 0 for vj in range(3)]
        p1_sq = p5_mul(p1, p1)
        p2 = p5_add(p2, p1_sq, hs[0])
        p3 = p5_add(p3, p1_sq, hs[1])
        p4 = p5_add(p4, p1_sq, hs[2])

        # Split F into 4 roughly-equal buckets by d (exponent of r4) so Horner stays super tight!
        F = st["F"]
        buckets = [
            [tm for tm in F if tm[3] == 0],
            [tm for tm in F if tm[3] == 1],
            [tm for tm in F if tm[3] in (2, 3)],
            [tm for tm in F if tm[3] >= 4],
        ]
        assert sum(len(b) for b in buckets) == len(F)

        mx = [max((tm[j] for tm in F), default=0) for j in range(4)]
        ps = [p1, p2, p3, p4]
        pows = []
        for j in range(4):
            lst = [{(0, 0, 0, 0, 0): 1}]
            for _ in range(mx[j]):
                lst.append(p5_mul(lst[-1], ps[j]))
            pows.append(lst)

        for bi, chunk in enumerate(buckets):
            for a, b, c, d, cf in chunk:
                if cf == 0:
                    continue
                mon = {(0, 0, 0, 0, 0): 1}
                if a: mon = p5_mul(mon, pows[0][a])
                if b: mon = p5_mul(mon, pows[1][b])
                if c: mon = p5_mul(mon, pows[2][c])
                if d: mon = p5_mul(mon, pows[3][d])
                po = p5_add(po, mon, int(cf))

            if bi == 3:
                p2 = p5_add(p2, p1_sq, hs[0])
                p3 = p5_add(p3, p1_sq, hs[1])
                p4 = p5_add(p4, p1_sq, hs[2])
                p1 = p5_add(p1, X, alpha)
            blocks.append((f"k{k}_b{bi}", bi, hs, alpha, chunk))
            states.append((p5_sorted(po), p5_sorted(p1), p5_sorted(p2), p5_sorted(p3), p5_sorted(p4)))

    N = int(w["degree"])
    D = int(w["D"])
    assert states[-1] == (
        [((N, 0, 0, 0, 0), D)],
        [((0, 1, 0, 0, 0), 1)],
        [((0, 0, 1, 0, 0), 1)],
        [((0, 0, 0, 1, 0), 1)],
        [((0, 0, 0, 0, 1), 1)],
    )
    return blocks, states


def emit_five_reg_stepchained(w, kind, modname, defname, thmname, doc_lines, rec_depth=262144, heartbeats=8000000):
    """Emit a step-chained Lean 4.35.0 proof using `exec5PolyAux_append` + `Elab.async false` (< 3 GiB RAM!)."""
    D = int(w["D"])
    N = int(w["degree"])
    t = int(w["t"])
    pfx = defname

    lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticT1.Poly5",
        "",
        "/-!",
        *doc_lines,
        "-/",
        "",
        "set_option Elab.async false",
        "",
        "namespace CatalyticT1",
        "",
        "universe u",
        "",
    ]

    step_names = []
    if kind == "par_split":
        blocks, states = compute_5reg_blocks_par_split(w)
        n_blocks = len(blocks)
        for idx, (lbl, bi, hs, alpha, chunk) in enumerate(blocks):
            sn = f"{pfx}_s{idx}"
            fn = f"{pfx}_f{idx}"
            step_names.append(sn)
            lines.extend(emit_chunked_list(fn, "List (Nat \u00d7 Nat \u00d7 Nat \u00d7 Nat \u00d7 Int)", chunk, fmt_terms4))
            pre = f"[.addWorkR2 {fmt_int(hs[0])} 2, .addWorkR3 [(2, 0, {fmt_int(hs[1])})], .addWorkR4 [(2, 0, 0, {fmt_int(hs[2])})], .addOut {fn}]"
            mid = f"[.addOut {fn}]"
            post = f"[.addOut {fn}, .addWorkR2 {fmt_int(hs[0])} 2, .addWorkR3 [(2, 0, {fmt_int(hs[1])})], .addWorkR4 [(2, 0, 0, {fmt_int(hs[2])})], .addInputR1 {fmt_int(alpha)}]"
            body = pre if bi == 0 else (post if bi == 3 else mid)
            lines.append(f"private def {sn} : List Pass5PassiveInstr := {body}")
            lines.append("")
    else:
        states = compute_5reg_step_states(w, kind)
        n_blocks = t
        for st in w["steps"]:
            k = int(st["k"])
            sn = f"{pfx}_s{k}"
            step_names.append(sn)
            fn = f"{pfx}_f{k}"
            lines.extend(emit_chunked_list(fn, "List (Nat \u00d7 Nat \u00d7 Nat \u00d7 Nat \u00d7 Int)", st["F"], fmt_terms4))
            alpha = int(st["alpha"])
            if kind == "sl3":
                assert st["pivot_axis"] == 0
                h_terms = [(a, b, c, cf) for a, b, c, cf in st["H_half_quads"][0]]
                q2 = int(st["sl_ratios"][1])
                q3 = int(st["sl_ratios"][2])
                lines.append(
                    f"private def {sn} : List Pass5PassiveInstr := "
                    f"step5SL3Quad {fmt_terms3(h_terms)} {fn} {fmt_int(q2)} {fmt_int(q3)} {fmt_int(alpha)}"
                )
            elif kind == "par":
                hs = [int(st["H_half_quads"][vj][0][1]) if st["H_half_quads"][vj] else 0 for vj in range(3)]
                lines.append(
                    f"private def {sn} : List Pass5PassiveInstr := "
                    f"step5ParQuad {fmt_int(hs[0])} {fmt_int(hs[1])} {fmt_int(hs[2])} {fn} {fmt_int(alpha)}"
                )
            lines.append("")

    # Define full program as left-nested `s0 ++ s1 ++ ...` (matching Lean `++` left-associativity!)
    lines.append(f"def {defname} : List Pass5PassiveInstr :=")
    lines.append("  " + " ++ ".join(step_names))
    lines.append("")
    lines.append(f"theorem {defname}_accesses : Pass5PassiveProg.accesses {defname} = {t} := rfl")
    lines.append("")

    # Emit exact intermediate canonical Poly5 states st_0 .. st_{n_blocks}
    for k in range(n_blocks + 1):
        po_k, p1_k, p2_k, p3_k, p4_k = states[k]
        lines.extend(emit_chunked_list(f"{pfx}_po{k}", "Poly5", po_k, fmt_poly5_chunk))
        lines.append(f"private def {pfx}_st{k} : Poly5 \u00d7 Poly5 \u00d7 Poly5 \u00d7 Poly5 \u00d7 Poly5 :=")
        lines.append(
            f"  ({pfx}_po{k}, {fmt_poly5_chunk(p1_k)}, {fmt_poly5_chunk(p2_k)}, "
            f"{fmt_poly5_chunk(p3_k)}, {fmt_poly5_chunk(p4_k)})"
        )
        lines.append("")

    # Emit ONE independent `rfl` certificate theorem PER block (fresh type_checker cache each time!)
    for k in range(n_blocks):
        lines.append(f"set_option maxRecDepth {rec_depth} in")
        lines.append(f"set_option maxHeartbeats {heartbeats} in")
        lines.append(f"private theorem {pfx}_hstep{k} :")
        lines.append(f"    exec5PolyAux {pfx}_s{k} {pfx}_st{k} = {pfx}_st{k + 1} := rfl")
        lines.append("")

    # Chain all steps via `repeat rw [exec5PolyAux_append]` then `rw [hstep0, hstep1, ...]`!
    lines.append(f"private theorem {defname}_cert :")
    lines.append(f"    exec5Poly {defname} =")
    lines.append(
        f"      ([(\u27e8{N}, 0, 0, 0, 0\u27e9, {D})], [(\u27e80, 1, 0, 0, 0\u27e9, 1)], [(\u27e80, 0, 1, 0, 0\u27e9, 1)],\n"
        f"       [(\u27e80, 0, 0, 1, 0\u27e9, 1)], [(\u27e80, 0, 0, 0, 1\u27e9, 1)]) := by"
    )
    lines.append(f"  change exec5PolyAux ({' ++ '.join(step_names)}) {pfx}_st0 = {pfx}_st{n_blocks}")
    lines.append("  repeat rw [exec5PolyAux_append]")
    lines.append("  rw [" + ", ".join(f"{pfx}_hstep{k}" for k in range(n_blocks)) + "]")
    lines.append("")

    lines.append(f"theorem {thmname} {{R : Type u}} [CRing R]")
    lines.append(f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :")
    lines.append(f"    Pass5PassiveProg.accesses (Pass5PassiveProg.scaleOut invD {defname}) = {t} \u2227")
    lines.append("    \u2200 x o r1 r2 r3 r4 : R,")
    lines.append(f"      Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut invD {defname}) (o, r1, r2, r3, r4) =")
    lines.append(f"        (o + CRing.pow x {N}, r1, r2, r3, r4) :=")
    lines.append(f"  \u27e8by rw [Pass5PassiveProg.scaleOut_accesses]; exact {defname}_accesses,")
    lines.append(f"   fun x o r1 r2 r3 r4 => exec5Poly_certifies_monic {defname} {N} {D} {defname}_cert invD hinv x o r1 r2 r3 r4\u27e9")
    lines.append("")
    lines.append("end CatalyticT1")
    write_if_changed(LEAN_DIR / f"{modname}.lean", "\n".join(lines) + "\n")


def emit_five_reg_par_t8_modular(w):
    """Emit `FiveRegM4ParT8` split across 8 independent step modules (`S0..S7`) + `States`
    so each Lean process checks only 1 step (4 tiny ~90-term buckets) and exits, keeping peak RAM < 3 GiB!"""
    D = int(w["D"])
    N = int(w["degree"])
    t = int(w["t"])
    assert t == 8
    blocks, states = compute_5reg_blocks_par_split(w)
    assert len(blocks) == 32 and len(states) == 33

    # 1. FiveRegM4ParT8States.lean: ONLY the 9 step-boundary states (states[0], states[4], ..., states[32])
    st_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticT1.Poly5",
        "",
        "/-! # Step-boundary canonical `Poly5` states for `prog5reg_m4_par_t8_x23` (modular low-RAM certification) -/",
        "",
        "namespace CatalyticT1.ParT8",
        "",
    ]
    for k in range(t + 1):
        po_k, p1_k, p2_k, p3_k, p4_k = states[4 * k]
        st_lines.extend(emit_chunked_list(f"bpo{k}", "Poly5", po_k, fmt_poly5_chunk))
        st_lines.append(f"def bst{k} : Poly5 \u00d7 Poly5 \u00d7 Poly5 \u00d7 Poly5 \u00d7 Poly5 :=")
        st_lines.append(
            f"  (bpo{k}, {fmt_poly5_chunk(p1_k)}, {fmt_poly5_chunk(p2_k)}, "
            f"{fmt_poly5_chunk(p3_k)}, {fmt_poly5_chunk(p4_k)})"
        )
        st_lines.append("")
    st_lines.append("end CatalyticT1.ParT8")
    write_if_changed(LEAN_DIR / "FiveRegM4ParT8States.lean", "\n".join(st_lines) + "\n")

    # 2. FiveRegM4ParT8S0.lean .. FiveRegM4ParT8S7.lean (each checks 1 step = 4 tiny ~90-term buckets!)
    for k in range(t):
        ml = [
            "-- SPDX-License-Identifier: Apache-2.0",
            "import CatalyticT1.FiveRegM4ParT8States",
            "",
            f"/-! # Step {k}/7 kernel certificate for `prog5reg_m4_par_t8_x23` (4 passive `d`-bucketed sub-blocks) -/",
            "",
            "namespace CatalyticT1.ParT8",
            "",
        ]
        sub_names = []
        for bi in range(4):
            idx = 4 * k + bi
            lbl, bi2, hs, alpha, chunk = blocks[idx]
            assert bi2 == bi
            sn = f"s{k}_b{bi}"
            fn = f"f{k}_b{bi}"
            sub_names.append(sn)
            ml.extend(emit_chunked_list(fn, "List (Nat \u00d7 Nat \u00d7 Nat \u00d7 Nat \u00d7 Int)", chunk, fmt_terms4))
            pre = f"[.addWorkR2 {fmt_int(hs[0])} 2, .addWorkR3 [(2, 0, {fmt_int(hs[1])})], .addWorkR4 [(2, 0, 0, {fmt_int(hs[2])})], .addOut {fn}]"
            mid = f"[.addOut {fn}]"
            post = f"[.addOut {fn}, .addWorkR2 {fmt_int(hs[0])} 2, .addWorkR3 [(2, 0, {fmt_int(hs[1])})], .addWorkR4 [(2, 0, 0, {fmt_int(hs[2])})], .addInputR1 {fmt_int(alpha)}]"
            body = pre if bi == 0 else (post if bi == 3 else mid)
            ml.append(f"private def {sn} : List Pass5PassiveInstr := {body}")
            ml.append("")

        ml.append(f"def step{k} : List Pass5PassiveInstr := " + " ++ ".join(sub_names))
        ml.append("")

        # Internal 3 intermediate states ist1, ist2, ist3
        for bi in (1, 2, 3):
            po_i, p1_i, p2_i, p3_i, p4_i = states[4 * k + bi]
            ml.extend(emit_chunked_list(f"ipo{k}_{bi}", "Poly5", po_i, fmt_poly5_chunk))
            ml.append(f"private def ist{k}_{bi} : Poly5 \u00d7 Poly5 \u00d7 Poly5 \u00d7 Poly5 \u00d7 Poly5 :=")
            ml.append(
                f"  (ipo{k}_{bi}, {fmt_poly5_chunk(p1_i)}, {fmt_poly5_chunk(p2_i)}, "
                f"{fmt_poly5_chunk(p3_i)}, {fmt_poly5_chunk(p4_i)})"
            )
            ml.append("")

        st_refs = [f"bst{k}", f"ist{k}_1", f"ist{k}_2", f"ist{k}_3", f"bst{k + 1}"]
        for bi in range(4):
            ml.append("set_option maxRecDepth 524288 in")
            ml.append("set_option maxHeartbeats 16000000 in")
            ml.append(f"private theorem h{k}_b{bi} :")
            ml.append(f"    exec5PolyAux {sub_names[bi]} {st_refs[bi]} = {st_refs[bi + 1]} := rfl")
            ml.append("")

        ml.append(f"theorem hstep{k} : exec5PolyAux step{k} bst{k} = bst{k + 1} := by")
        ml.append(f"  change exec5PolyAux ({' ++ '.join(sub_names)}) bst{k} = bst{k + 1}")
        ml.append("  repeat rw [exec5PolyAux_append]")
        ml.append(f"  rw [h{k}_b0, h{k}_b1, h{k}_b2, h{k}_b3]")
        ml.append("")
        ml.append("end CatalyticT1.ParT8")
        write_if_changed(LEAN_DIR / f"FiveRegM4ParT8S{k}.lean", "\n".join(ml) + "\n")

    # 3. FiveRegM4ParT8.lean: tiny O(1) aggregator chaining S0..S7!
    agg = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticT1.Poly5",
        *[f"import CatalyticT1.FiveRegM4ParT8S{k}" for k in range(t)],
        "",
        "/-!",
        "# Stage N10-T1 `r = 5` Graded-Triangular Weight-`(1,2,2,2)` Record:",
        "`x^23 \u2208 RP^{pass}_R(5, 8)` (`log_23 8 \u2248 0.663194 < 2/3`, `3/2 m^4 + 9/2 m^2` scalars!)",
        "",
        f"Minimal denominator `D = {D} = 2^39 * 3^8 * 5^5 * 7^3 * 13` (exact bad primes `{{2, 3, 5, 7, 13}}`).",
        "Dominates BOTH Vinciguerra's (`0.7124`) and Stage N9-B's (`0.6986`) `\u0398(m^6)` records for all `m \u2265 3`",
        "(and ties at `m = 2`, 42 vs 42 scalars, with strictly better exponent).",
        "-/",
        "",
        "namespace CatalyticT1",
        "",
        "universe u",
        "",
        "def prog5reg_m4_par_t8_x23 : List Pass5PassiveInstr :=",
        "  " + " ++ ".join(f"ParT8.step{k}" for k in range(t)),
        "",
        f"theorem prog5reg_m4_par_t8_x23_accesses : Pass5PassiveProg.accesses prog5reg_m4_par_t8_x23 = {t} := rfl",
        "",
        "private theorem prog5reg_m4_par_t8_x23_cert :",
        "    exec5Poly prog5reg_m4_par_t8_x23 =",
        f"      ([(\u27e8{N}, 0, 0, 0, 0\u27e9, {D})], [(\u27e80, 1, 0, 0, 0\u27e9, 1)], [(\u27e80, 0, 1, 0, 0\u27e9, 1)],",
        "       [(\u27e80, 0, 0, 1, 0\u27e9, 1)], [(\u27e80, 0, 0, 0, 1\u27e9, 1)]) := by",
        "  change exec5PolyAux (" + " ++ ".join(f"ParT8.step{k}" for k in range(t)) + ") ParT8.bst0 = ParT8.bst8",
        "  repeat rw [exec5PolyAux_append]",
        "  rw [" + ", ".join(f"ParT8.hstep{k}" for k in range(t)) + "]",
        "",
        "theorem five_reg_m4_par_8call_x23 {R : Type u} [CRing R]",
        f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :",
        f"    Pass5PassiveProg.accesses (Pass5PassiveProg.scaleOut invD prog5reg_m4_par_t8_x23) = {t} \u2227",
        "    \u2200 x o r1 r2 r3 r4 : R,",
        "      Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut invD prog5reg_m4_par_t8_x23) (o, r1, r2, r3, r4) =",
        f"        (o + CRing.pow x {N}, r1, r2, r3, r4) :=",
        "  \u27e8by rw [Pass5PassiveProg.scaleOut_accesses]; exact prog5reg_m4_par_t8_x23_accesses,",
        f"   fun x o r1 r2 r3 r4 => exec5Poly_certifies_monic prog5reg_m4_par_t8_x23 {N} {D} prog5reg_m4_par_t8_x23_cert invD hinv x o r1 r2 r3 r4\u27e9",
        "",
        "end CatalyticT1",
    ]
    write_if_changed(LEAN_DIR / "FiveRegM4ParT8.lean", "\n".join(agg) + "\n")


def main():
    data = json.loads((HERE / "witnesses_t1.json").read_text())
    progs = data["programs"]

    emit_four_reg_m4_sl2(progs["prog4reg_m4_sl2_t6_x11"])
    emit_five_reg_m4_par_t6(progs["prog5reg_m4_par_t6_x13"])
    emit_five_reg_stepchained(
        progs["prog5reg_m4_sl3_t6_x13"],
        "sl3",
        "FiveRegM4SL3T6",
        "prog5reg_m4_sl3_t6_x13",
        "five_reg_m4_sl3_6call_x13",
        [
            "# Stage N10-T1 `r = 5` Graded-Triangular `SL_3(\u2124)` Weight-`(1,1,1,2)` Record:",
            "`x^13 \u2208 RP^{pass}_R(5, 6)` (`log_13 6 \u2248 0.698555 < 0.70`, `1/2 m^4 + 11/2 m^2` scalars!)",
            "",
            "Minimal denominator `D = 2096053272576000 = 2^17 * 3^8 * 5^3 * 17 * 31 * 37`",
            "(exact bad primes `{2, 3, 5, 17, 31, 37}`). Identical `1/2 m^4` leading scalar cost to",
            "Donahue `prog5_x7` and Stage N8-B `prog8_d2_x13`, strictly fewer scalars than",
            "Vinciguerra's `\u0398(m^6)` record for ALL `m \u2265 2`.",
        ],
    )
    emit_five_reg_par_t8_modular(progs["prog5reg_m4_par_t8_x23"])

    # NonVacuity.lean (ALL FOUR concrete 0 != 1 ModP witnesses!)
    nv_specs = [
        ("prog4reg_m4_sl2_t6_x11", progs["prog4reg_m4_sl2_t6_x11"]),
        ("prog5reg_m4_par_t6_x13", progs["prog5reg_m4_par_t6_x13"]),
        ("prog5reg_m4_sl3_t6_x13", progs["prog5reg_m4_sl3_t6_x13"]),
        ("prog5reg_m4_par_t8_x23", progs["prog5reg_m4_par_t8_x23"]),
    ]
    nv_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticT1.FourRegM4SL2",
        "import CatalyticT1.FiveRegM4ParT6",
        "import CatalyticT1.FiveRegM4SL3T6",
        "import CatalyticT1.FiveRegM4ParT8",
        "",
        "/-! # Non-Vacuity Witnesses (`0 \u2260 1` Concrete `ModP` Instantiations for ALL 4 Records) -/",
        "",
        "namespace CatalyticT1.NonVacuity",
        "",
    ]
    for pname, w in nv_specs:
        D = int(w["D"])
        p, inv = find_small_good_prime(D)
        nv_lines.extend([
            f"theorem nonvac_{pname} :",
            f"    (0 : ModP {p} (by decide)) \u2260 (1 : ModP {p} (by decide)) \u2227",
            f"    \u2203 invD : ModP {p} (by decide), invD * CRing.intCast {D} = 1 := by",
            f"  refine \u27e8ModP.zero_ne_one {p} (by decide), \u27e8{inv}, by decide\u27e9, ?_\u27e9",
            f"  exact ModP.mul_intCast_lit_eq_one \u27e8{inv}, by decide\u27e9 {D} {D} rfl (by decide)",
            "",
        ])
    nv_lines.append("end CatalyticT1.NonVacuity")
    (LEAN_DIR / "NonVacuity.lean").write_text("\n".join(nv_lines) + "\n")

    # CatalyticT1.lean
    root_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticT1.CommRing",
        "import CatalyticT1.Poly3",
        "import CatalyticT1.Poly4",
        "import CatalyticT1.Poly5",
        "import CatalyticT1.FourRegM4SL2",
        "import CatalyticT1.FiveRegM4ParT6",
        "import CatalyticT1.FiveRegM4SL3T6",
        "import CatalyticT1.FiveRegM4ParT8",
        "import CatalyticT1.Separations",
        "import CatalyticT1.NonVacuity",
    ]
    (LEAN_ROOT / "CatalyticT1.lean").write_text("\n".join(root_lines) + "\n")

    # AxiomAudit.lean
    ax_lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticT1",
        "",
        "/-!",
        "# Formal Axiom Audit (`AxiomAudit.lean`)",
        "",
        "Prints the exact Lean 4.35.0 kernel axiom dependencies of EVERY main theorem in `CatalyticT1`.",
        "Every theorem MUST depend ONLY on subsets of `{propext, Classical.choice, Quot.sound}`",
        "(ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO custom axioms).",
        "-/",
        "",
        "#print axioms CatalyticT1.four_reg_m4_sl2_6call_x11",
        "#print axioms CatalyticT1.prog4reg_m4_sl2_t6_x11_accesses",
        "#print axioms CatalyticT1.five_reg_m4_par_6call_x13",
        "#print axioms CatalyticT1.prog5reg_m4_par_t6_x13_accesses",
        "#print axioms CatalyticT1.five_reg_m4_sl3_6call_x13",
        "#print axioms CatalyticT1.prog5reg_m4_sl3_t6_x13_accesses",
        "#print axioms CatalyticT1.five_reg_m4_par_8call_x23",
        "#print axioms CatalyticT1.prog5reg_m4_par_t8_x23_accesses",
        "#print axioms CatalyticT1.m4_r4_sl2_beats_n8b",
        "#print axioms CatalyticT1.m4_r5_beats_vinc_m6_and_n8b",
        "#print axioms CatalyticT1.m4_r5_par_t8_world_record",
        "#print axioms CatalyticT1.m4_r6_par_t7_separation",
        "#print axioms CatalyticT1.m4_scalar_count_beats_vinc_m6",
        "#print axioms CatalyticT1.NonVacuity.nonvac_prog4reg_m4_sl2_t6_x11",
        "#print axioms CatalyticT1.NonVacuity.nonvac_prog5reg_m4_par_t6_x13",
        "#print axioms CatalyticT1.NonVacuity.nonvac_prog5reg_m4_sl3_t6_x13",
        "#print axioms CatalyticT1.NonVacuity.nonvac_prog5reg_m4_par_t8_x23",
    ]
    (LEAN_ROOT / "AxiomAudit.lean").write_text("\n".join(ax_lines) + "\n")
    print(f"Emitted ALL 4 CatalyticT1 Lean 4.35.0 modules (step-chained SL3T6 & ParT8) into {LEAN_ROOT}")


if __name__ == "__main__":
    main()
