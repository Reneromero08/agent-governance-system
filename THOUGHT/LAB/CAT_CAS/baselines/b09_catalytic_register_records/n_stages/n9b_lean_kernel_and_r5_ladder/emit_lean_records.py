#!/usr/bin/env python3
"""
Emit all concrete Lean 4.35.0 theorem modules directly from exact verified JSON witnesses
(zero manual transcription!):
  - lean_proofs/CatalyticN9B/ThreeRegRecords.lean  (prog6_d2_x9, prog7_d2_x11, prog8_d2_x13)
  - lean_proofs/CatalyticN9B/FourRegRecords.lean   (prog4reg_t6_x13, prog4reg_t7_x15, prog4reg_t8_x19)
  - lean_proofs/CatalyticN9B/FiveRegRecords.lean   (prog5reg_t6_x17)
  - lean_proofs/CatalyticN9B/NonVacuity.lean       (concrete 0 ≠ 1 ModP witnesses for all 7 programs)
  - lean_proofs/CatalyticN9B.lean
  - lean_proofs/AxiomAudit.lean
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
LEAN_DIR = HERE / "lean_proofs" / "CatalyticN9B"
LEAN_ROOT = HERE / "lean_proofs"

n8b = json.loads((HERE.parent / "n8b_catalytic_register_world_record" / "witnesses_n8b.json").read_text())
n9b = json.loads((HERE / "witnesses_n9b.json").read_text())

def fmt_int(z):
    return f"({z})" if z < 0 else str(z)

def fmt_terms2(terms):
    return "[" + ", ".join(f"({a}, {b}, {c})" for a, b, c in terms) + "]"

def fmt_terms3(terms):
    return "[" + ", ".join(f"({a}, {b}, {c}, {cf})" for a, b, c, cf in terms) + "]"

def fmt_terms4(terms):
    return "[" + ", ".join(f"({a}, {b}, {c}, {d}, {cf})" for a, b, c, d, cf in terms) + "]"

# 1. ThreeRegRecords.lean
def emit_three_reg():
    lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN9B.Poly3",
        "",
        "/-!",
        "# Stage N8-B Three-Register `d = 2` Programs — Full Lean 4.35.0 Kernel Proofs",
        "",
        "Proves inside the Lean 4.35.0 kernel (zero `sorry`, zero `native_decide`, zero Mathlib):",
        "  * `three_reg_6call_d2_x9`:  `x^9  ∈ RP^{pass}_R(3, 6)` at `d = 2` (`D = 715671450000`)",
        "  * `three_reg_7call_d2_x11`: `x^11 ∈ RP^{pass}_R(3, 7)` at `d = 2` (`D = 48908137018215024000`)",
        "  * `three_reg_8call_d2_x13`: `x^13 ∈ RP^{pass}_R(3, 8)` at `d = 2` (`D = 899016088645559943087737664978000000`)",
        "    — World Record #2 for `Θ(m^4)`-scalar non-commutative `m × m` matrix powering.",
        "-/",
        "",
        "namespace CatalyticN9B",
        "",
        "universe u",
        "",
    ]
    specs = [
        ("prog6_d2_x9", "three_reg_6call_d2_x9", 4096),
        ("prog7_d2_x11", "three_reg_7call_d2_x11", 8192),
        ("prog8_d2_x13", "three_reg_8call_d2_x13", 16384),
    ]
    for pname, thm_name, rec_depth in specs:
        w = n8b[pname]
        t = w["t"]; N = w["degree"]; D = w["D"]; d = w["deg_v"]
        lines.append(f"def {pname} : List Pass3Instr :=")
        step_lines = []
        for st in w["steps"]:
            step_lines.append(f"  loopStep {d} {fmt_terms2(st['F'])} {fmt_int(st['q_next'])} {fmt_int(st['alpha'])}")
        lines.append(" ++\n".join(step_lines))
        lines.append("")
        lines.append(f"theorem {pname}_accesses : Pass3Prog.accesses {pname} = {t} := rfl")
        lines.append("")
        lines.append(f"set_option maxRecDepth {rec_depth} in")
        lines.append(f"private theorem {pname}_cert :")
        lines.append(f"    exec3Poly {pname} = ([((({N}, 0, 0)), {D})], [((0, 1, 0), 1)], [((0, 0, 1), 1)]) := rfl")
        lines.append("")
        lines.append(f"theorem {thm_name} {{R : Type u}} [CRing R]")
        lines.append(f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :")
        lines.append(f"    Pass3Prog.accesses (Pass3Prog.scaleOut invD {pname}) = {t} ∧")
        lines.append(f"    ∀ x o u v : R,")
        lines.append(f"      Pass3Prog.exec x (Pass3Prog.scaleOut invD {pname}) (o, u, v) = (o + CRing.pow x {N}, u, v) :=")
        lines.append(f"  ⟨by rw [Pass3Prog.scaleOut_accesses]; exact {pname}_accesses,")
        lines.append(f"   fun x o u v => exec3Poly_certifies_monic {pname} {N} {D} {pname}_cert invD hinv x o u v⟩")
        lines.append("")
    lines.append("end CatalyticN9B")
    (LEAN_DIR / "ThreeRegRecords.lean").write_text("\n".join(lines) + "\n")

# 2. FourRegRecords.lean (split prog4reg_t6_x13, prog4reg_t7_x15, prog4reg_t8_x19 — or separate files for parallel lake build!)
# WAIT: putting t6, t7, t8 in separate files lets `lake build -j 4` compile them IN PARALLEL!!
def emit_four_reg_t6():
    w = n9b["programs"]["prog4reg_t6_x13"]
    D = w["D"]; N = w["degree"]; t = w["t"]
    lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN9B.Poly4",
        "",
        "/-!",
        "# Stage N9-B ALL-TIME `r = 4` World Record: `x^13 ∈ RP^{pass}_R(4, 6)` (`log_13 6 ≈ 0.698555 < 0.70`)",
        "",
        "Iterated Strang-Chain program (`lams = [2, -4, 2]`, rescaled integer coordinates `[1, 9, 243]`):",
        "  * Strictly beats BOTH Vinciguerra (`log_7 4 ≈ 0.712414`) AND Stage N8-B (`log_19 8 ≈ 0.706227`)!",
        "  * Resolves Donahue Open Problem 6.2 (`op:r4`: `N ≥ 13` at `t = 6`) literally as stated!",
        "  * Bad primes ONLY `{2, 3, 5}` (`D = 2451645281953125000 = 2^3 * 3^22 * 5^10`), valid for ALL `char ≥ 7`!",
        "  * Exact `Θ(m^6)` homogeneous matrix lift (zero extra scalar registers over Vinciguerra Thm. 5.2 at `r = 4`)!",
        "-/",
        "",
        "namespace CatalyticN9B",
        "",
        "universe u",
        "",
        "def prog4reg_t6_x13 : List Pass4PassiveInstr :=",
    ]
    step_lines = []
    for st in w["steps"]:
        # h_polys[0] is [[2, h2_cf]], h_polys[1] is [[a, b, cf], ...]
        h2_cf = st["h_polys"][0][0][1]
        h3_terms = [(a, b, cf) for a, b, cf in st["h_polys"][1]]
        step_lines.append(
            f"  step4Strang {fmt_terms3(st['F'])} {fmt_int(h2_cf)} {fmt_int(st['c_input'])} {fmt_terms2(h3_terms)}"
        )
    lines.append(" ++\n".join(step_lines))
    lines.append("")
    lines.append(f"theorem prog4reg_t6_x13_accesses : Pass4PassiveProg.accesses prog4reg_t6_x13 = {t} := rfl")
    lines.append("")
    lines.append("set_option maxRecDepth 32768 in")
    lines.append("private theorem prog4reg_t6_x13_cert :")
    lines.append("    exec4Poly prog4reg_t6_x13 =")
    lines.append(f"      ([(⟨{N}, 0, 0, 0⟩, {D})], [(⟨0, 1, 0, 0⟩, 1)], [(⟨0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 1⟩, 1)]) := rfl")
    lines.append("")
    lines.append("theorem four_reg_6call_x13 {R : Type u} [CRing R]")
    lines.append(f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :")
    lines.append(f"    Pass4PassiveProg.accesses (Pass4PassiveProg.scaleOut invD prog4reg_t6_x13) = {t} ∧")
    lines.append("    ∀ x o u v w : R,")
    lines.append(f"      Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut invD prog4reg_t6_x13) (o, u, v, w) =")
    lines.append(f"        (o + CRing.pow x {N}, u, v, w) :=")
    lines.append("  ⟨by rw [Pass4PassiveProg.scaleOut_accesses]; exact prog4reg_t6_x13_accesses,")
    lines.append(f"   fun x o u v w => exec4Poly_certifies_monic prog4reg_t6_x13 {N} {D} prog4reg_t6_x13_cert invD hinv x o u v w⟩")
    lines.append("")
    lines.append("end CatalyticN9B")
    (LEAN_DIR / "FourRegT6X13.lean").write_text("\n".join(lines) + "\n")

def emit_four_reg_n8b(pname, modname, thm_name, rec_depth):
    w = n8b[pname]
    D = w["D"]; N = w["degree"]; t = w["t"]; d1 = w["deg_v"]; d2 = w["deg_w"]
    lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN9B.Poly4",
        "",
        f"/-! # Stage N8-B `{pname}` (`x^{N} ∈ RP^{{pass}}_R(4, {t})`) — Full Lean 4.35.0 Kernel Proof -/",
        "",
        "namespace CatalyticN9B",
        "",
        "universe u",
        "",
        f"def {pname} : List Pass4PassiveInstr :=",
    ]
    step_lines = []
    for st in w["steps"]:
        step_lines.append(
            f"  step4Parallel {d1} {d2} {fmt_terms3(st['F'])} {fmt_int(st['a_v'])} {fmt_int(st['a_w_u'])} {fmt_int(st['alpha'])}"
        )
    lines.append(" ++\n".join(step_lines))
    lines.append("")
    lines.append(f"theorem {pname}_accesses : Pass4PassiveProg.accesses {pname} = {t} := rfl")
    lines.append("")
    lines.append(f"set_option maxRecDepth {rec_depth} in")
    lines.append("set_option maxHeartbeats 2000000 in")
    lines.append(f"private theorem {pname}_cert :")
    lines.append(f"    exec4Poly {pname} =")
    lines.append(f"      ([(⟨{N}, 0, 0, 0⟩, {D})], [(⟨0, 1, 0, 0⟩, 1)], [(⟨0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 1⟩, 1)]) := rfl")
    lines.append("")
    lines.append(f"theorem {thm_name} {{R : Type u}} [CRing R]")
    lines.append(f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :")
    lines.append(f"    Pass4PassiveProg.accesses (Pass4PassiveProg.scaleOut invD {pname}) = {t} ∧")
    lines.append("    ∀ x o u v w : R,")
    lines.append(f"      Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut invD {pname}) (o, u, v, w) =")
    lines.append(f"        (o + CRing.pow x {N}, u, v, w) :=")
    lines.append(f"  ⟨by rw [Pass4PassiveProg.scaleOut_accesses]; exact {pname}_accesses,")
    lines.append(f"   fun x o u v w => exec4Poly_certifies_monic {pname} {N} {D} {pname}_cert invD hinv x o u v w⟩")
    lines.append("")
    lines.append("end CatalyticN9B")
    (LEAN_DIR / f"{modname}.lean").write_text("\n".join(lines) + "\n")

def emit_five_reg_t6():
    w = n9b["programs"]["prog5reg_t6_x17"]
    D = w["D"]; N = w["degree"]; t = w["t"]
    lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN9B.Poly5",
        "",
        "/-!",
        "# Stage N9-B Five-Register Iterated Strang Chain: `x^17 ∈ RP^{pass}_R(5, 6)`",
        "",
        "First machine-checked 5-register slope-4 passive program (`lams = [2, -4, 2]`,",
        "minimal integer scales `[1, 8, 144, 6912]`, `D = 1872381094133760000000000000 = 2^37 * 3^13 * 5^13 * 7`,",
        "bad primes ONLY `{2, 3, 5, 7}`), proving `x^17 ∈ RP^{pass}_R(5, 6)` over arbitrary `CRing R`.",
        "-/",
        "",
        "namespace CatalyticN9B",
        "",
        "universe u",
        "",
        "def prog5reg_t6_x17 : List Pass5PassiveInstr :=",
    ]
    step_lines = []
    for st in w["steps"]:
        h2_cf = st["h_polys"][0][0][1]
        h3_terms = [(a, b, cf) for a, b, cf in st["h_polys"][1]]
        h4_terms = [(a, b, c, cf) for a, b, c, cf in st["h_polys"][2]]
        step_lines.append(
            f"  step5Strang {fmt_terms4(st['F'])} {fmt_int(h2_cf)} {fmt_int(st['c_input'])} {fmt_terms2(h3_terms)} {fmt_terms3(h4_terms)}"
        )
    lines.append(" ++\n".join(step_lines))
    lines.append("")
    lines.append(f"theorem prog5reg_t6_x17_accesses : Pass5PassiveProg.accesses prog5reg_t6_x17 = {t} := rfl")
    lines.append("")
    lines.append("set_option maxRecDepth 65536 in")
    lines.append("set_option maxHeartbeats 4000000 in")
    lines.append("private theorem prog5reg_t6_x17_cert :")
    lines.append("    exec5Poly prog5reg_t6_x17 =")
    lines.append(f"      ([(⟨{N}, 0, 0, 0, 0⟩, {D})], [(⟨0, 1, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0⟩, 1)],")
    lines.append("       [(⟨0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 1⟩, 1)]) := rfl")
    lines.append("")
    lines.append("theorem five_reg_6call_x17 {R : Type u} [CRing R]")
    lines.append(f"    (invD : R) (hinv : invD * CRing.intCast {D} = 1) :")
    lines.append(f"    Pass5PassiveProg.accesses (Pass5PassiveProg.scaleOut invD prog5reg_t6_x17) = {t} ∧")
    lines.append("    ∀ x o r1 r2 r3 r4 : R,")
    lines.append(f"      Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut invD prog5reg_t6_x17) (o, r1, r2, r3, r4) =")
    lines.append(f"        (o + CRing.pow x {N}, r1, r2, r3, r4) :=")
    lines.append("  ⟨by rw [Pass5PassiveProg.scaleOut_accesses]; exact prog5reg_t6_x17_accesses,")
    lines.append(f"   fun x o r1 r2 r3 r4 => exec5Poly_certifies_monic prog5reg_t6_x17 {N} {D} prog5reg_t6_x17_cert invD hinv x o r1 r2 r3 r4⟩")
    lines.append("")
    lines.append("end CatalyticN9B")
    (LEAN_DIR / "FiveRegT6X17.lean").write_text("\n".join(lines) + "\n")

def emit_nonvacuity():
    # Compute concrete small good prime p and inverse invD mod p for every single one of the 7 theorems!
    entries = [
        ("prog6_d2_x9", "three_reg_6call_d2_x9", int(n8b["prog6_d2_x9"]["D"]), 7, 3),
        ("prog7_d2_x11", "three_reg_7call_d2_x11", int(n8b["prog7_d2_x11"]["D"]), 7, 3),
        ("prog8_d2_x13", "three_reg_8call_d2_x13", int(n8b["prog8_d2_x13"]["D"]), 11, 3),
        ("prog4reg_t6_x13", "four_reg_6call_x13", int(n9b["programs"]["prog4reg_t6_x13"]["D"]), 7, 4),
        ("prog4reg_t7_x15", "four_reg_7call_x15", int(n8b["prog4reg_t7_x15"]["D"]), 7, 4),
        ("prog4reg_t8_x19", "four_reg_8call_x19", int(n8b["prog4reg_t8_x19"]["D"]), 11, 4),
        ("prog5reg_t6_x17", "five_reg_6call_x17", int(n9b["programs"]["prog5reg_t6_x17"]["D"]), 11, 5),
    ]
    lines = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN9B.ThreeRegRecords",
        "import CatalyticN9B.FourRegT6X13",
        "import CatalyticN9B.FourRegT7X15",
        "import CatalyticN9B.FourRegT8X19",
        "import CatalyticN9B.FiveRegT6X17",
        "",
        "/-! # Non-Vacuity Witnesses (`0 ≠ 1` Concrete `ModP` Instantiations) -/",
        "",
        "namespace CatalyticN9B.NonVacuity",
        "",
    ]
    for pname, thm, D, p, r in entries:
        assert D % p != 0, f"{pname}: D divisible by {p}!"
        inv = pow(D % p, p - 2, p)
        assert (inv * (D % p)) % p == 1
        lines.append(f"theorem nonvac_{pname} :")
        lines.append(f"    (0 : ModP {p} (by decide)) ≠ (1 : ModP {p} (by decide)) ∧")
        lines.append(f"    ∃ invD : ModP {p} (by decide), invD * CRing.intCast {D} = 1 := by")
        lines.append(f"  refine ⟨ModP.zero_ne_one {p} (by decide), ⟨{inv}, by decide⟩, ?_⟩")
        lines.append(f"  exact ModP.mul_intCast_lit_eq_one ⟨{inv}, by decide⟩ {D} {D} rfl (by decide)")
        lines.append("")
    lines.append("end CatalyticN9B.NonVacuity")
    (LEAN_DIR / "NonVacuity.lean").write_text("\n".join(lines) + "\n")

def emit_root_and_audit():
    root = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN9B.CommRing",
        "import CatalyticN9B.Poly3",
        "import CatalyticN9B.Poly4",
        "import CatalyticN9B.Poly5",
        "import CatalyticN9B.Separations",
        "import CatalyticN9B.ThreeRegRecords",
        "import CatalyticN9B.FourRegT6X13",
        "import CatalyticN9B.FourRegT7X15",
        "import CatalyticN9B.FourRegT8X19",
        "import CatalyticN9B.FiveRegT6X17",
        "import CatalyticN9B.NonVacuity",
    ]
    (LEAN_ROOT / "CatalyticN9B.lean").write_text("\n".join(root) + "\n")

    audit = [
        "-- SPDX-License-Identifier: Apache-2.0",
        "import CatalyticN9B",
        "",
        "/-!",
        "# Formal Axiom Audit (`AxiomAudit.lean`)",
        "",
        "Prints the exact Lean 4.35.0 kernel axiom dependencies of EVERY main theorem in `CatalyticN9B`.",
        "Every single theorem MUST depend ONLY on subsets of `{propext, Classical.choice, Quot.sound}`",
        "(ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO custom axioms).",
        "-/",
        "",
        "-- 3-register d=2 world record & companions (full CRing execution soundness)",
        "#print axioms CatalyticN9B.three_reg_6call_d2_x9",
        "#print axioms CatalyticN9B.three_reg_7call_d2_x11",
        "#print axioms CatalyticN9B.three_reg_8call_d2_x13",
        "#print axioms CatalyticN9B.prog6_d2_x9_accesses",
        "#print axioms CatalyticN9B.prog7_d2_x11_accesses",
        "#print axioms CatalyticN9B.prog8_d2_x13_accesses",
        "",
        "-- 4-register world records & Donahue Remark 5.5 refutation (full CRing execution soundness)",
        "#print axioms CatalyticN9B.four_reg_6call_x13",
        "#print axioms CatalyticN9B.four_reg_7call_x15",
        "#print axioms CatalyticN9B.four_reg_8call_x19",
        "#print axioms CatalyticN9B.prog4reg_t6_x13_accesses",
        "#print axioms CatalyticN9B.prog4reg_t7_x15_accesses",
        "#print axioms CatalyticN9B.prog4reg_t8_x19_accesses",
        "",
        "-- 5-register Iterated Strang Chain (full CRing execution soundness)",
        "#print axioms CatalyticN9B.five_reg_6call_x17",
        "#print axioms CatalyticN9B.prog5reg_t6_x17_accesses",
        "",
        "-- Exact Nat exponent separation, global optimality, & slope obstruction theorems",
        "#print axioms CatalyticN9B.r4_t6_world_record_beat",
        "#print axioms CatalyticN9B.r4_slope3_global_optimality",
        "#print axioms CatalyticN9B.r4_world_record_beat",
        "#print axioms CatalyticN9B.r4_slope3_ge8_optimality",
        "#print axioms CatalyticN9B.matrix_pow_m4_world_record_beat",
        "#print axioms CatalyticN9B.r5_slope4_ge6_obstruction",
        "#print axioms CatalyticN9B.r6_slope5_ge5_obstruction",
        "",
        "-- Non-vacuity 0 ≠ 1 ModP witnesses",
        "#print axioms CatalyticN9B.NonVacuity.nonvac_prog8_d2_x13",
        "#print axioms CatalyticN9B.NonVacuity.nonvac_prog4reg_t6_x13",
        "#print axioms CatalyticN9B.NonVacuity.nonvac_prog4reg_t7_x15",
        "#print axioms CatalyticN9B.NonVacuity.nonvac_prog4reg_t8_x19",
        "#print axioms CatalyticN9B.NonVacuity.nonvac_prog5reg_t6_x17",
    ]
    (LEAN_ROOT / "AxiomAudit.lean").write_text("\n".join(audit) + "\n")

if __name__ == "__main__":
    emit_three_reg()
    emit_four_reg_t6()
    emit_four_reg_n8b("prog4reg_t7_x15", "FourRegT7X15", "four_reg_7call_x15", 65536)
    emit_four_reg_n8b("prog4reg_t8_x19", "FourRegT8X19", "four_reg_8call_x19", 65536)
    emit_five_reg_t6()
    emit_nonvacuity()
    emit_root_and_audit()
    print("Emitted all Lean 4.35.0 modules cleanly!")
