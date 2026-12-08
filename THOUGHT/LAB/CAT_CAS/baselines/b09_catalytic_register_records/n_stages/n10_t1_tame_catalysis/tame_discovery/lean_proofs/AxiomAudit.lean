-- SPDX-License-Identifier: Apache-2.0
import CatalyticT1

/-!
# Formal Axiom Audit (`AxiomAudit.lean`)

Prints the exact Lean 4.35.0 kernel axiom dependencies of EVERY main theorem in `CatalyticT1`.
Every theorem MUST depend ONLY on subsets of `{propext, Classical.choice, Quot.sound}`
(ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO custom axioms).
-/

#print axioms CatalyticT1.four_reg_m4_sl2_6call_x11
#print axioms CatalyticT1.prog4reg_m4_sl2_t6_x11_accesses
#print axioms CatalyticT1.five_reg_m4_par_6call_x13
#print axioms CatalyticT1.prog5reg_m4_par_t6_x13_accesses
#print axioms CatalyticT1.five_reg_m4_sl3_6call_x13
#print axioms CatalyticT1.prog5reg_m4_sl3_t6_x13_accesses
#print axioms CatalyticT1.five_reg_m4_par_8call_x23
#print axioms CatalyticT1.prog5reg_m4_par_t8_x23_accesses
#print axioms CatalyticT1.m4_r4_sl2_beats_n8b
#print axioms CatalyticT1.m4_r5_beats_vinc_m6_and_n8b
#print axioms CatalyticT1.m4_r5_par_t8_world_record
#print axioms CatalyticT1.m4_r6_par_t7_separation
#print axioms CatalyticT1.m4_scalar_count_beats_vinc_m6
#print axioms CatalyticT1.NonVacuity.nonvac_prog4reg_m4_sl2_t6_x11
#print axioms CatalyticT1.NonVacuity.nonvac_prog5reg_m4_par_t6_x13
#print axioms CatalyticT1.NonVacuity.nonvac_prog5reg_m4_sl3_t6_x13
#print axioms CatalyticT1.NonVacuity.nonvac_prog5reg_m4_par_t8_x23
