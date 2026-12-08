-- SPDX-License-Identifier: Apache-2.0
import CatalyticN9B

/-!
# Formal Axiom Audit (`AxiomAudit.lean`)

Prints the exact Lean 4.35.0 kernel axiom dependencies of EVERY main theorem in `CatalyticN9B`.
Every single theorem MUST depend ONLY on subsets of `{propext, Classical.choice, Quot.sound}`
(ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO custom axioms).
-/

-- 3-register d=2 world record & companions (full CRing execution soundness)
#print axioms CatalyticN9B.three_reg_6call_d2_x9
#print axioms CatalyticN9B.three_reg_7call_d2_x11
#print axioms CatalyticN9B.three_reg_8call_d2_x13
#print axioms CatalyticN9B.prog6_d2_x9_accesses
#print axioms CatalyticN9B.prog7_d2_x11_accesses
#print axioms CatalyticN9B.prog8_d2_x13_accesses

-- 4-register world records & Donahue Remark 5.5 refutation (full CRing execution soundness)
#print axioms CatalyticN9B.four_reg_6call_x13
#print axioms CatalyticN9B.four_reg_7call_x15
#print axioms CatalyticN9B.four_reg_8call_x19
#print axioms CatalyticN9B.prog4reg_t6_x13_accesses
#print axioms CatalyticN9B.prog4reg_t7_x15_accesses
#print axioms CatalyticN9B.prog4reg_t8_x19_accesses

-- 5-register Iterated Strang Chain (full CRing execution soundness)
#print axioms CatalyticN9B.five_reg_6call_x17
#print axioms CatalyticN9B.prog5reg_t6_x17_accesses

-- Exact Nat exponent separation, global optimality, & slope obstruction theorems
#print axioms CatalyticN9B.r4_t6_world_record_beat
#print axioms CatalyticN9B.r4_slope3_global_optimality
#print axioms CatalyticN9B.r4_world_record_beat
#print axioms CatalyticN9B.r4_slope3_ge8_optimality
#print axioms CatalyticN9B.matrix_pow_m4_world_record_beat
#print axioms CatalyticN9B.r5_slope4_ge6_obstruction
#print axioms CatalyticN9B.r6_slope5_ge5_obstruction

-- Non-vacuity 0 ≠ 1 ModP witnesses
#print axioms CatalyticN9B.NonVacuity.nonvac_prog8_d2_x13
#print axioms CatalyticN9B.NonVacuity.nonvac_prog4reg_t6_x13
#print axioms CatalyticN9B.NonVacuity.nonvac_prog4reg_t7_x15
#print axioms CatalyticN9B.NonVacuity.nonvac_prog4reg_t8_x19
#print axioms CatalyticN9B.NonVacuity.nonvac_prog5reg_t6_x17
