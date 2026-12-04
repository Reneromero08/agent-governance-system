-- SPDX-License-Identifier: Apache-2.0
import CatalyticT1.FourRegM4SL2
import CatalyticT1.FiveRegM4ParT6
import CatalyticT1.FiveRegM4SL3T6
import CatalyticT1.FiveRegM4ParT8

/-! # Non-Vacuity Witnesses (`0 ≠ 1` Concrete `ModP` Instantiations for ALL 4 Records) -/

namespace CatalyticT1.NonVacuity

theorem nonvac_prog4reg_m4_sl2_t6_x11 :
    (0 : ModP 5 (by decide)) ≠ (1 : ModP 5 (by decide)) ∧
    ∃ invD : ModP 5 (by decide), invD * CRing.intCast 33251917824 = 1 := by
  refine ⟨ModP.zero_ne_one 5 (by decide), ⟨4, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨4, by decide⟩ 33251917824 33251917824 rfl (by decide)

theorem nonvac_prog5reg_m4_par_t6_x13 :
    (0 : ModP 11 (by decide)) ≠ (1 : ModP 11 (by decide)) ∧
    ∃ invD : ModP 11 (by decide), invD * CRing.intCast 309657600 = 1 := by
  refine ⟨ModP.zero_ne_one 11 (by decide), ⟨10, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨10, by decide⟩ 309657600 309657600 rfl (by decide)

theorem nonvac_prog5reg_m4_sl3_t6_x13 :
    (0 : ModP 7 (by decide)) ≠ (1 : ModP 7 (by decide)) ∧
    ∃ invD : ModP 7 (by decide), invD * CRing.intCast 2096053272576000 = 1 := by
  refine ⟨ModP.zero_ne_one 7 (by decide), ⟨5, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨5, by decide⟩ 2096053272576000 2096053272576000 rfl (by decide)

theorem nonvac_prog5reg_m4_par_t8_x23 :
    (0 : ModP 11 (by decide)) ≠ (1 : ModP 11 (by decide)) ∧
    ∃ invD : ModP 11 (by decide), invD * CRing.intCast 50260564573264281600000 = 1 := by
  refine ⟨ModP.zero_ne_one 11 (by decide), ⟨10, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨10, by decide⟩ 50260564573264281600000 50260564573264281600000 rfl (by decide)

end CatalyticT1.NonVacuity
