-- SPDX-License-Identifier: Apache-2.0
import CatalyticN9B.ThreeRegRecords
import CatalyticN9B.FourRegT6X13
import CatalyticN9B.FourRegT7X15
import CatalyticN9B.FourRegT8X19
import CatalyticN9B.FiveRegT6X17

/-! # Non-Vacuity Witnesses (`0 ≠ 1` Concrete `ModP` Instantiations) -/

namespace CatalyticN9B.NonVacuity

theorem nonvac_prog6_d2_x9 :
    (0 : ModP 7 (by decide)) ≠ (1 : ModP 7 (by decide)) ∧
    ∃ invD : ModP 7 (by decide), invD * CRing.intCast 715671450000 = 1 := by
  refine ⟨ModP.zero_ne_one 7 (by decide), ⟨5, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨5, by decide⟩ 715671450000 715671450000 rfl (by decide)

theorem nonvac_prog7_d2_x11 :
    (0 : ModP 7 (by decide)) ≠ (1 : ModP 7 (by decide)) ∧
    ∃ invD : ModP 7 (by decide), invD * CRing.intCast 48908137018215024000 = 1 := by
  refine ⟨ModP.zero_ne_one 7 (by decide), ⟨5, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨5, by decide⟩ 48908137018215024000 48908137018215024000 rfl (by decide)

theorem nonvac_prog8_d2_x13 :
    (0 : ModP 11 (by decide)) ≠ (1 : ModP 11 (by decide)) ∧
    ∃ invD : ModP 11 (by decide), invD * CRing.intCast 899016088645559943087737664978000000 = 1 := by
  refine ⟨ModP.zero_ne_one 11 (by decide), ⟨10, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨10, by decide⟩ 899016088645559943087737664978000000 899016088645559943087737664978000000 rfl (by decide)

theorem nonvac_prog4reg_t6_x13 :
    (0 : ModP 7 (by decide)) ≠ (1 : ModP 7 (by decide)) ∧
    ∃ invD : ModP 7 (by decide), invD * CRing.intCast 2451645281953125000 = 1 := by
  refine ⟨ModP.zero_ne_one 7 (by decide), ⟨1, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨1, by decide⟩ 2451645281953125000 2451645281953125000 rfl (by decide)

theorem nonvac_prog4reg_t7_x15 :
    (0 : ModP 7 (by decide)) ≠ (1 : ModP 7 (by decide)) ∧
    ∃ invD : ModP 7 (by decide), invD * CRing.intCast 76141784106405198676454682464112871797782008642475047041284213470643741739242787976088880000000 = 1 := by
  refine ⟨ModP.zero_ne_one 7 (by decide), ⟨4, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨4, by decide⟩ 76141784106405198676454682464112871797782008642475047041284213470643741739242787976088880000000 76141784106405198676454682464112871797782008642475047041284213470643741739242787976088880000000 rfl (by decide)

theorem nonvac_prog4reg_t8_x19 :
    (0 : ModP 11 (by decide)) ≠ (1 : ModP 11 (by decide)) ∧
    ∃ invD : ModP 11 (by decide), invD * CRing.intCast 262806297047641115932726316444881489095881475235912514295008744392678783776144064943157633641029981688139364646878591852944870334619712460800 = 1 := by
  refine ⟨ModP.zero_ne_one 11 (by decide), ⟨8, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨8, by decide⟩ 262806297047641115932726316444881489095881475235912514295008744392678783776144064943157633641029981688139364646878591852944870334619712460800 262806297047641115932726316444881489095881475235912514295008744392678783776144064943157633641029981688139364646878591852944870334619712460800 rfl (by decide)

theorem nonvac_prog5reg_t6_x17 :
    (0 : ModP 11 (by decide)) ≠ (1 : ModP 11 (by decide)) ∧
    ∃ invD : ModP 11 (by decide), invD * CRing.intCast 1872381094133760000000000000 = 1 := by
  refine ⟨ModP.zero_ne_one 11 (by decide), ⟨1, by decide⟩, ?_⟩
  exact ModP.mul_intCast_lit_eq_one ⟨1, by decide⟩ 1872381094133760000000000000 1872381094133760000000000000 rfl (by decide)

end CatalyticN9B.NonVacuity
