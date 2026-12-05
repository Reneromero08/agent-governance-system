-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.SixRegM4SL2Par3T6
import CatalyticN11.SixRegM4SL3Par2T6
import CatalyticN11.SixRegM4Par4T7

/-! Concrete `ModP p hp` non-vacuity witnesses proving each theorem's `invD` hypothesis is inhabited. -/

namespace CatalyticN11.NonVacuity

private theorem hp_prog6reg_m4_sl2_par3_t6_x15 : 1 < 5 := by decide
theorem nonvac_prog6reg_m4_sl2_par3_t6_x15 :
    ∃ (u : ModP 5 hp_prog6reg_m4_sl2_par3_t6_x15),
      (0 : ModP 5 hp_prog6reg_m4_sl2_par3_t6_x15) ≠ 1 ∧
      Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut u prog6reg_m4_sl2_par3_t6_x15) = 6 ∧
      ∀ x o r1 r2 r3 r4 r5 : ModP 5 hp_prog6reg_m4_sl2_par3_t6_x15,
        Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut u prog6reg_m4_sl2_par3_t6_x15) (o, r1, r2, r3, r4, r5) =
          (o + CRing.pow x 15, r1, r2, r3, r4, r5) := by
  let u : ModP 5 hp_prog6reg_m4_sl2_par3_t6_x15 := ⟨4, by decide⟩
  refine ⟨u, ModP.zero_ne_one 5 hp_prog6reg_m4_sl2_par3_t6_x15, ?_⟩
  have hinv : u * CRing.intCast (42268920643584 : Int) = 1 :=
    ModP.mul_intCast_lit_eq_one u 42268920643584 (42268920643584 : Int) rfl (by decide)
  exact six_reg_m4_sl2_par3_6call_x15 u hinv

private theorem hp_prog6reg_m4_sl3_par2_t6_x15 : 1 < 7 := by decide
theorem nonvac_prog6reg_m4_sl3_par2_t6_x15 :
    ∃ (u : ModP 7 hp_prog6reg_m4_sl3_par2_t6_x15),
      (0 : ModP 7 hp_prog6reg_m4_sl3_par2_t6_x15) ≠ 1 ∧
      Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut u prog6reg_m4_sl3_par2_t6_x15) = 6 ∧
      ∀ x o r1 r2 r3 r4 r5 : ModP 7 hp_prog6reg_m4_sl3_par2_t6_x15,
        Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut u prog6reg_m4_sl3_par2_t6_x15) (o, r1, r2, r3, r4, r5) =
          (o + CRing.pow x 15, r1, r2, r3, r4, r5) := by
  let u : ModP 7 hp_prog6reg_m4_sl3_par2_t6_x15 := ⟨2, by decide⟩
  refine ⟨u, ModP.zero_ne_one 7 hp_prog6reg_m4_sl3_par2_t6_x15, ?_⟩
  have hinv : u * CRing.intCast (37661608293433344000 : Int) = 1 :=
    ModP.mul_intCast_lit_eq_one u 37661608293433344000 (37661608293433344000 : Int) rfl (by decide)
  exact six_reg_m4_sl3_par2_6call_x15 u hinv

private theorem hp_prog6reg_m4_par4_t7_x21 : 1 < 7 := by decide
theorem nonvac_prog6reg_m4_par4_t7_x21 :
    ∃ (u : ModP 7 hp_prog6reg_m4_par4_t7_x21),
      (0 : ModP 7 hp_prog6reg_m4_par4_t7_x21) ≠ 1 ∧
      Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut u prog6reg_m4_par4_t7_x21) = 7 ∧
      ∀ x o r1 r2 r3 r4 r5 : ModP 7 hp_prog6reg_m4_par4_t7_x21,
        Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut u prog6reg_m4_par4_t7_x21) (o, r1, r2, r3, r4, r5) =
          (o + CRing.pow x 21, r1, r2, r3, r4, r5) := by
  let u : ModP 7 hp_prog6reg_m4_par4_t7_x21 := ⟨3, by decide⟩
  refine ⟨u, ModP.zero_ne_one 7 hp_prog6reg_m4_par4_t7_x21, ?_⟩
  have hinv : u * CRing.intCast (136000252170731520000000 : Int) = 1 :=
    ModP.mul_intCast_lit_eq_one u 136000252170731520000000 (136000252170731520000000 : Int) rfl (by decide)
  exact six_reg_m4_par4_7call_x21 u hinv

end CatalyticN11.NonVacuity
