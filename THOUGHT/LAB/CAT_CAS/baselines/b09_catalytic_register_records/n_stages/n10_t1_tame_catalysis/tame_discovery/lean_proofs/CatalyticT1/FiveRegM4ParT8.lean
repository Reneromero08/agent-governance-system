-- SPDX-License-Identifier: Apache-2.0
import CatalyticT1.Poly5
import CatalyticT1.FiveRegM4ParT8S0
import CatalyticT1.FiveRegM4ParT8S1
import CatalyticT1.FiveRegM4ParT8S2
import CatalyticT1.FiveRegM4ParT8S3
import CatalyticT1.FiveRegM4ParT8S4
import CatalyticT1.FiveRegM4ParT8S5
import CatalyticT1.FiveRegM4ParT8S6
import CatalyticT1.FiveRegM4ParT8S7

/-!
# Stage N10-T1 `r = 5` Graded-Triangular Weight-`(1,2,2,2)` Record:
`x^23 ∈ RP^{pass}_R(5, 8)` (`log_23 8 ≈ 0.663194 < 2/3`, `3/2 m^4 + 9/2 m^2` scalars!)

Minimal denominator `D = 50260564573264281600000 = 2^39 * 3^8 * 5^5 * 7^3 * 13` (exact bad primes `{2, 3, 5, 7, 13}`).
Dominates BOTH Vinciguerra's (`0.7124`) and Stage N9-B's (`0.6986`) `Θ(m^6)` records for all `m ≥ 3`
(and ties at `m = 2`, 42 vs 42 scalars, with strictly better exponent).
-/

namespace CatalyticT1

universe u

def prog5reg_m4_par_t8_x23 : List Pass5PassiveInstr :=
  ParT8.step0 ++ ParT8.step1 ++ ParT8.step2 ++ ParT8.step3 ++ ParT8.step4 ++ ParT8.step5 ++ ParT8.step6 ++ ParT8.step7

theorem prog5reg_m4_par_t8_x23_accesses : Pass5PassiveProg.accesses prog5reg_m4_par_t8_x23 = 8 := rfl

private theorem prog5reg_m4_par_t8_x23_cert :
    exec5Poly prog5reg_m4_par_t8_x23 =
      ([(⟨23, 0, 0, 0, 0⟩, 50260564573264281600000)], [(⟨0, 1, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0⟩, 1)],
       [(⟨0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 1⟩, 1)]) := by
  change exec5PolyAux (ParT8.step0 ++ ParT8.step1 ++ ParT8.step2 ++ ParT8.step3 ++ ParT8.step4 ++ ParT8.step5 ++ ParT8.step6 ++ ParT8.step7) ParT8.bst0 = ParT8.bst8
  repeat rw [exec5PolyAux_append]
  rw [ParT8.hstep0, ParT8.hstep1, ParT8.hstep2, ParT8.hstep3, ParT8.hstep4, ParT8.hstep5, ParT8.hstep6, ParT8.hstep7]

theorem five_reg_m4_par_8call_x23 {R : Type u} [CRing R]
    (invD : R) (hinv : invD * CRing.intCast 50260564573264281600000 = 1) :
    Pass5PassiveProg.accesses (Pass5PassiveProg.scaleOut invD prog5reg_m4_par_t8_x23) = 8 ∧
    ∀ x o r1 r2 r3 r4 : R,
      Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut invD prog5reg_m4_par_t8_x23) (o, r1, r2, r3, r4) =
        (o + CRing.pow x 23, r1, r2, r3, r4) :=
  ⟨by rw [Pass5PassiveProg.scaleOut_accesses]; exact prog5reg_m4_par_t8_x23_accesses,
   fun x o r1 r2 r3 r4 => exec5Poly_certifies_monic prog5reg_m4_par_t8_x23 23 50260564573264281600000 prog5reg_m4_par_t8_x23_cert invD hinv x o r1 r2 r3 r4⟩

end CatalyticT1
