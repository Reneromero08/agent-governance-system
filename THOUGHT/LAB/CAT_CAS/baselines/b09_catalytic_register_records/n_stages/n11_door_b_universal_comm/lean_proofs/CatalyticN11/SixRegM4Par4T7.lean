-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.Poly6
import CatalyticN11.SixRegM4Par4T7S0
import CatalyticN11.SixRegM4Par4T7S1
import CatalyticN11.SixRegM4Par4T7S2
import CatalyticN11.SixRegM4Par4T7S3
import CatalyticN11.SixRegM4Par4T7S4
import CatalyticN11.SixRegM4Par4T7S5
import CatalyticN11.SixRegM4Par4T7S6

/-!
# Stage N11-B World Record: `prog6reg_m4_par4_t7_x21` (r=6, t=7, wt=(1,2,2,2,2) -> x^21, eps=0.639151 < 0.64, S(m)=2 m^4 + 5 m^2)

Exact integer denominator `D = 136000252170731520000000` (bad primes `[2, 3, 5, 11, 13]`).
Strictly inside Vinciguerra Def. 2.2 passive-output 6-register model; verified over arbitrary `CRing R`.
-/

namespace CatalyticN11

universe u

def prog6reg_m4_par4_t7_x21 : List Pass6PassiveInstr :=
  Par4T7.step0 ++ Par4T7.step1 ++ Par4T7.step2 ++ Par4T7.step3 ++ Par4T7.step4 ++ Par4T7.step5 ++ Par4T7.step6

theorem prog6reg_m4_par4_t7_x21_accesses : Pass6PassiveProg.accesses prog6reg_m4_par4_t7_x21 = 7 := rfl

private theorem prog6reg_m4_par4_t7_x21_cert :
    exec6Poly prog6reg_m4_par4_t7_x21 =
      ([(⟨21, 0, 0, 0, 0, 0⟩, 136000252170731520000000)], [(⟨0, 1, 0, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0, 0⟩, 1)],
       [(⟨0, 0, 0, 1, 0, 0⟩, 1)], [(⟨0, 0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 0, 1⟩, 1)]) := by
  change exec6PolyAux (Par4T7.step0 ++ Par4T7.step1 ++ Par4T7.step2 ++ Par4T7.step3 ++ Par4T7.step4 ++ Par4T7.step5 ++ Par4T7.step6) Par4T7.bst0 = Par4T7.bst7
  repeat rw [exec6PolyAux_append]
  rw [Par4T7.hstep0, Par4T7.hstep1, Par4T7.hstep2, Par4T7.hstep3, Par4T7.hstep4, Par4T7.hstep5, Par4T7.hstep6]

theorem six_reg_m4_par4_7call_x21 {R : Type u} [CRing R]
    (invD : R) (hinv : invD * CRing.intCast 136000252170731520000000 = 1) :
    Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut invD prog6reg_m4_par4_t7_x21) = 7 ∧
    ∀ x o r1 r2 r3 r4 r5 : R,
      Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut invD prog6reg_m4_par4_t7_x21) (o, r1, r2, r3, r4, r5) =
        (o + CRing.pow x 21, r1, r2, r3, r4, r5) :=
  ⟨by rw [Pass6PassiveProg.scaleOut_accesses]; exact prog6reg_m4_par4_t7_x21_accesses,
   fun x o r1 r2 r3 r4 r5 => exec6Poly_certifies_monic prog6reg_m4_par4_t7_x21 21 136000252170731520000000 prog6reg_m4_par4_t7_x21_cert invD hinv x o r1 r2 r3 r4 r5⟩

end CatalyticN11
