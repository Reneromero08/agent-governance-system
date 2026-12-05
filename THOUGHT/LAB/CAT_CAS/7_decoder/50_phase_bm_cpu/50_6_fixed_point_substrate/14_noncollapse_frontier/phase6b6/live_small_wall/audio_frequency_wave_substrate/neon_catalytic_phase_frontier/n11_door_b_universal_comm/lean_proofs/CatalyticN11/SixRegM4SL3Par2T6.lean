-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.Poly6
import CatalyticN11.SixRegM4SL3Par2T6S0
import CatalyticN11.SixRegM4SL3Par2T6S1
import CatalyticN11.SixRegM4SL3Par2T6S2
import CatalyticN11.SixRegM4SL3Par2T6S3
import CatalyticN11.SixRegM4SL3Par2T6S4
import CatalyticN11.SixRegM4SL3Par2T6S5

/-!
# Stage N11-B World Record: `prog6reg_m4_sl3_par2_t6_x15` (r=6, t=6, wt=(1,1,1,2,2) -> x^15, eps=0.661642 < 2/3, S(m)=m^4 + 6 m^2)

Exact integer denominator `D = 37661608293433344000` (bad primes `[2, 3, 5, 11]`).
Strictly inside Vinciguerra Def. 2.2 passive-output 6-register model; verified over arbitrary `CRing R`.
-/

namespace CatalyticN11

universe u

def prog6reg_m4_sl3_par2_t6_x15 : List Pass6PassiveInstr :=
  SL3Par2T6.step0 ++ SL3Par2T6.step1 ++ SL3Par2T6.step2 ++ SL3Par2T6.step3 ++ SL3Par2T6.step4 ++ SL3Par2T6.step5

theorem prog6reg_m4_sl3_par2_t6_x15_accesses : Pass6PassiveProg.accesses prog6reg_m4_sl3_par2_t6_x15 = 6 := rfl

private theorem prog6reg_m4_sl3_par2_t6_x15_cert :
    exec6Poly prog6reg_m4_sl3_par2_t6_x15 =
      ([(⟨15, 0, 0, 0, 0, 0⟩, 37661608293433344000)], [(⟨0, 1, 0, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0, 0⟩, 1)],
       [(⟨0, 0, 0, 1, 0, 0⟩, 1)], [(⟨0, 0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 0, 1⟩, 1)]) := by
  change exec6PolyAux (SL3Par2T6.step0 ++ SL3Par2T6.step1 ++ SL3Par2T6.step2 ++ SL3Par2T6.step3 ++ SL3Par2T6.step4 ++ SL3Par2T6.step5) SL3Par2T6.bst0 = SL3Par2T6.bst6
  repeat rw [exec6PolyAux_append]
  rw [SL3Par2T6.hstep0, SL3Par2T6.hstep1, SL3Par2T6.hstep2, SL3Par2T6.hstep3, SL3Par2T6.hstep4, SL3Par2T6.hstep5]

theorem six_reg_m4_sl3_par2_6call_x15 {R : Type u} [CRing R]
    (invD : R) (hinv : invD * CRing.intCast 37661608293433344000 = 1) :
    Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut invD prog6reg_m4_sl3_par2_t6_x15) = 6 ∧
    ∀ x o r1 r2 r3 r4 r5 : R,
      Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut invD prog6reg_m4_sl3_par2_t6_x15) (o, r1, r2, r3, r4, r5) =
        (o + CRing.pow x 15, r1, r2, r3, r4, r5) :=
  ⟨by rw [Pass6PassiveProg.scaleOut_accesses]; exact prog6reg_m4_sl3_par2_t6_x15_accesses,
   fun x o r1 r2 r3 r4 r5 => exec6Poly_certifies_monic prog6reg_m4_sl3_par2_t6_x15 15 37661608293433344000 prog6reg_m4_sl3_par2_t6_x15_cert invD hinv x o r1 r2 r3 r4 r5⟩

end CatalyticN11
