-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.Poly6
import CatalyticN11.SixRegM4SL2Par3T6S0
import CatalyticN11.SixRegM4SL2Par3T6S1
import CatalyticN11.SixRegM4SL2Par3T6S2
import CatalyticN11.SixRegM4SL2Par3T6S3
import CatalyticN11.SixRegM4SL2Par3T6S4
import CatalyticN11.SixRegM4SL2Par3T6S5

/-!
# Stage N11-B World Record: `prog6reg_m4_sl2_par3_t6_x15` (r=6, t=6, wt=(1,1,2,2,2) -> x^15, eps=0.661642 < 2/3, S(m)=3/2 m^4 + 11/2 m^2)

Exact integer denominator `D = 42268920643584` (bad primes `[2, 3]`).
Strictly inside Vinciguerra Def. 2.2 passive-output 6-register model; verified over arbitrary `CRing R`.
-/

namespace CatalyticN11

universe u

def prog6reg_m4_sl2_par3_t6_x15 : List Pass6PassiveInstr :=
  SL2Par3T6.step0 ++ SL2Par3T6.step1 ++ SL2Par3T6.step2 ++ SL2Par3T6.step3 ++ SL2Par3T6.step4 ++ SL2Par3T6.step5

theorem prog6reg_m4_sl2_par3_t6_x15_accesses : Pass6PassiveProg.accesses prog6reg_m4_sl2_par3_t6_x15 = 6 := rfl

private theorem prog6reg_m4_sl2_par3_t6_x15_cert :
    exec6Poly prog6reg_m4_sl2_par3_t6_x15 =
      ([(⟨15, 0, 0, 0, 0, 0⟩, 42268920643584)], [(⟨0, 1, 0, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0, 0⟩, 1)],
       [(⟨0, 0, 0, 1, 0, 0⟩, 1)], [(⟨0, 0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 0, 1⟩, 1)]) := by
  change exec6PolyAux (SL2Par3T6.step0 ++ SL2Par3T6.step1 ++ SL2Par3T6.step2 ++ SL2Par3T6.step3 ++ SL2Par3T6.step4 ++ SL2Par3T6.step5) SL2Par3T6.bst0 = SL2Par3T6.bst6
  repeat rw [exec6PolyAux_append]
  rw [SL2Par3T6.hstep0, SL2Par3T6.hstep1, SL2Par3T6.hstep2, SL2Par3T6.hstep3, SL2Par3T6.hstep4, SL2Par3T6.hstep5]

theorem six_reg_m4_sl2_par3_6call_x15 {R : Type u} [CRing R]
    (invD : R) (hinv : invD * CRing.intCast 42268920643584 = 1) :
    Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut invD prog6reg_m4_sl2_par3_t6_x15) = 6 ∧
    ∀ x o r1 r2 r3 r4 r5 : R,
      Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut invD prog6reg_m4_sl2_par3_t6_x15) (o, r1, r2, r3, r4, r5) =
        (o + CRing.pow x 15, r1, r2, r3, r4, r5) :=
  ⟨by rw [Pass6PassiveProg.scaleOut_accesses]; exact prog6reg_m4_sl2_par3_t6_x15_accesses,
   fun x o r1 r2 r3 r4 r5 => exec6Poly_certifies_monic prog6reg_m4_sl2_par3_t6_x15 15 42268920643584 prog6reg_m4_sl2_par3_t6_x15_cert invD hinv x o r1 r2 r3 r4 r5⟩

end CatalyticN11
