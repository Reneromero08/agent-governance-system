-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.SixRegM4SL2Par3T6States
import CatalyticN11.SixRegM4SL2Par3T6S4C0
import CatalyticN11.SixRegM4SL2Par3T6S4C1

/-! Step `4` combiner for `prog6reg_m4_sl2_par3_t6_x15` (pure `Poly6.add` over `2` independent delta chunks). -/

namespace CatalyticN11.SL2Par3T6

private def pre4 : List Pass6PassiveInstr := [.addWorkR3 [(2, 0, -4)], .addWorkR4 [(2, 0, 0, 2)], .addWorkR5 [(1, 1, 0, 0, 4)]]
private def post4 : List Pass6PassiveInstr := [.addWorkR3 [(2, 0, -4)], .addWorkR4 [(2, 0, 0, 2)], .addWorkR5 [(1, 1, 0, 0, 4)], .addWorkR2 (-3) 1, .addInputR1 1, .addWorkR2 3 1]

def step4 : List Pass6PassiveInstr :=
  pre4 ++ [.addOut f_s4_c0] ++ [.addOut f_s4_c1] ++ post4

private theorem hpre4 :
    exec6PolyAux pre4 ([], ws4_1, ws4_2, ws4_3, ws4_4, ws4_5) =
      ([], wp4_1, wp4_2, wp4_3, wp4_4, wp4_5) := rfl

private theorem hpost4 :
    exec6PolyAux post4 ([], wp4_1, wp4_2, wp4_3, wp4_4, wp4_5) =
      ([], ws5_1, ws5_2, ws5_3, ws5_4, ws5_5) := rfl

set_option maxRecDepth 262144 in
set_option maxHeartbeats 16000000 in
private theorem hsum4 : Poly6.add (Poly6.add (st4_o) d_s4_c0) d_s4_c1 = st5_o := rfl

theorem hstep4 : exec6PolyAux step4 bst4 = bst5 := by
  unfold step4 bst4 bst5
  repeat rw [exec6PolyAux_append]
  rw [exec6PolyAux_workOnly pre4 rfl st4_o _ _ _ _ _ _ _ _ _ _ hpre4]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd4_0]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd4_1]
  rw [hsum4]
  exact exec6PolyAux_workOnly post4 rfl st5_o _ _ _ _ _ _ _ _ _ _ hpost4

end CatalyticN11.SL2Par3T6
