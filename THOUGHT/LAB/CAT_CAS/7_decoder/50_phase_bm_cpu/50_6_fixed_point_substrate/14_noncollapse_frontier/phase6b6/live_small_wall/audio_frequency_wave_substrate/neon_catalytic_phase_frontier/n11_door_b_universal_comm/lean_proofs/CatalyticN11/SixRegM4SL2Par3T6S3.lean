-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.SixRegM4SL2Par3T6States
import CatalyticN11.SixRegM4SL2Par3T6S3C0
import CatalyticN11.SixRegM4SL2Par3T6S3C1

/-! Step `3` combiner for `prog6reg_m4_sl2_par3_t6_x15` (pure `Poly6.add` over `2` independent delta chunks). -/

namespace CatalyticN11.SL2Par3T6

private def pre3 : List Pass6PassiveInstr := [.addWorkR3 [(2, 0, -1), (1, 1, 4)], .addWorkR4 [(2, 0, 0, -3), (1, 1, 0, 2)], .addWorkR5 [(2, 0, 0, 0, -1), (1, 1, 0, 0, -4)]]
private def post3 : List Pass6PassiveInstr := [.addWorkR3 [(2, 0, -1), (1, 1, 4)], .addWorkR4 [(2, 0, 0, -3), (1, 1, 0, 2)], .addWorkR5 [(2, 0, 0, 0, -1), (1, 1, 0, 0, -4)], .addWorkR2 2 1, .addInputR1 1, .addWorkR2 (-2) 1]

def step3 : List Pass6PassiveInstr :=
  pre3 ++ [.addOut f_s3_c0] ++ [.addOut f_s3_c1] ++ post3

private theorem hpre3 :
    exec6PolyAux pre3 ([], ws3_1, ws3_2, ws3_3, ws3_4, ws3_5) =
      ([], wp3_1, wp3_2, wp3_3, wp3_4, wp3_5) := rfl

private theorem hpost3 :
    exec6PolyAux post3 ([], wp3_1, wp3_2, wp3_3, wp3_4, wp3_5) =
      ([], ws4_1, ws4_2, ws4_3, ws4_4, ws4_5) := rfl

set_option maxRecDepth 262144 in
set_option maxHeartbeats 16000000 in
private theorem hsum3 : Poly6.add (Poly6.add (st3_o) d_s3_c0) d_s3_c1 = st4_o := rfl

theorem hstep3 : exec6PolyAux step3 bst3 = bst4 := by
  unfold step3 bst3 bst4
  repeat rw [exec6PolyAux_append]
  rw [exec6PolyAux_workOnly pre3 rfl st3_o _ _ _ _ _ _ _ _ _ _ hpre3]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd3_0]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd3_1]
  rw [hsum3]
  exact exec6PolyAux_workOnly post3 rfl st4_o _ _ _ _ _ _ _ _ _ _ hpost3

end CatalyticN11.SL2Par3T6
