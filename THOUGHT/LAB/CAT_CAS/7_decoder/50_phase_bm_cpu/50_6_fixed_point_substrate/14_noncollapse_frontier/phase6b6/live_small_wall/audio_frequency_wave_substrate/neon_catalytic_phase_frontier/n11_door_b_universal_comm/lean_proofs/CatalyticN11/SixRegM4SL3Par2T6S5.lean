-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.SixRegM4SL3Par2T6States
import CatalyticN11.SixRegM4SL3Par2T6S5C0
import CatalyticN11.SixRegM4SL3Par2T6S5C1
import CatalyticN11.SixRegM4SL3Par2T6S5C2
import CatalyticN11.SixRegM4SL3Par2T6S5C3
import CatalyticN11.SixRegM4SL3Par2T6S5C4

/-! Step `5` combiner for `prog6reg_m4_sl3_par2_t6_x15` (pure `Poly6.add` over `5` independent delta chunks). -/

namespace CatalyticN11.SL3Par2T6

private def pre5 : List Pass6PassiveInstr := [.addWorkR4 [(2, 0, 0, 7), (1, 1, 0, -4)], .addWorkR5 [(2, 0, 0, 0, 1), (1, 1, 0, 0, 2), (1, 0, 1, 0, -3)]]
private def post5 : List Pass6PassiveInstr := [.addWorkR4 [(2, 0, 0, 7), (1, 1, 0, -4)], .addWorkR5 [(2, 0, 0, 0, 1), (1, 1, 0, 0, 2), (1, 0, 1, 0, -3)], .addWorkR2 (-1) 1, .addWorkR3 [(1, 0, (-1))], .addInputR1 (-6), .addWorkR2 1 1, .addWorkR3 [(1, 0, 1)]]

def step5 : List Pass6PassiveInstr :=
  pre5 ++ [.addOut f_s5_c0] ++ [.addOut f_s5_c1] ++ [.addOut f_s5_c2] ++ [.addOut f_s5_c3] ++ [.addOut f_s5_c4] ++ post5

private theorem hpre5 :
    exec6PolyAux pre5 ([], ws5_1, ws5_2, ws5_3, ws5_4, ws5_5) =
      ([], wp5_1, wp5_2, wp5_3, wp5_4, wp5_5) := rfl

private theorem hpost5 :
    exec6PolyAux post5 ([], wp5_1, wp5_2, wp5_3, wp5_4, wp5_5) =
      ([], ws6_1, ws6_2, ws6_3, ws6_4, ws6_5) := rfl

set_option maxRecDepth 262144 in
set_option maxHeartbeats 16000000 in
private theorem hsum5 : Poly6.add (Poly6.add (Poly6.add (Poly6.add (Poly6.add (st5_o) d_s5_c0) d_s5_c1) d_s5_c2) d_s5_c3) d_s5_c4 = st6_o := rfl

theorem hstep5 : exec6PolyAux step5 bst5 = bst6 := by
  unfold step5 bst5 bst6
  repeat rw [exec6PolyAux_append]
  rw [exec6PolyAux_workOnly pre5 rfl st5_o _ _ _ _ _ _ _ _ _ _ hpre5]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd5_0]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd5_1]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd5_2]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd5_3]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd5_4]
  rw [hsum5]
  exact exec6PolyAux_workOnly post5 rfl st6_o _ _ _ _ _ _ _ _ _ _ hpost5

end CatalyticN11.SL3Par2T6
