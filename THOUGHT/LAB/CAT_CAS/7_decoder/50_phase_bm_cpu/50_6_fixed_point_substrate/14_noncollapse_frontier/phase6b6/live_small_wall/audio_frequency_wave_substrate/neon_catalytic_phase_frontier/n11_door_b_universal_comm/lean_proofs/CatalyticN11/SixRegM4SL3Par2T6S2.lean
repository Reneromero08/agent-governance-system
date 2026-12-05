-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.SixRegM4SL3Par2T6States
import CatalyticN11.SixRegM4SL3Par2T6S2C0
import CatalyticN11.SixRegM4SL3Par2T6S2C1
import CatalyticN11.SixRegM4SL3Par2T6S2C2

/-! Step `2` combiner for `prog6reg_m4_sl3_par2_t6_x15` (pure `Poly6.add` over `3` independent delta chunks). -/

namespace CatalyticN11.SL3Par2T6

private def pre2 : List Pass6PassiveInstr := [.addWorkR4 [(2, 0, 0, -3), (1, 1, 0, -4)], .addWorkR5 [(2, 0, 0, 0, 3), (1, 1, 0, 0, 2), (1, 0, 1, 0, -1)]]
private def post2 : List Pass6PassiveInstr := [.addWorkR4 [(2, 0, 0, -3), (1, 1, 0, -4)], .addWorkR5 [(2, 0, 0, 0, 3), (1, 1, 0, 0, 2), (1, 0, 1, 0, -1)], .addWorkR2 (-2) 1, .addWorkR3 [(1, 0, 1)], .addInputR1 2, .addWorkR2 2 1, .addWorkR3 [(1, 0, (-1))]]

def step2 : List Pass6PassiveInstr :=
  pre2 ++ [.addOut f_s2_c0] ++ [.addOut f_s2_c1] ++ [.addOut f_s2_c2] ++ post2

private theorem hpre2 :
    exec6PolyAux pre2 ([], ws2_1, ws2_2, ws2_3, ws2_4, ws2_5) =
      ([], wp2_1, wp2_2, wp2_3, wp2_4, wp2_5) := rfl

private theorem hpost2 :
    exec6PolyAux post2 ([], wp2_1, wp2_2, wp2_3, wp2_4, wp2_5) =
      ([], ws3_1, ws3_2, ws3_3, ws3_4, ws3_5) := rfl

set_option maxRecDepth 262144 in
set_option maxHeartbeats 16000000 in
private theorem hsum2 : Poly6.add (Poly6.add (Poly6.add (st2_o) d_s2_c0) d_s2_c1) d_s2_c2 = st3_o := rfl

theorem hstep2 : exec6PolyAux step2 bst2 = bst3 := by
  unfold step2 bst2 bst3
  repeat rw [exec6PolyAux_append]
  rw [exec6PolyAux_workOnly pre2 rfl st2_o _ _ _ _ _ _ _ _ _ _ hpre2]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd2_0]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd2_1]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd2_2]
  rw [hsum2]
  exact exec6PolyAux_workOnly post2 rfl st3_o _ _ _ _ _ _ _ _ _ _ hpost2

end CatalyticN11.SL3Par2T6
