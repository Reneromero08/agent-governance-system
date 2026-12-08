-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.SixRegM4SL3Par2T6States
import CatalyticN11.SixRegM4SL3Par2T6S1C0
import CatalyticN11.SixRegM4SL3Par2T6S1C1
import CatalyticN11.SixRegM4SL3Par2T6S1C2
import CatalyticN11.SixRegM4SL3Par2T6S1C3

/-! Step `1` combiner for `prog6reg_m4_sl3_par2_t6_x15` (pure `Poly6.add` over `4` independent delta chunks). -/

namespace CatalyticN11.SL3Par2T6

private def pre1 : List Pass6PassiveInstr := [.addWorkR4 [(2, 0, 0, -4), (1, 1, 0, 8)], .addWorkR5 [(2, 0, 0, 0, -4), (1, 1, 0, 0, -4), (1, 0, 1, 0, 4)]]
private def post1 : List Pass6PassiveInstr := [.addWorkR4 [(2, 0, 0, -4), (1, 1, 0, 8)], .addWorkR5 [(2, 0, 0, 0, -4), (1, 1, 0, 0, -4), (1, 0, 1, 0, 4)], .addWorkR2 2 1, .addWorkR3 [(1, 0, (-2))], .addInputR1 1, .addWorkR2 (-2) 1, .addWorkR3 [(1, 0, 2)]]

def step1 : List Pass6PassiveInstr :=
  pre1 ++ [.addOut f_s1_c0] ++ [.addOut f_s1_c1] ++ [.addOut f_s1_c2] ++ [.addOut f_s1_c3] ++ post1

private theorem hpre1 :
    exec6PolyAux pre1 ([], ws1_1, ws1_2, ws1_3, ws1_4, ws1_5) =
      ([], wp1_1, wp1_2, wp1_3, wp1_4, wp1_5) := rfl

private theorem hpost1 :
    exec6PolyAux post1 ([], wp1_1, wp1_2, wp1_3, wp1_4, wp1_5) =
      ([], ws2_1, ws2_2, ws2_3, ws2_4, ws2_5) := rfl

set_option maxRecDepth 262144 in
set_option maxHeartbeats 16000000 in
private theorem hsum1 : Poly6.add (Poly6.add (Poly6.add (Poly6.add (st1_o) d_s1_c0) d_s1_c1) d_s1_c2) d_s1_c3 = st2_o := rfl

theorem hstep1 : exec6PolyAux step1 bst1 = bst2 := by
  unfold step1 bst1 bst2
  repeat rw [exec6PolyAux_append]
  rw [exec6PolyAux_workOnly pre1 rfl st1_o _ _ _ _ _ _ _ _ _ _ hpre1]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd1_0]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd1_1]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd1_2]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd1_3]
  rw [hsum1]
  exact exec6PolyAux_workOnly post1 rfl st2_o _ _ _ _ _ _ _ _ _ _ hpost1

end CatalyticN11.SL3Par2T6
