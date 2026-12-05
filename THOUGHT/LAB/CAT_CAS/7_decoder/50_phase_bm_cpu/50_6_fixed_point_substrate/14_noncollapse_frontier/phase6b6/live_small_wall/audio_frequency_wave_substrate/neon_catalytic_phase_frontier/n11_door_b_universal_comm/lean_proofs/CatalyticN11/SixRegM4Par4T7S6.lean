-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.SixRegM4Par4T7States
import CatalyticN11.SixRegM4Par4T7S6C0
import CatalyticN11.SixRegM4Par4T7S6C1
import CatalyticN11.SixRegM4Par4T7S6C2
import CatalyticN11.SixRegM4Par4T7S6C3
import CatalyticN11.SixRegM4Par4T7S6C4

/-! Step `6` combiner for `prog6reg_m4_par4_t7_x21` (pure `Poly6.add` over `5` independent delta chunks). -/

namespace CatalyticN11.Par4T7

private def pre6 : List Pass6PassiveInstr := [.addWorkR2 1 2, .addWorkR3 [(2, 0, 1)], .addWorkR4 [(2, 0, 0, (-1))], .addWorkR5 [(2, 0, 0, 0, 0)]]
private def post6 : List Pass6PassiveInstr := [.addWorkR2 1 2, .addWorkR3 [(2, 0, 1)], .addWorkR4 [(2, 0, 0, (-1))], .addWorkR5 [(2, 0, 0, 0, 0)], .addInputR1 (-6)]

def step6 : List Pass6PassiveInstr :=
  pre6 ++ [.addOut f_s6_c0] ++ [.addOut f_s6_c1] ++ [.addOut f_s6_c2] ++ [.addOut f_s6_c3] ++ [.addOut f_s6_c4] ++ post6

private theorem hpre6 :
    exec6PolyAux pre6 ([], ws6_1, ws6_2, ws6_3, ws6_4, ws6_5) =
      ([], wp6_1, wp6_2, wp6_3, wp6_4, wp6_5) := rfl

private theorem hpost6 :
    exec6PolyAux post6 ([], wp6_1, wp6_2, wp6_3, wp6_4, wp6_5) =
      ([], ws7_1, ws7_2, ws7_3, ws7_4, ws7_5) := rfl

set_option maxRecDepth 262144 in
set_option maxHeartbeats 16000000 in
private theorem hsum6 : Poly6.add (Poly6.add (Poly6.add (Poly6.add (Poly6.add (st6_o) d_s6_c0) d_s6_c1) d_s6_c2) d_s6_c3) d_s6_c4 = st7_o := rfl

theorem hstep6 : exec6PolyAux step6 bst6 = bst7 := by
  unfold step6 bst6 bst7
  repeat rw [exec6PolyAux_append]
  rw [exec6PolyAux_workOnly pre6 rfl st6_o _ _ _ _ _ _ _ _ _ _ hpre6]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd6_0]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd6_1]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd6_2]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd6_3]
  rw [exec6PolyAux_addOut_eq _ _ _ _ _ _ _ _ hd6_4]
  rw [hsum6]
  exact exec6PolyAux_workOnly post6 rfl st7_o _ _ _ _ _ _ _ _ _ _ hpost6

end CatalyticN11.Par4T7
