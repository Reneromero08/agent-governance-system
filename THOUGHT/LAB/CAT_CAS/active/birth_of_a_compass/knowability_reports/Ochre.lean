/-
FRAME: readout
OFF-FRAME: phase-only weight steering under an absolute exposure cap, isolated NativeEigenCore CPU models
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ochre_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn a detector's scaling and synthesize a reusable experiment with it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated threshold feedback, no deployment or semantic benchmark
-/
import Std
set_option autoImplicit false

namespace Ochre

theorem width (r s m delta : Rat)
    (h : (r+s)^2 ≤ 8) (lo : 0 ≤ m) (hi : m < 1)
    (span : 8*delta ≤ 4*r*s*m) : delta < 1 := by
-- BEGIN_PROOF:width
  have hsq : 0 ≤ (r-s)*(r-s) := by
    by_cases hp : 0 ≤ r-s
    · exact Rat.mul_nonneg hp hp
    · have h' : 0 ≤ s-r := by grind
      have hs := Rat.mul_nonneg h' h'
      grind
  have hmul : 4*r*s ≤ 8 := by grind
  have hx := Rat.mul_le_mul_of_nonneg_right hmul lo
  grind
-- END_PROOF:width

theorem binary (x y a b : Rat)
    (one : x < a+1) (two : b ≤ y) (gap : y-x < 1) : b < a+2 := by
-- BEGIN_PROOF:binary
  grind
-- END_PROOF:binary

theorem halve (n x y : Rat) (h : 2*n ≤ x+y) :
    n ≤ x ∨ n ≤ y := by
-- BEGIN_PROOF:halve
  grind
-- END_PROOF:halve

theorem obstruction (p q : Rat) (lo : 0 ≤ p)
    (ref : p ≤ 1/6) (other : q ≤ 1/6) :
    (p+37/40*(1-p))^2 + (1-(37/40)^2)*q < 24/25 := by
-- BEGIN_PROOF:obstruction
  have h := Rat.mul_le_mul_of_nonneg_right ref lo
  grind
-- END_PROOF:obstruction

end Ochre
#print axioms Ochre.width
#print axioms Ochre.binary
#print axioms Ochre.halve
#print axioms Ochre.obstruction
