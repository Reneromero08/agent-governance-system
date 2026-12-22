/-
FRAME: readout
OFF-FRAME: balanced optical contrast on paired holomorphic form predictions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error octant_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer a learned elimination update to experimental design
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software comparisons on certified complex disks
-/
import Std
set_option autoImplicit false

namespace Octant

-- The arithmetic square of a difference proves the unit-ball bound.
theorem distance (x y z a b c : Rat)
    (axis : x*x + y*y + z*z ≤ 1) (ball : a*a + b*b + c*c ≤ 1) :
    x*a+y*b+z*c ≤ 1 := by
-- BEGIN_PROOF:distance
  have sq : ∀ v : Rat, 0 ≤ v*v := by
    intro v
    by_cases p : 0 ≤ v
    · exact Rat.mul_nonneg p p
    · have h := Rat.mul_nonneg (a := -v) (b := -v) (by grind) (by grind)
      grind
  have hx := sq (x-a)
  have hy := sq (y-b)
  have hz := sq (z-c)
  grind
-- END_PROOF:distance

-- All strict halfspace constraints survive a convex combination.
theorem mixture (s t left right : Rat)
    (p : 0 ≤ s) (q : 0 ≤ t) (sum : s+t = 1)
    (lo : 1 < left) (hi : 1 < right) :
    1 < s*left + t*right := by
-- BEGIN_PROOF:mixture
  have r : 0 ≤ t*(right-1) := Rat.mul_nonneg q (by grind)
  by_cases e : s = 0
  · have h : t = 1 := by grind
    rw [e, h, Rat.zero_mul, Rat.one_mul, Rat.zero_add]
    exact hi
  · have k : 0 < s*(left-1) := Rat.mul_pos (by grind) (by grind)
    grind
-- END_PROOF:mixture

theorem incompatible (x y z a b c s t left right : Rat)
    (axis : x*x+y*y+z*z ≤ 1) (ball : a*a+b*b+c*c ≤ 1)
    (p : 0 ≤ s) (q : 0 ≤ t) (sum : s+t = 1)
    (dot : x*a+y*b+z*c = s*left+t*right) :
    ¬ (1 < left ∧ 1 < right) := by
-- BEGIN_PROOF:incompatible
  intro h
  have upper := distance x y z a b c axis ball
  have lower := mixture s t left right p q sum h.1 h.2
  rw [dot] at upper
  grind
-- END_PROOF:incompatible
end Octant
#print axioms Octant.distance
#print axioms Octant.mixture
#print axioms Octant.incompatible
