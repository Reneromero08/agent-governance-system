/-
FRAME: readout
OFF-FRAME: learned measurement programs for changing inputs on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error sienna_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn model-generated observations into a physical experiment on a new context
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated rounding and Gaussian contexts with fixed weights, no deployment claim
-/
import Std
set_option autoImplicit false

namespace Sienna

def corner (a b c d e f g h : Rat) : Rat :=
  -a+b+c-d+e-f-g+h

-- A single real component of a vector of additive effects.
theorem vanish (x u v w : Rat) :
    corner (x^2) ((x+u)^2) ((x+v)^2) ((x+u+v)^2)
      ((x+w)^2) ((x+u+w)^2) ((x+v+w)^2) ((x+u+v+w)^2) = 0 := by
-- BEGIN_PROOF:vanish
  unfold corner
  grind
-- END_PROOF:vanish

theorem shifted (a b c d e f g h level : Rat) :
    corner ((a+level)^2) ((b+level)^2) ((c+level)^2) ((d+level)^2)
      ((e+level)^2) ((f+level)^2) ((g+level)^2) ((h+level)^2) =
    corner (a^2) (b^2) (c^2) (d^2) (e^2) (f^2) (g^2) (h^2) +
      2*level*corner a b c d e f g h := by
-- BEGIN_PROOF:shifted
  unfold corner
  grind
-- END_PROOF:shifted

theorem unique (level alternative denominator numerator : Rat)
    (nonzero : denominator ≠ 0)
    (one : numerator + 2*level*denominator = 0)
    (two : numerator + 2*alternative*denominator = 0) :
    level = alternative := by
-- BEGIN_PROOF:unique
  have h : (level-alternative)*denominator = 0 := by grind
  have heq := (Rat.mul_eq_zero.mp h).resolve_right nonzero
  grind
-- END_PROOF:unique

theorem flat (x y z : Rat) :
    corner 0 x y (x+y) z (x+z) (y+z) (x+y+z) = 0 ∧
    corner 0 (x^2) (y^2) ((x+y)^2) (z^2) ((x+z)^2) ((y+z)^2) ((x+y+z)^2) = 0 := by
-- BEGIN_PROOF:flat
  unfold corner
  grind
-- END_PROOF:flat

end Sienna
#print axioms Sienna.vanish
#print axioms Sienna.shifted
#print axioms Sienna.unique
#print axioms Sienna.flat
