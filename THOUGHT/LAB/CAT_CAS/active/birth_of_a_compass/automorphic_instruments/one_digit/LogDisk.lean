/-
Rational disk geometry for the complex Euler factor and a binary sensor.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B theory194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace LogDisk

/-- The dot product of two log-factor tangents, after clearing
positive factors. Here a is the real part and u the squared modulus. -/
theorem acute (a u x y : Rat) (hx : -1 ≤ x ∧ x ≤ 1) (hy : -1 ≤ y ∧ y ≤ 1)
    (inner : u ≤ 1) (left : 0 ≤ 1-2*a+u) (right : 0 ≤ 1+2*a+u) :
    0 ≤ 1-(x+y)*a+x*y*u := by
-- BEGIN_PROOF:acute
  have xp : 0 ≤ 1+x := by grind
  have xm : 0 ≤ 1-x := by grind
  have yp : 0 ≤ 1+y := by grind
  have ym : 0 ≤ 1-y := by grind
  have h1 := Rat.mul_nonneg (Rat.mul_nonneg xp yp) left
  have h2 := Rat.mul_nonneg (Rat.mul_nonneg xm ym) right
  have h3 := Rat.mul_nonneg (Rat.mul_nonneg xp ym) (show 0 ≤ 1-u by grind)
  have h4 := Rat.mul_nonneg (Rat.mul_nonneg xm yp) (show 0 ≤ 1-u by grind)
  grind
-- END_PROOF:acute

/-- If the two oriented chords make an acute angle, the joining
point lies inside the disk on the full chord. -/
theorem disk (x y z t : Rat) (h : 0 ≤ x*z+y*t) :
    (x-z)*(x-z)+(y-t)*(y-t) ≤ (x+z)*(x+z)+(y+t)*(y+t) := by
-- BEGIN_PROOF:disk
  grind
-- END_PROOF:disk

theorem collision (minus zero plus : Bool) :
    minus = zero ∨ zero = plus ∨ minus = plus := by
-- BEGIN_PROOF:collision
  cases minus <;> cases zero <;> cases plus <;> decide
-- END_PROOF:collision

/-- With a surviving pair separated by gap + tail, at least
half that distance must be paid by any common answer. -/
theorem lower (a b z gap tail e : Rat) (h : gap+tail ≤ b-a)
    (le : z-a ≤ e) (ri : b-z ≤ e) : gap+tail ≤ 2*e := by
-- BEGIN_PROOF:lower
  grind
-- END_PROOF:lower

/-- Cleared ratio inequality for strict phase penalty at z > 0. -/
theorem penalty (z : Rat) (h : 0 < z) : (1+z)*(1-z) < 1 := by
-- BEGIN_PROOF:penalty
  have := Rat.mul_pos h h
  grind
-- END_PROOF:penalty
end LogDisk

#print axioms LogDisk.acute
#print axioms LogDisk.disk
#print axioms LogDisk.collision
#print axioms LogDisk.lower
#print axioms LogDisk.penalty
