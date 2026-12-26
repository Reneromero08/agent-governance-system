/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Phase
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- Signed area against the low mode cancels two arbitrary collinear modes.
theorem nuisance (x y z a b c d u e f : R)
    (r i : R) (hr : r = a*x+u*a*z+c*y+e) (hi : i = b*x+u*b*z+d*y+f) :
    a*i-b*r = (a*d-b*c)*y + (a*f-b*e) := by
-- BEGIN_PROOF:nuisance
  rw [hr, hi]
  grind
-- END_PROOF:nuisance

variable [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

theorem base (x y a b d : R) (hd : 1 ≤ d) (hy : y = x*x-d)
    (hx : -1 ≤ 32*(a-x) ∧ 32*(a-x) ≤ 1)
    (he : 10*(b-y) ≤ 9*d) :
    1 < 8*a ∨ 8*a < -1 ∨ b < 0 := by
-- BEGIN_PROOF:base
  by_cases p : 1 < 8*a
  · exact Or.inl p
  by_cases q : 8*a < -1
  · exact Or.inr (Or.inl q)
  have s : 0 ≤ 1-4*x := by grind
  have t : 0 ≤ 1+4*x := by grind
  have h := OrderedRing.mul_nonneg s t
  have k : (1-4*x)*(1+4*x) = 1-16*(x*x) := by grind
  grind
-- END_PROOF:base

theorem restricted (a b d : R) (hd : 1 ≤ d)
    (hx : -1 ≤ 32*a ∧ 32*a ≤ 1)
    (he : -9*d ≤ 10*(b-d)) :
    8*a ≤ 1 ∧ -1 ≤ 8*a ∧ 0 < b := by
-- BEGIN_PROOF:restricted
  grind
-- END_PROOF:restricted

-- A midpoint observation belongs to both closed error disks.
theorem disks (a b c d x y r : R)
    (hx : x+x = a+c) (hy : y+y = b+d)
    (h : (a-c)*(a-c)+(b-d)*(b-d) < 4*(r*r)) :
    (x-a)*(x-a)+(y-b)*(y-b) < r*r ∧
    (x-c)*(x-c)+(y-d)*(y-d) < r*r := by
-- BEGIN_PROOF:disks
  have ha : a-c = 2*(a-x) := by grind
  have hb : b-d = 2*(b-y) := by grind
  have hc : a-c = 2*(x-c) := by grind
  have hd : b-d = 2*(y-d) := by grind
  constructor
  · rw [ha, hb] at h
    grind
  · rw [hc, hd] at h
    grind
-- END_PROOF:disks

end Phase
