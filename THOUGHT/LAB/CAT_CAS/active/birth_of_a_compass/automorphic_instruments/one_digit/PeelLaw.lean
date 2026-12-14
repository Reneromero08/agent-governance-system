/- Exact local finite differences and a guarantee for the subtraction decision.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect when correction strictly improves a predicted coordinate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local reciprocity and one-dimensional errors
OFF-FRAME: compares two estimates of one hidden prime weight
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace PeelLaw
open Std Lean.Grind
open Semiring CommSemiring
set_option maxHeartbeats 1200000

variable {K : Type} [CommRing K]

def geom (a b : K) : Nat → K
  | 0 => 0
  | k+1 => a^k + b * geom a b k

theorem diff (a b : K) (k : Nat) : (a-b)*geom a b k = a^k-b^k := by
-- BEGIN_PROOF:diff
  induction k with
  | zero => rw [geom, pow_zero, pow_zero]; grind
  | succ k ih =>
    rw [geom, pow_succ, pow_succ]
    grind
-- END_PROOF:diff

-- Reciprocal pairs (a,c) and (b,d) represent the true and fitted roots.
theorem split (a b c d : K) (h : a*c=1) (j : b*d=1) :
    (a+c)-(b+d) = (a-b)*(1-c*d) := by
-- BEGIN_PROOF:split
  grind
-- END_PROOF:split

theorem liftDifference (a b c d : K) (h : a*c=1) (j : b*d=1) (k : Nat) :
    (a^k+c^k)-(b^k+d^k) =
      ((a+c)-(b+d))*geom a b k*geom 1 (c*d) k := by
-- BEGIN_PROOF:liftDifference
  have pa : a^k*c^k=1 := by rw [← mul_pow,h,one_pow]
  have pb : b^k*d^k=1 := by rw [← mul_pow,j,one_pow]
  rw [split _ _ _ _ pa pb, split _ _ _ _ h j]
  have t := diff a b k
  have u := diff 1 (c*d) k
  rw [one_pow,mul_pow] at u
  rw [← t,← u]
  grind
-- END_PROOF:liftDifference

-- Each monomial a^(k-1-i-j) b^(i-j) has total absolute degree ≤ k-1.
theorem degree (m i j : Int) (hi : 0 ≤ i) (hi' : i ≤ m) (hj : 0 ≤ j) (hj' : j ≤ m) :
    max (m-i-j) (i+j-m) + max (i-j) (j-i) ≤ m := by
-- BEGIN_PROOF:degree
  omega
-- END_PROOF:degree

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

variable [DecidableLE R]
def loss (x t : R) := if x ≤ t then t-x else x-t

-- For every possible target t in the corrected interval, the corrected
-- estimate y beats x precisely when the shift exceeds two radii.
theorem gate (x y r : R) (hr : 0 ≤ r) :
    (∀ t : R, loss y t ≤ r → loss y t < loss x t) ↔ 2*r < loss x y := by
-- BEGIN_PROOF:gate
  unfold loss
  constructor
  · intro h
    have a := h (y+r) (by grind)
    have b := h (y-r) (by grind)
    grind
  · intro h t ht
    grind
-- END_PROOF:gate

end PeelLaw
#print axioms PeelLaw.diff
#print axioms PeelLaw.split
#print axioms PeelLaw.liftDifference
#print axioms PeelLaw.degree
#print axioms PeelLaw.gate
