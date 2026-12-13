/-
Algebraic exclusion of double crossings after Taylor reduction.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_guard.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace NodeGuard

def Safe (a b k : Rat) : Prop :=
  k < a+b ∨ (k-a-b)*(k-a-b) < 4*a*b

theorem product (a b x y : Rat) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : a ≤ x) (hy : b ≤ y) : a*b ≤ x*y := by
-- BEGIN_PROOF:product
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right hx hb)
    (Rat.mul_le_mul_of_nonneg_left hy (by grind))
-- END_PROOF:product

theorem exclusion (a b k u v : Rat) (ha : 0 ≤ a) (hb : 0 ≤ b) (hk : 0 ≤ k)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (sum : u+v = 1)
    (left : a ≤ k*u*u) (right : b ≤ k*v*v) : ¬ Safe a b k := by
-- BEGIN_PROOF:exclusion
  have ns : 0 ≤ 2*k*u*v :=
    Rat.mul_nonneg (Rat.mul_nonneg (Rat.mul_nonneg (by decide) hk) hu) hv
  have ident : k*u*u + k*v*v + 2*k*u*v = k := by grind
  have hs : 2*k*u*v ≤ k-a-b := by grind
  have squared := product _ _ _ _ ns ns hs hs
  have cross := Rat.mul_le_mul_of_nonneg_left (product _ _ _ _ ha hb left right)
    (show (0 : Rat) ≤ 4 by decide)
  have eq : 4*(k*u*u*(k*v*v)) = 2*k*u*v*(2*k*u*v) := by grind
  have eq2 : 4*(a*b) = 4*a*b := by grind
  unfold Safe
  grind
-- END_PROOF:exclusion

theorem threshold (k u v : Rat) (sum : u+v = 1) :
    (k-k*u*u-k*v*v)*(k-k*u*u-k*v*v) = 4*(k*u*u)*(k*v*v) := by
-- BEGIN_PROOF:threshold
  have e : k-k*u*u-k*v*v = 2*k*u*v := by grind
  rw [e]
  grind
-- END_PROOF:threshold

theorem interpolation (k u x : Rat) :
    (1-x)*(k*u*u)+x*(k*(1-u)*(1-u))-k*x*(1-x) = k*(x-u)*(x-u) := by
-- BEGIN_PROOF:interpolation
  grind
-- END_PROOF:interpolation

def Near (x y r : Rat) : Prop := -r ≤ x-y ∧ x-y ≤ r

theorem safeTransfer (n w truth tol b : Rat) (accurate : Near w truth b)
    (small : Near n w (tol-b)) : Near n truth tol := by
-- BEGIN_PROOF:safeTransfer
  unfold Near at *
  grind
-- END_PROOF:safeTransfer

theorem missTransfer (n w truth tol b : Rat) (accurate : Near w truth b)
    (large : ¬ Near n w (tol+b)) : ¬ Near n truth tol := by
-- BEGIN_PROOF:missTransfer
  unfold Near at *
  grind
-- END_PROOF:missTransfer

end NodeGuard
#print axioms NodeGuard.exclusion
#print axioms NodeGuard.threshold
#print axioms NodeGuard.interpolation
#print axioms NodeGuard.safeTransfer
#print axioms NodeGuard.missTransfer
