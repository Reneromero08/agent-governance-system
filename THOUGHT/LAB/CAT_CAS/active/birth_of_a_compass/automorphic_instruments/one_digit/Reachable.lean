/- Small certificates for pass and failure when one coordinate is free.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh evaluate218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Reachable
set_option maxHeartbeats 2000000

-- Normalize lengths by the guide magnitude. u is the target magnitude,
-- e the error from the guide and d the error from the target.
theorem transfer (t r u e d : Rat) (tol : 0 < t)
    (low : 1-r ≤ u) (high : u ≤ 1+r)
    (a : d ≤ e+r) (b : e ≤ d+r) :
    (e < t-(1+t)*r → d < t*u) ∧ (d < t*u → e < t+(1+t)*r) := by
-- BEGIN_PROOF:transfer
  have l := Rat.mul_nonneg (show 0 ≤ t by grind) (show 0 ≤ u-(1-r) by grind)
  have h := Rat.mul_nonneg (show 0 ≤ t by grind) (show 0 ≤ (1+r)-u by grind)
  grind
-- END_PROOF:transfer

def f (a b c x : Rat) := a*x*x + 2*b*x + c

theorem empty (a b c x : Rat) (curved : 0 < a) (disc : b*b ≤ a*c) :
    0 ≤ f a b c x := by
-- BEGIN_PROOF:empty
  have sq : 0 ≤ (a*x+b)*(a*x+b) := by
    by_cases h : 0 ≤ a*x+b
    · exact Rat.mul_nonneg h h
    · have k : 0 ≤ -(a*x+b) := by grind
      have q := Rat.mul_nonneg k k
      grind
  by_cases h : 0 ≤ f a b c x
  · exact h
  · have k := Rat.mul_pos curved (show 0 < -(f a b c x) by grind)
    unfold f at k
    grind
-- END_PROOF:empty

theorem left (a b c s x : Rat) (curved : 0 ≤ a) (loss : 0 ≤ f a b c s)
    (slope : a*s+b ≤ 0) (hx : x ≤ s) : 0 ≤ f a b c x := by
-- BEGIN_PROOF:left
  have pos : 0 ≤ s-x := by grind
  have q := Rat.mul_nonneg curved (Rat.mul_nonneg pos pos)
  have d := Rat.mul_nonneg pos (show 0 ≤ -(a*s+b) by grind)
  unfold f at *
  grind
-- END_PROOF:left

theorem right (a b c s x : Rat) (curved : 0 ≤ a) (loss : 0 ≤ f a b c s)
    (slope : 0 ≤ a*s+b) (hx : s ≤ x) : 0 ≤ f a b c x := by
-- BEGIN_PROOF:right
  have pos : 0 ≤ x-s := by grind
  have q := Rat.mul_nonneg curved (Rat.mul_nonneg pos pos)
  have d := Rat.mul_nonneg pos slope
  unfold f at *
  grind
-- END_PROOF:right

theorem conflict (a b c d e g s x : Rat)
    (ha : 0 ≤ a) (hd : 0 ≤ d)
    (l : 0 ≤ f a b c s) (r : 0 ≤ f d e g s)
    (sl : a*s+b ≤ 0) (sr : 0 ≤ d*s+e) :
    ¬ (f a b c x < 0 ∧ f d e g x < 0) := by
-- BEGIN_PROOF:conflict
  by_cases h : x ≤ s
  · have z := left a b c s x ha l sl h
    grind
  · have z := right d e g s x hd r sr (by grind)
    grind
-- END_PROOF:conflict

-- Two accurate values at one reference cannot differ by more than 2*eps.
theorem displacement (x y w eps : Rat)
    (a : -eps ≤ x-w ∧ x-w ≤ eps) (b : -eps ≤ y-w ∧ y-w ≤ eps) :
    -2*eps ≤ x-y ∧ x-y ≤ 2*eps := by
-- BEGIN_PROOF:displacement
  grind
-- END_PROOF:displacement

end Reachable
#print axioms Reachable.transfer
#print axioms Reachable.empty
#print axioms Reachable.left
#print axioms Reachable.right
#print axioms Reachable.conflict
#print axioms Reachable.displacement
