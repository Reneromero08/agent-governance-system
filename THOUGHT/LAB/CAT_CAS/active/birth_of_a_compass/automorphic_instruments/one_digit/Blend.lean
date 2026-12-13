/-
Optimal blending for two shared error responses and a certificate for a finite convex hull.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Blend

def risk (A B C t : Rat) : Rat :=
  (1-t)*(1-t)*A + 2*t*(1-t)*C + t*t*B

theorem pair (A B C t : Rat) :
    (A+B-2*C)*risk A B C t =
    A*B-C*C+((A+B-2*C)*t-(A-C))*((A+B-2*C)*t-(A-C)) := by
-- BEGIN_PROOF:pair
  unfold risk
  grind
-- END_PROOF:pair

theorem loss (A B C t u : Rat) (fit : (A+B-2*C)*t=A-C) :
    risk A B C u - risk A B C t = (A+B-2*C)*(u-t)*(u-t) := by
-- BEGIN_PROOF:loss
  unfold risk
  have := congrArg (fun z : Rat => 2*z*(u-t)) fit
  grind
-- END_PROOF:loss

/-- The independent blend s satisfies (A+B)s=A. -/
theorem excess (A B C t s : Rat) (fit : (A+B-2*C)*t=A-C)
    (indep : (A+B)*s=A) :
    (A+B)*(A+B)*(A+B-2*C)*(risk A B C s - risk A B C t) =
    C*C*(B-A)*(B-A) := by
-- BEGIN_PROOF:excess
  rw [loss A B C t s fit]
  have h : (A+B)*(A+B-2*C)*(s-t) = C*(B-A) := by
    have aux := congrArg (fun z : Rat => (A+B)*z) fit
    have aux' := congrArg (fun z : Rat => (A+B-2*C)*z) indep
    grind
  have sq := congrArg (fun z : Rat => z*z) h
  grind
-- END_PROOF:excess

def mass : List (Rat × Rat) → Rat
  | [] => 0
  | (w,_)::xs => w + mass xs

def support : List (Rat × Rat) → Rat
  | [] => 0
  | (w,v)::xs => w*v + support xs

/-- In each pair, w is a mixture weight and v is the inner product
of its vertex with the proposed optimum. -/
theorem combine (A : Rat) (xs : List (Rat × Rat))
    (h : ∀ q ∈ xs, 0 ≤ q.1 ∧ A ≤ q.2) :
    mass xs*A ≤ support xs := by
-- BEGIN_PROOF:combine
  induction xs with
  | nil => simp [support, mass]
  | cons p xs ih =>
    obtain ⟨w,v⟩ := p
    have first := h (w,v) (by simp)
    have tail := ih (fun q u => h q (by simp [u]))
    have one : w*A ≤ w*v := Rat.mul_le_mul_of_nonneg_left first.2 first.1
    rw [mass, support]
    grind
-- END_PROOF:combine

theorem hull (A B : Rat) (xs : List (Rat × Rat)) (unit : mass xs = 1)
    (h : ∀ q ∈ xs, 0 ≤ q.1 ∧ A ≤ q.2)
    (distance : 0 ≤ A+B-2*support xs) : A ≤ B := by
-- BEGIN_PROOF:hull
  have bound := combine A xs h
  rw [unit] at bound
  grind
-- END_PROOF:hull

theorem improves (A B C t : Rat) (positive : 0 < t)
    (small : (A+B-2*C)*t < 2*(A-C)) : risk A B C t < A := by
-- BEGIN_PROOF:improves
  have := Rat.mul_pos positive (show 0 < 2*(A-C)-(A+B-2*C)*t by grind)
  unfold risk
  grind
-- END_PROOF:improves

theorem contrast (x y a b w e f : Rat) (one : x=a*w+e)
    (two : y=b*w+f) : x-y-(a-b)*w=e-f := by
-- BEGIN_PROOF:contrast
  grind
-- END_PROOF:contrast

end Blend
#print axioms Blend.pair
#print axioms Blend.loss
#print axioms Blend.excess
#print axioms Blend.combine
#print axioms Blend.hull
#print axioms Blend.improves
#print axioms Blend.contrast
