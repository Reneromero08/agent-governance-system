/- Coupled updates and the signed effect of a correction.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate leakage, measurement uncertainty and individual decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite error accounting on a recovered coordinate
OFF-FRAME: projection of a noisy response onto an interval
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace JointLaw
open Std Lean.Grind
set_option maxHeartbeats 1600000

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R]
  [OrderedRing R] [DecidableLE R]

def clip (x u : R) := if x ≤ -u then -u else if u ≤ x then u else x

def size (x : R) := if x ≤ 0 then -x else x

-- Every row of the reconstruction is one linear functional of shared noise.
-- The hypothesis applies to each input error, not to independent projections.
theorem row (xs : List (R × R)) (b : R)
    (h : ∀ a ∈ xs, size a.2 ≤ b) :
    size ((xs.map (fun a => a.1*a.2)).sum) ≤
      (xs.map (fun a => size a.1)).sum * b := by
-- BEGIN_PROOF:row
  induction xs with
  | nil =>
    simp only [List.map_nil, List.sum_nil]
    unfold size
    grind
  | cons a xs ih =>
    have small := h a (by simp)
    have t := ih (by intro z hz; exact h z (by simp [hz]))
    have nn : 0 ≤ size a.1 := by unfold size; grind
    have l := OrderedRing.mul_le_mul_of_nonneg_left (show a.2 ≤ b by unfold size at small; grind) nn
    have r := OrderedRing.mul_le_mul_of_nonneg_left (show -a.2 ≤ b by unfold size at small; grind) nn
    simp only [List.map_cons,List.sum_cons]
    rw [Semiring.right_distrib]
    have head : size (a.1 * a.2) ≤ size a.1 * b := by
      unfold size at l r ⊢
      by_cases hp : a.1 ≤ 0
      · simp only [ite_eq_left hp,Ring.neg_mul,Ring.mul_neg,AddCommGroup.neg_neg] at l r ⊢
        grind
      · simp only [ite_eq_right hp,Ring.mul_neg] at l r ⊢
        grind
    clear l r nn small ih h
    unfold size at head t ⊢
    grind
-- END_PROOF:row

-- b is the static charge, d the propagated harmonic error.
theorem update (t u e h b d : R)
    (ht : -u ≤ t ∧ t ≤ u) (he : size e ≤ b) (hh : size h ≤ d) :
    size (clip (t+e-h) u-t) ≤ b+d := by
-- BEGIN_PROOF:update
  unfold clip
  unfold size at *
  grind
-- END_PROOF:update

-- No assumption that interference dominates bias or vice versa.
theorem midpoint (e c : R) :
    size (e-c) < size e ↔ (0 < c ∧ c < 2*e) ∨ (c < 0 ∧ 2*e < c) := by
-- BEGIN_PROOF:midpoint
  unfold size
  grind
-- END_PROOF:midpoint

-- A common displacement g can uncover losses on individual forms while
-- a smaller peak persists on the whole population. x and y are raw endpoints.
theorem peak (x y g a b : R)
    (left : y < -b) (right : b < x) (small : size a ≤ b) :
    size (a+g) < size (x+g) ∨ size (a+g) < size (y+g) := by
-- BEGIN_PROOF:peak
  unfold size at *
  grind
-- END_PROOF:peak

-- One prime power in (n, 2n] contributes once to the binomial valuation.
theorem carry (n d : Nat) (lo : n < d) (hi : d ≤ 2*n) :
    (2*n)/d = 2*(n/d)+1 := by
-- BEGIN_PROOF:carry
  have h : (2*n)/d = 1 := Nat.div_eq_of_lt_le (by omega) (by omega)
  rw [h,Nat.div_eq_of_lt lo]
-- END_PROOF:carry

end JointLaw
#print axioms JointLaw.row
#print axioms JointLaw.update
#print axioms JointLaw.midpoint
#print axioms JointLaw.peak
#print axioms JointLaw.carry
