/-
Every deterministic path revealing k independent factors removes at
most the product of the k largest multiplicative widths.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B budget192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace PrimeBudget

def initialProduct (f : Nat → Rat) : Nat → Rat
  | 0 => 1
  | n+1 => initialProduct f n * f n

theorem skip (q : Nat → Nat) (inc : ∀ i, q i < q (i+1)) (n : Nat) : n ≤ q n := by
-- BEGIN_PROOF:skip
  induction n with
  | zero => omega
  | succ n ih => have := inc n; omega
-- END_PROOF:skip

theorem first (w : Nat → Rat) (pos : ∀ i, 0 ≤ w i)
    (down : ∀ i j, i ≤ j → w j ≤ w i)
    (q : Nat → Nat) (inc : ∀ i, q i < q (i+1)) (n : Nat) :
    0 ≤ initialProduct w n ∧ initialProduct (fun i => w (q i)) n ≤ initialProduct w n := by
-- BEGIN_PROOF:first
  induction n with
  | zero => simp [initialProduct]; decide
  | succ n ih =>
    have a := Rat.mul_le_mul_of_nonneg_right ih.2 (pos (q n))
    have b := Rat.mul_le_mul_of_nonneg_left (down n (q n) (skip q inc n)) ih.1
    simp only [initialProduct]
    exact ⟨Rat.mul_nonneg ih.1 (pos n), by grind⟩
-- END_PROOF:first

theorem cost (lo hi guess e : Rat) (pos : 0 ≤ e)
    (left : guess ≤ lo*e) (right : hi ≤ guess*e) : hi ≤ lo*(e*e) := by
-- BEGIN_PROOF:cost
  have := Rat.mul_le_mul_of_nonneg_right left pos
  grind
-- END_PROOF:cost

theorem midpoint (lo hi e : Rat) (factor : hi = lo*(e*e)) :
    ∃ guess : Rat, guess ≤ lo*e ∧ hi ≤ guess*e := by
-- BEGIN_PROOF:midpoint
  exact ⟨lo*e, by grind, by grind⟩
-- END_PROOF:midpoint

theorem digit (u v : Rat) :
    10*u*(9+v) ≤ 10*v*(9+u) ↔ u ≤ v := by
-- BEGIN_PROOF:digit
  grind
-- END_PROOF:digit
end PrimeBudget

#print axioms PrimeBudget.first
#print axioms PrimeBudget.cost
#print axioms PrimeBudget.midpoint
#print axioms PrimeBudget.digit
