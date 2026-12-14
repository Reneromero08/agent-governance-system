/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
-/
import Std
set_option autoImplicit false

namespace Cut

variable {X : Type}

theorem monotone (xs : List X) (a b : X → Nat) (h : ∀ x, a x ≤ b x) :
    (xs.map a).sum ≤ (xs.map b).sum := by
-- BEGIN_PROOF:monotone
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (h x) ih
-- END_PROOF:monotone

-- A state can include all past replies. Terminal states pay zero.
-- Pad shorter policies with zero-charge identity steps.
def price (localCost : Nat → X → Nat) (fork : Nat → X → List X) (leaf : X → Nat) :
    Nat → X → Nat
  | 0, x => leaf x
  | n+1, x => localCost n x + ((fork n x).map (price localCost fork leaf n)).sum

theorem safe (floor leaf : X → Nat) (localCost : Nat → X → Nat)
    (fork : Nat → X → List X) (base : ∀ x, floor x ≤ leaf x)
    (step : ∀ n x, floor x ≤ localCost n x + ((fork n x).map floor).sum)
    (n : Nat) (x : X) :
    floor x ≤ price localCost fork leaf n x := by
-- BEGIN_PROOF:safe
  induction n generalizing x with
  | zero => exact base x
  | succ n ih =>
    exact Nat.le_trans (step n x) (Nat.add_le_add_left (monotone (fork n x) _ _ ih) _)
-- END_PROOF:safe

theorem prune (charge paid incumbent : Nat) (remaining : List X)
    (floor actual : X → Nat) (ok : ∀ x, floor x ≤ actual x)
    (cut : incumbent ≤ charge + paid + (remaining.map floor).sum) :
    incumbent ≤ charge + paid + (remaining.map actual).sum := by
-- BEGIN_PROOF:prune
  exact Nat.le_trans cut (Nat.add_le_add_left (monotone remaining _ _ ok) _)
-- END_PROOF:prune

#print axioms monotone
#print axioms safe
#print axioms prune
end Cut
