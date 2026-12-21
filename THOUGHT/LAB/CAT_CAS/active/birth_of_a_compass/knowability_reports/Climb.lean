/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Climb

variable {S : Type} (E : S → S → Prop) (goal : S)

inductive Route : S → Nat → Prop where
  | done : Route goal 0
  | step {x y : S} {n : Nat} : E x y → Route y n → Route x (n + 1)

-- Sound on all states selected by the guard, including ones never sampled.
def Valid (h : S → Nat) (P : S → Prop) (k : Nat) : Prop :=
  ∀ x n, P x → Route E goal x n → h x + k ≤ n

theorem pull (h : S → Nat) (P : S → Prop) (k : Nat)
    (ex : ¬ P goal)
    (cover : ∀ x y, P x → E x y →
       ∃ Q : S → Prop, ∃ r : Nat, Q y ∧ Valid E goal h Q r ∧ h x + k ≤ 1 + h y + r) :
    Valid E goal h P k := by
-- BEGIN_PROOF:pull
  intro x n px path
  cases path with
  | done => exact False.elim (ex px)
  | step edge tail =>
    obtain ⟨Q, r, qy, prior, bound⟩ := cover _ _ px edge
    have lower := prior _ _ qy tail
    omega
-- END_PROOF:pull

theorem base (h : S → Nat) (finish : h goal = 0)
    (step : ∀ x y, E x y → h x ≤ h y + 1) :
    Valid E goal h (fun _ => True) 0 := by
-- BEGIN_PROOF:base
  intro x n _ path
  induction path with
  | done => omega
  | step edge _ ih =>
    have decrease := step _ _ edge
    omega
-- END_PROOF:base

end Climb
#print axioms Climb.pull
#print axioms Climb.base
