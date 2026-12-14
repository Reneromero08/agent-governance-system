/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
-/
import Std
set_option autoImplicit false
namespace Residual

theorem zero (xs : List Nat) :
    xs.sum = 0 ↔ ∀ x ∈ xs, x = 0 := by
-- BEGIN_PROOF:zero
  induction xs with
  | nil => simp
  | cons h t ih => simp [ih]
-- END_PROOF:zero

theorem entire {Side : Type} (allowed : Side → Prop) (cost : Side → Nat)
    (slack : Side → List Nat) (flow : Nat)
    (balance : ∀ x, allowed x → cost x = flow + (slack x).sum)
    (witness : Side) (legal : allowed witness)
    (tight : ∀ z ∈ slack witness, z = 0) (x : Side) (ok : allowed x) :
    (∀ y, allowed y → cost x ≤ cost y) ↔ ∀ z ∈ slack x, z = 0 := by
-- BEGIN_PROOF:entire
  rw [← zero]
  have hw := balance witness legal
  have h0 := (zero _).mpr tight
  have hx := balance x ok
  constructor
  · intro best
    have := best witness legal
    omega
  · intro hz y hy
    have := balance y hy
    omega
-- END_PROOF:entire

theorem restrict {Side : Type} (P Q : Side → Prop) (cost : Side → Nat)
    (w x : Side) (pw : P w) (qw : Q w)
    (best : ∀ y, P y → cost w ≤ cost y) :
    (∀ y, P y ∧ Q y → cost x ≤ cost y) ↔ (∀ y, P y → cost x ≤ cost y) := by
-- BEGIN_PROOF:restrict
  constructor
  · intro cond y hy
    exact Nat.le_trans (cond w ⟨pw,qw⟩) (best y hy)
  · intro all y hy
    exact all y hy.1
-- END_PROOF:restrict

#print axioms zero
#print axioms entire
#print axioms restrict
end Residual
