/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
-/
import Std
set_option autoImplicit false
namespace Batches

theorem charge (x y s q r : Nat) (part : x = q*s+r) :
    q*(s+y) + (if r=0 then 0 else r+y) =
      x + (q+(if r=0 then 0 else 1))*y := by
-- BEGIN_PROOF:charge
  rw [part, Nat.mul_add, Nat.add_mul]
  by_cases h : r=0
  · simp [h]
  · simp [h]
    omega
-- END_PROOF:charge

theorem cover (s x q r i : Nat) (eq : x = q*s+r) (small : r<s) (inside : i<x) :
    i / s < q+(if r=0 then 0 else 1) := by
-- BEGIN_PROOF:cover
  rw [Nat.div_lt_iff_lt_mul (by omega)]
  rw [Nat.add_mul]
  by_cases h : r=0
  · simp [h]
    omega
  · simp [h]
    omega
-- END_PROOF:cover

theorem exclude {A B : Type} (allowed : A → B → Prop) (s x q r : Nat)
    (idx : A → Nat) (range_bound : ∀ a, idx a < x)
    (eq : x = q*s+r) (small : r<s)
    (checked : ∀ u, u < q+(if r=0 then 0 else 1) →
      ∀ a b, idx a / s = u → ¬allowed a b) :
    ∀ a b, ¬allowed a b := by
-- BEGIN_PROOF:exclude
  intro a b
  exact checked (idx a / s) (cover s x q r (idx a) eq small (range_bound a)) a b rfl
-- END_PROOF:exclude

theorem minimal {A : Type} (valid : A → Prop) (cost : A → Nat)
    (answer : A) (cert : valid answer) (k : Nat) (upper : cost answer ≤ k)
    (none : ∀ j, j < k → ∀ x, cost x = j → ¬valid x) :
    valid answer ∧ ∀ y, valid y → cost answer ≤ cost y := by
-- BEGIN_PROOF:minimal
  refine ⟨cert, ?_⟩
  intro y hy
  by_cases h : cost y < k
  · exact False.elim (none (cost y) h y rfl hy)
  · omega
-- END_PROOF:minimal

#print axioms charge
#print axioms cover
#print axioms exclude
#print axioms minimal
end Batches
