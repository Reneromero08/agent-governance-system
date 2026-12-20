/-
FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run85.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer cross-view identity before selecting failure memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Relabel85

def Best {A : Type} (s : A → Nat) (a : A) := ∀ b, s b ≤ s a

theorem rename {A : Type} (s : A → Nat) (e inv : A → A)
    (undo : ∀ x, e (inv x) = x) (a : A) :
    Best (fun x => s (e x)) a ↔ Best s (e a) := by
-- BEGIN_PROOF:rename
  constructor
  · intro h b
    have bound : s (e (inv b)) ≤ s (e a) := h (inv b)
    rw [undo] at bound
    exact bound
  · intro h b
    exact h (e b)
-- END_PROOF:rename

-- Three possible failures admit only three nonconstant binary partitions
-- up to swapping the names of the two code words.
theorem partition (x y z : Bool) :
    (x = y ∧ y = z) ∨ (x ≠ y ∧ y = z) ∨
    (x = z ∧ y ≠ z) ∨ (x = y ∧ y ≠ z) := by
-- BEGIN_PROOF:partition
  cases x <;> cases y <;> cases z <;> decide
-- END_PROOF:partition
-- If the guard stayed fixed, failure pins the other reading too.
theorem stable (target guard : Bool)
    (failure : ¬ (target = true ∧ guard = false)) (held : guard = false) :
    target = false := by
-- BEGIN_PROOF:stable
  cases target
  · rfl
  · exact False.elim (failure ⟨rfl, held⟩)
-- END_PROOF:stable
#print axioms stable
#print axioms rename
#print axioms partition
end Relabel85
