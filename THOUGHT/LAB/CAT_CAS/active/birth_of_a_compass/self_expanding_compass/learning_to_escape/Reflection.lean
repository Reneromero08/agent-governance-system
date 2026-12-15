/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
-/
import Std
set_option autoImplicit false
namespace Reflection68

def eq4 (a b : Int) : Prop := ∃ k : Int, a - b = 4 * k

def reply (h q r : Int) := h * (q-r)

theorem reflected (h q r : Int) : reply (-h) q r = -reply h q r := by
-- BEGIN_PROOF:reflected
  unfold reply
  rw [Int.neg_mul]
-- END_PROOF:reflected

-- Includes zero offset after a later substitution.
theorem spent (p u y : Int) : eq4 (-y) (-p + -u) ↔ eq4 y (p+u) := by
-- BEGIN_PROOF:spent
  unfold eq4
  constructor <;> rintro ⟨k, hk⟩ <;> exact ⟨-k, by omega⟩
-- END_PROOF:spent

-- Both staying clean and entering the zero-offset spent state
-- depend only on this predicate.
theorem clean (h q r y : Int) :
    eq4 (-y) (reply (-h) q r) ↔ eq4 y (reply h q r) := by
-- BEGIN_PROOF:clean
  rw [reflected]
  simpa using spent (reply h q r) 0 y
-- END_PROOF:clean

theorem bad_reference (h q r u y : Int)
    (nonzero : ¬ eq4 u 0) (observed : eq4 y (reply h q r + u)) :
    ¬ eq4 (-u) 0 ∧ eq4 (-y) (reply (-h) q r + -u) := by
-- BEGIN_PROOF:reference
  rw [reflected]
  constructor
  · intro v
    apply nonzero
    unfold eq4 at *
    obtain ⟨k,hk⟩ := v
    exact ⟨-k, by omega⟩
  · exact (spent (reply h q r) u y).mpr observed
-- END_PROOF:reference

-- Pull an arbitrary decoder back through any checked involution.
theorem decoder {A B : Type} (f : A → A) (g : B → B)
    (inv : ∀ x, g (g x) = x) (solve : A → B)
    (valid : A → B → Prop)
    (closed : ∀ x b, valid x b → valid (f x) (g b))
    (correct : ∀ x b, valid x b → solve x = b)
    (x : A) (b : B) (hx : valid x b) : g (solve (f x)) = b := by
-- BEGIN_PROOF:decoder
  rw [correct _ _ (closed _ _ hx), inv]
-- END_PROOF:decoder

#print axioms reflected
#print axioms spent
#print axioms clean
#print axioms bad_reference
#print axioms decoder
end Reflection68
