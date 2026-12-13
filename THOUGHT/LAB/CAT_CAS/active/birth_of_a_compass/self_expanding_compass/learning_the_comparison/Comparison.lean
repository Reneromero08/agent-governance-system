/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
-/
import Std
set_option autoImplicit false
namespace Comparison

theorem consistent {X : Type} (truth : X → Bool) (s : X → Prop)
    (r : X → Bool) (agrees : ∀ x, s x → r x = truth x)
    (q : X) (answer : r q = truth q) :
    ∀ x, (s x ∨ x = q) → r x = truth x := by
-- BEGIN_PROOF:consistent
  intro x extra
  rcases extra with old|eq
  · exact agrees x old
  · rw [eq,answer]
-- END_PROOF:consistent

theorem split (a b c d : Nat) (total : a + b = c + d)
    (preferred : min a b ≥ min c d) : max a b ≤ max c d := by
-- BEGIN_PROOF:split
  omega
-- END_PROOF:split

theorem clipping (u v cap : Nat) (same : u ≤ v)
    (admitted : v ≤ cap) : u ≤ cap := by
-- BEGIN_PROOF:clipping
  exact Nat.le_trans same admitted
-- END_PROOF:clipping

def conditional (h x y : Bool) := if h then y else x
def left (h x : Bool) := (!h && x)
def right (h y : Bool) := (h && y)

theorem control (h x y : Bool) :
    conditional h (left h x) (right h y) = conditional h x y := by
-- BEGIN_PROOF:control
  cases h <;> rfl
-- END_PROOF:control

theorem delayed (act : Bool × Bool → Bool) (r : Bool) :
    ¬(act (r,r) = true ∧ act (r,r) = false) := by
-- BEGIN_PROOF:delayed
  intro s
  have p := s.1.symm.trans s.2
  contradiction
-- END_PROOF:delayed

#print axioms consistent
#print axioms split
#print axioms clipping
#print axioms control
#print axioms delayed
end Comparison
