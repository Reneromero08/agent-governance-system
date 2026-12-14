/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
-/
import Std
set_option autoImplicit false
namespace Evidence

theorem separate {A S : Type} (ok : A → Prop) (view : A → S)
    (same : ∀ a b, ok a → ok b → view a = view b)
    (x y : A) (distinct : view x ≠ view y) : ¬(ok x ∧ ok y) := by
-- BEGIN_PROOF:separate
  exact fun both => distinct (same x y both.1 both.2)
-- END_PROOF:separate

theorem keep {A X : Type} (prior : A → Prop) (accept : X → A → Prop)
    (asked : List X) (a : A) (old : prior a) (correct : ∀ x, accept x a) :
    prior a ∧ ∀ x ∈ asked, accept x a := by
-- BEGIN_PROOF:keep
  exact ⟨old,fun x _ => correct x⟩
-- END_PROOF:keep

theorem reject {A X : Type} (prior : A → Prop) (accept : X → A → Prop)
    (asked : List X) (a : A) (x : X) (mem : x ∈ asked) (bad : ¬accept x a) :
    ¬(prior a ∧ ∀ y ∈ asked, accept y a) := by
-- BEGIN_PROOF:reject
  exact fun h => bad (h.2 x mem)
-- END_PROOF:reject

theorem equality (a b c d : Int) (left : a = b) (right : c = d) :
    a - b = c - d := by
-- BEGIN_PROOF:equality
  rw [left,right,Int.sub_self,Int.sub_self]
-- END_PROOF:equality

#print axioms separate
#print axioms keep
#print axioms reject
#print axioms equality
end Evidence
