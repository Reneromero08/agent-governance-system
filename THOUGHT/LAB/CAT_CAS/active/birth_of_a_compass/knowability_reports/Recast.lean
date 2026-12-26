-- Conditional laws for adjoining changes. No monotonicity assumption.
set_option autoImplicit false
namespace Recast
universe u
variable {A : Type u}

theorem brokenSubstitution (pass : A -> Bool) (extend : A -> A)
    (x y : A) (same : pass x = pass y)
    (dist : pass (extend x) ≠ pass (extend y)) :
    ¬ ∃ g : Bool -> Bool, ∀ t, pass (extend t) = g (pass t) := by
  rintro ⟨g,h⟩
  exact dist ((h x).trans ((congrArg g same).trans (h y).symm))

theorem refined (pass : A -> Bool) (extend : A -> A) (x y : A)
    (diff : pass (extend x) ≠ pass (extend y)) :
    (pass x, pass (extend x)) ≠ (pass y, pass (extend y)) := by
  intro h
  exact diff (congrArg Prod.snd h)

def addTest (pass : A -> Bool) (append : A -> A -> A) (e : A) (x : A) :=
  pass (append x e)

theorem promoted (pass : A -> Bool) (append : A -> A -> A)
    (e x y : A) (miss : pass (append x e) = false)
    (hit : pass (append y e) = true) :
    addTest pass append e x ≠ addTest pass append e y := by
  unfold addTest
  rw [miss,hit]
  decide

theorem nested (pass : A -> Bool) (append : A -> A -> A)
    (e f t : A) : addTest (addTest pass append e) append f t =
                  pass (append (append t f) e) := by rfl

theorem shrink (l r n : Nat) (next : l + 1 = r) (within : r ≤ n) :
    l < n := by omega

end Recast
