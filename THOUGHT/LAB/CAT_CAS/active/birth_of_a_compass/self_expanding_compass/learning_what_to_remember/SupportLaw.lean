/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
-/
import Std
set_option autoImplicit false
namespace SupportLaw

-- Any sequence of individually invisible edits remains invisible
-- if each certificate is universal over its input state.
theorem edits {S E O : Type} (obs : S → O) (edit : S → E → S)
    (safe : ∀ s e, obs (edit s e) = obs s) (x : S) (es : List E) :
    obs (es.foldl edit x) = obs x := by
-- BEGIN_PROOF:edits
  induction es generalizing x with
  | nil => rfl
  | cons e tail ih => exact (ih (edit x e)).trans (safe x e)
-- END_PROOF:edits

-- A closed projection can be inserted after each update without
-- changing any future observation. Inputs can include public salts.
theorem replay {S I O : Type} (p : S → S) (t : S → I → S) (obs : S → O)
    (emit : ∀ s, obs (p s) = obs s)
    (closed : ∀ s i, p (t (p s) i) = p (t s i)) (s : S) (xs : List I) :
    obs (xs.foldl (fun x i => p (t x i)) (p s)) = obs (xs.foldl t s) := by
-- BEGIN_PROOF:replay
  induction xs generalizing s with
  | nil => exact emit s
  | cons i tail ih =>
    simp only [List.foldl_cons]
    rw [closed]
    exact ih (t s i)
-- END_PROOF:replay

-- Dropping even one witnessed direction can force an erroneous merge.
theorem separate {S K O : Type} (obs : S → O) (q : S → K) (a b : S)
    (same : q a = q b) (witness : obs a ≠ obs b) :
    ¬ ∃ f : K → O, ∀ x, f (q x) = obs x := by
-- BEGIN_PROOF:separate
  rintro ⟨f,h⟩
  exact witness ((h a).symm.trans ((congrArg f same).trans (h b)))
-- END_PROOF:separate

#print axioms edits
#print axioms replay
#print axioms separate
end SupportLaw
