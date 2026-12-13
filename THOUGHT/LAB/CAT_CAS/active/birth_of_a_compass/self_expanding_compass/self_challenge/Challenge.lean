/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to seek a counterexample to an inherited decision procedure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue rewiring and inherited phase programs in software
-/
import Std
set_option autoImplicit false
namespace SelfChallenge

-- A verified counterexample kills the incumbent as an explanation.
theorem refute (works : Bool → Prop) (old : Bool)
    (failed : ¬ works old) (alternative : works (!old)) :
    (∃ b, works b) ∧ ¬ works old := by
-- BEGIN_PROOF:refute
  exact ⟨⟨!old, alternative⟩, failed⟩
-- END_PROOF:refute

-- Unsatisfied trials should not by themselves eliminate any guard.
theorem inconclusive (works : Bool → Prop) (h : ∀ b, ¬ works b) (choice : Bool) :
    ((∃ b, works b) → works choice) := by
-- BEGIN_PROOF:inconclusive
  rintro ⟨b, hb⟩
  exact (h b hb).elim
-- END_PROOF:inconclusive

-- Constructing a new catalogue from old questions cannot separate
-- any states that agree on the original catalogue.
theorem rewire {S A B Y : Type} (q : A → S → Y) (f : B → A)
    {s t : S} (agree : ∀ a, q a s = q a t) :
    ∀ b, q (f b) s = q (f b) t := by
-- BEGIN_PROOF:rewire
  exact fun b => agree (f b)
-- END_PROOF:rewire

#print axioms refute
#print axioms inconclusive
#print axioms rewire
end SelfChallenge
