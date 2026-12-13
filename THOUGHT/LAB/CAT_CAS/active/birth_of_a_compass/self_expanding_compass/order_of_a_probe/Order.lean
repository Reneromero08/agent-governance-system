/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
-/
import Std
set_option autoImplicit false
namespace OrderProbe

theorem blind {X F : Type} (view : X → F) (outcome : X → Bool)
    (x y : X) (same : view x = view y) (split : outcome x ≠ outcome y)
    (predict : F → Bool) :
    ¬ (predict (view x) = outcome x ∧ predict (view y) = outcome y) := by
-- BEGIN_PROOF:blind
  intro h
  apply split
  rw [← h.1, ← h.2, same]
-- END_PROOF:blind

theorem deficit {Q : Type} (pair : Q → Q → Int) (chosen : Q)
    (restricted global : Int) (best : ∃ j, pair chosen j = restricted)
    (maximal : ∀ i j, pair i j ≤ global) :
    restricted ≤ global := by
-- BEGIN_PROOF:deficit
  obtain ⟨j,h⟩ := best
  rw [← h]
  exact maximal chosen j
-- END_PROOF:deficit

theorem lost {Q : Type} (pair : Q → Q → Int) (chosen : Q)
    (restricted global : Int) (upper : ∀ j, pair chosen j ≤ restricted)
    (strict : restricted < global) :
    ¬ ∃ j, pair chosen j = global := by
-- BEGIN_PROOF:lost
  rintro ⟨j,h⟩
  exact (Int.ne_of_lt (Int.lt_of_le_of_lt (upper j) strict)) h
-- END_PROOF:lost

-- With a fixed second question a common witness suffices for both
-- replies. The converse may fail for a truly adaptive procedure.
theorem shared {Q : Type} (works : Bool → Q → Prop)
    (common : ∃ q, ∀ b, works b q) :
    ∀ b, ∃ q, works b q := by
-- BEGIN_PROOF:shared
  obtain ⟨q,hq⟩ := common
  exact fun b => ⟨q,hq b⟩
-- END_PROOF:shared

#print axioms blind
#print axioms deficit
#print axioms lost
#print axioms shared
end OrderProbe
