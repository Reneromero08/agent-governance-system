/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
-/
import Std
set_option autoImplicit false
namespace Value

-- Repeating an already incorporated observation has zero marginal effect.
theorem repeatFilter {X : Type} (p q : X → Prop) (x : X) :
    ((p x ∧ q x) ∧ q x) ↔ (p x ∧ q x) := by
-- BEGIN_PROOF:repeatFilter
  exact ⟨fun h => h.1, fun h => ⟨h,h.2⟩⟩
-- END_PROOF:repeatFilter

-- A refutation of the current choice can defeat the entire old language.
theorem exhausted {X : Type} (live : X → Prop) (vote : X → Bool)
    (works : Bool → Prop) (b : Bool) (wrong : ¬ works b)
    (agree : ∀ x, live x → vote x = b) :
    ¬ ∃ x, live x ∧ works (vote x) := by
-- BEGIN_PROOF:exhausted
  rintro ⟨x,h,g⟩
  rw [agree x h] at g
  exact wrong g
-- END_PROOF:exhausted

-- Compile the second family before or after checking the trigger.
theorem cache {X T : Type} (fits : X → T → Prop)
    (log : List T) (t : T) (x : X) :
    (∀ a ∈ t :: log, fits x a) ↔ (∀ a ∈ log, fits x a) ∧ fits x t := by
-- BEGIN_PROOF:cache
  constructor
  · intro h
    exact ⟨fun a ha => h a (List.mem_cons_of_mem _ ha), h t List.mem_cons_self⟩
  · rintro ⟨h,g⟩ a ha
    rcases List.mem_cons.mp ha with rfl | hm
    · exact g
    · exact h a hm
-- END_PROOF:cache

-- Nonempty unanimous release is correct if a valid rule remains.
theorem use {X : Type} (live : X → Prop) (vote : X → Bool)
    (works : Bool → Prop) (b : Bool)
    (existsGood : ∃ x, live x ∧ works (vote x))
    (unanimous : ∀ x, live x → vote x = b) : works b := by
-- BEGIN_PROOF:use
  obtain ⟨x,h,g⟩ := existsGood
  rw [unanimous x h] at g
  exact g
-- END_PROOF:use

#print axioms repeatFilter
#print axioms exhausted
#print axioms cache
#print axioms use
end Value
