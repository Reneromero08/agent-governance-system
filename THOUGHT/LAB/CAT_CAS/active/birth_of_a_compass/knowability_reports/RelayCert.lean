/-
FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay_cert.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using measured contradictions to design later tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
-/
import Std
set_option autoImplicit false
namespace RelayCert

-- A true difference along a model-invisible move forces an error at
-- one of two points for every displacement leaving the truth invariant.
theorem paired {S A : Type} (f g : S → A) (x y : S)
    (diff : f x ≠ f y) (same : g x = g y) :
    f x ≠ g x ∨ f y ≠ g y := by
-- BEGIN_PROOF:paired
  by_cases h : f x = g x
  · exact Or.inr (fun hy => diff (h.trans (same.trans hy.symm)))
  · exact Or.inl h
-- END_PROOF:paired

-- If all points of a model fiber have the original true reading,
-- one error there implies an error everywhere on that fiber.
theorem flat {S A : Type} (f g : S → A) (x : S)
    (bad : f x ≠ g x) (flatOn : ∀ y, g y = g x → f y = f x) :
    ∀ y, g y = g x → f y ≠ g y := by
-- BEGIN_PROOF:flat
  intro y h eq
  exact bad ((flatOn y h).symm.trans (eq.trans h))
-- END_PROOF:flat

-- An actual role exists on a full chart. Every rejected role has
-- a recorded distinguishing offset. Therefore the survivor is forced.
theorem forced {B X O : Type} (actual chosen : B) (device : X → O)
    (expected : B → X → O)
    (real : ∀ x, device x = expected actual x)
    (ruled : ∀ b, b ≠ chosen → ∃ x, device x ≠ expected b x) :
    actual = chosen := by
-- BEGIN_PROOF:forced
  by_cases h : actual = chosen
  · exact h
  · obtain ⟨x, contra⟩ := ruled actual h
    exact False.elim (contra (real x))
-- END_PROOF:forced

end RelayCert
#print axioms RelayCert.paired
#print axioms RelayCert.flat
#print axioms RelayCert.forced
