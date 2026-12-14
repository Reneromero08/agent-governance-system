/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B audit.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, preserve the actual inherited representation when the learning capacity changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible neural write stress test, no policy promotion
-/
import Std
set_option autoImplicit false

namespace Columns

variable {X H Y A : Type}

-- Each block may change away from the legacy subspace.
theorem preserve (embed : X → A) (pad : H → A)
    (hidden : X → H) (out : H → Y)
    (project₁ project₂ : A → A) (read₁ read₂ : A → Y)
    (h₁ : ∀ x, project₁ (embed x) = pad (hidden x))
    (h₂ : ∀ x, project₂ (embed x) = pad (hidden x))
    (r₁ : ∀ h, read₁ (pad h) = out h)
    (r₂ : ∀ h, read₂ (pad h) = out h) (x : X) :
    read₁ (project₁ (embed x)) = read₂ (project₂ (embed x)) := by
-- BEGIN_PROOF:preserve
  rw [h₁, h₂, r₁, r₂]
-- END_PROOF:preserve

-- A single output of an integer linear map on a zero-padded input.
theorem unused (base : Int) (cols : List Int) :
    base + (cols.map (fun w => w * 0)).sum = base := by
-- BEGIN_PROOF:unused
  have h : (cols.map (fun w => w * 0)).sum = 0 := by
    induction cols with
    | nil => rfl
    | cons x xs ih => rw [List.map_cons, List.sum_cons, ih, Int.mul_zero, Int.add_zero]
  rw [h, Int.add_zero]
-- END_PROOF:unused

#print axioms preserve
#print axioms unused
end Columns
