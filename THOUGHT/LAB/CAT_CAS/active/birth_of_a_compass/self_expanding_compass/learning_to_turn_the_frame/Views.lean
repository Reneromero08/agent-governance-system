/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
-/
import Std
set_option autoImplicit false

namespace Views
variable {X A Y : Type}

def travel (step : A → X → X) : List A → X → X
  | [], x => x
  | a :: w, x => travel step w (step a x)

def distinguish (see : X → Y) (step : A → X → X) : Nat → X → X → Prop
  | 0, x, y => see x ≠ see y
  | n+1, x, y => see x ≠ see y ∨ ∃ a, distinguish see step n (step a x) (step a y)

theorem exactWord (see : X → Y) (step : A → X → X) (n : Nat) (x y : X) :
    distinguish see step n x y ↔
    ∃ w, w.length ≤ n ∧ see (travel step w x) ≠ see (travel step w y) := by
-- BEGIN_PROOF:exactWord
  induction n generalizing x y with
  | zero =>
    simp [distinguish, travel]
  | succ n ih =>
    rw [distinguish]
    constructor
    · rintro (h | ⟨a,h⟩)
      · exact ⟨[], Nat.zero_le _, h⟩
      · obtain ⟨w, len, ne⟩ := (ih _ _).mp h
        exact ⟨a :: w, Nat.succ_le_succ len, ne⟩
    · rintro ⟨w,len,ne⟩
      cases w with
      | nil => exact Or.inl ne
      | cons a w =>
        exact Or.inr ⟨a,(ih _ _).mpr ⟨w,Nat.le_of_succ_le_succ len,ne⟩⟩
-- END_PROOF:exactWord

theorem indistinguishable (see : X → Y) (step : A → X → X) (same : X → X → Prop)
    (output : ∀ x y, same x y → see x = see y)
    (closed : ∀ a x y, same x y → same (step a x) (step a y))
    (w : List A) (x y : X) (h : same x y) :
    see (travel step w x) = see (travel step w y) := by
-- BEGIN_PROOF:indistinguishable
  induction w generalizing x y with
  | nil => exact output x y h
  | cons a w ih => exact ih _ _ (closed a x y h)
-- END_PROOF:indistinguishable

#print axioms exactWord
#print axioms indistinguishable
end Views
