/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
-/
import Std
set_option autoImplicit false
namespace Classes

theorem identified {K : Type} (add : K → K → K) (localChange : K → Prop)
    (u : K) (span : ∀ x, localChange x ∨ localChange (add x u))
    (f : K → Bool) (law : ∀ x y, f (add x y) = xor (f x) (f y))
    (small : ∀ x, localChange x → f x = false)
    (nonzero : ∃ x, f x = true) : ∀ x, f x = false ↔ localChange x := by
-- BEGIN_PROOF:identified
  obtain ⟨w, hw⟩ := nonzero
  have hu : f u = true := by
    rcases span w with h | h
    · have z := small w h
      rw [hw] at z
      contradiction
    · have z := small _ h
      rw [law, hw] at z
      cases p : f u <;> simp_all
  intro x
  constructor
  · intro hx
    rcases span x with h | h
    · exact h
    · have z := small _ h
      rw [law, hx, hu] at z
      contradiction
  exact small x
-- END_PROOF:identified

theorem incompatible {K : Type} (localChange : K → Prop)
    (spans : ∀ x, localChange x) (f : K → Bool)
    (small : ∀ x, localChange x → f x = false) :
    ¬∃ x, f x = true := by
-- BEGIN_PROOF:incompatible
  rintro ⟨x,h⟩
  rw [small x (spans x)] at h
  contradiction
-- END_PROOF:incompatible

theorem unobserved {K V : Type} (H : K → V) (f : K → Bool)
    (a b : K) (agree : H a = H b) (change : f a ≠ f b) (estimate : V → Bool) :
    ¬(estimate (H a) = f a ∧ estimate (H b) = f b) := by
-- BEGIN_PROOF:unobserved
  intro h
  exact change (h.1.symm.trans ((congrArg estimate agree).trans h.2))
-- END_PROOF:unobserved

#print axioms identified
#print axioms incompatible
#print axioms unobserved
end Classes
