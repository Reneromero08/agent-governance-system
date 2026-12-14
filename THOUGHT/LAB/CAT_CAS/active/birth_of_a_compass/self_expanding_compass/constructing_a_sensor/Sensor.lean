/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
-/
import Std
set_option autoImplicit false
namespace Sensors

theorem repeatable {M : Type} (read : M → Bool) (add : M → M → M)
    (linear : ∀ x y, read (add x y) = xor (read x) (read y))
    (n : M) (x : M) : read (add x n) = read x ↔ read n = false := by
-- BEGIN_PROOF:repeatable
  rw [linear]
  cases read x <;> cases read n <;> decide
-- END_PROOF:repeatable

theorem complete {M R : Type} (tappable stable : R → Prop)
    (test : R → M → Bool) (x : M) :
    (∀ r, (tappable r ∧ stable r) → test r x = false) ↔
    ¬∃ r, tappable r ∧ stable r ∧ test r x = true := by
-- BEGIN_PROOF:complete
  constructor
  · rintro hall ⟨r,hr,hs,hx⟩
    rw [hall r ⟨hr,hs⟩] at hx
    contradiction
  · intro h r hr
    cases e : test r x with
    | false => rfl
    | true => exact False.elim (h ⟨r,hr.1,hr.2,e⟩)
-- END_PROOF:complete

theorem equalClass {M D : Type} (signal target : M → Bool)
    (sensor : M → D) (gauge : D → Bool)
    (offset : ∀ x, signal x = xor (target x) (gauge (sensor x)))
    (x y : M) (same : sensor x = sensor y) :
    xor (signal x) (signal y) = xor (target x) (target y) := by
-- BEGIN_PROOF:equalClass
  rw [offset x, offset y, same]
  cases target x <;> cases target y <;> cases gauge (sensor y) <;> decide
-- END_PROOF:equalClass

theorem lost {M D : Type} (sensor : M → D) (target : M → Bool)
    (x y : M) (same : sensor x = sensor y) (different : target x ≠ target y) :
    ∀ f : D → Bool, ¬ (f (sensor x) = target x ∧ f (sensor y) = target y) := by
-- BEGIN_PROOF:lost
  intro f h
  exact different (h.1.symm.trans ((congrArg f same).trans h.2))
-- END_PROOF:lost

#print axioms repeatable
#print axioms complete
#print axioms equalClass
#print axioms lost
end Sensors
