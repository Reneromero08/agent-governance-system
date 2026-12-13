/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
-/
import Std
set_option autoImplicit false
namespace Probe

theorem sameStop {S : Type} (f g : S → Bool) (live : S → Prop) (bit : Bool)
    (shift : ∀ x, g x = xor (f x) bit) :
    (∀ a b, live a → live b → f a = f b) ↔
      (∀ a b, live a → live b → g a = g b) := by
-- BEGIN_PROOF:sameStop
  constructor
  · intro h a b ha hb
    rw [shift a, shift b, h a b ha hb]
  · intro h a b ha hb
    have t := h a b ha hb
    rw [shift a, shift b] at t
    cases bit <;> cases h1 : f a <;> cases h2 : f b <;> simp_all
-- END_PROOF:sameStop

theorem identicalHistory {S Q A R : Type} (reply : S → Q → A) (a b : S)
    (same : ∀ q, reply a q = reply b q) (observer : (Q → A) → R) :
    observer (reply a) = observer (reply b) := by
-- BEGIN_PROOF:identicalHistory
  exact congrArg observer (funext same)
-- END_PROOF:identicalHistory

theorem preserved {S A : Type} (live : S → Prop) (response : S → A)
    (s : S) (h : live s) (a : A) (ha : response s = a) :
    (fun x => live x ∧ response x = a) s := by
-- BEGIN_PROOF:preserved
  exact ⟨h,ha⟩
-- END_PROOF:preserved

theorem transport {S A : Type} (price : S → A → Nat) (live : S → Prop)
    (s : S) (h : live s) (x : A) (k : Nat)
    (cert : ∀ w, live w → price w x = k ∧ ∀ y, k ≤ price w y) :
    price s x = k ∧ ∀ y, k ≤ price s y := by
-- BEGIN_PROOF:transport
  exact cert s h
-- END_PROOF:transport

#print axioms sameStop
#print axioms identicalHistory
#print axioms preserved
#print axioms transport
end Probe
