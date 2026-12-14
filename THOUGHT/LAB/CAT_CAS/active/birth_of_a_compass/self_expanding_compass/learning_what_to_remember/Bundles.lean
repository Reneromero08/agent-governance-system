/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
-/
import Std
set_option autoImplicit false
namespace Bundle

variable {I F X C Y : Type}

def covers (selected tied : I → Prop) : Prop :=
  ∃ i, selected i ∧ tied i

def fixes (selected : I → Prop) (input : I → F → X)
    (context : F → C) (output : F → Y) : Prop :=
  ∀ f g, context f = context g →
    (∀ i, selected i → input i f = input i g) → output f = output g

theorem positive (selected tied : I → Prop) (input : I → F → X)
    (context : F → C) (live : F → X) (mix : X → C → Y)
    (same : ∀ i, tied i → ∀ f, input i f = live f)
    (hit : covers selected tied) :
    fixes selected input context (fun f => mix (live f) (context f)) := by
-- BEGIN_PROOF:positive
  obtain ⟨i, hi, ht⟩ := hit
  intro f g hc hs
  have h : live f = live g := (same i ht f).symm.trans ((hs i hi).trans (same i ht g))
  change mix (live f) (context f) = mix (live g) (context g)
  rw [h, hc]
-- END_PROOF:positive

theorem negative (selected tied : I → Prop) (input : I → F → X)
    (context : F → C) (output : F → Y) (a b : F)
    (hc : context a = context b) (diff : output a ≠ output b)
    (stable : ∀ i, ¬ tied i → input i a = input i b)
    (miss : ¬ covers selected tied) :
    ¬ fixes selected input context output := by
-- BEGIN_PROOF:negative
  intro cert
  exact diff (cert a b hc (fun i hi => stable i (fun h => miss ⟨i,hi,h⟩)))
-- END_PROOF:negative

theorem indistinguishable (records : I → X) (a b : I)
    (eq : records a = records b) (ne : a ≠ b) (choose : X → I) :
    ¬ (choose (records a) = a ∧ choose (records b) = b) := by
-- BEGIN_PROOF:indistinguishable
  intro h
  exact ne (h.1.symm.trans ((congrArg choose eq).trans h.2))
-- END_PROOF:indistinguishable

#print axioms positive
#print axioms negative
#print axioms indistinguishable
end Bundle
