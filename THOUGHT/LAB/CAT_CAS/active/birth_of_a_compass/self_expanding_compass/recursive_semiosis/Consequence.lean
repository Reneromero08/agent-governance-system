/-
FRAME: bridge
CONSTRUCTION INPUTS: public finite machines, pulse observations, unresolved button assignments and Reader 77
VERIFICATION INPUTS: all physical assignments and both target starts, paired controls
CARRIER: catalytic_tape
REPRO: python -B run78.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an inferred relation generate the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic finite state machines and a reversible software register
-/
import Std
set_option autoImplicit false
namespace Consequence78

theorem retain {M : Type} (p : M → Bool) (l : List M) (m : M)
    (hm : m ∈ l) (hp : p m = true) : m ∈ l.filter p := by
-- BEGIN_PROOF:retain
  exact List.mem_filter.mpr ⟨hm, hp⟩
-- END_PROOF:retain

theorem decode {M W : Type} (p : M → Bool) (l : List M) (m : M)
    (hm : m ∈ l) (hp : p m = true) (gen : List M → W)
    (lamp : W → M → Bool → Bool) (a : Bool)
    (sep : ∀ i ∈ l.filter p, ∀ s, lamp (gen (l.filter p)) i s = (a ^^ s))
    (actual : Bool) : (a ^^ lamp (gen (l.filter p)) m actual) = actual := by
-- BEGIN_PROOF:decode
  rw [sep m (retain p l m hm hp) actual]
  cases a <;> cases actual <;> rfl
-- END_PROOF:decode

theorem forced {W : Type} (works : Bool → W → Prop)
    (disjoint : ∀ w, works false w → ¬ works true w)
    (choose : Bool → W) (ok : ∀ b, works b (choose b)) :
    choose false ≠ choose true := by
-- BEGIN_PROOF:forced
  intro h
  have h0 := ok false
  rw [h] at h0
  exact disjoint _ h0 (ok true)
-- END_PROOF:forced

#print axioms retain
#print axioms decode
#print axioms forced
end Consequence78
