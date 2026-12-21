/-
FRAME: readout
OFF-FRAME: adaptive diagnosis on anonymous directory services
CARRIER: catalytic_tape
REPRO: python3 -B audit_bough.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring which earlier answers have to generate new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Bough

-- Each pattern is described by either no hit or one least positive test.
theorem representative {X I : Type} (p : I → X → Prop) (x : X)
    (nested : ∀ i j, p i x → p j x →
      (∀ y, p i y → p j y) ∨ (∀ y, p j y → p i y)) (batch : List I) :
    (∀ j ∈ batch, ¬ p j x) ∨
    ∃ i ∈ batch, p i x ∧ ∀ j ∈ batch, p j x ↔ (∀ y, p i y → p j y) := by
-- BEGIN_PROOF:representative
  induction batch with
  | nil => exact Or.inl (by simp)
  | cons a tail ih =>
    by_cases h : p a x
    · right
      rcases ih with miss | ⟨i, hi, hit, least⟩
      · refine ⟨a, by simp, h, ?_⟩
        intro j hj
        constructor
        · intro pos
          rcases List.mem_cons.mp hj with rfl | mem
          · exact fun _ t => t
          · exact False.elim (miss j mem pos)
        · exact fun incl => incl x h
      · rcases nested a i h hit with ai | ia
        · refine ⟨a, by simp, h, ?_⟩
          intro j hj
          constructor
          · intro pos
            rcases List.mem_cons.mp hj with rfl | mem
            · exact fun _ t => t
            · exact fun y t => (least j mem).mp pos y (ai y t)
          · exact fun incl => incl x h
        · refine ⟨i, List.mem_cons_of_mem _ hi, hit, ?_⟩
          intro j hj
          rcases List.mem_cons.mp hj with rfl | mem
          · exact iff_of_true h ia
          · exact least j mem
    · rcases ih with miss | ⟨i, hi, hit, least⟩
      · left
        intro j hj
        rcases List.mem_cons.mp hj with rfl | mem
        · exact h
        · exact miss j mem
      · refine Or.inr ⟨i, List.mem_cons_of_mem _ hi, hit, ?_⟩
        intro j hj
        rcases List.mem_cons.mp hj with rfl | mem
        · exact iff_of_false h (fun incl => h (incl x hit))
        · exact least j mem
-- END_PROOF:representative

-- A parallel batch of size two or greater loses at least one quarter.
theorem batchLoss (n : Nat) : 4 * ((n+2)+1) ≤ 3 * 2^(n+2) := by
-- BEGIN_PROOF:batchLoss
  induction n with
  | zero => decide
  | succ n ih =>
    rw [show n.succ+2 = (n+2).succ by omega, Nat.pow_succ, ← Nat.mul_assoc]
    omega
-- END_PROOF:batchLoss

-- A full transcript space leaves no pattern for a sound alarm.
theorem noAlarm {T : Type} (used possible : List T)
    (unique : used.Nodup) (fits : used ⊆ possible)
    (full : used.length = possible.length) (alarm : T → Prop)
    (sound : ∀ t ∈ used, ¬ alarm t) : ∀ t ∈ possible, ¬ alarm t := by
-- BEGIN_PROOF:noAlarm
  intro t ht htAlarm
  have fresh : t ∉ used := fun h => sound t h htAlarm
  have distinct := List.nodup_cons.mpr ⟨fresh, unique⟩
  have sub : t :: used ⊆ possible := by
    intro y hy
    rcases List.mem_cons.mp hy with rfl | old
    · exact ht
    · exact fits old
  have bound := distinct.length_le_of_subset sub
  rw [List.length_cons] at bound
  omega
-- END_PROOF:noAlarm

end Bough
#print axioms Bough.representative
#print axioms Bough.batchLoss
#print axioms Bough.noAlarm
