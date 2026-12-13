/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
-/
import Std
set_option autoImplicit false
namespace Continuations

theorem competing (menu : Fin 12 → Fin 8) (l r : Fin 12 → Fin 4)
    (joint : ∀ a b, l a = l b → r a = r b → a = b)
    (f g : Fin 8 → Fin 4) :
    ¬ ((∀ a, f (menu a) = l a) ∧ (∀ a, g (menu a) = r a)) := by
-- BEGIN_PROOF:competing
  rintro ⟨left,right⟩
  have inj : ∀ a b, menu a = menu b → a = b := by
    intro a b eq
    apply joint
    · rw [← left a, ← left b, eq]
    · rw [← right a, ← right b, eq]
  have nd : ((List.finRange 12).map menu).Nodup := by
    apply List.pairwise_map.mpr
    exact List.Pairwise.imp (fun ne h => ne (inj _ _ h)) (List.nodup_finRange 12)
  have bound := nd.length_le_of_subset (l₂ := List.finRange 8)
    (fun ⦃x⦄ _ => List.mem_finRange x)
  rw [List.length_map,List.length_finRange,List.length_finRange] at bound
  exact (by decide : ¬12 ≤ 8) bound
-- END_PROOF:competing

theorem parity (a b c d : Bool) :
    (xor a b = xor c d) ↔ (xor a c = xor b d) := by
-- BEGIN_PROOF:parity
  cases a <;> cases b <;> cases c <;> cases d <;> decide
-- END_PROOF:parity

theorem family {X : Type} (x : X) (f g : X → Bool) (h : f x ≠ g x)
    (reply : Bool) : ¬ (reply = f x ∧ reply = g x) := by
-- BEGIN_PROOF:family
  intro p
  exact h (p.1.symm.trans p.2)
-- END_PROOF:family

#print axioms competing
#print axioms parity
#print axioms family
end Continuations
