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

namespace OnePort

variable {I A : Type}

-- True denotes a negative sign. The input p is the preimage
-- of the one visible port in the frame permutation.
def row (dest : A → I → I) (tag : A → I → Bool)
    (p : I) (perm : I → I) (s : I → Bool) (a : A) : I × Bool :=
  (perm (dest a p), xor (tag a p) (xor (s p) (s (dest a p))))

theorem right_cancel (a b c : Bool) (h : xor a c = xor b c) : a = b := by
-- BEGIN_PROOF:right_cancel
  cases a <;> cases b <;> cases c <;> simp_all
-- END_PROOF:right_cancel

theorem recover (dest : A → I → I) (tag : A → I → Bool)
    (reach : ∀ i k, i ≠ k → ∃ a, dest a i = k)
    (test : ∀ i j, i ≠ j → ∃ a b, dest a i = dest b i ∧ tag a i ≠ tag b i ∧
       dest a j = dest b j ∧ tag a j = tag b j)
    (p q : I) (f g : I → I) (s t : I → Bool) (visible : f p = g q)
    (same : ∀ a, row dest tag p f s a = row dest tag q g t a) :
    p = q ∧ (∀ k, f k = g k) ∧ (∀ k, xor (s p) (s k) = xor (t q) (t k)) := by
-- BEGIN_PROOF:recover
  have eq : p = q := by
    apply Classical.byContradiction
    intro h
    obtain ⟨a,b,ip,ine,jp,je⟩ := test p q h
    have ha := congrArg Prod.snd (same a)
    have hb := congrArg Prod.snd (same b)
    simp only [row,ip,jp,je] at ha hb
    exact ine (right_cancel _ _ _ (ha.trans hb.symm))
  subst q
  refine ⟨rfl, ?_, ?_⟩
  · intro k
    by_cases h : p = k
    · exact h ▸ visible
    obtain ⟨a,ha⟩ := reach p k h
    have x := congrArg Prod.fst (same a)
    simpa only [row, ha] using x
  · intro k
    by_cases h : p = k
    · subst k
      simp
    obtain ⟨a,ha⟩ := reach p k h
    have x := congrArg Prod.snd (same a)
    simp only [row,ha] at x
    cases v : tag a p <;> simp [v] at x <;> exact x
-- END_PROOF:recover

theorem diagonal (dest : A → I → I) (tag : A → I → Bool)
    (fixed : ∀ a p, dest a p = p) (p : I) (f : I → I) (s t : I → Bool) (a : A) :
    row dest tag p f s a = row dest tag p f t a := by
-- BEGIN_PROOF:diagonal
  simp [row, fixed]
-- END_PROOF:diagonal

#print axioms right_cancel
#print axioms recover
#print axioms diagonal
end OnePort
