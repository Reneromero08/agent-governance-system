-- Conditional combinator facts, independent of the floating point implementation.
set_option autoImplicit false
namespace Faultline
universe u
variable {A : Type u}

theorem split (l m r : A) (different : l ≠ r) :
    l ≠ m ∨ m ≠ r := by
  by_cases h : l = m
  · exact Or.inr (fun e => different (h.trans e))
  · exact Or.inl h

theorem directed (l m r : A) (different : l ≠ r) (same : l = m) :
    m ≠ r := fun e => different (same.trans e)

theorem constantFails (x y : A) (h : x ≠ y) :
    ¬ (∀ l m r : A, l ≠ r → l ≠ m) ∧ ¬ (∀ l m r : A, l ≠ r → m ≠ r) := by
  exact ⟨fun ok => ok x x y h rfl,fun ok => ok x y y h rfl⟩

theorem shrinks (l r : Nat) (h : l+1 < r) :
    l < (l+r)/2 ∧ (l+r)/2 < r := by omega

theorem adjacent (f : Nat → A) (k : Nat) (h : f 0 ≠ f k) :
    ∃ j, j < k ∧ f j ≠ f (j+1) := by
  induction k with
  | zero => exact False.elim (h rfl)
  | succ k ih =>
    by_cases e : f k = f (k+1)
    · obtain ⟨j,hj,d⟩ := ih (fun a => h (a.trans e))
      exact ⟨j,by omega,d⟩
    · exact ⟨k,by omega,e⟩

theorem invisible {B : Type u} (test : A → B) (l r : A) (agree : test l = test r)
    (contrast : l ≠ r) : ¬ ∃ g : B → A, g (test l) = l ∧ g (test r) = r := by
  rintro ⟨g,a,b⟩
  exact contrast (a.symm.trans ((congrArg g agree).trans b))

end Faultline
