-- Logical boundary of a forward/backward splice. The sender path stays hidden.
set_option autoImplicit false
namespace Retrace
universe u
variable {T : Type u}

def splice (p q : Nat → T) (k i : Nat) : T := if i ≤ k then p i else q i

theorem exactSplice (p q real : Nat → T) (k : Nat)
    (left : ∀ i, i ≤ k → p i = real i)
    (right : ∀ i, k < i → q i = real i) :
    ∀ i, splice p q k i = real i := by
  intro i
  unfold splice
  split
  · exact left i (by omega)
  · exact right i (by omega)

theorem localBridge (a : Nat → T → T) (p q real : Nat → T) (k : Nat)
    (run : real (k+1) = a k (real k))
    (l : p k = real k) (r : q (k+1) = real (k+1)) :
    a k (p k) = q (k+1) := by rw [l, r, run]

theorem sameEndpointDifferentHistory :
    (∀ x : Int, (x + 1) - 1 = x) ∧ (∀ x : Int, x + 1 ≠ x) := by
  constructor <;> intro x <;> omega

theorem needsNewReader (legal : Nat → Nat → Prop) (k i j : Nat)
    (old : ∀ a b, a < k → b < k → ¬ legal a b)
    (l : i ≤ k) (r : j ≤ k) (found : legal i j) : i = k ∨ j = k := by
  by_cases h : i = k
  · exact Or.inl h
  by_cases g : j = k
  · exact Or.inr g
  exact False.elim (old i j (by omega) (by omega) found)

theorem extensionBudget (score : Nat → Nat) (n limit : Nat)
    (grows : ∀ i, i < n → score i < score (i+1))
    (cap : score n ≤ limit) : score 0 + n ≤ limit := by
  have aux : ∀ i, i ≤ n → score 0 + i ≤ score i := by
    intro i
    induction i with
    | zero => intro; omega
    | succ j ih =>
      intro h
      have a := ih (by omega)
      have b := grows j (by omega)
      omega
  exact Nat.le_trans (aux n (Nat.le_refl n)) cap
end Retrace
