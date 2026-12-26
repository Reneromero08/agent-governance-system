-- Post-score. Apply the same induction in chronological order on the
-- left and reverse order on the right. A legal seam is a separate test.
set_option autoImplicit false
namespace RetraceLimits
universe u
variable {S : Type u}

def matchesPrefix (p truth : Nat → S) (n : Nat) : Prop :=
  ∀ i, i ≤ n → p i = truth i

def agrees (step : Nat → S → S) (truth : Nat → S) (n : Nat) : Prop :=
  ∀ i, i < n → step i (truth i) = truth (i+1)

theorem segment (step : Nat → S → S) (p truth : Nat → S)
    (start : p 0 = truth 0) (run : ∀ i, p (i+1) = step i (p i)) (n : Nat) :
    matchesPrefix p truth n ↔ agrees step truth n := by
  constructor
  · intro h i lt
    have hi := h i (by omega)
    have hj := h (i+1) (by omega)
    rw [← hi, ← run, hj]
  · intro h i
    induction i with
    | zero => intro; exact start
    | succ j ih =>
      intro le
      rw [run, ih (by omega)]
      exact h j (by omega)

theorem seam (left right : Nat → S → S) (p q front back : Nat → S)
    (p0 : p 0 = front 0) (q0 : q 0 = back 0)
    (f : ∀ i, p (i+1) = left i (p i)) (b : ∀ i, q (i+1) = right i (q i))
    (n k : Nat) (inside : k < n) (legal : Prop) :
    (matchesPrefix p front k ∧ matchesPrefix q back (n - (k+1)) ∧ legal) ↔
    (agrees left front k ∧ agrees right back (n - (k+1)) ∧ legal ∧ k < n) := by
  rw [segment left p front p0 f, segment right q back q0 b]
  simp only [inside, and_true]

theorem irreversible (belief : Nat → S) (truth : S) (i : Nat)
    (freeze : ∀ j, i ≤ j → belief j = belief i)
    (wrong : belief i ≠ truth) : ∀ j, i ≤ j → belief j ≠ truth := by
  intro j le eq
  exact wrong ((freeze j le).symm.trans eq)
end RetraceLimits
