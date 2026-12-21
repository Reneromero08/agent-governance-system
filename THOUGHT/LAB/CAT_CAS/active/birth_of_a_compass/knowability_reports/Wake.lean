/-
FRAME: readout
OFF-FRAME: active identification and control of a hidden linear plant
CARRIER: catalytic_tape
REPRO: python3 -B audit_wake.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing predictive coordinates from a single trajectory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software control, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Wake

-- The generating rows need not be independent. The four operations
-- below are abstract so this applies to exact rational frames too.
variable {K V : Type}
inductive Span (add : V → V → V) (sm : K → V → V) (paid : V → Prop) : V → Prop
  | gen {x} : paid x → Span add sm paid x
  | plus {x y} : Span add sm paid x → Span add sm paid y → Span add sm paid (add x y)
  | scale (k : K) {x} : Span add sm paid x → Span add sm paid (sm k x)

-- After stopping, zero-input shift maps every paid row back into the span.
theorem stable (add : V → V → V) (sm : K → V → V) (paid : V → Prop)
    (f : V → V) (fa : ∀ x y, f (add x y) = add (f x) (f y))
    (fs : ∀ k x, f (sm k x) = sm k (f x))
    (step : ∀ x, paid x → Span add sm paid (f x))
    {x : V} (hx : Span add sm paid x) : Span add sm paid (f x) := by
-- BEGIN_PROOF:stable
  induction hx with
  | gen h => exact step _ h
  | plus _ _ l r => rw [fa]; exact .plus l r
  | scale k _ ih => rw [fs]; exact .scale k ih
-- END_PROOF:stable

-- f advances a frame and places zero in its new input slot.
theorem future (add : V → V → V) (sm : K → V → V) (paid : V → Prop)
    (f : V → V) (fa : ∀ x y, f (add x y) = add (f x) (f y))
    (fs : ∀ k x, f (sm k x) = sm k (f x))
    (step : ∀ x, paid x → Span add sm paid (f x))
    (b : V) (hb : Span add sm paid b)
    (v : Nat → V) (u : Nat → K) (start : Span add sm paid (v 0))
    (run : ∀ i, v (i+1) = add (f (v i)) (sm (u i) b)) (n : Nat) :
    Span add sm paid (v n) := by
-- BEGIN_PROOF:future
  induction n with
  | zero => exact start
  | succ n ih =>
    rw [run]
    exact .plus (stable add sm paid f fa fs step ih) (.scale _ hb)
-- END_PROOF:future

theorem agree (add : V → V → V) (sm : K → V → V) (paid : V → Prop)
    (sum mul : K → K → K) (p q : V → K)
    (pa : ∀ x y, p (add x y) = sum (p x) (p y))
    (qa : ∀ x y, q (add x y) = sum (q x) (q y))
    (ps : ∀ k x, p (sm k x) = mul k (p x))
    (qs : ∀ k x, q (sm k x) = mul k (q x))
    (same : ∀ x, paid x → p x = q x)
    {x : V} (h : Span add sm paid x) : p x = q x := by
-- BEGIN_PROOF:agree
  induction h with
  | gen hp => exact same _ hp
  | plus _ _ l r => rw [pa, qa, l, r]
  | scale _ _ ih => rw [ps, qs, ih]
-- END_PROOF:agree

-- A fixed tape gives two equal outputs. B and C are the two
-- precomputed filtered input sequences, scaled to integers.
theorem twins (d : Nat) (hd : 0 < d) (x y b c : Nat → Int)
    (first : ∀ t, t < d → x t = b t - c t ∧ y t = x t)
    (left : ∀ t, x (t+d) = b t) (right : ∀ t, y (t+d) = y t + c t)
    (filter : ∀ t, t+2*d ≤ 4*d-2 → b (t+d) - c (t+d) = b t)
    (n : Nat) (hn : n ≤ 4*d-2) : x n = y n := by
-- BEGIN_PROOF:twins
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases small : n < d
    · exact (first n small).2.symm
    obtain ⟨t, ht⟩ : ∃ t, n = t+d := ⟨n-d, by omega⟩
    have eq := ih t (by omega) (by omega)
    have h : x t = b t - c t := by
      by_cases lt : t < d
      · exact (first t lt).1
      obtain ⟨j, hj⟩ : ∃ j, t = j+d := ⟨t-d, by omega⟩
      rw [hj, left, filter j (by omega)]
    rw [ht, left, right, ← eq, h]
    omega
-- END_PROOF:twins

theorem deadline (d k t : Nat) (hd : d > 0) (hk : k ≤ d)
    (early : d+k-1 ≤ t) (seen : t + (2*d-k) ≤ 3*d-1) :
    t = d+k-1 := by
-- BEGIN_PROOF:deadline
  omega
-- END_PROOF:deadline

end Wake
#print axioms Wake.stable
#print axioms Wake.future
#print axioms Wake.agree
#print axioms Wake.twins
#print axioms Wake.deadline
