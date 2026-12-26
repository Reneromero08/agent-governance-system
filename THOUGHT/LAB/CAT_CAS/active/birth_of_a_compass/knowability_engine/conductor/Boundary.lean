/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Boundary

-- Local unweighted square coefficient, conditional on the descent law.
-- h counts the first step, p the steps at a repeated conductor prime.
def square (p h : Nat) (base : Nat -> Nat) : Nat -> Nat -> Nat
  | 0, j => base j
  | _+1, 0 => 1
  | 1, j+1 => h * base j
  | e+2, j+1 => p * square p h base (e+1) j

theorem threshold (p h : Nat) (base : Nat -> Nat)
    (hp : p % 2 = 1) (hh : h % 2 = 0) (hb : ∀ n, base n % 2 = 1) (e j : Nat) :
    square p h base e j % 2 = if 0 < e ∧ e ≤ j then 0 else 1 := by
-- BEGIN_PROOF:threshold
  induction e generalizing j with
  | zero => simp [square, hb]
  | succ e ih =>
    cases j with
    | zero => simp [square]
    | succ j =>
      cases e with
      | zero => simp [square, Nat.mul_mod, hh]
      | succ e =>
        rw [square, Nat.mul_mod, hp, ih]
        split <;> split <;> first | rfl | omega
-- END_PROOF:threshold

theorem odd_product (xs : List Nat) :
    xs.prod % 2 = 1 ↔ ∀ x ∈ xs, x % 2 = 1 := by
-- BEGIN_PROOF:odd_product
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.prod_cons, List.forall_mem_cons, ← ih]
    rw [Nat.mul_mod]
    have hx : x % 2 = 0 ∨ x % 2 = 1 := by omega
    have ht : xs.prod % 2 = 0 ∨ xs.prod % 2 = 1 := by omega
    rcases hx with hx | hx <;> rcases ht with ht | ht <;> simp [hx, ht]
-- END_PROOF:odd_product

inductive Ask where
  | stop
  | branch (l r : Ask)

def leaves : Ask -> Nat
  | .stop => 1
  | .branch l r => leaves l + leaves r

def depth : Ask -> Nat
  | .stop => 0
  | .branch l r => max (depth l) (depth r) + 1

theorem capacity (t : Ask) : leaves t ≤ 2 ^ depth t := by
-- BEGIN_PROOF:capacity
  induction t with
  | stop => simp [leaves, depth]
  | branch l r hl hr =>
    have h₁ := Nat.pow_le_pow_right (n := 2) (by decide) (Nat.le_max_left (depth l) (depth r))
    have h₂ := Nat.pow_le_pow_right (n := 2) (by decide) (Nat.le_max_right (depth l) (depth r))
    rw [leaves, depth, Nat.pow_succ]
    omega
-- END_PROOF:capacity

-- A separate adaptive tree is permitted after each calibration transcript.
theorem shortfall (c k n : Nat) (trees : List Ask) (ht : trees.length ≤ c)
    (hk : ∀ t ∈ trees, depth t ≤ k) (cost : c * 2^k < 2^n) :
    (trees.map leaves).sum < 2^n := by
-- BEGIN_PROOF:shortfall
  have aux : ∀ ts : List Ask, (∀ t ∈ ts, depth t ≤ k) →
      (ts.map leaves).sum ≤ ts.length * 2^k := by
    intro ts
    induction ts with
    | nil => simp
    | cons t ts ih =>
      intro h
      simp only [List.forall_mem_cons] at h
      have hl := Nat.le_trans (capacity t) (Nat.pow_le_pow_right (by decide) h.1)
      have hr := ih h.2
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
      omega
  exact Nat.lt_of_le_of_lt (Nat.le_trans (aux trees hk) (Nat.mul_le_mul_right _ ht)) cost
-- END_PROOF:shortfall

end Boundary
