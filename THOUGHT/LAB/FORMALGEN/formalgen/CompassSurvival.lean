/- One pool after calibration. Jobs are charged only if accepted. Each
   reply costs fee, including a refusal or idle tick. The last debit tail
   includes verification, communication and promised service. -/
set_option autoImplicit false
namespace FormalGen.Survival

-- Result = final balance and knowledge before the report-width check.
-- Only the environment tests the true balance. k is never an input.
def search (M fee tail : Nat) : Nat → Nat → Nat → Nat → Nat × Option Nat
  | 0, _, balance, _ => (balance - tail, none)
  | n+1, r, balance, spent =>
    if r + 1 ≤ balance then
      search M fee tail n (M - 1 - fee) (balance - (r+1) - fee) (spent + (r+1) + fee)
    else (balance - (n+1)*fee - tail, some (spent+r))

theorem survival_and_discovery (M fee tail n r k spent : Nat)
    (residue : r < M) (margin : n*fee + tail < r) :
    let out := search M fee tail n r (r + k*M) spent
    0 < out.1 ∧ out.2 = if k < n then some (spent + (r + k*M)) else none := by
  induction n generalizing r k spent with
  | zero =>
    simp only [Nat.zero_mul] at margin
    simp [search]
    omega
  | succ n ih =>
    rw [Nat.succ_mul] at margin
    cases k with
    | zero =>
      simp [search, Nat.succ_mul, show ¬r + 1 ≤ r by omega]
      omega
    | succ k =>
      have step := ih (M-1-fee) k (spent + (r+1) + fee) (by omega) (by omega)
      have accepts : r+1 ≤ r + (k+1)*M := by rw [Nat.succ_mul]; omega
      have live : r + (k+1)*M - (r+1) - fee = M-1-fee + k*M := by rw [Nat.succ_mul]; omega
      have paid : spent + (r+1) + fee + (M-1-fee + k*M) = spent + (r + (k+1)*M) := by
        rw [Nat.succ_mul]; omega
      simp only [search, ite_eq_left accepts, live, Nat.succ_lt_succ_iff]
      rw [paid] at step
      exact step

-- Necessity uses the smallest compatible balance. A shorter actual
-- service window could cost less than this fixed worst case.
theorem sharp_margin (M fee tail n r spent : Nat) (residue : r < M) :
    (∀ k, 0 < (search M fee tail n r (r + k*M) spent).1) ↔ n*fee + tail < r := by
  constructor
  · intro all
    have h := all 0
    cases n <;> simp [search, show ¬r + 1 ≤ r by omega] at h <;> omega
  · exact fun margin k => (survival_and_discovery M fee tail n r k spent residue margin).1

def report (bits : Nat) (answer : Option Nat) : Option Nat :=
  answer.bind fun a => if a < 2^bits then some a else none

theorem exact_report (M fee tail n r k spent bits : Nat)
    (residue : r < M) (margin : n*fee + tail < r) :
    report bits (search M fee tail n r (r + k*M) spent).2 =
      if k < n ∧ spent + (r + k*M) < 2^bits then some (spent + (r + k*M)) else none := by
  rw [(survival_and_discovery M fee tail n r k spent residue margin).2]
  by_cases h : k < n <;> simp [h, report]

theorem only_next_fee_fails :
    1 < 2 ∧ search 3 1 0 2 2 5 0 = (0, some 5) := by decide +kernel

theorem adjacent_cost (low q : Nat) (distinguish : ¬(q ≤ low ↔ q ≤ low + 1)) :
    q = low + 1 ∧ low + 1 - q = 0 := by omega

end FormalGen.Survival
