/-
The price of one reply with two nominated actions.
Each row can be a world or an entire class of worlds that look
the same to the sender, with the payoffs summed inside the class.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
-/
import Std
set_option autoImplicit false
namespace Advice

abbrev Rows := List (Nat × Nat)
def tally (f : Nat → Nat → Nat) (xs : Rows) := (xs.map (fun p => f p.1 p.2)).sum
def left := tally (fun a _ => a)
def right := tally (fun _ b => b)
def high := tally max
def low := tally min
def pos := tally (fun a b => a - b)
def neg := tally (fun a b => b - a)
def spread (xs : Rows) := pos xs + neg xs
def fixed (xs : Rows) := max (left xs) (right xs)
def premium (xs : Rows) := min (pos xs) (neg xs)
def delivered (xs : Rows) (n e : Nat) := (n - e) * high xs + e * low xs

theorem totals (xs : Rows) :
    high xs = left xs + neg xs ∧ high xs = right xs + pos xs ∧
    high xs = low xs + spread xs := by
  unfold high left neg right pos low spread
  unfold pos neg tally
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.map_cons, List.sum_cons] at *
    rw [Nat.max_def, Nat.min_def]
    split <;> omega

theorem doubled (xs : Rows) :
    2 * high xs = left xs + right xs + spread xs := by
  have h := totals xs
  unfold spread at *
  omega

theorem price (xs : Rows) : high xs = fixed xs + premium xs := by
  have h := totals xs
  unfold fixed premium
  rw [Nat.max_def, Nat.min_def]
  split <;> split <;> omega

theorem lost_to_noise (xs : Rows) (n e : Nat) (h : e ≤ n) :
    delivered xs n e + e * spread xs = n * high xs := by
  unfold delivered
  rw [Nat.add_assoc, ← Nat.mul_add, ← (totals xs).2.2, ← Nat.add_mul, Nat.sub_add_cancel h]

-- Fees in units of the total over worlds and channel outcomes.
theorem buy (xs : Rows) (n e fee : Nat) (h : e ≤ n) :
    n * fixed xs + fee < delivered xs n e ↔
      e * spread xs + fee < n * premium xs := by
  have eq := lost_to_noise xs n e h
  rw [price, Nat.mul_add] at eq
  omega

theorem blind (xs : Rows) (e : Nat) :
    delivered xs (e + e) e ≤ (e + e) * fixed xs := by
  have h : premium xs + premium xs ≤ spread xs := by
    unfold premium spread
    exact Nat.add_le_add (Nat.min_le_left _ _) (Nat.min_le_right _ _)
  have bound := Nat.mul_le_mul_left e h
  rw [Nat.mul_add, ← Nat.add_mul] at bound
  have eq := lost_to_noise xs (e+e) e (by omega)
  rw [price, Nat.mul_add] at eq
  omega

theorem same_winner (xs : Rows) (h : ∀ p ∈ xs, p.1 ≥ p.2) :
    high xs = fixed xs := by
  have hz : neg xs = 0 := by
    unfold neg tally
    induction xs with
    | nil => rfl
    | cons p rest ih =>
      have a := h p (by simp)
      have b := ih (fun x hx => h x (by simp [hx]))
      simp only [List.map_cons, List.sum_cons, b]
      omega
  rw [price]
  simp [premium, hz]

variable {W A M : Type}

-- An agreed list of messages works precisely if it hits a maximizing
-- action in every world. The sender sees the world before choosing.
theorem covers (score : W → A → Nat) (read : M → A) :
    (∃ send : W → M, ∀ w a, score w a ≤ score w (read (send w))) ↔
    (∀ w, ∃ m, ∀ a, score w a ≤ score w (read m)) := by
  constructor
  · rintro ⟨send, h⟩ w
    exact ⟨send w, h w⟩
  · intro h
    exact ⟨fun w => Classical.choose (h w), fun w => Classical.choose_spec (h w)⟩

end Advice

#print axioms Advice.totals
#print axioms Advice.doubled
#print axioms Advice.price
#print axioms Advice.lost_to_noise
#print axioms Advice.buy
#print axioms Advice.blind
#print axioms Advice.same_winner
#print axioms Advice.covers
