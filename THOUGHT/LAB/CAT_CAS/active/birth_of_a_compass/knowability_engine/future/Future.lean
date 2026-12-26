/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify22.py --check
-/
import Std
set_option autoImplicit false
namespace E22

def budget : List Int → Nat
  | [] => 0
  | x :: xs => x.natAbs + budget xs

def dot : List Int → List Int → Int
  | x :: xs, y :: ys => x*y + dot xs ys
  | _, _ => 0

def signs : List Int → List Int
  | [] => []
  | x :: xs => (if x < 0 then -1 else 1) :: signs xs

theorem contrast_bound (xs ys : List Int) (b : Nat)
    (h : ∀ y ∈ ys, y.natAbs ≤ b) : (dot xs ys).natAbs ≤ b * budget xs := by
-- BEGIN_PROOF:contrast_bound
  induction xs generalizing ys with
  | nil => simp [budget, dot]
  | cons x xs ih =>
    cases ys with
    | nil => simp [dot]
    | cons y ys =>
      simp only [List.forall_mem_cons] at h
      simp only [dot, budget, Nat.mul_add]
      apply Nat.le_trans (Int.natAbs_add_le _ _)
      apply Nat.add_le_add _ (ih ys h.2)
      rw [Int.natAbs_mul, Nat.mul_comm]
      exact Nat.mul_le_mul_right _ h.1
-- END_PROOF:contrast_bound

theorem worst_direction (xs : List Int) : dot xs (signs xs) = (budget xs : Int) := by
-- BEGIN_PROOF:worst_direction
  induction xs with
  | nil => simp [dot, budget]
  | cons x xs ih =>
    simp only [signs, budget, dot, ih, Int.natCast_add]
    split <;> simp <;> omega
-- END_PROOF:worst_direction

theorem valid_signs (xs : List Int) : ∀ y ∈ signs xs, y.natAbs ≤ 1 := by
-- BEGIN_PROOF:valid_signs
  induction xs with
  | nil => simp [signs]
  | cons x xs ih =>
    simp only [signs, List.forall_mem_cons]
    exact ⟨by split <;> decide, ih⟩
-- END_PROOF:valid_signs

theorem rounding (n r t : Nat) (h : r*r ≤ n*t) :
    4*n*r ≤ n*n + 4*n*t := by
-- BEGIN_PROOF:rounding
  have hs : (0:Int) ≤ (n - 2*(r:Int))*(n - 2*(r:Int)) := by
    by_cases v : (0:Int) ≤ n - 2*(r:Int)
    · exact Int.mul_nonneg v v
    · have w : (n:Int) - 2*(r:Int) ≤ 0 := by omega
      exact Int.mul_nonneg_of_nonpos_of_nonpos w w
  have hh : (r:Int)*r ≤ (n:Int)*t := by exact_mod_cast h
  have aux : 4*(n:Int)*r ≤ (n:Int)*n + 4*n*t := by grind
  exact_mod_cast aux
-- END_PROOF:rounding

theorem common_reply (x y a e : Int) (left : x-a ≤ e) (right : a-y ≤ e) :
    x-y ≤ 2*e := by
-- BEGIN_PROOF:common_reply
  omega
-- END_PROOF:common_reply

theorem inverse_gap (cost defect scale e : Nat)
    (observed : 2*scale ≤ 2*defect + cost*(2*e))
    (small : defect + cost*e < scale) : False := by
-- BEGIN_PROOF:inverse_gap
  grind
-- END_PROOF:inverse_gap

end E22
