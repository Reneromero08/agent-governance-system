/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
-/
import Std
set_option autoImplicit false
namespace CapacityRule

-- One credit plus the remaining mistakes. Zero means eliminated.
def ways : Nat → Nat → Nat
  | 0, c => if c = 0 then 0 else 1
  | n+1, c => ways n c + ways n (c-1)

def need (n : Nat) (xs : List Nat) := (xs.map (ways n)).sum

-- Give one representative to each distinct required terminal result.
-- Allow every representative to predict independently at every node.
-- Any real yes/no sensor is a restriction of these choices.
inductive Branch : List Nat → List Nat → List Nat → Prop
  | nil : Branch [] [] []
  | no {xs ys zs : List Nat} (c : Nat) : Branch xs ys zs →
      Branch (c::xs) (c::ys) ((c-1)::zs)
  | yes {xs ys zs : List Nat} (c : Nat) : Branch xs ys zs →
      Branch (c::xs) ((c-1)::ys) (c::zs)

inductive Solves : List Nat → Nat → Prop
  | stop {xs : List Nat} {k : Nat} : need 0 xs ≤ 1 → Solves xs k
  | ask {xs ys zs : List Nat} {k : Nat} : Branch xs ys zs →
      Solves ys k → Solves zs k → Solves xs (k+1)

theorem more (n a b : Nat) (h : a ≤ b) : ways n a ≤ ways n b := by
-- BEGIN_PROOF:more
  induction n generalizing a b with
  | zero =>
    simp only [ways]
    split <;> split <;> omega
  | succ n ih =>
    simp only [ways]
    exact Nat.add_le_add (ih a b h) (ih _ _ (Nat.sub_le_sub_right h 1))
-- END_PROOF:more

theorem representative (n a b : Nat) :
    ways n (max a b) = max (ways n a) (ways n b) := by
-- BEGIN_PROOF:representative
  rcases Nat.le_total a b with h | h
  · rw [Nat.max_eq_right h,Nat.max_eq_right (more n a b h)]
  · rw [Nat.max_eq_left h,Nat.max_eq_left (more n b a h)]
-- END_PROOF:representative

theorem divide {xs ys zs : List Nat} (k : Nat) (b : Branch xs ys zs) :
    need (k+1) xs = need k ys + need k zs := by
-- BEGIN_PROOF:divide
  induction b with
  | nil => simp [need]
  | no c h ih | yes c h ih =>
    simp only [need,List.map_cons,List.sum_cons] at ih ⊢
    rw [ways.eq_2]
    omega
-- END_PROOF:divide

theorem leaf (k : Nat) (xs : List Nat) : need k xs ≤ 2^k * need 0 xs := by
-- BEGIN_PROOF:leaf
  have cell (c : Nat) : ways k c ≤ 2^k * ways 0 c := by
    induction k with
    | zero => simp
    | succ k ih =>
      have u := more k (c-1) c (Nat.sub_le _ _)
      rw [ways.eq_2, Nat.pow_succ, Nat.mul_right_comm]
      omega
  induction xs with
  | nil => simp [need]
  | cons a xs ih =>
    simp only [need,List.map_cons,List.sum_cons] at ih ⊢
    rw [Nat.mul_add]
    exact Nat.add_le_add (cell a) ih
-- END_PROOF:leaf

theorem capacity {xs : List Nat} {k : Nat} (s : Solves xs k) : need k xs ≤ 2^k := by
-- BEGIN_PROOF:capacity
  induction s with
  | @stop xs k h =>
    have q := Nat.mul_le_mul_left (2^k) h
    exact Nat.le_trans (leaf k xs) (by simpa using q)
  | ask h _ _ l r =>
    rw [divide _ h, Nat.pow_succ]
    omega
-- END_PROOF:capacity

theorem excluded {xs : List Nat} {k : Nat} (h : 2^k < need k xs) : ¬Solves xs k := by
-- BEGIN_PROOF:excluded
  exact fun s => Nat.not_le_of_gt h (capacity s)
-- END_PROOF:excluded

#print axioms more
#print axioms representative
#print axioms divide
#print axioms leaf
#print axioms capacity
#print axioms excluded
end CapacityRule
