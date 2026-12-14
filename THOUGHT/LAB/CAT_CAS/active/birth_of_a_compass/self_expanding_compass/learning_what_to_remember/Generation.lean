/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
-/
import Std
set_option autoImplicit false
namespace Generation

-- A cell carries credit (one plus remaining inversions, zero if gone),
-- the prediction implied by this prefix, and the completed prediction.
structure Cell where
  credit : Nat
  forced : Option Bool
  full : Bool
  valid : ∀ v, forced = some v → v = full

def lower (z : Bool) (c : Cell) :=
  if c.forced = some z then c.credit else c.credit - 1

def actual (z : Bool) (c : Cell) :=
  if c.full = z then c.credit else c.credit - 1

def ways : Nat → Nat → Nat
  | 0, c => if c = 0 then 0 else 1
  | n+1, c => ways n c + ways n (c-1)

def price (f : Cell → Nat) : List Cell → Nat
  | [] => 0
  | c :: cs => max (f c) (price f cs)

def total (h : Nat) (f : Cell → Nat) (groups : List (List Cell)) :=
  (groups.map fun g => ways h (price f g)).sum

theorem cell (c : Cell) (z : Bool) : lower z c ≤ actual z c := by
-- BEGIN_PROOF:cell
  by_cases hz : c.forced = some z
  · simp [lower,actual,hz,c.valid z hz]
  · simp only [lower,actual,ite_eq_right hz]
    split <;> omega
-- END_PROOF:cell

theorem group (g : List Cell) (z : Bool) :
    price (lower z) g ≤ price (actual z) g := by
-- BEGIN_PROOF:group
  induction g with
  | nil => simp [price]
  | cons c cs ih =>
    simp only [price]
    have := cell c z
    omega
-- END_PROOF:group

theorem monotone (h a b : Nat) (s : a ≤ b) : ways h a ≤ ways h b := by
-- BEGIN_PROOF:monotone
  induction h generalizing a b with
  | zero =>
    simp only [ways]
    split <;> split <;> omega
  | succ n ih =>
    simp only [ways]
    exact Nat.add_le_add (ih _ _ s) (ih _ _ (Nat.sub_le_sub_right s 1))
-- END_PROOF:monotone

theorem bound (h : Nat) (z : Bool) (gs : List (List Cell)) :
    total h (lower z) gs ≤ total h (actual z) gs := by
-- BEGIN_PROOF:bound
  induction gs with
  | nil => simp [total]
  | cons g gs ih =>
    simp only [total,List.map_cons,List.sum_cons] at ih ⊢
    exact Nat.add_le_add (monotone h _ _ (group g z)) ih
-- END_PROOF:bound

theorem reject (h : Nat) (gs : List (List Cell))
    (over : 2^h < max (total h (lower false) gs) (total h (lower true) gs)) :
    ¬ (∀ z : Bool, total h (actual z) gs ≤ 2^h) := by
-- BEGIN_PROOF:reject
  intro fits
  have l := Nat.le_trans (bound h false gs) (fits false)
  have r := Nat.le_trans (bound h true gs) (fits true)
  omega
-- END_PROOF:reject

#print axioms cell
#print axioms group
#print axioms monotone
#print axioms bound
#print axioms reject
end Generation
