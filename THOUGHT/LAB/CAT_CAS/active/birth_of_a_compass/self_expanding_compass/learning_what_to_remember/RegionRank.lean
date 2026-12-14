/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
-/
import Std
set_option autoImplicit false
namespace RegionRank

-- At a depth h cell, exclusions are distinct completion ranks
-- 0 through 2^h-1. Descend on the preferred side unless full.
inductive Descent : Nat → Nat → Nat → Prop
  | leaf (n : Nat) : Descent 0 n n
  | first {k a b z : Nat} : a < 2^k → Descent k a z → Descent (k+1) (a+b) z
  | second {k a b z : Nat} : 2^k ≤ a → Descent k b z → Descent (k+1) (a+b) z

theorem openLeaf {h n z : Nat} (path : Descent h n z)
    (free : n < 2^h) : z = 0 := by
-- BEGIN_PROOF:openLeaf
  induction path with
  | leaf => simpa using free
  | first less _ ih => exact ih less
  | second full _ ih =>
    rw [Nat.pow_succ] at free
    exact ih (by omega)
-- END_PROOF:openLeaf

theorem menu (coords size : Nat) (small : coords ≤ 2)
    (onePerSide : size ≤ 2*2^coords) : size ≤ 8 := by
-- BEGIN_PROOF:menu
  have cases : coords = 0 ∨ coords = 1 ∨ coords = 2 := by omega
  rcases cases with h | h | h <;> subst coords <;> simp at onePerSide <;> omega
-- END_PROOF:menu

#print axioms openLeaf
#print axioms menu
end RegionRank
