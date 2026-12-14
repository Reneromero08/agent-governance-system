/-
FRAME: readout
OFF-FRAME: independent evaluation of previously frozen search decisions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
-/
import Std
set_option autoImplicit false
namespace Placement

-- A split is a pair of ranks. The stored pairs are a final segment
-- and the probed triples form an initial segment.
theorem extremal (split : Nat → Nat → Prop) (a b lower upper : Nat)
    (possible : split a b)
    (best : ∀ x y, split x y → x ≤ a ∧ b ≤ y) :
    (∃ x y, split x y ∧ lower ≤ x ∧ y < upper) ↔ lower ≤ a ∧ b < upper := by
-- BEGIN_PROOF:extremal
  constructor
  · rintro ⟨x,y,h,hx,hy⟩
    have p := best x y h
    exact ⟨Nat.le_trans hx p.1,Nat.lt_of_le_of_lt p.2 hy⟩
  · rintro ⟨ha,hb⟩
    exact ⟨a,b,possible,ha,hb⟩
-- END_PROOF:extremal

-- Intersect two prefixes of lengths u and v.
theorem cap (u v i : Nat) : i < min u v ↔ i < u ∧ i < v := by
-- BEGIN_PROOF:cap
  omega
-- END_PROOF:cap

-- Restrict a prefix of length j to the middle-index block starting at p.
theorem limit (p count j i : Nat) :
    i < min count (j-p) ↔ i < count ∧ p+i < j := by
-- BEGIN_PROOF:limit
  omega
-- END_PROOF:limit

#print axioms extremal
#print axioms cap
#print axioms limit
end Placement
