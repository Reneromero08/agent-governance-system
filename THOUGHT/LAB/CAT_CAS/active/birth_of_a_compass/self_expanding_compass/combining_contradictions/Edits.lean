/-
FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Edits56

-- Classes have already been checked for contradictory repeated
-- observations. Counts are of distinct classes, not paid readings.
structure Row where
  pos : Nat
  neg : Nat

def least : List Row → Nat
  | [] => 0
  | r :: rs => min r.pos r.neg + least rs

inductive Realize : List Row → Nat → Prop
  | done : Realize [] 0
  | positive (r : Row) {rs : List Row} {n : Nat} :
      Realize rs n → Realize (r :: rs) (r.neg + n)
  | negative (r : Row) {rs : List Row} {n : Nat} :
      Realize rs n → Realize (r :: rs) (r.pos + n)

theorem lower (rs : List Row) (n : Nat) (h : Realize rs n) :
    least rs ≤ n := by
-- BEGIN_PROOF:lower
  induction h with
  | done => exact Nat.le_refl _
  | positive r _ ih => exact Nat.add_le_add (Nat.min_le_right _ _) ih
  | negative r _ ih => exact Nat.add_le_add (Nat.min_le_left _ _) ih
-- END_PROOF:lower

theorem attain (rs : List Row) : Realize rs (least rs) := by
-- BEGIN_PROOF:attain
  induction rs with
  | nil => exact Realize.done
  | cons r rs ih =>
    simp only [least]
    by_cases h : r.pos ≤ r.neg
    · rw [Nat.min_eq_left h]
      exact Realize.negative r ih
    · rw [Nat.min_eq_right (Nat.le_of_not_le h)]
      exact Realize.positive r ih
-- END_PROOF:attain

theorem feasible (rs : List Row) (cap : Nat) :
    (∃ n, Realize rs n ∧ n ≤ cap) ↔ least rs ≤ cap := by
-- BEGIN_PROOF:feasible
  constructor
  · rintro ⟨n,h,hc⟩
    exact Nat.le_trans (lower rs n h) hc
  · intro h
    exact ⟨_,attain rs,h⟩
-- END_PROOF:feasible

-- For an unseen class, ask whether both signs fit with all other
-- residues contributing a total of s. At a full cap only a tie suffices.
theorem unseen (a b s cap : Nat) (fits : min a b + s ≤ cap) :
    (min (a + 1) b + s ≤ cap ∧ min a (b + 1) + s ≤ cap) ↔
    (min a b + s < cap ∨ a = b) := by
-- BEGIN_PROOF:unseen
  omega
-- END_PROOF:unseen

#print axioms lower
#print axioms attain
#print axioms feasible
#print axioms unseen
end Edits56
