/-
FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
-/
import Std
set_option autoImplicit false

namespace Erasure

def edit (site bill : Nat) (x : Int) : Int :=
  if site = 3 then 0 else if bill = 37 then 0 else x

theorem retained (s b : Nat) (x : Int) :
    edit s b x ≠ 0 ↔ s ≠ 3 ∧ b ≠ 37 ∧ x ≠ 0 := by
-- BEGIN_PROOF:retained
  by_cases hs : s = 3 <;> by_cases hb : b = 37 <;> simp [edit, hs, hb]
-- END_PROOF:retained

theorem faithful (s b : Nat) (x target : Int)
    (coverage : x ≠ 0 → x ≠ target → s = 3 ∨ b = 37)
    (seen : edit s b x ≠ 0) : edit s b x = target := by
-- BEGIN_PROOF:faithful
  obtain ⟨hs,hb,hx⟩ := (retained s b x).mp seen
  have eq : x = target := by
    by_cases h : x = target
    · exact h
    · exact False.elim (hb ((coverage hx h).resolve_left hs))
  simp [edit, hs, hb, eq]
-- END_PROOF:faithful

theorem erasures_do_not_recover (a b : Int) (d : a ≠ b) :
    edit 3 60 a = edit 3 60 b ∧ edit 2 37 a = edit 2 37 b ∧ a ≠ b := by
-- BEGIN_PROOF:erasures_do_not_recover
  exact ⟨rfl, rfl, d⟩
-- END_PROOF:erasures_do_not_recover

theorem need_both :
    edit 3 60 1 = 0 ∧ edit 2 37 1 = 0 ∧
    (if (60 : Nat) = 37 then (0 : Int) else 1) ≠ 0 ∧
    (if (2 : Nat) = 3 then (0 : Int) else 1) ≠ 0 := by
-- BEGIN_PROOF:need_both
  decide
-- END_PROOF:need_both

end Erasure
#print axioms Erasure.retained
#print axioms Erasure.faithful
#print axioms Erasure.erasures_do_not_recover
#print axioms Erasure.need_both
