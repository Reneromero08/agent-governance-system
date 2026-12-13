/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules
-/
import Std
set_option autoImplicit false

namespace Rivals

def retained (hypotheses : List Nat) (read : Nat → Int) (observed : Int) :=
  hypotheses.filter fun h => read h == observed

theorem survive (hs : List Nat) (f : Nat → Int) (h : Nat) (live : h ∈ hs) :
    h ∈ retained hs f (f h) := by
-- BEGIN_PROOF:survive
  simp [retained, live]
-- END_PROOF:survive

theorem unique (hs : List Nat) (f : Nat → Int) (h q : Nat) (live : h ∈ hs)
    (one : retained hs f (f h) = [q]) : h = q := by
-- BEGIN_PROOF:unique
  have seen := survive hs f h live
  rw [one] at seen
  simpa using seen
-- END_PROOF:unique

-- For a nonzero displacement a pair can break, form or remain apart.
def tie (gap : Int) : Int := if gap = 0 then 1 else 0

theorem effect (gap move : Int) (moving : move ≠ 0) :
    tie gap - tie (gap + move) =
      (if gap = 0 then 1 else if gap = -move then -1 else 0) := by
-- BEGIN_PROOF:effect
  unfold tie
  split <;> split
  all_goals first | omega | split <;> omega
-- END_PROOF:effect

#print axioms survive
#print axioms unique
#print axioms effect
end Rivals
