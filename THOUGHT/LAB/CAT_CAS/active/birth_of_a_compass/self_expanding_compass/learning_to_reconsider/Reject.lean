/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
-/
import Std
set_option autoImplicit false

namespace Reconsider

-- The physical OR of more taps preserves each positive possibility.
theorem grow (x y : Bool) : x.toNat ≤ (x || y).toNat := by
-- BEGIN_PROOF:grow
  cases x <;> cases y <;> decide
-- END_PROOF:grow

-- r observations are still available after the current one.
theorem reject (k r j : Nat) (guard : k > 2^r) (extendsTo : k ≤ j)
    (fits : j ≤ 2^r) : False := by
-- BEGIN_PROOF:reject
  omega
-- END_PROOF:reject

def locked : List Nat := [33299,36452,25428,1443,50446]

def hit (buttons row : Nat) :=
  (List.range 5).any (fun b =>
    (buttons / 2^b % 2 == 1) && (locked[b]! / 2^row % 2 == 1))

def size (buttons : Nat) := ((List.range 16).filter (hit buttons)).length

theorem gap : (List.range 32).all (fun b => decide (size b ≠ 8)) = true := by
-- BEGIN_PROOF:gap
  decide
-- END_PROOF:gap

theorem unavailable (buttons : Nat) (valid : buttons < 32)
    (pos : size buttons ≤ 2^3) (neg : 16 - size buttons ≤ 2^3) : False := by
-- BEGIN_PROOF:unavailable
  have h : size buttons ≠ 8 := of_decide_eq_true
    (List.all_eq_true.mp gap buttons (List.mem_range.mpr valid))
  omega
-- END_PROOF:unavailable

-- Composition of no-loss gates, phrased per possible row.
theorem preserve (old middle finalRow : Bool)
    (first : middle = true → old = true)
    (second : finalRow = true → middle = true) :
    finalRow = true → old = true := by
-- BEGIN_PROOF:preserve
  exact fun h => first (second h)
-- END_PROOF:preserve

#print axioms grow
#print axioms reject
#print axioms gap
#print axioms unavailable
#print axioms preserve
end Reconsider
