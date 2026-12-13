/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
-/
import Std
set_option autoImplicit false
namespace Dispatch

def tariff : Nat := 38250
def order : List Nat := [4, 0, 2, 6, 10, 14, 3, 5, 8, 13, 12, 9, 11, 1, 15, 7]
def forecast (pilot : Bool) (bank : Fin 8) : Bool :=
  tariff.testBit (8 * pilot.toNat + bank.val)
def slot (depth : Fin 8) (slow : Bool) : Nat :=
  2 * depth.val + slow.toNat

theorem dispatch : order.Nodup ∧ order.length = 16 ∧
    ∀ depth : Fin 8, ∀ slow : Bool, slot depth slow ∈ order := by
-- BEGIN_PROOF:dispatch
  decide
-- END_PROOF:dispatch

-- The selected network emitted a rule that reverses its forecasts
-- with the pilot. That does not establish the truth of any forecast.
theorem phase : ∀ pilot : Bool, ∀ bank : Fin 8,
    forecast (!pilot) bank = !(forecast pilot bank) := by
-- BEGIN_PROOF:phase
  decide
-- END_PROOF:phase

-- Number of credits paid, including a final refused purchase.
def spend : Nat → List Nat → Nat
  | _, [] => 0
  | left, charge :: rest =>
      if charge ≤ left then charge + spend (left-charge) rest else left

theorem allowance (charges : List Nat) (left : Nat) :
    spend left charges ≤ left := by
-- BEGIN_PROOF:allowance
  induction charges generalizing left with
  | nil => exact Nat.zero_le _
  | cons c cs ih =>
    rw [spend]
    split
    · have := ih (left-c)
      omega
    · exact Nat.le_refl _
-- END_PROOF:allowance

-- A restriction can be skipped if its certified known subfamily
-- has full dimension. Both counts below include the empty word.
theorem covered (known possible : List Nat) (dimension : Nat)
    (valid : known ⊆ possible) (nd : known.Nodup)
    (seen : known.length = 2 ^ dimension)
    (capacity : possible.length = 2 ^ dimension) :
    possible ⊆ known := by
-- BEGIN_PROOF:covered
  intro word h
  by_cases hw : word ∈ known
  · exact hw
  exfalso
  have larger : (word :: known).Nodup := List.nodup_cons.mpr ⟨hw, nd⟩
  have sub : word :: known ⊆ possible := by
    intro x hx
    rcases List.mem_cons.mp hx with he | he
    · exact he.symm ▸ h
    · exact valid he
  have le := larger.length_le_of_subset sub
  rw [List.length_cons] at le
  omega
-- END_PROOF:covered

#print axioms Dispatch.dispatch
#print axioms Dispatch.phase
#print axioms Dispatch.allowance
#print axioms Dispatch.covered
end Dispatch
