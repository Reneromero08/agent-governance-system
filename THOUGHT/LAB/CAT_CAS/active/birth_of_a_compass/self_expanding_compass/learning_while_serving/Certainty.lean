/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reduce the cost of service from the prices of earlier jobs while carrying the live family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees with passive observation of the price of each requested service
-/
import Std
set_option autoImplicit false
namespace Certainty

theorem sameBill {S : Type} (live : S → Prop) (bill : S → Nat)
    (low : Nat) (best : ∀ s, live s → bill s = low)
    (x : S) (present : live x) :
    ∀ y, (live y ∧ bill y = bill x) ↔ live y := by
-- BEGIN_PROOF:sameBill
  intro y
  constructor
  · exact And.left
  · intro hy
    exact ⟨hy,(best y hy).trans (best x present).symm⟩
-- END_PROOF:sameBill

theorem noStrictGain {S : Type} (live : S → Prop) (low : List Nat)
    (bills : S → List Nat) (safe : ∀ s, live s → bills s = low)
    (x y : S) (hx : live x) (hy : live y) {A : Type}
    (predict : List Nat → A) :
    predict (bills x) = predict (bills y) := by
-- BEGIN_PROOF:noStrictGain
  rw [safe x hx, safe y hy]
-- END_PROOF:noStrictGain

theorem noPriceZero (a b c : Int) : (a+c)-(b+c) = a-b := by
-- BEGIN_PROOF:noPriceZero
  omega
-- END_PROOF:noPriceZero

theorem splitTime (a b c d : Nat) (same : a+b = c+d) (visible : a ≠ c) :
    b ≠ d := by
-- BEGIN_PROOF:splitTime
  omega
-- END_PROOF:splitTime

#print axioms sameBill
#print axioms noStrictGain
#print axioms noPriceZero
#print axioms splitTime
end Certainty
