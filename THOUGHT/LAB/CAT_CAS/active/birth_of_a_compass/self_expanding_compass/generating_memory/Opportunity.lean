/-
Two opportunities suffice to offer both candidates a chance in the filtered model.
No assumption that an opportunity returns data.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Opportunity

-- true is the positive orientation or the second arm.
def pick (inverted oddTurn oddVisit : Bool) :=
  Bool.xor (inverted && oddTurn) oddVisit

def offered (inverted oddTurn arm : Bool) :=
  Bool.xor arm (inverted && oddTurn)

theorem normalize (p q v : Bool) : offered p q (pick p q v) = v := by
-- BEGIN_PROOF:normalize
  cases p <;> cases q <;> cases v <;> decide
-- END_PROOF:normalize

-- Turns q and r may have arbitrary parity, even under a changing calendar.
theorem cover (p q r v world : Bool) :
    offered p q (pick p q v) = world ∨ offered p r (pick p r (!v)) = world := by
-- BEGIN_PROOF:cover
  rw [normalize, normalize]
  cases world <;> cases v <;> decide
-- END_PROOF:cover

theorem old_cancel (q v : Bool) :
    offered true q v = offered true (!q) (!v) := by
-- BEGIN_PROOF:old_cancel
  cases q <;> cases v <;> decide
-- END_PROOF:old_cancel

-- For the two monomials found in the sealed program, all seven-bit inputs.
theorem decode : ∀ x : Fin 128,
    Bool.xor ((x.val &&& 3) == 3) ((x.val &&& 16) == 16) =
    pick (x.val.testBit 0) (x.val.testBit 1) (x.val.testBit 4) := by
-- BEGIN_PROOF:decode
  decide
-- END_PROOF:decode

end Opportunity
#print axioms Opportunity.normalize
#print axioms Opportunity.cover
#print axioms Opportunity.old_cancel
#print axioms Opportunity.decode
