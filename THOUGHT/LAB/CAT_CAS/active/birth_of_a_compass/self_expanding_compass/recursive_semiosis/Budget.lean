/-
FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, public stakes and shared budget, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run87.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, allocate a shared memory by prospective repair loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Budget87

-- Without memory the two roles contribute losses x and y.
-- Remembering t eliminates x and cannot worsen the remainder (and vice versa).
theorem diminishing (x y t g best : Nat) (ht : t ≤ y) (hg : g ≤ x)
    (bt : best ≤ t) (bg : best ≤ g) :
    2*best ≤ x+y ∧ best ≤ x+y-best := by
-- BEGIN_PROOF:diminishing
  omega
-- END_PROOF:diminishing

-- Donor and receiver losses are already weighted by stakes.
theorem move (donor0 donor1 receiver1 : Int) :
    donor0 < donor1 + receiver1 ↔ donor0 - donor1 < receiver1 := by
-- BEGIN_PROOF:move
  omega
-- END_PROOF:move

-- Three complete failures and one binary split fit in six bits.
theorem packing : 3^3 * 2 ≤ (2:Nat)^6 ∧ 3^4 > (2:Nat)^6 := by
-- BEGIN_PROOF:packing
  decide
-- END_PROOF:packing
#print axioms diminishing
#print axioms move
#print axioms packing
end Budget87
