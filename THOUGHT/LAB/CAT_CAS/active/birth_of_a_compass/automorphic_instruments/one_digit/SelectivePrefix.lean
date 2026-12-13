/- Exact loss condition for only switching at the predicted first failure.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rules218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test a conditional product choice before the next wave panel
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rational tests of a rule on abstract menus
OFF-FRAME: no new spectral observations
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace SelectivePrefix

-- e is earliest, s is selective, b is baseline, k is the largest endpoint.
-- A valid certificate makes a changed choice pass the gas requirement.
def Policy (pass : Nat → Prop) (e s b k : Nat) : Prop :=
  e ≤ s ∧ s ≤ b ∧ b ≤ k ∧ (e < b → pass e) ∧ (s < b → pass s) ∧
  (b < k → s = b) ∧ (b = k → e < b → s < b)

def Joint (pass : Nat → Prop) (f n : Nat) : Prop := pass n ∧ n < f

theorem preserve (pass : Nat → Prop) (e s b k f : Nat)
    (policy : Policy pass e s b k) :
    (pass b → pass s) ∧ (Joint pass f b → Joint pass f s) ∧
    (Joint pass f s → Joint pass f e) := by
-- BEGIN_PROOF:preserve
  unfold Policy at policy
  unfold Joint
  grind
-- END_PROOF:preserve

-- f is the actual first bad weight, or a sentinel above the menu.
theorem gap (pass : Nat → Prop) (e s b k f : Nat)
    (policy : Policy pass e s b k) (accurate : k ≤ f) :
    (Joint pass f e ∧ ¬Joint pass f s) ↔ e < b ∧ b < k ∧ ¬pass b := by
-- BEGIN_PROOF:gap
  unfold Policy at policy
  unfold Joint
  grind
-- END_PROOF:gap

-- A sound pass certificate on each shorter unchanged baseline rules out loss.
theorem resolved (pass : Nat → Prop) (e s b k f : Nat)
    (policy : Policy pass e s b k) (accurate : k ≤ f)
    (known : e < b → b < k → pass b) :
    Joint pass f e ↔ Joint pass f s := by
-- BEGIN_PROOF:resolved
  have condition := gap pass e s b k f policy accurate
  have forward := (preserve pass e s b k f policy).2.2
  grind
-- END_PROOF:resolved

-- Real-axis witness in units of 1e-8. The complex disk checks are separate.
theorem shortSafe (t : Rat) (lower : 99999995 ≤ t) (upper : t ≤ 100000005) :
    -t < 100000*(100000991-t) ∧ 100000*(100000991-t) < t := by
-- BEGIN_PROOF:shortSafe
  grind
-- END_PROOF:shortSafe

theorem closerFails :
    (989 : Nat) < 991 ∧ 100000*(100000015-99999011 : Nat) ≥ 100000015 := by
-- BEGIN_PROOF:closerFails
  decide
-- END_PROOF:closerFails
end SelectivePrefix
#print axioms SelectivePrefix.preserve
#print axioms SelectivePrefix.gap
#print axioms SelectivePrefix.resolved
#print axioms SelectivePrefix.shortSafe
#print axioms SelectivePrefix.closerFails
