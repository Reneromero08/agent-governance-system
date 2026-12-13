/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B test_rule.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks
-/
import Std
set_option autoImplicit false
namespace Interaction

def swap (x y : BitVec 5) : BitVec 5 :=
  x ^^^ (y &&& (-(x ||| y)))

theorem reciprocal : ∀ x y : BitVec 5, swap (swap x y) y = x := by
-- BEGIN_PROOF:reciprocal
  decide +kernel
-- END_PROOF:reciprocal

theorem sameForm : ∀ x y : BitVec 5,
    let a : BitVec 10 := x.zeroExtend 10
    let b : BitVec 10 := y.zeroExtend 10
    let w : BitVec 10 := a ||| (b <<< 5)
    b &&& (-(a ||| b)) = b &&& (0 - (w ||| b)) := by
-- BEGIN_PROOF:sameForm
  decide +kernel
-- END_PROOF:sameForm

theorem probe (left right rest weight : Nat) (positive : 0 < weight)
    (partner : Bool)
    (pre : left = rest + if partner then weight else 0)
    (post : right = rest + if partner then 0 else weight) :
    (right < left ↔ partner = true) := by
-- BEGIN_PROOF:probe
  cases partner <;> simp_all
-- END_PROOF:probe

#print axioms reciprocal
#print axioms sameForm
#print axioms probe
end Interaction
