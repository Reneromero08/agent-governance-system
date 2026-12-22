/-
FRAME: readout
OFF-FRAME: sign identification in the learned adapter coordinates with exact and approximate actuation
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ironwood.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate a falsification experiment from a learned calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical certification on a finite grid only, no hardware or deployment claim
-/
import Std
set_option autoImplicit false
namespace Ironwood

-- Preimage arguments are separate. Check additive steps in integer units.
theorem splice (a b x y z : Int) :
    (a+z-x)+(x-y)+(y-z-b)=a-b := by
-- BEGIN_PROOF:splice
  omega
-- END_PROOF:splice

theorem chain (a b x y z : Int) (old : a=b)
    (start : a+z-x ≤ 0) (step : x-y ≤ 0) (stop : y-z-b ≤ 0) :
    x=a+z ∧ y=a+z := by
-- BEGIN_PROOF:chain
  omega
-- END_PROOF:chain

theorem biased (e a b c d : Int) (ep : 0<e)
    (ha : a ≤ 2*e) (hb : b ≤ 2*e) (hc : c ≤ 2*e) (hd : 8*e ≤ d) :
    a+b+c-d<0 := by
-- BEGIN_PROOF:biased
  omega
-- END_PROOF:biased

theorem guard (a b c x y z u v : Int)
    (ha : a ≤ x) (hb : b ≤ y) (hc : c ≤ z)
    (reading : x+y+z-u ≤ 0) (hu : u ≤ v) : a+b+c ≤ v := by
-- BEGIN_PROOF:guard
  omega
-- END_PROOF:guard

theorem doubling (a b c d w x y z : Int)
    (p : a+b ≤ y) (q : b+c ≤ z) (r : c+d ≤ w) (s : d+a ≤ x) :
    2*(a+b+c+d) ≤ w+x+y+z := by
-- BEGIN_PROOF:doubling
  omega
-- END_PROOF:doubling

theorem exampleBudget :
    18*2^30-8+4 < (10^12 : Nat)/32 ∧
    (194*4*10^6 : Nat) < 2^30 ∧ (40+4*30+3 : Nat)=163 := by
-- BEGIN_PROOF:exampleBudget
  decide
-- END_PROOF:exampleBudget
end Ironwood
#print axioms Ironwood.splice
#print axioms Ironwood.chain
#print axioms Ironwood.biased
#print axioms Ironwood.guard
#print axioms Ironwood.doubling
#print axioms Ironwood.exampleBudget
