/-
FRAME: readout
OFF-FRAME: terminal signs on controlled Eigen Buddy adapter updates with changing optimizer schedules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error hickory_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, convert a failed learned instrument into measurements of an unknown transition law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: scalar software control only, no language quality or deployment claim
-/
import Std
set_option autoImplicit false
namespace Hickory

-- Sliding normalization on the positive square accumulator.
theorem normalize (v h r a b x : Rat) (scale : r*v*b=a) :
    r*(v*h)+a*x*x=(r*v)*(h+b*x*x) := by
-- BEGIN_PROOF:normalize
  grind
-- END_PROOF:normalize

theorem coordinates (u e c d : Rat) :
    c*(1+e*u)-d*u=c+(c*e-d)*u := by
-- BEGIN_PROOF:coordinates
  grind
-- END_PROOF:coordinates

-- Two terms of opposite sign have the same comparison after squaring.
theorem two (a b : Rat) : a*a-b*b=(a-b)*(a+b) := by
-- BEGIN_PROOF:two
  grind
-- END_PROOF:two

-- Three terms need not preserve that comparison.
theorem three : (3:Int)-2-2<0 ∧ (3:Int)^2-2^2-2^2>0 := by
-- BEGIN_PROOF:three
  decide
-- END_PROOF:three

-- Three different samples identify a shared Mobius slope.
theorem unique (e f u w : Rat) (diff : u ≠ w)
    (h : (1+e*w)*(1+f*u)=(1+f*w)*(1+e*u)) : e=f := by
-- BEGIN_PROOF:unique
  have zero : (u-w)*(e-f)=0 := by grind
  rcases Rat.mul_eq_zero.mp zero with a|b
  · grind
  · grind
-- END_PROOF:unique

theorem residual (t h c d z : Rat) :
    c*z*z-t*t*(h+d*z*z)=(c-d*t*t)*z*z-t*t*h := by
-- BEGIN_PROOF:residual
  grind
-- END_PROOF:residual

theorem bound (k a : Nat) (few : a < 2*k+1)
    (twice : 2*k ≤ a) : a=2*k := by
-- BEGIN_PROOF:bound
  omega
-- END_PROOF:bound
end Hickory
#print axioms Hickory.normalize
#print axioms Hickory.coordinates
#print axioms Hickory.two
#print axioms Hickory.three
#print axioms Hickory.unique
#print axioms Hickory.residual
#print axioms Hickory.bound
