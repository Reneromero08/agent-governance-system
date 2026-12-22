/-
FRAME: readout
OFF-FRAME: power-only commitments on isolated NativeEigenCore output weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error opal_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a forward model from experiments and use it to accept new commitments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software edits on Gaussian contexts, no semantic or pretrained performance claim
-/
import Std
set_option autoImplicit false

namespace Opal

theorem squaredDistance (a b x y : Rat) :
    a*a - 2*a*x + b*b - 2*b*y + x*x + y*y = (a-x)*(a-x)+(b-y)*(b-y) := by
-- BEGIN_PROOF:squaredDistance
  grind
-- END_PROOF:squaredDistance

-- Current response p+iq. The infinitesimal global phase change has response -q+ip.
theorem commonPhase (p q : Rat) : 2*(p*(-q)+q*p) = 0 := by
-- BEGIN_PROOF:commonPhase
  grind
-- END_PROOF:commonPhase

-- If the tangent problem is solved exactly, only quadratic overshoot remains.
theorem overshoot (p q u v target t : Rat)
    (fit : p*p+q*q+2*(p*u+q*v) = target) :
    (p+t*u)*(p+t*u)+(q+t*v)*(q+t*v)-target =
      (1-t)*(p*p+q*q-target)+t*t*(u*u+v*v) := by
-- BEGIN_PROOF:overshoot
  subst target
  grind
-- END_PROOF:overshoot

end Opal

#print axioms Opal.squaredDistance
#print axioms Opal.commonPhase
#print axioms Opal.overshoot
