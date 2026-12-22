/-
FRAME: readout
OFF-FRAME: black-box interventions on isolated NativeEigenCore value and merge weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error mica_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover transformations from failed changes and use them to study rounding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated fixed-point rounding of fresh weights, no hardware or language benchmark
-/
import Std
set_option autoImplicit false

namespace Mica

def power (a b : Rat) := a*a+b*b

-- Rotate only x+iy inside a+ib + exp(it)(x+iy).
theorem quadrature (a b x y : Rat) :
    power (a-y) (b+x) - power (a+y) (b-x) = 2*(2*((b+y)*x-(a+x)*y)) := by
-- BEGIN_PROOF:quadrature
  unfold power
  grind
-- END_PROOF:quadrature

-- A zero derivative at an extremum can make an illegal move appear safe.
theorem extremum :
    (2 : Rat)*((0+0)*1-(1+1)*0) = 0 ∧ power (1+1) 0 ≠ power (1-1) 0 := by
-- BEGIN_PROOF:extremum
  unfold power
  grind
-- END_PROOF:extremum

theorem conjugatePair (c s x y u v : Rat) (unit : c*c+s*s = 1) :
    (c*x-s*y)*(c*u+s*v)-(s*x+c*y)*(c*v-s*u) = x*u-y*v ∧
    (c*x-s*y)*(c*v-s*u)+(s*x+c*y)*(c*u+s*v) = x*v+y*u := by
-- BEGIN_PROOF:conjugatePair
  have real := congrArg (fun t => t*(x*u-y*v)) unit
  have imag := congrArg (fun t => t*(x*v+y*u)) unit
  grind
-- END_PROOF:conjugatePair

theorem interference (a b x y u v : Rat) :
    power (a+x+u) (b+y+v) - power (a+x) (b+y) -
    power (a+u) (b+v) + power a b = 2*(x*u+y*v) := by
-- BEGIN_PROOF:interference
  unfold power
  grind
-- END_PROOF:interference

end Mica
#print axioms Mica.quadrature
#print axioms Mica.extremum
#print axioms Mica.conjugatePair
#print axioms Mica.interference
