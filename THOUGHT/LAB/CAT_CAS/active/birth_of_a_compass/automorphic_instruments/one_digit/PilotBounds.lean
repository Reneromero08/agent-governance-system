/- Pilot and fresh errors in one split-prime measurement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace PilotBounds
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem pilot (s q u v : R) :
    2*(q+v)-(s+u)^2-(2*q-s^2) = 2*(v-s*u)-u^2 := by
-- BEGIN_PROOF:pilot
  grind
-- END_PROOF:pilot

theorem transport (s a q u v : R) :
    2*(q+v)-(s+a+u)^2-(2*q-(s+a)^2) = 2*(v-s*u)-u^2-2*a*u := by
-- BEGIN_PROOF:transport
  grind
-- END_PROOF:transport

theorem secant (x y : R) : (x-y)*(x+y) = x^2-y^2 := by
-- BEGIN_PROOF:secant
  grind
-- END_PROOF:secant

theorem scale (x y h f : R) : (x+y)*(h+f)-x*h = x*f+y*h+y*f := by
-- BEGIN_PROOF:scale
  grind
-- END_PROOF:scale

theorem row (a b s t u : R) : ((b-s*a)-t*a)*u = (b-(s+t)*a)*u := by
-- BEGIN_PROOF:row
  grind
-- END_PROOF:row

theorem base (x y c : R) : (x+c)-(y+c) = x-y := by
-- BEGIN_PROOF:base
  grind
-- END_PROOF:base

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem budget (e l d a h : R) (signed : -l <= e ∧ e <= l)
    (cross : -d <= a ∧ a <= d) (sq : 0 <= h) :
    -(2*(l+d)+h) <= 2*e-2*a-h ∧ 2*e-2*a-h <= 2*(l+d)+h := by
-- BEGIN_PROOF:budget
  grind
-- END_PROOF:budget

theorem reserve (x y z e b r : R) (clean : -b <= x-z ∧ x-z <= b)
    (noise : -e <= y-x ∧ y-x <= e) (total : b+e <= r) :
    -r <= y-z ∧ y-z <= r := by
-- BEGIN_PROOF:reserve
  grind
-- END_PROOF:reserve

theorem sharp (z a b t : R) (lo : a <= z) (hi : z <= b)
    (x : R) (lower : b-t <= x) (upper : x <= a+t) : -t <= x-z ∧ x-z <= t := by
-- BEGIN_PROOF:sharp
  grind
-- END_PROOF:sharp

theorem nested (x e : R) (pos : 0 <= e) (small : -e <= x ∧ x <= e) :
    -(2*e) <= x ∧ x <= 2*e := by
-- BEGIN_PROOF:nested
  grind
-- END_PROOF:nested

end PilotBounds
#print axioms PilotBounds.pilot
#print axioms PilotBounds.transport
#print axioms PilotBounds.secant
#print axioms PilotBounds.scale
#print axioms PilotBounds.row
#print axioms PilotBounds.base
#print axioms PilotBounds.budget
#print axioms PilotBounds.reserve
#print axioms PilotBounds.sharp
#print axioms PilotBounds.nested
