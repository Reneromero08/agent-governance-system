/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
-/
import Std
set_option autoImplicit false
namespace FilterLaw
open Lean.Grind
variable {K : Type} [CommRing K]

theorem reciprocal (a b x y z t w : K) :
    (z+a*t+b*w) + a*(y+a*z+b*t) + b*(x+a*y+b*z) =
    (z+a*y+b*x) + a*(t+a*z+b*y) + b*(w+a*t+b*z) := by
-- BEGIN_PROOF:reciprocal
  grind
-- END_PROOF:reciprocal

theorem forced (p f g mid : K)
    (h : p*f-mid+g=0) (k : p*g-mid+f=0) :
    (p-1)*(f-g)=0 := by
-- BEGIN_PROOF:forced
  grind
-- END_PROOF:forced

theorem erase (a u v x y : K)
    (h : x=a*u-2*v) (k : y=x-a*u+2*v) :
    y=0 := by
-- BEGIN_PROOF:erase
  grind
-- END_PROOF:erase
end FilterLaw
#print axioms FilterLaw.reciprocal
#print axioms FilterLaw.forced
#print axioms FilterLaw.erase
