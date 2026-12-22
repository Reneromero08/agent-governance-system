/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
-/
import Std
set_option autoImplicit false
namespace ReturnLaw
open Lean.Grind
variable {K : Type} [Field K]

theorem forced (b w e a h x y z : K)
    (xy : x ≠ y) (xz : x ≠ z) (yz : y ≠ z)
    (r : h+a*x+(b-w+e*w)*x*x = 0)
    (s : h+a*y+(b-w+e*w)*y*y = 0)
    (t : h+a*z+(b-w+e*w)*z*z = 0) :
    b = (1-e)*w ∧ a = 0 := by
-- BEGIN_PROOF:forced
  have m : (x-y)*(a+(b-w+e*w)*(x+y)) = 0 := by grind
  have n : (x-z)*(a+(b-w+e*w)*(x+z)) = 0 := by grind
  have u : a+(b-w+e*w)*(x+y) = 0 := by grind
  have v : a+(b-w+e*w)*(x+z) = 0 := by grind
  have f : (b-w+e*w)*(y-z) = 0 := by grind
  have g : b-w+e*w = 0 := by grind
  grind
-- END_PROOF:forced

theorem split (a b c d : K) :
    (a+d)*(a+d)-4*(a*d-b*c) = (a-d)*(a-d)+4*b*c := by
-- BEGIN_PROOF:split
  grind
-- END_PROOF:split

theorem commonLine (a b c d x y z t r l : K)
    (h : a+b*r = l) (k : c+d*r = r*l)
    (comm : a*x+b*z = x*a+y*c)
    (off : a*y+b*t = x*b+y*d) (hb : b ≠ 0) :
    z+t*r = r*(x+y*r) := by
-- BEGIN_PROOF:commonLine
  have aux := congrArg (fun s : K => s*r) off
  have aux2 := congrArg (fun s : K => y*s) k
  have aux3 := congrArg (fun s : K => r*y*s) h
  have h0 : b*(z+t*r-r*(x+y*r)) = 0 := by grind
  grind
-- END_PROOF:commonLine
end ReturnLaw
#print axioms ReturnLaw.forced
#print axioms ReturnLaw.split
#print axioms ReturnLaw.commonLine
