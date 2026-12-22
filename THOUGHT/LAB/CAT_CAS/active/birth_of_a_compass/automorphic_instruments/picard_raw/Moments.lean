/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
-/
import Std
set_option autoImplicit false
namespace Moments
open Lean.Grind
variable {K : Type} [Field K]

def D (x y z t : K) : K :=
  (1+y-x*x)*(1+y+t-y*y)-(x+z-x*y)^2

theorem gram (x y z t : K) :
    (1+y)*(1+y+t)-(x+z)^2 -
      x*(x*(1+y+t)-y*(x+z)) + y*(x*(x+z)-(1+y)*y) =
    D x y z t := by
-- BEGIN_PROOF:gram
  unfold D
  grind
-- END_PROOF:gram

theorem two (a b w : K) :
    D (w*a+(1-w)*b)
      (w*(a^2-1)+(1-w)*(b^2-1))
      (w*(a^3-2*a)+(1-w)*(b^3-2*b))
      (w*(a^4-3*a^2+1)+(1-w)*(b^4-3*b^2+1)) = 0 := by
-- BEGIN_PROOF:two
  unfold D
  grind
-- END_PROOF:two

theorem closure (p q t u v g : K) :
    ((p*g+u^2)-p*g)*((q*g+v^2)-q*g) = ((t*g+u*v)-t*g)^2 := by
-- BEGIN_PROOF:closure
  grind
-- END_PROOF:closure
end Moments
#print axioms Moments.gram
#print axioms Moments.two
#print axioms Moments.closure
