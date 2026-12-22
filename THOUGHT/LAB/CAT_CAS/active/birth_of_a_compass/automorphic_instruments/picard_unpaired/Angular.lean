/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
-/
import Std
set_option autoImplicit false
namespace Angular
open Lean.Grind
variable {K : Type} [Field K]

theorem imaginary (a b c s : K) :
    2*c*s*((a*a-1)-(b*b-1)) = 2*((a+b)*c)*((a-b)*s) := by
-- BEGIN_PROOF:imaginary
  grind
-- END_PROOF:imaginary

theorem realPart (a b c s : K) (unit : c*c+s*s=1) :
    (c*c-s*s)*((a*a-1)+(b*b-1))+a*b =
     ((a+b)*c)^2 - ((a-b)*s)^2 - a*b - 2*(c*c-s*s) := by
-- BEGIN_PROOF:realPart
  grind
-- END_PROOF:realPart

theorem shift (x a r : K) :
    ((x+a)^2+r^2) - ((2-x+a)^2+r^2) = 4*(a+1)*(x-1) := by
-- BEGIN_PROOF:shift
  grind
-- END_PROOF:shift
end Angular
#print axioms Angular.imaginary
#print axioms Angular.realPart
#print axioms Angular.shift
