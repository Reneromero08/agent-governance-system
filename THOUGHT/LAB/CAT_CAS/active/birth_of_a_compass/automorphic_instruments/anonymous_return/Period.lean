/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
-/
import Std
set_option autoImplicit false
namespace Period
open Lean.Grind
variable {K : Type} [Field K]

theorem blind (z a : K) (h : a^2 = a) :
    (z+a)*(z+1-a) = z*(z+1) := by
-- BEGIN_PROOF:blind
  grind
-- END_PROOF:blind

theorem reciprocal (x y a b : K) (h : x*y = 1) (g : a*b = 1) :
    (x-a)*(x-b) = x^2*(y-a)*(y-b) := by
-- BEGIN_PROOF:reciprocal
  grind
-- END_PROOF:reciprocal

theorem fork (base delta q : K) (h : delta*q = 2) :
    (2-delta*q)*base = 0 := by
-- BEGIN_PROOF:fork
  rw [h]
  grind
-- END_PROOF:fork
end Period
#print axioms Period.blind
#print axioms Period.reciprocal
#print axioms Period.fork
