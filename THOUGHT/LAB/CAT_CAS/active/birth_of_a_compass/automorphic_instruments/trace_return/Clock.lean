/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
-/
import Std
set_option autoImplicit false
namespace Clock
open Lean.Grind
variable {K : Type} [Field K]

theorem projection (a b x y t : K)
    (h : a = x+y) (g : b = x-y) (k : t = x*x+y*y) :
    a*a+b*b = 2*t := by
-- BEGIN_PROOF:projection
  rw [h,g,k]
  grind
-- END_PROOF:projection

theorem metric (a b c x y s t z w : K)
    (p : s = a*x+b*y) (q : t = b*x+c*y)
    (m : z = a*x*x+2*b*x*y+c*y*y) (r : w = a*c-b*b) :
    c*s*s-2*b*s*t+a*t*t = w*z := by
-- BEGIN_PROOF:metric
  rw [p,q,m,r]
  grind
-- END_PROOF:metric

theorem lift (u v w x r e : K)
    (p : u = e*r*x) (q : v*r = e*w) :
    u-r*v = -e*(w-r*x) := by
-- BEGIN_PROOF:lift
  rw [p]
  grind
-- END_PROOF:lift
end Clock
#print axioms Clock.projection
#print axioms Clock.metric
#print axioms Clock.lift
