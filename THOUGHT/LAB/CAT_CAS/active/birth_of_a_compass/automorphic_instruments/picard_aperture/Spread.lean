/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains
-/
import Std
set_option autoImplicit false
namespace Spread
open Lean.Grind
variable {K : Type} [Field K]

theorem residual (m v w d e u t : K)
    (hu : u = m^2 + d*m + v)
    (ht : t = m^3 + (2*d+e)*m^2 + d*(d+e)*m + (3*m+2*d+e)*v + w) :
    d*(m*t-u^2) - e*(d*m+v)*u =
      m*v*((d-e)*m-d*e) + d*m*w - (d+e)*v^2 := by
-- BEGIN_PROOF:residual
  rw [hu, ht]
  grind
-- END_PROOF:residual

theorem support (m a b v : K) :
    (m^2+v) - (a+b)*m + a*b = v - (m-a)*(b-m) := by
-- BEGIN_PROOF:support
  grind
-- END_PROOF:support

theorem gain (a b c p x : K) :
    (p*a)*(p*x^2*c)*b^2 = (p*x*b)^2*(a*c) := by
-- BEGIN_PROOF:gain
  grind
-- END_PROOF:gain
end Spread
#print axioms Spread.residual
#print axioms Spread.support
#print axioms Spread.gain
