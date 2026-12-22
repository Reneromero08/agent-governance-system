/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments
-/
import Std
set_option autoImplicit false
namespace Scale
open Lean.Grind
variable {K : Type} [Field K]

theorem quotient (a b h x y : K) (lift : a*x = b*y) :
    (h*a^2)*x^2 = (h*b^2)*y^2 := by
-- BEGIN_PROOF:quotient
  have p := congrArg (fun u : K => h*u^2) lift
  grind
-- END_PROOF:quotient

theorem calibration (p q x y c : K) (h : p*x^2 = q*y^2) :
    p*(c*x)^2 = q*(c*y)^2 := by
-- BEGIN_PROOF:calibration
  have v := congrArg (fun u : K => u*c^2) h
  grind
-- END_PROOF:calibration

theorem thirds (x y z : K) (t : K → K)
    (add : ∀ a b, t (a+b) = t a + t b) (hx : t x = 0) (hy : t y = 0)
    (link : t (x+y+z) = 0) : t z = 0 := by
-- BEGIN_PROOF:thirds
  rw [add, add, hx, hy] at link
  grind
-- END_PROOF:thirds
end Scale
#print axioms Scale.quotient
#print axioms Scale.calibration
#print axioms Scale.thirds
