/- Conserved signed area on the ramified Hecke chain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh signed_area.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ask how one arithmetic symmetry carries two erased signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic follow-up to the same 76 odd Picard fits
OFF-FRAME: hypothetical access to coherent projections, no new band
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassArea
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- det [[x,-1],[1,0]] = 1. The same transfer for any two columns.
theorem area (x a b c d : R) :
    (x*a-b)*c - (x*c-d)*a = a*d-b*c := by grind

theorem adjacent (x a b c : R) (step : c=x*b-a) :
    c^2-b*(x*c-b) = b^2-a*c := by grind

theorem skip (x a b c d : R) (step : c=x*b-a) (next : d=x*c-b) :
    b*c-a*d = x*(b^2-a*c) := by grind

-- A and B are the second and third coefficients, with common scale r.
-- E and F are the first and second translated coefficients on the other ray.
theorem recover (x y r A B C D E F : R)
    (a : A=r*(x*x-1)) (b : B=x*A-r*x)
    (c : C=x*B-A) (d : D=x*C-B)
    (e : E=r*y*x) (f : F=y*A) :
    B^2-A*C=r^2 ∧ B*C-A*D=r^2*x ∧ A*F-B*E=r^2*y := by
  subst D C F E B A
  constructor
  · grind
  constructor <;> grind

-- Two squared norms give a real inner product with no division.
theorem interference (a b c d : R) :
    ((a+c)^2+(b+d)^2)-((a-c)^2+(b-d)^2) = 4*(a*c+b*d) := by grind

theorem uncompute (a b : R) : (a+b)-b=a := by grind
end CompassArea

#print axioms CompassArea.area
#print axioms CompassArea.adjacent
#print axioms CompassArea.skip
#print axioms CompassArea.recover
#print axioms CompassArea.interference
#print axioms CompassArea.uncompute
