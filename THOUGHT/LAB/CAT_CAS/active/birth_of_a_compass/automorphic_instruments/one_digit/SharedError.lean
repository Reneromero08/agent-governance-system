/- The same log error enters both estimated moments.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh noise251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 check stability of two jointly observed moments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional finite noise audit
OFF-FRAME: estimate symmetric prime weights from magnitude data
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace SharedError
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem joint (s q u v : R) :
    2*(q+v)-(s+u)^2 = (2*q-s^2)+2*(v-s*u)-u^2 := by
-- BEGIN_PROOF:joint
  grind
-- END_PROOF:joint

theorem pixel (s a b e : R) : b*e-s*(a*e)=(b-s*a)*e := by
-- BEGIN_PROOF:pixel
  grind
-- END_PROOF:pixel

theorem append (s a b u v : R) :
    (v+b)-s*(u+a)=(v-s*u)+(b-s*a) := by
-- BEGIN_PROOF:append
  grind
-- END_PROOF:append

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem enclosure (s q u v h k : R)
    (p : -h ≤ 2*(v-s*u) ∧ 2*(v-s*u) ≤ h)
    (r : 0 ≤ u^2 ∧ u^2 ≤ k) :
    2*q-s^2-h-k ≤ 2*(q+v)-(s+u)^2 ∧
    2*(q+v)-(s+u)^2 ≤ 2*q-s^2+h := by
-- BEGIN_PROOF:enclosure
  rw [joint]
  grind
-- END_PROOF:enclosure

end SharedError
#print axioms SharedError.joint
#print axioms SharedError.pixel
#print axioms SharedError.append
#print axioms SharedError.enclosure
