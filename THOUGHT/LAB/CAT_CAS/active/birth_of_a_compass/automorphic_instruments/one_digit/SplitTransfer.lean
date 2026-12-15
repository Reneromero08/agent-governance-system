/- Algebra of two relative log lines and the independent cosine test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace SplitTransfer
open Std Lean.Grind
set_option maxHeartbeats 3000000
variable {R : Type} [CommRing R]

-- For p or p/5, p prime different from 5, factorization forces
-- all but one norm to be pure powers of 5 larger than 5.
-- These lemmas use that valuation budget as an explicit hypothesis.
theorem depth (count fives : Nat)
    (support : 2*(count-1) <= fives) (line : fives <= count) : count <= 2 := by
-- BEGIN_PROOF:depth
  omega
-- END_PROOF:depth

theorem single (count fives : Nat)
    (support : 2*(count-1) <= fives) (line : fives+1 = count) : count = 1 := by
-- BEGIN_PROOF:single
  omega
-- END_PROOF:single

theorem mixed (a b u v c s d e : R) :
    (a*u-b*v)*(s*d+c*e)+(a*v-b*u)*(s*d-c*e)
    = (a-b)*s*d*(u+v)+c*(a+b)*e*(u-v) := by
-- BEGIN_PROOF:mixed
  grind
-- END_PROOF:mixed

theorem connected (a b u v c s d e : R) :
    (a*u-b*v)*(s*d+c*e)+(a*v-b*u)*(s*d-c*e)
    - 2*c*(a+b)*e*(u-v) + c*(a+b)*e*(u-v)
    = (a-b)*s*d*(u+v) := by
-- BEGIN_PROOF:connected
  grind
-- END_PROOF:connected

theorem decode (u v x r : R) (rel : x*r = u-v) :
    (u+v)+x*r = 2*u ∧ (u+v)-x*r = 2*v := by
-- BEGIN_PROOF:decode
  grind
-- END_PROOF:decode

theorem companion (a b u v : R) :
    2*(a*u+b*v)-(a+b)*(u+v) = (a-b)*(u-v) := by
-- BEGIN_PROOF:companion
  grind
-- END_PROOF:companion

theorem conjugate (a b u v : R) : (a-b)*(v-u) = (b-a)*(u-v) := by
-- BEGIN_PROOF:conjugate
  grind
-- END_PROOF:conjugate

theorem alias (u v c s f d : R) :
    d*(u+v)-c*s*f+c*s*f = d*(u+v) := by
-- BEGIN_PROOF:alias
  grind
-- END_PROOF:alias

theorem obstruction (u v t : R) :
    (u+t)-(v+t) = u-v ∧ (u+t)+(v+t) = (u+v)+2*t := by
-- BEGIN_PROOF:obstruction
  grind
-- END_PROOF:obstruction

end SplitTransfer
#print axioms SplitTransfer.depth
#print axioms SplitTransfer.single
#print axioms SplitTransfer.mixed
#print axioms SplitTransfer.connected
#print axioms SplitTransfer.decode
#print axioms SplitTransfer.companion
#print axioms SplitTransfer.conjugate
#print axioms SplitTransfer.alias
#print axioms SplitTransfer.obstruction
