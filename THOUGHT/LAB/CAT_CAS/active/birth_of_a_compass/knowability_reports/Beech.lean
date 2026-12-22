/-
FRAME: readout
OFF-FRAME: signed loss interventions on isolated Eigen Buddy adapter readouts with warm optimizer state
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error beech_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can discovered experimental programs force a feedback loop against every fixed plan
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled training dynamics on software copies, no semantic or deployed model claim
-/
import Std
set_option autoImplicit false
namespace Beech

-- The unknown scale survives in the square average but cancels in the mean.
theorem warm (b s : Rat) :
    b*((1-b)*s)+(1-b)*(-b*s)=0 := by
-- BEGIN_PROOF:warm
  grind
-- END_PROOF:warm

theorem expansion (r b s x : Rat) :
    r*(r*(s*s)+(-b*s)*(-b*s))+x*x=r*(r+b*b)*(s*s)+x*x := by
-- BEGIN_PROOF:expansion
  grind
-- END_PROOF:expansion

theorem decision (u v r a d : Rat) :
    u*(r*v+d*d)-a*v=(u*r-a)*v+u*d*d := by
-- BEGIN_PROOF:decision
  grind
-- END_PROOF:decision

-- The factor remaining after differentiating the normalized sum.
theorem eliminate (x a b : Rat) :
    (x+b)-(x+a)=b-a := by
-- BEGIN_PROOF:eliminate
  grind
-- END_PROOF:eliminate

theorem room (n bits units : Nat) (cover : n ≤ 1+bits)
    (budget : bits+10 ≤ units) : n+9 ≤ units := by
-- BEGIN_PROOF:room
  omega
-- END_PROOF:room

theorem split (l r cap : Nat) (size : l+r=2*cap)
    (left : l ≤ cap) (right : r ≤ cap) : l=cap ∧ r=cap := by
-- BEGIN_PROOF:split
  omega
-- END_PROOF:split

theorem sibling (l r cap : Nat) (size : l+r=2*cap)
    (miss : l≠cap) : l>cap ∨ r>cap := by
-- BEGIN_PROOF:sibling
  omega
-- END_PROOF:sibling

theorem prefixCharge (a b : Nat) :
    a*(a+1)+b*(b+1)+2*a*b=(a+b)*(a+b+1) := by
-- BEGIN_PROOF:prefixCharge
  grind
-- END_PROOF:prefixCharge

end Beech
#print axioms Beech.warm
#print axioms Beech.expansion
#print axioms Beech.decision
#print axioms Beech.eliminate
#print axioms Beech.room
#print axioms Beech.split
#print axioms Beech.sibling
#print axioms Beech.prefixCharge
