/-
FRAME: readout
OFF-FRAME: isolated Eigen Buddy low rank phase adapters with controlled input columns
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error alder_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, distinguish access from scheduling and derive the entire observable space
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic training on software copies, no model deployment or quality claim
-/
import Std
set_option autoImplicit false
namespace Alder

-- One normalized first moment operation, denominators cleared.
theorem join (a b x y z : Rat) (hx : x*(1+a)=a) (hy : y*(1+b)=b)
    (hz : z*(1+a+b)=a+b) :
    (1-x*y)*z=x+y-2*x*y := by
-- BEGIN_PROOF:join
  grind
-- END_PROOF:join

theorem unit (a b x y : Rat) (hx : x*(1+a)=a) (hy : y*(1+b)=b) :
    (1-x*y)*(1+a)*(1+b)=1+a+b := by
-- BEGIN_PROOF:unit
  grind
-- END_PROOF:unit

theorem read (q a x : Rat) (hx : x*(1+a)=a) :
    q*x*(1+a)=q*a := by
-- BEGIN_PROOF:read
  grind
-- END_PROOF:read

-- A common projection cannot detect a balanced perturbation.
theorem blind (u v a b w : Rat) (same : u+v=a+b) :
    w*u+w*v=w*a+w*b := by
-- BEGIN_PROOF:blind
  grind
-- END_PROOF:blind

theorem visible (x y a b t : Rat) (h : (x-y)*t ≠ 0) :
    x*(a+t)+y*(b-t) ≠ x*a+y*b := by
-- BEGIN_PROOF:visible
  intro e
  apply h
  grind
-- END_PROOF:visible

-- Every surviving slice has a disjoint partner of at least the same lower bound.
theorem split (k left right r : Nat) (total : left+right ≤ k)
    (hl : 2^r ≤ left) (hr : 2^r ≤ right) : 2^(r+1) ≤ k := by
-- BEGIN_PROOF:split
  rw [Nat.pow_succ]
  omega
-- END_PROOF:split

theorem plain (x y a b : Rat) (one : x=0) (two : y=0) :
    a*x+b*y=0 := by
-- BEGIN_PROOF:plain
  grind
-- END_PROOF:plain

end Alder
#print axioms Alder.join
#print axioms Alder.unit
#print axioms Alder.read
#print axioms Alder.blind
#print axioms Alder.visible
#print axioms Alder.split
#print axioms Alder.plain
