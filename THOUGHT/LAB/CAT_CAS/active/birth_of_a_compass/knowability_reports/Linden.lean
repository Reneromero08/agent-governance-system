/-
FRAME: readout
OFF-FRAME: counterfactual prefix training snapshots on isolated Eigen Buddy V2 adapters
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error linden_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a measuring program from partial predictions of actual weight changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: training telemetry in software, no deployed edits or language quality claim
-/
import Std
set_option autoImplicit false
namespace Linden

-- Scalar identities apply componentwise to the real and imaginary parts.
theorem temporal (t v old sum piece : Rat)
    (now : t*v=sum+piece) (prior : (t-1)*old=sum) :
    t*v-(t-1)*old=piece := by
-- BEGIN_PROOF:prefix
  grind
-- END_PROOF:prefix

theorem residual (t s e z q p : Rat)
    (mean : t*q=z+(t-1)*p) :
    9*t*(5*s*e*q)-5*(9*s*e*z)=45*(t-1)*s*e*p := by
-- BEGIN_PROOF:residual
  grind
-- END_PROOF:residual

-- Every orthonormal coefficient overwrite is exact on that coefficient.
theorem overwrite (actual old : Rat) : old+(actual-old)=actual := by
-- BEGIN_PROOF:overwrite
  grind
-- END_PROOF:overwrite

-- Changing the latent basis is invisible to the visible product.
theorem hidden (e z a b : Rat) (inv : a*b=1) :
    (e*a)*(b*z)=e*z := by
-- BEGIN_PROOF:hidden
  grind
-- END_PROOF:hidden

-- Earlier errors can hide a prefix contrast. Two columns move oppositely.
theorem alias (a b c e : Rat) :
    e*(a+c)+e*(b-c)=e*a+e*b := by
-- BEGIN_PROOF:alias
  grind
-- END_PROOF:alias

theorem reveal (a b c e f : Rat) (nz : (e-f)*c ≠ 0) :
    e*(a+c)+f*(b-c) ≠ e*a+f*b := by
-- BEGIN_PROOF:reveal
  intro h
  apply nz
  grind
-- END_PROOF:reveal

-- No action in the kernel of the retained questions changes their answers.
theorem kernel (x y a b k : Rat) (zero : a*x+b*y=0) :
    a*(1+k*x)+b*(1+k*y)=a+b := by
-- BEGIN_PROOF:kernel
  grind
-- END_PROOF:kernel

end Linden
#print axioms Linden.temporal
#print axioms Linden.residual
#print axioms Linden.overwrite
#print axioms Linden.hidden
#print axioms Linden.alias
#print axioms Linden.reveal
#print axioms Linden.kernel
