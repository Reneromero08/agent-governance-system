/-
FRAME: readout
OFF-FRAME: blind transport across phase trajectories from isolated Eigen Buddy token encoders
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error larch_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn unpredictable residuals into new physical measurements without a stage schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native fields drive simulated gauge changes, no deployment or semantic accuracy claim
-/
import Std
set_option autoImplicit false
namespace Larch

-- Pair of projected estimates after any number of in-span corrections.
def advance (x y : Rat) : Nat → Rat × Rat
  | 0 => (x,y)
  | n+1 =>
    let p := advance x y n
    (p.2,2*p.2-p.1)

theorem straight (x y : Rat) (n : Nat) :
    advance x y n = (x+n*(y-x),y+n*(y-x)) := by
-- BEGIN_PROOF:straight
  induction n with
  | zero => simp [advance] <;> grind
  | succ n ih =>
    rw [advance, ih]
    simp only [Prod.mk.injEq]
    constructor <;> grind
-- END_PROOF:straight

-- A new projected measurement is independent of any correction
-- whose projection vanishes, given the anchor values and the gap.
theorem residual (x y z : Rat) (n : Nat) :
    z - (2*(advance x y n).2 - (advance x y n).1) =
      z-y-((n : Rat)+1)*(y-x) := by
-- BEGIN_PROOF:residual
  rw [straight]
  grind
-- END_PROOF:residual

theorem feedback (a b c x y z : Rat) :
    ((z+c)-2*(y+b)+(x+a))-(z-2*y+x) = c-2*b+a := by
-- BEGIN_PROOF:feedback
  grind
-- END_PROOF:feedback

-- Keep the pilot unchanged. Conjugate the other relative phases.
-- A real part is invariant while the imaginary part reverses.
theorem mirror (r s u v : Rat) (unit : u*u+v*v=1) :
    u*(r*u+s*v)+v*(r*v-s*u) = r ∧
    u*(r*v-s*u)-v*(r*u+s*v) = -s := by
-- BEGIN_PROOF:mirror
  constructor <;> grind
-- END_PROOF:mirror

theorem split (p q t : Rat)
    (high : p+q>t) (large : q>p-t) : p+q>t ∧ p-q<t := by
-- BEGIN_PROOF:split
  grind
-- END_PROOF:split

end Larch
#print axioms Larch.straight
#print axioms Larch.residual
#print axioms Larch.feedback
#print axioms Larch.mirror
#print axioms Larch.split
