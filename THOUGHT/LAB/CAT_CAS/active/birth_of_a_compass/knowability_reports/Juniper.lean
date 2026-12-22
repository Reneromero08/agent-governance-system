/-
FRAME: readout
OFF-FRAME: finite sign consequences of the learned accumulator under monotone readout ambiguity
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error juniper_kernel.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use learned coordinates to synthesize contradictions in competing history laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact mathematical source and archived software signs only
-/
import Std
set_option autoImplicit false
namespace Juniper

-- Cross-multiplied residual of the three balance maps.
theorem residual (a b c d z w : Rat) :
    a*(b-d*z)-(b*(a+(w-1)*c*z)-d*a*w*z) =
    (w-1)*(d*a-b*c)*z := by
-- BEGIN_PROOF:residual
  grind
-- END_PROOF:residual

theorem rigid (w p z : Rat) (diff : p ≠ 0) (pos : z ≠ 0)
    (h : (w-1)*p*z=0) : w=1 := by
-- BEGIN_PROOF:rigid
  rcases Rat.mul_eq_zero.mp h with h | h
  · rcases Rat.mul_eq_zero.mp h with h | h
    · grind
    · exact (diff h).elim
  · exact (pos h).elim
-- END_PROOF:rigid

-- Equality of the two downstream multipliers on a (z,z,-2z) null.
theorem split (w b : Rat) (nonzero : b ≠ 0) (cap : b ≠ 1)
    (h : 1+(w-1)*b=1+(w-1)*(b+4*b*(1-b))) : w=1 := by
-- BEGIN_PROOF:split
  have e : (w-1)*b*(1-b)=0 := by grind
  rcases Rat.mul_eq_zero.mp e with h | h
  · rcases Rat.mul_eq_zero.mp h with h | h
    · grind
    · exact (nonzero h).elim
  · grind
-- END_PROOF:split

theorem affine (v x q u a b : Rat) :
    v*(1+a*x)-q*(1+b*u)=(v-q)+a*(v*x)-b*(q*u) := by
-- BEGIN_PROOF:affine
  grind
-- END_PROOF:affine
end Juniper
#print axioms Juniper.residual
#print axioms Juniper.rigid
#print axioms Juniper.split
#print axioms Juniper.affine
