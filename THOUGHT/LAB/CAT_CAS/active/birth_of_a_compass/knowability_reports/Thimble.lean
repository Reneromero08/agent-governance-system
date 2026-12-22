/-
FRAME: readout
OFF-FRAME: exact rational recovery of mixed vector measurements
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error thimble_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a reusable measurement update by replaying partial histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical sensor and software decoders, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Thimble

-- The two signed rows evaluated at the original signal.
theorem overlap (p q : Int) (hp : p = -3*9+2*16) (hq : q = -5*9+4*16) :
    p = 5 ∧ q = 19 ∧ (-3: Int)*4 - 2*(-5) = -2 := by
-- BEGIN_PROOF:overlap
  omega
-- END_PROOF:overlap

-- A single test at (-3,-5) forces j/h=-b/a. Use the two valuations.
theorem exponents (r s i j : Int)
    (atThree : i - r = -1) (atFive : j - s = 1) :
    i = r-1 ∧ j = s+1 := by
-- BEGIN_PROOF:exponents
  omega
-- END_PROOF:exponents

-- The final H(z,-2/3)=1 has zero valuations at two and five.
-- v2(z)=1, v5(z)=s. Hence no net scaling, even for unbounded powers.
theorem scale (r s : Int) (atTwo : r+s = 0) (atFive : r*s = 0) :
    r = 0 ∧ s = 0 := by
-- BEGIN_PROOF:scale
  have h := Int.mul_eq_zero.mp atFive
  omega
-- END_PROOF:scale

-- The row operation is invertible on the addressed pair and cancels
-- the measured entry. Here p and w are arbitrary other coordinates.
theorem update (a b p w : Rat) (nz : a ≠ 0) :
    a/a = 1 ∧ b - b/a*a = 0 ∧
    (w-b/a*p) + b*(p/a) = w ∧ a*(p/a) = p := by
-- BEGIN_PROOF:update
  have mul : a*(p/a) = p := by rw [Rat.mul_comm, Rat.div_mul_cancel nz]
  have mix : b/a*p = b*(p/a) := by
    calc
      b/a*p = b/a*(a*(p/a)) := congrArg (fun z => b/a*z) mul.symm
      _ = b*(p/a) := by rw [← Rat.mul_assoc, Rat.div_mul_cancel nz]
  have unit : a/a = 1 := by
    have eq : a/a*a = a := Rat.div_mul_cancel nz
    grind
  exact ⟨unit, by rw [Rat.div_mul_cancel nz]; grind, by rw [mix]; grind, mul⟩
-- END_PROOF:update

end Thimble
#print axioms Thimble.overlap
#print axioms Thimble.exponents
#print axioms Thimble.scale
#print axioms Thimble.update
