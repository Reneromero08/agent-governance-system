/-
FRAME: readout
OFF-FRAME: sparse phase changes in isolated Eigen Buddy R3 models with a one-bit projection monitor
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error kestrel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover a measurement from an ambiguity and transport a later adapter
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated maintenance interface and compensated model copies, no production edits
-/
import Std
set_option autoImplicit false
namespace Kestrel

-- Units of pi. A positive pool must fit the residual directions
-- inside an open semicircle after one fixed choice of direction.
theorem aperture (lo hi aim : Rat)
    (left : aim - 1/2 < lo - 1/3)
    (right : hi + 1/3 < aim + 1/2) :
    hi - lo < 1/3 := by
-- BEGIN_PROOF:aperture
  grind
-- END_PROOF:aperture

theorem twoBits (parents : Nat) (hp : parents ≤ 4)
    (length : Rat) (h : length ≤ (parents : Rat) / 3) :
    length < 2 := by
-- BEGIN_PROOF:twoBits
  have small : parents = 0 ∨ parents = 1 ∨ parents = 2 ∨ parents = 3 ∨ parents = 4 := by omega
  rcases small with h0|h1|h2|h3|h4 <;> subst parents <;> norm_cast at h <;> grind
-- END_PROOF:twoBits

theorem threeBits (delta : Rat) (h : delta ≤ 1/8 + 1/1000) :
    delta + 1/3 < 1/2 := by
-- BEGIN_PROOF:threeBits
  grind
-- END_PROOF:threeBits

-- Arc widths are in radians. Upper bound 0.002001 per successful answer set.
theorem batch (pieces measure : Rat)
    (n : pieces ≤ 800)
    (m : measure ≤ pieces * (2001/1000000)) :
    measure < (255/1000)*(628/100) := by
-- BEGIN_PROOF:batch
  grind
-- END_PROOF:batch

theorem twoRounds (a b : Nat) (h : a+b ≤ 55) :
    (2*a+1)*(2*b+1) ≤ 3136 := by
-- BEGIN_PROOF:twoRounds
  have hs : (2*a+1)*(2*b+1) ≤ (a+b+1)*(a+b+1) := by
    have sq : 0 ≤ ((a:Int)-b)*((a:Int)-b) := by
      by_cases hz : 0 ≤ (a:Int)-b
      · exact Int.mul_nonneg hz hz
      · have hw : 0 ≤ (b:Int)-a := by omega
        have ht := Int.mul_nonneg hw hw
        grind
    grind
  have h' : a+b+1 ≤ 56 := by omega
  exact Nat.le_trans hs (Nat.mul_le_mul h' h')
-- END_PROOF:twoRounds

end Kestrel
#print axioms Kestrel.aperture
#print axioms Kestrel.twoBits
#print axioms Kestrel.threeBits
#print axioms Kestrel.batch
#print axioms Kestrel.twoRounds
