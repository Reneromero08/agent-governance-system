/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
-/
import Std
set_option autoImplicit false
namespace Clock

theorem square_residues (x : Nat) : x*x % 4 = 0 ∨ x*x % 4 = 1 := by
-- BEGIN_PROOF:square_residues
  rw [Nat.mul_mod]
  have h : x % 4 = 0 ∨ x % 4 = 1 ∨ x % 4 = 2 ∨ x % 4 = 3 := by omega
  rcases h with h|h|h|h <;> rw [h] <;> decide
-- END_PROOF:square_residues

theorem odd_norm (a b : Nat) (h : (a*a+b*b) % 2 = 1) :
    (a*a+b*b) % 4 = 1 := by
-- BEGIN_PROOF:odd_norm
  have ha := square_residues a
  have hb := square_residues b
  omega
-- END_PROOF:odd_norm

theorem gap (p q : Nat) (hp : p % 4 = 1) (hq : q % 4 = 1)
    (h1 : p < q+4) (h2 : q < p+4) : p = q := by
-- BEGIN_PROOF:gap
  omega
-- END_PROOF:gap
end Clock
#print axioms Clock.square_residues
#print axioms Clock.odd_norm
#print axioms Clock.gap
