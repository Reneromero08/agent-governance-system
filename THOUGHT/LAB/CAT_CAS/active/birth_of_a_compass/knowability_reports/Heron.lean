/-
FRAME: readout
OFF-FRAME: compensated Eigen Buddy R3 frames and a one-bit scalar patch comparator
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error heron_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn a measured coordinate into a universal test of proposed transfers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional certificate arithmetic, no empirical gate score
-/
import Std
set_option autoImplicit false
namespace Heron

-- Sum of the signed radial coefficients must be positive to separate
-- the perfect vector from its one-coordinate errors. Average +/- r.
theorem pilot14 (s v : Rat)
    (hs : 0 < s) (smallest : 31*v ≤ s)
    (difference : (18/1000000000)*s < (1/2000000)*v) :
    False := by
-- BEGIN_PROOF:pilot14
  grind
-- END_PROOF:pilot14

-- b = 31 - 0.0000034. cos(0.0001) >= 1 - 5e-9.
theorem good (mass ref norm : Rat)
    (close : 31*(1-5/1000000000) ≤ mass)
    (top : ref ≤ 1) (n : norm ≤ 315/10) :
    mass - (31-34/10000000)*ref > (1/10000000+2/1000000000)*norm := by
-- BEGIN_PROOF:good
  grind
-- END_PROOF:good

theorem bad (mass ref norm : Rat)
    (miss : mass ≤ 31-1/2000000)
    (near : 1-5/1000000000 ≤ ref) (n : 3149/100 ≤ norm) :
    mass - (31-34/10000000)*ref < (1/10000000-2/1000000000)*norm := by
-- BEGIN_PROOF:bad
  grind
-- END_PROOF:bad

-- Each row can spoil at most two of seven choices per fixed fiber.
theorem cover (n a b c : Nat) (pos : n > 0)
    (ha : a ≤ 2*n) (hb : b ≤ 2*n) (hc : c ≤ 2*n) :
    a+b+c < 7*n := by
-- BEGIN_PROOF:cover
  omega
-- END_PROOF:cover

theorem spacing (gap : Rat) (h : 1/6*(30/1000000)^2/3 ≤ gap) :
    4/100000000000 < gap := by
-- BEGIN_PROOF:spacing
  grind
-- END_PROOF:spacing

-- Positive and negative threshold replies survive the common shrink.
theorem shrink (x : Rat) :
    (x ≥ 1/10000000 + 2/100000000000 →
     (1-3/1000000)*x > 1/10000000 + 1/100000000000) ∧
    (x ≤ 1/10000000 - 2/100000000000 →
     (1-3/1000000)*x < 1/10000000 - 1/100000000000) := by
-- BEGIN_PROOF:shrink
  grind
-- END_PROOF:shrink

-- The tangent vector from the cross product is invisible to both rows.
theorem tangent (a b c d e f : Rat) :
    a*(b*f-c*e)+b*(c*d-a*f)+c*(a*e-b*d) = 0 ∧
    d*(b*f-c*e)+e*(c*d-a*f)+f*(a*e-b*d) = 0 := by
-- BEGIN_PROOF:tangent
  grind
-- END_PROOF:tangent

-- Nonzero first normal. A perpendicular ray or its negative preserves
-- both signed inequalities while pushing a disk point to its boundary.
theorem escape (a b c d : Rat) (nz : a ≠ 0 ∨ b ≠ 0) :
    ∃ u v : Rat, (u ≠ 0 ∨ v ≠ 0) ∧ a*u+b*v = 0 ∧ 0 ≤ c*u+d*v := by
-- BEGIN_PROOF:escape
  by_cases h : 0 ≤ c*(-b)+d*a
  · exact ⟨-b, a, by grind⟩
  · exact ⟨b, -a, by grind⟩
-- END_PROOF:escape

end Heron
#print axioms Heron.pilot14
#print axioms Heron.good
#print axioms Heron.bad
#print axioms Heron.cover
#print axioms Heron.spacing
#print axioms Heron.shrink
#print axioms Heron.tangent
#print axioms Heron.escape
