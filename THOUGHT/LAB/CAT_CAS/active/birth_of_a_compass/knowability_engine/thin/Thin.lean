/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify.py --check
-/
import Std
set_option autoImplicit false
namespace Thin
open Std Lean.Grind

theorem barriers (n k : Nat) (npos : 0 < n) (steps : 9*n ≤ 4*k) :
    3*n < 2*k ∧ 15*n + 10*k ≤ 25*(2*k - 3*n) := by
-- BEGIN_PROOF:barriers
  omega
-- END_PROOF:barriers

theorem sites (n : Nat) (dim : n ≤ 4473 + 1) :
    9*n ≤ 4*((9*n+3)/4) ∧ (9*n+3)/4 ≤ 10067 := by
-- BEGIN_PROOF:sites
  omega
-- END_PROOF:sites

theorem threshold :
    (5*22925965*(2:Nat)^48 + 10^12)*8192 < 10^12*2^48 := by
-- BEGIN_PROOF:threshold
  decide
-- END_PROOF:threshold

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

theorem projection (full restricted residual noise : R)
    (frame : full ≤ restricted) (pythagoras : restricted + residual = noise)
    (squares : 0 ≤ residual) : full ≤ noise := by
-- BEGIN_PROOF:projection
  grind
-- END_PROOF:projection

theorem sensor (constant wave selected budget : R)
    (c : constant ≤ 25) (f : selected ≤ 25*wave) (r : 1+wave ≤ budget) :
    constant + selected ≤ 25*budget := by
-- BEGIN_PROOF:sensor
  grind
-- END_PROOF:sensor

theorem lower_score (D P T score : R)
    (pos : 0 < D) (id : score*D = D + T - D*(P+D))
    (cs : D*D ≤ T) (cap : 3*P ≤ 2) : 1 ≤ 3*score := by
-- BEGIN_PROOF:lower_score
  have c := OrderedRing.mul_nonneg (show 0 ≤ D by grind) (show 0 ≤ 2-3*P by grind)
  apply Classical.byContradiction
  intro h
  have u := OrderedRing.mul_pos pos (show 0 < 1-3*score by grind)
  grind
-- END_PROOF:lower_score

end Thin
