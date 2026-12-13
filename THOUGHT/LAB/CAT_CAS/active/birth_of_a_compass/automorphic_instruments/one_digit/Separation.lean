/-
Two response directions, sharp distance after eliminating a missing coordinate, and bias.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Separation

/-- A and B are squared lengths and C is the inner product of the directions. -/
def cost (A B C x w : Rat) := A*x*x + 2*C*x*w + B*w*w
def det (A B C : Rat) := A*B-C*C

theorem square (A B C x w : Rat) :
    B*cost A B C x w = det A B C*x*x+(B*w+C*x)*(B*w+C*x) := by
-- BEGIN_PROOF:square
  unfold cost det
  grind
-- END_PROOF:square

/-- The least possible squared displacement for fixed x, after multiplying by B. -/
theorem sharp (A B C x w : Rat) :
    det A B C*x*x ≤ B*cost A B C x w ∧
    (det A B C*x*x = B*cost A B C x w ↔ B*w+C*x = 0) := by
-- BEGIN_PROOF:sharp
  rw [square]
  have h : 0 ≤ (B*w+C*x)*(B*w+C*x) := by
    rcases (show 0 ≤ B*w+C*x ∨ B*w+C*x ≤ 0 from Rat.le_total) with a | a
    · exact Rat.mul_nonneg a a
    · have := Rat.mul_nonneg (show 0 ≤ -(B*w+C*x) by grind)
          (show 0 ≤ -(B*w+C*x) by grind)
      grind
  constructor
  · grind
  · constructor
    · intro g
      have eq : (B*w+C*x)*(B*w+C*x) = 0 := by grind
      exact (Rat.mul_eq_zero.mp eq).elim id id
    · intro g
      rw [g]
      grind
-- END_PROOF:sharp

theorem attainable (A B C x : Rat) (h : 0 < B) :
    ∃ w, B*cost A B C x w = det A B C*x*x := by
-- BEGIN_PROOF:attainable
  refine ⟨-(C*x)/B, ?_⟩
  symm
  apply (sharp A B C x _).2.mpr
  rw [Rat.mul_comm B, Rat.div_mul_cancel (show B ≠ 0 by grind)]
  grind
-- END_PROOF:attainable

theorem ambiguous (A B C : Rat) (h : 0 < B) (flat : det A B C = 0) :
    ∃ x w, x ≠ 0 ∧ cost A B C x w = 0 := by
-- BEGIN_PROOF:ambiguous
  obtain ⟨w, hw⟩ := attainable A B C 1 h
  rw [flat] at hw
  refine ⟨1, w, by decide, ?_⟩
  have eq : B*cost A B C 1 w = 0 := by grind
  exact (Rat.mul_eq_zero.mp eq).resolve_left (by grind)
-- END_PROOF:ambiguous

/-- If two compatible parameters each fit within radius e, triangle inequality
gives the cost hypothesis. -/
theorem resolution (A B C x w e : Rat) (h : 0 < B)
    (bound : cost A B C x w ≤ 4*e*e) :
    det A B C*x*x ≤ 4*B*e*e := by
-- BEGIN_PROOF:resolution
  have lo := (sharp A B C x w).1
  have hi := Rat.mul_le_mul_of_nonneg_left bound (show 0 ≤ B by grind)
  grind
-- END_PROOF:resolution

theorem omitted (A C K plain joint weight : Rat)
    (fit : K+A*plain = 0) (adjusted : K+A*joint+C*weight = 0) :
    A*(plain-joint) = C*weight := by
-- BEGIN_PROOF:omitted
  grind
-- END_PROOF:omitted

end Separation
#print axioms Separation.square
#print axioms Separation.sharp
#print axioms Separation.attainable
#print axioms Separation.ambiguous
#print axioms Separation.resolution
#print axioms Separation.omitted
