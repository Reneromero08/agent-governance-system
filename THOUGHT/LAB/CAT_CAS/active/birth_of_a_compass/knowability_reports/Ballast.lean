/-
FRAME: calibration
OFF-FRAME: bounded observations of unknown additive actuators
CARRIER: catalytic_tape
REPRO: python3 -B audit_ballast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which safe experiments generate new safe experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Ballast

def covers (R : Int → Prop) (s : Int) : Prop :=
  ∀ z, R z ↔ -s ≤ z ∧ z ≤ s

theorem extend (R : Int → Prop) (s w : Int) (h : covers R s)
    (hw : 0 ≤ w) (safe : w ≤ s+1) :
    covers (fun z => R z ∨ R (z-w) ∨ R (z+w)) (s+w) := by
-- BEGIN_PROOF:extend
  intro z
  simp only [h z, h (z-w), h (z+w)]
  omega
-- END_PROOF:extend

theorem growth (s : Nat → Nat) (start : s 0 = 0)
    (bound : ∀ n, s (n+1) ≤ 2*s n+1) (n : Nat) :
    s n + 1 ≤ 2^n := by
-- BEGIN_PROOF:growth
  induction n with
  | zero => simp [start]
  | succ n ih =>
    have step := bound n
    rw [Nat.pow_succ]
    omega
-- END_PROOF:growth

theorem centered (nominal : Int) (lo : -1 ≤ nominal-1)
    (hi : nominal+1 ≤ 1) : nominal = 0 := by
-- BEGIN_PROOF:centered
  omega
-- END_PROOF:centered

theorem cutDepth (t : Nat → Nat) (n : Nat) (first : 1 ≤ t 0)
    (step : ∀ i, i < n → t i < t (i+1)) : n+1 ≤ t n := by
-- BEGIN_PROOF:cutDepth
  induction n with
  | zero => exact first
  | succ n ih =>
    have a := ih (fun i h => step i (by omega))
    have b := step n (by omega)
    omega
-- END_PROOF:cutDepth

end Ballast
#print axioms Ballast.extend
#print axioms Ballast.growth
#print axioms Ballast.centered
#print axioms Ballast.cutDepth
