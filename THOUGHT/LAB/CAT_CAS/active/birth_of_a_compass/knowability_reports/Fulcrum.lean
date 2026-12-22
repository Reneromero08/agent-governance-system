/-
FRAME: readout
OFF-FRAME: counterfactual activation patches at two frozen Eigen Buddy R3 vocabulary heads
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error fulcrum_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use responses to synthesize an intervention outside the original attainable set
BRANCH_STATUS: OPEN
OFF_MOONSHOT: instructed token control with oracle targets, no language learning or hardware claim
-/
import Std
set_option autoImplicit false
namespace Fulcrum

def advantage : List (Rat × Rat) → Rat
  | [] => 0
  | (a,h)::xs => a*h + advantage xs

def budget : List (Rat × Rat) → Rat
  | [] => 0
  | (a,_)::xs => (if 0 ≤ a then a else -a) + budget xs

theorem support (xs : List (Rat × Rat))
    (box : ∀ p ∈ xs, -1 ≤ p.2 ∧ p.2 ≤ 1) :
    advantage xs ≤ budget xs := by
-- BEGIN_PROOF:support
  induction xs with
  | nil => simp [advantage, budget]
  | cons p xs ih =>
    obtain ⟨a,h⟩ := p
    have hb : -1 ≤ h ∧ h ≤ 1 := box (a,h) (by simp)
    have rest := ih (by intro p hp; exact box p (by simp [hp]))
    have one : a*h ≤ (if 0 ≤ a then a else -a) := by
      by_cases ha : 0 ≤ a
      · have hm := Rat.mul_le_mul_of_nonneg_left hb.2 ha
        have h' : a ≤ (if 0 ≤ a then a else -a) := by simp [ha]
        grind
      · have hn : 0 ≤ -a := by grind
        have hm := Rat.mul_le_mul_of_nonneg_left hb.1 hn
        have h' : -a ≤ (if 0 ≤ a then a else -a) := by simp [ha]
        grind
    simp only [advantage, budget]
    grind
-- END_PROOF:support

theorem obstruction (xs : List (Rat × Rat)) (logV loss : Rat)
    (box : ∀ p ∈ xs, -1 ≤ p.2 ∧ p.2 ≤ 1)
    (jensen : logV - advantage xs ≤ loss)
    (gap : 4 + budget xs < logV) :
    4 < loss := by
-- BEGIN_PROOF:obstruction
  have h := support xs box
  grind
-- END_PROOF:obstruction

end Fulcrum
#print axioms Fulcrum.support
#print axioms Fulcrum.obstruction
