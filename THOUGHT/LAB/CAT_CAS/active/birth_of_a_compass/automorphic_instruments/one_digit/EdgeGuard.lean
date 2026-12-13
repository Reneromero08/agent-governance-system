/- Sharp thresholds at e/D = 1/40 for one open search window.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh guard216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace EdgeGuard
set_option maxHeartbeats 1200000

-- After dividing the EdgeWindow inequalities by D, the forward interval
-- satisfies 11*t >= 10*h - 1 and 9*t <= 10*h + 1.
def Allowed (h t : Rat) : Prop :=
  0 ≤ t ∧ 10*h-1 ≤ 11*t ∧ 9*t ≤ 10*h+1

def Covers (h m : Rat) : Prop :=
  ∀ t : Rat, Allowed h t → m-1 < t ∧ t < m+1

theorem vertex (h : Rat) (pos : 0 < h) :
    Covers h h ↔ h < 8 := by
-- BEGIN_PROOF:vertex
  unfold Covers Allowed
  constructor
  · intro ok
    have e := ok ((10*h+1)/9) (by grind)
    grind
  · intro bound t ht
    grind
-- END_PROOF:vertex

theorem midpoint (h l u : Rat) (pos : 0 < h)
    (lower : (l = 0 ∧ 10*h ≤ 1) ∨ 11*l = 10*h-1 ∧ 1 ≤ 10*h)
    (upper : 9*u = 10*h+1) :
    Covers h ((l+u)/2) ↔ 10*h < 89 := by
-- BEGIN_PROOF:midpoint
  unfold Covers Allowed
  constructor
  · intro ok
    have e := ok u (by grind)
    grind
  · intro bound t ht
    grind
-- END_PROOF:midpoint

theorem anyCenter (h : Rat) (pos : 0 < h) :
    (∃ m : Rat, Covers h m) ↔ 10*h < 89 := by
-- BEGIN_PROOF:anyCenter
  constructor
  · rintro ⟨m,hm⟩
    unfold Covers Allowed at hm
    by_cases small : 10*h ≤ 1
    · grind
    · have left := hm ((10*h-1)/11) (by grind)
      have right := hm ((10*h+1)/9) (by grind)
      grind
  · intro bound
    by_cases small : 10*h ≤ 1
    · exact ⟨_, (midpoint h 0 ((10*h+1)/9) pos (Or.inl ⟨rfl,small⟩) (by grind)).mpr bound⟩
    · exact ⟨_, (midpoint h ((10*h-1)/11) ((10*h+1)/9) pos (Or.inr (by grind)) (by grind)).mpr bound⟩
-- END_PROOF:anyCenter
end EdgeGuard
#print axioms EdgeGuard.vertex
#print axioms EdgeGuard.midpoint
#print axioms EdgeGuard.anyCenter
