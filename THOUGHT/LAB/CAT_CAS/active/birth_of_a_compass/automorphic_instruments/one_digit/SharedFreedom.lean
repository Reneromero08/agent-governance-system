/- A pair of strict fits can leave an entire hidden coordinate free.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh liberty222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish model coverage from coordinate recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact interpolation in a finite system of affine constraints
OFF-FRAME: estimates a missing coefficient conditional on a supplied location
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace SharedFreedom
set_option maxHeartbeats 2000000

def mix (u v t : Rat) := u + (v-u)*t

theorem segment (u v t : Rat) (h : 0 ≤ t ∧ t ≤ 1) :
    (u ≤ mix u v t ∧ mix u v t ≤ v) ∨ (v ≤ mix u v t ∧ mix u v t ≤ u) := by
-- BEGIN_PROOF:segment
  unfold mix
  by_cases a : u ≤ v
  · have p := Rat.mul_nonneg (show 0 ≤ v-u by grind) h.1
    have q := Rat.mul_nonneg (show 0 ≤ v-u by grind) (show 0 ≤ 1-t by grind)
    left
    grind
  · have p := Rat.mul_nonneg (show 0 ≤ u-v by grind) h.1
    have q := Rat.mul_nonneg (show 0 ≤ u-v by grind) (show 0 ≤ 1-t by grind)
    right
    grind
-- END_PROOF:segment

def box (x : Rat) := -2 ≤ x ∧ x ≤ 2

theorem bounded (u v t : Rat) (h : 0 ≤ t ∧ t ≤ 1) (p : box u) (q : box v) :
    box (mix u v t) := by
-- BEGIN_PROOF:bounded
  have s := segment u v t h
  unfold box at *
  grind
-- END_PROOF:bounded

variable {I : Type}
def fits (a b c d : I → Rat) (e x y z : Rat) :=
  box x ∧ box y ∧ box z ∧ ∀ i,
    -e < a i + b i*x + c i*y + d i*z ∧ a i + b i*x + c i*y + d i*z < e

theorem free (a b c d : I → Rat) (e u v p q : Rat)
    (left : fits a b c d e u v (-2)) (right : fits a b c d e p q 2) :
    ∀ z, box z → ∃ x y, fits a b c d e x y z := by
-- BEGIN_PROOF:free
  intro z hz
  let t := (z+2)/4
  have eq : t*4 = z+2 := Rat.div_mul_cancel (a := z+2) (by decide : (4 : Rat) ≠ 0)
  have ht : 0 ≤ t ∧ t ≤ 1 := by unfold box at hz; grind
  refine ⟨mix u p t, mix v q t, bounded u p t ht left.1 right.1,
    bounded v q t ht left.2.1 right.2.1, hz, ?_⟩
  intro i
  have h := left.2.2.2 i
  have k := right.2.2.2 i
  have s := segment (a i + b i*u + c i*v + d i*(-2)) (a i + b i*p + c i*q + d i*2) t ht
  have identity : a i + b i*mix u p t + c i*mix v q t + d i*z =
      mix (a i + b i*u + c i*v + d i*(-2)) (a i + b i*p + c i*q + d i*2) t := by
    unfold mix
    have zz : z = t*4-2 := by grind
    rw [zz]
    grind
  rw [identity]
  grind
-- END_PROOF:free

-- Even a free coordinate can be essential for retaining a fixed pair.
theorem omitted (a b c d : I → Rat) (e x y z : Rat)
    (h : fits a b c d e x y z) (bad : ¬fits a b c d e x y 0) :
    (∃ w, fits a b c d e x y w) ∧ z ≠ 0 := by
-- BEGIN_PROOF:omitted
  exact ⟨⟨z,h⟩, fun eq => bad (eq ▸ h)⟩
-- END_PROOF:omitted

end SharedFreedom
#print axioms SharedFreedom.segment
#print axioms SharedFreedom.bounded
#print axioms SharedFreedom.free
#print axioms SharedFreedom.omitted
