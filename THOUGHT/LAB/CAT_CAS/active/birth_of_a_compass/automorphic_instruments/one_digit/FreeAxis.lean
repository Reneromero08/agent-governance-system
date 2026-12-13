/- Two successful endpoint fits leave the full coordinate free.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh free220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish informative wave tests from uninformative coordinates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rational certificate for linear inequalities on two weights
OFF-FRAME: estimates individual prime weights using reflection tests
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace FreeAxis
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

variable {I : Type}
def fits (a b c : I → Rat) (e x y : Rat) :=
  (-2 ≤ x ∧ x ≤ 2) ∧ ∀ i, -e < a i + b i*x + c i*y ∧ a i + b i*x + c i*y < e

theorem free (a b c : I → Rat) (e u v : Rat)
    (left : fits a b c e u (-2)) (right : fits a b c e v 2) :
    ∀ y : Rat, -2 ≤ y ∧ y ≤ 2 → ∃ x, fits a b c e x y := by
-- BEGIN_PROOF:free
  intro y hy
  let t := (y+2)/4
  have eq : t*4 = y+2 := Rat.div_mul_cancel (a := y+2) (by decide : (4 : Rat) ≠ 0)
  have ht : 0 ≤ t ∧ t ≤ 1 := by grind
  refine ⟨mix u v t, ?_, ?_⟩
  · have h := segment u v t ht
    have p := left.1
    have q := right.1
    grind
  · intro i
    have h := left.2 i
    have k := right.2 i
    have s := segment (a i + b i*u + c i*(-2)) (a i + b i*v + c i*2) t ht
    have identity : a i + b i*mix u v t + c i*y =
        mix (a i + b i*u + c i*(-2)) (a i + b i*v + c i*2) t := by
      unfold mix
      have yy : y = t*4-2 := by grind
      rw [yy]
      grind
    rw [identity]
    grind
-- END_PROOF:free

theorem price (l h d : Rat) (order : l ≤ h) :
    (∃ z : Rat, ∀ y, l ≤ y ∧ y ≤ h → -d ≤ z-y ∧ z-y ≤ d) ↔ h-l ≤ 2*d := by
-- BEGIN_PROOF:price
  constructor
  · rintro ⟨z,all⟩
    have p := all l (by grind)
    have q := all h (by grind)
    grind
  · intro small
    refine ⟨(h+l)/2, ?_⟩
    intro y hy
    grind
-- END_PROOF:price

end FreeAxis
#print axioms FreeAxis.segment
#print axioms FreeAxis.free
#print axioms FreeAxis.price
