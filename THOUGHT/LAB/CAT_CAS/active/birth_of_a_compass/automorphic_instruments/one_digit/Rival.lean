/-
Independent integer perturbations of two lists of maximum-norm readings.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B stability192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Rival
variable {n : Nat}
abbrev Reading (m : Nat) := Fin m → Int

def Near (x y : Reading n) (e : Int) : Prop :=
  ∀ i, x i - y i ≤ e ∧ y i - x i ≤ e

def move (x z e : Int) := max (x-e) (min (x+e) z)

theorem step (x z e a : Int) (he : 0 ≤ e) (ha : 0 ≤ a)
    (h : x-z ≤ a+e ∧ z-x ≤ a+e) :
    (x-move x z e ≤ e ∧ move x z e-x ≤ e) ∧
    (z-move x z e ≤ a ∧ move x z e-z ≤ a) := by
-- BEGIN_PROOF:step
  unfold move
  omega
-- END_PROOF:step

/-- For a chosen positive coordinate direction, can the rival become at least
as close as the gap to the partner in that direction? Negate the inputs to
apply the same conclusion to the negative direction. -/
theorem challenge (x y z : Reading n) (j : Fin n) (e : Int) (he : 0 ≤ e) :
    (∃ u v w : Reading n, Near x u e ∧ Near y v e ∧ Near z w e ∧
      Near u w (u j - v j)) ↔
    (0 ≤ x j - y j + 2*e ∧ Near x z (x j - y j + 4*e) ∧ y j - z j ≤ 2*e) := by
-- BEGIN_PROOF:challenge
  constructor
  · rintro ⟨u,v,w,hx,hy,hz,win⟩
    have a := hx j
    have b := hy j
    have c := hz j
    have d := win j
    refine ⟨by omega, ?_, by omega⟩
    intro i
    have f := hx i
    have g := hz i
    have h := win i
    omega
  · rintro ⟨ha, close, side⟩
    let r := x j - y j + 2*e
    let u : Reading n := fun i => if i = j then x i + e else move (x i) (z i) e
    let v : Reading n := fun i => y i - e
    let w : Reading n := fun i => move (z i) (u i) e
    have uj : u j = x j + e := by simp [u]
    have gap : u j - v j = r := by unfold v r; omega
    have start : Near x u e ∧ Near z u (r+e) := by
      have both (i : Fin n) : (x i-u i ≤ e ∧ u i-x i ≤ e) ∧
          (z i-u i ≤ r+e ∧ u i-z i ≤ r+e) := by
        have t := close i
        by_cases eq : i = j
        · subst i
          rw [uj]
          unfold r
          omega
        · simp only [u, ite_eq_right eq]
          unfold r
          apply step _ _ _ _ he <;> omega
      exact ⟨fun i => (both i).1, fun i => (both i).2⟩
    have endStep (i : Fin n) := step (z i) (u i) e r he ha (start.2 i)
    refine ⟨u,v,w,start.1,?_,fun i => (endStep i).1,?_⟩
    · intro i
      unfold v
      omega
    · rw [gap]
      exact fun i => (endStep i).2
-- END_PROOF:challenge

end Rival
#print axioms Rival.challenge
