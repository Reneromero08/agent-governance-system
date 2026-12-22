/-
FRAME: readout
OFF-FRAME: power-only calibration of a terminal weight edit on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error parallax_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, make an experiment admissible by eliminating a physically realizable alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated exposure limit on random models with an exact service archive
-/
import Std
set_option autoImplicit false

namespace Parallax

-- Power is expressed in units of the first positive threshold.
def gain (m : Rat) := (3 - m)/2

theorem separation (m : Rat) (lo : 0 ≤ m) (hi : m < 1) :
    1 < gain m ∧ gain m ≤ 3/2 ∧ gain m * m ≤ (1+m)/2 ∧ (1+m)/2 < 1 := by
-- BEGIN_PROOF:separation
  have hs : 0 ≤ (1-m)*(1-m) := Rat.mul_nonneg (by grind) (by grind)
  unfold gain
  grind
-- END_PROOF:separation

theorem readable {W : Type} (power : W → W → Rat) (m : Rat)
    (lo : 0 ≤ m) (hi : m < 1)
    (self : ∀ x, power x x = gain m)
    (cross : ∀ x y, x ≠ y → power x y ≤ gain m * m) :
    ∀ x y, power x y ≤ 8 ∧ (1 ≤ power x y ↔ x = y) := by
-- BEGIN_PROOF:readable
  intro x y
  obtain ⟨h1,h2,h3,h4⟩ := separation m lo hi
  by_cases h : x = y
  · subst y
    have he := self x
    grind
  · have he := cross x y h
    grind
-- END_PROOF:readable

theorem oneRound {W A : Type} (safe : W → A → Prop) (hit : W → A → Prop)
    (probe : W → A) (legal : ∀ w v, safe w (probe v))
    (exact : ∀ w v, hit w (probe v) ↔ w = v) (x y : W)
    (same : ∀ a, (∀ w, safe w a) → (hit x a ↔ hit y a)) : x = y := by
-- BEGIN_PROOF:oneRound
  have flag := (same (probe y) (fun w => legal w y)).mpr ((exact y y).mpr rfl)
  exact (exact x y).mp flag
-- END_PROOF:oneRound

theorem collision {W A B D : Type} (safe : W → A → Prop) (read : W → A → B)
    (ok : W → D → Prop) (x y : W)
    (same : ∀ a, (∀ w, safe w a) → read x a = read y a)
    (conflict : ∀ d, ok x d → ¬ ok y d)
    {I : Type} (batch : I → A) (legal : ∀ w i, safe w (batch i))
    (choose : (I → B) → D) (win : ok x (choose (fun i => read x (batch i)))) :
    ¬ ok y (choose (fun i => read y (batch i))) := by
-- BEGIN_PROOF:collision
  have he : (fun i => read x (batch i)) = (fun i => read y (batch i)) :=
    funext (fun i => same (batch i) (fun w => legal w i))
  rw [he] at win
  exact conflict _ win
-- END_PROOF:collision

end Parallax
#print axioms Parallax.separation
#print axioms Parallax.readable
#print axioms Parallax.oneRound
#print axioms Parallax.collision
