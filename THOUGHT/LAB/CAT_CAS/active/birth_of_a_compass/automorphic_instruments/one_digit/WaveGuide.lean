/- When an approximate reference decides success for an entire menu of products.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace WaveGuide

variable {I : Type}

-- g and h are maximum relative errors against the guide and the target.
def Transfer (g h : I → Rat) (e : Rat) : Prop :=
  ∀ i, (1-e)*g i-e ≤ h i ∧ h i ≤ (1+e)*g i+e

theorem pass (g h : I → Rat) (e t : Rat) (rel : Transfer g h e)
    (i : I) (small : (1+e)*g i+e < t) : h i < t := by
-- BEGIN_PROOF:pass
  have := (rel i).2
  grind
-- END_PROOF:pass

theorem reject (g h : I → Rat) (e t : Rat) (rel : Transfer g h e)
    (i : I) (best : ∀ j, g i ≤ g j) (ok : e < 1)
    (large : t ≤ (1-e)*g i-e) : ∀ j, t ≤ h j := by
-- BEGIN_PROOF:reject
  intro j
  have := Rat.mul_le_mul_of_nonneg_left (best j) (show 0 ≤ 1-e by grind)
  have b := (rel j).1
  grind
-- END_PROOF:reject

theorem regret (g h : I → Rat) (e : Rat) (rel : Transfer g h e)
    (i : I) (best : ∀ j, g i ≤ g j) (ok : 0 ≤ e ∧ e < 1) (j : I) :
    (1-e)*h i ≤ (1+e)*h j + 2*e := by
-- BEGIN_PROOF:regret
  have ep : 0 ≤ 1+e := by grind
  have em : 0 ≤ 1-e := by grind
  have grow := Rat.mul_le_mul_of_nonneg_left (best j) em
  have left := Rat.mul_le_mul_of_nonneg_left (rel i).2 em
  have mid := Rat.mul_le_mul_of_nonneg_left grow ep
  have right := Rat.mul_le_mul_of_nonneg_left (rel j).1 ep
  grind
-- END_PROOF:regret

-- A passage from a bound on squared norms to an ordinary threshold.
theorem square (a b : Rat) (pos : 0 ≤ a ∧ 0 ≤ b) : a*a < b*b ↔ a < b := by
-- BEGIN_PROOF:square
  constructor
  · intro sq
    apply Classical.byContradiction
    intro bad
    have x := Rat.mul_le_mul_of_nonneg_left (show b ≤ a by grind) pos.1
    have y := Rat.mul_le_mul_of_nonneg_right (show b ≤ a by grind) pos.2
    grind
  · intro lt
    have := Rat.mul_pos (show 0 < b-a by grind) (show 0 < b+a by grind)
    grind
-- END_PROOF:square

end WaveGuide
#print axioms WaveGuide.pass
#print axioms WaveGuide.reject
#print axioms WaveGuide.regret
#print axioms WaveGuide.square
