/-
FRAME: readout
OFF-FRAME: uncalibrated transient weight edits on isolated NativeEigenCore CPU instances
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error halite_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, certify necessary rounds of safe learning over all initial interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated absolute detector on fresh Gaussian inputs with a known gain ceiling
-/
import Std
set_option autoImplicit false

namespace Halite

-- All powers are in units of the first threshold.
def radius (B : Rat) : Nat → Rat
  | 0 => B
  | n+1 => radius B n / 8

def silent {W I : Type} (y : Nat → I → W → Rat) (w : W) (n : Nat) :=
  ∀ j, j < n → ∀ i, y j i w < 1

theorem below (u g a y : Rat) (small : g < u/8)
    (amp : 0 ≤ a) (safe : u*a ≤ 8) (response : y ≤ g*a) : y < 1 := by
-- BEGIN_PROOF:below
  by_cases hz : a = 0
  · subst a
    grind
  · have hp : 0 < a := by grind
    have hh := Rat.mul_lt_mul_of_pos_right small hp
    grind
-- END_PROOF:below

-- The cap hypothesis is the support bound on the surviving open ball.
-- No cardinality restriction on the set I of parallel commands.
theorem roundBound {W I : Type} (B : Rat) (g : W → Rat)
    (a : Nat → I → Rat) (y : Nat → I → W → Rat)
    (nn : ∀ j i, 0 ≤ a j i)
    (response : ∀ j i w, y j i w ≤ g w * a j i)
    (cap : ∀ j, (∀ w, g w < radius B j → silent y w j) →
        ∀ i, radius B j * a j i ≤ 8)
    (pos : ∀ n, 0 < radius B n) (n : Nat) :
    ∀ w, g w < radius B n → silent y w n := by
-- BEGIN_PROOF:roundBound
  induction n with
  | zero =>
    intro w _ j hj
    omega
  | succ n ih =>
    intro w hw j hj i
    rw [radius] at hw
    by_cases he : j = n
    · subst j
      exact below _ _ _ _ hw (nn n i) (cap n ih i) (response n i w)
    · have hp := pos n
      have hh : g w < radius B n := by grind
      exact ih w hh j (by omega) i
-- END_PROOF:roundBound

theorem incompatible (x y : Rat) (orthogonal : x + y ≤ 1)
    (hit : 24/25 ≤ x) : y < 24/25 := by
-- BEGIN_PROOF:incompatible
  grind
-- END_PROOF:incompatible

-- A finite directional net captures fraction c of the largest power.
-- If no direction reaches the lowest level, shrink the upper bound.
theorem shrink (U G best : Rat) (cover : 999*G ≤ 1000*best)
    (dark : 8*best < U) : 7992*G < 1000*U := by
-- BEGIN_PROOF:shrink
  grind
-- END_PROOF:shrink

-- A 1.01-ratio grid provides a good write when some level fires.
theorem grid (G best level achieved : Rat) (pos : 0 < G)
    (cover : 999*G ≤ 1000*best) (next : 100*best < 101*level)
    (hit : level ≤ achieved) : 24*G < 25*achieved := by
-- BEGIN_PROOF:grid
  grind
-- END_PROOF:grid

end Halite
#print axioms Halite.below
#print axioms Halite.roundBound
#print axioms Halite.incompatible
#print axioms Halite.shrink
#print axioms Halite.grid
