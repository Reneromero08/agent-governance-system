/- A single failed site beyond a simultaneous pass suffices.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh interval218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace OneSite
set_option maxHeartbeats 2000000

-- a + b*x and c + d*x are one coordinate of A and T*B.
def loss (a c : Rat) := 10000000000*(a-c)*(a-c) - c*c

def test (a b c d x : Rat) := loss (a+b*x) (c+d*x)

theorem chord (a b c d x u v : Rat) :
    v*test a b c d x + u*test a b c d (x+u+v)
      - (u+v)*test a b c d (x+u) = loss b d * (u*v*(u+v)) := by
-- BEGIN_PROOF:chord
  unfold test loss
  grind
-- END_PROOF:chord

def site (a b c d e f g h x : Rat) :=
  test a b c d x + test e f g h x

-- A joint curvature test for the two coordinates of the complex loss.
theorem convex (a b c d e f g h x u v : Rat)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (lead : 0 ≤ loss b d + loss f h) :
    (u+v)*site a b c d e f g h (x+u) ≤
      v*site a b c d e f g h x + u*site a b c d e f g h (x+u+v) := by
-- BEGIN_PROOF:convex
  have r := chord a b c d x u v
  have i := chord e f g h x u v
  have k := Rat.mul_nonneg lead
    (Rat.mul_nonneg (Rat.mul_nonneg hu hv) (show 0 ≤ u+v by grind))
  unfold site
  grind
-- END_PROOF:convex

-- Both orientations. left and right are the two outer losses.
theorem exclude (left mid right u v : Rat) (hu : 0 < u) (hv : 0 < v)
    (ch : (u+v)*mid ≤ v*left + u*right) (fail : 0 ≤ mid) :
    (left < 0 → 0 ≤ right) ∧ (right < 0 → 0 ≤ left) := by
-- BEGIN_PROOF:exclude
  have k := Rat.mul_nonneg (show 0 ≤ u+v by grind) fail
  have guard : left < 0 → right < 0 → False := by
    intro l r
    have p := Rat.mul_pos hv (show 0 < -left by grind)
    have q := Rat.mul_pos hu (show 0 < -right by grind)
    grind
  grind
-- END_PROOF:exclude

end OneSite
#print axioms OneSite.chord
#print axioms OneSite.convex
#print axioms OneSite.exclude
