/- Share one unknown across interval constraints, eliminating it exactly.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh third224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish independent error allowances from a common weight
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite rational affine constraints with attained endpoints
OFF-FRAME: estimates individual coefficients conditional on a supplied location
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace SharedProjection
set_option maxHeartbeats 1600000

-- Multiplying a negative-slope row by -1 normalizes its sign.
-- Zero slopes contribute their original condition independently of z.
def fits (r d e z : Rat) := -e < r + d*z ∧ r + d*z < e

theorem zero (r e z : Rat) : fits r 0 e z ↔ -e < r ∧ r < e := by
-- BEGIN_PROOF:zero
  unfold fits
  grind
-- END_PROOF:zero

theorem flip (r d e z : Rat) : fits (-r) (-d) e z ↔ fits r d e z := by
-- BEGIN_PROOF:flip
  unfold fits
  grind
-- END_PROOF:flip

theorem sign (d x : Rat) (hd : 0 < d) : 0 < d*x ↔ 0 < x := by
-- BEGIN_PROOF:sign
  constructor
  · intro h
    by_cases t : 0 < x
    · exact t
    · have p := Rat.mul_nonneg (show 0 ≤ d by grind) (show 0 ≤ -x by grind)
      grind
  · exact fun h => Rat.mul_pos hd h
-- END_PROOF:sign

theorem openRow (r d e l h z : Rat) (hd : 0 < d)
    (lo : r + d*l = -e) (hi : r + d*h = e) :
    fits r d e z ↔ l < z ∧ z < h := by
-- BEGIN_PROOF:openRow
  have a := sign d (z-l) hd
  have b := sign d (h-z) hd
  unfold fits
  grind
-- END_PROOF:openRow

theorem box (r d e l h : Rat) (hd : 0 < d)
    (lo : r + d*l = -e) (hi : r + d*h = e) :
    (-e-2*d < r ∧ r < e+2*d) ↔ (l < 2 ∧ -2 < h) := by
-- BEGIN_PROOF:box
  have a := sign d (2-l) hd
  have b := sign d (h+2) hd
  grind
-- END_PROOF:box

-- One ordered pair. Quantifying over both orders gives the absolute value.
theorem pair (r s d f e l h : Rat) (hd : 0 < d) (hf : 0 < f)
    (lo : r + d*l = -e) (hi : s + f*h = e) :
    d*s - f*r < (d+f)*e ↔ l < h := by
-- BEGIN_PROOF:pair
  have a := sign (d*f) (h-l) (Rat.mul_pos hd hf)
  have eq : d*f*(h-l) = (d+f)*e - (d*s - f*r) := by
    have u := congrArg (fun t : Rat => f*t) lo
    have v := congrArg (fun t : Rat => d*t) hi
    grind
  rw [eq] at a
  grind
-- END_PROOF:pair

variable {I : Type}

theorem common (r d l h : I → Rat) (e : Rat) (i j : I)
    (hd : ∀ k, 0 < d k) (lo : ∀ k, r k + d k * l k = -e)
    (hi : ∀ k, r k + d k * h k = e)
    (lower : ∀ k, l k ≤ l i) (upper : ∀ k, h j ≤ h k) :
    (∃ z, -2 ≤ z ∧ z ≤ 2 ∧ ∀ k, fits (r k) (d k) e z) ↔
    ((∀ k, -e-2*d k < r k ∧ r k < e+2*d k) ∧
      ∀ a b, d a * r b - d b * r a < (d a + d b)*e) := by
-- BEGIN_PROOF:common
  constructor
  · rintro ⟨z, left, right, ok⟩
    have hz : ∀ k, l k < z ∧ z < h k := fun k =>
      (openRow _ _ _ _ _ _ (hd k) (lo k) (hi k)).mp (ok k)
    constructor
    · intro k
      apply (box _ _ _ _ _ (hd k) (lo k) (hi k)).mpr
      have g := hz k
      grind
    · intro a b
      apply (pair _ _ _ _ _ _ _ (hd a) (hd b) (lo a) (hi b)).mpr
      have g := hz a
      have t := hz b
      grind
  · rintro ⟨one, two⟩
    have a := (box _ _ _ _ _ (hd i) (lo i) (hi i)).mp (one i)
    have b := (box _ _ _ _ _ (hd j) (lo j) (hi j)).mp (one j)
    have c := (pair _ _ _ _ _ _ _ (hd i) (hd j) (lo i) (hi j)).mp (two i j)
    let u := if l i < -2 then (-2 : Rat) else l i
    let v := if h j > 2 then (2 : Rat) else h j
    have bounds : -2 ≤ u ∧ l i ≤ u ∧ v ≤ 2 ∧ v ≤ h j ∧ u < v := by
      unfold u v
      split <;> split <;> grind
    let z := (u+v)/2
    have hz : z*2 = u+v := Rat.div_mul_cancel (a := u+v) (by decide : (2 : Rat) ≠ 0)
    refine ⟨z, by grind, by grind, ?_⟩
    intro k
    apply (openRow _ _ _ _ _ _ (hd k) (lo k) (hi k)).mpr
    have a' := lower k
    have b' := upper k
    grind
-- END_PROOF:common

end SharedProjection
#print axioms SharedProjection.zero
#print axioms SharedProjection.flip
#print axioms SharedProjection.sign
#print axioms SharedProjection.openRow
#print axioms SharedProjection.box
#print axioms SharedProjection.pair
#print axioms SharedProjection.common
