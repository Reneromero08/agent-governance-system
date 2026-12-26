/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Delay

def q (c x y : Int) : Int := x*x+x*y+c*y*y
def r (c x y : Int) : Int := x*x+(4*c-1)*y*y

theorem insert (c x y : Int) : q c (x-y) (2*y) = r c x y := by
-- BEGIN_PROOF:insert
  unfold q r
  grind
-- END_PROOF:insert

theorem oddForcesEven (c x y : Int) (hc : c % 2 = 0)
    (ho : q c x y % 2 = 1) : y % 2 = 0 := by
-- BEGIN_PROOF:oddForcesEven
  apply Classical.byContradiction
  intro h
  have he : y % 2 = 1 := by omega
  have hx : x % 2 = 0 ∨ x % 2 = 1 := by omega
  unfold q at ho
  rw [Int.add_emod, Int.add_emod (x*x) (x*y), Int.mul_emod x x, Int.mul_emod x y,
      Int.mul_emod (c*y), Int.mul_emod c, hc, he] at ho
  rcases hx with e | e <;> rw [e] at ho <;> revert ho <;> decide
-- END_PROOF:oddForcesEven

theorem lower (c x y : Int) (hc : 2 ≤ c) (hy : y ≠ 0) : c ≤ q c x y := by
-- BEGIN_PROOF:lower
  have hy2 : 0 ≤ y*y-1 := by
    have h : 0 < y*y := by
      rcases (show 0 < y ∨ y < 0 by omega) with h|h
      · exact Int.mul_pos h h
      · have e := Int.mul_pos (show 0 < -y by omega) (show 0 < -y by omega)
        simpa only [Int.neg_mul_neg] using e
    omega
  have hs : 0 ≤ (2*x+y)*(2*x+y) := by
    by_cases h : 0 ≤ 2*x+y
    · exact Int.mul_nonneg h h
    · have e := Int.mul_nonneg (show 0 ≤ -(2*x+y) by omega) (show 0 ≤ -(2*x+y) by omega)
      simpa only [Int.neg_mul_neg] using e
  have hp := Int.mul_nonneg (show 0 ≤ 4*c-1 by omega) hy2
  have eq : 4 * (q c x y - c) + 1 =
      (2*x+y)*(2*x+y) + (4*c-1)*(y*y-1) := by unfold q; grind
  omega
-- END_PROOF:lower

theorem recover (c x y : Int) (hc : 2 ≤ c) (he : c % 2 = 0)
    (hv : q c x y % 2 = 1 ∨ q c x y < c) :
    r c (x+y/2) (y/2) = q c x y ∧ (x+y/2)-y/2 = x ∧ 2*(y/2) = y := by
-- BEGIN_PROOF:recover
  have ey : y%2 = 0 := by
    rcases hv with h|h
    · exact oddForcesEven c x y he h
    · by_cases hy : y = 0
      · omega
      · exact False.elim (Int.not_lt_of_ge (lower c x y hc hy) h)
  rw [← insert, show 2*(y/2) = y by omega, show (x+y/2)-y/2 = x by omega]
  simp
-- END_PROOF:recover

theorem back (x y : Int) :
    (x-y)+(2*y)/2 = x ∧ (2*y)/2 = y := by
-- BEGIN_PROOF:back
  omega
-- END_PROOF:back

theorem missed (c : Int) :
    q c 0 1 = c ∧ ∀ x y : Int, (x-y,2*y) ≠ ((0:Int), (1:Int)) := by
-- BEGIN_PROOF:missed
  simp [q]
  intros
  omega
-- END_PROOF:missed

theorem arbitraryDelay (budget : Nat) :
    ∃ c : Int, (budget:Int) < c ∧ 2 ≤ c ∧ c % 2 = 0 ∧
    (∀ x y : Int, (q c x y % 2 = 1 ∨ q c x y ≤ (budget:Int)) →
      r c (x+y/2) (y/2) = q c x y ∧ (x+y/2)-y/2 = x ∧ 2*(y/2) = y) ∧
    q c 0 1 = c ∧ ∀ x y : Int, (x-y,2*y) ≠ ((0:Int), (1:Int)) := by
-- BEGIN_PROOF:arbitraryDelay
  let c := 2*((budget:Int)+1)
  refine ⟨c, by omega, by omega, by omega, ?_, missed c⟩
  intro x y hv
  exact recover c x y (by omega) (by omega) (by omega)
-- END_PROOF:arbitraryDelay

theorem squareResidue (x : Int) : x*x%4 = 0 ∨ x*x%4 = 1 := by
-- BEGIN_PROOF:squareResidue
  have h : x%4 = 0 ∨ x%4 = 1 ∨ x%4 = 2 ∨ x%4 = 3 := by omega
  rw [Int.mul_emod]
  rcases h with h|h|h|h <;> rw [h] <;> decide
-- END_PROOF:squareResidue

theorem noRectangle (c n : Int) (hc : 4 ≤ c) (hn : n < 4*c-1)
    (hm : n%4 = 2) (x y : Int) : r c x y ≠ n := by
-- BEGIN_PROOF:noRectangle
  intro e
  by_cases hy : y = 0
  · have h := squareResidue x
    simp [r,hy] at e
    omega
  · have a := lower (4*c-1) x y (by omega) hy
    have b := lower (4*c-1) (-x) y (by omega) hy
    have eq : q (4*c-1) x y + q (4*c-1) (-x) y = 2*r c x y := by
      unfold q r
      grind
    omega
-- END_PROOF:noRectangle

theorem noTwo (c : Int) (hc : 4 ≤ c) (x y : Int) : q c x y ≠ 2 := by
-- BEGIN_PROOF:noTwo
  intro e
  by_cases hy : y = 0
  · have h := squareResidue x
    simp [q,hy] at e
    omega
  · have h := lower c x y (by omega) hy
    omega
-- END_PROOF:noTwo

theorem mixed (c : Int) (hc : 4 ≤ c) (he : c%2 = 0) :
    ∃ m x : Int, m ≥ 3 ∧ m%2 = 1 ∧ q c x 1 = 2*m ∧
    (∀ u v : Int, r c u v ≠ 2*m) ∧
    (∀ u v : Int, r c u v ≠ 2) ∧ (∀ u v : Int, q c u v ≠ 2) := by
-- BEGIN_PROOF:mixed
  have er : ∀ u v : Int, r c u v ≠ 2 := noRectangle c 2 hc (by omega) (by decide)
  by_cases a : c%4 = 2
  · refine ⟨c/2, 0, by omega, by omega, ?_, ?_, er, noTwo c hc⟩
    · simp [q]; omega
    · exact noRectangle c _ hc (by omega) (by omega)
  · refine ⟨(c+2)/2, 1, by omega, by omega, ?_, ?_, er, noTwo c hc⟩
    · simp [q]; omega
    · exact noRectangle c _ hc (by omega) (by omega)
-- END_PROOF:mixed

end Delay
