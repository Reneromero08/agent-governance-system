/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify27.py --check
-/
import Std
set_option autoImplicit false
namespace E27

-- The lattice source. For a reduced form with 0 <= b <= a <= c,
-- its first value on a non-horizontal lattice vector is c.
theorem norm_floor (a b c x y : Int)
    (hb : 0 <= b) (ha : b <= a) (hc : a <= c) (hy : y*y >= 1) :
    c <= a*x*x+b*x*y+c*y*y := by
-- BEGIN_PROOF:norm_floor
  have square (z : Int) : 0 <= z*z := by
    by_cases h : 0 <= z
    · exact Int.mul_nonneg h h
    · have hn : 0 <= -z := by omega
      have hh := Int.mul_nonneg hn hn
      rw [Int.neg_mul_neg] at hh
      exact hh
  have hx : 0 <= x*x := square x
  have hxy : 0 <= (x+y)*(x+y) := square (x+y)
  have same : 2*(x*x+x*y+y*y) = (x+y)*(x+y)+x*x+y*y := by grind
  have hpos : 0 <= x*x+x*y+y*y-1 := by omega
  have hu := Int.mul_nonneg (show 0 <= a-b by omega) hx
  have hv := Int.mul_nonneg hb hpos
  have hw := Int.mul_nonneg (show 0 <= c-b by omega) (show 0 <= y*y-1 by omega)
  have total : a*x*x+b*x*y+c*y*y-c =
      (a-b)*(x*x)+b*(x*x+x*y+y*y-1)+(c-b)*(y*y-1) := by grind
  omega
-- END_PROOF:norm_floor

theorem six_split (d c h : Int) (a : 24*c = d+1) (b : 24*h = d+25) :
    h = c+1 := by
-- BEGIN_PROOF:six_split
  omega
-- END_PROOF:six_split

theorem same_sum {A : Type} [Lean.Grind.CommRing A] (x y t : A) :
    (x+t)+(y-t)=x+y := by
-- BEGIN_PROOF:same_sum
  grind
-- END_PROOF:same_sum

theorem change_contrast {A : Type} [Lean.Grind.CommRing A] (x y t : A) :
    ((x+t)-(y-t))-((x-t)-(y+t))=4*t := by
-- BEGIN_PROOF:change_contrast
  grind
-- END_PROOF:change_contrast

-- U_3(x)/2 minus U_1(x)/2 is the third cosine question.
theorem third {A : Type} [Lean.Grind.CommRing A] (x : A) :
    8*x*x*x-4*x-2*x=2*(4*x*x*x-3*x) := by
-- BEGIN_PROOF:third
  grind
-- END_PROOF:third

theorem overlap (x y t : Int) :
    (exists a, -t <= a-x /\ a-x <= t /\ -t <= a-y /\ a-y <= t) <->
    (0 <= t /\ -2*t <= x-y /\ x-y <= 2*t) := by
-- BEGIN_PROOF:overlap
  constructor
  · rintro ⟨a, h⟩
    omega
  · intro h
    refine ⟨max x y - t, ?_⟩
    omega
-- END_PROOF:overlap

end E27
