/- Control common gain, signed prices and the uniform diameter allowance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassGain
open Std Lean.Grind
variable {R : Type} [CommRing R]

variable {I : Type}

theorem offset (rows : List I) (w x : I → R) (g : R) :
    rows.foldr (fun i a => w i * (x i + g) + a) 0 =
    rows.foldr (fun i a => w i * x i + a) 0 +
    g * rows.foldr (fun i a => w i + a) 0 := by
-- BEGIN_PROOF:offset
  induction rows with
  | nil => simp only [List.foldr]; grind
  | cons i rest ih =>
    simp only [List.foldr]
    rw [ih]
    grind
-- END_PROOF:offset

theorem neutral (rows : List I) (w x : I → R) (g : R)
    (h : rows.foldr (fun i a => w i + a) 0 = 0) :
    rows.foldr (fun i a => w i * (x i + g) + a) 0 =
    rows.foldr (fun i a => w i * x i + a) 0 := by
-- BEGIN_PROOF:neutral
  rw [offset, h]
  grind
-- END_PROOF:neutral

theorem necessary (x m : R) (h : ∀ g : R, x + g*m = x) : m = 0 := by
-- BEGIN_PROOF:necessary
  have fixed := h 1
  grind
-- END_PROOF:necessary

theorem split (x y u v : R) :
    (x+u)*(y+v)-x*y=x*v+y*u+u*v := by
-- BEGIN_PROOF:split
  grind
-- END_PROOF:split

theorem pullback (target reading projected err debt : R)
    (a : reading=projected+err) (b : debt=target-projected) :
    target=reading-err+debt := by
-- BEGIN_PROOF:pullback
  grind
-- END_PROOF:pullback

theorem divided (x y : R) :
    x^3-y^3=(x-y)*(x^2+x*y+y^2) := by
-- BEGIN_PROOF:divided
  grind
-- END_PROOF:divided

theorem ninth (q z : R) (h : 9*z=q) : (10-1)*z=q := by
-- BEGIN_PROOF:ninth
  grind
-- END_PROOF:ninth

theorem fifth (z extra q : R) (h : 9*z=q) (e : 5*extra=z) :
    45*extra=q := by
-- BEGIN_PROOF:fifth
  grind
-- END_PROOF:fifth

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem price (y n d a b : R) (err : -a ≤ n) (debt : d ≤ b) :
    y-n+d ≤ y+a+b := by
-- BEGIN_PROOF:price
  grind
-- END_PROOF:price

theorem choose (r t a b c : R) (ha : r*t ≤ a) (hb : r*t ≤ b)
    (pick : c = a ∨ c = b) (nonneg : 0 ≤ r) (cover : 0 ≤ t) : 0 ≤ c := by
-- BEGIN_PROOF:choose
  have prod := OrderedRing.mul_le_mul_of_nonneg_right nonneg cover
  grind
-- END_PROOF:choose

theorem direction (r t p q cap : R) (near : r*t ≤ p) (h : p ≤ q)
    (pos : 0 < t) (budget : q ≤ cap*t) : r ≤ cap := by
-- BEGIN_PROOF:direction
  apply Classical.byContradiction
  intro failure
  have reverse : cap < r := by grind
  have strict := OrderedRing.mul_lt_mul_of_pos_right reverse pos
  grind
-- END_PROOF:direction

theorem midpoint (a b x y k : R) (h : a-b=x+y)
    (u : x ≤ k) (v : y ≤ k) : a-b ≤ 2*k := by
-- BEGIN_PROOF:midpoint
  grind
-- END_PROOF:midpoint

theorem amplification (b : R) (h : 10*b ≤ 1) : 9*b ≤ 1-b := by
-- BEGIN_PROOF:amplification
  grind
-- END_PROOF:amplification

theorem remainder (b q z t : R) (pos : 0 ≤ q) (small : 10*b ≤ 1)
    (h : (1-b)*t=q*b) (s : 9*z=q) : (1-b)*(9*t) ≤ (1-b)*(9*z) := by
-- BEGIN_PROOF:remainder
  have estimate := OrderedRing.mul_le_mul_of_nonneg_right (amplification b small) pos
  have rearrange : (1-b)*(9*t) = 9*((1-b)*t) := by grind
  have equality : 9*(q*b) = 9*b*q := by grind
  rw [rearrange, h, equality, s]
  exact estimate
-- END_PROOF:remainder

theorem transcript (x y g h t e : R) (a : t-e ≤ x+g) (b : x+g ≤ t+e)
    (c : t-e ≤ y+h) (d : y+h ≤ t+e) :
    -(2*e) ≤ x-y+(g-h) ∧ x-y+(g-h) ≤ 2*e := by
-- BEGIN_PROOF:transcript
  grind
-- END_PROOF:transcript

end CompassGain
#print axioms CompassGain.offset
#print axioms CompassGain.neutral
#print axioms CompassGain.necessary
#print axioms CompassGain.split
#print axioms CompassGain.pullback
#print axioms CompassGain.divided
#print axioms CompassGain.ninth
#print axioms CompassGain.fifth
#print axioms CompassGain.price
#print axioms CompassGain.choose
#print axioms CompassGain.direction
#print axioms CompassGain.midpoint
#print axioms CompassGain.amplification
#print axioms CompassGain.remainder
#print axioms CompassGain.transcript
