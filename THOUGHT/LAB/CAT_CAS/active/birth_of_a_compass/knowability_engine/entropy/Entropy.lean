/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace E20
open Std Lean.Grind

variable {T : Type}

def shared (u v : T → Prop) := ∃ t, u t ∧ v t

theorem shared_prevents_decision (u v : T → Prop) (tie : shared u v)
    (read : T → Bool) (correct : ∀ t, u t → read t = true) :
    ∃ t, v t ∧ read t = true := by
-- BEGIN_PROOF:shared_prevents_decision
  obtain ⟨t, a, b⟩ := tie
  exact ⟨t, b, correct t a⟩
-- END_PROOF:shared_prevents_decision

theorem discard {S : Type} (u v : T → Prop) (p q : S → Prop) (f : T → S)
    (hp : ∀ t, u t → p (f t)) (hq : ∀ t, v t → q (f t))
    (tie : shared u v) : shared p q := by
-- BEGIN_PROOF:discard
  obtain ⟨t, a, b⟩ := tie
  exact ⟨f t, hp t a, hq t b⟩
-- END_PROOF:discard

theorem zero_bit {S : Type} (u v : T → Prop) (p q : S → Prop) (f : T → S)
    (hp : ∀ t, u t → p (f t)) (hq : ∀ t, v t → q (f t))
    (sep : ¬shared p q) : ¬shared u v := by
-- BEGIN_PROOF:zero_bit
  exact fun tie => sep (discard u v p q f hp hq tie)
-- END_PROOF:zero_bit

variable {R : Type} [CommRing R]

def dot (a b x y : R) : R := a*x+b*y

theorem sensor (a b u v k x y : R) (first : k*u = a) (second : k*v = b) :
    k*dot u v x y = dot a b x y := by
-- BEGIN_PROOF:sensor
  unfold dot
  grind
-- END_PROOF:sensor

theorem phase (a b x y c s : R) (unit : c*c+s*s=1) :
    dot (c*a-s*b) (s*a+c*b) (c*x-s*y) (s*x+c*y) = dot a b x y := by
-- BEGIN_PROOF:phase
  unfold dot
  grind
-- END_PROOF:phase

theorem shear (a b x y k : R) :
    dot a (b-k*a) (x+k*y) y = dot a b x y := by
-- BEGIN_PROOF:shear
  unfold dot
  grind
-- END_PROOF:shear

theorem rectangle (x x' y y' : R) :
    (x-y)+(x'-y') = (x-y')+(x'-y) := by
-- BEGIN_PROOF:rectangle
  grind
-- END_PROOF:rectangle

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem convex_step (a x y t : R) (h : a ≤ x) (k : a ≤ y)
    (p : 0 ≤ t) (q : t ≤ 1) : a ≤ t*x+(1-t)*y := by
-- BEGIN_PROOF:convex_step
  have hx : 0 ≤ t*(x-a) := OrderedRing.mul_nonneg p (by grind)
  have hy : 0 ≤ (1-t)*(y-a) := OrderedRing.mul_nonneg (by grind) (by grind)
  grind
-- END_PROOF:convex_step

theorem noise (a b e u v : R) (gap : 2*e < a-b)
    (left : a-e ≤ u) (right : v ≤ b+e) : a+b < 2*u ∧ 2*v < a+b := by
-- BEGIN_PROOF:noise
  grind
-- END_PROOF:noise

end E20
