/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Adaptive
open Std Lean.Grind

-- Every finite predeclared list can have its own pair of witnesses.
variable {X Q A : Type}

theorem fixed (o : X → Q → A) (good : X → Prop)
    (realize : ∀ qs : List Q, ∃ x y, good x ∧ ¬ good y ∧
      ∀ q ∈ qs, o x q = o y q)
    (qs : List Q) (classifier : List A → Bool) :
    ¬ ∀ x, (classifier (qs.map (o x)) = true ↔ good x) := by
-- BEGIN_PROOF:fixed
  intro h
  obtain ⟨x, y, hx, hy, e⟩ := realize qs
  have same : qs.map (o x) = qs.map (o y) := List.map_congr_left e
  have got := (h x).2 hx
  rw [same] at got
  exact hy ((h y).1 got)
-- END_PROOF:fixed

variable {R : Type} [CommRing R]

-- An exact two-coordinate split at conjugate reflection sites.
theorem packet (a b z c : R) (inv : (b-a)*c = 1) :
    2*(b-1)*z*c+2*(1-a)*z*c = 2*z ∧
    a*(2*(b-1)*z*c)+b*(2*(1-a)*z*c) = 2*z := by
-- BEGIN_PROOF:packet
  constructor <;> grind
-- END_PROOF:packet

-- Deviation from the middle value controlled by a second difference.
theorem deviation (a b z c : R) (inv : (b-a)*c = 1) :
    2*(b-1)*z*c-z = (b+a-2)*z*c ∧
    2*(1-a)*z*c-z = -(b+a-2)*z*c := by
-- BEGIN_PROOF:deviation
  constructor <;> grind
-- END_PROOF:deviation

-- The center plus a chosen signed control can be combined affinely.
theorem affine (x v y w t u : R) :
    (1-t-u)*x + t*(x+v) + u*(x-w) = y ↔ x+t*v-u*w = y := by
-- BEGIN_PROOF:affine
  grind
-- END_PROOF:affine

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem pilot (scale r w : R) (s : 0 ≤ scale)
    (a : 1 ≤ 4*r) (b : w = scale*r) : scale ≤ 4*w := by
-- BEGIN_PROOF:pilot
  have q := OrderedRing.mul_le_mul_of_nonneg_left a s
  grind
-- END_PROOF:pilot

-- U is a positive integer used in the envelope bound. Clear denominators.
theorem distortion (U e : R) (hU : 1 ≤ U) (he : 0 ≤ e)
    (limit : 64*U*e ≤ 3) :
    2*U*(1+e)^2 < (2*U+1)*(1-e)^2 := by
-- BEGIN_PROOF:distortion
  have h := OrderedRing.mul_le_mul_of_nonneg_right hU he
  have q := OrderedRing.mul_le_mul_of_nonneg_right he he
  grind
-- END_PROOF:distortion

theorem integer_gap (l u t : Int) (a : t < l) (b : u < t+1) :
    ¬ ∃ n : Int, l ≤ n ∧ n ≤ u := by
-- BEGIN_PROOF:integer_gap
  omega
-- END_PROOF:integer_gap

-- An exact decision once a candidate and a separating score are available.
theorem decide (s g mass : R) (h : 0 < g) (p : 0 ≤ mass)
    (bound : g*mass ≤ s) (zero : mass = 0 → s = 0) :
    s = 0 ↔ mass = 0 := by
-- BEGIN_PROOF:decide
  refine ⟨?_, zero⟩
  intro hs
  by_cases e : mass = 0
  · exact e
  · have hh := OrderedRing.mul_lt_mul_of_pos_right h (show 0 < mass by grind)
    grind
-- END_PROOF:decide

end Adaptive
