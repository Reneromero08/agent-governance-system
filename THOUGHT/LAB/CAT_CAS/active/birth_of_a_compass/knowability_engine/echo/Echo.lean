/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify.py --check
-/
import Std
set_option autoImplicit false
namespace Echo
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- The two prime actions can be different. This does not assume positivity.
theorem minor (x y z t a b u v : R) :
    x*(a*b*x-b*u*y-a*v*z+u*v*t)-(a*x-u*y)*(b*x-v*z)
    = u*v*(x*t-y*z) := by
-- BEGIN_PROOF:minor
  grind
-- END_PROOF:minor

theorem impute (x y a b u v : R) :
    u*(b*x-v*y) = u*b*x - v*(a*x-(a*x-u*y)) := by
-- BEGIN_PROOF:impute
  grind
-- END_PROOF:impute

def m (xs : List (R × R)) := (xs.map (fun e => e.1)).sum
def l (xs : List (R × R)) := (xs.map (fun e => e.1 * e.2)).sum
def s (xs : List (R × R)) := (xs.map (fun e => e.1 * e.2^2)).sum
def gaps (u : R × R) (xs : List (R × R)) :=
  (xs.map (fun e => u.1*e.1*(u.2-e.2)^2)).sum

theorem expand (u : R × R) (xs : List (R × R)) :
    gaps u xs = u.1 * (u.2^2 * m xs - 2*u.2 * l xs + s xs) := by
-- BEGIN_PROOF:expand
  unfold gaps m l s
  induction xs with
  | nil => simp; grind
  | cons e es ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    grind
-- END_PROOF:expand

def spread : List (R × R) → R
  | [] => 0
  | u :: xs => gaps u xs + spread xs

theorem variance (xs : List (R × R)) : m xs * s xs - l xs ^ 2 = spread xs := by
-- BEGIN_PROOF:variance
  induction xs with
  | nil => simp [m, l, s, spread]; grind
  | cons e es ih =>
    rw [spread, ← ih, expand]
    simp only [m, l, s, List.map_cons, List.sum_cons]
    grind
-- END_PROOF:variance

-- Alternating corner attains the exact sup-norm distance when t = det / sum.
theorem corner (x y z w t : R) :
    (x-t)*(w-t)-(y+t)*(z+t) = x*w-y*z - t*(x+y+z+w) := by
-- BEGIN_PROOF:corner
  grind
-- END_PROOF:corner

-- At a fixed temperature, every additional depth with the same coefficients
-- has identical response for rivals with identical first two readings.
theorem depth (flat gain : R) (f g : Nat → R) (base : f 0 = g 0)
    (one : f 1 = g 1)
    (hf : ∀ n, f (n+2) = flat + gain*f (n+1))
    (hg : ∀ n, g (n+2) = flat + gain*g (n+1)) :
    ∀ n, f n = g n := by
-- BEGIN_PROOF:depth
  intro n
  cases n with
  | zero => exact base
  | succ k =>
    induction k with
    | zero => exact one
    | succ k ih => rw [hf k, hg k, ih]
-- END_PROOF:depth

-- Distances and errors multiplied by a common denominator.
theorem separation (realGap measured err floor : Nat)
    (close : realGap ≤ measured + err) (rev : measured ≤ realGap + err)
    (promise : realGap = 0 ∨ floor ≤ realGap) (budget : 2*err < floor) :
    (measured ≤ err ↔ realGap = 0) ∧
    (floor ≤ realGap ↔ err < measured) ∧
    (realGap = 0 → measured + err < floor) := by
-- BEGIN_PROOF:separation
  omega
-- END_PROOF:separation

end Echo
