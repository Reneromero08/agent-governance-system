/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Gas
open Std Lean.Grind

def q (c x y : Int) := 2*x*x+x*y+c*y*y

theorem completion (c x y : Int) :
    8*q c x y = (4*x+y)^2 + (8*c-1)*y^2 := by
-- BEGIN_PROOF:completion
  unfold q
  grind
-- END_PROOF:completion

theorem square (y : Int) : 0 ≤ y^2 := by
-- BEGIN_PROOF:square
  by_cases h : 0 ≤ y
  · have u := Int.mul_nonneg h h
    grind
  · have a : 0 ≤ -y := by omega
    have u := Int.mul_nonneg a a
    grind
-- END_PROOF:square

theorem below (x y n c : Int) (lt : n < c) (p : 0 < c) :
    q c x y = n ↔ y = 0 ∧ 2*x*x = n := by
-- BEGIN_PROOF:below
  by_cases h : y = 0
  · simp [q,h]
  have z : y*y ≠ 0 := by intro eq; rcases Int.mul_eq_zero.mp eq with a|a <;> contradiction
  have s := square y
  have eq : y^2 = y*y := by grind
  have t := Int.mul_le_mul_of_nonneg_left (show 1 ≤ y^2 by omega)
    (show 0 ≤ 8*c-1 by omega)
  have u := square (4*x+y)
  have b := completion c x y
  omega
-- END_PROOF:below

theorem blind (x y n : Int) (h : n ≤ 8192) :
    q 8193 x y = n ↔ q 8206 x y = n := by
-- BEGIN_PROOF:blind
  rw [below x y n 8193 (by omega) (by decide), below x y n 8206 (by omega) (by decide)]
-- END_PROOF:blind

theorem reveal : q 8193 0 1 = 8193 ∧ (∀ x y : Int, q 8206 x y ≠ 8193) := by
-- BEGIN_PROOF:reveal
  refine ⟨by decide, ?_⟩
  intro x y eq
  obtain ⟨_,h⟩ := (below x y 8193 8206 (by decide) (by decide)).mp eq
  rw [Int.mul_assoc] at h
  omega
-- END_PROOF:reveal

theorem complement {R : Type} [CommRing R] (xs : List R) (w : R) (h : w+xs.sum = 0) :
    (xs.map (fun x => -x)).sum = w := by
-- BEGIN_PROOF:complement
  have neg : (xs.map (fun x => -x)).sum = -xs.sum := by
    clear h
    induction xs with
    | nil => simp; grind
    | cons x l ih =>
      simp only [List.map_cons, List.sum_cons]
      grind
  grind
-- END_PROOF:complement

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

theorem energy (xs : List (R × R)) (a b : R) :
    2*a*b*(xs.map (fun z => z.1*z.2)).sum ≤
    a*a*(xs.map (fun z => z.1*z.1)).sum + b*b*(xs.map (fun z => z.2*z.2)).sum := by
-- BEGIN_PROOF:energy
  induction xs with
  | nil => simp; grind
  | cons z l ih =>
    have s : 0 ≤ (a*z.1-b*z.2)*(a*z.1-b*z.2) := by
      by_cases h : 0 ≤ a*z.1-b*z.2
      · exact OrderedRing.mul_nonneg h h
      · have h' : 0 ≤ -(a*z.1-b*z.2) := by grind
        have u := OrderedRing.mul_nonneg h' h'
        grind
    simp only [List.map_cons, List.sum_cons]
    grind
-- END_PROOF:energy

theorem midpoint (x y e z : R) (h : -2*e ≤ x-y ∧ x-y ≤ 2*e) (m : 2*z=x+y) :
    (-e ≤ x-z ∧ x-z ≤ e) ∧ (-e ≤ y-z ∧ y-z ≤ e) := by
-- BEGIN_PROOF:midpoint
  grind
-- END_PROOF:midpoint

theorem detect (w v b t : R) (margin : b < t) (err : -b ≤ v-w ∧ v-w ≤ b)
    (promise : w=0 ∨ 2*t ≤ w) : t < v ↔ w ≠ 0 := by
-- BEGIN_PROOF:detect
  grind
-- END_PROOF:detect

end Gas
