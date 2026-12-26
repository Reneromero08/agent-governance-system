/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Shift
open Std Lean.Grind

theorem frequency (d t n m : Nat) (ht : t > 0) (cop : Nat.gcd m t = 1)
    (site : d*m = n*t) : ∃ k, d = t*k ∧ n = k*m := by
-- BEGIN_PROOF:frequency
  have a : t ∣ d*m := by rw [site]; exact Nat.dvd_mul_left _ _
  have b : t ∣ Nat.gcd (d*m) (d*t) := Nat.dvd_gcd a (Nat.dvd_mul_left _ _)
  rw [Nat.gcd_mul_left, cop, Nat.mul_one] at b
  obtain ⟨k,eq⟩ := b
  refine ⟨k,eq,?_⟩
  apply Nat.eq_of_mul_eq_mul_left ht
  rw [eq] at site
  grind
-- END_PROOF:frequency

theorem target (t n m : Nat) (ht : t>0) (site : t*m = n*t) : n=m := by
-- BEGIN_PROOF:target
  apply Nat.eq_of_mul_eq_mul_left ht
  grind
-- END_PROOF:target

theorem isolate (d t n m : Nat) (ht : t>0) (cop : Nat.gcd m t = 1)
    (site : d*m = n*t) (off : d ≠ t) (a : Nat → Int)
    (kill : ∀ k, d=t*k → k≠1 → a (k*m) = 0) : a n = 0 := by
-- BEGIN_PROOF:isolate
  obtain ⟨k,eq,h⟩ := frequency d t n m ht cop site
  rw [h]
  apply kill k eq
  intro x
  subst k
  simp [off] at eq
-- END_PROOF:isolate

theorem case227 : Nat.gcd 227 31 = 1 ∧
    13*13+13*2+8*2*2 = 227 ∧
    155*227 = 1135*31 ∧ (227-155)^113 % 227 = 226 := by
-- BEGIN_PROOF:case227
  decide
-- END_PROOF:case227

theorem product_needed (x y : Int) (a : x = -1) (b : y = -1) :
    x*y ≠ -1 := by
-- BEGIN_PROOF:product_needed
  grind
-- END_PROOF:product_needed

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

theorem row (xs : List (R × R)) (e : R)
    (h : ∀ z ∈ xs, -(e*z.1) ≤ z.2 ∧ z.2 ≤ e*z.1) :
    -(e*(xs.map Prod.fst).sum) ≤ (xs.map Prod.snd).sum ∧
    (xs.map Prod.snd).sum ≤ e*(xs.map Prod.fst).sum := by
-- BEGIN_PROOF:row
  induction xs with
  | nil => simp; grind
  | cons z rest ih =>
    have a := h z (by simp)
    have b := ih (by intro y hy; exact h y (by simp [hy]))
    simp only [List.map_cons,List.sum_cons]
    grind
-- END_PROOF:row

theorem certify (model amplified rnd actual r g e u : R)
    (spec : actual = model + amplified + rnd)
    (a : -r ≤ model ∧ model ≤ r)
    (b : -(g*e) ≤ amplified ∧ amplified ≤ g*e)
    (c : -u ≤ rnd ∧ rnd ≤ u) :
    -(r+g*e+u) ≤ actual ∧ actual ≤ r+g*e+u := by
-- BEGIN_PROOF:certify
  grind
-- END_PROOF:certify

theorem shared_answer (x y z e : R)
    (a : x-z ≤ e) (b : z-y ≤ e) : x-y ≤ 2*e := by
-- BEGIN_PROOF:shared_answer
  grind
-- END_PROOF:shared_answer

theorem fourth : (105:Nat)*2^32 < 65536^4 := by
-- BEGIN_PROOF:fourth
  decide
-- END_PROOF:fourth

end Shift
