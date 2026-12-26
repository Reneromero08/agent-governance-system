/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Peak
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

theorem range_deficit (x : R) (lo : -2 ≤ x) (hi : x ≤ 2) :
    0 ≤ 2-x ∧ 2-x ≤ 4 := by
-- BEGIN_PROOF:range_deficit
  grind
-- END_PROOF:range_deficit

theorem envelope (xs : List R) (h : ∀ x ∈ xs, -2 ≤ x ∧ x ≤ 2) :
    0 ≤ (xs.map (fun x => 2-x)).sum ∧
    (xs.map (fun x => 2-x)).sum ≤ (xs.map (fun _ => (4:R))).sum := by
-- BEGIN_PROOF:envelope
  induction xs with
  | nil => simp
  | cons x rest ih =>
    obtain ⟨lo,hi⟩ := h x (by simp)
    have a := range_deficit x lo hi
    have b := ih (by intro z hz; exact h z (by simp [hz]))
    simp only [List.map_cons,List.sum_cons]
    grind
-- END_PROOF:envelope

theorem inert (xs : List R) (h : ∀ x ∈ xs, -2 ≤ x ∧ x ≤ 2) (z : 0 ∈ xs) :
    2 ≤ (xs.map (fun x => 2-x)).sum := by
-- BEGIN_PROOF:inert
  induction xs with
  | nil => simp at z
  | cons x rest ih =>
    have a := h x (by simp)
    have t : ∀ y ∈ rest, -2 ≤ y ∧ y ≤ 2 :=
      by intro y hy; exact h y (by simp [hy])
    have b := (envelope rest t).1
    simp only [List.mem_cons] at z
    simp only [List.map_cons,List.sum_cons]
    rcases z with eq | hm
    · grind
    · have c := ih t hm
      grind
-- END_PROOF:inert

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem principal (xs : List R) (h : ∀ x ∈ xs, x=2) :
    (xs.map (fun x => 2-x)).sum = 0 := by
-- BEGIN_PROOF:principal
  induction xs with
  | nil => simp
  | cons x rest ih =>
    have a := h x (by simp)
    have b := ih (by intro y hy; exact h y (by simp [hy]))
    simp only [List.map_cons,List.sum_cons]
    grind
-- END_PROOF:principal

-- A component's foreign mass and weighted score.
theorem component (w loss cap : R) (hw : 0 ≤ w)
    (lo : 2 ≤ loss) (hi : loss ≤ cap) :
    2*w ≤ w*loss ∧ w*loss ≤ cap*w := by
-- BEGIN_PROOF:component
  have a := OrderedRing.mul_le_mul_of_nonneg_left lo hw
  have b := OrderedRing.mul_le_mul_of_nonneg_left hi hw
  grind
-- END_PROOF:component

theorem accumulate (terms : List (R × R)) (cap : R)
    (h : ∀ z ∈ terms, 2*z.1 ≤ z.2 ∧ z.2 ≤ cap*z.1) :
    2*(terms.map Prod.fst).sum ≤ (terms.map Prod.snd).sum ∧
    (terms.map Prod.snd).sum ≤ cap*(terms.map Prod.fst).sum := by
-- BEGIN_PROOF:accumulate
  induction terms with
  | nil => simp; grind
  | cons z rest ih =>
    have a := h z (by simp)
    have b := ih (by intro y hy; exact h y (by simp [hy]))
    simp only [List.map_cons,List.sum_cons]
    grind
-- END_PROOF:accumulate

theorem decision (score mass cap : R) (hm : 0 ≤ mass)
    (lo : 2*mass ≤ score) (hi : score ≤ cap*mass) :
    score = 0 ↔ mass = 0 := by
-- BEGIN_PROOF:decision
  constructor
  · intro eq
    grind
  · intro eq
    subst mass
    grind
-- END_PROOF:decision

theorem errorbar (score mass shown noise cap : R)
    (lo : 2*mass ≤ score) (hi : score ≤ cap*mass)
    (l : shown-noise ≤ score) (u : score ≤ shown+noise) :
    2*mass ≤ shown+noise ∧ shown-noise ≤ cap*mass := by
-- BEGIN_PROOF:errorbar
  grind
-- END_PROOF:errorbar

-- In units of 2^(-384), the perturbation lies strictly within the
-- half-width of the fixed-point bin with 53 fractional bits.
theorem invisible (a b : Int) (ha : -2 ≤ a ∧ a ≤ 2) (hb : -2 ≤ b ∧ b ≤ 2) :
    -(2^330) < ((2^384-1)*a+b) - 2^384*a ∧
    ((2^384-1)*a+b) - 2^384*a < 2^330 := by
-- BEGIN_PROOF:invisible
  omega
-- END_PROOF:invisible

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem expand (xs : List (R × R)) :
    (xs.map (fun z => z.1*(2-z.2))).sum =
      2*(xs.map Prod.fst).sum - (xs.map (fun z => z.1*z.2)).sum := by
-- BEGIN_PROOF:expand
  induction xs with
  | nil => simp; grind
  | cons z rest ih =>
    simp only [List.map_cons,List.sum_cons]
    grind
-- END_PROOF:expand

theorem indistinguishable {I O A : Type} (x y : I → O) (read : (I → O) → A)
    (same : ∀ i, x i = y i) : read x = read y := by
-- BEGIN_PROOF:indistinguishable
  exact congrArg read (funext same)
-- END_PROOF:indistinguishable

end Peak
