/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify.py --check
-/
import Std
set_option autoImplicit false
namespace Menu
open Std Lean.Grind

variable {X Q A Y : Type}

-- The next site can depend on the whole previous history.
inductive Tree (Q A Y : Type) where
  | stop : Y → Tree Q A Y
  | ask : Q → (A → Tree Q A Y) → Tree Q A Y

def path (reply : Q → A) : Tree Q A Y → List Q
  | .stop _ => []
  | .ask q cont => q :: path reply (cont (reply q))

def answer (reply : Q → A) : Tree Q A Y → Y
  | .stop y => y
  | .ask q cont => answer reply (cont (reply q))

theorem same_path (f g : Q → A) (t : Tree Q A Y)
    (h : ∀ q ∈ path f t, f q = g q) :
    path f t = path g t ∧ answer f t = answer g t := by
-- BEGIN_PROOF:same_path
  induction t with
  | stop y => simp [path,answer]
  | ask q cont ih =>
    have s := h q (by simp [path])
    have tail := ih (f q) (by intro x hx; exact h x (by simp [path,hx]))
    simp only [path,answer,← s,tail.1,tail.2, and_self]
-- END_PROOF:same_path

-- A hard common reply works against all trees, including repeated queries.
theorem common_history (ok : X → Q → A → Prop) (valid : X → Y → Prop)
    (reply : Q → A) (k : Nat)
    (witness : ∀ l : List Q, l.length < k →
      ∃ x y : X, (∀ q ∈ l, ok x q (reply q) ∧ ok y q (reply q)) ∧
        (∀ v, valid x v → ¬ valid y v))
    (t : Tree Q A Y)
    (correct : ∀ x f, (∀ q ∈ path f t, ok x q (f q)) → valid x (answer f t)) :
    k ≤ (path reply t).length := by
-- BEGIN_PROOF:common_history
  apply Classical.byContradiction
  intro h
  obtain ⟨x,y,p,bad⟩ := witness (path reply t) (by omega)
  exact bad (answer reply t) (correct x reply (by intro q hq; exact (p q hq).1))
      (correct y reply (by intro q hq; exact (p q hq).2))
-- END_PROOF:common_history

theorem subset_transfer (ok : X → Q → A → Prop) (reply : Q → A)
    (x y : X) (l m : List Q) (h : ∀ q ∈ l, q ∈ m)
    (a : ∀ q ∈ m, ok x q (reply q) ∧ ok y q (reply q)) :
    ∀ q ∈ l, ok x q (reply q) ∧ ok y q (reply q) := by
-- BEGIN_PROOF:subset_transfer
  intro q hq
  exact a q (h q hq)
-- END_PROOF:subset_transfer

theorem normalize (v : List Int) (h : v.sum=0) (d : Int) :
    (v.map (fun a => d+a)).sum = v.length*d ∧
    (v.map (fun a => d-a)).sum = v.length*d := by
-- BEGIN_PROOF:normalize
  have both : (v.map (fun a => d+a)).sum = v.length*d+v.sum ∧
      (v.map (fun a => d-a)).sum = v.length*d-v.sum := by
    clear h
    induction v with
    | nil => simp
    | cons a l ih =>
      simp only [List.map_cons,List.sum_cons,List.length_cons,Int.natCast_add,Int.natCast_one]
      grind
  rw [h] at both
  simpa using both
-- END_PROOF:normalize

theorem positive (d z : Int) (h : -d ≤ z ∧ z ≤ d) :
    0 ≤ d+z ∧ 0 ≤ d-z := by
-- BEGIN_PROOF:positive
  omega
-- END_PROOF:positive

theorem rounding (x d : Int) (m : Int)
    (l : 2*d*m ≤ 2*x+d) (u : 2*x+d < 2*d*(m+1)) :
    -d ≤ 2*(x-d*m) ∧ 2*(x-d*m) < d := by
-- BEGIN_PROOF:rounding
  grind
-- END_PROOF:rounding

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

theorem too_far (x y e z : R) (gap : 2*e ≤ x-y) (p : x-z < e) :
    ¬ z-y < e := by
-- BEGIN_PROOF:too_far
  grind
-- END_PROOF:too_far

theorem two_coordinates (a b x y : R) :
    (a*x+b*y)^2 ≤ (a^2+b^2)*(x^2+y^2) := by
-- BEGIN_PROOF:two_coordinates
  have p : 0 ≤ (a*y-b*x)*(a*y-b*x) := by
    by_cases h : 0 ≤ a*y-b*x
    · exact OrderedRing.mul_nonneg h h
    · have n : 0 ≤ -(a*y-b*x) := by grind
      have z := OrderedRing.mul_nonneg n n
      grind
  grind
-- END_PROOF:two_coordinates

end Menu
