/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace PhaseLine
open Std Lean.Grind

variable {Q A : Type}

-- Query choice may depend on all previous answers.
inductive Tree (Q A : Type) where
  | done (claim : Bool)
  | ask (q : Q) (cont : A → Tree Q A)

def answer (o : Q → A) : Tree Q A → Bool
  | .done b => b
  | .ask q k => answer o (k (o q))

def path (o : Q → A) : Tree Q A → List Q
  | .done _ => []
  | .ask q k => q :: path o (k (o q))

theorem same_path (t : Tree Q A) (f g : Q → A)
    (h : ∀ q ∈ path f t, f q = g q) :
    answer f t = answer g t := by
-- BEGIN_PROOF:same_path
  induction t with
  | done b => rfl
  | ask q k ih =>
    have eq : f q = g q := h q (by simp [path])
    rw [answer, answer, ← eq]
    exact ih (f q) (by intro r hr; exact h r (by simp [path, hr]))
-- END_PROOF:same_path

-- The adversarial function need not itself be an allowed signal.
theorem obstruction (t : Tree Q A) (mock : Q → A)
    (one many : (Q → A) → Prop)
    (realize : ∀ qs : List Q, ∃ f g, one f ∧ many g ∧
      (∀ q ∈ qs, mock q = f q) ∧ (∀ q ∈ qs, mock q = g q)) :
    ¬ ((∀ f, one f → answer f t = true) ∧
       (∀ g, many g → answer g t = false)) := by
-- BEGIN_PROOF:obstruction
  intro classify
  obtain ⟨f, g, hf, hg, u, v⟩ := realize (path mock t)
  have a := same_path t mock f u
  have b := same_path t mock g v
  rw [classify.1 f hf] at a
  rw [classify.2 g hg] at b
  exact Bool.noConfusion (a.symm.trans b)
-- END_PROOF:obstruction

variable {R : Type} [CommRing R]

-- Two phase lines span both quadratures. Coordinates are split equally.
theorem mix (a b c d x y inv : R) (h : (a*d-b*c)*inv=1) :
    a*(2*(x*d-y*c)*inv)+c*(2*(a*y-b*x)*inv)=2*x ∧
    b*(2*(x*d-y*c)*inv)+d*(2*(a*y-b*x)*inv)=2*y := by
-- BEGIN_PROOF:mix
  constructor <;> grind
-- END_PROOF:mix

theorem single (a b x y : R) :
    a*(b*x)-b*(a*x)=0 ∧ a*(b*y)-b*(a*y)=0 := by
-- BEGIN_PROOF:single
  constructor <;> grind
-- END_PROOF:single

theorem projected (a b x y : R) (unit : a^2+b^2=1) :
    a*(a*x-b*y)+b*(b*x+a*y) = x := by
-- BEGIN_PROOF:projected
  grind
-- END_PROOF:projected

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem density (u v : R) (hu : -1 ≤ u ∧ u ≤ 1) (hv : -1 ≤ v ∧ v ≤ 1) :
    0 ≤ 1+u*v := by
-- BEGIN_PROOF:density
  have i := OrderedRing.mul_nonneg (show 0 ≤ 1+u by grind) (show 0 ≤ 1+v by grind)
  have j := OrderedRing.mul_nonneg (show 0 ≤ 1-u by grind) (show 0 ≤ 1-v by grind)
  grind
-- END_PROOF:density

-- A single dual direction of the convex-box argument. E bounds the
-- evaluation error, while the ideal corner scores radius times the L1 norm.
theorem interior (x y e radius norm : R)
    (hr : e < radius) (hn : 0 < norm)
    (hy : radius*norm ≤ y) (he : y-x ≤ e*norm) : 0 < x := by
-- BEGIN_PROOF:interior
  have h := OrderedRing.mul_lt_mul_of_pos_right hr hn
  grind
-- END_PROOF:interior

theorem prime_test (e a b : R) (small : e+e < 1)
    (ha : 1-e ≤ a) (hb : b ≤ e) : b < a := by
-- BEGIN_PROOF:prime_test
  grind
-- END_PROOF:prime_test

end PhaseLine
