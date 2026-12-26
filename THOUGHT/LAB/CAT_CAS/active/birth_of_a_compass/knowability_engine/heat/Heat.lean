/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
-/
import Std
set_option autoImplicit false
namespace Heat
open Std Lean.Grind

-- Exact calibration depends on whether the needed correction is constant
-- on each observation fiber. No linearity is needed for this criterion.
theorem factors {X Y Z : Type} [Inhabited Z] (view : X → Y) (score : X → Z) :
    (∃ repair : Y → Z, ∀ x, repair (view x) = score x) ↔
    ∀ a b, view a = view b → score a = score b := by
-- BEGIN_PROOF:factors
  classical
  constructor
  · rintro ⟨r, hr⟩ a b h
    rw [← hr a, ← hr b, h]
  · intro h
    refine ⟨fun y => if e : ∃ x, view x = y then score (Classical.choose e) else default, ?_⟩
    intro x
    have e : ∃ u, view u = view x := ⟨x,rfl⟩
    dsimp only
    rw [dite_eq_left e]
    exact h _ x (Classical.choose_spec e)
-- END_PROOF:factors

-- The actual two forms responsible for the short calibration failure.
def f (x y : Int) := 15*x*x+7*x*y+137*y*y
def g (x y : Int) := 15*x*x+13*x*y+139*y*y

theorem completion (x y : Int) :
    60*f x y=(30*x+7*y)^2+8171*y^2 ∧
    60*g x y=(30*x+13*y)^2+8171*y^2 := by
-- BEGIN_PROOF:completion
  unfold f g
  constructor <;> grind
-- END_PROOF:completion

theorem pos (y : Int) : 0 ≤ y*y := by
-- BEGIN_PROOF:pos
  by_cases h : 0 ≤ y
  · exact Int.mul_nonneg h h
  · have a : 0 ≤ -y := by omega
    have b := Int.mul_nonneg a a
    grind
-- END_PROOF:pos

theorem square_lower (y : Int) (ne : y ≠ 0) : 1 ≤ y^2 := by
-- BEGIN_PROOF:square_lower
  have p : 0 ≤ y*y := pos _
  have z : y*y ≠ 0 := by intro h; rcases Int.mul_eq_zero.mp h with a|a <;> contradiction
  have a : y^2 = y*y := by grind
  omega
-- END_PROOF:square_lower

theorem blind (x y n : Int) (small : n ≤ 136) :
    f x y = n ↔ g x y = n := by
-- BEGIN_PROOF:blind
  by_cases hy : y=0
  · simp [hy,f,g]
  have p := square_lower y hy
  obtain ⟨a,b⟩ := completion x y
  have l : 0 ≤ (30*x+7*y)^2 := by have t := pos (30*x+7*y); grind
  have r : 0 ≤ (30*x+13*y)^2 := by have a := pos (30*x+13*y); grind
  omega
-- END_PROOF:blind

theorem reveal : f 0 1 = 137 ∧ (∀ x y : Int, g x y ≠ 137) := by
-- BEGIN_PROOF:reveal
  refine ⟨by decide, ?_⟩
  intro x y eq
  have b := (completion x y).2
  have r : 0 ≤ (30*x+13*y)^2 := by have a := pos (30*x+13*y); grind
  have u : 0 ≤ (y-2)*(y-2) := pos _
  have v : 0 ≤ (y+2)*(y+2) := pos _
  have yy : y^2 ≤ 1 := by omega
  have h1 : (y-2)*(y-2) = y^2-4*y+4 := by grind
  have h2 : (y+2)*(y+2) = y^2+4*y+4 := by grind
  have yy0 : y ≠ 0 := by
    intro z
    rw [z] at eq
    have val : g x 0 = 15*(x*x) := by unfold g; grind
    omega
  have lower := square_lower y yy0
  have w : (30*x+13*y)^2 = 49 := by omega
  have q : (30*x+13*y-7)*(30*x+13*y+7)=0 := by grind
  rcases Int.mul_eq_zero.mp q with h|h <;> omega
-- END_PROOF:reveal

variable {R : Type} [CommRing R]
theorem cancelled (p r h u : R) (balance : h*u=h+1) :
    r*h*(r-u)+r^2=(h+1)*r*(r-1) ∧ p+r*h*u=p+r*(h+1) := by
-- BEGIN_PROOF:cancelled
  constructor <;> grind
-- END_PROOF:cancelled

-- A first-channel match from two strictly different source readings.
theorem first_match (x y z : R) :
    (z-y)*x+(y-x)*z=(z-x)*y := by
-- BEGIN_PROOF:first_match
  grind
-- END_PROOF:first_match

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]
theorem retained (score raw repair gap e cost : R)
    (foreign : gap ≤ score) (approx : score-raw ≤ e)
    (budget : repair ≤ cost*e) (enough : (1+cost)*e < gap) :
    0 < raw-repair := by
-- BEGIN_PROOF:retained
  grind
-- END_PROOF:retained

theorem support (xs : List (R × R)) (g : R)
    (h : ∀ z ∈ xs, g*z.1 ≤ z.2) :
    g*(xs.map Prod.fst).sum ≤ (xs.map Prod.snd).sum := by
-- BEGIN_PROOF:support
  induction xs with
  | nil => simp; grind
  | cons v vs ih =>
    have a := h v (by simp)
    have b := ih (by intro x hx; exact h x (by simp [hx]))
    simp only [List.map_cons,List.sum_cons]
    grind
-- END_PROOF:support

end Heat
