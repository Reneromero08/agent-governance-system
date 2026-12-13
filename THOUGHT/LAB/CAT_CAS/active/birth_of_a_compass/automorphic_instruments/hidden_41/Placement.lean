/-
Sharp componentwise recovery in a finite box of reading errors.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Placement.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Placement

variable {I : Type}

def Fits (sites : List I) (s w m : I → Rat) (x z : Rat) : Prop :=
  ∀ i ∈ sites, -w i ≤ m i - (s i*x + z) ∧ m i - (s i*x + z) ≤ w i

def pair (s : I → Rat) (i j : I) (m : I → Rat) : Rat :=
  (m j - m i) / (s j - s i)

def Guarantees (sites : List I) (s w : I → Rat)
    (readout : (I → Rat) → Rat) (r : Rat) : Prop :=
  ∀ (m : I → Rat) (x z : Rat), Fits sites s w m x z →
    -r ≤ readout m - x ∧ readout m - x ≤ r

theorem cancel (a b c : Rat) (hp : 0 < c) (h : a*c ≤ b*c) : a ≤ b := by
-- BEGIN_PROOF:cancel
  by_cases good : a ≤ b
  · exact good
  · have bad := Rat.mul_lt_mul_of_pos_right (show b < a by grind) hp
    grind
-- END_PROOF:cancel

theorem upper (sites : List I) (s w : I → Rat) (i j : I) (r : Rat)
    (hi : i ∈ sites) (hj : j ∈ sites) (gap : s i < s j)
    (budget : w i + w j ≤ r*(s j - s i)) :
    Guarantees sites s w (pair s i j) r := by
-- BEGIN_PROOF:upper
  intro m x z fits
  obtain ⟨li, ui⟩ := fits i hi
  obtain ⟨lj, uj⟩ := fits j hj
  have pos : 0 < s j - s i := by grind
  have mult : pair s i j m * (s j - s i) = m j - m i :=
    Rat.div_mul_cancel (by grind)
  have eq : (pair s i j m - x)*(s j - s i) =
      (m j - (s j*x + z)) - (m i - (s i*x + z)) := by grind
  have neg : -r*(s j - s i) = -(r*(s j - s i)) := by grind
  constructor <;> apply cancel _ _ _ pos <;> grind
-- END_PROOF:upper

theorem highest (sites : List I) (l : I → Rat) (ne : sites ≠ []) :
    ∃ p ∈ sites, ∀ i ∈ sites, l i ≤ l p := by
-- BEGIN_PROOF:highest
  induction sites with
  | nil => contradiction
  | cons a xs ih =>
    by_cases empty : xs = []
    · subst xs
      exact ⟨a, by simp, by simp⟩
    obtain ⟨p, hp, top⟩ := ih empty
    rcases (show l a ≤ l p ∨ l p ≤ l a from Rat.le_total) with small | large
    · refine ⟨p, List.mem_cons.mpr (.inr hp), ?_⟩
      intro i hi
      rcases List.mem_cons.mp hi with eq | rest
      · exact eq.symm ▸ small
      · exact top i rest
    · refine ⟨a, by simp, ?_⟩
      intro i hi
      rcases List.mem_cons.mp hi with eq | rest
      · simp [eq]
      · exact Rat.le_trans (top i rest) large
-- END_PROOF:highest

theorem twins (sites : List I) (s w : I → Rat) (r : Rat) (ne : sites ≠ [])
    (bound : ∀ i ∈ sites, ∀ j ∈ sites, r*(s j - s i) ≤ w i + w j) :
    ∃ z, Fits sites s w (fun _ => 0) r z ∧ Fits sites s w (fun _ => 0) (-r) (-z) := by
-- BEGIN_PROOF:twins
  obtain ⟨p, hp, top⟩ := highest sites (fun i => -(s i*r) - w i) ne
  refine ⟨-(s p*r) - w p, ?_⟩
  constructor <;> intro i hi <;> have h := top i hi <;> have q := bound p hp i hi
  all_goals
    have e : r*(s i - s p) = s i*r - s p*r := by grind
    have k : s i*(-r) = -(s i*r) := by grind
    grind
-- END_PROOF:twins

theorem lower (sites : List I) (s w : I → Rat) (r : Rat) (ne : sites ≠ [])
    (bound : ∀ i ∈ sites, ∀ j ∈ sites, r*(s j - s i) ≤ w i + w j)
    (readout : (I → Rat) → Rat) (b : Rat) (ok : Guarantees sites s w readout b) :
    r ≤ b := by
-- BEGIN_PROOF:lower
  obtain ⟨z, plus, minus⟩ := twins sites s w r ne bound
  have hp := ok _ _ _ plus
  have hm := ok _ _ _ minus
  grind
-- END_PROOF:lower

theorem minimax (sites : List I) (s w : I → Rat) (i j : I) (r : Rat)
    (hi : i ∈ sites) (hj : j ∈ sites) (gap : s i < s j)
    (active : w i + w j = r*(s j - s i))
    (bound : ∀ k ∈ sites, ∀ l ∈ sites, r*(s l - s k) ≤ w k + w l) :
    Guarantees sites s w (pair s i j) r ∧
      ∀ (readout : (I → Rat) → Rat) (b : Rat), Guarantees sites s w readout b → r ≤ b := by
-- BEGIN_PROOF:minimax
  exact ⟨upper sites s w i j r hi hj gap (by grind),
         lower sites s w r (by intro h; simp [h] at hi) bound⟩
-- END_PROOF:minimax

end Placement
#print axioms Placement.upper
#print axioms Placement.twins
#print axioms Placement.lower
#print axioms Placement.minimax
