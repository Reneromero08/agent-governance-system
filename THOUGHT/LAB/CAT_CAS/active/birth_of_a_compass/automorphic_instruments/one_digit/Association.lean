/- Contraction, projection, exclusion and shared continuous witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Association
open Std Lean.Grind
set_option maxHeartbeats 1500000

variable {I J X : Type}

-- A single label can have many witnesses.
def permits (f : I -> X -> Prop) (i : I) : Prop := ∃ x, f i x

theorem prune (a b : I -> Bool) (i : I) :
    (a i && b i) = true ↔ a i = true ∧ b i = true := by
-- BEGIN_PROOF:prune
  simp
-- END_PROOF:prune

theorem contract (a b : I -> X -> Prop) (i : I)
    (h : permits (fun j x => a j x ∧ b j x) i) :
    permits a i ∧ permits b i := by
-- BEGIN_PROOF:contract
  obtain ⟨x,p,q⟩ := h
  exact ⟨⟨x,p⟩,⟨x,q⟩⟩
-- END_PROOF:contract

theorem strict :
    (∃ x : Bool, x = true) ∧ (∃ x : Bool, x = false) ∧
    ¬ (∃ x : Bool, x = true ∧ x = false) := by
-- BEGIN_PROOF:strict
  exact ⟨⟨true,rfl⟩,⟨false,rfl⟩,by simp⟩
-- END_PROOF:strict

theorem survives (compat : J -> I -> X -> Prop) (i : I) (x : X)
    (valid : ∀ j, compat j i x) :
    permits (fun k u => ∀ j, compat j k u) i := by
-- BEGIN_PROOF:survives
  exact ⟨x,valid⟩
-- END_PROOF:survives

theorem decision (compat : I -> X -> Prop) (frame : I -> Bool)
    (s : Bool) (i : I) (valid : permits compat i)
    (certain : ∀ k, permits compat k -> frame k = s) : frame i = s := by
-- BEGIN_PROOF:decision
  exact certain i valid
-- END_PROOF:decision

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- For any proposed relabelling p, overlaps are exactly a common report.
theorem commonReport (l h u v : I -> R) (p : I -> I)
    (a : ∀ i, l i <= h i) (b : ∀ i, u i <= v i) :
    (∀ i, l i <= v (p i) ∧ u (p i) <= h i) ↔
    ∃ z : I -> R, ∀ i, l i <= z i ∧ z i <= h i ∧ u (p i) <= z i ∧ z i <= v (p i) := by
-- BEGIN_PROOF:commonReport
  classical
  constructor
  · intro w
    refine ⟨fun i => if l i <= u (p i) then u (p i) else l i, ?_⟩
    intro i
    have g := a i
    have k := b (p i)
    have r := w i
    dsimp
    split <;> grind
  · rintro ⟨z,hz⟩ i
    have k := hz i
    grind
-- END_PROOF:commonReport

theorem forecast (out : I -> X -> Prop) (apart : ∀ i j, i ≠ j ->
    ¬ ∃ z, out i z ∧ out j z) (i j : I) (z : X)
    (a : out i z) (b : out j z) : i = j := by
-- BEGIN_PROOF:forecast
  by_cases h : i = j
  · exact h
  · exact False.elim (apart i j h ⟨z,a,b⟩)
-- END_PROOF:forecast

-- Lower and upper lines at fixed X. There are exactly three of each.
theorem eliminate (l m n u v w : R) :
    (∃ y, l <= y ∧ m <= y ∧ n <= y ∧ y <= u ∧ y <= v ∧ y <= w) ↔
    (l <= u ∧ l <= v ∧ l <= w) ∧
    (m <= u ∧ m <= v ∧ m <= w) ∧
    (n <= u ∧ n <= v ∧ n <= w) := by
-- BEGIN_PROOF:eliminate
  constructor
  · rintro ⟨x,h⟩
    grind
  · intro h
    by_cases a : l <= m
    · by_cases b : m <= n
      · exact ⟨n,by grind⟩
      · exact ⟨m,by grind⟩
    · by_cases b : l <= n
      · exact ⟨n,by grind⟩
      · exact ⟨l,by grind⟩
-- END_PROOF:eliminate

theorem band (l h c d x : R) :
    l - c*x <= h - d*x ↔ (d-c)*x <= h-l := by
-- BEGIN_PROOF:band
  grind
-- END_PROOF:band

-- Both alternative calibrations work in isolation. The y cap is common.
theorem conflict (x y : R) (cap : y <= -3115390037)
    (a : 268072105 <= y - 864501850484*x)
    (b : -95698046002 <= y + 27463985491171*x) : False := by
-- BEGIN_PROOF:conflict
  grind
-- END_PROOF:conflict

theorem symmetric (u c : R) :
    c*u + 0 = -(c*0 + -(c*u)) ∧ c*(-u) + c*u = 0 := by
-- BEGIN_PROOF:symmetric
  grind
-- END_PROOF:symmetric

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem badSlope (a b c d x y : R) (xc : x*a+b = x*c+d)
    (yc : y*a+b = y*c+d) : (x-y)*(a-c) = 0 := by
-- BEGIN_PROOF:badSlope
  grind
-- END_PROOF:badSlope

end Association

#print axioms Association.prune
#print axioms Association.contract
#print axioms Association.strict
#print axioms Association.survives
#print axioms Association.decision
#print axioms Association.commonReport
#print axioms Association.forecast
#print axioms Association.eliminate
#print axioms Association.band
#print axioms Association.conflict
#print axioms Association.symmetric
#print axioms Association.badSlope
