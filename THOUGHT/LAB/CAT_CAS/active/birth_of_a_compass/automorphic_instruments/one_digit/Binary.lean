/-
Characterize when a single binary message guarantees a tolerance.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_bit194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Binary

/-- S relates each possible sensor reading to its possible target values.
The extremes are attained and too far apart to share an answer. -/
theorem binary {α : Type} (S : α → Rat → Prop) (l u e : Rat)
    (hlo : ∃ i, S i l) (hhi : ∃ i, S i u)
    (bounds : ∀ i x, S i x → l ≤ x ∧ x ≤ u) (gap : l+2*e < u) :
    (∃ f : α → Bool, ∃ g : Bool → Rat,
      ∀ i x, S i x → x-e ≤ g (f i) ∧ g (f i) ≤ x+e) ↔
    (∀ i x y, S i x → S i y → x < u-2*e → y ≤ l+2*e) := by
-- BEGIN_PROOF:binary
  classical
  obtain ⟨a, ha⟩ := hlo
  obtain ⟨b, hb⟩ := hhi
  constructor
  · rintro ⟨f, g, fit⟩ i x y hx hy small
    have left := fit a l ha
    have right := fit b u hb
    have near := fit i x hx
    have far := fit i y hy
    have sep : f a ≠ f b := by
      intro he
      rw [he] at left
      grind
    have diff : f i ≠ f b := by
      intro he
      rw [he] at near
      grind
    have same : f i = f a := by
      cases ea : f a <;> cases eb : f b <;> cases ei : f i <;> grind
    rw [same] at far
    grind
  · intro compatible
    let f := fun i => if ∃ x, S i x ∧ x < u-2*e then true else false
    refine ⟨f, fun b => if b then l+e else u-e, ?_⟩
    intro i y hy
    have range := bounds i y hy
    by_cases h : ∃ x, S i x ∧ x < u-2*e
    · simp [f,h]
      obtain ⟨x, hx, small⟩ := h
      have := compatible i x y hx hy small
      grind
    · have lower : u-2*e ≤ y := by
        apply Classical.byContradiction
        intro bad
        exact h ⟨y,hy,by grind⟩
      simp [f,h]
      grind
-- END_PROOF:binary
end Binary

#print axioms Binary.binary
