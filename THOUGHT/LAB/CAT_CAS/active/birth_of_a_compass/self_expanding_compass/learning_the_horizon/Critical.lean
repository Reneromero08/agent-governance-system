/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Critical51

variable {I O : Type}

def fits (c : I → Option Bool) (x : I → Bool) : Prop :=
  ∀ i b, c i = some b → x i = b

def fill (c : I → Option Bool) (v : Bool) (i : I) : Bool :=
  (c i).getD v

def sense (s : O → I) (p : O → Bool) (x : I → Bool) (j : O) : Bool :=
  Bool.xor (p j) (x (s j))

def determined (c : I → Option Bool) (s : O → I) (p : O → Bool) : Prop :=
  ∀ x y, fits c x → fits c y → sense s p x = sense s p y

theorem extends_cells (c : I → Option Bool) (v : Bool) : fits c (fill c v) := by
-- BEGIN_PROOF:extends_cells
  intro i b h
  simp [fill, h]
-- END_PROOF:extends_cells

theorem separated (c : I → Option Bool) (s : O → I) (p : O → Bool)
    (j : O) (h : c (s j) = none) :
    sense s p (fill c false) j ≠ sense s p (fill c true) j := by
-- BEGIN_PROOF:separated
  cases hp : p j <;> simp [sense, fill, h, hp]
-- END_PROOF:separated

theorem coverage (c : I → Option Bool) (s : O → I) (p : O → Bool) :
    determined c s p ↔ ∀ j, ∃ b, c (s j) = some b := by
-- BEGIN_PROOF:coverage
  constructor
  · intro fixed j
    cases h : c (s j) with
    | some b => exact ⟨b, rfl⟩
    | none =>
      have eq := fixed _ _ (extends_cells c false) (extends_cells c true)
      exact False.elim (separated c s p j h (congrFun eq j))
  · intro all x y hx hy
    funext j
    obtain ⟨b, hb⟩ := all j
    unfold sense
    rw [hx _ _ hb, hy _ _ hb]
-- END_PROOF:coverage

theorem two_completions (c : I → Option Bool) (s : O → I) (p : O → Bool) :
    determined c s p ↔ sense s p (fill c false) = sense s p (fill c true) := by
-- BEGIN_PROOF:two_completions
  constructor
  · intro fixed
    exact fixed _ _ (extends_cells c false) (extends_cells c true)
  · intro eq
    apply (coverage c s p).mpr
    intro j
    cases h : c (s j) with
    | some b => exact ⟨b, rfl⟩
    | none => exact False.elim (separated c s p j h (congrFun eq j))
-- END_PROOF:two_completions

end Critical51
#print axioms Critical51.extends_cells
#print axioms Critical51.separated
#print axioms Critical51.coverage
#print axioms Critical51.two_completions
