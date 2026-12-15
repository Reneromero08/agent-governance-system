/-
FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Tests57

-- key, phase, and availability are fixed in these statements.
abbrev Tape := Nat → Bool

def flip (a : Tape) (i j : Nat) : Bool := if j = i then !(a j) else a j
def agrees (key : Nat → Nat) (paid : Nat → Prop) (a b : Tape) : Prop :=
  ∀ t, paid t → a (key t) = b (key t)
def sign (key : Nat → Nat) (phase a : Tape) (t : Nat) : Bool :=
  if phase t then !(a (key t)) else a (key t)

theorem invisible (key : Nat → Nat) (paid : Nat → Prop) (a : Tape) (u : Nat)
    (miss : ¬ ∃ t, paid t ∧ key t = key u) :
    agrees key paid a (flip a (key u)) := by
-- BEGIN_PROOF:invisible
  intro t h
  have ne : key t ≠ key u := fun eq => miss ⟨t,h,eq⟩
  simp [flip, ne]
-- END_PROOF:invisible

theorem opposite (key : Nat → Nat) (phase a : Tape) (u : Nat) :
    sign key phase a u ≠ sign key phase (flip a (key u)) u := by
-- BEGIN_PROOF:opposite
  cases h : phase u <;> cases g : a (key u) <;> simp [sign, flip, h, g]
-- END_PROOF:opposite

theorem know (key : Nat → Nat) (paid : Nat → Prop) (a phase : Tape) (u : Nat) :
    (∀ b, agrees key paid a b → sign key phase a u = sign key phase b u) ↔
      ∃ t, paid t ∧ key t = key u := by
-- BEGIN_PROOF:know
  constructor
  · intro h
    apply Classical.byContradiction
    intro miss
    exact opposite key phase a u (h _ (invisible key paid a u miss))
  · rintro ⟨t,ht,eq⟩ b hand
    have same := hand t ht
    rw [eq] at same
    simp only [sign, same]
-- END_PROOF:know

theorem lifted (width r : Nat) (phase a : Tape) (t : Nat) :
    sign (fun i => i % (width * r)) phase (fun i => a (i % width)) t =
    sign (fun i => i % width) phase a t := by
-- BEGIN_PROOF:lifted
  have h : width ∣ width * r := ⟨r, rfl⟩
  simp only [sign, Nat.mod_mod_of_dvd t h]
-- END_PROOF:lifted

#print axioms invisible
#print axioms opposite
#print axioms know
#print axioms lifted
end Tests57
