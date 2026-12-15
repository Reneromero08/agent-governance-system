/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Relation49

variable {I A B : Type}

def equalPattern (x y : I → A) : Prop :=
  ∀ i j, x i = x j ↔ y i = y j

def turned (r : I → I) (x : I → A) : I → A := fun i => x (r i)

def score [DecidableEq A] (r : I → I) (x : I → A) (i j : I) : Int :=
  (if x i = x j then 1 else 0) - (if x (r i) = x (r j) then 1 else 0)

theorem rename [DecidableEq A] [DecidableEq B] (r : I → I) (x : I → A)
    (i j : I) (f : A → B) (inj : ∀ a b, f a = f b → a = b) :
    score r (fun k => f (x k)) i j = score r x i j := by
-- BEGIN_PROOF:rename
  have reflect : ∀ a b, f a = f b ↔ a = b :=
    fun a b => ⟨inj a b, congrArg f⟩
  simp [score, reflect]
-- END_PROOF:rename

theorem flip [DecidableEq A] (r : I → I) (twice : ∀ k, r (r k) = k)
    (x : I → A) (i j : I) :
    score r (turned r x) i j = -score r x i j := by
-- BEGIN_PROOF:flip
  simp only [turned, score, twice]
  by_cases h : x i = x j <;> by_cases g : x (r i) = x (r j) <;> simp [h,g]
-- END_PROOF:flip

theorem complete [DecidableEq A] (r : I → I) (x : I → A) :
    (∀ i j, score r x i j = 0) ↔ equalPattern x (turned r x) := by
-- BEGIN_PROOF:complete
  unfold equalPattern turned score
  constructor
  · intro h i j
    specialize h i j
    split at h <;> split at h <;> simp_all
  · intro h i j
    simp only [h i j]
    omega
-- END_PROOF:complete

theorem blind (r : I → I) (x : I → A)
    (rule : (I → A) → Int)
    (localOnly : ∀ u v, equalPattern u v → rule u = rule v)
    (odd : ∀ y, rule (turned r y) = -rule y)
    (silent : equalPattern x (turned r x)) :
    rule x = 0 := by
-- BEGIN_PROOF:blind
  have a := localOnly x (turned r x) silent
  have b := odd x
  omega
-- END_PROOF:blind

theorem necessary [DecidableEq A] (r : I → I) (x : I → A)
    (rule : (I → A) → Int)
    (localOnly : ∀ u v, equalPattern u v → rule u = rule v)
    (odd : ∀ y, rule (turned r y) = -rule y)
    (speaks : rule x ≠ 0) :
    ∃ i j, score r x i j ≠ 0 := by
-- BEGIN_PROOF:necessary
  by_cases h : ∃ i j, score r x i j ≠ 0
  · exact h
  · have hz : ∀ i j, score r x i j = 0 := by
      intro i j
      by_cases z : score r x i j = 0
      · exact z
      · exact False.elim (h ⟨i,j,z⟩)
    exact False.elim (speaks (blind r x rule localOnly odd ((complete r x).mp hz)))
-- END_PROOF:necessary

end Relation49
#print axioms Relation49.rename
#print axioms Relation49.flip
#print axioms Relation49.complete
#print axioms Relation49.blind
#print axioms Relation49.necessary
