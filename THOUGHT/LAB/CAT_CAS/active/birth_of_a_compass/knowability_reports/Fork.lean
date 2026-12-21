/-
FRAME: readout
OFF-FRAME: binary controllers with a common set of context inputs
CARRIER: catalytic_tape
REPRO: python3 -B fork_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning failed implications into new experiment choices
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Fork

variable {I X : Type}

-- Parallel edges with opposite effects cannot share a context unless
-- the moving coordinate is itself fixed.
theorem conflict (ctx : I → Prop) (i : I) (x y : I → Bool)
    (law : ¬ ctx i → (∀ j, ctx j → x j = y j) → False) :
    ∃ j, ctx j ∧ (j = i ∨ x j ≠ y j) := by
-- BEGIN_PROOF:conflict
  by_cases h : ctx i
  · exact ⟨i,h,Or.inl rfl⟩
  · apply Classical.byContradiction
    intro none
    apply law h
    intro j jh
    apply Classical.byContradiction
    exact fun diff => none ⟨j,jh,Or.inr diff⟩
-- END_PROOF:conflict

def extendsMask (g plan : I → Prop) : Prop :=
  ∀ i, g i → plan i

-- Extending a surviving minimum by one member of the failed clause
-- preserves all full explanations that could satisfy the new evidence.
theorem branch (g plan hit : I → Prop) :
    (extendsMask g plan ∧ ∃ i, hit i ∧ plan i) ↔
      ∃ i, hit i ∧ extendsMask (fun j => g j ∨ j = i) plan := by
-- BEGIN_PROOF:branch
  constructor
  · rintro ⟨old,i,h,p⟩
    refine ⟨i,h,?_⟩
    intro j hj
    rcases hj with z | rfl
    · exact old j z
    · exact p
  · rintro ⟨i,h,ok⟩
    exact ⟨fun j hj => ok j (Or.inl hj),i,h,ok i (Or.inr rfl)⟩
-- END_PROOF:branch

theorem discard (small large plan : I → Prop) (sub : extendsMask small large)
    (ok : extendsMask large plan) : extendsMask small plan := by
-- BEGIN_PROOF:discard
  exact fun j h => ok j (sub j h)
-- END_PROOF:discard

-- If a legal competitor can change just x, every identifying transcript
-- on the actual target must measure it.
theorem mandatory (ok : (X → Bool) → Prop) (seen : X → Prop)
    (truth alt : X → Bool) (x : X) (valid : ok alt)
    (split : truth x ≠ alt x) (agree : ∀ y, y ≠ x → truth y = alt y)
    (identify : ∀ f, ok f → (∀ y, seen y → truth y = f y) → truth x = f x) :
    seen x := by
-- BEGIN_PROOF:mandatory
  apply Classical.byContradiction
  intro miss
  apply split
  exact identify alt valid (fun y h => agree y (fun e => miss (e ▸ h)))
-- END_PROOF:mandatory

-- In the graph construction, parents are labels supporting the rival.
-- Each previous service removes its own label. Erasing one reopens
-- the rival precisely for a parent.
theorem reopen (parent removed : I → Prop) (i : I)
    (covered : ∀ j, parent j → removed j) :
    (∃ j, parent j ∧ ¬ (removed j ∧ j ≠ i)) ↔ parent i := by
-- BEGIN_PROOF:reopen
  constructor
  · rintro ⟨j,p,alive⟩
    have eq : j = i := Classical.byContradiction (fun ne => alive ⟨covered j p,ne⟩)
    exact eq ▸ p
  · exact fun p => ⟨i,p,fun h => h.2 rfl⟩
-- END_PROOF:reopen

end Fork
#print axioms Fork.conflict
#print axioms Fork.branch
#print axioms Fork.discard
#print axioms Fork.mandatory
#print axioms Fork.reopen
