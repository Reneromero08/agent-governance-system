/-
FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
-/
import Std
set_option autoImplicit false
namespace Calendar60

variable {X : Type}

-- A residue table for each of two competing clocks, plus two anchors.
-- Every edge expresses equality, either to an anchor or at a shared date.
inductive Walk (E : X → X → Prop) : X → X → Prop where
  | stay (x) : Walk E x x
  | link {x y} : E x y → Walk E x y
  | back {x y} : Walk E x y → Walk E y x
  | chain {x y z} : Walk E x y → Walk E y z → Walk E x z

def fits (E : X → X → Prop) (lo hi : X) (f : X → Bool) : Prop :=
  f lo = false ∧ f hi = true ∧ ∀ x y, E x y → f x = f y

variable {E : X → X → Prop} {lo hi u v : X}

theorem constant {f : X → Bool} (h : fits E lo hi f) (p : Walk E u v) : f u = f v := by
-- BEGIN_PROOF:constant
  induction p with
  | stay => rfl
  | link edge => exact h.2.2 _ _ edge
  | back _ ih => exact ih.symm
  | chain _ _ ih ij => exact ih.trans ij
-- END_PROOF:constant

theorem follows (P : X → Prop) (l : ¬ P lo) (h : P hi)
    (move : ∀ x y, Walk E x y → P x → P y)
    (safe : ∀ f, fits E lo hi f → f u = f v) : P u ↔ P v := by
-- BEGIN_PROOF:follows
  classical
  have good : fits E lo hi (fun x => decide (P x)) := by
    refine ⟨by simp [l], by simp [h], ?_⟩
    intro x y e
    have p := Walk.link e
    have eq : P x ↔ P y := ⟨move _ _ p, move _ _ p.back⟩
    simp only [eq]
  have eq := safe _ good
  exact ⟨fun a => of_decide_eq_true (eq ▸ decide_eq_true a),
         fun b => of_decide_eq_true (eq.symm ▸ decide_eq_true b)⟩
-- END_PROOF:follows

-- For each target u,v there is no pair of conflicting completions
-- exactly when either the two clocks are incompatible on the past
-- or their target residues belong to a single component.
theorem forecast (E : X → X → Prop) (lo hi u v : X) :
    (∀ f, fits E lo hi f → f u = f v) ↔ Walk E lo hi ∨ Walk E u v := by
-- BEGIN_PROOF:forecast
  constructor
  · intro safe
    by_cases clash : Walk E lo hi
    · exact Or.inl clash
    right
    have high := follows (E := E) (Walk E hi) (fun p => clash p.back) (.stay hi)
      (fun _ _ p q => q.chain p) safe
    have low := follows (E := E) (fun x => ¬ Walk E lo x)
      (fun p => p (.stay lo)) clash (fun _ _ p q r => q (r.chain p.back)) safe
    by_cases hu : Walk E hi u
    · exact hu.back.chain (high.mp hu)
    by_cases lu : Walk E lo u
    · have lv : Walk E lo v := Classical.byContradiction (fun a => low.mpr a lu)
      exact lu.back.chain lv
    have cut := follows (E := E) (fun x => Walk E hi x ∨ Walk E u x)
      (fun p => p.elim (fun q => clash q.back) (fun q => lu q.back))
      (Or.inl (.stay hi)) (fun _ _ p => Or.imp (fun q => q.chain p) (fun q => q.chain p)) safe
    exact (cut.mp (.inr (.stay u))).resolve_left (fun q => hu (high.mpr q))
  · rintro (p | p) f hf
    · have h := constant hf p
      rw [hf.1,hf.2.1] at h
      contradiction
    · exact constant hf p
-- END_PROOF:forecast

#print axioms constant
#print axioms follows
#print axioms forecast
end Calendar60
