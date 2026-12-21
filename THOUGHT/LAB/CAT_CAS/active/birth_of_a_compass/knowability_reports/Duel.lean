/-
FRAME: readout
OFF-FRAME: opaque sequential finite controllers and competing orders
CARRIER: catalytic_tape
REPRO: python3 -B duel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, making experiments from rival explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software only, fixed-order streaming promise
-/
import Std
set_option autoImplicit false
namespace Duel

variable {X I : Type}

-- D appends a reading. Another candidate has the opposite table.
def coherent (D : X → X → X) : Prop :=
  ∀ x y z, D (D x y) z = D x (D y z)

theorem agreement (D E : X → X → X)
    (pair : ∀ x y, E x y = D y x) :
    (∀ z a b, D (E z b) a = E (D z a) b) ↔ coherent D := by
-- BEGIN_PROOF:agreement
  constructor
  · intro h x y z
    simpa only [pair] using h y z x
  · intro h z a b
    rw [pair, pair]
    exact h _ _ _
-- END_PROOF:agreement

-- Swapping the orientation of the product does not change associativity.
theorem opposite (D E : X → X → X) (pair : ∀ x y, E x y = D y x)
    (h : coherent D) : coherent E := by
-- BEGIN_PROOF:opposite
  intro x y z
  simp only [pair]
  exact (h _ _ _).symm
-- END_PROOF:opposite

-- Any later action must use the transpose of the candidate's table.
-- The candidate can therefore be postponed through an arbitrary suffix.
theorem postpone (D : X → X → X) (act : X → I → X) (sym : I → X)
    (pair : ∀ x i, act x i = D (sym i) x)
    (h : coherent D) (suffix : List I) (state a : X) :
    suffix.foldl act (D state a) = D (suffix.foldl act state) a := by
-- BEGIN_PROOF:postpone
  induction suffix generalizing state with
  | nil => rfl
  | cons i tail ih =>
    have step : act (D state a) i = D (act state i) a := by
      simp only [pair]
      exact (h _ _ _).symm
    simp only [List.foldl_cons,step]
    exact ih _
-- END_PROOF:postpone

-- The witness is an actual preparation because a singleton spans the state.
theorem physical (D E : X → X → X) (prep : I → X)
    (onto : ∀ z, ∃ i, prep i = z)
    (z a b : X) (split : D (E z b) a ≠ E (D z a) b) :
    ∃ i, ∀ answer, answer ≠ D (E (prep i) b) a ∨
      answer ≠ E (D (prep i) a) b := by
-- BEGIN_PROOF:physical
  obtain ⟨i,hi⟩ := onto z
  refine ⟨i,?_⟩
  intro answer
  rw [hi]
  by_cases h : answer = D (E z b) a
  · exact Or.inr (fun h' => split (h.symm.trans h'))
  · exact Or.inl h
-- END_PROOF:physical

-- Two worlds with a common transcript and different answers prevent
-- every decoder from being correct on both, regardless of its encoding.
theorem indistinguishable {A : Type} (read : I → A) (value : I → X)
    (u v : I) (same : read u = read v) (gap : value u ≠ value v) :
    ¬ ∃ decode : A → X, ∀ w, decode (read w) = value w := by
-- BEGIN_PROOF:indistinguishable
  rintro ⟨decode,correct⟩
  exact gap ((correct u).symm.trans ((congrArg decode same).trans (correct v)))
-- END_PROOF:indistinguishable

end Duel
#print axioms Duel.agreement
#print axioms Duel.opposite
#print axioms Duel.postpone
#print axioms Duel.physical
#print axioms Duel.indistinguishable
