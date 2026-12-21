/-
FRAME: readout
OFF-FRAME: sparse interventions on hidden finite controllers
CARRIER: catalytic_tape
REPRO: python3 -B peel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating order constraints from failed predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Peel

variable {X I A : Type}

-- A decoder for the zero suffix is injective once it covers the entire
-- finite register alphabet. The shared state budget supplies 'finite'.
theorem canonical (finite : ∀ f : X → X, (∀ y, ∃ x, f x = y) →
    ∀ x y, f x = f y → x = y)
    (state : A → X) (base : X → X) (after : X → X)
    (cover : ∀ z, ∃ x, base (state x) = z) (a b : A)
    (same : base (state a) = base (state b)) :
    after (state a) = after (state b) := by
-- BEGIN_PROOF:canonical
  have onto : ∀ z, ∃ x, base x = z := by
    intro z
    obtain ⟨x,h⟩ := cover z
    exact ⟨state x,h⟩
  exact congrArg after (finite base onto _ _ same)
-- END_PROOF:canonical

-- Normalize an input by the output it produces alone. For fixed siblings
-- an ancestor is a unary map. Local tests identify this map on all values.
def localLaw (e : X) (D : X → X → X) (h : X → X) : Prop :=
  ∀ u, h u = D (h e) u

theorem push (e : X) (D : X → X → X) (h : X → X)
    (gate : localLaw e D h)
    (triple : ∀ w u b, D w (D u b) = D (D w u) b)
    (u b : X) : h (D u b) = D (h u) b := by
-- BEGIN_PROOF:push
  rw [gate (D u b), gate u, triple]
-- END_PROOF:push

theorem path (e : X) (D : X → X → X) (bottom : X → X)
    (ancestors : List (X → X))
    (low : localLaw e D bottom)
    (high : ∀ h ∈ ancestors, localLaw e D h)
    (three : ancestors ≠ [] → ∀ w u b, D w (D u b) = D (D w u) b)
    (b : X) :
    ancestors.foldl (fun x h => h x) (bottom b) =
    D (ancestors.foldl (fun x h => h x) (bottom e)) b := by
-- BEGIN_PROOF:path
  rw [low b]
  generalize bottom e = u
  induction ancestors generalizing u with
  | nil => rfl
  | cons h t ih =>
    have law := three (by simp)
    simp only [List.foldl_cons]
    rw [push e D h (high h (by simp)) law u b]
    exact ih (fun k hk => high k (by simp [hk])) (fun _ => law) (h u)
-- END_PROOF:path

-- A permitted last choice remains permitted as other inputs are fixed.
def valid (ok : I → List I → Prop) : List I → Prop
  | [] => True
  | i :: t => ok i t ∧ valid ok t

theorem restrictOrder [DecidableEq I] (ok : I → List I → Prop)
    (hereditary : ∀ i s t, (∀ x, x ∈ t → x ∈ s) → ok i s → ok i t)
    (plan : List I) (admissible : valid ok plan) (a : I) :
    valid ok (plan.filter (fun x => x != a)) := by
-- BEGIN_PROOF:restrictOrder
  induction plan with
  | nil => trivial
  | cons i t ih =>
    obtain ⟨head,tail⟩ := admissible
    have rest := ih tail
    by_cases h : i = a
    · simpa [h] using rest
    · simp only [List.filter_cons, bne_iff_ne]
      split
      case isFalse hn => exact False.elim (hn h)
      exact ⟨hereditary i t _ (fun x hx => (List.mem_filter.mp hx).1) head,rest⟩
-- END_PROOF:restrictOrder

end Peel
#print axioms Peel.canonical
#print axioms Peel.push
#print axioms Peel.path
#print axioms Peel.restrictOrder
