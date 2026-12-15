/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Refutation

abbrev World := Nat → Bool
abbrev Family := World → Prop
abbrev Reading := Nat × Option Bool

def keep (f : Family) (r : Reading) : Family :=
  fun w => f w ∧ ∀ v, r.2 = some v → w r.1 = v

def valid (truth : World) (r : Reading) :=
  ∀ v, r.2 = some v → truth r.1 = v

def survivors (f : Family) (history : List Reading) : Family :=
  history.foldl keep f

def forces (f : Family) (t : Nat) (v : Bool) :=
  ∀ w, f w → w t = v

-- Even for an adaptive sequence the proof uses just the paid observations.
theorem retained (f : Family) (history : List Reading) (w : World)
    (start : f w) (faithful : ∀ r ∈ history, valid w r) :
    survivors f history w := by
-- BEGIN_PROOF:retained
  induction history generalizing f with
  | nil => exact start
  | cons r rs ih =>
    exact ih (keep f r) ⟨start, faithful r (by simp)⟩
      (fun a ha => faithful a (by simp [ha]))
-- END_PROOF:retained

theorem release (f : Family) (history : List Reading) (truth guess : World)
    (start : f truth) (faithful : ∀ r ∈ history, valid truth r)
    (fixed : ∀ k : Fin 128, forces (survivors f history)
        (3680 + k.val) (guess (3680 + k.val))) :
    ∀ k : Fin 128, truth (3680 + k.val) = guess (3680 + k.val) := by
-- BEGIN_PROOF:release
  intro k
  exact fixed k truth (retained f history truth start faithful)
-- END_PROOF:release

-- Exactly the separating queries can eliminate a rival whatever sign returns.
theorem discriminating (f : Family) (t : Nat) :
    (∃ x y, f x ∧ f y ∧ x t ≠ y t) ↔
    (∀ v : Bool, ∃ w, f w ∧ ¬ keep f (t, some v) w) := by
-- BEGIN_PROOF:discriminating
  constructor
  · rintro ⟨x, y, hx, hy, diff⟩ v
    by_cases h : x t = v
    · exact ⟨y, hy, fun s => diff (h.trans (s.2 v rfl).symm)⟩
    · exact ⟨x, hx, fun s => h (s.2 v rfl)⟩
  · intro h
    obtain ⟨x, hx, nx⟩ := h false
    obtain ⟨y, hy, ny⟩ := h true
    refine ⟨x, y, hx, hy, ?_⟩
    intro eq
    cases e : x t with
    | false => exact nx ⟨hx, by simpa using e⟩
    | true => exact ny ⟨hy, by simpa using eq.symm.trans e⟩
-- END_PROOF:discriminating

theorem blank (f : Family) (t : Nat) (w : World) :
    keep f (t, none) w ↔ f w := by
-- BEGIN_PROOF:blank
  simp [keep]
-- END_PROOF:blank

theorem falsify (f : Family) (t : Nat) (v : Bool) (h : forces f t v)
    (w : World) : ¬ keep f (t, some (!v)) w := by
-- BEGIN_PROOF:falsify
  intro s
  have eq := (h w s.1).symm.trans (s.2 (!v) rfl)
  cases v <;> contradiction
-- END_PROOF:falsify
end Refutation
#print axioms Refutation.retained
#print axioms Refutation.release
#print axioms Refutation.discriminating
#print axioms Refutation.blank
#print axioms Refutation.falsify
