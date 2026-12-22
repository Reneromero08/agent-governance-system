/-
FRAME: readout
OFF-FRAME: eight calls to a top-one document index accepting signed mixtures of returned vectors
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error shelf_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, does an observed direction give the next experiment new reach?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline document search under a restricted API, no throughput or semantic relevance claim
-/
import Std
set_option autoImplicit false

namespace Shelf

-- A candidate returned by the old span beats all earlier competitors
-- strictly and all later ones weakly. Every term below is its score
-- advantage times the corresponding positive witness weight.
theorem weak (xs : List Rat) (nonneg : ∀ x ∈ xs, 0 ≤ x) : 0 ≤ xs.sum := by
-- BEGIN_PROOF:weak
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hx := nonneg x (by simp)
    have ht := ih (fun y hy => nonneg y (by simp [hy]))
    rw [List.sum_cons]
    grind
-- END_PROOF:weak

theorem exclusion (weight target earlier : Rat) (others : List Rat)
    (pos : 0 < weight) (rest : ∀ x ∈ others, 0 ≤ x)
    (mixture : weight*(target-earlier)+others.sum = 0) :
    ¬ earlier < target := by
-- BEGIN_PROOF:exclusion
  intro h
  have hw := weak others rest
  have he := Rat.mul_pos pos (show 0 < target-earlier by grind)
  grind
-- END_PROOF:exclusion

-- Removing the newest direction retains any probe whose coefficient is zero.
theorem needsDirection (base fresh coeff : Rat)
    (old : base ≤ 0) (hit : 0 < base+coeff*fresh) : coeff ≠ 0 := by
-- BEGIN_PROOF:needsDirection
  intro zero
  rw [zero] at hit
  grind
-- END_PROOF:needsDirection

end Shelf
#print axioms Shelf.weak
#print axioms Shelf.exclusion
#print axioms Shelf.needsDirection
