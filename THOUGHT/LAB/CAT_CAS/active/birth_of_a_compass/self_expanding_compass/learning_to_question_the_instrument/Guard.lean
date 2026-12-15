/-
FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
-/
import Std
set_option autoImplicit false
namespace Check64

def step : Nat → Bool → Nat
  | 1, false => 1
  | 1, true => 2
  | 2, false => 2
  | _, _ => 0

def errors : List Bool → Nat
  | [] => 0
  | b :: xs => (if b then 1 else 0) + errors xs

def run (s : Nat) : List Bool → Nat
  | [] => s
  | b :: xs => run (step s b) xs

theorem dead (xs : List Bool) : run 0 xs = 0 := by
-- BEGIN_PROOF:dead
  induction xs with
  | nil => rfl
  | cons b xs ih => cases b <;> exact ih
-- END_PROOF:dead

theorem spent (xs : List Bool) : run 2 xs ≠ 0 ↔ errors xs = 0 := by
-- BEGIN_PROOF:spent
  induction xs with
  | nil => decide
  | cons b xs ih =>
    cases b
    · simpa [run, step, errors] using ih
    · simp [run,step,dead,errors]
-- END_PROOF:spent

theorem valid (xs : List Bool) : run 1 xs ≠ 0 ↔ errors xs ≤ 1 := by
-- BEGIN_PROOF:valid
  induction xs with
  | nil => decide
  | cons b xs ih =>
    cases b
    · simpa [run, step, errors] using ih
    · simp only [run,step,errors,spent]
      simp
      omega
-- END_PROOF:valid

theorem appendErrors (xs ys : List Bool) :
    errors (xs ++ ys) = errors xs + errors ys := by
-- BEGIN_PROOF:appendErrors
  induction xs with
  | nil => simp [errors]
  | cons _ _ ih => simp [errors, ih, Nat.add_assoc]
-- END_PROOF:appendErrors

-- For a nominal answer w, the prefix already excludes all other
-- clean explanations. A continuation must hit each one-error rival.
theorem release {X : Type} (w : X) (prefixes suffixes : X → List Bool)
    (unique : ∀ x, errors (prefixes x) = 0 → x = w) :
    (∀ x, run 1 (prefixes x ++ suffixes x) ≠ 0 → x = w) ↔
    (∀ x, x ≠ w → errors (prefixes x) = 1 → 0 < errors (suffixes x)) := by
-- BEGIN_PROOF:release
  constructor
  · intro safe x ne one
    apply Classical.byContradiction
    intro reject
    apply ne
    apply safe
    rw [valid,appendErrors]
    omega
  · intro cover x alive
    rw [valid,appendErrors] at alive
    by_cases eq : x = w
    · exact eq
    · have a : errors (prefixes x) ≠ 0 := fun h => eq (unique x h)
      have b := cover x eq (by omega)
      omega
-- END_PROOF:release

-- If every one-substitution word has to be corrected, all words
-- belonging to different answers need disjoint decoding regions.
theorem arithmetic (k : Nat) (room : 768 * (1 + 3*k) ≤ 4^k) : 8 ≤ k := by
-- BEGIN_PROOF:arithmetic
  have small : ∀ n : Fin 8, 4^n.val < 768 * (1 + 3*n.val) := by decide
  by_cases h : k < 8
  · exact False.elim (Nat.not_lt.mpr room (small ⟨k,h⟩))
  · omega
-- END_PROOF:arithmetic

#print axioms dead
#print axioms spent
#print axioms valid
#print axioms appendErrors
#print axioms release
#print axioms arithmetic
end Check64
