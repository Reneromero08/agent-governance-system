/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test which confidence summaries preserve all later observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public B4 replies and fixed probe sequences
-/
import Std
set_option autoImplicit false
namespace Futures
variable {S A O M : Type}

def outcome (step : S → A → S) (emit : S → O) (s : S) : List A → O
  | [] => emit s
  | a :: tail => outcome step emit (step s a) tail

theorem stable (step : S → A → S) (emit : S → O) (code : S → M)
    (now : ∀ s t, code s = code t → emit s = emit t)
    (next : ∀ s t a, code s = code t → code (step s a) = code (step t a))
    (s t : S) (same : code s = code t) (word : List A) :
    outcome step emit s word = outcome step emit t word := by
-- BEGIN_PROOF:stable
  induction word generalizing s t with
  | nil => exact now s t same
  | cons a tail ih => exact ih _ _ (next s t a same)
-- END_PROOF:stable

theorem separate (step : S → A → S) (emit : S → O) (code : S → M)
    (predict : M → List A → O)
    (correct : ∀ s w, predict (code s) w = outcome step emit s w)
    (s t : S) (word : List A)
    (diff : outcome step emit s word ≠ outcome step emit t word) : code s ≠ code t := by
-- BEGIN_PROOF:separate
  intro h
  apply diff
  rw [← correct s word, ← correct t word, h]
-- END_PROOF:separate

#print axioms stable
#print axioms separate
end Futures
