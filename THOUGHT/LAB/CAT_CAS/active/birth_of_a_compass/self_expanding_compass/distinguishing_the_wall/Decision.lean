/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose where a decision was lost and replay two computational controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear observation models and sensitivity checks on pinned computational examples
-/
import Std
set_option autoImplicit false

namespace Decision

variable {X A B Y : Type}

-- A decoder forces the requested answer to be constant on each fiber.
theorem constant (read : X → A) (target : X → Y) (decode : A → Y)
    (works : ∀ x, decode (read x) = target x) (x y : X) (same : read x = read y) :
    target x = target y := by
-- BEGIN_PROOF:constant
  exact (works x).symm.trans ((congrArg decode same).trans (works y))
-- END_PROOF:constant

-- A collision in the summary plus a raw decoder forces a raw distinction.
theorem discarded (raw : X → A) (reduce : A → B) (target : X → Y)
    (decode : A → Y) (works : ∀ x, decode (raw x) = target x)
    (x y : X) (same : reduce (raw x) = reduce (raw y)) (opposite : target x ≠ target y) :
    raw x ≠ raw y ∧ ¬ ∃ d : B → Y, ∀ t, d (reduce (raw t)) = target t := by
-- BEGIN_PROOF:discarded
  constructor
  · intro equal
    exact opposite (constant raw target decode works x y equal)
  · rintro ⟨d, h⟩
    exact opposite (constant (fun t => reduce (raw t)) target d h x y same)
-- END_PROOF:discarded

-- If two inputs agree on all legal measurements then every adaptive
-- query function sees identical replies at every finite depth.
def transcript (read : X → A → B) (choose : List B → A) (x : X) : Nat → List B
  | 0 => []
  | n+1 => let h := transcript read choose x n; read x (choose h) :: h

theorem inaccessible (read : X → A → B) (choose : List B → A) (x y : X)
    (same : ∀ a, read x a = read y a) (n : Nat) :
    transcript read choose x n = transcript read choose y n := by
-- BEGIN_PROOF:inaccessible
  induction n with
  | zero => rfl
  | succ n ih => simp only [transcript, ih, same]
-- END_PROOF:inaccessible

#print axioms constant
#print axioms discarded
#print axioms inaccessible
end Decision
