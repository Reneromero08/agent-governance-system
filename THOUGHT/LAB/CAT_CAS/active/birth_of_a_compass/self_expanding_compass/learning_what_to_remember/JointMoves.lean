/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
-/
import Std
set_option autoImplicit false
namespace JointMoves

-- Each generator has to pass a universal check for the observation
-- and for the current code of the successor. Then any list passes.
theorem moves {X C D O : Type} (code : X → C) (obs : X → O) (step : X → X)
    (move : X → D → X)
    (hide : ∀ s d, obs (move s d) = obs s)
    (future : ∀ s d, code (step (move s d)) = code (step s))
    (x : X) (ds : List D) :
    obs (ds.foldl move x) = obs x ∧
    code (step (ds.foldl move x)) = code (step x) := by
-- BEGIN_PROOF:moves
  induction ds generalizing x with
  | nil => exact ⟨rfl,rfl⟩
  | cons d rest ih =>
    have h := ih (move x d)
    exact ⟨h.1.trans (hide x d), h.2.trans (future x d)⟩
-- END_PROOF:moves

-- The witness can be a current or a future distinction.
theorem gain {X C : Type} (old : X → C) (newBit : X → Bool) (x y : X)
    (merged : old x = old y) (different : newBit x ≠ newBit y) :
    (old x, newBit x) ≠ (old y, newBit y) ∧ old x = old y := by
-- BEGIN_PROOF:gain
  exact ⟨fun h => different (congrArg Prod.snd h),merged⟩
-- END_PROOF:gain

-- Recover the value of any affine Boolean sensor from its value at
-- the origin and the individual changes. The check for other sensors
-- remains necessary.
def dot : List (Bool × Bool) → Bool
  | [] => false
  | (a,b)::t => (a && b) ^^ dot t

theorem contrast (bias : Bool) (pairs : List (Bool × Bool)) :
    dot (pairs.map (fun p => ((bias ^^ (bias ^^ p.1)),p.2))) = dot pairs := by
-- BEGIN_PROOF:contrast
  induction pairs with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨a,b⟩
    simp only [List.map_cons,dot,ih]
    cases bias <;> cases a <;> rfl
-- END_PROOF:contrast

#print axioms moves
#print axioms gain
#print axioms contrast
end JointMoves
