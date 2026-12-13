/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
-/
import Std
set_option autoImplicit false
namespace Widen

def obs (swap : Bool) (a b : Bool) : Bool × Bool :=
  if swap then (b,a) else (a,b)

theorem sealed (a : Bool) (act : Bool × Bool → Bool) :
    ¬ (act (obs false a a) = false ∧ act (obs true a a) = true) := by
-- BEGIN_PROOF:sealed
  intro h
  have x : act (a,a) = false := h.1
  have y : act (a,a) = true := h.2
  rw [x] at y
  contradiction
-- END_PROOF:sealed

theorem different (a b : Bool) (h : a ≠ b) (u v : Bool)
    (same : obs u a b = obs v a b) : u = v := by
-- BEGIN_PROOF:different
  cases a <;> cases b <;> cases u <;> cases v <;> first | rfl | contradiction
-- END_PROOF:different

theorem noInjection {State Sig : Type} (input : State → Sig) (rule : Sig → Option Bool)
    (x y : State) (eq : input x = input y) :
    rule (input x) = rule (input y) := by
-- BEGIN_PROOF:noInjection
  rw [eq]
-- END_PROOF:noInjection

theorem minimal {State X Y : Type} (a : State → X) (b : State → Y)
    (restrict : Y → X) (extend : ∀ s, a s = restrict (b s))
    (valid : (State → Bool) → Prop) (ext : ∀ f g, (∀ s, f s = g s) → valid f → valid g)
    (cannot : ¬ ∃ f : Y → Bool, valid (fun s => f (b s))) :
    ¬ ∃ g : X → Bool, valid (fun s => g (a s)) := by
-- BEGIN_PROOF:minimal
  rintro ⟨g,h⟩
  apply cannot
  refine ⟨fun y => g (restrict y), ext _ _ ?_ h⟩
  intro s
  exact congrArg g (extend s)
-- END_PROOF:minimal

theorem sieve (left right : Nat) (balance : left = right) :
    left % 3 = right % 3 := by
-- BEGIN_PROOF:sieve
  rw [balance]
-- END_PROOF:sieve

#print axioms sealed
#print axioms different
#print axioms noInjection
#print axioms minimal
#print axioms sieve
end Widen
