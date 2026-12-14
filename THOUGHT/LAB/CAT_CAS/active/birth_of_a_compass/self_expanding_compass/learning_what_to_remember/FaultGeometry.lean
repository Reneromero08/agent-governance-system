/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_fault.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, identify the information cost of a corrupted observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one erroneous answer per run, fixed anonymous device, no repeated questions
-/
import Std
set_option autoImplicit false
namespace FaultGeometry

-- A row contains membership of the two names and the received bit.
abbrev Row := Bool × Bool × Bool
def errors (f : Bool -> Bool -> Bool) : List Row -> Nat
  | [] => 0
  | (x,y,z) :: tail => (if f x y = z then 0 else 1) + errors f tail
def overlap (x y : Bool) := x || y
def inside (x y : Bool) := x && y
def left (x _ : Bool) := x
def right (_ y : Bool) := y

theorem invariant (rows : List Row) :
    errors overlap rows + errors inside rows = errors left rows + errors right rows := by
-- BEGIN_PROOF:invariant
  induction rows with
  | nil => rfl
  | cons row tail ih =>
    obtain ⟨x,y,z⟩ := row
    rw [errors,errors,errors,errors,Nat.add_add_add_comm,
        Nat.add_add_add_comm _ (errors left tail),ih]
    apply congrArg (fun a => a + (errors left tail + errors right tail))
    cases x <;> cases y <;> cases z <;> decide
-- END_PROOF:invariant

theorem collision (rows : List Row) (k : Nat)
    (op : errors overlap rows <= k) (both : errors inside rows <= k) :
    errors left rows <= k \/ errors right rows <= k := by
-- BEGIN_PROOF:collision
  have h := Nat.add_le_add op both
  rw [invariant] at h
  by_cases a : errors left rows <= k
  · exact Or.inl a
  · by_cases b : errors right rows <= k
    · exact Or.inr b
    · exact False.elim ((Nat.not_lt_of_le h)
        (Nat.add_lt_add (Nat.lt_of_not_ge a) (Nat.lt_of_not_ge b)))
-- END_PROOF:collision

#print axioms invariant
#print axioms collision
end FaultGeometry
