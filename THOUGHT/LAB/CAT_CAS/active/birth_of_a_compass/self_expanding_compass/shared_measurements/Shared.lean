/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
-/
import Std
set_option autoImplicit false
namespace Shared

-- One message bit without another observation cannot color the triangle.
theorem triangle : ∀ x y z : Bool, x = y ∨ y = z ∨ z = x := by
-- BEGIN_PROOF:triangle
  decide
-- END_PROOF:triangle

-- A missing edge permits a two-color code for all other edges.
theorem removed : ∀ a b c : Bool, ¬(a ∧ b ∧ c) →
    ∃ x y z : Bool, (a → x ≠ y) ∧ (b → y ≠ z) ∧ (c → z ≠ x) := by
-- BEGIN_PROOF:removed
  decide
-- END_PROOF:removed

-- A linear functional is constant on an affine span if it
-- vanishes on every allowed direction.
def translated (x : Nat) (xs : List Nat) := xs.foldl (fun z v => z ^^^ v) x

theorem fixed (read : Nat → Bool)
    (linear : ∀ x y, read (x ^^^ y) = (read x ^^ read y))
    (x : Nat) (xs : List Nat) (zero : ∀ y ∈ xs, read y = false) :
    read (translated x xs) = read x := by
-- BEGIN_PROOF:fixed
  induction xs generalizing x with
  | nil => rfl
  | cons h t ih =>
    change read (translated (x ^^^ h) t) = read x
    rw [ih _ (fun y hy => zero y (List.mem_cons_of_mem h hy)), linear, zero h (by simp)]
    cases read x <;> rfl
-- END_PROOF:fixed

-- Any XOR of true equations is true. This rules out a certified 0 = 1.
theorem combine (a b x y : Bool) (ha : a = x) (hb : b = y) :
    (a ^^ b) = (x ^^ y) := by
-- BEGIN_PROOF:combine
  rw [ha, hb]
-- END_PROOF:combine

theorem impossible (valid : false = true) : False := by
-- BEGIN_PROOF:impossible
  cases valid
-- END_PROOF:impossible

theorem loan : ∀ b m : Bool,
    (b ^^ (b ^^ m)) = m ∧ ((b ^^ m) ^^ m) = b ∧
      ((m ^^ b) ^^ (b ^^ m)) = false := by
-- BEGIN_PROOF:loan
  decide
-- END_PROOF:loan
#print axioms triangle
#print axioms removed
#print axioms fixed
#print axioms combine
#print axioms impossible
#print axioms loan
end Shared
