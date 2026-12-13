/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
-/
import Std
set_option autoImplicit false
namespace Edit
variable {n : Nat}
abbrev Row (n : Nat) := Fin n → Bool
abbrev Move (n : Nat) := Fin n × Fin n

def shear (p : Move n) (x : Row n) : Row n :=
  fun i => if i = p.1 ∧ p.1 ≠ p.2 then x i ^^ x p.2 else x i

def combine (x y : Row n) : Row n := fun i => x i ^^ y i
def total (xs : List (Row n)) : Row n := xs.foldr combine (fun _ => false)

theorem undo (p : Move n) (x : Row n) : shear p (shear p x) = x := by
-- BEGIN_PROOF:undo
  funext i
  by_cases h : p.1 = p.2
  · simp [shear, h]
  by_cases a : i = p.1
  · subst i
    simp [shear, h, Ne.symm h]
  · simp [shear, a]
-- END_PROOF:undo

theorem additive (p : Move n) (x y : Row n) :
    shear p (combine x y) = combine (shear p x) (shear p y) := by
-- BEGIN_PROOF:additive
  funext i
  by_cases h : i = p.1 ∧ p.1 ≠ p.2
  · simp only [shear, combine, ite_eq_left h]
    cases x i <;> cases y i <;> cases x p.2 <;> cases y p.2 <;> rfl
  · simp [combine, shear, h]
-- END_PROOF:additive

theorem commute (p : Move n) (xs : List (Row n)) :
    total (xs.map (shear p)) = shear p (total xs) := by
-- BEGIN_PROOF:commute
  induction xs with
  | nil => funext i; simp [total, shear]
  | cons x xs ih =>
    change combine (shear p x) (total (xs.map (shear p))) =
      shear p (combine x (total xs))
    rw [ih, additive]
-- END_PROOF:commute

def run (ps : List (Move n)) (x : Row n) : Row n :=
  ps.foldl (fun v p => shear p v) x

theorem preserves (ps : List (Move n)) (xs : List (Row n)) :
    total (xs.map (run ps)) = (fun _ => false) ↔ total xs = (fun _ => false) := by
-- BEGIN_PROOF:preserves
  induction ps generalizing xs with
  | nil =>
    have step : run ([] : List (Move n)) = id := rfl
    rw [step, List.map_id]
  | cons p ps ih =>
    have zero : shear p (fun _ => false) = (fun _ => false) := by
      funext i
      simp [shear]
    have step : run (p :: ps) = run ps ∘ shear p := rfl
    rw [step, ← List.map_map, ih, commute]
    constructor
    · intro h
      rw [← undo p (total xs), h, zero]
    · intro h
      rw [h, zero]
-- END_PROOF:preserves
end Edit
#print axioms Edit.undo
#print axioms Edit.additive
#print axioms Edit.commute
#print axioms Edit.preserves
