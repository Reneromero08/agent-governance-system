/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
-/
import Std
set_option autoImplicit false
namespace UnionTrap
variable {Q : Type}

inductive Tree (Q : Type) where
  | answer : Option Nat → Tree Q
  | ask : Q → Tree Q → Tree Q → Tree Q

def depth : Tree Q → Nat
  | .answer _ => 0
  | .ask _ l r => Nat.succ (max (depth l) (depth r))

def result (a : Q → Bool) : Tree Q → Option Nat
  | .answer out => out
  | .ask q l r => if a q then result a r else result a l

-- The discrepancies charged to c along the path dictated by a.
def errors (a c : Q → Bool) : Tree Q → Nat
  | .answer _ => 0
  | .ask q l r => (if a q = c q then 0 else 1) +
      (if a q then errors a c r else errors a c l)

theorem unionReply (a b c : Q → Bool)
    (law : (∀ q, c q = (a q || b q)) ∨ (∀ q, c q = (a q && b q))) :
    ∀ q, c q = a q ∨ c q = b q := by
-- BEGIN_PROOF:unionReply
  intro q
  rcases law with h | h <;> rw [h q] <;> cases a q <;> cases b q <;> decide
-- END_PROOF:unionReply

theorem budget (a c : Q → Bool) (t : Tree Q) : errors a c t ≤ depth t := by
-- BEGIN_PROOF:budget
  induction t with
  | answer _ => exact Nat.le_refl _
  | ask q l r hl hr =>
    simp only [errors, depth]
    have u := Nat.le_max_left (depth l) (depth r)
    have v := Nat.le_max_right (depth l) (depth r)
    split <;> split <;> omega
-- END_PROOF:budget

theorem mimic {a c : Q → Bool} {q : Q} {l r : Tree Q} {k : Nat}
    (same : c q = a q) (room : depth (.ask q l r) ≤ k+1) :
    errors a c (.ask q l r) ≤ k := by
-- BEGIN_PROOF:mimic
  have u := budget a c l
  have v := budget a c r
  have s := Nat.le_max_left (depth l) (depth r)
  have t := Nat.le_max_right (depth l) (depth r)
  simp only [depth] at room
  simp only [errors, same, ite_true, Nat.zero_add]
  split <;> omega
-- END_PROOF:mimic

theorem collision {a b c : Q → Bool} (share : ∀ q, c q = a q ∨ c q = b q)
    (t : Tree Q) {k : Nat} (room : depth t ≤ k+1) :
    errors a c t ≤ k ∨ errors b c t ≤ k := by
-- BEGIN_PROOF:collision
  cases t with
  | answer _ => exact Or.inl (Nat.zero_le _)
  | ask q l r =>
    rcases share q with h | h
    · exact Or.inl (mimic h room)
    · exact Or.inr (mimic h room)
-- END_PROOF:collision

-- To protect c it suffices here to demand that it never assert
-- either wrong child. It is allowed to refuse or name c itself.
theorem impossible {a b c : Q → Bool} (share : ∀ q, c q = a q ∨ c q = b q)
    (t : Tree Q) {k x y : Nat} (room : depth t ≤ k+1)
    (left : result a t = some x) (right : result b t = some y)
    (safe : ∀ r, errors r c t ≤ k → result r t ≠ some x ∧ result r t ≠ some y) :
    False := by
-- BEGIN_PROOF:impossible
  rcases collision share t room with h | h
  · exact (safe a h).1 left
  · exact (safe b h).2 right
-- END_PROOF:impossible

#print axioms unionReply
#print axioms budget
#print axioms mimic
#print axioms collision
#print axioms impossible
end UnionTrap
