/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
-/
import Std
set_option autoImplicit false
namespace Pairing

variable {R : Type}

def parity (f : R → Bool) (xs : List R) : Bool :=
  xs.foldr (fun x b => f x ^^ b) false

theorem permute (f : R → Bool) {xs ys : List R} (h : xs.Perm ys) :
    parity f xs = parity f ys := by
-- BEGIN_PROOF:permute
  unfold parity
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [List.foldr_cons, ih]
  | swap a b l => exact Bool.xor_left_comm _ _ _
  | trans _ _ p q => exact p.trans q
-- END_PROOF:permute

def paired (f : R → Bool) (xs : List R) : Prop :=
  ∃ ps : List (R × R), xs.Perm (ps.flatMap (fun p => [p.1, p.2])) ∧
    ∀ p ∈ ps, f p.1 = f p.2

theorem cancel (f : R → Bool) (xs : List R) (h : paired f xs) :
    parity f xs = false := by
-- BEGIN_PROOF:cancel
  obtain ⟨ps, hp, he⟩ := h
  rw [permute f hp]
  clear hp
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    have eq := he p (by simp)
    have tail := ih (fun q hq => he q (List.mem_cons_of_mem p hq))
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, parity,
      List.foldr_cons, eq, ← Bool.xor_assoc, Bool.xor_self, Bool.false_xor]
    exact tail
-- END_PROOF:cancel

theorem distribute (f g : R → Bool) (xs : List R) :
    parity (fun r => f r ^^ g r) xs = (parity f xs ^^ parity g xs) := by
-- BEGIN_PROOF:distribute
  unfold parity
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldr_cons]
    rw [ih]
    simp only [Bool.xor_assoc]
    rw [Bool.xor_left_comm (g x)]
-- END_PROOF:distribute

theorem obstruction (a b c d e target : R → Bool) (xs : List R)
    (ha : paired a xs) (hb : paired b xs) (hc : paired c xs)
    (hd : paired d xs) (he : paired e xs) (odd : parity target xs = true) :
    ¬ (∀ x, (a x ^^ b x ^^ c x ^^ d x ^^ e x) = target x) := by
-- BEGIN_PROOF:obstruction
  intro eq
  rw [← funext eq, distribute, distribute, distribute, distribute,
    cancel _ _ ha, cancel _ _ hb, cancel _ _ hc, cancel _ _ hd, cancel _ _ he] at odd
  contradiction
-- END_PROOF:obstruction

end Pairing

#print axioms Pairing.permute
#print axioms Pairing.cancel
#print axioms Pairing.distribute
#print axioms Pairing.obstruction
