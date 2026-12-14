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
namespace LastReading
variable {W L : Type} (label : W → L)

def ambiguous (loss : W → Nat) (k : Nat) : Prop :=
  ∃ a b, loss a ≤ k ∧ loss b ≤ k ∧ label a ≠ label b

def certifies (loss : W → Nat) (k : Nat) (x : L) : Prop :=
  ∀ w, loss w ≤ k → label w = x

-- One disagreement at most per new question on the actual path.
theorem persist {before after : W → Nat} {k steps : Nat}
    (live : ambiguous label before k)
    (growth : ∀ w, after w ≤ before w + steps) :
    ambiguous label after (k+steps) := by
-- BEGIN_PROOF:persist
  obtain ⟨a,b,h,g,d⟩ := live
  exact ⟨a,b,Nat.le_trans (growth a) (Nat.add_le_add_right h steps),
    Nat.le_trans (growth b) (Nat.add_le_add_right g steps),d⟩
-- END_PROOF:persist

theorem necessary {before after : W → Nat} {k steps extra : Nat} {x : L}
    (live : ambiguous label before k)
    (growth : ∀ w, after w ≤ before w + steps)
    (claim : certifies label after (k+extra) x) :
    extra < steps := by
-- BEGIN_PROOF:necessary
  obtain ⟨a,b,h,g,d⟩ := persist label live growth
  apply Nat.lt_of_not_ge
  intro bad
  have h' : k + steps ≤ k + extra := Nat.add_le_add_left bad k
  exact d ((claim a (Nat.le_trans h h')).trans (claim b (Nat.le_trans g h')).symm)
-- END_PROOF:necessary

theorem last {before after : W → Nat} {k : Nat}
    (live : ambiguous label before k)
    (growth : ∀ w, after w ≤ before w+1) :
    ¬ ∃ x, certifies label after (k+1) x := by
-- BEGIN_PROOF:last
  rintro ⟨x,h⟩
  exact Nat.lt_irrefl 1 (necessary label live growth h)
-- END_PROOF:last

#print axioms persist
#print axioms necessary
#print axioms last
end LastReading
