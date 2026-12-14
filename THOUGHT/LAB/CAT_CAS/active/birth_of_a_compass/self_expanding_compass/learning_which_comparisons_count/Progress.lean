/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
-/
import Std
set_option autoImplicit false
namespace Progress

def tally (n : Nat) (p : Nat → Bool) : Nat :=
  match n with
  | 0 => 0
  | k+1 => tally k p + (p k).toNat

theorem cancel (n : Nat) (a b : Nat → Bool) :
    tally n (fun j => xor (a j) (b j)) + 2*tally n (fun j => a j && b j)
      = tally n a + tally n b := by
-- BEGIN_PROOF:cancel
  induction n with
  | zero => simp [tally]
  | succ i ih =>
    simp only [tally]
    cases ha : a i <;> cases hb : b i <;> simp <;> omega
-- END_PROOF:cancel

theorem full (n : Nat) (a b : Nat → Bool) (left : tally n a = 2) (right : tally n b = 3) :
    tally n (fun j => xor (a j) (b j)) = 5 ↔ tally n (fun j => a j && b j) = 0 := by
-- BEGIN_PROOF:full
  have h := cancel n a b
  omega
-- END_PROOF:full

theorem lookup (x y t : Nat) : x = t ^^^ y ↔ x ^^^ y = t := by
-- BEGIN_PROOF:lookup
  constructor
  · intro h
    simp [h, Nat.xor_assoc]
  · intro h
    rw [← h]
    simp [Nat.xor_assoc]
-- END_PROOF:lookup

theorem image (L R valid : Nat → Prop) (t : Nat) (ok : valid t) :
    (∃ y, R y ∧ L (t ^^^ y)) ↔
      (∃ x y, L x ∧ R y ∧ valid (x ^^^ y) ∧ x ^^^ y = t) := by
-- BEGIN_PROOF:image
  constructor
  · rintro ⟨y,hy,hx⟩
    have hit := (lookup (t ^^^ y) y t).mp rfl
    exact ⟨_,y,hx,hy,hit.symm ▸ ok,hit⟩
  · rintro ⟨x,y,hx,hy,_,hit⟩
    exact ⟨y,hy,(lookup x y t).mpr hit ▸ hx⟩
-- END_PROOF:image

#print axioms cancel
#print axioms full
#print axioms lookup
#print axioms image
end Progress
