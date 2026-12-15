/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
-/
import Std
set_option autoImplicit false
namespace Separation66

def cost (x y : Nat) : Nat := if x = y then 0 else 1

def apart : List (Nat × Nat) → Nat
  | [] => 0
  | (x,y)::xs => cost x y + apart xs

def common : List (Nat × Nat) → Nat → Nat → Prop
  | [], _, _ => True
  | (x,y)::xs, a, b =>
    ∃ z, cost x z ≤ a ∧ cost y z ≤ b ∧ common xs (a-cost x z) (b-cost y z)

theorem triangle (x y z : Nat) : cost x y ≤ cost x z + cost y z := by
-- BEGIN_PROOF:triangle
  unfold cost
  split <;> split <;> split <;> omega
-- END_PROOF:triangle

theorem overlap (xs : List (Nat × Nat)) (a b : Nat) :
    common xs a b ↔ apart xs ≤ a+b := by
-- BEGIN_PROOF:overlap
  induction xs generalizing a b with
  | nil => simp [common,apart]
  | cons p xs ih =>
    obtain ⟨x,y⟩ := p
    simp only [common,apart,ih]
    constructor
    · rintro ⟨z,hx,hy,ht⟩
      have h := triangle x y z
      omega
    · intro h
      by_cases eq : x = y
      · subst y
        exact ⟨x, by simp [cost], by simp [cost], by simpa [cost] using h⟩
      · have rev := Ne.symm eq
        simp [cost,eq] at h
        by_cases ha : 0 < a
        · refine ⟨y, ?_, ?_, ?_⟩ <;> simp [cost,eq] <;> omega
        · refine ⟨x, ?_, ?_, ?_⟩ <;> simp [cost,rev] <;> omega
-- END_PROOF:overlap

theorem learned (xs : List (Nat × Nat)) (x y : Nat)
    (left : 1 ≤ x ∧ x ≤ 2) (right : 1 ≤ y ∧ y ≤ 2) :
    ¬ common xs (2-x) (2-y) ↔ 5-(x+y) ≤ apart xs := by
-- BEGIN_PROOF:learned
  rw [overlap]
  omega
-- END_PROOF:learned

theorem threeBlocks (u v w : Nat) (few : u+v+w < 3) :
    u = 0 ∨ v = 0 ∨ w = 0 := by
-- BEGIN_PROOF:threeBlocks
  omega
-- END_PROOF:threeBlocks

theorem normalize (x y p q s : Nat)
    (a : (x + 4 - y) % 4 = s) (b : (p + 4 - q) % 4 = s)
    (hx : x < 4) (hy : y < 4) (hp : p < 4) (hq : q < 4) :
    (x+4-p)%4 = (y+4-q)%4 := by
-- BEGIN_PROOF:normalize
  omega
-- END_PROOF:normalize

theorem editFloor (d new edits : Nat) (locality : new ≤ d+edits)
    (enough : 3 ≤ new) : 3-d ≤ edits := by
-- BEGIN_PROOF:editFloor
  omega
-- END_PROOF:editFloor

-- Both explanations face the very same question, chosen from the
-- shared previous answers. A later question may depend on the answer.
inductive Policy where
  | stop : Policy
  | ask (x y : Nat) (next : Nat → Policy) : Policy

def scarce : Policy → Nat → Prop
  | .stop, _ => True
  | .ask x y next, k =>
    cost x y ≤ k ∧ ∀ z, scarce (next z) (k-cost x y)

def joint : Policy → Nat → Nat → Prop
  | .stop, _, _ => True
  | .ask x y next, a, b =>
    ∃ z, cost x z ≤ a ∧ cost y z ≤ b ∧ joint (next z) (a-cost x z) (b-cost y z)

theorem adaptive (p : Policy) (a b : Nat) (h : scarce p (a+b)) :
    joint p a b := by
-- BEGIN_PROOF:adaptive
  induction p generalizing a b with
  | stop => trivial
  | ask x y next ih =>
    simp only [scarce] at h
    simp only [joint]
    by_cases eq : x = y
    · subst y
      refine ⟨x, by simp [cost], by simp [cost], ih x _ _ ?_⟩
      simpa [cost] using h.2 x
    · have rev := Ne.symm eq
      have one : 1 ≤ a+b := by simpa [cost,eq] using h.1
      by_cases ha : 0 < a
      · refine ⟨y, by simp [cost,eq]; omega, by simp [cost], ih y _ _ ?_⟩
        rw [show a-cost x y + (b-cost y y) = a+b-cost x y by simp [cost,eq]; omega]
        exact h.2 y
      · refine ⟨x, by simp [cost], by simp [cost,rev]; omega, ih x _ _ ?_⟩
        rw [show a-cost x x + (b-cost y x) = a+b-cost x y by simp [cost,eq,rev]; omega]
        exact h.2 x
-- END_PROOF:adaptive

#print axioms adaptive
#print axioms triangle
#print axioms overlap
#print axioms learned
#print axioms threeBlocks
#print axioms normalize
#print axioms editFloor
end Separation66
