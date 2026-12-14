/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_codes.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certify the joint cost of choosing a probe and recovering a vote
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 histories with shared tables and fixed-length one-way memory
-/
import Std
set_option autoImplicit false
namespace Joint

variable {F R : Type}

def collision (s : F → Prop) (read : F → R) (vote : F → Bool) : Prop :=
  ∃ a b, s a ∧ s b ∧ read a = read b ∧ vote a ≠ vote b

def works (s : F → Prop) (read : F → R) (vote : F → Bool) (decode : R → Bool) : Prop :=
  ∀ a, s a → decode (read a) = vote a

-- The message and menu have been fixed. Thus the same decoder is
-- applied to the selected reply on both possible first histories.
theorem separate (s t : F → Prop) (read : F → R) (vote : F → Bool)
    (bad : collision (fun x => s x ∨ t x) read vote) (decode : R → Bool) :
    ¬ (works s read vote decode ∧ works t read vote decode) := by
-- BEGIN_PROOF:separate
  intro both
  have ok : works (fun x => s x ∨ t x) read vote decode := by
    intro a h
    exact Or.elim h (both.1 a) (both.2 a)
  obtain ⟨a,b,ha,hb,same,diff⟩ := bad
  exact diff ((ok a ha).symm.trans ((congrArg decode same).trans (ok b hb)))
-- END_PROOF:separate

theorem menu (s t : F → Prop) (p q : F → R) (vote : F → Bool)
    (badP : collision (fun x => s x ∨ t x) p vote)
    (badQ : collision (fun x => s x ∨ t x) q vote)
    (which : Bool) (decode : R → Bool) :
    ¬ (works s (if which then p else q) vote decode ∧
       works t (if which then p else q) vote decode) := by
-- BEGIN_PROOF:menu
  cases which
  · exact separate s t q vote badQ decode
  · exact separate s t p vote badP decode
-- END_PROOF:menu

theorem padding (s : F → Prop) (p : F → R) (v : F → Bool)
    (bad : collision s p v) (k : R) : collision s (fun _ => k) v := by
-- BEGIN_PROOF:padding
  obtain ⟨a,b,ha,hb,_,diff⟩ := bad
  exact ⟨a,b,ha,hb,rfl,diff⟩
-- END_PROOF:padding

theorem widthFull (m : Nat) (lo : 1570 ≤ m) (hi : m ≤ 1993) :
    2^10 < m ∧ m ≤ 2^11 := by
-- BEGIN_PROOF:widthFull
  exact ⟨Nat.lt_of_lt_of_le (by decide : 2^10 < 1570) lo,
         Nat.le_trans hi (by decide : 1993 ≤ 2^11)⟩
-- END_PROOF:widthFull

theorem widthHalf (m : Nat) (lo : 700 ≤ m) (hi : m ≤ 991) :
    2^9 < m ∧ m ≤ 2^10 := by
-- BEGIN_PROOF:widthHalf
  exact ⟨Nat.lt_of_lt_of_le (by decide : 2^9 < 700) lo,
         Nat.le_trans hi (by decide : 991 ≤ 2^10)⟩
-- END_PROOF:widthHalf

#print axioms separate
#print axioms menu
#print axioms padding
#print axioms widthFull
#print axioms widthHalf
end Joint
