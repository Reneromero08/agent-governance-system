/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_outlook.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing delayed credit for self-generated string programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline tasks on real file names, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Outlook

-- An observed witness is a node. Preserve the node alongside its score.
def choose {α : Type} (cost : α → Int) (a b : α) : α :=
  if cost a < cost b then b else a

def best {α : Type} (cost : α → Int) (base : α) (paid : List α) : α :=
  paid.foldl (choose cost) base

theorem attained {α : Type} (cost : α → Int) (base : α) (paid : List α) :
    best cost base paid ∈ base :: paid := by
-- BEGIN_PROOF:attained
  induction paid generalizing base with
  | nil => simp [best]
  | cons x xs ih =>
    change best cost (choose cost base x) xs ∈ base :: x :: xs
    have h := ih (choose cost base x)
    simp only [List.mem_cons] at h ⊢
    rcases h with h | h
    · rw [h]
      unfold choose
      split <;> simp
    · exact Or.inr (Or.inr h)
-- END_PROOF:attained

theorem dominates {α : Type} (cost : α → Int) (base : α) (paid : List α)
    (x : α) (h : x ∈ base :: paid) : cost x ≤ cost (best cost base paid) := by
-- BEGIN_PROOF:dominates
  induction paid generalizing base x with
  | nil =>
    simp at h
    simp [best, h]
  | cons y ys ih =>
    change cost x ≤ cost (best cost (choose cost base y) ys)
    simp only [List.mem_cons] at h
    rcases h with h | h | h
    · subst x
      apply Int.le_trans _ (ih (choose cost base y) (choose cost base y) (by simp))
      unfold choose
      split <;> omega
    · subst x
      apply Int.le_trans _ (ih (choose cost base y) (choose cost base y) (by simp))
      unfold choose
      split <;> omega
    · exact ih _ x (List.mem_cons_of_mem _ h)
-- END_PROOF:dominates

theorem lower {α : Type} (cost : α → Int) (base : α) (paid possible : List α)
    (sound : ∀ x, x ∈ paid → x ∈ possible) :
    cost (best cost base paid) - cost base ≤ cost (best cost base possible) - cost base := by
-- BEGIN_PROOF:lower
  have h := attained cost base paid
  have member : best cost base paid ∈ base :: possible := by
    simp only [List.mem_cons] at h ⊢
    exact h.imp_right (sound _)
  have bound := dominates cost base possible _ member
  omega
-- END_PROOF:lower

end Outlook
#print axioms Outlook.attained
#print axioms Outlook.dominates
#print axioms Outlook.lower
