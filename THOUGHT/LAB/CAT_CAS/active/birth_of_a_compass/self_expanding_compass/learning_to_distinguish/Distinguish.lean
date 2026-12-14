/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
-/
import Std

set_option autoImplicit false

namespace Reader38

-- The normalized input puts the reserved last nonblank symbol first.
-- The rest remain in their original order and are scanned right to left.
-- The group operation is written abstractly, with no rank or order oracle.
structure Law (A : Type) where
  z : A
  op : A → A → A
  empty : ∀ a, op z a = a
  exchange : ∀ a b, op a b = op b a
  assoc : ∀ a b c, op (op a b) c = op a (op b c)

variable {A : Type} (g : Law A)

def total : List A → A
  | [] => g.z
  | x :: xs => g.op x (total xs)

-- Positions matter even when their labels agree.
inductive Split : List A → List A → List A → Prop
  | nil : Split [] [] []
  | yes {xs l r} (x : A) : Split xs l r → Split (x :: xs) (x :: l) r
  | no {xs l r} (x : A) : Split xs l r → Split (x :: xs) l (x :: r)

def minimal (xs : List A) : Prop :=
  ∀ l r, Split xs l r → l ≠ [] → r ≠ [] → total g l ≠ g.z

-- An extensional set. The three union terms are the learned term mask 7.
def bank : List A → A → Prop
  | [], _ => False
  | x :: xs, t => bank xs t ∨ t = x ∨ ∃ u, bank xs u ∧ g.op u x = t

def saw : List A → Prop
  | [] => False
  | x :: xs => saw xs ∨ bank g (x :: xs) g.z

def pass (xs : List A) : Prop := xs ≠ [] ∧ ¬ saw g xs

theorem rightZero (x : A) : g.op x g.z = x := by
-- BEGIN_PROOF:rightZero
  rw [g.exchange, g.empty]
-- END_PROOF:rightZero

theorem swapSplit {xs l r : List A} (h : Split xs l r) : Split xs r l := by
-- BEGIN_PROOF:swapSplit
  induction h with
  | nil => exact .nil
  | yes x _ ih => exact .no x ih
  | no x _ ih => exact .yes x ih
-- END_PROOF:swapSplit

theorem partition {xs l r : List A} (h : Split xs l r) :
    total g xs = g.op (total g l) (total g r) := by
-- BEGIN_PROOF:partition
  induction h with
  | nil => simp [total, g.empty]
  | yes x _ ih => simp only [total, ih, g.assoc]
  | @no xs l r x _ ih =>
    simp only [total, ih]
    rw [← g.assoc, g.exchange x (total g l), g.assoc]
-- END_PROOF:partition

theorem noneChosen (xs : List A) : Split xs [] xs := by
-- BEGIN_PROOF:noneChosen
  induction xs with
  | nil => exact .nil
  | cons x _ ih => exact .no x ih
-- END_PROOF:noneChosen

theorem exactly (xs : List A) (t : A) :
    bank g xs t ↔ ∃ l r, Split xs l r ∧ l ≠ [] ∧ total g l = t := by
-- BEGIN_PROOF:exactly
  induction xs generalizing t with
  | nil =>
    constructor
    · intro h
      exact False.elim h
    · rintro ⟨l,r,h,n,_⟩
      cases h
      exact n rfl
  | cons x xs ih =>
    rw [bank]
    constructor
    · rintro (h | h | ⟨u,h,e⟩)
      · obtain ⟨l,r,s,n,a⟩ := (ih t).mp h
        exact ⟨l,x::r,.no x s,n,a⟩
      · exact ⟨[x],xs,.yes x (noneChosen xs),by simp,by simp [total,rightZero,h]⟩
      · obtain ⟨l,r,s,_,a⟩ := (ih u).mp h
        exact ⟨x::l,r,.yes x s,by simp,by rw [total,a,g.exchange,e]⟩
    · rintro ⟨l,r,h,n,e⟩
      cases h with
      | no =>
        rename_i s
        exact Or.inl ((ih t).mpr ⟨_,_,s,n,e⟩)
      | yes =>
        rename_i tail s
        by_cases b : tail = []
        · subst tail
          exact Or.inr (Or.inl (by simpa [total,rightZero] using e.symm))
        · exact Or.inr (Or.inr ⟨total g tail, (ih _).mpr ⟨tail,r,s,b,rfl⟩,
            by rw [g.exchange]; exact e⟩)
-- END_PROOF:exactly

theorem early (xs : List A) : saw g xs ↔ bank g xs g.z := by
-- BEGIN_PROOF:early
  induction xs with
  | nil => simp [saw,bank]
  | cons x xs ih =>
    rw [saw,ih]
    exact ⟨fun h => h.elim (fun b => Or.inl b) id, Or.inr⟩
-- END_PROOF:early

-- Any proper nonempty zero sum either misses the anchor or its
-- nonempty complement misses the anchor and has the same zero total.
theorem correct (anchor : A) (xs : List A) (ha : anchor ≠ g.z)
    (balanced : total g (anchor :: xs) = g.z) :
    pass g xs ↔ minimal g (anchor :: xs) := by
-- BEGIN_PROOF:correct
  rw [pass,early,exactly]
  constructor
  · rintro ⟨_,h⟩ l r s nl nr eq
    have other := partition g s
    rw [balanced,eq,g.empty] at other
    cases s with
    | no =>
      rename_i child
      exact h ⟨_,_,child,nl,eq⟩
    | yes =>
      rename_i child
      exact h ⟨_,_,swapSplit child,nr,other.symm⟩
  · intro m
    constructor
    · intro e
      subst xs
      exact ha (by simpa [total,rightZero] using balanced)
    · rintro ⟨l,r,s,n,a⟩
      exact m l (anchor::r) (.no anchor s) n (by simp) a
-- END_PROOF:correct

end Reader38

#print axioms Reader38.rightZero
#print axioms Reader38.swapSplit
#print axioms Reader38.partition
#print axioms Reader38.noneChosen
#print axioms Reader38.exactly
#print axioms Reader38.early
#print axioms Reader38.correct
