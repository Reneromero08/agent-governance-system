/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
-/
import Distinguish

set_option autoImplicit false
namespace Reader38
variable {A : Type} (g : Law A)

theorem together {l r a b c d : List A} (p : Split l a b) (q : Split r c d) :
    Split (l ++ r) (a ++ c) (b ++ d) := by
-- BEGIN_PROOF:together
  induction p with
  | nil => exact q
  | yes x _ ih => exact .yes x ih
  | no x _ ih => exact .no x ih
-- END_PROOF:together

theorem separate (l r : List A) {s t : List A} (p : Split (l ++ r) s t) :
    ∃ a b c d, Split l a b ∧ Split r c d ∧ s = a ++ c ∧ t = b ++ d := by
-- BEGIN_PROOF:separate
  induction l generalizing s t with
  | nil => exact ⟨[],[],s,t,.nil,p,rfl,rfl⟩
  | cons x l ih =>
    rw [List.cons_append] at p
    cases p with
    | yes =>
      rename_i q
      obtain ⟨a,b,c,d,u,v,rfl,rfl⟩ := ih q
      exact ⟨x::a,b,c,d,.yes x u,v,rfl,rfl⟩
    | no =>
      rename_i q
      obtain ⟨a,b,c,d,u,v,rfl,rfl⟩ := ih q
      exact ⟨a,x::b,c,d,.no x u,v,rfl,rfl⟩
-- END_PROOF:separate

theorem totalAppend (a b : List A) :
    total g (a ++ b) = g.op (total g a) (total g b) := by
-- BEGIN_PROOF:totalAppend
  induction a with
  | nil => simp [total,g.empty]
  | cons x a ih => simp only [List.cons_append,total,ih,g.assoc]
-- END_PROOF:totalAppend

-- Rule 62 tests each nonempty right sum plus the total of the left
-- block for membership in the left bank augmented by the identity.
def hit62 (l r : List A) : Prop :=
  bank g l g.z ∨ bank g r g.z ∨
  ∃ y, bank g r y ∧ (g.op y (total g l) = g.z ∨ bank g l (g.op y (total g l)))

theorem padded (l : List A) (z : A) :
    (z = g.z ∨ bank g l z) ↔ ∃ a b, Split l a b ∧ total g a = z := by
-- BEGIN_PROOF:padded
  rw [exactly]
  constructor
  · rintro (e | ⟨a,b,h,_,v⟩)
    · exact ⟨[],l,noneChosen l,e.symm⟩
    · exact ⟨a,b,h,v⟩
  · rintro ⟨a,b,h,v⟩
    by_cases q : a = []
    · subst a
      exact Or.inl v.symm
    · exact Or.inr ⟨a,b,h,q,v⟩
-- END_PROOF:padded

theorem decomposition (l r : List A)
    (cancel : ∀ c a b, g.op a c = g.op b c → a = b) :
    bank g (l ++ r) g.z ↔ hit62 g l r := by
-- BEGIN_PROOF:decomposition
  rw [exactly,hit62]
  constructor
  · rintro ⟨s,t,h,nonempty,e⟩
    obtain ⟨a,b,c,d,p,q,rfl,rfl⟩ := separate l r h
    rw [totalAppend] at e
    by_cases hc : c = []
    · subst c
      simp only [List.append_nil] at nonempty
      rw [total,rightZero] at e
      exact Or.inl ((exactly g l _).mpr ⟨a,b,p,nonempty,e⟩)
    · refine Or.inr (Or.inr ⟨total g c,(exactly g r _).mpr ⟨c,d,q,hc,rfl⟩,?_⟩)
      apply (padded g l _).mpr
      refine ⟨b,a,swapSplit p,?_⟩
      rw [partition g p, ← g.assoc, g.exchange (total g c), e, g.empty]
  · rintro (h | h | ⟨y,hy,h⟩)
    · obtain ⟨a,b,p,n,v⟩ := (exactly g l _).mp h
      exact ⟨a++[],b++r,together p (noneChosen r),by simpa,by simpa⟩
    · obtain ⟨c,d,q,n,v⟩ := (exactly g r _).mp h
      exact ⟨[]++c,l++d,together (noneChosen l) q,n,v⟩
    · obtain ⟨c,d,q,n,rfl⟩ := (exactly g r _).mp hy
      obtain ⟨b,a,p,e⟩ := (padded g l _).mp h
      refine ⟨a++c,b++d,together (swapSplit p) q,by simp [n],?_⟩
      rw [totalAppend, g.exchange]
      apply cancel (total g b)
      rw [g.assoc, ← partition g (swapSplit p), g.empty]
      exact e.symm
-- END_PROOF:decomposition

theorem correct39 (anchor : A) (l r : List A)
    (ha : anchor ≠ g.z) (balanced : total g (anchor :: (l ++ r)) = g.z)
    (cancel : ∀ c a b, g.op a c = g.op b c → a = b) :
    ((l ++ r) ≠ [] ∧ ¬ hit62 g l r) ↔ minimal g (anchor :: (l ++ r)) := by
-- BEGIN_PROOF:correct39
  rw [← correct g anchor (l ++ r) ha balanced,pass,early,decomposition g l r cancel]
-- END_PROOF:correct39

end Reader38

#print axioms Reader38.together
#print axioms Reader38.separate
#print axioms Reader38.totalAppend
#print axioms Reader38.padded
#print axioms Reader38.decomposition
#print axioms Reader38.correct39
