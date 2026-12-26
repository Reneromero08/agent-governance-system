-- Logical properties of selective replacement. No claim about transfer accuracy.
set_option autoImplicit false
namespace Reopen
universe u v
variable {I : Type u} {S : Type v}

def edit (take : I → Bool) (old fresh : I → S) (i : I) : S :=
  if take i then fresh i else old i

theorem unchanged (take : I → Bool) (old fresh : I → S) (i : I)
    (h : take i = false) : edit take old fresh i = old i := by
  simp [edit, h]

theorem lastWrite (take : I → Bool) (old one two : I → S) :
    edit take (edit take old one) two = edit take old two := by
  funext i
  cases h : take i <;> simp [edit, h]

theorem asGoodAsFull (take : I → Bool) (old fresh : I → S) :
    edit take old fresh = fresh ↔ ∀ i, take i = false → old i = fresh i := by
  constructor
  · intro h i hi
    have a := congrFun h i
    simpa [edit, hi] using a
  · intro h
    funext i
    cases hi : take i
    · exact (unchanged take old fresh i hi).trans (h i hi)
    · simp [edit, hi]

theorem commitOrRevert (current trial : S) (quality : S → Nat) :
    let result := if quality trial > quality current then trial else current
    result = current ∨ quality result > quality current := by
  dsimp
  split
  · exact Or.inr (by assumption)
  · exact Or.inl rfl

theorem wrongToRight (old fresh : Nat) (bad : old = 2) (ok : fresh = 0) :
    (old : Int) - fresh = 2 := by omega

end Reopen
