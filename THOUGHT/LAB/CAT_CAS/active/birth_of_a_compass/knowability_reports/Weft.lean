-- Scoped logic only. A fitted trajectory is never an admission certificate.
set_option autoImplicit false
namespace Weft
universe u v
variable {T : Type u} {M : Type v}

theorem admission (a inv : T → T) (left : ∀ x, inv (a x) = x)
    (q w : T) (ok : a q = a w) : q = w :=
  (left q).symm.trans ((congrArg inv ok).trans (left w))

theorem paidLesson (a inv : T → T) (left : ∀ x, inv (a x) = x)
    (q y target : T) (seen : a q = y) (miss : y ≠ target) :
    inv y = q ∧ a q ≠ target := by
  constructor
  · rw [← seen, left]
  · rw [seen]
    exact miss

theorem keepShared (fits : M → Prop) (a : M → T → T) (q y : T) (m : M)
    (ok : fits m) (reply : a m q = y) : fits m ∧ a m q = y :=
  ⟨ok, reply⟩

theorem questionSeparates (a : M → T → T) (m n : M) (q y : T)
    (disagree : a m q ≠ a n q) (seen : a m q = y) : a n q ≠ y :=
  fun h => disagree (seen.trans h.symm)

theorem oneAnswer (fits : M → Prop) (answer : M → T)
    (x : T) (unanimous : ∀ m, fits m → answer m = x)
    (real : M) (retained : fits real) : answer real = x :=
  unanimous real retained

theorem wrongIfExcluded (fits : M → Prop) (answer : M → T)
    (x : T) (unanimous : ∀ m, fits m → answer m = x)
    (real : M) (wrong : answer real ≠ x) : ¬ fits real :=
  fun h => wrong (unanimous real h)

theorem veto (old new : M) (a b : Nat) (h : b ≤ a) :
    (if a < b then new else old) = old := by
  split
  · omega
  · rfl

end Weft
