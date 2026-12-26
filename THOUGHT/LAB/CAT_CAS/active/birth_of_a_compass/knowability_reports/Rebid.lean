-- The fixed budget gives a paired count, not an extra chance for free.
set_option autoImplicit false
namespace Rebid
universe u
variable {T : Type u}

theorem oldReply (a inv : T → T) (undo : ∀ t, inv (a t) = t)
    (q y : T) (logged : a q = y) : inv y = q := by
  rw [← logged, undo]

theorem newLesson (a inv : T → T) (undo : ∀ t, inv (a t) = t)
    (q y z : T) (logged : a q = y) : a z = y ↔ z = q := by
  constructor
  · intro h
    exact (undo z).symm.trans ((congrArg inv (h.trans logged.symm)).trans (undo q))
  · intro h
    exact (congrArg a h).trans logged

theorem noRepeat (a : T → T) (x proposed retry : T)
    (miss : a proposed ≠ x) (win : a retry = x) : proposed ≠ retry := by
  intro eq
  exact miss ((congrArg a eq).trans win)

theorem price (opening both recovered displaced : Nat) :
    (opening + both + recovered : Int) - (opening + both + displaced : Int)
      = (recovered : Int) - displaced := by omega

theorem paidGain (opening both recovered displaced : Nat) :
    opening + both + recovered > opening + both + displaced ↔ recovered > displaced := by
  omega

theorem conditionalCount (hits misses total : Nat) (subset : hits ≤ misses)
    (bound : misses ≤ total) : hits * misses ≤ hits * total ∧ hits ≤ total :=
  ⟨Nat.mul_le_mul_left hits bound, Nat.le_trans subset bound⟩
end Rebid
