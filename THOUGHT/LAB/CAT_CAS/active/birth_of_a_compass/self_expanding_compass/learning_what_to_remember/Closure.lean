/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels
-/
import Std
set_option autoImplicit false
namespace Closure

variable {I : Type}

def hit (live test : I → Prop) : Prop := ∃ x, live x ∧ test x

theorem accept (live found test : I → Prop)
    (sound : ∀ i, found i → live i)
    (cover : ∀ i, live i → found i ∨ test i)
    (miss : ¬ hit live test) :
    ∀ i, live i ↔ found i := by
-- BEGIN_PROOF:accept
  intro i
  constructor
  · intro h
    exact (cover i h).elim id (fun h' => False.elim (miss ⟨i,h,h'⟩))
  · exact sound i
-- END_PROOF:accept

theorem reopen (live found test : I → Prop)
    (apart : ∀ i, test i → ¬ found i)
    (yes : hit live test) : ∃ i, live i ∧ ¬ found i := by
-- BEGIN_PROOF:reopen
  obtain ⟨i,h,t⟩ := yes
  exact ⟨i,h,apart i t⟩
-- END_PROOF:reopen

theorem scan (live found test : I → Prop)
    (sound : ∀ i, found i → live i)
    (cover : ∀ i, live i → found i ∨ test i) :
    ∀ i, live i ↔ found i ∨ (test i ∧ hit live (fun j => j = i)) := by
-- BEGIN_PROOF:scan
  intro i
  constructor
  · intro h
    exact (cover i h).elim Or.inl (fun t => Or.inr ⟨t, i, h, rfl⟩)
  · intro h
    rcases h with f | ⟨_,j,hj,rfl⟩
    · exact sound i f
    · exact hj
-- END_PROOF:scan

#print axioms accept
#print axioms reopen
#print axioms scan
end Closure
