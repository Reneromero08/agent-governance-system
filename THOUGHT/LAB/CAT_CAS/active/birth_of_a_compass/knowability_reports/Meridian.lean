/-
FRAME: readout
OFF-FRAME: anonymous binary diagnosis with individually paid reference cells
CARRIER: catalytic_tape
REPRO: python3 -B audit_meridian.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering coordinates from anonymous cuts and checking their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Meridian

variable {S : Type}

def omitPair (p q : S → Bool) := ∃ a b, ∀ x, p x = a → q x ≠ b

theorem exclude (p q : S → Bool)
    (seen : ∀ a b, ∃ x, p x = a ∧ q x = b) : ¬ omitPair p q := by
-- BEGIN_PROOF:exclude
  rintro ⟨a,b,h⟩
  obtain ⟨x,u,v⟩ := seen a b
  exact h x u v
-- END_PROOF:exclude

theorem force (p q : S → Bool) (a b : Bool) (law : omitPair p q)
    (seen : ∀ u v, (u ≠ a ∨ v ≠ b) → ∃ x, p x = u ∧ q x = v)
    (y : S) (hy : p y = a) : q y = !b := by
-- BEGIN_PROOF:force
  obtain ⟨u,v,h⟩ := law
  have same : ¬ (u ≠ a ∨ v ≠ b) := by
    intro different
    obtain ⟨x,hx,hz⟩ := seen u v different
    exact h x hx hz
  have hu : u = a := by
    apply Classical.byContradiction
    intro bad
    exact same (Or.inl bad)
  have hv : v = b := by
    apply Classical.byContradiction
    intro bad
    exact same (Or.inr bad)
  subst u
  subst v
  have miss := h y hy
  cases eq : q y <;> cases b <;> simp_all
-- END_PROOF:force

theorem decode (anchor raw b : Bool)
    (h : (raw ^^ anchor) = !b) : raw = ((!b) ^^ anchor) := by
-- BEGIN_PROOF:decode
  cases raw <;> cases anchor <;> cases b <;> simp_all
-- END_PROOF:decode

def consistent (A : S → Prop) (fact : S → Prop) := ∀ t, A t → fact t

theorem chain (A B C : S → Prop) (h : consistent A B)
    (step : consistent (fun t => A t ∧ B t) C) : consistent A C := by
-- BEGIN_PROOF:chain
  exact fun t ht => step t ⟨ht,h t ht⟩
-- END_PROOF:chain

end Meridian
#print axioms Meridian.exclude
#print axioms Meridian.force
#print axioms Meridian.decode
#print axioms Meridian.chain
