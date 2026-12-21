/-
FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B junction_prefix.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace JunctionLimit

variable {X : Type}
def mono (le : X → X → Prop) (p : X → Prop) : Prop :=
  ∀ a b, le a b → p a → p b

def cert (le : X → X → Prop) (rank : X → Nat) (seen : X → Prop) (k : Nat) : Prop :=
  ∀ p : X → Prop, mono le p → (∀ x, seen x → (p x ↔ k ≤ rank x)) →
    (∀ x, p x → k ≤ rank x) ∧ (∀ x, ¬ p x → rank x < k)

theorem high (le : X → X → Prop) (rank : X → Nat) (seen : X → Prop) (k : Nat)
    (strict : ∀ a b, le a b → a = b ∨ rank a < rank b)
    (ok : cert le rank seen k) (x : X) (hx : rank x = k) : seen x := by
-- BEGIN_PROOF:high
  apply Classical.byContradiction
  intro h
  let p := fun z => k ≤ rank z ∧ z ≠ x
  have m : mono le p := by
    intro a b ab ha
    rcases strict a b ab with rfl|lt
    · exact ha
    · have hh : k ≤ rank a := ha.1
      refine ⟨by omega, ?_⟩
      rintro rfl
      omega
  have eq : ∀ z, seen z → (p z ↔ k ≤ rank z) := by
    intro z hz
    exact ⟨And.left, fun u => ⟨u,fun e => h (e ▸ hz)⟩⟩
  have bad := (ok p m eq).2 x (fun z => z.2 rfl)
  omega
-- END_PROOF:high

theorem low (le : X → X → Prop) (rank : X → Nat) (seen : X → Prop) (k : Nat)
    (strict : ∀ a b, le a b → a = b ∨ rank a < rank b)
    (ok : cert le rank seen k) (x : X) (hx : rank x + 1 = k) : seen x := by
-- BEGIN_PROOF:low
  apply Classical.byContradiction
  intro h
  let p := fun z => k ≤ rank z ∨ z = x
  have m : mono le p := by
    intro a b ab ha
    rcases strict a b ab with rfl|lt
    · exact ha
    · left
      rcases ha with u | rfl <;> omega
  have eq : ∀ z, seen z → (p z ↔ k ≤ rank z) := by
    intro z hz
    exact ⟨fun u => u.elim id (fun e => False.elim (h (e ▸ hz))),Or.inl⟩
  have bad := (ok p m eq).1 x (Or.inr rfl)
  omega
-- END_PROOF:low

end JunctionLimit
#print axioms JunctionLimit.high
#print axioms JunctionLimit.low
