/-
FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B audit_keystone.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, prospective cut discovery and self-designed threshold tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Keystone

variable {X : Type} (sub : X → X → Prop)
def grows (p : X → Prop) : Prop := ∀ a b, sub a b → p a → p b
def valid (p yes no : X → Prop) : Prop :=
  grows sub p ∧ (∀ x, yes x → p x) ∧ (∀ x, no x → ¬ p x)

theorem covered (p yes no : X → Prop) (ok : valid sub p yes no)
    (x : X) (w : ∃ q, no q ∧ sub x q) : ¬ p x := by
-- BEGIN_PROOF:covered
  obtain ⟨q,h,s⟩ := w
  exact fun good => ok.2.2 q h (ok.1 x q s good)
-- END_PROOF:covered

theorem alternate (p yes no : X → Prop) (ok : valid sub p yes no)
    (trans : ∀ a b c, sub a b → sub b c → sub a c)
    (x : X) (refl : sub x x) (hole : ¬ ∃ q, no q ∧ sub x q) :
    ∃ other, valid sub other yes no ∧ other x := by
-- BEGIN_PROOF:alternate
  refine ⟨fun z => p z ∨ sub x z, ⟨?_,?_,?_⟩, Or.inr refl⟩
  · intro a b h ha
    exact ha.imp (ok.1 a b h) (fun e => trans x a b e h)
  · exact fun a y => Or.inl (ok.2.1 a y)
  · intro a n h
    exact h.elim (ok.2.2 a n) (fun e => hole ⟨a,n,e⟩)
-- END_PROOF:alternate

theorem optimum (p yes no : X → Prop) (ok : valid sub p yes no)
    (less : X → X → Prop) (x : X) (pass : yes x)
    (w : ∀ y, less y x → ∃ q, no q ∧ sub y q) :
    p x ∧ ∀ y, less y x → ¬ p y := by
-- BEGIN_PROOF:optimum
  exact ⟨ok.2.1 x pass, fun y h => covered sub p yes no ok y (w y h)⟩
-- END_PROOF:optimum

end Keystone
#print axioms Keystone.covered
#print axioms Keystone.alternate
#print axioms Keystone.optimum
