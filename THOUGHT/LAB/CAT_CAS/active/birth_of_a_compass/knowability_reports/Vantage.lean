/-
FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_vantage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating new viewpoints from violated predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Vantage

-- Old row and candidate adjacent row, with any response-vector type.
variable {B R : Type} (zero : B) (add : B → B → B) (old side : B → R)

def Clear : Prop :=
  ∀ d, (∀ b, old (add b d) = old b) → d = zero

def obs (p : Bool × B) : R := if p.1 then side p.2 else old p.2

def move (x y : Bool × B) : Bool × B := (xor x.1 y.1, add x.2 y.2)

-- Any invisible displacement on the doubled table either existed already
-- or would identify the new row with a shifted copy of the old one.
theorem extend (clear : Clear zero add old)
    (reject : ∀ d, ¬ ∀ b, side (add b d) = old b) :
    Clear (false,zero) (move add) (obs old side) := by
-- BEGIN_PROOF:extend
  rintro ⟨flag,d⟩ hidden
  cases flag with
  | false =>
    have same : ∀ b, old (add b d) = old b := fun b => hidden (false,b)
    rw [clear d same]
  | true =>
    exact False.elim (reject d fun b => hidden (false,b))
-- END_PROOF:extend

-- A new viewpoint refuting the unique old fit refutes every joint fit.
theorem revise {A : Type} (fit : B → Prop) (d : B)
    (unique : ∀ e, fit e → e = d) (extra : B → A) (answer : A)
    (surprise : extra d ≠ answer) :
    ¬ ∃ e, fit e ∧ extra e = answer := by
-- BEGIN_PROOF:revise
  rintro ⟨e,he,eq⟩
  rw [unique e he] at eq
  exact surprise eq
-- END_PROOF:revise

end Vantage
#print axioms Vantage.extend
#print axioms Vantage.revise
