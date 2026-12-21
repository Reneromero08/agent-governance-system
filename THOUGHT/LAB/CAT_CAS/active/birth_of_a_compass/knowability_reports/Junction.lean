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

namespace Junction

variable {H : Type}
def inside (a b : H → Prop) : Prop := ∀ h, a h → b h
def apart (a b : H → Prop) : Prop := ∀ h, a h → ¬ b h
def hull (launch : (H → Prop) → Prop) (x : H → Prop) (i : H) : Prop :=
  ∃ l, launch l ∧ inside l x ∧ l i

theorem subset (launch : (H → Prop) → Prop) (x : H → Prop) :
    inside (hull launch x) x := by
-- BEGIN_PROOF:subset
  rintro h ⟨a,_,le,mem⟩
  exact le h mem
-- END_PROOF:subset

theorem failures (launch : (H → Prop) → Prop) (x l : H → Prop)
    (active : launch l) : inside l (hull launch x) ↔ inside l x := by
-- BEGIN_PROOF:failures
  constructor
  · exact fun h i a => subset launch x i (h i a)
  · exact fun h i a => ⟨l,active,h,a⟩
-- END_PROOF:failures

theorem successes (launch : (H → Prop) → Prop) (x d : H → Prop)
    (h : apart d x) : apart d (hull launch x) := by
-- BEGIN_PROOF:successes
  exact fun i a b => h i a (subset launch x i b)
-- END_PROOF:successes

theorem confirm (launch : (H → Prop) → Prop) (x : H → Prop)
    (active : launch x) : hull launch x = x := by
-- BEGIN_PROOF:confirm
  funext i
  exact propext ⟨subset launch x i, fun a => ⟨x,active,fun _ b => b,a⟩⟩
-- END_PROOF:confirm

end Junction
#print axioms Junction.subset
#print axioms Junction.failures
#print axioms Junction.successes
#print axioms Junction.confirm
