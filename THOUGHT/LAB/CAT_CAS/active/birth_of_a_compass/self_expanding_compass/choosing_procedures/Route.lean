/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer when to commit or defer a second question from a joint obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed public software catalogues and active programs in restored phase memory
-/
import Std
set_option autoImplicit false
namespace Route

-- Equal observations cannot choose two opposite procedures.
theorem alias {X : Type} (choose : X → Bool) {a b : X} (h : a = b) :
    ¬ (choose a = false ∧ choose b = true) := by
-- BEGIN_PROOF:alias
  rintro ⟨p,q⟩
  rw [h,q] at p
  contradiction
-- END_PROOF:alias

-- Every policy surviving the two checks would lie in their intersection.
theorem joint {X : Type} (p q : X → Prop) (disjoint : ∀ x, p x → ¬ q x) :
    ¬ ∃ x, p x ∧ q x := by
-- BEGIN_PROOF:joint
  rintro ⟨x,hp,hq⟩
  exact disjoint x hp hq
-- END_PROOF:joint

-- A selected call inherits the budget of the chosen procedure.
theorem budget (route : Bool) (a b limit : Nat)
    (ha : a ≤ limit) (hb : b ≤ limit) :
    (if route then a else b) ≤ limit := by
-- BEGIN_PROOF:budget
  cases route
  · exact hb
  · exact ha
-- END_PROOF:budget

-- It also inherits restoration for any initial loan.
theorem restore {X : Type} (route : Bool) (f g : X → X)
    (hf : ∀ x, f x = x) (hg : ∀ x, g x = x) (x : X) :
    (if route then f else g) x = x := by
-- BEGIN_PROOF:restore
  cases route
  · exact hg x
  · exact hf x
-- END_PROOF:restore

#print axioms alias
#print axioms joint
#print axioms budget
#print axioms restore
end Route
