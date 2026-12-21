/-
FRAME: readout
OFF-FRAME: aggregate observations on renewable binary product networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_chorus.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing projections from conflicts and testing their limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new software instrument, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Chorus

def hits : List Bool → Nat
  | [] => 0
  | b :: rest => (if b then 1 else 0) + hits rest

theorem bound (l : List Bool) : hits l ≤ l.length := by
-- BEGIN_PROOF:bound
  induction l with
  | nil => exact Nat.le_refl _
  | cons b l ih => cases b <;> simp [hits] <;> omega
-- END_PROOF:bound

theorem saturated (l : List Bool) (b : Bool)
    (h : hits l = if b then l.length else 0) : ∀ x ∈ l, x = b := by
-- BEGIN_PROOF:saturated
  induction l with
  | nil => simp
  | cons y l ih =>
    have le := bound l
    have both : y = b ∧ hits l = (if b then l.length else 0) := by
      cases b <;> cases y <;> simp [hits] at h ⊢ <;> omega
    intro x hx
    rcases List.mem_cons.mp hx with he | ht
    · exact he.trans both.1
    · exact ih both.2 x ht
-- END_PROOF:saturated

theorem collision {X A : Type} (projection : X → A) (value : X → Bool)
    (x y : X) (eq : projection x = projection y) (diff : value x ≠ value y) :
    ¬ ∃ g : A → Bool, ∀ t, value t = g (projection t) := by
-- BEGIN_PROOF:collision
  rintro ⟨g,h⟩
  apply diff
  rw [h x, h y, eq]
-- END_PROOF:collision

theorem unique {X : Type} (fee : X → Bool → Nat) (limit : Nat)
    (sep : ∀ x, limit < fee x false ∨ limit < fee x true)
    (f g : X → Bool) (hf : ∀ x, fee x (f x) ≤ limit)
    (hg : ∀ x, fee x (g x) ≤ limit) : f = g := by
-- BEGIN_PROOF:unique
  funext x
  have a := hf x
  have b := hg x
  have c := sep x
  cases ef : f x <;> cases eg : g x <;> rw [ef] at a <;> rw [eg] at b <;> first | rfl | omega
-- END_PROOF:unique

end Chorus
#print axioms Chorus.bound
#print axioms Chorus.saturated
#print axioms Chorus.collision
#print axioms Chorus.unique
