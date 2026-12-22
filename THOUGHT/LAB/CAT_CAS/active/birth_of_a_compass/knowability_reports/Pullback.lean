/-
FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pullback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring reversible motion from shared distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Pullback

def run {S : Type} (f : S → S) (x : S) : Nat → S
  | 0 => x
  | n+1 => f (run f x n)

theorem period {S : Type} (g r f : S → S) (x : S) (k : Nat)
    (right : ∀ y, g (r y) = y) (left : ∀ y, r (g y) = y) :
    run (r ∘ f ∘ g) x k = x ↔ run f (g x) k = g x := by
-- BEGIN_PROOF:period
  have h : g (run (r ∘ f ∘ g) x k) = run f (g x) k := by
    induction k with
    | zero => rfl
    | succ n ih =>
      simp only [run, Function.comp_apply, right, ih]
  rw [← h]
  exact ⟨congrArg g, fun eq => by simpa only [left] using congrArg r eq⟩
-- END_PROOF:period

theorem counts {S : Type} (g : S → S) (pool : List S)
    (perm : (pool.map g).Perm pool) (mark : S → Bool) :
    (pool.filter (mark ∘ g)).length = (pool.filter mark).length := by
-- BEGIN_PROOF:counts
  have h : ∀ l : List S, ((l.map g).filter mark).length =
      (l.filter (mark ∘ g)).length := by
    intro l
    induction l with
    | nil => rfl
    | cons x xs ih =>
      cases hx : mark (g x) <;> simp [List.filter, Function.comp_apply, hx, ih]
  rw [← h]
  exact (perm.filter mark).length_eq
-- END_PROOF:counts

theorem sameBranch {S : Type} (p q : S → Bool) (s : S → Prop) (flip : Bool)
    (same : ∀ x, s x → p x = (q x ^^ flip)) (x y : S) (a : s x) (b : s y) :
    p x = p y ↔ q x = q y := by
-- BEGIN_PROOF:sameBranch
  rw [same x a, same y b]
  cases flip <;> cases q x <;> cases q y <;> decide
-- END_PROOF:sameBranch
end Pullback
#print axioms Pullback.period
#print axioms Pullback.counts
#print axioms Pullback.sameBranch
