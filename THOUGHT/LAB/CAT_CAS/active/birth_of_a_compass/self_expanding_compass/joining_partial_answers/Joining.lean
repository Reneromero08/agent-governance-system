/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
-/
import Std
set_option autoImplicit false
namespace Joining

theorem lookup (x y t : Bool) : x = xor t y ↔ xor x y = t := by
-- BEGIN_PROOF:lookup
  cases x <;> cases y <;> cases t <;> decide
-- END_PROOF:lookup

theorem cancel (x y : Bool) :
    (xor x y).toNat ≤ x.toNat + y.toNat := by
-- BEGIN_PROOF:cancel
  cases x <;> cases y <;> decide
-- END_PROOF:cancel

theorem replace {A R : Type} (signal : A → R) (cost : A → Nat)
    (merge : A → A → A) (op : R → R → R)
    (linear : ∀ x y, signal (merge x y) = op (signal x) (signal y))
    (bound : ∀ x y, cost (merge x y) ≤ cost x + cost y)
    (p q y : A) (same : signal p = signal q) (cheap : cost p ≤ cost q) :
    signal (merge p y) = signal (merge q y) ∧ cost (merge p y) ≤ cost q + cost y := by
-- BEGIN_PROOF:replace
  constructor
  · rw [linear,linear,same]
  · exact Nat.le_trans (bound p y) (Nat.add_le_add_right cheap _)
-- END_PROOF:replace

theorem minimal {A R : Type} (read : List A → R) (t : R)
    (a b : Nat) (positive : 0 < b)
    (none : ∀ x y, x.length ≤ a → y.length < b → read (x ++ y) ≠ t)
    (answer : List A) (hits : read answer = t) (budget : answer.length ≤ a+b) :
    read answer = t ∧ ∀ w : List A, read w = t → answer.length ≤ w.length := by
-- BEGIN_PROOF:minimal
  refine ⟨hits, ?_⟩
  intro w h
  by_cases enough : a+b ≤ w.length
  · exact Nat.le_trans budget enough
  · have lo : (w.take a).length ≤ a := by rw [List.length_take]; omega
    have hi : (w.drop a).length < b := by rw [List.length_drop]; omega
    apply False.elim
    apply none (w.take a) (w.drop a) lo hi
    rw [List.take_append_drop,h]
-- END_PROOF:minimal

#print axioms lookup
#print axioms cancel
#print axioms replace
#print axioms minimal
end Joining
