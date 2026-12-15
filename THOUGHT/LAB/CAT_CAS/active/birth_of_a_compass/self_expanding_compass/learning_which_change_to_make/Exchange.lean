/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
-/
import Std
set_option autoImplicit false
namespace Exchange66

-- Signed counts include any physical fault, in quarter turns.
def rel (x y : Nat) : Nat := (x+4-y)%4

theorem first (a b : Nat) (ha : a < 4) (hb : b < 4) :
    (4-rel a b)%4 = rel b a := by
-- BEGIN_PROOF:first
  unfold rel
  omega
-- END_PROOF:first

theorem later (x a b : Nat) (hx : x < 4) (ha : a < 4) (hb : b < 4) :
    rel (rel x b) (rel a b) = rel x a := by
-- BEGIN_PROOF:later
  unfold rel
  omega
-- END_PROOF:later

theorem twice (t y : Nat) (ht : t < 4) (hy : y < 4) :
    rel (rel y t) ((4-t)%4) = y := by
-- BEGIN_PROOF:twice
  unfold rel
  omega
-- END_PROOF:twice

theorem path (xs : List Nat) (a b : Nat) (ha : a < 4) (hb : b < 4)
    (hx : ∀ x ∈ xs, x < 4) :
    (xs.map (fun x => rel x b)).map (fun y => rel y (rel a b)) =
    xs.map (fun x => rel x a) := by
-- BEGIN_PROOF:path
  induction xs with
  | nil => rfl
  | cons v vs ih =>
    have hv : v < 4 := hx v (by simp)
    have hs : ∀ x ∈ vs, x < 4 := by
      intro x h
      exact hx x (List.mem_cons_of_mem _ h)
    simp only [List.map_cons, later v a b hv ha hb, ih hs]
-- END_PROOF:path

#print axioms first
#print axioms later
#print axioms twice
#print axioms path
end Exchange66
