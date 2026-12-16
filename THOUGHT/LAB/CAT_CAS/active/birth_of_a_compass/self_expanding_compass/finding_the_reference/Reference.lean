/-
FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
-/
import Std
set_option autoImplicit false
namespace Reference75

-- The two symbol maps are arbitrary, independent injections. The full
-- first orbit sweeps s. The extra row of motif m is at phase t m.
theorem one_row {G M X Y : Type} (mul : G → G → G)
    (cancel : ∀ a b r, mul a r = mul b r → a = b)
    (f : G → X) (g : G → Y) (hf : Function.Injective f) (hg : Function.Injective g)
    (a b t : M → G) :
    (∀ m s, f s = f (mul (a m) (t m)) ↔ g s = g (mul (b m) (t m))) ↔
      (∀ m, a m = b m) := by
-- BEGIN_PROOF:one_row
  constructor
  · intro h m
    apply cancel _ _ (t m)
    exact hg ((h m _).mp rfl)
  · intro h m s
    rw [h m]
    exact ⟨fun e => congrArg g (hf e), fun e => congrArg f (hg e)⟩
-- END_PROOF:one_row

-- Changing the origin by the reference value of each motif preserves
-- the same reading even when the product is not commutative.
theorem change_origin {G : Type} (mul div : G → G → G)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (undo : ∀ a b, mul (div a b) b = a)
    (x a h d : G) :
    mul (mul (div x a) (mul a h)) d = mul (mul x h) d := by
-- BEGIN_PROOF:change_origin
  rw [← assoc (div x a) a h, undo]
-- END_PROOF:change_origin

theorem different_columns {V : Type} (a b : V → Bool) (h : a ≠ b) :
    ∃ j, a j ≠ b j := by
-- BEGIN_PROOF:different_columns
  classical
  exact Classical.byContradiction fun bad =>
    h (funext fun j => Classical.byContradiction fun ne => bad ⟨j,ne⟩)
-- END_PROOF:different_columns

theorem separated (raw extra : Nat)
    (single : raw = 1 → 2 ≤ extra)
    (pair : raw = 2 → 1 ≤ extra)
    (distinct : 0 < raw) : 3 ≤ raw + extra := by
-- BEGIN_PROOF:separated
  omega
-- END_PROOF:separated

theorem tight (n k : Nat) (capacity : 2*n ≤ 3*k) :
    (2*n+2)/3 ≤ k ∧ 2*n ≤ 3*((2*n+2)/3) := by
-- BEGIN_PROOF:tight
  omega
-- END_PROOF:tight

theorem chord_room (n k : Nat) (many : 5 ≤ n) (size : k = (2*n+2)/3) :
    4 ≤ k ∧ k ≤ n ∧ n-k ≤ k/2 ∧ 2 ≤ k/2 ∧ k/2+1 < k := by
-- BEGIN_PROOF:chord_room
  omega
-- END_PROOF:chord_room

#print axioms one_row
#print axioms change_origin
#print axioms different_columns
#print axioms separated
#print axioms tight
#print axioms chord_room
end Reference75
