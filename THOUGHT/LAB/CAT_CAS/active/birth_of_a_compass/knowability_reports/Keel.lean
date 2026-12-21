/-
FRAME: readout
OFF-FRAME: choosing which remembered experimental permissions to challenge
CARRIER: catalytic_tape
REPRO: python3 -B audit_keel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring knowledge across silent changes of frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software instrument, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Keel

-- A discrepancy outside the image cannot be an old combination.
theorem lift {V W : Type} (old : V → Prop) (shadow : W → Prop) (p : V → W)
    (maps : ∀ v, old v → shadow (p v)) (x : V) (fresh : ¬ shadow (p x)) :
    ¬ old x := by
-- BEGIN_PROOF:lift
  exact fun h => fresh (maps x h)
-- END_PROOF:lift

-- A direction omitted at one instant can vanish in every later sum.
theorem cancel (a b z tail : Int) :
    a + z + (b - z) + tail = a + b + tail := by
-- BEGIN_PROOF:cancel
  omega
-- END_PROOF:cancel

-- The same nonzero pilot admits two distinct final kernels.
theorem lastPair (u v : Int)
    (first : 64*u + v = 0) (second : 65*u + v = 0) :
    u = 0 ∧ v = 0 := by
-- BEGIN_PROOF:lastPair
  omega
-- END_PROOF:lastPair

-- A nonconstant pilot cannot vanish at two choices of the hidden coefficient.
theorem avoid (c slope x y : Int) (hne : slope ≠ 0) (different : x ≠ y) :
    c + slope*x ≠ 0 ∨ c + slope*y ≠ 0 := by
-- BEGIN_PROOF:avoid
  by_cases hx : c + slope*x = 0
  · right
    intro hy
    have he : slope*(x-y) = 0 := by
      rw [Int.mul_sub]
      omega
    have hz := (Int.mul_eq_zero.mp he).resolve_left hne
    omega
  · exact Or.inl hx
-- END_PROOF:avoid

-- The allowance at width k+1 is k. The one extra token is consumed
-- at first discovery. All later charges are at most one per stage.
def base : Nat → Nat
  | 0 => 0
  | k+1 => (k+1) + base k

inductive Bill : Nat → Nat → Nat → Prop where
  | done (b : Nat) : Bill 0 b 0
  | quiet {k a : Nat} : Bill k 1 a → Bill (k+1) 1 (k+1+a)
  | learn {k a : Nat} : Bill k 0 a → Bill (k+1) 1 (k+2+a)
  | reuse {k a q : Nat} : Bill k 0 a → q ≤ 1 → Bill (k+1) 0 (q+a)

theorem bound {k b a : Nat} (h : Bill k b a) : a ≤ base k + b := by
-- BEGIN_PROOF:bound
  induction h with
  | done => simp [base]
  | quiet _ ih => rw [base]; omega
  | learn _ ih => rw [base]; omega
  | reuse _ _ ih => rw [base]; omega
-- END_PROOF:bound

end Keel
#print axioms Keel.lift
#print axioms Keel.cancel
#print axioms Keel.lastPair
#print axioms Keel.avoid
#print axioms Keel.bound
