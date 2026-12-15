/-
FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Local55

-- Signs below already have their alternating orientation removed.
-- localOK j incorporates all probes in j for a particular alteration.
-- clean j says they agree without an alteration.
def clean (r : Nat → Nat → Option Bool) (j : Nat) : Prop :=
  ∀ s t b c, r j s = some b → r j t = some c → b = c

def localOK (r : Nat → Nat → Option Bool) (f : Nat → Bool) (j : Nat) : Prop :=
  ∀ s t b c, r j s = some b → r j t = some c →
    Bool.xor (f s) b = Bool.xor (f t) c

def live (r : Nat → Nat → Option Bool) (f : Nat → Bool) (k : Nat) : Prop :=
  ∀ j, localOK r (fun t => if j = k then f t else false) j

theorem split (u v b c : Bool) :
    (Bool.xor u b = Bool.xor v c) ↔ (Bool.xor u v = Bool.xor b c) := by
-- BEGIN_PROOF:split
  cases u <;> cases v <;> cases b <;> cases c <;> decide
-- END_PROOF:split

theorem factor (r : Nat → Nat → Option Bool) (f : Nat → Bool) (k : Nat) :
    live r f k ↔ localOK r f k ∧ ∀ j, j ≠ k → clean r j := by
-- BEGIN_PROOF:factor
  constructor
  · intro h
    constructor
    · simpa [localOK] using h k
    · intro j hj
      simpa [clean,localOK,hj] using h j
  · rintro ⟨ok,pure⟩ j
    by_cases hj : j = k
    · subst j
      simpa [localOK] using ok
    · simpa [clean,localOK,hj] using pure j hj
-- END_PROOF:factor

theorem forced (r : Nat → Nat → Option Bool) (f : Nat → Bool) (k j : Nat)
    (h : live r f k) (bad : ¬clean r j) : j = k := by
-- BEGIN_PROOF:forced
  apply Classical.byContradiction
  intro neq
  exact bad (((factor r f k).mp h).2 j neq)
-- END_PROOF:forced

theorem blocked (r : Nat → Nat → Option Bool) (i j : Nat)
    (left : ¬clean r i) (right : ¬clean r j) (distinct : i ≠ j) :
    ¬∃ f k, live r f k := by
-- BEGIN_PROOF:blocked
  rintro ⟨f,k,h⟩
  exact distinct ((forced r f k i h left).trans (forced r f k j h right).symm)
-- END_PROOF:blocked

#print axioms split
#print axioms factor
#print axioms forced
#print axioms blocked
end Local55
