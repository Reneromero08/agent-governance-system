/-
FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
-/
import Std
set_option autoImplicit false
namespace Phase70

-- World A with drift r and world B with drift s were identical here.
-- They can have different drifts. What can a pre-drift sign reveal?
def align (a b r s : Int) : Prop := (a+r)%4 = (b+s)%4
def bit (p : Int) : Prop := p=0 ∨ p=1

theorem sign_test (a b r s p q : Int) (h : align a b r s)
    (hp : bit p) (hq : bit q) :
    align (a+2*p) (b+2*q) r s ↔ p=q := by
-- BEGIN_PROOF:sign_test
  unfold align at *
  unfold bit at *
  omega
-- END_PROOF:sign_test

-- An unchanged reference fixes the relative offset. A second, altered
-- contact with opposite signs cannot be aligned under *any* offset pair.
theorem reference (x y a b r s u v p q : Int)
    (hx : align x y r s) (ha : align a b r s) (keep : align x y u v)
    (hp : bit p) (hq : bit q) (h : p ≠ q) :
    ¬align (a+2*p) (b+2*q) u v := by
-- BEGIN_PROOF:reference
  have agree : align a b u v := by
    unfold align at *
    omega
  exact mt (sign_test a b u v p q agree hp hq).mp h
-- END_PROOF:reference

theorem postprocess {Out : Type} (a b r s : Int) (h : align a b r s)
    (f : Int → Out) : f ((a+r)%4) = f ((b+s)%4) := by
-- BEGIN_PROOF:postprocess
  exact congrArg f h
-- END_PROOF:postprocess

theorem triangle (a b c : Int) (ha : bit a) (hb : bit b) (hc : bit c)
    (ab : a ≠ b) (bc : b ≠ c) (ca : c ≠ a) : False := by
-- BEGIN_PROOF:triangle
  unfold bit at *
  omega
-- END_PROOF:triangle

-- For any binary linear response, each demanded split has value one.
-- Folding an odd set of such equations cannot give the zero vector.
variable {V : Type}

theorem parity (add : V → V → V) (z : V) (f : V → Nat)
    (hz : f z = 0) (linear : ∀ x y, f (add x y) = (f x + f y)%2)
    (rows : List V) (ones : ∀ x ∈ rows, f x = 1) :
    f (rows.foldr add z) = rows.length%2 := by
-- BEGIN_PROOF:parity
  induction rows with
  | nil => exact hz
  | cons a tail ih =>
    have head : f a = 1 := ones a (by simp)
    have rest := ih (fun x hx => ones x (List.mem_cons_of_mem a hx))
    rw [List.foldr_cons, linear, head, rest, List.length_cons]
    omega
-- END_PROOF:parity

theorem contradiction (add : V → V → V) (z : V) (f : V → Nat)
    (hz : f z = 0) (linear : ∀ x y, f (add x y) = (f x + f y)%2)
    (rows : List V) (dep : rows.foldr add z = z) (odd : rows.length%2 = 1) :
    ¬(∀ x ∈ rows, f x = 1) := by
-- BEGIN_PROOF:contradiction
  intro all
  have eq := parity add z f hz linear rows all
  rw [dep, hz, odd] at eq
  contradiction
-- END_PROOF:contradiction

#print axioms sign_test
#print axioms reference
#print axioms postprocess
#print axioms triangle
#print axioms parity
#print axioms contradiction
end Phase70
