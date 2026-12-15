/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Tests58

-- Keys in reverse order of acquisition. A repeated key could be tested
-- against its previous value. This identity does not assert independence.
def hits : List Nat → Nat
  | [] => 0
  | i :: xs => (if i ∈ xs then 1 else 0) + hits xs

def occupied : List Nat → Nat
  | [] => 0
  | i :: xs => (if i ∈ xs then 0 else 1) + occupied xs

theorem count (xs : List Nat) : hits xs + occupied xs = xs.length := by
-- BEGIN_PROOF:count
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    by_cases h : i ∈ xs <;> simp only [hits, occupied, List.length_cons, h, ite_true, ite_false] <;> omega
-- END_PROOF:count

theorem covered (s t a b : Nat) (h : a ∣ b) (e : s % b = t % b) :
    s % a = t % a := by
-- BEGIN_PROOF:covered
  have z := congrArg (fun k => k % a) e
  simpa only [Nat.mod_mod_of_dvd s h, Nat.mod_mod_of_dvd t h] using z
-- END_PROOF:covered

-- A fixed predictor sees one conditionally fair informative bit per step.
-- At each node it either skips or stakes everything on a predictable sign.
inductive Tree : Nat → Type
  | done : Tree 0
  | step {n : Nat} (bet : Option Bool) (neg pos : Tree n) : Tree (n+1)

def stake (bet : Option Bool) (x : Bool) (k : Nat) : Nat :=
  match bet with
  | none => k
  | some b => if x = b then 2*k else 0

theorem conserved (b : Option Bool) (k : Nat) :
    stake b false k + stake b true k = 2*k := by
-- BEGIN_PROOF:conserved
  cases b with
  | none => simp [stake, Nat.two_mul]
  | some b => cases b <;> simp [stake]
-- END_PROOF:conserved

def crossings : {n : Nat} → Tree n → Nat → Nat → Nat
  | 0, .done, k, goal => if goal ≤ k then 1 else 0
  | n+1, .step b l r, k, goal =>
    if goal ≤ k then 2^(n+1) else
      crossings l (stake b false k) goal + crossings r (stake b true k) goal

theorem anytime {n : Nat} (t : Tree n) (k goal : Nat) :
    crossings t k goal * goal ≤ k * 2^n := by
-- BEGIN_PROOF:anytime
  induction t generalizing k with
  | done =>
    by_cases h : goal ≤ k <;> simp [crossings, h]
  | @step n b l r ihl ihr =>
    by_cases h : goal ≤ k
    · simp only [crossings, h, ite_true]
      rw [Nat.mul_comm]
      exact Nat.mul_le_mul_right _ h
    · simp only [crossings, h, ite_false, Nat.add_mul]
      have left := ihl (stake b false k)
      have right := ihr (stake b true k)
      have both := Nat.add_le_add left right
      rw [← Nat.add_mul (stake b false k) (stake b true k), conserved] at both
      rw [Nat.pow_succ]
      simpa only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using both
-- END_PROOF:anytime

#print axioms count
#print axioms covered
#print axioms conserved
#print axioms anytime
end Tests58
