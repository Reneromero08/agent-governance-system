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
namespace Budget58

inductive Strategy : Nat → Type
  | stop {d : Nat} (answer : Bool) : Strategy d
  | ask {d : Nat} (date : Nat) (no yes : Strategy d) : Strategy (d+1)

def dates : {d : Nat} → Strategy d → List Nat
  | _, .stop _ => []
  | _, .ask t l r => t :: (dates l ++ dates r)

def report : {d : Nat} → Strategy d → (Nat → Bool) → Bool
  | _, .stop answer, _ => answer
  | _, .ask t l r, x => if x t then report r x else report l x

theorem size {d : Nat} (s : Strategy d) : (dates s).length < 2^d := by
-- BEGIN_PROOF:size
  induction s with
  | @stop d answer =>
    simp only [dates, List.length_nil]
    exact Nat.pow_pos (by decide)
  | @ask d t l r hl hr =>
    simp only [dates, List.length_cons, List.length_append, Nat.pow_succ]
    omega
-- END_PROOF:size

theorem agrees {d : Nat} (s : Strategy d) (x y : Nat → Bool)
    (same : ∀ t ∈ dates s, x t = y t) : report s x = report s y := by
-- BEGIN_PROOF:agrees
  induction s with
  | stop answer => rfl
  | ask t l r hl hr =>
    have point := same t (by simp [dates])
    have left := hl (fun u hu => same u (by simp [dates, hu]))
    have right := hr (fun u hu => same u (by simp [dates, hu]))
    simp only [report, point, left, right]
-- END_PROOF:agrees

-- If any list of fewer than m fixed dates leaves some pair of opposite
-- answers indistinguishable, a correct adaptive tree must have 2^d > m.
theorem budget {d m : Nat} (s : Strategy d) (A B : (Nat → Bool) → Prop)
    (left : ∀ x, A x → report s x = false) (right : ∀ y, B y → report s y = true)
    (hard : ∀ ts : List Nat, (∀ t ∈ ts, t ∈ dates s) → ts.length < m →
      ∃ x y, A x ∧ B y ∧ ∀ t ∈ ts, x t = y t) : m < 2^d := by
-- BEGIN_PROOF:budget
  have lim := size s
  by_cases h : (dates s).length < m
  · obtain ⟨x, y, ha, hb, he⟩ := hard (dates s) (fun _ ht => ht) h
    have eq := agrees s x y he
    rw [left x ha, right y hb] at eq
    contradiction
  · omega
-- END_PROOF:budget

theorem bounds (d : Nat) :
    (447 < 2^d → 9 ≤ d) ∧ (1023 < 2^d → 10 ≤ d) := by
-- BEGIN_PROOF:bounds
  constructor
  · intro h
    by_cases e : d ≤ 8
    · have j : (2:Nat)^d ≤ 2^8 := Nat.pow_le_pow_right (by decide) e
      omega
    · omega
  · intro h
    by_cases e : d ≤ 9
    · have j : (2:Nat)^d ≤ 2^9 := Nat.pow_le_pow_right (by decide) e
      omega
    · omega
-- END_PROOF:bounds

#print axioms size
#print axioms agrees
#print axioms budget
#print axioms bounds
end Budget58
