/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
-/
import Std
set_option autoImplicit false
namespace Economy

theorem suppress (b x z : Bool) :
    (x && z && xor (!b) (!b)) = false := by
-- BEGIN_PROOF:suppress
  cases b <;> simp
-- END_PROOF:suppress

theorem readLower (b x z : Bool) :
    xor (x && z && xor b (!b)) (x && (!z) && xor b (!b)) = x := by
-- BEGIN_PROOF:readLower
  cases b <;> cases x <;> cases z <;> rfl
-- END_PROOF:readLower

theorem billDigits {a b d e : Nat} (hd : d < 2) (he : e < 2)
    (h : 4*a+d = 4*b+e) : a = b ∧ d = e := by
-- BEGIN_PROOF:billDigits
  omega
-- END_PROOF:billDigits

def costs (jobs : List (Nat × Nat)) (f : Nat × Nat → Nat) := (jobs.map f).sum

theorem priceBarrier (base width : Nat) (jobs : List (Nat × Nat))
    (range : ∀ p ∈ jobs, p.1 ≤ base + width ∧ base ≤ p.2)
    (budget : jobs.length * width < base)
    (fee : Nat) (billed : base ≤ fee) :
    costs jobs Prod.fst < costs jobs Prod.snd + fee := by
-- BEGIN_PROOF:priceBarrier
  have upper : costs jobs Prod.fst ≤ costs jobs Prod.snd + jobs.length * width := by
    clear budget
    induction jobs with
    | nil => simp [costs]
    | cons p ps ih =>
      have h := range p (by simp)
      have t := ih (fun q hq => range q (List.mem_cons_of_mem p hq))
      simp only [costs, List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul,
                 Nat.one_mul] at t ⊢
      omega
  omega
-- END_PROOF:priceBarrier

#print axioms suppress
#print axioms readLower
#print axioms billDigits
#print axioms priceBarrier
end Economy
