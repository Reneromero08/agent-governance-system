/-
Anytime evidence budgets on the binary vote tree and a reversal obstruction.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Stopping.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 3000000

namespace Stopping

-- Starting with a = b = d = 1, the two ratios are a/d and b/d.
-- On either vote double d and triple just the winning numerator.
abbrev answer (a b d : Nat) := 200*d <= a \/ 200*d <= b
abbrev weak (a b d : Nat) := 100*a <= d /\ 100*b <= d

-- Number of fair binary paths of remaining length r that issue an answer.
-- Count every unused suffix at first passage.
def answers : Nat -> Nat -> Nat -> Nat -> Nat
  | 0, a, b, d => if answer a b d then 1 else 0
  | r+1, a, b, d =>
    if answer a b d then 2^(r+1)
    else if weak a b d then 0
    else answers r (3*a) b (2*d) + answers r a (3*b) (2*d)

theorem mass (r a b d : Nat) : 200*d*answers r a b d <= (a+b)*2^r := by
-- BEGIN_PROOF:mass
  induction r generalizing a b d with
  | zero =>
    rw [answers]
    split <;> unfold answer at * <;> simp <;> omega
  | succ r ih =>
    rw [answers]
    split
    . apply Nat.mul_le_mul_right
      unfold answer at *
      omega
    . split
      . simp
      . have l := ih (3*a) b (2*d)
        have t := ih a (3*b) (2*d)
        rw [Nat.pow_succ, <- Nat.mul_assoc (a+b)]
        simp only [Nat.add_mul, Nat.mul_add, Nat.mul_assoc 3,
                   Nat.mul_assoc 200, Nat.mul_assoc 2] at l t |-
        omega
-- END_PROOF:mass

theorem fair (r : Nat) : 100 * answers r 1 1 1 <= 2^r := by
-- BEGIN_PROOF:fair
  have h := mass r 1 1 1
  omega
-- END_PROOF:fair

-- At design reliability 3/4 for A, count each A vote with multiplicity
-- three. Cap abstentions are excluded. All paths have total mass 4^r.
def declines : Nat -> Nat -> Nat -> Nat -> Nat
  | 0, a, b, d => if answer a b d then 0 else if weak a b d then 1 else 0
  | r+1, a, b, d =>
    if answer a b d then 0
    else if weak a b d then 4^(r+1)
    else 3*declines r (3*a) b (2*d) + declines r a (3*b) (2*d)

theorem decline_mass (r a b d : Nat) : 100*a*declines r a b d <= d*4^r := by
  induction r generalizing a b d with
  | zero =>
    rw [declines]
    split
    . simp
    . split
      . unfold weak at *
        simp
        omega
      . simp
  | succ r ih =>
    rw [declines]
    split
    . simp
    . split
      . apply Nat.mul_le_mul_right
        unfold weak at *
        omega
      . have l := ih (3*a) b (2*d)
        have t := ih a (3*b) (2*d)
        rw [Nat.pow_succ, <- Nat.mul_assoc d, Nat.mul_add, Nat.mul_left_comm (100*a) 3]
        simp only [Nat.mul_assoc 3, Nat.mul_assoc 100, Nat.mul_assoc 2] at l t |-
        omega

theorem reliable (r : Nat) : 100 * declines r 1 1 1 <= 4^r := by
  have h := decline_mass r 1 1 1
  omega

abbrev Point := Prod Bool (Prod Bool (Prod Bool Bool))
def odd : Point -> Bool := fun (a,b,c,d) => a ^^ b ^^ c ^^ d
def opp : Point -> Point := fun (a,b,c,d) => (!a,!b,!c,!d)
def flip (x : Point) := if odd x then opp x else x

theorem partner : forall a b c d : Bool, let x : Point := (a,b,c,d)
    flip (flip x) = x /\ odd (flip x) = odd x /\ flip (opp x) = opp (flip x) /\
    (odd x = false -> flip x = x) /\ (odd x = true -> (flip x).1 = !a) := by
  decide +kernel

-- A common observation with opposite correct readings forces an error
-- in exactly one of the two worlds whenever an answer is issued.
theorem indistinguishable {T : Type} (policy : T -> Option Bool)
    (l r : T) (same : l = r) (truth : Bool) :
    policy l = none \/ (policy l = some truth /\ Ne (policy r) (some (!truth))) \/
    (Ne (policy l) (some truth) /\ policy r = some (!truth)) := by
  subst r
  cases policy l with
  | none => exact Or.inl rfl
  | some b => cases b <;> cases truth <;> decide

end Stopping

#print axioms Stopping.mass
#print axioms Stopping.fair
#print axioms Stopping.decline_mass
#print axioms Stopping.reliable
#print axioms Stopping.partner
#print axioms Stopping.indistinguishable
