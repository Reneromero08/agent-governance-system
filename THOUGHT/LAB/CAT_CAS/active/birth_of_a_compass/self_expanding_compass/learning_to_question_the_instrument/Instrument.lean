/-
FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
-/
import Std
set_option autoImplicit false
namespace Instrument64

-- b=1 permits a terminal world with both settings, b=0 requires
-- one setting. The mirror branches 1 and 3 must EACH fit o worlds.
def cap (b : Nat) : Nat → Nat
  | 0 => b
  | k+1 => 2 * cap b k + 4^k

inductive Paired (b : Nat) : Nat → Nat → Prop where
  | terminal {n : Nat} (h : n ≤ b) : Paired b 0 n
  | step {k i j o : Nat} (left : Paired b k i) (right : Paired b k j)
      (odd : o ≤ 4^k) : Paired b (k+1) (i+j+o)

theorem upper {b k n : Nat} (h : Paired b k n) : n ≤ cap b k := by
-- BEGIN_PROOF:upper
  induction h with
  | terminal h => exact h
  | step l r odd hl hr =>
    rw [cap]
    omega
-- END_PROOF:upper

theorem tight (b k : Nat) : Paired b k (cap b k) := by
-- BEGIN_PROOF:tight
  induction k with
  | zero => exact Paired.terminal (Nat.le_refl b)
  | succ k ih =>
    rw [cap,Nat.two_mul]
    exact Paired.step ih ih (Nat.le_refl _)
-- END_PROOF:tight

theorem world (n : Nat) : 2 * cap 1 n = 4^n + 2^n := by
-- BEGIN_PROOF:world
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [cap,Nat.pow_succ,Nat.pow_succ]
    omega
-- END_PROOF:world

theorem joint (n : Nat) : 2 * cap 0 n + 2^n = 4^n := by
-- BEGIN_PROOF:joint
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [cap,Nat.pow_succ,Nat.pow_succ]
    omega
-- END_PROOF:joint

theorem learned (b n : Nat) :
    cap b (n+2) + 8 * cap b n = 6 * cap b (n+1) := by
-- BEGIN_PROOF:learned
  rw [cap,cap,Nat.pow_succ]
  omega
-- END_PROOF:learned

theorem minimum :
    (cap 0 4 < 384 ∧ 384 ≤ cap 0 5) ∧
    (cap 0 6 < 3840 ∧ 3840 ≤ cap 0 7) ∧
    (cap 0 8 < 46080 ∧ 46080 ≤ cap 0 9) := by
-- BEGIN_PROOF:minimum
  decide
-- END_PROOF:minimum

def tick (n : Nat) := min (n%16) (16 - n%16)

theorem exchange (d : Nat) :
    tick (4*d + 1) = tick (4*((4-d%4)%4) + 15) := by
-- BEGIN_PROOF:exchange
  unfold tick
  omega
-- END_PROOF:exchange

theorem fixed (d : Nat) :
    tick (4*d + 1) = tick (4*d + 15) ↔ d % 2 = 0 := by
-- BEGIN_PROOF:fixed
  unfold tick
  omega
-- END_PROOF:fixed

#print axioms upper
#print axioms tight
#print axioms world
#print axioms joint
#print axioms learned
#print axioms minimum
#print axioms exchange
#print axioms fixed
end Instrument64
