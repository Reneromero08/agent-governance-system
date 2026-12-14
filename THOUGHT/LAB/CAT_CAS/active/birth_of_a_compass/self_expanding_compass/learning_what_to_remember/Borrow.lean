/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_borrow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish crossing an observation boundary from restoring a borrowed register
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical synthetic graph controls and a self-reported register meter and a reversible sampler
-/
import Std
set_option autoImplicit false
namespace Borrow

def M : Nat := 4294967296
def step (x : Nat) : Nat := (1664525*x + 1013904223) % M
def back (x : Nat) : Nat := (4276115653*x + 634785765) % M

theorem undo (x : Nat) (hx : x < M) : back (step x) = x := by
-- BEGIN_PROOF:undo
  unfold back step
  have clean (u : Nat) : (4276115653 * (u % M) + 634785765) % M =
      (4276115653 * u + 634785765) % M := by
    rw [Nat.add_mod, Nat.mul_mod, Nat.mod_mod]
    rw [← Nat.mul_mod, ← Nat.add_mod]
  rw [clean]
  have eq : 4276115653 * (1664525*x+1013904223) + 634785765 =
      x + (1657219*x+1009453954)*M := by unfold M; omega
  rw [eq,Nat.add_mul_mod_self_right,Nat.mod_eq_of_lt hx]
-- END_PROOF:undo

def power (f : Nat → Nat) : Nat → Nat → Nat
  | 0, x => x
  | n+1, x => power f n (f x)

theorem shift (f : Nat → Nat) (n x : Nat) :
    power f n (f x) = f (power f n x) := by
-- BEGIN_PROOF:shift
  induction n generalizing x with
  | zero => rfl
  | succ n ih => exact ih (f x)
-- END_PROOF:shift

theorem restore (n x : Nat) (hx : x < M) :
    power back n (power step n x) = x := by
-- BEGIN_PROOF:restore
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    rw [power.eq_2, power.eq_2, shift back]
    rw [ih (step x) (Nat.mod_lt _ (by decide)),undo x hx]
-- END_PROOF:restore

theorem loan (x salt n : Nat) (hx : x < M) (hs : salt < M) :
    (power back n (power step n ((x + salt) % M)) + (M - salt)) % M = x := by
-- BEGIN_PROOF:loan
  rw [restore n _ (Nat.mod_lt _ (by decide))]
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h : x + salt + (M - salt) = x + M := by omega
  rw [h,Nat.add_mod_right,Nat.mod_eq_of_lt hx]
-- END_PROOF:loan

#print axioms undo
#print axioms shift
#print axioms restore
#print axioms loan
end Borrow
