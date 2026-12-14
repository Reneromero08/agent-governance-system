/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
-/
import Std

set_option autoImplicit false
namespace Delay
def window (f : Nat → Int) (s : Nat) : Nat → Int
  | 0 => 0
  | n+1 => window f s n + f (s+n)

theorem shift (f : Nat → Int) (s n : Nat) :
    window f s (n+1) = f s + window f (s+1) n := by
-- BEGIN_PROOF:shift
  induction n with
  | zero => simp [window]
  | succ n ih =>
    have w : window f (s+1) (n+1) = window f (s+1) n + f (s+1+n) := rfl
    rw [window, ih, w, Int.add_assoc]
    rw [show s+(n+1) = s+1+n by omega]
-- END_PROOF:shift

theorem rolling (f : Nat → Int) (s n : Nat) :
    window f s (n+1) = f s + window f (s+1) (n+1) - f (s+1+n) := by
-- BEGIN_PROOF:rolling
  have w : window f (s+1) (n+1) = window f (s+1) n + f (s+1+n) := rfl
  rw [shift, w]
  omega
-- END_PROOF:rolling

-- h 0 is the still-hidden vote. At forecast time only h i, i > 0, is known.
def pair (h : Nat → Int) (d j : Nat) := h j * h (j+d)

theorem polarity (h : Nat → Int) (d j : Nat)
    (unit : h d * h d = 1) (stable : pair h d j = pair h d 0) :
    h d * (h j * h (j+d)) = h 0 := by
-- BEGIN_PROOF:polarity
  change h d * pair h d j = h 0
  rw [stable]
  simp only [pair,Nat.zero_add]
  rw [Int.mul_comm (h 0), ← Int.mul_assoc, unit, Int.one_mul]
-- END_PROOF:polarity

theorem coherence (h : Nat → Int) (d s n : Nat)
    (unit : h d * h d = 1)
    (stable : ∀ j, s ≤ j → j < s+n → pair h d j = pair h d 0) :
    h d * window (pair h d) s n = (n : Int) * h 0 := by
-- BEGIN_PROOF:coherence
  induction n with
  | zero => simp [window]
  | succ n ih =>
    have e := polarity h d (s+n) unit (stable (s+n) (by omega) (by omega))
    change h d * pair h d (s+n) = h 0 at e
    rw [window, Int.mul_add, ih (fun j a b => stable j a (by omega)), e]
    rw [Int.natCast_succ, Int.add_mul, Int.one_mul]
-- END_PROOF:coherence

end Delay
#print axioms Delay.shift
#print axioms Delay.rolling
#print axioms Delay.polarity
#print axioms Delay.coherence
