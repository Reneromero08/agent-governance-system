/-
FRAME: readout
OFF-FRAME: exact aggregate diagnosis and repair of anonymous binary channels
CARRIER: catalytic_tape
REPRO: python3 -B audit_canopy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, pricing and reusing self-generated count programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Canopy

def Box : Nat → Type
  | 0 => Unit
  | n+1 => Bool × Box n

def balanced : (n : Nat) → (Box n → Int) → Prop
  | 0, _ => True
  | n+1, f => (∀ x : Box n, f (false,x) + f (true,x) = 0) ∧
      balanced n (fun x => f (false,x)) ∧ balanced n (fun x => f (true,x))

def volume : (n : Nat) → (Box n → Int) → Nat
  | 0, f => (f ()).natAbs
  | n+1, f => volume n (fun x => f (false,x)) + volume n (fun x => f (true,x))

def origin : (n : Nat) → Box n
  | 0 => ()
  | n+1 => (false, origin n)

theorem spread (n : Nat) (f : Box n → Int) (h : balanced n f)
    (w : ∃ x, f x ≠ 0) : f (origin n) ≠ 0 ∧ 2^n ≤ volume n f := by
-- BEGIN_PROOF:spread
  induction n with
  | zero =>
    obtain ⟨x,hx⟩ := w
    cases x
    simp only [volume, origin, Nat.pow_zero]
    exact ⟨hx, Int.natAbs_pos.mpr hx⟩
  | succ n ih =>
    obtain ⟨line,lo,hi⟩ := h
    obtain ⟨⟨b,x⟩,hx⟩ := w
    have e := line x
    have a : f (false,x) ≠ 0 := by cases b <;> omega
    have c : f (true,x) ≠ 0 := by cases b <;> omega
    have l := ih _ lo ⟨x,a⟩
    have r := ih _ hi ⟨x,c⟩
    refine ⟨l.1, ?_⟩
    rw [volume, Nat.pow_succ]
    omega
-- END_PROOF:spread

theorem threshold (n : Nat) (f : Box n → Int) (h : balanced n f)
    (w : ∃ x, f x ≠ 0) (cap : volume n f ≤ 4*16) : n ≤ 6 := by
-- BEGIN_PROOF:threshold
  have m := (spread n f h w).2
  apply Nat.le_of_not_lt
  intro hn
  have le : 2^7 ≤ (2:Nat)^n := Nat.pow_le_pow_right (by decide) hn
  omega
-- END_PROOF:threshold

theorem distinguish (n : Nat) (f : Box n → Int) (h : balanced n f)
    (w : ∃ x, f x ≠ 0) (ones : Box n) (sym : f ones = f (origin n)) :
    f (origin n) + f ones ≠ 0 := by
-- BEGIN_PROOF:distinguish
  have nz := (spread n f h w).1
  omega
-- END_PROOF:distinguish

end Canopy
#print axioms Canopy.spread
#print axioms Canopy.threshold
#print axioms Canopy.distinguish
