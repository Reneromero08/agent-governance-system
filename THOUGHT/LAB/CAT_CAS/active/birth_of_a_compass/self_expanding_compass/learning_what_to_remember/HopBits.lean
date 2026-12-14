/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B hop_bits.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate which bits of a reversible state affect a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four fixed synthetic families of directed graphs and a declared register meter
-/
import Std
set_option autoImplicit false
namespace HopBits

def M : Nat := 4294967296
def L : Nat := 262144
def run (m x salt : Nat) : Nat → Nat
  | 0 => (x + salt) % m
  | n+1 => (1664525 * run m x salt n + 1013904223) % m

theorem reduce (x salt n : Nat) :
    run M x salt n % L = run L (x % L) (salt % L) n := by
-- BEGIN_PROOF:reduce
  have div : L ∣ M := ⟨16384, by decide⟩
  induction n with
  | zero =>
    rw [run, run, Nat.mod_mod_of_dvd _ div, Nat.add_mod x salt L]
  | succ n ih =>
    rw [run, run, Nat.mod_mod_of_dvd _ div, ← ih]
    generalize run M x salt n = y
    symm
    rw [Nat.add_mod, Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, ← Nat.add_mod]
-- END_PROOF:reduce

theorem four (x salt n : Nat) :
    run M x salt n / 65536 % 4 = run L (x % L) (salt % L) n / 65536 % 4 := by
-- BEGIN_PROOF:four
  rw [← reduce, show L = 65536*4 from rfl, Nat.mod_mul_right_div_self, Nat.mod_mod]
-- END_PROOF:four

theorem reverse (x : Nat) (hx : x < L) :
    (4276115653 * ((1664525*x+1013904223) % L) + 634785765) % L = x := by
-- BEGIN_PROOF:reverse
  have clean (u : Nat) : (4276115653 * (u % L) + 634785765) % L =
      (4276115653 * u + 634785765) % L := by
    rw [Nat.add_mod, Nat.mul_mod, Nat.mod_mod]
    rw [← Nat.mul_mod, ← Nat.add_mod]
  rw [clean]
  have eq : 4276115653 * (1664525*x+1013904223) + 634785765 =
      x + ((1657219*x+1009453954)*16384)*L := by unfold L; omega
  rw [eq,Nat.add_mul_mod_self_right,Nat.mod_eq_of_lt hx]
-- END_PROOF:reverse

theorem three :
    run M 0 0 1 / 65536 % 3 ≠ run M 524288 0 1 / 65536 % 3 := by
-- BEGIN_PROOF:three
  decide
-- END_PROOF:three

#print axioms reduce
#print axioms four
#print axioms reverse
#print axioms three
end HopBits
