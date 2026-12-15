/-
FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
-/
import Std
set_option autoImplicit false
namespace Reference63

def fold16 (t : Nat) : Nat := min t (16 - t)

theorem fold16_inj_odd (b x y : Nat)
    (hb : b % 2 = 1) (hx : x < 4) (hy : y < 4)
    (h : fold16 ((4 * x + b) % 16) = fold16 ((4 * y + b) % 16)) :
    x = y := by
-- BEGIN_PROOF:fold16_inj_odd
  have ht : (4 * x + b) % 16 < 16 := Nat.mod_lt _ (by decide)
  have hu : (4 * y + b) % 16 < 16 := Nat.mod_lt _ (by decide)
  have hs : (4 * x + b) % 16 = (4 * y + b) % 16 ∨
      (4 * x + b) % 16 + (4 * y + b) % 16 = 16 := by
    unfold fold16 at h
    omega
  have hxdm := Nat.div_add_mod (4 * x + b) 16
  have hydm := Nat.div_add_mod (4 * y + b) 16
  have hbodd : b = 2 * (b / 2) + 1 := by
    have hb2 := Nat.div_add_mod b 2
    omega
  rcases hs with hs | hs <;> omega
-- END_PROOF:fold16_inj_odd

theorem even_fold16_counterexample :
    ∃ b x y : Nat,
      b % 2 = 0 ∧ x < 4 ∧ y < 4 ∧ x ≠ y ∧
      fold16 ((4 * x + b) % 16) = fold16 ((4 * y + b) % 16) := by
-- BEGIN_PROOF:even_fold16_counterexample
  refine ⟨0, 1, 3, ?_, ?_, ?_, ?_, ?_⟩ <;> decide
-- END_PROOF:even_fold16_counterexample

def separation (a b : Nat) := fold16 ((4*a + 16 - 4*b) % 16)

theorem opposite (a b : Nat) (ha : a ≤ 3) (hb : b ≤ 3) :
    separation a b = separation (3-a) (3-b) := by
-- BEGIN_PROOF:opposite
  unfold separation fold16
  omega
-- END_PROOF:opposite

def gap (d : Nat) := fold16 ((4*d + 15) % 16)

theorem resolution (x y : Nat) (hx : x < 4) (hy : y < 4) (hne : x ≠ y) :
    gap x + 2 ≤ gap y ∨ gap y + 2 ≤ gap x := by
-- BEGIN_PROOF:resolution
  unfold gap fold16
  omega
-- END_PROOF:resolution

theorem indistinguishable (c b : Int) :
    (-4*c + b) % 16 = (4*(4-c) + b) % 16 := by
-- BEGIN_PROOF:indistinguishable
  omega
-- END_PROOF:indistinguishable

theorem reference_change (a b t u k l : Int) :
    ((-4*a+t) - (-4*b+u)) % 16 =
      ((4*(k-a)+t) - (4*(l-b)+u)) % 16 ↔ k % 4 = l % 4 := by
-- BEGIN_PROOF:reference_change
  omega
-- END_PROOF:reference_change

#print axioms fold16_inj_odd
#print axioms even_fold16_counterexample
#print axioms opposite
#print axioms resolution
#print axioms indistinguishable
#print axioms reference_change
end Reference63
