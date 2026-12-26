/-
The first full return is a test for a usable local step.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_pulse.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
-/
import Sweep

namespace Pulse
open Measurement

variable {m g t a b x : Nat}

def Full (m g : Nat) : Prop :=
  (∀ d, 0 < d → d < m → ¬ m ∣ d*g) ∧ m ∣ m*g

-- Any earlier return would also occur at the positive remainder.
theorem fullCycle (positive : 0 < m) :
    Full m g ↔ ∀ t, (m ∣ t*g ↔ m ∣ t) := by
  constructor
  · intro h t
    constructor
    · intro hit
      have total : m ∣ t%m*g + m*(t/m*g) := by
        rw [← Nat.mul_assoc,← Nat.add_mul,Nat.mod_add_div]
        exact hit
      have rest := (Nat.dvd_add_left (Nat.dvd_mul_right m (t/m*g))).mp total
      apply Nat.dvd_of_mod_eq_zero
      apply Nat.eq_zero_of_not_pos
      exact fun pos => h.1 _ pos (Nat.mod_lt t positive) rest
    intro hit
    exact Nat.dvd_trans hit (Nat.dvd_mul_right _ _)
  intro h
  refine ⟨?_,Nat.dvd_mul_right _ _⟩
  intro d pos lt hit
  exact (Nat.not_le.mpr lt) (Nat.le_of_dvd pos ((h d).mp hit))

-- Test the return on the actual anchored preparation. This holds for
-- any command effect, including zero and other short cycles.
theorem anchor (co : m.Coprime a) (hit : m ∣ b+x*a) (t g : Nat) :
    m ∣ b + t*g*a + x*a ↔ m ∣ t*g := compareRoot co hit

theorem transfer (positive : 0 < m) (co : m.Coprime a) (hit : m ∣ b+x*a)
    (period : Full m g) (t : Nat) :
    m ∣ b + t*g*a + x*a ↔ m ∣ b + t*a + x*a := by
  rw [anchor co hit, (fullCycle positive).mp period, compareRoot co hit]

theorem available (positive : 0 < m) (law : Nat → Nat) (covers : ∃ j, j < m ∧ law j = 1) :
    ∃ j, j < m ∧ Full m (law j) := by
  obtain ⟨j,lt,eq⟩ := covers
  exact ⟨j,lt,(fullCycle positive).mpr (fun t => by simp [eq])⟩

#print axioms fullCycle
#print axioms anchor
#print axioms transfer
#print axioms available

end Pulse
