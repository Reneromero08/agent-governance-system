/- A single perturbation that defeats both decoders.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh receipt255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace WindowMenu

-- On each attempted packet the decoder can choose either of two
-- estimates after seeing all its samples. Each accepts at most one
-- of three permitted steps. Hence a common failure always exists.
theorem common {ι : Type} (a b c : ι) (ab : a ≠ b) (bc : b ≠ c) (ac : a ≠ c)
    (P Q : ι → Prop)
    (p : ∀ i j, P i → P j → i = j)
    (q : ∀ i j, Q i → Q j → i = j) :
    ∃ i, (i = a ∨ i = b ∨ i = c) ∧ ¬P i ∧ ¬Q i := by
-- BEGIN_PROOF:common
  by_cases ha : P a ∨ Q a
  · by_cases hb : P b ∨ Q b
    · refine ⟨c, .inr (.inr rfl), ?_, ?_⟩
      · intro hc
        rcases ha with h|h
        · exact ac (p a c h hc)
        rcases hb with k|k
        · exact bc (p b c k hc)
        · exact ab (q a b h k)
      · intro hc
        rcases ha with h|h
        · rcases hb with k|k
          · exact ab (p a b h k)
          · exact bc (q b c k hc)
        · exact ac (q a c h hc)
    · exact ⟨b, .inr (.inl rfl), fun h => hb (.inl h), fun h => hb (.inr h)⟩
  · exact ⟨a, .inl rfl, fun h => ha (.inl h), fun h => ha (.inr h)⟩
-- END_PROOF:common

-- Work in 1e-12 ticks. Either sign of slope is allowed.
theorem unique {ι : Type} (f : ι → Int) (target : Int)
    (gap : ∀ i j, i ≠ j → f i + 60000000000 < f j ∨ f j + 60000000000 < f i)
    (i j : ι)
    (p : target - 30000000000 ≤ f i ∧ f i ≤ target + 30000000000)
    (q : target - 30000000000 ≤ f j ∧ f j ≤ target + 30000000000) : i = j := by
-- BEGIN_PROOF:unique
  by_cases h : i = j
  · exact h
  · have := gap i j h
    omega
-- END_PROOF:unique

theorem bill (additional hard packets : Nat)
    (a : 6 ≤ additional) (b : 2*5 ≤ hard) (c : 76 + 6 + 2 ≤ packets) :
    24560 ≤ 1535*(additional + hard) ∧ 128940 ≤ 1535*packets := by
-- BEGIN_PROOF:bill
  omega
-- END_PROOF:bill
end WindowMenu

#print axioms WindowMenu.common
#print axioms WindowMenu.unique
#print axioms WindowMenu.bill
