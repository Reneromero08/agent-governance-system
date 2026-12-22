/-
FRAME: readout
OFF-FRAME: arbitrary current permutation with fixed calibration history
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_salvage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate calibration programs from failures of reuse
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
-/
import Std
set_option autoImplicit false

namespace Salvage

variable {S W L : Type} [DecidableEq S]

def permutes (p : S → S) : Prop :=
  (∀ i j, p i = p j → i = j) ∧ (∀ a, ∃ i, p i = a)

def exchange (a b x : S) : S :=
  if x = a then b else if x = b then a else x

theorem twice (a b x : S) : exchange a b (exchange a b x) = x := by
-- BEGIN_PROOF:twice
  by_cases h : a = b
  · subst b
    by_cases k : x = a <;> simp [exchange, k]
  · by_cases k : x = a
    · subst x
      simp [exchange, Ne.symm h]
    · by_cases l : x = b
      · subst x
        simp [exchange, k]
      · simp [exchange, k, l]
-- END_PROOF:twice

theorem reorder (p : S → S) (hp : permutes p) (a b : S) :
    permutes (fun i => exchange a b (p i)) := by
-- BEGIN_PROOF:reorder
  constructor
  · intro i j h
    apply hp.1
    have e := congrArg (exchange a b) h
    simpa only [twice] using e
  · intro x
    obtain ⟨i, hi⟩ := hp.2 (exchange a b x)
    exact ⟨i, by simp only [hi, twice]⟩
-- END_PROOF:reorder

-- word is the complete fixed transcript at a sender. label may encode
-- one desired bit or a tuple of them. p maps receivers to senders.
theorem forecast (p : S → S) (hp : permutes p) (word : S → W) (label : S → L) :
    (∀ q : S → S, permutes q → (∀ i, word (p i) = word (q i)) →
      ∀ i, label (p i) = label (q i)) ↔
    (∀ a b, word a = word b → label a = label b) := by
-- BEGIN_PROOF:forecast
  constructor
  · intro safe a b same
    obtain ⟨i, hi⟩ := hp.2 a
    have seen : ∀ j, word (p j) = word (exchange a b (p j)) := by
      intro j
      by_cases h : p j = a
      · simp [exchange, h, same]
      · by_cases k : p j = b
        · have neq : b ≠ a := fun z => h (k.trans z)
          simp [exchange, k, neq, same]
        · simp [exchange, h, k]
    have e := safe _ (reorder p hp a b) seen i
    simpa [exchange, hi] using e
  · intro separates q _ seen i
    exact separates _ _ (seen i)
-- END_PROOF:forecast

-- A fixed rule can adapt every subsequent action to the complete
-- incoming record. Earlier evidence and its random tape are parameters.
def transcript (policy : Nat → (S → List Bool) → S → Bool)
    (p : S → S) : Nat → S → List Bool
  | 0 => fun _ => []
  | n+1 => fun i => policy n (transcript policy p n) (p i) :: transcript policy p n i

omit [DecidableEq S] in
theorem adaptive (policy : Nat → (S → List Bool) → S → Bool)
    (p q : S → S) (n : Nat)
    (h : ∀ t, t < n → ∀ i, policy t (transcript policy p t) (p i) =
                          policy t (transcript policy p t) (q i)) :
    transcript policy p n = transcript policy q n := by
-- BEGIN_PROOF:adaptive
  induction n with
  | zero => rfl
  | succ n ih =>
    have prev := ih (fun t ht => h t (Nat.lt_succ_of_lt ht))
    funext i
    simp only [transcript, ← prev, h n (Nat.lt_succ_self n) i]
-- END_PROOF:adaptive

end Salvage
#print axioms Salvage.twice
#print axioms Salvage.reorder
#print axioms Salvage.forecast
#print axioms Salvage.adaptive
