/-
FRAME: readout
OFF-FRAME: anonymous broadcast between nodes of two relabeled Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B grove_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering new relational measurements for cross-frame transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Grove

-- A state represents an entire labeled branch. The time-dependent
-- deterministic update may include the common public information.
def run {S : Type} (init : S) (next : Nat → S → Bool → S)
    (incoming : Nat → Bool) : Nat → S
  | 0 => init
  | n+1 => next n (run init next incoming n) (incoming n)

-- Two identical branches whose inputs always match the default
-- cannot finish distinct. Therefore at most one copy can be uncharged.
theorem atMostOne {S : Type} (init : S) (next : Nat → S → Bool → S)
    (a b base : Nat → Bool) (n : Nat)
    (left : ∀ t, t < n → a t = base t)
    (right : ∀ t, t < n → b t = base t) :
    run init next a n = run init next b n := by
-- BEGIN_PROOF:atMostOne
  induction n with
  | zero => rfl
  | succ n ih =>
    have prior := ih (fun t h => left t (by omega)) (fun t h => right t (by omega))
    simp only [run, prior, left n (by omega), right n (by omega)]
-- END_PROOF:atMostOne

-- Rank zero stays dark. Each other occurrence pulses once, at its rank.
def pulse (rank t : Nat) : Bool := decide (rank = t+1)

theorem distinguish (r i j : Nat) (hi : i < r) (hj : j < r)
    (same : ∀ t, t+1 < r → pulse i t = pulse j t) : i = j := by
-- BEGIN_PROOF:distinguish
  by_cases h : i = 0
  · by_cases k : j = 0
    · omega
    have s := same (j-1) (by omega)
    have e : j-1+1 = j := by omega
    simp [pulse,e,h,Ne.symm k] at s
  have s := same (i-1) (by omega)
  have e : i-1+1 = i := by omega
  simp [pulse,e] at s
  exact s.symm
-- END_PROOF:distinguish

theorem once (i s t : Nat) (a : pulse i s = true) (b : pulse i t = true) :
    s = t := by
-- BEGIN_PROOF:once
  simp only [pulse, decide_eq_true_eq] at a b
  omega
-- END_PROOF:once
#print axioms atMostOne
#print axioms distinguish
#print axioms once
end Grove
