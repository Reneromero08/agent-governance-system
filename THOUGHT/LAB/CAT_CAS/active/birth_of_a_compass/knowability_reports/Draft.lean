/-
FRAME: readout
OFF-FRAME: lossless byte retrieval by batched prefix verification
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error draft_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn an experimental search program from its own rejected branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline byte-stream verification, no inference speed or hardware claim
-/
import Std
set_option autoImplicit false

namespace Draft

-- If an offered child were still possible beyond the reply, its
-- selected parent would already have earned one more byte.
theorem revealed (parent hit horizon : Nat)
    (selectedMatch : parent ≤ hit) (offered : parent + 1 ≤ horizon) :
    parent + 1 ≤ min horizon (hit + 1) := by
-- BEGIN_PROOF:revealed
  omega
-- END_PROOF:revealed

-- V(i) is any continuation cost along the actual path, clipped at terminal.
theorem telescope (V : Nat → Rat) (hits : Nat) :
    ((List.range hits).map (fun i => V (i+1) - V (i+2))).sum =
    V 1 - V (hits+1) := by
-- BEGIN_PROOF:telescope
  induction hits with
  | zero => simp; grind
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
    grind
-- END_PROOF:telescope

-- Two disjoint continuations each need K hits for a single remaining call.
-- K available slots cannot supply both. Costs include the first query.
theorem gap (K x y a b c : Nat) (pos : 0 < K) (cap : x+y ≤ K)
    (high : 2 ≤ a) (low0 : 2 ≤ b) (low1 : 2 ≤ c)
    (finish0 : b = 2 → K ≤ x) (finish1 : c = 2 → K ≤ y) :
    3*2+2+2 < 3*a+b+c := by
-- BEGIN_PROOF:gap
  omega
-- END_PROOF:gap

-- If a receipt log recovers the entire input, every other deterministic
-- experiment on that same input factors through the log.
theorem simulate {World Log Trace : Type} (observe : World → Log)
    (recover : Log → World) (complete : ∀ w, recover (observe w) = w)
    (experiment : World → Trace) :
    ∃ replay : Log → Trace, ∀ w, replay (observe w) = experiment w := by
-- BEGIN_PROOF:simulate
  exact ⟨fun log => experiment (recover log), fun w => congrArg experiment (complete w)⟩
-- END_PROOF:simulate

end Draft
#print axioms Draft.simulate
#print axioms Draft.revealed
#print axioms Draft.telescope
#print axioms Draft.gap
