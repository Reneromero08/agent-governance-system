/-
FRAME: readout
OFF-FRAME: anonymous aggregate readings of archived image and source data
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B wicker_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning an experimental language by reusing prediction errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Wicker
-- The other twelve inputs are fixed. Any three-input predicate on the
-- original sixteen misses at least one of these four coordinates.
theorem blind (v0 v1 v2 v3 v4 v5 v6 v7 v8 v9 v10 v11 v12 v13 v14 v15 : Nat)
    (omitted : (v0 = v1 ∧ v2 = v3 ∧ v4 = v5 ∧ v6 = v7 ∧ v8 = v9 ∧ v10 = v11 ∧ v12 = v13 ∧ v14 = v15) ∨
     (v0 = v2 ∧ v1 = v3 ∧ v4 = v6 ∧ v5 = v7 ∧ v8 = v10 ∧ v9 = v11 ∧ v12 = v14 ∧ v13 = v15) ∨
     (v0 = v4 ∧ v1 = v5 ∧ v2 = v6 ∧ v3 = v7 ∧ v8 = v12 ∧ v9 = v13 ∧ v10 = v14 ∧ v11 = v15) ∨
     (v0 = v8 ∧ v1 = v9 ∧ v2 = v10 ∧ v3 = v11 ∧ v4 = v12 ∧ v5 = v13 ∧ v6 = v14 ∧ v7 = v15)) :
    (v0 + v3 + v5 + v6 + v9 + v10 + v12 + v15) = (v1 + v2 + v4 + v7 + v8 + v11 + v13 + v14) := by
-- BEGIN_PROOF:blind
  rcases omitted with h | h | h | h <;> omega
-- END_PROOF:blind

def err (n : Nat) : Nat :=
  let x0 := n % 2
  let x1 := (n / 2) % 2
  let x2 := (n / 4) % 2
  let x3 := (n / 8) % 2
  let earlier := (x2 + x0 * x1) % 2
  (x3 + x0 + earlier) % 2

theorem sees : (err 1 + err 2 + err 4 + err 7 + err 8 + err 11 + err 13 + err 14) =
    (err 0 + err 3 + err 5 + err 6 + err 9 + err 10 + err 12 + err 15) + 4 := by
-- BEGIN_PROOF:sees
  decide
-- END_PROOF:sees
end Wicker
#print axioms Wicker.blind
#print axioms Wicker.sees
