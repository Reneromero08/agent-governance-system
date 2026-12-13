/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
-/
import Std
set_option autoImplicit false
namespace Joint

-- Fix both three-bit payloads. a and b are the parities selected
-- from them. Each mask also selects its own high bit.
def joint (a b x y : Bool) := (a ^^ x) ^^ (b ^^ y)
def partner (a b x s : Bool) := b ^^ ((a ^^ x) ^^ s)

-- For each fixed frame and opposite payload exactly one high bit
-- on the opposite side works. Thus every frame has eight partners
-- irrespective of the sign. Both full marginal histograms coincide.
theorem right : ∀ a b x y s : Bool,
    (joint a b x y = s ↔ y = partner a b x s) := by
-- BEGIN_PROOF:right
  decide
-- END_PROOF:right

theorem left : ∀ a b x y s : Bool,
    (joint a b x y = s ↔ x = partner b a y s) := by
-- BEGIN_PROOF:left
  decide
-- END_PROOF:left

-- A wrong mask differs on some lower bit. Toggle that bit and
-- compensate on the same side's high bit when required by the true
-- mask. The truth is invariant and the wrong prediction reverses.
theorem cancel : ∀ x y t : Bool,
    ((x ^^ t) ^^ (y ^^ t)) = (x ^^ y) ∧
    ((x ^^ (!t)) ^^ (y ^^ t)) = !(x ^^ y) := by
-- BEGIN_PROOF:cancel
  decide
-- END_PROOF:cancel

-- Execute the two parity pulses, read relative phase and undo. A
-- second pass resets the temporary meter for any initial loan.
def pass (loan meter a b : Bool) : Bool × Bool :=
  let changed := (loan ^^ a) ^^ b
  ((changed ^^ b) ^^ a, (meter ^^ loan) ^^ changed)

theorem restore : ∀ loan a b : Bool,
    let m := pass loan false a b
    m = (loan, a ^^ b) ∧ pass m.1 m.2 a b = (loan, false) := by
-- BEGIN_PROOF:restore
  decide
-- END_PROOF:restore

-- A consistent filter may discard only hypotheses inconsistent
-- with the received evidence.
theorem unique (keep : Nat → Bool) (pool : List Nat) (truth winner : Nat)
    (h : truth ∈ pool) (valid : keep truth = true)
    (singleton : pool.filter keep = [winner]) : truth = winner := by
-- BEGIN_PROOF:unique
  have m : truth ∈ pool.filter keep := List.mem_filter.mpr ⟨h, valid⟩
  rw [singleton] at m
  exact List.mem_singleton.mp m
-- END_PROOF:unique

#print axioms right
#print axioms left
#print axioms cancel
#print axioms restore
#print axioms unique
end Joint
