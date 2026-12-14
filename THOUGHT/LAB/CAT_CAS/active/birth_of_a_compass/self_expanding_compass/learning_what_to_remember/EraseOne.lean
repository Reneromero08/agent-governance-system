/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize uniqueness by studying the inherited sensor model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
-/
import Std
set_option autoImplicit false
namespace EraseOne

-- A fixed device yields an upper set U and positive hit requirements.
-- Include a hit on the universe for a nonempty support.
variable {I H : Type}
def fits (U : I -> Prop) (hit : H -> I -> Prop) (s : I -> Prop) : Prop :=
  (forall i, s i -> U i) /\ (forall j, exists i, s i /\ hit j i)

def erase (U : I -> Prop) (i : I) := fun x => U x /\ x ≠ i

theorem maximal (U : I -> Prop) (hit : H -> I -> Prop)
    (s : I -> Prop) (ok : fits U hit s) :
    fits U hit U := by
-- BEGIN_PROOF:maximal
  refine And.intro (fun _ h => h) ?_
  intro j
  obtain ⟨i, a, b⟩ := ok.2 j
  exact ⟨i, ok.1 i a, b⟩
-- END_PROOF:maximal

theorem alternate (U : I -> Prop) (hit : H -> I -> Prop)
    (s : I -> Prop) (ok : fits U hit s) (a : I) (absent : ¬ s a) :
    fits U hit (erase U a) := by
-- BEGIN_PROOF:alternate
  refine And.intro (fun _ h => h.1) ?_
  intro j
  obtain ⟨i, member, observe⟩ := ok.2 j
  have distinct : i ≠ a := fun h => absent (h ▸ member)
  exact ⟨i, ⟨ok.1 i member, distinct⟩, observe⟩
-- END_PROOF:alternate

theorem unique (U : I -> Prop) (hit : H -> I -> Prop)
    (denied : forall i, U i -> ¬ fits U hit (erase U i))
    (s : I -> Prop) [DecidablePred s] (ok : fits U hit s) :
    forall i, s i <-> U i := by
-- BEGIN_PROOF:unique
  intro i
  refine Iff.intro (ok.1 i) ?_
  intro h
  exact if t : s i then t else False.elim (denied i h (alternate U hit s ok i t))
-- END_PROOF:unique

theorem necessary (U : I -> Prop) (hit : H -> I -> Prop)
    (only : forall s, fits U hit s -> forall i, s i <-> U i) :
    forall i, U i -> ¬ fits U hit (erase U i) := by
-- BEGIN_PROOF:necessary
  intro i live right
  have h := (only _ right i).mpr live
  exact h.2 rfl
-- END_PROOF:necessary

#print axioms maximal
#print axioms alternate
#print axioms unique
#print axioms necessary
end EraseOne
