/-
FRAME: readout
OFF-FRAME: recovery of finite mixtures from independent groups of linked replies
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B unison_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize instruments from invisible population differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software reference, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Unison

-- Each pair gives two raw conditional means at a common frame.
abbrev Pair := Int × Int

def delta (l : List Pair) (c : Pair → Int) : Int :=
  (l.map fun p => (p.1 - p.2) * c p).sum

def gap (l : List Pair) : Int :=
  (l.map fun p => (p.1 - p.2) * (p.1 - p.2)).sum

theorem identity (l : List Pair) :
    gap l = delta l Prod.fst - delta l Prod.snd := by
-- BEGIN_PROOF:identity
  induction l with
  | nil => rfl
  | cons p ps ih =>
    simp only [gap, delta, List.map_cons, List.sum_cons, Int.mul_sub] at *
    omega
-- END_PROOF:identity

theorem positive (l : List Pair) : 0 ≤ gap l := by
-- BEGIN_PROOF:positive
  induction l with
  | nil => exact Int.le_refl _
  | cons p ps ih =>
    have square (x : Int) : 0 ≤ x*x := by
      by_cases hx : 0 ≤ x
      · exact Int.mul_nonneg hx hx
      · have hn : 0 ≤ -x := by omega
        simpa [Int.neg_mul, Int.mul_neg] using Int.mul_nonneg hn hn
    exact Int.add_nonneg (square (p.1 - p.2)) ih
-- END_PROOF:positive

theorem safe (l : List Pair) (left : delta l Prod.fst = 0)
    (right : delta l Prod.snd = 0) : ∀ p ∈ l, p.1 = p.2 := by
-- BEGIN_PROOF:safe
  have zero : gap l = 0 := by rw [identity, left, right]; rfl
  clear left right
  induction l with
  | nil => simp
  | cons a l ih =>
    have h := positive l
    have sq : 0 ≤ (a.1 - a.2) * (a.1 - a.2) := by
      simpa [gap] using positive [a]
    change (a.1 - a.2) * (a.1 - a.2) + gap l = 0 at zero
    have z : (a.1 - a.2) * (a.1 - a.2) = 0 := by omega
    intro p hp
    rcases List.mem_cons.mp hp with e | t
    · subst p
      have := Int.mul_eq_zero.mp z
      omega
    · exact ih (by omega) p t
-- END_PROOF:safe

theorem converse (l : List Pair) (same : ∀ p ∈ l, p.1 = p.2)
    (c : Pair → Int) : delta l c = 0 := by
-- BEGIN_PROOF:converse
  induction l with
  | nil => rfl
  | cons a l ih =>
    have ha := same a (by simp)
    have hl := ih (fun p h => same p (by simp [h]))
    change (a.1 - a.2) * c a + delta l c = 0
    simp [ha, hl]
-- END_PROOF:converse

#print axioms identity
#print axioms positive
#print axioms safe
#print axioms converse
end Unison
