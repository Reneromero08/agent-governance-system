/-
FRAME: readout
OFF-FRAME: normalized energy of coherent polynomial filters on the visible theta return
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error umbra_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can a measured value become necessary to construct a later distinction?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical oracle with relative readout after filtering, no physical amplification claim
-/
import Std
set_option autoImplicit false

namespace Umbra

-- If every interpolation contribution has magnitude strictly below
-- its equal share, the sum cannot reach the normalized maximum.
theorem budget (terms : List Rat) (share : Rat) (h : terms ≠ [])
    (small : ∀ x ∈ terms, x < share) :
    terms.sum < (terms.length : Rat) * share := by
-- BEGIN_PROOF:budget
  induction terms with
  | nil => contradiction
  | cons x xs ih =>
    have h1 := small x (by simp)
    simp only [List.sum_cons, List.length_cons, Rat.natCast_add]
    by_cases hz : xs = []
    · subst xs
      simp
      grind
    · have h2 := ih hz (fun t ht => small t (by simp [ht]))
      grind
-- END_PROOF:budget

-- D is the filtered mass already known. U is additional mass.
-- Writing post*(D+U)=pre*D+z avoids divisions in the checker.
theorem extension (D U z pre post tol : Rat) (d : 0 < D)
    (u : 0 ≤ U) (z0 : 0 ≤ z) (z1 : z ≤ U)
    (p0 : 0 ≤ pre) (p1 : pre ≤ 1)
    (mix : post*(D+U) = pre*D+z)
    (eps : 0 < tol) (tail : U < tol*D) :
    pre-tol < post ∧ post < pre+tol := by
-- BEGIN_PROOF:extension
  have h0 := Rat.mul_nonneg p0 u
  have h1 := Rat.mul_nonneg (show 0 ≤ 1-pre by grind) u
  have h2 := Rat.mul_nonneg (show 0 ≤ tol by grind) u
  have hd : 0 ≤ D+U := by grind
  constructor
  · apply Classical.byContradiction
    intro bad
    have h := Rat.mul_nonneg (show 0 ≤ pre-tol-post by grind) hd
    grind
  · apply Classical.byContradiction
    intro bad
    have h := Rat.mul_nonneg (show 0 ≤ post-pre-tol by grind) hd
    grind
-- END_PROOF:extension

theorem nearest (a b measured tol : Rat) (t : 0 < tol)
    (gap : a+8*tol ≤ b)
    (accuracy : a-2*tol ≤ measured ∧ measured ≤ a+2*tol) :
    measured-a < b-measured ∧ a-measured < b-measured := by
-- BEGIN_PROOF:nearest
  grind
-- END_PROOF:nearest

-- Arbitrary deterministic interactive protocols. The next question
-- can be a batch. The retained set contains every world consistent
-- with ALL earlier answers.
variable {W Q Y : Type}
def wins (ok : W → Q → Y → Prop) : Nat → (W → Prop) → Prop
  | 0, pool => ∀ a b, pool a → pool b → a = b
  | n+1, pool => ∃ q, ∀ y, wins ok n (fun w => pool w ∧ ok w q y)

theorem adversary (ok : W → Q → Y → Prop)
    (rich : Nat → (W → Prop) → Prop)
    (last : ∀ s, rich 0 s → ∃ a b, s a ∧ s b ∧ a ≠ b)
    (step : ∀ n s, rich (n+1) s → ∀ q, ∃ y, rich n (fun w => s w ∧ ok w q y))
    (n : Nat) (s : W → Prop) (h : rich n s) :
    ¬ wins ok n s := by
-- BEGIN_PROOF:adversary
  induction n generalizing s with
  | zero =>
    obtain ⟨a, b, ha, hb, hab⟩ := last s h
    intro success
    exact hab (success a b ha hb)
  | succ n ih =>
    intro success
    obtain ⟨q, rest⟩ := success
    obtain ⟨y, hr⟩ := step n s h q
    exact ih _ hr (rest y)
-- END_PROOF:adversary

end Umbra
#print axioms Umbra.budget
#print axioms Umbra.extension
#print axioms Umbra.nearest
#print axioms Umbra.adversary
