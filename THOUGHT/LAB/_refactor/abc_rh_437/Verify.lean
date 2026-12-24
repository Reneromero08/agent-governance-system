import Locked
import Theorems.Abc
import Theorems.Riemann
set_option autoImplicit false
open UniqueFactorizationMonoid

theorem certifiedABC : LockedABC := by
  intro ε hε
  obtain ⟨n, hn⟩ := exists_nat_one_div_lt hε
  refine ⟨Real.exp (2 ^ 2 ^ (12 * n + 89)), Real.exp_pos _, ?_⟩
  intro a b ha hb hab
  rw [← Nat.radical_eq_prod_primeFactors]
  refine (Theorems.abc_explicit n ha hb hab rfl).trans ?_
  apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
  apply Real.rpow_le_rpow_of_exponent_le
  · exact_mod_cast Nat.radical_pos _
  · exact add_le_add_right hn.le _

theorem checkedABC : ∀ ε : ℝ, 0 < ε → ∃ K : ℝ, ∀ a b c : ℕ,
    0 < a → 0 < b → Nat.Coprime a b → a + b = c →
    (c : ℝ) ≤ K * ((radical (a*b*c) : ℕ) : ℝ) ^ (1 + ε) :=
  fun _ h => Theorems.abc h

theorem certifiedRH : LockedRH := Theorems.riemannHypothesis

#print axioms certifiedABC
#print axioms checkedABC
#print axioms certifiedRH
#print axioms AdelicModel.nonempty

theorem certifiedDirichlet : LockedDirichlet := by
  intro N inst χ s pos lt zero
  exact Theorems.generalizedRiemannHypothesis χ zero pos lt

theorem certifiedDedekind : LockedDedekind := by
  intro K field nf
  exact Theorems.extendedRiemannHypothesis_entire K

#print axioms certifiedDirichlet
#print axioms certifiedDedekind
#print axioms lockedRH_matches
#print axioms Theorems.abc
#print axioms Theorems.abc_explicit
#print axioms Theorems.abc_finite
#print axioms Theorems.abc_int
#print axioms Theorems.riemannHypothesis
#print axioms Theorems.generalizedRiemannHypothesis
#print axioms Theorems.extendedRiemannHypothesis
#print axioms Theorems.extendedRiemannHypothesis_entire
#print axioms Theorems.exists_continuation_dedekindZeta
