import Mathlib
set_option autoImplicit false

def LockedABC : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ K : ℝ, 0 < K ∧
    ∀ a b : ℕ, 0 < a → 0 < b → Nat.Coprime a b →
    ((a + b : ℕ) : ℝ) ≤
      K * ((∏ p ∈ (a * b * (a + b)).primeFactors, p : ℕ) : ℝ) ^ (1 + ε)

def LockedRH : Prop :=
  ∀ s : ℂ, riemannZeta s = 0 → (¬ ∃ n : ℕ, s = -2 * (n + 1)) → s ≠ 1 → s.re = 1 / 2

theorem lockedRH_matches : LockedRH = _root_.RiemannHypothesis := rfl

def LockedDirichlet : Prop :=
  ∀ (N : ℕ) [NeZero N] (χ : DirichletCharacter ℂ N) (s : ℂ),
    0 < s.re → s.re < 1 → χ.LFunction s = 0 → s.re = 1 / 2

def LockedDedekind : Prop :=
  ∀ (K : Type) [Field K] [NumberField K], ∃ Z : ℂ → ℂ,
    Differentiable ℂ Z ∧
    (∀ s : ℂ, 1 < s.re → Z s = (s - 1) * NumberField.dedekindZeta K s) ∧
    ∀ s : ℂ, 0 < s.re → Z s = 0 → s.re = 1 / 2
