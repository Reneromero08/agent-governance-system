import Std
set_option autoImplicit false
namespace FormalGen.Point

-- EH-07 uses the uniform history (1/√8) ∑ᵤ |u⟩ |ψᵤ⟩ of eight unit kets.
-- The coefficient of |ψᵤ⟩ in the slice ⟨t|history⟩ is √2 times this
-- rational. Orthogonality is required only of the clock labels.
def clockSlice (t u : Fin 8) : Rat :=
  if t = u then 1/4 else 0

-- Each slice has a single nonzero term. Its squared norm is twice
-- the square of the diagonal coefficient.
def clockProb (t : Fin 8) : Rat := 2 * clockSlice t t ^ 2

-- The inverse norm is √2 times this coefficient.
def clockNorm : Rat := 2

def eh07Point (globalBits residual fidelity recordBits ticks : Rat) : Prop :=
  globalBits = 0 ∧ residual = 0 ∧ ticks = 8 ∧
  (List.ofFn clockProb).sum = 1 ∧
  -- The complete measured prefix includes all eight equiprobable labels.
  0 ≤ recordBits ∧ recordBits.den = 1 ∧ 2 ^ recordBits.num.toNat = ticks ∧
  ∀ t : Fin 8,
    let p := clockProb t
    -- Normalization multiplies the slice by 2√2. Compare all eight
    -- coefficients with the sequential state, including off-diagonal zeros.
    0 < p ∧ ticks * p = 1 ∧ 2 * clockNorm^2 * p = 1 ∧
    (∀ u : Fin 8, 2 * clockNorm * clockSlice t u = if t = u then 1 else 0) ∧
    fidelity = (2 * clockNorm * clockSlice t t)^2

end FormalGen.Point
