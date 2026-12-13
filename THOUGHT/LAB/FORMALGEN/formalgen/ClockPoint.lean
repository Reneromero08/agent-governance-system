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

-- Arm A starts in |0⟩. Its eight gates act trivially on the record.
-- For diagonal records, trace distance is half the L1 distance.
def clockInitial : List Rat := [1,0,0,0,0,0,0,0]

def eh07Loop (globalBits residual disturbance preBits : Rat) : Prop :=
  let final := (List.range 8).foldl (fun state _ => id state) clockInitial
  globalBits = 0 ∧ residual = 0 ∧
  disturbance * 2 = (List.zipWith (fun x y => max (x-y) (y-x)) final clockInitial).sum ∧
  final = clockInitial ∧ preBits = 0

-- Arm B writes labels 0 through 7. Starting at label zero, seven
-- transitions complete the prefix. Compare its normalized coefficients
-- with the directly conditioned state, tick by tick.
def eh07Write (disturbance preBits fidelity bits : Rat) : Prop :=
  let labels := List.range 8
  disturbance = 0 ∧ preBits = 0 ∧ labels.Nodup ∧
  bits.den = 1 ∧ 0 ≤ bits ∧ 2 ^ bits.num.toNat = labels.length ∧
  ∀ t : Fin 8, labels[t.val]? = some t.val ∧
    (∀ u : Fin 8, (if t = u then 1 else 0 : Rat) = 2 * clockNorm * clockSlice t u) ∧
    fidelity = (2 * clockNorm * clockSlice t t)^2

end FormalGen.Point
