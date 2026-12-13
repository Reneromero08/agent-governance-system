import Std
set_option autoImplicit false
namespace FormalGen.Point

-- EH-01. Index the two clean and six dirty qubits by (a,b,c) in
-- 4 × 16 × 4. Swap the clean register with the last two dirty bits.
-- Diagonal weights are in units of 1/64. The four bad cells have b=c=0.
def swapRegisters (i : Nat) : Nat :=
  (i % 4) * 64 + (i / 4 % 16) * 4 + i / 64

def occupied (i : Nat) : Nat := if i < 64 then 1 else 0

def eh01Point (hx info conditional hmin post kept ratio bad : Rat) : Prop :=
  info + conditional = hx ∧ kept = info ∧ ratio = 1 ∧
  (∀ i : Fin 256, swapRegisters i.val < 256 ∧
    swapRegisters (swapRegisters i.val) = i.val) ∧
  let before := (List.range 256).map occupied
  let after := (List.range 256).map (fun i => occupied (swapRegisters i))
  let norm := (after.max?.getD 0 : Rat) / 64
  before.sum = 64 ∧ after.sum = 64 ∧ before.max? = after.max? ∧
  hmin = 6 ∧ post = hmin ∧ norm * 2 ^ 6 = 1 ∧
  bad = ((List.range 4).map (fun a => occupied (swapRegisters (64 * a)))).sum / (64 : Rat) ∧
  bad ≤ 4 * norm

-- EH-03. A reversible cycle with no readout. Complement the six-bit
-- carrier and undo it. No samples are added, so the ratio is unchanged.
def eh03Point (info ratio hmin kept post disturbance : Rat) : Prop :=
  (∀ i : Fin 64, 63 - (63 - i.val) = i.val) ∧
  let postRatio := ratio
  kept = info ∧ kept ≤ info ∧ postRatio ≤ ratio ∧ post = hmin ∧ disturbance = 0

-- EH-04. The coefficient matrix of the pure state is delta(i,j)/4.
-- Compute both partial traces in units of 1/16, including off-diagonals.
def amplitudeNumerator (i j : Fin 16) : Nat := if i = j then 1 else 0

def reducedNumerator (i j : Fin 16) : Nat :=
  ((List.finRange 16).map (fun t => amplitudeNumerator i t * amplitudeNumerator j t)).sum

def eh04Point (joint complement boundary conditional minBits : Rat) : Prop :=
  (∀ i j : Fin 16, amplitudeNumerator i j = amplitudeNumerator j i ∧
    reducedNumerator i j = if i = j then 1 else 0) ∧
  let rank := ((List.finRange 16).map (fun i => reducedNumerator i i)).sum
  let weight := (1 / 16 : Rat)
  -- Uniform dyadic spectrum. Each nonzero weight has surprisal four.
  rank * weight = 1 ∧ weight * 2 ^ 4 = 1 ∧ minBits = 4 ∧
  boundary = rank * weight * minBits ∧ complement = boundary ∧ joint = 0 ∧
  conditional = joint - complement ∧ conditional = -boundary ∧ conditional < 0

end FormalGen.Point
