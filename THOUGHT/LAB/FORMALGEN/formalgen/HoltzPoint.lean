import Std
set_option autoImplicit false
namespace FormalGen.Point

-- Sample checks only. The analytic estimate (A) remains an external hypothesis.
def rhVolume (rank alpha margin outAlpha q phi measuredRank slack trials violations : Rat) : Prop :=
  q = 16 * 3 * 5 * 7 * 11 ∧ phi = 8 * 2 * 4 * 6 * 10 ∧
  rank = measuredRank ∧ rank = 3 ∧ 0 < alpha ∧ outAlpha = alpha ∧
  trials = 20 ∧ violations = 0 ∧ margin = slack ∧ 0 < margin

def rhCutoff (margin alpha theta residual err identityErr maxBasisErr : Rat) : Prop :=
  0 < margin ∧ 0 < alpha ∧ theta = 1/2 + 5 * alpha ∧ 1/2 < theta ∧
  residual = identityErr ∧ 0 ≤ residual ∧ residual < 1/10^12 ∧
  err = maxBasisErr ∧ 0 ≤ err ∧ err < 1/10^12

-- The simulator reports Q/M at a positive displacement, rounded to nine
-- places. The limiting residue ratio is a different quantity.
def rhMellin (theta residual outTheta ratio sigma delta q m limitErr maxTail : Rat) : Prop :=
  0 ≤ residual ∧ residual < 1/10^12 ∧ outTheta = theta ∧ sigma = 1/2 ∧ sigma < theta ∧
  delta = 1/100000 ∧ m * delta = 1 ∧ 0 < m ∧ 0 < q ∧
  -m < 2 * 10^9 * (ratio * m - q) ∧ 2 * 10^9 * (ratio * m - q) < m ∧
  9999/10000 < ratio ∧ ratio < 10001/10000 ∧
  0 ≤ limitErr ∧ limitErr < 1/1000 ∧ 0 ≤ maxTail ∧ maxTail < 1/4

-- Verify the inverse of the constant-one sequence under divisor convolution
-- through 48. All four mollifier cutoffs use prefixes of this same table.
def mu48 : List Int := [1,-1,-1,0,-1,1,-1,0,0,1,-1,0,-1,1,1,0,-1,0,-1,0,1,1,-1,0,
                         0,1,0,0,-1,-1,-1,0,1,1,1,0,-1,1,1,0,-1,-1,-1,0,0,1,-1,0]
def cancelled (n : Nat) : Bool :=
  let coeff := ((List.range n).map fun k =>
    if n % (k+1) = 0 then mu48[k]?.getD 0 else 0).sum
  coeff == if n = 1 then 1 else 0

def rhTwist (theta ratio outTheta rate err total good a b c d : Rat) : Prop :=
  1/2 < theta ∧ theta < 3/4 ∧ theta = outTheta ∧ 99/100 < ratio ∧ ratio < 101/100 ∧
  total = 191 ∧ good.den = 1 ∧ good ≤ total ∧ 95 * total < 100 * good ∧
  -total < 2 * 10^6 * (rate * total - good) ∧ 2 * 10^6 * (rate * total - good) < total ∧
  a > b ∧ b > c ∧ c > d ∧ d ≥ 0 ∧
  err = 0 ∧ mu48.length = 48 ∧ (List.range 48).all (fun k => cancelled (k+1)) = true

def rhContour (theta rate phase radius re phi r1 p1 r2 p2 r3 p3 : Rat) : Prop :=
  re = 1/2 ∧ re < theta ∧ 95/100 < rate ∧ rate ≤ 1 ∧ phi = 3840 ∧
  ([55,65,75,85,95] : List Rat).all (fun k =>
    let v := k / 100
    decide (theta < v ∧ v < 1 ∧ -1 / (phi * v^2 * (1-v)) < 0)) = true ∧
  ([p1,p2,p3] : List Rat).all (fun p => decide (-1/10^10 < p ∧ p < 1/10^10)) = true ∧
  1/20 < radius ∧ radius ≤ r1 ∧ radius ≤ r2 ∧ radius ≤ r3 ∧
  ((phase = p1 ∧ radius = r1) ∨ (phase = p2 ∧ radius = r2) ∨ (phase = p3 ∧ radius = r3))

-- A strict nearest-turn check throughout the declared interval for 2π.
def eh02Winding (phase radius turns : Rat) : Prop :=
  0 < radius ∧ turns.den = 1 ∧
  ([6283185307179586,6283185307179587] : List Rat).all (fun x =>
    let gap := x / 10^15
    decide ((2*turns - 1) * gap < 2*phase ∧ 2*phase < (2*turns + 1) * gap)) = true

-- A concrete radial contraction of a circle, with relative change 1/5.
def eh02Contract (phase radius outPhase outRadius : Rat) : Prop :=
  phase = outPhase ∧ radius > 0 ∧ outRadius * 5 = radius * 4 ∧
  0 < outRadius ∧ 0 < radius - outRadius ∧ radius - outRadius < radius * (3/10)

end FormalGen.Point
