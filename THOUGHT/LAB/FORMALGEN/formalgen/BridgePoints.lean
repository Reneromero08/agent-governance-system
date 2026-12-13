import Std
set_option autoImplicit false
namespace FormalGen.Point

-- The product at a single N does not identify a slope. Regress the two
-- archived series separately using their printed decimal precision.
def vocabSizes : List Rat := [20,30,40,50,60,74,80,100,120,140,160]
def miniProducts : List Rat := [1348251728827779/250000000000000,
  174031361692029/20000000000000,
  5685986414369691/500000000000000,
  1774668067478733/125000000000000,
  8747325232377163/500000000000000,
  10637521928796719/500000000000000,
  1175346590150759/50000000000000,
  5644191494977997/200000000000000,
  1665965968305081/50000000000000,
  9560491911898799/250000000000000,
  1059300437962121/25000000000000]
def mpProducts : List Rat := [2401529893179739/500000000000000,
  9019257670641771/1000000000000000,
  5938076381914547/500000000000000,
  14316916881916411/1000000000000000,
  3524136144094257/200000000000000,
  2735511898146231/125000000000000,
  1204210125789579/50000000000000,
  14136333611857703/500000000000000,
  4127701434539313/125000000000000,
  480836297365607/12500000000000,
  4237557689994111/100000000000000]

def positiveSlope (ys : List Rat) (slope : Rat) : Bool :=
  let xs := vocabSizes
  let n : Rat := xs.length
  let xy := n * (List.zipWith (· * ·) xs ys).sum - xs.sum * ys.sum
  let xx := n * (xs.map fun x => x*x).sum - xs.sum^2
  decide (xs.length = ys.length ∧ n = 11 ∧ xx > 0 ∧ slope > 0 ∧ slope * xx = xy)

def q49Sample (df alpha n product size slope rejected second : Rat) : Prop :=
  n = size ∧ product = df * alpha ∧ rejected = 1 ∧
  positiveSlope miniProducts slope = true ∧ positiveSlope mpProducts second = true

-- Only one with-context outcome is available. Scores and the success flag
-- are observations. The coupling rule is an explicit working assumption.
def rescueSample (kc order accuracy recovered budget a b c d threshold success : Rat) : Prop :=
  a = 705/1000 ∧ b = 650/1000 ∧ c = 619/1000 ∧ d = 404/1000 ∧ threshold = 3/10 ∧
  a > b ∧ b > c ∧ c > d ∧ d ≥ threshold ∧
  order * (a+b+c+d) ≥ kc ∧ budget = 4 ∧ recovered = budget ∧
  success = 1 ∧ accuracy = success / 1

-- Adjacent Taylor partial sums 22 and 23. For 0 ≤ x ≤ 3 every
-- subsequent magnitude decreases. Enclosure of exp is an analytic input.
def decayTerms (x term : Rat) (k : Nat) : Nat → Rat × Rat
  | 0 => (term, term)
  | n+1 =>
    let next := decayTerms x (-term * x / (k+1 : Nat)) (k+1) n
    (term + next.1, next.2)

def decayBounds (x : Rat) : Rat × Rat :=
  let sums := decayTerms x 1 0 22
  (sums.1 - sums.2*x/23, sums.1)

abbrev hasRounding (scale value lo hi : Rat) : Prop :=
  (value * scale).den = 1 ∧ lo ≤ hi ∧
  value - 1/(2*scale) < lo ∧ hi < value + 1/(2*scale)

def waveSample (grad sigma speed outGrad coherence : Rat) : Prop :=
  grad > 0 ∧ 0 ≤ sigma ∧ sigma ≤ 3 ∧ outGrad = grad ∧ speed ≥ 0 ∧ speed^2 * grad = sigma ∧
  let e := decayBounds sigma
  hasRounding (10^16) coherence e.1 e.2

def shiftSample (speed grad score width label w v b h : Rat) : Prop :=
  let z := w*speed + v*grad - b
  let x := if z ≥ 0 then z else -z
  let e := decayBounds x
  let lo := if z ≥ 0 then 1/(1+e.2) else e.1/(1+e.1)
  let hi := if z ≥ 0 then 1/(1+e.1) else e.2/(1+e.2)
  x ≤ 3 ∧ 0 < e.1 ∧ width = h ∧ 0 ≤ h ∧ h < 1/2 ∧
  hasRounding 100 score lo hi ∧
  ((label = 1 ∧ 1/2+h < lo) ∨ (label = 0 ∧ hi ≤ 1/2+h))

-- Each coordinate is squared overlap in an orthonormal basis after
-- normalization. A common positive norm cannot change the maximizing index.
def axisSample (norm count phase axis power gain offset base : Rat) : Prop :=
  let pct : List Rat := [1,1,1,95,1,1,0,0]
  0 < norm ∧ (pct.length : Rat) = count ∧ pct.sum = 100 ∧
  (List.range pct.length).all (fun i =>
    let v := pct[i]?.getD 0
    decide (0 ≤ v ∧ (if (i : Rat) = axis then v = 100*power else v < 100*power))) = true ∧
  axis.den = 1 ∧ 0 ≤ axis ∧ axis < count ∧
  gain = power - base ∧ offset ≤ 0 ∧ phase = -offset ∧ phase ≤ 3

def cavitySample (phase axis power fidelity q leak center width : Rat) : Prop :=
  let x := phase^2/2
  let e := decayBounds x
  0 ≤ phase ∧ x ≤ 3 ∧ axis.den = 1 ∧ 0 ≤ axis ∧ axis < 8 ∧
  0 ≤ power ∧ power ≤ 1 ∧ leak = 1-power ∧
  width > 0 ∧ q * width = center ∧
  hasRounding (10^12) fidelity (power*e.1) (power*e.2) ∧ fidelity+leak ≤ 1

end FormalGen.Point
