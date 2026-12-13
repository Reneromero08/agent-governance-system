import Std
set_option autoImplicit false
namespace FormalGen.Point

-- Each column is multiplied by 10^10. Common scaling preserves the
-- regression slope and R². Lengths are 4,8,12,16,24,32,48,64,96,128.
def chordLogs : List Rat :=
  [13858927336, 20778346443, 24812896764, 27661549208, 31635543668,
   34399003797, 38126873128, 40538739684, 43212739667, 44004475586]

def entropies : List Rat :=
  [11866912681, 14184144465, 15530532532, 16480603957, 17805635521,
   18726916204, 19969629682, 20773616364, 21664970498, 21928886779]

-- The 15 nearest-neighbour bonds on the 16-site interval in site order.
def boostEnvelope : List Rat :=
  [9382079636, 17524675047, 24422881437, 30072543585, 34470258345,
   37613376699, 39500005350, 40129007863, 39500005350, 37613376699,
   34470258345, 30072543585, 24422881437, 17524675047, 9382079636]

def modularHopping : List Rat :=
  [29561936028, 55567520196, 78167009905, 97339144594, 112908085498,
   124541917985, 131798477358, 134273077804, 131798477358, 124541917985,
   112908085498, 97339144594, 78167009905, 55567520196, 29561936028]

def cftDot (x y : List Rat) : Rat := (List.zipWith (· * ·) x y).sum

def cftRounded (value out scale : Rat) : Bool :=
  let delta := 2 * scale * (value - out)
  decide ((out * scale).den = 1 ∧ -1 < delta ∧ delta < 1)

def eh14Point (sites charge boost ads target : Rat) : Prop :=
  let x := chordLogs
  let y := entropies
  let xx := 10 * cftDot x x - x.sum^2
  let yy := 10 * cftDot y y - y.sum^2
  let xy := 10 * cftDot x y - x.sum * y.sum
  let c := 3 * xy / xx
  let r := xy^2 / (xx * yy)
  -- Through-origin fit. The R² denominator still uses the sample mean.
  let u := boostEnvelope
  let v := modularHopping
  let uu := cftDot u u
  let vv := cftDot v v
  let total := vv - v.sum^2 / 15
  let rss := vv - (cftDot u v)^2 / uu
  let b := 1 - rss / total
  sites = 256 ∧ target = 1 ∧ x.length = 10 ∧ y.length = 10 ∧
  0 < xx ∧ 0 < yy ∧ target - 1/100 < c ∧ c < target + 1/100 ∧
  cftRounded c charge (10^6) = true ∧ r > 9999/10000 ∧ cftRounded r ads (10^8) = true ∧
  u.length = 15 ∧ v.length = 15 ∧ 0 < uu ∧ 0 < total ∧
  b > 995/1000 ∧ cftRounded b boost (10^6) = true

end FormalGen.Point
