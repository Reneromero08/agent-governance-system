import Std
set_option autoImplicit false
namespace FormalGen.Point

-- The record reports nats to twelve decimal places and bits to nine.
-- Allow half a unit in the last place of the measured input as well.
abbrev matchesBits (bounds : Rat × Rat) (nats bits : Rat) : Prop :=
  (bits * 10^9).den = 1 ∧ bits > 0 ∧
  (bits - 1/(2*10^9)) * bounds.2 < nats - 1/(2*10^12) ∧
  nats + 1/(2*10^12) < (bits + 1/(2*10^9)) * bounds.1

-- Direction zero, seed 1313. Each row gives eps in millionths, then
-- S_post, delta_K and directly evaluated S_rel in 10^-12 nats.
-- Match the entire row so changing eps cannot reuse another observation.
def firstLawSamples : List (Rat × Rat × Rat × Rat) :=
  [(100, 1110714419511, 11087932, 3462),
   (500, 1110758831320, 55582835, 86555),
   (1000, 1110814512401, 111523600, 346240),
   (5000, 1111266609052, 571934117, 8660105),
   (10000, 1111848326934, 1179652551, 34660658),
   (50000, 1117161083360, 7328036541, 870288222)]

-- The numerical eigensolver supplies the observations. This checks
-- their ledger and a quadratic bound at the supplied amplitude only.
def eh13Point (bounds : Rat × Rat)
    (initial eps ds dk final ref post direct : Rat) : Prop :=
  0 < initial ∧ initial ≤ 3 ∧ 0 < final ∧ final ≤ 3 ∧
  0 ≤ dk - ds ∧ dk - ds ≤ eps^2 ∧
  if eps = 0 then
    ds = 0 ∧ dk = 0 ∧ final = initial ∧ ref = 0 ∧ post = 0 ∧ direct = 0
  else
    ref = 1110703335041 / 10^12 ∧
    firstLawSamples.contains (eps * 10^6, post * 10^12, dk * 10^12, direct * 10^12) = true ∧
    matchesBits bounds ref initial ∧ matchesBits bounds post final ∧
    ds = post - ref ∧ 0 ≤ direct ∧ direct ≤ eps^2 ∧
    direct - 2/10^12 ≤ dk - ds ∧ dk - ds ≤ direct + 2/10^12

end FormalGen.Point
