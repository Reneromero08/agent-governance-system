import Std
set_option autoImplicit false
namespace FormalGen.Point

-- Nine measured threshold crossings, at distances 1 through 9.
-- Times are exact multiples of the simulation time step 1/20.
def arrivalTimes : List Rat := [3,9,16,25,33,42,52,62,69].map fun t : Rat => t / 20

-- n times the centered cross product, so the fitted intercept is free.
def centered (x y : List Rat) : Rat :=
  x.length * (List.zipWith (· * ·) x y).sum - x.sum * y.sum

def eh12Point (origin sites speed asym outSites postBits clean dirty observedAsym : Rat) : Prop :=
  sites = 10 ∧ outSites = sites ∧ origin = 0 ∧ postBits = 0 ∧
  0 ≤ clean ∧ clean < 1/10000 ∧ 0 ≤ dirty ∧ dirty < 1/10000 ∧
  asym = observedAsym ∧ asym = 0 ∧
  let x := (List.range 9).map fun i : Nat => (i : Rat) + 1
  let xx := centered x x
  let xy := centered x arrivalTimes
  let yy := centered arrivalTimes arrivalTimes
  (arrivalTimes.length : Rat) + 1 = sites ∧ 0 < xx ∧ 0 < xy ∧ 0 < yy ∧
  speed * xy = xx ∧ 100 * xy^2 > 98 * xx * yy

end FormalGen.Point
