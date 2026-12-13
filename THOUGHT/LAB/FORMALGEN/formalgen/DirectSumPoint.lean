import Std
set_option autoImplicit false
namespace FormalGen.Point

-- Q07's alternative route at the two recorded rank-one inputs.
-- Equal unit variances on orthogonal axes in dimension 32.
def spectralPR (xs : List Rat) : Rat :=
  xs.sum ^ 2 / (xs.map (fun v => v*v)).sum

def q07DirectSum (sigma a b total carried survival : Rat) : Prop :=
  let left : List Rat := 1 :: 0 :: List.replicate 30 0
  let right : List Rat := 0 :: 1 :: List.replicate 30 0
  let joined := List.zipWith (· + ·) left right
  left.length = 32 ∧ right.length = 32 ∧
  (List.zipWith (· * ·) left right).sum = 0 ∧
  a = spectralPR left ∧ b = spectralPR right ∧
  total = spectralPR joined ∧ total = a + b ∧ total = 2 ∧
  carried = sigma ∧ survival = sigma ^ 2

end FormalGen.Point
