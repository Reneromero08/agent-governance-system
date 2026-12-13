import Std
set_option autoImplicit false
namespace FormalGen.Point

-- A two-way tie at the twelfth decimal goes to the even integer.
def eh08Point (s sigma energy depth score eps : Rat) : Prop :=
  let scaled := score * 10^12
  let raw := energy * sigma^depth.num.toNat / (s + eps)
  let err := 2 * (raw * 10^12 - scaled)
  0 < s ∧ eps = 1/20 ∧ depth.den = 1 ∧ 1 ≤ depth ∧ depth ≤ 6 ∧
  scaled.den = 1 ∧ -1 ≤ err ∧ err ≤ 1 ∧
  ((err = -1 ∨ err = 1) → scaled.num % 2 = 0)

end FormalGen.Point
