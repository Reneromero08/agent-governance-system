/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
-/
import Std
set_option autoImplicit false
namespace Orbit
open Lean.Grind

theorem cube (n : Nat) (lo : 1930048000000 < n^3) (hi : n^3 < 1930445000000) :
    n = 12451 := by
-- BEGIN_PROOF:cube
  by_cases h : n <= 12450
  · have t : n^3 <= 12450^3 := Nat.pow_le_pow_left h 3
    omega
  by_cases k : 12452 <= n
  · have t : 12452^3 <= n^3 := Nat.pow_le_pow_left k 3
    omega
  omega
-- END_PROOF:cube

theorem gamma_pair {K : Type} [CommRing K] (t a b c : K) :
    (t-a)*(t+a)*(t-b)*(t+b)*(t-c)*(t+c) =
      (t^2-a^2)*(t^2-b^2)*(t^2-c^2) := by
-- BEGIN_PROOF:gamma_pair
  grind
-- END_PROOF:gamma_pair

theorem charge (bits : Nat) (fits : 2^163 <= (2:Nat)^bits) :
    163 <= bits := by
-- BEGIN_PROOF:charge
  by_cases h : bits <= 162
  · have t : (2:Nat)^bits <= 2^162 := Nat.pow_le_pow_right (by decide) h
    omega
  omega
-- END_PROOF:charge
end Orbit
#print axioms Orbit.cube
#print axioms Orbit.gamma_pair
#print axioms Orbit.charge
