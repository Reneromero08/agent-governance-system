/- Common readings at every phase for the two coefficients -1/25 and +1/25.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_disk224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 compare readout accuracy with the hidden coordinate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: normalized response with an arbitrary common nonzero multiplier
OFF-FRAME: proves a one-coordinate bound from multiplicativity and the triangle inequality
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace GasDisk
open Std Lean.Grind
set_option maxHeartbeats 1800000

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]
variable {C : Type} [CommRing C]

-- The target absolute value can be the complex modulus. We need no
-- specific representation of the numbers or facts about their phases.
structure Size (C R : Type) [CommRing C] [CommRing R] [LE R] where
  n : C -> R
  nonneg : forall a, 0 ≤ n a
  zero : n 0 = 0
  one : n 1 = 1
  two : n 2 = 2
  scale : n 25 = 25
  prod : forall a b, n (a*b) = n a * n b
  plus : forall a b, n (a+b) ≤ n a + n b
  sub : forall a b, n (a-b) ≤ n a + n b

def D (u : C) : C := 25*(1+u*u)
def mid (u v : C) : C := D u * D v - u*v
def delta (u v : C) : C := D u * v - D v * u

theorem radius (p x : R) (hp : 37 ≤ p) (hx : 0 ≤ x)
    (h : p*p*p*p*p*x*x ≤ 1) : 8100*x ≤ 1 := by
-- BEGIN_PROOF:radius
  have pos : 0 ≤ p := by grind
  have a := OrderedRing.mul_le_mul_of_nonneg_right hp pos
  have b := OrderedRing.mul_le_mul_of_nonneg_right a pos
  have c := OrderedRing.mul_le_mul_of_nonneg_right b pos
  have d := OrderedRing.mul_le_mul_of_nonneg_right c pos
  have e : 8100*8100 ≤ p*p*p*p*p := by grind
  have f := OrderedRing.mul_le_mul_of_nonneg_right
    (OrderedRing.mul_le_mul_of_nonneg_right e hx) hx
  by_cases g : 1 < 8100*x
  · have h' := OrderedRing.mul_lt_mul_of_pos_right g (show 0 < 8100*x by grind)
    grind
  · grind
-- END_PROOF:radius

theorem small (a b : R) (ha : 0 ≤ a) (hu : 8100*a ≤ 1) (hv : 8100*b ≤ 1) :
    8100*(a*b) ≤ 1 := by
-- BEGIN_PROOF:small
  have := OrderedRing.mul_le_mul_of_nonneg_left hv ha
  grind
-- END_PROOF:small

theorem factor (s : Size C R) (u : C) (h : 8100*s.n u ≤ 1) :
    2499 ≤ 100*s.n (D u) ∧ 100*s.n (D u) ≤ 2501 := by
-- BEGIN_PROOF:factor
  have a := small _ _ (s.nonneg u) h h
  have b := s.plus 1 (u*u)
  have c := s.sub (1+u*u) (u*u)
  rw [show 1+u*u-u*u=1 by grind] at c
  rw [s.one,s.prod] at b c
  unfold D
  rw [s.prod,s.scale]
  grind
-- END_PROOF:factor

theorem center (s : Size C R) (u v : C) (hu : 8100*s.n u ≤ 1) (hv : 8100*s.n v ≤ 1) :
    624 ≤ s.n (mid u v) := by
-- BEGIN_PROOF:center
  have a := (factor s u hu).1
  have b := (factor s v hv).1
  have c := OrderedRing.mul_le_mul_of_nonneg_right a (s.nonneg (D v))
  have d := small _ _ (s.nonneg u) hu hv
  have f := s.plus (mid u v) (u*v)
  rw [show mid u v+u*v=D u * D v by unfold mid; grind,s.prod,s.prod] at f
  grind
-- END_PROOF:center

theorem spread (s : Size C R) (u v : C) (hu : 8100*s.n u ≤ 1) (hv : 8100*s.n v ≤ 1) :
    100000*s.n (delta u v) < 624 := by
-- BEGIN_PROOF:spread
  have a := OrderedRing.mul_le_mul_of_nonneg_right (factor s u hu).2 (s.nonneg v)
  have b := OrderedRing.mul_le_mul_of_nonneg_right (factor s v hv).2 (s.nonneg u)
  have c := s.sub (D u*v) (D v*u)
  rw [s.prod,s.prod] at c
  unfold delta
  grind
-- END_PROOF:spread

-- Clearing both nonzero local denominators leaves one common scale k.
-- k * (D u - u) * (D v + v) is the response at +1/25.
-- k * (D u + u) * (D v - v) is the response at -1/25.
theorem indistinguishable (s : Size C R) (p : R) (u v k : C)
    (hp : 37 ≤ p) (hu : p*p*p*p*p*s.n u*s.n u ≤ 1)
    (hv : p*p*p*p*p*s.n v*s.n v ≤ 1) (hk : 0 < s.n k) :
    let f := k * (D u - u) * (D v + v)
    let g := k * (D u + u) * (D v - v)
    let z := k * mid u v
    0 < s.n z ∧ z+z = f+g ∧
    100000*s.n (f-z) < s.n z ∧ 100000*s.n (g-z) < s.n z := by
-- BEGIN_PROOF:indistinguishable
  have a := radius p _ hp (s.nonneg u) hu
  have b := radius p _ hp (s.nonneg v) hv
  have c := center s u v a b
  have l := spread s u v a b
  have r := spread s v u b a
  have t := OrderedRing.mul_pos hk (show 0 < s.n (mid u v) by grind)
  have i := OrderedRing.mul_lt_mul_of_pos_left
    (show 100000*s.n (delta u v) < s.n (mid u v) by grind) hk
  have j := OrderedRing.mul_lt_mul_of_pos_left
    (show 100000*s.n (delta v u) < s.n (mid u v) by grind) hk
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [s.prod]
    exact t
  · unfold mid
    grind
  · rw [show k*(D u-u)*(D v+v)-k*mid u v=k*delta u v by unfold mid delta; grind,
        s.prod,s.prod]
    grind
  · rw [show k*(D u+u)*(D v-v)-k*mid u v=k*delta v u by unfold mid delta; grind,
        s.prod,s.prod]
    grind
-- END_PROOF:indistinguishable

theorem cancelScale (s : Size C R) (m x y : C)
    (h : 100000*s.n (m*x) < s.n (m*y)) : 100000*s.n x < s.n y := by
-- BEGIN_PROOF:cancelScale
  rw [s.prod,s.prod] at h
  by_cases q : s.n y ≤ 100000*s.n x
  · have := OrderedRing.mul_le_mul_of_nonneg_left q (s.nonneg m)
    grind
  · grind
-- END_PROOF:cancelScale

theorem poles (s : Size C R) (v : C) (hv : 8100*s.n v ≤ 1) :
    D v - v ≠ 0 ∧ D v + v ≠ 0 := by
-- BEGIN_PROOF:poles
  have b := (factor s v hv).1
  constructor
  · intro eq
    have e := s.plus (D v-v) v
    rw [show D v-v+v=D v by grind,eq,s.zero] at e
    grind
  · intro eq
    have e := s.sub (D v+v) v
    rw [show D v+v-v=D v by grind,eq,s.zero] at e
    grind
-- END_PROOF:poles

-- The actual normalized responses, without cleared denominators.
theorem commonReading {K : Type} [Field K] (s : Size K R)
    (p : R) (u v k : K) (hp : 37 ≤ p)
    (hu : p*p*p*p*p*s.n u*s.n u ≤ 1) (hv : p*p*p*p*p*s.n v*s.n v ≤ 1)
    (hk : 0 < s.n k) :
    let f := k * (D u - u) / (D v - v)
    let g := k * (D u + u) / (D v + v)
    ∃ z, 0 < s.n z ∧ z+z=f+g ∧
        100000*s.n (f-z) < s.n z ∧ 100000*s.n (g-z) < s.n z := by
-- BEGIN_PROOF:commonReading
  let f := k * (D u - u) / (D v - v)
  let g := k * (D u + u) / (D v + v)
  let z := (f+g)/2
  let m := (D v-v)*(D v+v)
  have two : (2 : K) ≠ 0 := by
    intro eq
    have h := s.two
    rw [eq,s.zero] at h
    grind
  have hz : z+z=f+g := by
    have h : z*2=f+g := Field.div_mul_cancel two
    grind
  have n := poles s v (radius p _ hp (s.nonneg v) hv)
  have a : f*(D v-v)=k*(D u-u) := Field.div_mul_cancel n.1
  have b : g*(D v+v)=k*(D u+u) := Field.div_mul_cancel n.2
  have cf : m*f=k*(D u-u)*(D v+v) := by
    have h := congrArg (fun x : K => x*(D v+v)) a
    unfold m
    grind
  have cg : m*g=k*(D u+u)*(D v-v) := by
    have h := congrArg (fun x : K => x*(D v-v)) b
    unfold m
    grind
  obtain ⟨_,_,l,r⟩ := indistinguishable s p u v k hp hu hv hk
  have cz : m*z=k*mid u v := by
    have sum : m*(f+g)=k*mid u v*2 := by
      unfold mid
      grind
    have e := congrArg (fun x : K => m*x) (show z*2=f+g by grind)
    have q : m*z*2=k*mid u v*2 := by grind
    have inv := Field.mul_inv_cancel two
    have i := congrArg (fun x : K => x*(2:K)⁻¹) q
    grind
  have left : 100000*s.n (f-z) < s.n z := by
    apply cancelScale s m
    rw [show m*(f-z)=m*f-m*z by grind,cf,cz]
    exact l
  have right : 100000*s.n (g-z) < s.n z := by
    apply cancelScale s m
    rw [show m*(g-z)=m*g-m*z by grind,cg,cz]
    exact r
  have h := s.nonneg (f-z)
  exact ⟨z,by grind,hz,left,right⟩
-- END_PROOF:commonReading

theorem incompatible (x : R) : 3 < 100*x+4 ∨ 3 < 4-100*x := by
-- BEGIN_PROOF:incompatible
  grind
-- END_PROOF:incompatible

-- Give the estimator the entire response function, even on an infinite
-- query space. One transcript agrees with both hidden coefficients.
theorem noUniformEstimator {K I : Type} [Field K] (s : Size K R)
    (p : R) (u : K) (v k : I -> K) (hp : 37 ≤ p)
    (hu : p*p*p*p*p*s.n u*s.n u ≤ 1)
    (hv : ∀ i, p*p*p*p*p*s.n (v i)*s.n (v i) ≤ 1)
    (hk : ∀ i, 0 < s.n (k i)) (estimate : (I -> K) -> R) :
    ∃ z : I -> K,
      (∀ i, 0 < s.n (z i) ∧
        100000*s.n (k i * (D u - u) / (D (v i) - v i) - z i) < s.n (z i) ∧
        100000*s.n (k i * (D u + u) / (D (v i) + v i) - z i) < s.n (z i)) ∧
      (3 < 100*estimate z + 4 ∨ 3 < 4 - 100*estimate z) := by
-- BEGIN_PROOF:noUniformEstimator
  let z := fun i : I => Classical.choose (commonReading s p u (v i) (k i) hp hu (hv i) (hk i))
  refine ⟨z,?_,incompatible (estimate z)⟩
  intro i
  have a := Classical.choose_spec (commonReading s p u (v i) (k i) hp hu (hv i) (hk i))
  exact ⟨a.1,a.2.2⟩
-- END_PROOF:noUniformEstimator

end GasDisk
#print axioms GasDisk.radius
#print axioms GasDisk.small
#print axioms GasDisk.factor
#print axioms GasDisk.center
#print axioms GasDisk.spread
#print axioms GasDisk.indistinguishable
#print axioms GasDisk.cancelScale
#print axioms GasDisk.poles
#print axioms GasDisk.commonReading
#print axioms GasDisk.incompatible
#print axioms GasDisk.noUniformEstimator
