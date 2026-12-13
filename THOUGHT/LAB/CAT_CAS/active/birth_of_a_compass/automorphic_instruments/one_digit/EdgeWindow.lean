/- Exact uncertainty from three samples with a bounded quadratic discrepancy.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace EdgeWindow
set_option maxHeartbeats 2000000

-- Samples are ordered from step -2 to -1 to 0. The additive constant is free.
def Fits (d h t e : Rat) : Prop :=
  ∃ a b c k : Rat, (-e ≤ a ∧ a ≤ e) ∧ (-e ≤ b ∧ b ≤ e) ∧ (-e ≤ c ∧ c ≤ e) ∧
    0 < k ∧ d = k + a - 2*b + c ∧ d*(h+1/2) = k*(t+1/2) + b - c

def Reach (d h t e : Rat) : Prop :=
  -(4*e*(t+1)) ≤ d*(t-h) ∧ d*(t-h) ≤ 4*e*(t+1)

theorem differences (x y z d h t e v k a b c : Rat)
    (second : d = x-2*y+z) (first : d*(h+1/2) = y-z) (pos : 0 < k)
    (noise : (-e ≤ a ∧ a ≤ e) ∧ (-e ≤ b ∧ b ≤ e) ∧ (-e ≤ c ∧ c ≤ e))
    (model : x = v + k/2*(t+2)*(t+2) + a ∧
             y = v + k/2*(t+1)*(t+1) + b ∧ z = v + k/2*t*t + c) : Fits d h t e := by
-- BEGIN_PROOF:differences
  refine ⟨a,b,c,k,noise.1,noise.2.1,noise.2.2,pos,?_,?_⟩ <;> grind
-- END_PROOF:differences

-- d and h come from the observed differences. The last value sets the offset.
theorem samples (x y z d h t e : Rat) (second : d = x-2*y+z)
    (first : d*(h+1/2) = y-z) (fit : Fits d h t e) :
    ∃ a b c k v : Rat, (-e ≤ a ∧ a ≤ e) ∧ (-e ≤ b ∧ b ≤ e) ∧ (-e ≤ c ∧ c ≤ e) ∧
      0 < k ∧ x = v + k/2*(t+2)*(t+2) + a ∧
              y = v + k/2*(t+1)*(t+1) + b ∧ z = v + k/2*t*t + c := by
-- BEGIN_PROOF:samples
  obtain ⟨a,b,c,k,ha,hb,hc,hk,_,_⟩ := fit
  refine ⟨a,b,c,k,z-c-k/2*t*t,ha,hb,hc,hk,?_⟩
  grind
-- END_PROOF:samples

theorem necessary (d h t e : Rat) (forward : 0 ≤ t) (fit : Fits d h t e) : Reach d h t e := by
-- BEGIN_PROOF:necessary
  obtain ⟨a,b,c,k,ha,hb,hc,hk,hd,hp⟩ := fit
  have loA := Rat.mul_le_mul_of_nonneg_left ha.1 forward
  have hiA := Rat.mul_le_mul_of_nonneg_left ha.2 forward
  have loB := Rat.mul_le_mul_of_nonneg_left hb.1 forward
  have hiB := Rat.mul_le_mul_of_nonneg_left hb.2 forward
  have loC := Rat.mul_le_mul_of_nonneg_left hc.1 forward
  have hiC := Rat.mul_le_mul_of_nonneg_left hc.2 forward
  have eq := congrArg (fun x : Rat => t*x) hd
  unfold Reach
  grind
-- END_PROOF:necessary

-- Alternating errors attain the full range while preserving positive curvature.
theorem sufficient (d h t e : Rat) (forward : 0 ≤ t) (positive : 4*e < d)
    (ok : Reach d h t e) : Fits d h t e := by
-- BEGIN_PROOF:sufficient
  unfold Reach at ok
  let u := d*(t-h)/(4*(t+1))
  have pos : 0 < 4*(t+1) := by grind
  have eq : u*(4*(t+1)) = d*(t-h) := Rat.div_mul_cancel (by grind)
  have lo : -e ≤ u := Rat.le_of_mul_le_mul_right (by grind) pos
  have hi : u ≤ e := Rat.le_of_mul_le_mul_right (by grind) pos
  refine ⟨u,-u,u,d-4*u,⟨lo,hi⟩,?_,⟨lo,hi⟩,?_,?_,?_⟩ <;> grind
-- END_PROOF:sufficient

theorem interval (d h t e l r : Rat) (forward : 0 ≤ t) (size : 0 ≤ e) (positive : 4*e < d)
    (left : (d+4*e)*l = d*h-4*e) (right : (d-4*e)*r = d*h+4*e) :
    Fits d h t e ↔ l ≤ t ∧ t ≤ r := by
-- BEGIN_PROOF:interval
  constructor
  · intro fit
    have w := necessary d h t e forward fit
    unfold Reach at w
    exact ⟨Rat.le_of_mul_le_mul_left (by grind) (show 0 < d+4*e by grind),
           Rat.le_of_mul_le_mul_left (by grind) (show 0 < d-4*e by grind)⟩
  · intro p
    have x := Rat.mul_le_mul_of_nonneg_left p.1 (show 0 ≤ d+4*e by grind)
    have y := Rat.mul_le_mul_of_nonneg_left p.2 (show 0 ≤ d-4*e by grind)
    apply sufficient d h t e forward positive
    unfold Reach
    grind
-- END_PROOF:interval

-- One open window of radius R can cover the entire forward interval iff its
-- diameter is strictly larger than the uncertainty width, even at equality.
theorem oneWindow (d h e l r R : Rat) (size : 0 ≤ e) (positive : 4*e < d)
    (left : (d+4*e)*l = d*h-4*e) (right : (d-4*e)*r = d*h+4*e)
    (order : 0 ≤ l ∧ l ≤ r) :
    (∃ m : Rat, ∀ t : Rat, 0 ≤ t → Fits d h t e → m-R < t ∧ t < m+R) ↔ r-l < 2*R := by
-- BEGIN_PROOF:oneWindow
  constructor
  · rintro ⟨m, ok⟩
    have a := ok l order.1 ((interval d h l e l r order.1 size positive left right).mpr (by grind))
    have hr : 0 ≤ r := by grind
    have b := ok r hr ((interval d h r e l r hr size positive left right).mpr (by grind))
    grind
  · intro s
    refine ⟨(l+r)/2, ?_⟩
    intro t ht fit
    have inside := (interval d h t e l r ht size positive left right).mp fit
    grind
-- END_PROOF:oneWindow

-- A switch improves a successful gas answer's joint score exactly across
-- the first coefficient failure. An absent failure can use a sentinel.
theorem crossing (x y f : Nat) (pass : Nat → Prop) (a : pass x) (b : pass y) :
    ((pass x ∧ x < f) ∧ ¬ (pass y ∧ y < f)) ↔ x < f ∧ f ≤ y := by
-- BEGIN_PROOF:crossing
  grind
-- END_PROOF:crossing
end EdgeWindow
#print axioms EdgeWindow.differences
#print axioms EdgeWindow.samples
#print axioms EdgeWindow.necessary
#print axioms EdgeWindow.sufficient
#print axioms EdgeWindow.interval
#print axioms EdgeWindow.oneWindow
#print axioms EdgeWindow.crossing
