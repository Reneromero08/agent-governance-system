/- An additional scalar reading can reduce uncertainty in each coordinate.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify_feedback208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Correction

def mag (x : Rat) := max x (-x)
abbrev Col := Rat × Rat
def radius (w : Rat) : List Col → Rat
  | [] => 0
  | (a,g)::cs => mag (a-w*g) + radius w cs

/-- e is the original error, d the readout of the additional measurement. -/
def fits : List Col → Rat → Rat → Prop
  | [], e, d => e = 0 ∧ d = 0
  | (a,g)::cs, e, d => ∃ z : Rat, (-1 ≤ z ∧ z ≤ 1) ∧ fits cs (e-a*z) (d-g*z)

theorem unit (g z : Rat) (ok : -1 ≤ z ∧ z ≤ 1) :
    -mag g ≤ g*z ∧ g*z ≤ mag g := by
-- BEGIN_PROOF:unit
  unfold mag
  by_cases hg : 0 ≤ g
  · have a := Rat.mul_le_mul_of_nonneg_left ok.1 hg
    have b := Rat.mul_le_mul_of_nonneg_left ok.2 hg
    grind
  · have hn : 0 ≤ -g := by grind
    have a := Rat.mul_le_mul_of_nonneg_left ok.1 hn
    have b := Rat.mul_le_mul_of_nonneg_left ok.2 hn
    grind
-- END_PROOF:unit

theorem bound (cs : List Col) (e d w : Rat) (h : fits cs e d) :
    -radius w cs ≤ e-w*d ∧ e-w*d ≤ radius w cs := by
-- BEGIN_PROOF:bound
  induction cs generalizing e d with
  | nil => simp [fits] at h; simp [radius,h.1,h.2] <;> grind
  | cons c cs ih =>
    obtain ⟨a,g⟩ := c
    obtain ⟨z,ok,r⟩ := h
    have cut := ih _ _ r
    have b := unit (a-w*g) z ok
    simp only [radius]
    grind
-- END_PROOF:bound

theorem reflect (cs : List Col) (e d : Rat) (h : fits cs e d) : fits cs (-e) (-d) := by
-- BEGIN_PROOF:reflect
  induction cs generalizing e d with
  | nil => simp only [fits] at *; grind
  | cons c cs ih =>
    obtain ⟨a,g⟩ := c
    obtain ⟨z,ok,r⟩ := h
    refine ⟨-z, by grind, ?_⟩
    have he : -e-a*(-z) = -(e-a*z) := by grind
    have hd : -d-g*(-z) = -(d-g*z) := by grind
    rw [he,hd]
    exact ih _ _ r
-- END_PROOF:reflect

theorem attains (cs : List Col) (w : Rat) :
    ∃ e d : Rat, fits cs e d ∧ e-w*d = radius w cs := by
-- BEGIN_PROOF:attains
  induction cs with
  | nil => exact ⟨0,0, by simp [fits,radius] <;> grind⟩
  | cons c cs ih =>
    obtain ⟨a,g⟩ := c
    obtain ⟨e,d,h,t⟩ := ih
    by_cases pos : 0 ≤ a-w*g
    · refine ⟨e+a,d+g,⟨1,by decide,?_⟩,?_⟩
      · grind
      · simp only [radius,mag]; grind
    · refine ⟨e-a,d-g,⟨-1,by decide,?_⟩,?_⟩
      · grind
      · simp only [radius,mag]; grind
-- END_PROOF:attains

theorem signal (cs : List Col) (y u d w : Rat) (h : fits cs (y-u) d) :
    mag (y-w*d-u) ≤ radius w cs := by
-- BEGIN_PROOF:signal
  have b := bound cs (y-u) d w h
  unfold mag
  grind
-- END_PROOF:signal

theorem leastLinear (cs : List Col) (w other : Rat) (cert : fits cs (radius w cs) 0) :
    radius w cs ≤ radius other cs := by
-- BEGIN_PROOF:leastLinear
  have h := bound cs (radius w cs) 0 other cert
  grind
-- END_PROOF:leastLinear

/-- The same observations (y,0) admit two truths separated by twice the radius.
    A rule here is an arbitrary function of the initial estimate and the residual. -/
theorem lower (cs : List Col) (w y r : Rat) (cert : fits cs (radius w cs) 0)
    (rule : Rat → Rat → Rat)
    (ok : ∀ u d : Rat, fits cs (y-u) d → mag (rule y d-u) ≤ r) :
    radius w cs ≤ r := by
-- BEGIN_PROOF:lower
  have hp : fits cs (y-(y-radius w cs)) 0 := by
    rw [show y-(y-radius w cs) = radius w cs by grind]
    exact cert
  have hm : fits cs (y-(y+radius w cs)) 0 := by
    have hn := reflect cs (radius w cs) 0 cert
    rw [show y-(y+radius w cs) = -(radius w cs) by grind]
    simpa using hn
  have p := ok _ _ hp
  have m := ok _ _ hm
  unfold mag at p m
  grind
-- END_PROOF:lower

theorem cancellation (a g d : Rat) (ne : g ≠ 0) :
    a-(a/g)*g = 0 ∧ (a/g)*d = a*(d/g) := by
-- BEGIN_PROOF:cancellation
  have h := Rat.div_mul_cancel (a := a) ne
  have k := Rat.div_mul_cancel (a := d) ne
  have h0 : ((a/g)*d-a*(d/g))*g = 0 := by grind
  have z := Rat.mul_eq_zero.mp h0
  grind
-- END_PROOF:cancellation

theorem exclusion (a l b h : Rat) (d : l ≤ a) (t : b ≤ h) (sep : h ≤ 10000000000*l) :
    ¬ 10000000000*a < b := by
-- BEGIN_PROOF:exclusion
  grind
-- END_PROOF:exclusion

theorem strictUnit (x z : Rat) (nz : x ≠ 0) (slack : -1 < z ∧ z < 1) : x*z < mag x := by
-- BEGIN_PROOF:strictUnit
  unfold mag
  by_cases pos : x > 0
  · have h := Rat.mul_pos pos (show 0 < 1-z by grind)
    grind
  · have h := Rat.mul_pos (show 0 < -x by grind) (show 0 < 1+z by grind)
    grind
-- END_PROOF:strictUnit

/-- Put the slack column first. A certificate attaining the old radius
    at zero residual leaves a strict gap for any other multiplier. -/
theorem uniqueWeight (cs : List Col) (a g z w v : Rat) (ng : g ≠ 0)
    (hw : a = w*g) (slack : -1 < z ∧ z < 1)
    (tail : fits cs (radius w ((a,g)::cs)-a*z) (0-g*z)) (other : v ≠ w) :
    radius w ((a,g)::cs) < radius v ((a,g)::cs) := by
-- BEGIN_PROOF:uniqueWeight
  have nz : a-v*g ≠ 0 := by
    intro h
    have k : (v-w)*g = 0 := by grind
    have b := Rat.mul_eq_zero.mp k
    grind
  have s := strictUnit (a-v*g) z nz slack
  have t := bound cs _ _ v tail
  simp only [radius] at *
  grind
-- END_PROOF:uniqueWeight

end Correction
#print axioms Correction.unit
#print axioms Correction.bound
#print axioms Correction.reflect
#print axioms Correction.attains
#print axioms Correction.signal
#print axioms Correction.leastLinear
#print axioms Correction.lower
#print axioms Correction.cancellation
#print axioms Correction.exclusion
#print axioms Correction.strictUnit
#print axioms Correction.uniqueWeight
