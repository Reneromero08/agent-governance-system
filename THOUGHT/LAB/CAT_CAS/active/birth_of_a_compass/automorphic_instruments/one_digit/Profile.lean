/-
Two residual columns and the risk of recovering their coefficients separately.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B ../profile204/certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Profile

/-- For residual columns u,v write a = u.u, b = v.v, c = u.v. -/
def det (a c b : Rat) : Rat := a*b-c*c

/-- Squared norm of x u + y v. -/
def loss (a c b x y : Rat) : Rat := a*x*x+2*c*x*y+b*y*y

theorem gram (a c b x y : Rat) :
    a * loss a c b x y = (a*x+c*y)*(a*x+c*y) + det a c b*y*y := by
-- BEGIN_PROOF:gram
  unfold loss det
  grind
-- END_PROOF:gram

/-- Eliminate both unwanted responses. The other coordinate follows by symmetry. -/
theorem inverse (a c b x y : Rat) (unit : a*x+c*y=1) (null : c*x+b*y=0) :
    det a c b*x=b ∧ det a c b*y= -c := by
-- BEGIN_PROOF:inverse
  have := congrArg (fun v : Rat => b*v) unit
  have hb := congrArg (fun v : Rat => c*v) null
  have hc := congrArg (fun v : Rat => c*v) unit
  have hd := congrArg (fun v : Rat => a*v) null
  unfold det
  grind
-- END_PROOF:inverse

theorem variance (a c b x y : Rat) (unit : a*x+c*y=1) (null : c*x+b*y=0) :
    det a c b * loss a c b x y = b := by
-- BEGIN_PROOF:variance
  have hx := (inverse a c b x y unit null).1
  have h1 := congrArg (fun v : Rat => x*v) unit
  have h2 := congrArg (fun v : Rat => y*v) null
  have id : loss a c b x y = x := by
    unfold loss
    grind
  rw [id, hx]
-- END_PROOF:variance

/-- Any other unbiased row differs by a vector perpendicular to u and v. -/
theorem optimal (a c b x y other error : Rat) (unit : a*x+c*y=1)
    (null : c*x+b*y=0) (nonneg : 0 ≤ error)
    (distance : error = other - 2*x + loss a c b x y) :
    loss a c b x y ≤ other := by
-- BEGIN_PROOF:optimal
  have h1 := congrArg (fun v : Rat => x*v) unit
  have h2 := congrArg (fun v : Rat => y*v) null
  unfold loss at *
  grind
-- END_PROOF:optimal

theorem singular (a c b : Rat) (pos : 0 < b) (zero : det a c b = 0) :
    ¬ ∃ x y : Rat, a*x+c*y=1 ∧ c*x+b*y=0 := by
-- BEGIN_PROOF:singular
  rintro ⟨x,y,h,g⟩
  have eq := (inverse a c b x y h g).1
  grind
-- END_PROOF:singular

/-- Price paid relative to treating the second coefficient as known. -/
theorem penalty (a c b variance1 : Rat) (v : det a c b*variance1=b) :
    det a c b * (a*variance1-1)=c*c := by
-- BEGIN_PROOF:penalty
  have h := congrArg (fun z : Rat => a*z) v
  unfold det at *
  grind
-- END_PROOF:penalty

/-- The product of separate strengths is insufficient for the ordering. -/
theorem comparison :
    10*10 > 4*4 ∧ (10 : Rat)*det 4 0 4 > 4*det 10 9 10 := by
-- BEGIN_PROOF:comparison
  unfold det
  grind
-- END_PROOF:comparison

/-- A lower bound on the worse of two variances, with equality for equal strengths. -/
theorem bound (a b c worst : Rat) (h : det a c b * worst = max a b) :
    a+b ≤ 2 * det a c b * worst := by
-- BEGIN_PROOF:bound
  have ha : a ≤ max a b := by grind
  have hb : b ≤ max a b := by grind
  grind
-- END_PROOF:bound

end Profile
#print axioms Profile.gram
#print axioms Profile.inverse
#print axioms Profile.variance
#print axioms Profile.optimal
#print axioms Profile.singular
#print axioms Profile.penalty
#print axioms Profile.comparison
#print axioms Profile.bound
