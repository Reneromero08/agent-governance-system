/-
FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error sorrel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn which failure to turn into a new controllable direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic key edits at existing projections, no training or language performance claim
-/
import Std
set_option autoImplicit false
namespace Sorrel

-- Each response is a sum of terms of this form. The native complex
-- multiplier has real/imaginary weights r,s. The query is a+i b.
theorem adjoint (a b r s x y : Rat) :
    a*(r*x-s*y)+b*(r*y+s*x) = x*(r*a+s*b)+y*(r*b-s*a) := by
-- BEGIN_PROOF:adjoint
  grind
-- END_PROOF:adjoint

-- Application of the reflection twice for an idempotent projection P.
-- z=Px and w=P(2z-x) from linearity and Pz=z.
theorem mirror (x z w : Rat) (lin : w=2*z-z) : 2*w-(2*z-x)=x := by
-- BEGIN_PROOF:mirror
  grind
-- END_PROOF:mirror

-- Two outcomes of one command on the two operators, after applying
-- the old convex certificate to the score vectors.
theorem obstruction (sum diff goal old : Rat)
    (cert : sum ≤ old) (small : old < goal)
    (left : goal ≤ sum+diff) (right : goal ≤ sum-diff) : False := by
-- BEGIN_PROOF:obstruction
  grind
-- END_PROOF:obstruction

-- Any (finite) convex mixture of scores above threshold is above it.
def mix (t : Rat) : List (Rat × Rat) → Rat
  | [] => t
  | (w,x)::xs => w*x+(1-w)*mix t xs

theorem mixture (t : Rat) (xs : List (Rat × Rat))
    (ok : ∀ p ∈ xs, 0 ≤ p.1 ∧ p.1 ≤ 1 ∧ t ≤ p.2) :
    t ≤ mix t xs := by
-- BEGIN_PROOF:mixture
  induction xs with
  | nil => simp [mix]
  | cons a xs ih =>
    obtain ⟨w,x⟩ := a
    simp only [List.mem_cons, forall_eq_or_imp] at ok
    have h := ih ok.2
    have f := ok.1
    have h1 := Rat.mul_le_mul_of_nonneg_left f.2.2 f.1
    have h2 := Rat.mul_le_mul_of_nonneg_left h (show 0 ≤ 1-w by grind)
    rw [mix]
    grind
-- END_PROOF:mixture

-- A known response kernel is enough to certify the preservation
-- of an earlier pull. Stacking the maps gives the same identity.
theorem dualFixed (a b y z p q : Rat) (orth : p*y+q*z = 0) :
    p*(a-2*y)+q*(b-2*z)=p*a+q*b := by
-- BEGIN_PROOF:dualFixed
  grind
-- END_PROOF:dualFixed

-- A rank-one modification suffices to defeat fixed cotangents.
-- r = ||a||^2 = a_i, a'v = v_i for each available pull.
theorem erase (r vi av : Rat) (agree : av=vi) :
    vi-av-vi*r+vi*r=0 := by
-- BEGIN_PROOF:erase
  grind
-- END_PROOF:erase

-- On pull ones, y = 1-a+(r-1)e, mass = sum y.
-- e is uniquely identified by a zero coordinate.
theorem recover (d r mass a e y : Rat) (h : mass=d-2+r)
    (entry : y=1-a+(r-1)*e) :
    1+((mass-d+2)-1)*e-y=a := by
-- BEGIN_PROOF:recover
  grind
-- END_PROOF:recover

theorem unique (r a e y : Rat) (entry : y=1-a+(r-1)*e)
    (coord : (e=0 ∧ a<1) ∨ (e=1 ∧ a=r)) :
    (y=0 ↔ e=1) := by
-- BEGIN_PROOF:unique
  grind
-- END_PROOF:unique

-- (I - e a') (I + e a'/(1-r)) restores the input,
-- written without division, u = a'v, (1-r)w = u.
theorem invert (r u w : Rat) (hw : (1-r)*w=u) :
    w-(u+r*w)=0 := by
-- BEGIN_PROOF:invert
  grind
-- END_PROOF:invert

end Sorrel
#print axioms Sorrel.adjoint
#print axioms Sorrel.mirror
#print axioms Sorrel.obstruction
#print axioms Sorrel.mixture
#print axioms Sorrel.dualFixed
#print axioms Sorrel.erase
#print axioms Sorrel.recover
#print axioms Sorrel.unique
#print axioms Sorrel.invert
