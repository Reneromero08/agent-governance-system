/-
FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error banyan_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile an obstruction into a new experiment and bound necessary adaptive depth
BRANCH_STATUS: OPEN
OFF_MOONSHOT: operator theory and finite projection checks only, no language or hardware claim
-/
import Std
set_option autoImplicit false
namespace Banyan

-- The open tail has one final negative term. Its scalar product
-- against the equal tail weights telescopes for any length.
def tail (a : Rat) : List Rat → Rat
  | [] => -a
  | x::xs => (x-a)+tail x xs

theorem cancel (a : Rat) (xs : List Rat) : tail a xs = -a := by
-- BEGIN_PROOF:cancel
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih => rw [tail, ih]; grind
-- END_PROOF:cancel

theorem invisible (a e : Rat) (xs : List Rat) :
    a*e + e*tail a xs = 0 := by
-- BEGIN_PROOF:invisible
  rw [cancel]
  grind
-- END_PROOF:invisible

def pairing : List (Rat × Rat) → Rat
  | [] => 0
  | (x,y)::xs => x*y + pairing xs

theorem nonneg (xs : List (Rat × Rat))
    (h : ∀ p ∈ xs, 0 < p.1 ∧ 0 < p.2) : 0 ≤ pairing xs := by
-- BEGIN_PROOF:nonneg
  induction xs with
  | nil => simp [pairing]
  | cons p xs ih =>
    obtain ⟨x,y⟩ := p
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have hp := Rat.mul_pos h.1.1 h.1.2
    have ht := ih h.2
    rw [pairing]
    grind
-- END_PROOF:nonneg

theorem noGain (a e x y : Rat) (xs : List Rat) (zs : List (Rat × Rat))
    (hx : 0 < x) (hy : 0 < y)
    (pos : ∀ p ∈ zs, 0 < p.1 ∧ 0 < p.2)
    (same : x*y + pairing zs = a*e + e*tail a xs) : False := by
-- BEGIN_PROOF:noGain
  rw [invisible] at same
  have ht := nonneg zs pos
  have hp := Rat.mul_pos hx hy
  grind
-- END_PROOF:noGain

-- Counts of old axes and queried directions at the next extension.
theorem room (r d queries axes : Nat) (large : 3*r+3 ≤ d)
    (asked : queries ≤ 2*r+1) (fixed : axes ≤ r+1) : queries+axes < d := by
-- BEGIN_PROOF:room
  omega
-- END_PROOF:room

theorem finalCost (r pulls pushes : Nat)
    (p : r+1 ≤ pulls) (q : r+1 ≤ pushes) : 2*r+2 ≤ pulls+pushes := by
-- BEGIN_PROOF:finalCost
  omega
-- END_PROOF:finalCost

-- Adjoint orthogonality, after substituting measured pairs.
theorem transported (vv yy xx ww : Rat)
    (adj : vv*yy = xx*ww) (orth : vv*yy = 0) : xx*ww = 0 := by
-- BEGIN_PROOF:transported
  grind
-- END_PROOF:transported

-- One further shift changes a forward answer by minus u times
-- the last coefficient. The adjoint update uses the new component.
theorem sameHistory (y x u t a b : Rat) (old : a=0) (fresh : b=0) :
    y-u*a=y ∧ x-t*b=x := by
-- BEGIN_PROOF:sameHistory
  grind
-- END_PROOF:sameHistory

end Banyan
#print axioms Banyan.cancel
#print axioms Banyan.invisible
#print axioms Banyan.nonneg
#print axioms Banyan.noGain
#print axioms Banyan.room
#print axioms Banyan.finalCost
#print axioms Banyan.transported
#print axioms Banyan.sameHistory
