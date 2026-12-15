/-
FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
-/
import Std
set_option autoImplicit false
namespace Inventory71

-- The output inventory of an injective row on a complete clock is
-- a permutation of its input alphabet.
theorem sum_perm {xs ys : List Int} (p : xs.Perm ys) : xs.sum=ys.sum := by
-- BEGIN_PROOF:sum_perm
  induction p with
  | nil => rfl
  | cons a _ ih => simp only [List.sum_cons, ih]
  | swap a b t => simp only [List.sum_cons]; omega
  | trans _ _ ha hb => exact ha.trans hb
-- END_PROOF:sum_perm

def image (q b : Int) (f : Int → Int) (xs : List Int) : List Int :=
  xs.map (fun x => (f x-b*x)%q)

theorem total (q b : Int) (f : Int → Int) (xs : List Int) :
    ∃ z : Int, (xs.map f).sum-b*xs.sum=(image q b f xs).sum+q*z := by
-- BEGIN_PROOF:total
  induction xs with
  | nil => exact ⟨0, by simp [image]⟩
  | cons x xs ih =>
    obtain ⟨k,h⟩ := ih
    refine ⟨(f x-b*x)/q+k,?_⟩
    have e := Int.emod_add_mul_ediv (f x-b*x) q
    unfold image at *
    simp only [List.map_cons,List.sum_cons,Int.mul_add]
    omega
-- END_PROOF:total

-- On a clock of size 2*n the sum of the residues 0,...,2*n-1
-- is n*(2*n-1). No arbitrary deterministic function can have a
-- full output inventory on two mounts whose gains differ in parity.
theorem incompatible (n b c : Int) (f : Int → Int) (xs : List Int)
    (nonempty : n ≠ 0) (mass : xs.sum=n*(2*n-1))
    (odd : (b-c)%2=1)
    (first : (image (2*n) b f xs).Perm xs)
    (second : (image (2*n) c f xs).Perm xs) : False := by
-- BEGIN_PROOF:incompatible
  obtain ⟨v,hv⟩ := total (2*n) b f xs
  obtain ⟨w,hw⟩ := total (2*n) c f xs
  rw [sum_perm first, mass] at hv
  rw [sum_perm second, mass] at hw
  have eq : n*(b-c)=n*(2*((b-c)*n+v-w)) := by grind
  have parity := Int.eq_of_mul_eq_mul_left nonempty eq
  omega
-- END_PROOF:incompatible

#print axioms sum_perm
#print axioms total
#print axioms incompatible
end Inventory71
