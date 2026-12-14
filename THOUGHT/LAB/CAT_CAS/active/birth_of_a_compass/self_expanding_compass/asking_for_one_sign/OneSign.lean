/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find how many readings determine a target sign when other coefficients stay unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite classical measurement models, with phase access supplied before folding
-/
import Std
set_option autoImplicit false

namespace OneSign
open Std Lean.Grind

section
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

-- u and v are squared magnitudes. Both equations use one gain.
theorem compare (u v p q : R) (positive : 0 < v) (lower : 0 < p)
    (ordered : p < q) (same : u*p = v*q) : v < u := by
-- BEGIN_PROOF:compare
  by_cases h : v < u
  · exact h
  have a := OrderedRing.mul_nonneg (show 0 ≤ v-u by grind) (show 0 ≤ p by grind)
  have b := OrderedRing.mul_pos positive (show 0 < q-p by grind)
  grind
-- END_PROOF:compare

end

theorem folded {R : Type} [CommRing R] (p q : R) : p*q = q*p := by
-- BEGIN_PROOF:folded
  grind
-- END_PROOF:folded

-- The sine times sine product has frequencies k-1 and k+1.
theorem aliases (k m q : Nat) (first : 1 ≤ k) (last : k ≤ m)
    (safe : m+1 < q) : (q ∣ k-1 ↔ k=1) ∧ ¬q ∣ k+1 := by
-- BEGIN_PROOF:aliases
  constructor
  · constructor
    · intro h
      by_cases p : 0 < k-1
      · have a := Nat.le_of_dvd p h
        omega
      · omega
    · intro h
      simp [h]
  · intro h
    have a := Nat.le_of_dvd (show 0 < k+1 by omega) h
    omega
-- END_PROOF:aliases

-- A null vector of the leading even skew tridiagonal block
-- satisfies x[1]=x[2n]=0 and x[j+2]=x[j].
theorem kernel {A : Type} [Zero A] (x : Nat → A) (n : Nat)
    (left : x 1 = 0) (right : x (2*n) = 0)
    (step : ∀ j, j < 2*n → x (j+2) = x j) (i : Nat) (hi : i < 2*n+2) :
    x i = 0 := by
-- BEGIN_PROOF:kernel
  have walk : ∀ j, j ≤ n → x (2*j) = x 0 ∧ x (2*j+1) = 0 := by
    intro j
    induction j with
    | zero => intro _; exact ⟨rfl, left⟩
    | succ j ih =>
      intro bound
      obtain ⟨e,o⟩ := ih (by omega)
      exact ⟨(step (2*j) (by omega)).trans e, (step (2*j+1) (by omega)).trans o⟩
  have start := (walk n (by omega)).1.symm.trans right
  obtain ⟨e,o⟩ := walk (i/2) (by omega)
  by_cases h : i = 2*(i/2)
  · exact (congrArg x h).trans (e.trans start)
  · exact (congrArg x (show i = 2*(i/2)+1 by omega)).trans o
-- END_PROOF:kernel

#print axioms compare
#print axioms folded
#print axioms aliases
#print axioms kernel
end OneSign
