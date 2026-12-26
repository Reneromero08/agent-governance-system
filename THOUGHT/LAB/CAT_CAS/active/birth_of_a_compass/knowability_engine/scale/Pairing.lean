/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify.py --check
-/
import Std
set_option autoImplicit false
namespace Pairing
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- Three samples of a density plus a constant, scaled to avoid division.
theorem taps (a b c : R) (constant : a+b+c=0) (density : 4*a+2*b+c=0)
    (h : a=1) : b = -3 ∧ c = 2 := by
-- BEGIN_PROOF:taps
  constructor <;> grind
-- END_PROOF:taps

-- Each reflected pair contributes zero centered first moment, even if signed.
theorem moment (a : R) (xs : List (R × R)) :
    (xs.map (fun e => (a+e.1)*e.2^2 + (a-e.1)*e.2^2)).sum =
      a * (xs.map (fun e => 2*e.2^2)).sum := by
-- BEGIN_PROOF:moment
  induction xs with
  | nil => simp; grind
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    grind
-- END_PROOF:moment

-- The input lists are divisor pairs (i,j), i*j=n. A relation is normalized at 1.
def Fits (pairs : Nat → List (Nat × Nat)) (F G b : Nat → R) (N : Nat) : Prop :=
  b 1 = 1 ∧ (∀ k, N < k → b k = 0) ∧
  ∀ n, G n = ((pairs n).map (fun ij => b ij.1 * F ij.2)).sum

-- A row is measured at arbitrarily large representative primes q.
-- X,Y are the parent and child coefficients there, and Z the p action on X.
def Covered (pairs : Nat → List (Nat × Nat)) (F G : Nat → R)
    (p : Nat) (X Y Z : R) : Prop :=
  ∀ n : Nat, ∃ q : Nat, n < q ∧
    pairs q = [(1,q),(q,1)] ∧
    pairs (p*q) = [(1,p*q),(p,q),(q,p),(p*q,1)] ∧
    F q = X ∧ G q = Y ∧ F (p*q) = Z ∧ G (p*q) = 0

theorem forcing (pairs : Nat → List (Nat × Nat)) (F G b : Nat → R)
    (N p : Nat) (hp : 1 ≤ p) (X Y Z : R)
    (rel : Fits pairs F G b N) (cov : Covered pairs F G p X Y Z) :
    Y = X ∧ Z = -(b p)*X := by
-- BEGIN_PROOF:forcing
  obtain ⟨u, zero, agree⟩ := rel
  obtain ⟨q, hq, dq, dpq, x, y, z, g⟩ := cov N
  have far : N < p*q := by
    have h := Nat.mul_le_mul_right q hp
    rw [Nat.one_mul] at h
    exact Nat.lt_of_lt_of_le hq h
  have eq := agree q
  have eqp := agree (p*q)
  rw [dq, y] at eq
  rw [dpq, g] at eqp
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, u, zero q hq,
    zero (p*q) far, x, z] at eq eqp
  constructor <;> grind
-- END_PROOF:forcing

-- An observable two-row minor obstructs every finite choice of integer scales.
theorem obstruction (pairs : Nat → List (Nat × Nat)) (F G : Nat → R)
    (p : Nat) (hp : 1 ≤ p) (X Y Z U V W : R)
    (one : Covered pairs F G p X Y Z) (two : Covered pairs F G p U V W)
    (minor : X*W ≠ U*Z) :
    ¬ ∃ (b : Nat → R) (N : Nat), Fits pairs F G b N := by
-- BEGIN_PROOF:obstruction
  rintro ⟨b, N, h⟩
  have l := (forcing pairs F G b N p hp X Y Z h one).2
  have r := (forcing pairs F G b N p hp U V W h two).2
  apply minor
  rw [l, r]
  grind
-- END_PROOF:obstruction

end Pairing
