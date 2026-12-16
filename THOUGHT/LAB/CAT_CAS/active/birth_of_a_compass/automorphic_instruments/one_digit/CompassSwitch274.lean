/- Signed detector contrasts. The width theorem allows a different
location and arbitrary value for the corrupted contrast in each explanation.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassSwitch274
open Std Lean.Grind

theorem phase (a b u v : Int) :
    (a+u)-(-a+u)-(b+v)+(-b+v) = 2*(a-b) := by omega

theorem gain (a b u v : Int) :
    (a+u)+(-a+u)-(b+v)-(-b+v) = 2*(u-v) := by omega

abbrev I := Fin 4
abbrev Row := I → Int
abbrev Bad := I × Nat

def close (e a b : Int) : Prop := a-b ≤ e ∧ b-a ≤ e
def Fits (e : Int) (a x y : Row) (j : I) (z : Int) (p : Bad) : Prop :=
  (∀ i, p ≠ (i,0) → close e (a i) (x i)) ∧
  (∀ i, p ≠ (i,1) → close e (a i) (y i)) ∧
  (p ≠ (j,2) → close e (a j) z)

def gap (x y : Row) (i : I) := max (x i - y i) (y i - x i)
def total (a : Row) := a 0 + a 1 + a 2 + a 3
def mark (s i : I) (v : Int) := if i = s then v else 0

variable {e z : Int} {a b x y : Row} {j : I} {p q : Bad}

-- Two samples suffice whenever the two errors do not both hit i.
-- The extra sample at j gives that cell unconditional protection.
theorem shared (u : Fits e a x y j z p) (v : Fits e b x y j z q)
    (i : I) (ok : i = j ∨ i ≠ p.1 ∨ i ≠ q.1) : a i - b i ≤ 2*e := by
  have A := u.1 i
  have B := u.2.1 i
  have C := v.1 i
  have D := v.2.1 i
  have E : i = j → p ≠ (i,2) → close e (a i) z := by
    intro h
    subst i
    exact u.2.2
  have F : i = j → q ≠ (i,2) → close e (b i) z := by
    intro h
    subst i
    exact v.2.2
  simp only [ne_eq, Prod.ext_iff, close] at A B C D E F
  grind

theorem single (u : Fits e a x y j z p) (v : Fits e b x y j z q)
    (i : I) : a i - b i ≤ 2*e + gap x y i := by
  have A := u.1 i
  have B := u.2.1 i
  have C := v.1 i
  have D := v.2.1 i
  simp only [ne_eq, Prod.ext_iff, close] at A B C D
  unfold gap
  omega

theorem twoGood (u : Fits e a x y j z p) (v : Fits e b x y j z q)
    (i : I) (hp : i ≠ p.1) (hq : i ≠ q.1) :
    a i - b i ≤ 2*e - gap x y i := by
  have A := u.1 i (by intro h; exact hp (congrArg Prod.fst h.symm))
  have B := u.2.1 i (by intro h; exact hp (congrArg Prod.fst h.symm))
  have C := v.1 i (by intro h; exact hq (congrArg Prod.fst h.symm))
  have D := v.2.1 i (by intro h; exact hq (congrArg Prod.fst h.symm))
  unfold gap
  unfold close at A B C D
  omega

theorem spike (i : I) (m : Int) :
    mark i 0 m + mark i 1 m + mark i 2 m + mark i 3 m = m := by
  have h := (show ∀ k : Fin 4, k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 by decide) i
  rcases h with h|h|h|h <;> subst i <;> simp [mark]

-- Negating an entire cell preserves its gap and error bounds, so this
-- theorem applies separately to each signed sum in the emitted design.
theorem adaptive (u : Fits e a x y j z p) (v : Fits e b x y j z q)
    (largest : ∀ i, gap x y i ≤ gap x y j) :
    total a - total b ≤ 8*e := by
  unfold total
  by_cases cases' : p.1 = q.1 ∧ p.1 ≠ j
  · let m := gap x y p.1
    have bound (i : I) : a i - b i ≤ 2*e + mark p.1 i m - mark j i m := by
      by_cases hi : i = p.1
      · have hij : i ≠ j := fun h => cases'.2 (hi.symm.trans h)
        simp [mark, hi, cases'.2, m]
        exact single u v p.1
      by_cases hij : i = j
      · have t := twoGood u v i hi (fun h => hi (h.trans cases'.1.symm))
        simp only [mark, ite_eq_right hi, ite_eq_left hij]
        have w := largest p.1
        unfold m
        rw [hij] at t ⊢
        omega
      · simp [mark, hi, hij]
        exact shared u v i (Or.inr (Or.inl hi))
    have s := spike p.1 m
    have t := spike j m
    have A := bound 0
    have B := bound 1
    have C := bound 2
    have D := bound 3
    omega
  · have bound (i : I) := shared u v i (by grind)
    have A := bound 0
    have B := bound 1
    have C := bound 2
    have D := bound 3
    omega

theorem threshold (per cell : Nat) (eq : cell = per + per)
    (x y : Int) (a : -(per : Int) ≤ x) (b : x ≤ per)
    (c : -(per : Int) ≤ y) (d : y ≤ per) :
    -(cell : Int) ≤ x-y ∧ x-y ≤ cell := by
-- BEGIN_PROOF:threshold
  omega
-- END_PROOF:threshold

theorem nearby (cell limit : Nat) (eq : limit = 4 * cell)
    (signal offset : Int) (width : 2*signal-2*offset ≤ 8*(cell : Int)) :
    signal-offset ≤ limit := by
-- BEGIN_PROOF:nearby
  omega
-- END_PROOF:nearby

theorem ambiguity (d : Int) (h : 0 < d) :
    close d 0 d ∧ close d (2*d) d ∧ close d (4*d) (3*d) ∧ 8*d < 10*d := by
  unfold close
  omega

theorem uncompute (x y : Int) : x-y+y=x := by omega

theorem alias {R : Type} [CommRing R] (x y k : R) :
    (1+k*x)^2*(1-k*y)^2 - (1+k*y)^2*(1-k*x)^2 =
      4*k*(x-y)*(1-k*k*x*y) := by grind
end CompassSwitch274
#print axioms CompassSwitch274.phase
#print axioms CompassSwitch274.gain
#print axioms CompassSwitch274.shared
#print axioms CompassSwitch274.single
#print axioms CompassSwitch274.twoGood
#print axioms CompassSwitch274.spike
#print axioms CompassSwitch274.adaptive
#print axioms CompassSwitch274.threshold
#print axioms CompassSwitch274.nearby
#print axioms CompassSwitch274.ambiguity
#print axioms CompassSwitch274.uncompute
#print axioms CompassSwitch274.alias
