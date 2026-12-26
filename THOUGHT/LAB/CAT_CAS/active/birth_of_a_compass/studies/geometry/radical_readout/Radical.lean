/-
Finite witness checks for multiplicity in coprime sums.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Radical.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 certify finite observation counts and an obstruction for every decoder
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panel, no completeness claim for the ambient equation
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 20000000
set_option maxRecDepth 8192

namespace Radical

abbrev Row := Nat × Nat

def total (t : Row) := t.1 + t.2
def product (t : Row) := t.1 * t.2 * total t
def ordered (m : Nat) (t : Row) :=
  (Nat.gcd m t.1, Nat.gcd m t.2, Nat.gcd m (total t))

-- The 2-part and 11-part are exact for products below 2^60.
def part (p : Nat) (t : Row) := Nat.gcd (p^60) (product t)
def withTwo (t : Row) := (ordered 2310 t, part 2 t)

-- These pairs come from the independent bounded enumeration in radical.py.
def five : List Row :=
  [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
   (1, 7), (1, 8), (1, 9), (1, 10), (1, 11), (1, 14),
   (1, 15), (1, 20), (1, 21), (1, 24), (1, 27), (1, 32),
   (1, 35), (1, 44), (1, 48), (1, 49), (1, 54), (1, 55),
   (1, 63), (1, 80), (1, 98), (1, 99), (1, 120), (1, 125),
   (1, 175), (1, 224), (1, 242), (1, 384), (1, 440), (1, 539),
   (1, 2400), (1, 3024), (1, 4374), (1, 9800), (2, 3), (2, 5),
   (2, 7), (2, 9), (2, 25), (2, 33), (2, 75), (2, 243),
   (3, 4), (3, 5), (3, 7), (3, 8), (3, 11), (3, 22),
   (3, 25), (3, 32), (3, 77), (3, 125), (3, 242), (3, 1372),
   (4, 5), (4, 7), (4, 11), (4, 21), (4, 45), (4, 77),
   (4, 121), (5, 6), (5, 7), (5, 9), (5, 11), (5, 16),
   (5, 22), (5, 27), (5, 28), (5, 44), (5, 49), (5, 72),
   (5, 121), (5, 891), (5, 1024), (6, 49), (7, 8), (7, 9),
   (7, 11), (7, 15), (7, 18), (7, 20), (7, 25), (7, 33),
   (7, 48), (7, 81), (7, 121), (7, 125), (7, 128), (7, 243),
   (7, 3993), (7, 5625), (8, 25), (8, 27), (8, 55), (8, 1323),
   (9, 11), (9, 16), (9, 35), (9, 40), (9, 55), (9, 112),
   (9, 343), (9, 616), (10, 11), (11, 14), (11, 16), (11, 21),
   (11, 24), (11, 25), (11, 45), (11, 49), (11, 64), (11, 70),
   (11, 189), (11, 245), (11, 675), (11, 864), (11, 3125), (14, 121),
   (15, 49), (16, 33), (16, 105), (16, 875), (20, 343), (21, 100),
   (22, 27), (22, 125), (24, 25), (25, 56), (25, 63), (25, 96),
   (25, 231), (25, 704), (25, 2376), (27, 28), (27, 50), (27, 98),
   (27, 512), (32, 45), (32, 49), (32, 243), (32, 343), (35, 64),
   (35, 1296), (40, 81), (44, 81), (48, 77), (49, 50), (49, 72),
   (49, 176), (49, 275), (49, 576), (49, 16335), (54, 121), (55, 288),
   (55, 512), (55, 729), (64, 125), (75, 121), (77, 243), (81, 175),
   (81, 605), (81, 1250), (99, 125), (99, 2401), (100, 243), (121, 135),
   (121, 320), (121, 504), (125, 847), (128, 147), (128, 3645), (245, 484),
   (297, 343), (343, 625), (363, 512), (384, 1331), (625, 2048), (648, 3125),
   (1125, 8192), (1331, 9604), (2048, 2187), (3584, 14641)]

def four := five.filter fun t => product t % 11 != 0

def valid (t : Row) : Bool :=
  decide (0 < t.1 ∧ t.1 ≤ t.2 ∧ Nat.gcd t.1 t.2 = 1 ∧
          product t < 2^60 ∧ 2310^60 % product t = 0)

def count {A : Type} [BEq A] (panel : List Row) (f : Row → A) :=
  ((panel.map f).eraseDups).length

theorem rows_valid : five.all valid = true ∧ five.length = 190 ∧ four.length = 63 := by
  decide +kernel

theorem four_counts :
    count four (ordered 2310) = 52 ∧ count four withTwo = 63 ∧
    count four (ordered (2310^2)) = 63 := by
  decide +kernel

theorem five_counts :
    count five (ordered 2310) = 167 ∧ count five withTwo = 189 ∧
    count five (ordered (2310^2)) = 190 := by
  decide +kernel

def x : Row := (3, 1372)
def y : Row := (27, 28)
def observed (t : Row) := (withTwo t, part 11 t)

theorem twins :
    x ∈ five ∧ y ∈ five ∧ observed x = observed y ∧ total x = 1375 ∧ total y = 55 ∧
    x.1 % 9 ≠ 0 ∧ y.1 % 9 = 0 := by
  decide +kernel

-- Selected after seeing the five-prime collision.
theorem repair_count :
    count five (fun t => (withTwo t, t.1 % 9 == 0)) = 190 := by
  decide +kernel

theorem obstruction (decode : ((Nat × Nat × Nat) × Nat) × Nat → Nat) :
    ¬ (decode (observed x) = total x ∧ decode (observed y) = total y) := by
  intro h
  have same : observed x = observed y := by decide +kernel
  have impossible : total x = total y := h.1.symm.trans ((congrArg decode same).trans h.2)
  exact (by decide +kernel : total x ≠ total y) impossible

#print axioms rows_valid
#print axioms four_counts
#print axioms five_counts
#print axioms twins
#print axioms repair_count
#print axioms obstruction

end Radical
