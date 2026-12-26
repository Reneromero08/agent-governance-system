/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
-/
import Std
set_option autoImplicit false
namespace Hidden

def tickets (hi near : Bool) : Nat :=
  if hi then (if near then 15 else 1) else (if near then 1 else 9)

theorem flat (a : Bool) : 4 * tickets true a + 7 * tickets false a = 67 := by
  cases a <;> decide

theorem repeatWeight (a : Bool) :
    4 * tickets true a ^ 2 + 7 * tickets false a ^ 2 =
    (if a then 907 else 571) := by
  cases a <;> decide

-- hh, ll and d give the counts of high/high, low/low and each
-- direction of a mismatch at an offset. Compare with a full turn.
theorem strictPeak (hh ll d : Nat) (change : 0 < d) :
    10884 * hh + 6852 * ll + 2 * 1476 * d <
    10884 * (hh+d) + 6852 * (ll+d) := by omega

theorem recoverMoment (lower a b k : Nat)
    (same : lower + 14 ^ k * a = lower + 14 ^ k * b) : a = b := by
  exact Nat.eq_of_mul_eq_mul_left (Nat.pow_pos (by decide : 0 < 14))
    (Nat.add_left_cancel same)

def bit (x i : Nat) : Nat := (x >>> (i % 22)) % 2
def ticks := List.range 22
def pairs (x : Nat) : List Nat :=
  ticks.map fun lag => (ticks.map fun i => bit x i * bit x (i+lag)).sum
def spins (x : Nat) : List Nat :=
  ticks.map fun s => (ticks.map fun i => bit x (s+i) * 2^i).sum
def flips (x : Nat) : List Nat :=
  ticks.map fun s => (ticks.map fun i => bit x (s+22-i) * 2^i).sum
def runs (x : Nat) : Nat :=
  (ticks.map fun i => bit x i * bit x (i+1) * bit x (i+2)).sum
def q (x i : Nat) := 1 + 14 * bit x i
def two (x : Nat) := (ticks.map fun i => q x i * q x (i+1)).sum
def three (x : Nat) := (ticks.map fun i => q x i * q x (i+1) * q x (i+2)).sum

set_option maxHeartbeats 2000000 in
theorem samePairs : pairs 1751 = pairs 9193 ∧ (pairs 1751).head? = some 8 := by
  decide +kernel

set_option maxHeartbeats 2000000 in
theorem unrelated :
    9193 ∉ spins 1751 ∧ 9193 ∉ flips 1751 ∧
    (spins 1751).Nodup ∧ (spins 9193).Nodup := by
  decide +kernel

theorem triples : runs 1751 = 1 ∧ runs 9193 = 3 := by decide +kernel

theorem history : two 1751 = 1030 ∧ two 9193 = 1030 := by decide +kernel

theorem odds : three 1751 = 5454 ∧ three 9193 = 10942 := by decide +kernel

theorem opposite :
    11 * three 1751 < 67 * two 1751 ∧ 67 * two 9193 < 11 * three 9193 := by
  rw [odds.1, odds.2, history.1, history.2]
  decide

theorem impossible (choose : List Nat → Bool) :
    ¬ (choose (pairs 1751) = false ∧ choose (pairs 9193) = true) := by
  rw [samePairs.1]
  simp

theorem orbit :
    ((List.range 10).map (fun j => 7^j % 11)) = [1,7,5,2,3,10,4,6,9,8] ∧
    7^10 % 11 = 1 := by decide +kernel

def row (m r n : Nat) :=
  ((List.range m).map (fun i => ((n >>> i) % 2) * r^i)).sum % 7

theorem rowCodes :
    (List.range 4).map (row 2 6) = [0,1,6,0] ∧
    (List.range 8).map (row 3 2) = [0,1,2,3,4,5,6,0] ∧
    (List.range 8).map (row 3 4) = [0,1,4,5,2,3,6,0] := by decide +kernel

-- Assume the ratio identity from equality of the second and
-- third products off the multiples of 11. The powers of the
-- first ratio then determine every ratio on that set.
theorem propagate {K : Type} (p : Nat) (mul : K → K → K) (ratio pow : Nat → K)
    (base : ratio 1 = pow 1)
    (powers : ∀ i j, mul (pow i) (pow j) = pow (i+j))
    (step : ∀ i j, i + j < p → i % 11 ≠ 0 → j % 11 ≠ 0 → (i+j) % 11 ≠ 0 →
       ratio (i+j) = mul (ratio i) (ratio j))
    (k : Nat) (small : k < p) (good : k % 11 ≠ 0) : ratio k = pow k := by
  induction k using Nat.strongRecOn with
  | ind k ih =>
    by_cases h : k = 1
    · exact h ▸ base
    have split : ∃ i j, i < k ∧ j < k ∧ i % 11 ≠ 0 ∧ j % 11 ≠ 0 ∧ i+j = k := by
      by_cases prev : (k-1) % 11 = 0
      · exact ⟨k-2, 2, by omega, by omega, by omega, by decide, by omega⟩
      · exact ⟨k-1, 1, by omega, by omega, by omega, by decide, by omega⟩
    obtain ⟨i, j, hi, hj, oi, oj, eq⟩ := split
    have hstep := step i j (by omega) oi oj (by omega)
    rw [ih i hi (by omega) oi, ih j hj (by omega) oj, powers, eq] at hstep
    exact hstep

theorem closePhase {K : Type} (p : Nat) (mul : K → K → K) (ratio pow : Nat → K)
    (one : K) (pos : p > 1)
    (powers : ∀ i j, mul (pow i) (pow j) = pow (i+j))
    (ends : ratio (p-1) = pow (p-1) ∧ ratio 1 = pow 1)
    (pair : mul (ratio (p-1)) (ratio 1) = one) : pow p = one := by
  rw [ends.1, ends.2, powers, Nat.sub_add_cancel (by omega : 1 ≤ p)] at pair
  exact pair

end Hidden
#print axioms Hidden.flat
#print axioms Hidden.repeatWeight
#print axioms Hidden.strictPeak
#print axioms Hidden.recoverMoment
#print axioms Hidden.samePairs
#print axioms Hidden.unrelated
#print axioms Hidden.triples
#print axioms Hidden.history
#print axioms Hidden.odds
#print axioms Hidden.opposite
#print axioms Hidden.impossible
#print axioms Hidden.orbit
#print axioms Hidden.rowCodes
#print axioms Hidden.propagate
#print axioms Hidden.closePhase
