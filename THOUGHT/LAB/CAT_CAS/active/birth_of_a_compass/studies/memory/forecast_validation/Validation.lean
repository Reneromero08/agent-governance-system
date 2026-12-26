/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
-/
import Std
set_option autoImplicit false
namespace ValidationStudy

-- One scalar output of a held-out law. Summing yields the Gram formula.
theorem gainIdentity (x w t : Int) :
    x*x - (x-t*w)*(x-t*w) = t*(2*x*w-t*(w*w)) := by
  rw [show (2 : Int) = 1+1 by rfl]
  simp only [Int.mul_sub, Int.mul_add, Int.mul_one,
             Int.mul_comm, Int.mul_left_comm]
  omega

theorem orderedThreshold (value a b cost : Int) (h : a ≤ b) (c : 0 ≤ cost) :
    value - b*cost ≤ value - a*cost := by
  have p := Int.mul_le_mul_of_nonneg_right h c
  omega

def magnitude (x : Int) := if 0 ≤ x then x else -x

theorem cubeBound (xs : List (Int × Int)) (q : Int)
    (h : ∀ p ∈ xs, -q ≤ p.2 ∧ p.2 ≤ q) :
    (xs.map (fun p => p.1*p.2)).sum ≤ (xs.map (fun p => magnitude p.1)).sum*q := by
  induction xs with
  | nil => simp
  | cons p ps ih =>
    obtain ⟨lo, hi⟩ := h p (by simp)
    have tail := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    have head : p.1*p.2 ≤ magnitude p.1*q := by
      unfold magnitude
      rcases Decidable.em (0 ≤ p.1) with pos | pos
      · rw [ite_eq_left pos]
        exact Int.mul_le_mul_of_nonneg_left hi pos
      · rw [ite_eq_right pos]
        have v := Int.mul_le_mul_of_nonneg_left lo (show 0 ≤ -p.1 by omega)
        rw [Int.neg_mul, Int.neg_mul, Int.mul_neg] at v
        rw [Int.neg_mul]
        omega
    simp only [List.map_cons, List.sum_cons, Int.add_mul]
    exact Int.add_le_add head tail

-- A single wager, corrected for the worst excess in its expectation.
theorem oneError (mean target excess cut : Int)
    (cover : mean ≤ target + excess) (bad : target ≤ cut) :
    mean - cut - excess ≤ 0 := by omega

-- All tests on a ray use common denominators and nonnegative factors.
theorem productOrder (l : List (Nat × Nat)) (h : ∀ x ∈ l, x.1 ≤ x.2) :
    (l.map Prod.fst).prod ≤ (l.map Prod.snd).prod := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    have a := h x (by simp)
    have b := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    simp only [List.map_cons, List.prod_cons]
    exact Nat.mul_le_mul a b

-- If any bad size passed, the smallest bad size passed by that time.
theorem nested (l : List (Nat × Nat)) (den : Nat)
    (order : ∀ x ∈ l, x.1 ≤ x.2) (passed : 20*den ≤ (l.map Prod.fst).prod) :
    20*den ≤ (l.map Prod.snd).prod := Nat.le_trans passed (productOrder l order)

-- Finite tree of disjoint stopped prefixes. First index is available
-- evidence mass, second is stopped probability, scaled to common units.
inductive Test : Nat → Nat → Prop where
  | keep (s : Nat) : Test s 0
  | pass (s m : Nat) (h : 20*m ≤ s) : Test s m
  | split {s u v l r : Nat} (h : u+v ≤ s)
      (left : Test u l) (right : Test v r) : Test s (l+r)

theorem budget {s m : Nat} (t : Test s m) : 20*m ≤ s := by
  induction t with
  | keep => omega
  | pass s m h => exact h
  | split h _ _ a b => omega

-- Conditional non-expansion at a node with a finite response alphabet.
theorem correctedMean (l : List (Nat × Nat)) (d : Nat)
    (h : (l.map (fun p => p.1*p.2)).sum ≤ d*(l.map Prod.fst).sum) (w : Nat) :
    w*(l.map (fun p => p.1*p.2)).sum ≤ w*d*(l.map Prod.fst).sum := by
  rw [Nat.mul_assoc]
  exact Nat.mul_le_mul_left w h

-- All offsets of a balanced vector have zero total at every coordinate.
theorem phaseCancellation (responses : List Int) (c : Int)
    (h : responses.sum = 0) :
    (responses.map (fun x => x-c)).sum = -(responses.length : Int)*c := by
  have aux : ∀ zs : List Int,
      (zs.map (fun x => x-c)).sum = zs.sum - (zs.length : Int)*c := by
    intro zs
    induction zs with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_succ, ih,
                 Int.add_mul, Int.one_mul]
      omega
  rw [aux, h, Int.neg_mul]
  omega

def row : List Int := [1792, 16, -256, 32, 128, -64, -64, 128, 32, -256, 16]

theorem cycleEdges :
    ∀ i : Fin 11, i.val ≠ 0 →
      (row[i.val]?.getD 0 = -256 ↔ i.val = 2 ∨ i.val = 9) ∧
      (row[i.val]?.getD 0).natAbs ≤ 256 ∧ row[i.val]?.getD 0 ≠ 256 := by
  decide +kernel

-- After moving the unique zero to the origin, generate ten-place
-- words with five positive and five negative sites.
def strings : Nat → Nat → List (List Bool)
  | 0, 0 => [[]]
  | 0, _+1 => []
  | n+1, 0 => [List.replicate (n+1) false]
  | n+1, k+1 => ((strings n (k+1)).map (false :: ·)) ++
      ((strings n k).map (true :: ·))

def word : List Bool → Nat
  | [] => 0
  | b :: xs => (if b then 1 else 0) + 2*word xs

def opposite (xs : List Bool) := xs.map Bool.not
def special (xs : List Bool) : Bool := xs.reverse == opposite xs
def leader (xs : List Bool) : Bool :=
  decide (word xs ≤ word xs.reverse ∧ word xs ≤ word (opposite xs) ∧
          word xs ≤ word (opposite xs.reverse))

def small : Nat := 16
def large : Nat := 55
def classes : Nat := 71
def patterns : Nat := 2772

set_option maxHeartbeats 4000000 in
theorem anchoredCounts :
    (strings 10 5).length = 252 ∧ ((strings 10 5).filter special).length = 32 ∧
    ((strings 10 5).filter leader).length = classes ∧
    (((strings 10 5).filter leader).filter special).length = small := by
  decide +kernel

theorem classCount : small + large = classes ∧ 22*small + 44*large = patterns ∧
    252*11 = patterns := by decide +kernel

theorem packetBits : 2^6 < classes ∧ classes ≤ 2^7 := by decide +kernel

def charges : List Nat := [512, 768, 1280]
def costs : List Nat := [67584, 101376, 168960]

theorem equalBudgets :
    [8,16,32].map (fun k : Nat => k*(32+256/k)) = charges ∧
    [8,16,32].map (fun k : Nat => 288+(k-1)*32) = charges := by decide +kernel

theorem matchingCost : charges.map (fun x => 132*x) = costs ∧
    7*(32-1) < 32*132 := by decide +kernel

def trials : Nat := 256
def wins : Nat := 228
def losses : Nat := 28
def correct : Nat := 206

theorem judgments : wins+losses = trials ∧ correct < wins ∧
    trials-correct = 50 := by decide +kernel

end ValidationStudy
#print axioms ValidationStudy.gainIdentity
#print axioms ValidationStudy.orderedThreshold
#print axioms ValidationStudy.cubeBound
#print axioms ValidationStudy.oneError
#print axioms ValidationStudy.productOrder
#print axioms ValidationStudy.nested
#print axioms ValidationStudy.budget
#print axioms ValidationStudy.correctedMean
#print axioms ValidationStudy.phaseCancellation
#print axioms ValidationStudy.cycleEdges
#print axioms ValidationStudy.anchoredCounts
#print axioms ValidationStudy.classCount
#print axioms ValidationStudy.packetBits
#print axioms ValidationStudy.equalBudgets
#print axioms ValidationStudy.matchingCost
#print axioms ValidationStudy.judgments
