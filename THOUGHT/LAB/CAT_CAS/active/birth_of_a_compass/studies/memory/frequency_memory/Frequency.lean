/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
-/
import Std
set_option autoImplicit false
namespace Frequency

-- Multiplicities along an ordered edge history within a single
-- surviving population. Their sum counts touches at its vertices.
def compatible (xs : List Nat) := ∀ v ∈ xs, v = 1 ∨ v = 2

theorem incidence (xs : List Nat) (h : compatible xs) :
    xs.prod * 2 ^ xs.length = 2 ^ xs.sum := by
  induction xs with
  | nil => simp
  | cons v xs ih =>
    have ht : compatible xs := fun a ha => h a (by simp [ha])
    have hv : v * 2 = 2 ^ v := by
      rcases h v (by simp) with hv | hv <;> rw [hv] <;> decide
    rw [List.prod_cons, List.length_cons, List.sum_cons, Nat.pow_succ,
        Nat.pow_add, ← ih ht, ← hv]
    ac_rfl

theorem sufficient (xs ys : List Nat) (h : compatible xs) (g : compatible ys)
    (clock : xs.length = ys.length) (touches : xs.sum = ys.sum) :
    xs.prod = ys.prod := by
  have hx := incidence xs h
  rw [clock, touches, ← incidence ys g] at hx
  exact Nat.eq_of_mul_eq_mul_right (Nat.pow_pos (by decide)) hx

theorem support (xs : List Nat) (h : compatible xs) : 0 < xs.prod := by
  have hp : 0 < 2 ^ xs.sum := Nat.pow_pos (by decide)
  rw [← incidence xs h] at hp
  by_cases eq : xs.prod = 0
  · simp [eq] at hp
  · omega

-- Decisions for distinct public readings are separable. In each
-- pair the first count is a purchase and the second a continuation.
def branch (buy : Bool) (g : Nat × Nat) := if buy then g.1 else g.2
def best (g : Nat × Nat) := max g.1 g.2

theorem greedy (g : Nat × Nat) :
    branch (decide (g.2 ≤ g.1)) g = best g := by
  unfold branch best
  simp only [decide_eq_true_eq]
  split <;> omega

theorem bound (xs : List (Bool × (Nat × Nat))) :
    (xs.map fun p => branch p.1 p.2).sum ≤ (xs.map fun p => best p.2).sum := by
  induction xs with
  | nil => simp
  | cons p xs ih =>
    simp only [List.map_cons, List.sum_cons]
    apply Nat.add_le_add _ ih
    unfold branch best
    split <;> omega

-- Raw joint counts share the same global denominator for each prefix.
-- Waiting below assumes the best possible continuation.
def balanced : Nat × Nat := (2134971692019010518, 2092045177234158566)
def skewed : Nat × Nat := (2411425745997521682, 2415905557801836058)

theorem reversal : balanced.2 < balanced.1 ∧ skewed.1 < skewed.2 := by decide

theorem commonAction (buy : Bool) :
    branch buy balanced + branch buy skewed + 4479811804314376 ≤
      best balanced + best skewed := by
  cases buy <;> decide

-- Given the per-population floors, bonuses paid by any competing
-- policy are at least those implied by the floors.
theorem bonuses (xs : List (Nat × Nat × Nat))
    (floors : ∀ p ∈ xs, p.2.1 ≤ p.2.2) :
    (xs.map fun p => p.1 * p.2.1).sum ≤ (xs.map fun p => p.1 * p.2.2).sum := by
  induction xs with
  | nil => simp
  | cons p xs ih =>
    simp only [List.map_cons, List.sum_cons]
    have h := floors p (by simp)
    exact Nat.add_le_add (Nat.mul_le_mul_left p.1 h)
      (ih (fun q hq => floors q (by simp [hq])))

theorem ceiling (unit score extra required optimum : Nat)
    (bound : unit * score + extra ≤ optimum) (floor : required ≤ extra) :
    unit * score ≤ optimum - required := by omega

-- For fixed incidence counts the two surviving families also
-- give a strict reversal. Counts are bound to the replay in Python.
def smallFamily : Nat × Nat := (1056840865628333181, 1082452938534198744)
def largeFamily : Nat × Nat := (1224879272885525397, 1223378412725301222)

theorem otherReversal : smallFamily.1 < smallFamily.2 ∧ largeFamily.2 < largeFamily.1 := by
  decide

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

def resetCounts : List Nat :=
  [2270070087571672359727, 1347881284805207311920, 2035595099538323501359, 2035595099538323501359,
    2582731840964466782697, 2035595099538323501359, 3171526114811959871522, 3446460811780563335690,
    3289468538624422687560, 2270070087571672359727, 2035595099538323501359, 2582731840964466782697,
    3446460811780563335690, 3289468538624422687560, 3484946006702767834076, 2035595099538323501359,
    3446460811780563335690, 3171526114811959871522, 3289468538624422687560, 2035595099538323501359,
    2270070087571672359727, 2582731840964466782697, 3446460811780563335690, 3484946006702767834076,
    3289468538624422687560, 3446460811780563335690, 3446460811780563335690, 3484946006702767834076,
    3810358262434831844421, 3681845811203435418041, 3681845811203435418041, 3171526114811959871522,
    3289468538624422687560, 3289468538624422687560, 3681845811203435418041, 2241977767743751177028,
    2567303625492095545046, 2567303625492095545046, 1081364185190638478704, 2241977767743751177028,
    2241977767743751177028, 3343657168895587615956, 2849468086153527622088, 2305394934895892902771,
    2305394934895892902771, 2567303625492095545046, 2849468086153527622088, 2305394934895892902771,
    3579062677335328877180, 3132656649090527452212, 3258284281498734349215, 2567303625492095545046,
    1081364185190638478704, 2305394934895892902771, 3258284281498734349215, 2849468086153527622088,
    2567303625492095545046, 2305394934895892902771, 3579062677335328877180, 3258284281498734349215,
    3132656649090527452212, 2567303625492095545046, 2305394934895892902771, 1081364185190638478704,
    3258284281498734349215, 3579062677335328877180, 3258284281498734349215, 3258284281498734349215,
    3395482051691380724112, 3132656649090527452212]
def protectedCounts : List Nat :=
  [2376068211615904067318, 1428997873343026714968, 2144890347469741561671, 2144890347469741561671,
    2621739376348622148228, 2144890347469741561671, 3468996829367179944746, 3499296883543119876803,
    3446329628537179757758, 2376068211615904067318, 2144890347469741561671, 2621739376348622148228,
    3499296883543119876803, 3446329628537179757758, 3550951838342654952280, 2144890347469741561671,
    3499296883543119876803, 3468996829367179944746, 3446329628537179757758, 2144890347469741561671,
    2376068211615904067318, 2621739376348622148228, 3499296883543119876803, 3550951838342654952280,
    3446329628537179757758, 3499296883543119876803, 3499296883543119876803, 3550951838342654952280,
    3810372511923647061336, 3737074701429933426882, 3737074701429933426882, 3468996829367179944746,
    3446329628537179757758, 3446329628537179757758, 3737074701429933426882, 2249501527474930930944,
    2737070143476586687256, 2737070143476586687256, 1506305252851166968926, 2249501527474930930944,
    2249501527474930930944, 3343675539627480477432, 2947790087707515368234, 2358217538288154203333,
    2358217538288154203333, 2737070143476586687256, 2947790087707515368234, 2358217538288154203333,
    3634713476025103127474, 3392070067788540234774, 3423447615834575165994, 2737070143476586687256,
    1506305252851166968926, 2358217538288154203333, 3423447615834575165994, 2947790087707515368234,
    2737070143476586687256, 2358217538288154203333, 3634713476025103127474, 3423447615834575165994,
    3392070067788540234774, 2737070143476586687256, 2358217538288154203333, 1506305252851166968926,
    3423447615834575165994, 3634713476025103127474, 3423447615834575165994, 3423447615834575165994,
    3699327163104500947704, 3392070067788540234774]

def improves : List Nat → List Nat → Bool
  | [], [] => true
  | a :: xs, b :: ys => decide (a < b) && improves xs ys
  | _, _ => false

theorem everyPopulation : resetCounts.length = 70 ∧
    improves resetCounts protectedCounts = true ∧
    protectedCounts.sum = 206393520137749452227748 := by
  decide +kernel

-- The inputs to the numerical bound come from the finite evaluation.
def optimum : Nat := 4207744645138043092987620
def minimumBonus : Nat := 3175762651388925240145521

theorem gap : 5 * protectedCounts.sum ≤ optimum - minimumBonus ∧
    (optimum - minimumBonus - 5 * protectedCounts.sum) * 1000000 <
      11 * (5 * 70 * 12 ^ 20) := by
  decide +kernel

end Frequency
#print axioms Frequency.incidence
#print axioms Frequency.sufficient
#print axioms Frequency.support
#print axioms Frequency.greedy
#print axioms Frequency.bound
#print axioms Frequency.reversal
#print axioms Frequency.commonAction
#print axioms Frequency.bonuses
#print axioms Frequency.ceiling
#print axioms Frequency.otherReversal
#print axioms Frequency.everyPopulation
#print axioms Frequency.gap
