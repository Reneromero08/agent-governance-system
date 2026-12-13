/- Error transfer and a sharp uncertainty disk for rational pairs.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace FoldBudget
set_option maxHeartbeats 1000000

-- Coordinate identity after separating the first alias and normalizing.
theorem fold (raw fine base alias rest prediction target : Rat)
    (balance : (1+base)*raw = fine+alias+rest) :
    raw-prediction-target = fine-target+(alias-prediction)+rest-base*raw := by
-- BEGIN_PROOF:fold
  grind
-- END_PROOF:fold

def total : List Rat → Rat
  | [] => 0
  | a :: t => a + total t

def growth : List Rat → Rat
  | [] => 1
  | a :: t => (1+a) * growth t

-- A single charge is a bound on one local relative perturbation.
theorem budget (xs : List Rat) (pos : ∀ x ∈ xs, 0 ≤ x) :
    0 ≤ total xs ∧ 0 ≤ growth xs ∧ (1-total xs)*growth xs ≤ 1 := by
-- BEGIN_PROOF:budget
  induction xs with
  | nil =>
    simp only [total, growth]
    grind
  | cons a t ih =>
    have ha := pos a (by simp)
    have ht := ih (by grind)
    have h := Rat.mul_nonneg ha (show 0 ≤ a+total t by grind)
    have h1 : (1-(a+total t))*(1+a) ≤ 1-total t := by grind
    have h2 := Rat.mul_le_mul_of_nonneg_right h1 ht.2.1
    have h3 := Rat.mul_nonneg (show 0 ≤ 1+a by grind) ht.2.1
    simp only [total, growth]
    grind
-- END_PROOF:budget

-- The two triangle inequalities and the measured or assumed component bounds.
theorem precise (err w target rem gap amp rho d g eps : Rat)
    (signs : 0 < w ∧ 0 ≤ d ∧ 0 ≤ eps)
    (parts : err ≤ rem+gap ∧ rem ≤ rho*w ∧ gap ≤ d*amp ∧ amp ≤ g*w)
    (distance : w ≤ target+err)
    (small : rho+d*g < (1-(rho+d*g))*eps) :
    err < eps*target := by
-- BEGIN_PROOF:precise
  have h1 := Rat.mul_le_mul_of_nonneg_left parts.2.2.2 signs.2.1
  have h2 : err ≤ (rho+d*g)*w := by grind
  have h3 := Rat.mul_pos (show 0 < (1-(rho+d*g))*eps-(rho+d*g) by grind) signs.1
  have h4 := Rat.mul_le_mul_of_nonneg_left (show (1-(rho+d*g))*w ≤ target by grind) signs.2.2
  grind
-- END_PROOF:precise

def norm2 (x y : Rat) := x*x+y*y

-- Identity behind both the acceptability disk and the minimax estimate.
theorem square (x y a c t : Rat) :
    norm2 ((1-t*t)*x-a) ((1-t*t)*y-c) - t*t*norm2 a c =
    (1-t*t)*(norm2 (x-a) (y-c)-t*t*norm2 x y) := by
-- BEGIN_PROOF:square
  unfold norm2
  grind
-- END_PROOF:square

theorem disc (x y a c t : Rat) (h : t*t < 1) :
    norm2 (x-a) (y-c) < t*t*norm2 x y ↔
    norm2 ((1-t*t)*x-a) ((1-t*t)*y-c) < t*t*norm2 a c := by
-- BEGIN_PROOF:disc
  have eq := square x y a c t
  constructor
  · intro lt
    have := Rat.mul_pos (show 0 < 1-t*t by grind)
      (show 0 < t*t*norm2 x y - norm2 (x-a) (y-c) by grind)
    grind
  · intro lt
    apply Classical.byContradiction
    intro bad
    have := Rat.mul_nonneg (show 0 ≤ 1-t*t by grind)
      (show 0 ≤ norm2 (x-a) (y-c) - t*t*norm2 x y by grind)
    grind
-- END_PROOF:disc

-- If a target (a,c) lies in the closed disk about (x,y), shrink the center.
theorem minimax (x y a c b : Rat) (h : b*b ≤ 1)
    (disk : norm2 (x-a) (y-c) ≤ b*b*norm2 x y) :
    norm2 ((1-b*b)*x-a) ((1-b*b)*y-c) ≤ b*b*norm2 a c := by
-- BEGIN_PROOF:minimax
  have eq := square x y a c b
  have := Rat.mul_nonneg (show 0 ≤ 1-b*b by grind)
    (show 0 ≤ b*b*norm2 x y - norm2 (x-a) (y-c) by grind)
  grind
-- END_PROOF:minimax

-- The two real endpoints 1-b and 1+b already forbid any smaller
-- uniform relative tolerance, even for a complex estimate (x,y).
theorem obstruction (x y b : Rat) (h : 0 ≤ b ∧ b < 1) :
    b*b*((1-b)*(1-b)) ≤ norm2 (x-(1-b)) y ∨
    b*b*((1+b)*(1+b)) ≤ norm2 (x-(1+b)) y := by
-- BEGIN_PROOF:obstruction
  have hy : 0 ≤ y*y := by
    by_cases p : 0 ≤ y
    · exact Rat.mul_nonneg p p
    · have := Rat.mul_nonneg (show 0 ≤ -y by grind) (show 0 ≤ -y by grind)
      grind
  by_cases lo : 1-b*b ≤ x
  · left
    have h1 := Rat.mul_nonneg h.1 (show 0 ≤ 1-b by grind)
    have h2 := Rat.mul_nonneg (show 0 ≤ x-(1-b)-b*(1-b) by grind)
      (show 0 ≤ x-(1-b)+b*(1-b) by grind)
    unfold norm2
    grind
  · right
    have h1 := Rat.mul_nonneg h.1 (show 0 ≤ 1+b by grind)
    have h2 := Rat.mul_nonneg (show 0 ≤ 1+b-x-b*(1+b) by grind)
      (show 0 ≤ 1+b-x+b*(1+b) by grind)
    unfold norm2
    grind
-- END_PROOF:obstruction

end FoldBudget
#print axioms FoldBudget.fold
#print axioms FoldBudget.budget
#print axioms FoldBudget.precise
#print axioms FoldBudget.square
#print axioms FoldBudget.disc
#print axioms FoldBudget.minimax
#print axioms FoldBudget.obstruction
