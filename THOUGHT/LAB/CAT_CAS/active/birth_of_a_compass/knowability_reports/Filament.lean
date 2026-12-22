/-
FRAME: readout
OFF-FRAME: retrospective measurement bounds on anonymous binary records
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_filament.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test whether aggregate discoveries survive every shallower experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference on fixed training trajectories
-/
import Std
set_option autoImplicit false

namespace Filament
variable {I : Type}

-- One output cell of a program unrolled as binary decisions.
inductive Test (I : Type) : Nat → Type where
  | leaf (a : Int) : Test I 0
  | ask {n : Nat} (i : I) (l r : Test I n) : Test I (n+1)

def value {n : Nat} (p : Test I n) (w : I → Bool) : Int :=
  match p with
  | .leaf a => a
  | .ask i l r => if w i then value r w else value l w

def term (s : List I) (w : I → Bool) : Int :=
  match s with
  | [] => 1
  | i::u => if w i then term u w else 0

def score (rows : List (I → Bool)) (f : (I → Bool) → Int) : Int :=
  (rows.map f).sum

def moment (rows : List (I → Bool)) (s : List I) : Int :=
  score rows (term s)

def evaluate (m : List I → Int) {n : Nat} (p : Test I n) (s : List I) : Int :=
  match p with
  | .leaf a => m s * a
  | .ask i l r => evaluate m l s - evaluate m l (i::s) + evaluate m r (i::s)

theorem expand {n : Nat} (p : Test I n) (rows : List (I → Bool)) (s : List I) :
    evaluate (moment rows) p s = score rows (fun w => term s w * value p w) := by
-- BEGIN_PROOF:expand
  induction p generalizing s with
  | leaf a =>
    simp only [evaluate, moment, score, value]
    induction rows with
    | nil => simp
    | cons w ws ih => simp only [List.map_cons, List.sum_cons, Int.add_mul, ih]
  | ask i l r il ir =>
    rw [evaluate, il, il, ir]
    clear il ir
    simp only [score, value]
    induction rows with
    | nil => simp
    | cons w ws ih =>
      simp only [List.map_cons, List.sum_cons]
      simp only [term] at ih
      cases h : w i <;> simp only [term, h, Bool.false_eq_true, ite_false, ite_true, Int.zero_mul] <;> omega
-- END_PROOF:expand

theorem limited {n : Nat} (p : Test I n) (a b : List I → Int) (s : List I)
    (same : ∀ u, u.length ≤ s.length + n → a u = b u) :
    evaluate a p s = evaluate b p s := by
-- BEGIN_PROOF:limited
  induction p generalizing s with
  | leaf x => rw [evaluate, evaluate, same s (by omega)]
  | ask i l r il ir =>
    rw [evaluate, evaluate, il s (by intro u h; apply same; omega),
      il (i::s) (by intro u h; apply same; simp only [List.length_cons] at h; omega),
      ir (i::s) (by intro u h; apply same; simp only [List.length_cons] at h; omega)]
-- END_PROOF:limited

theorem blind {n : Nat} (p : Test I n) (a b : List (I → Bool))
    (same : ∀ u, u.length ≤ n → moment a u = moment b u) :
    score a (value p) = score b (value p) := by
-- BEGIN_PROOF:blind
  have h := limited p (moment a) (moment b) [] (by simpa using same)
  rw [expand, expand] at h
  simpa only [term, Int.one_mul] using h
-- END_PROOF:blind

-- Clear common positive denominators before using this comparison.
theorem obstruction {A : Type} (loss₀ loss₁ : A → Nat) (u v : Nat)
    (gap : ∀ x, u + v < loss₀ x + loss₁ x) :
    ¬ ∃ x, loss₀ x ≤ u ∧ loss₁ x ≤ v := by
-- BEGIN_PROOF:obstruction
  rintro ⟨x, h, k⟩
  specialize gap x
  omega
-- END_PROOF:obstruction

end Filament
#print axioms Filament.expand
#print axioms Filament.limited
#print axioms Filament.blind
#print axioms Filament.obstruction
