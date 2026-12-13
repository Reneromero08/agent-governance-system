/-
A future observation can supply a missing comparison word at one or
more deadlines. One compatible row at one deadline asks for an exact
string of future disagreements. A deterministic observer can condition
its site on the entire answer prefix. All public panels can be fixed.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
-/
import Std
set_option autoImplicit false

namespace Paths
abbrev Bits := List Bool
abbrev Ask := Bits → Nat
abbrev Board := Nat → Nat → Nat → Bool
abbrev Goal := Nat × Bits

variable (ask : Ask) (board : Board)

-- History is most recent first. A demand and the coming answers are chronological.
def required (row : Nat) (past : Bits) : Bits → Bits
  | [] => []
  | b :: rest =>
    let y := xor (board past.length row (ask past)) b
    y :: required row (y :: past) rest

def follows (row : Nat) (past : Bits) : Bits → Bits → Bool
  | [], _ => true
  | _ :: _, [] => false
  | b :: rest, y :: ys =>
    (xor (board past.length row (ask past)) y == b) && follows row (y :: past) rest ys

def starts : Bits → Bits → Bool
  | [], _ => true
  | _ :: _, [] => false
  | x :: xs, y :: ys => (x == y) && starts xs ys

theorem deadline (row : Nat) (past need : Bits) :
    (required ask board row past need).length = need.length := by
  induction need generalizing past with
  | nil => rfl
  | cons x xs ih => simp [required, ih]

theorem unique_path (row : Nat) (past need answers : Bits) :
    follows ask board row past need answers =
      starts (required ask board row past need) answers := by
  induction need generalizing past answers with
  | nil => rfl
  | cons b rest ih =>
    cases answers with
    | nil => rfl
    | cons y ys =>
      simp only [follows, required, starts, ih]
      cases board past.length row (ask past) <;> cases b <;> cases y <;> rfl

-- Number of length n answer strings on which a test succeeds.
def count : Nat → (Bits → Bool) → Nat
  | 0, f => if f [] then 1 else 0
  | n+1, f => count n (fun bs => f (false :: bs)) + count n (fun bs => f (true :: bs))

theorem never (n : Nat) : count n (fun _ => false) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [count, ih]

theorem always (n : Nat) : count n (fun _ => true) = 2^n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [count, ih, Nat.pow_succ, Nat.mul_two]

theorem bounded (n : Nat) (f : Bits → Bool) : count n f ≤ 2^n := by
  induction n generalizing f with
  | zero => simp [count]; split <;> decide
  | succ n ih =>
    rw [count, Nat.pow_succ, Nat.mul_two]
    exact Nat.add_le_add (ih _) (ih _)

theorem union_bound (n : Nat) (f g : Bits → Bool) :
    count n (fun s => f s || g s) ≤ count n f + count n g := by
  induction n generalizing f g with
  | zero =>
    by_cases h : f [] = true <;> by_cases k : g [] = true <;> simp [count, h, k]
  | succ n ih =>
    simp only [count]
    have h := ih (fun bs => f (false :: bs)) (fun bs => g (false :: bs))
    have k := ih (fun bs => f (true :: bs)) (fun bs => g (true :: bs))
    omega

def volume (n d : Nat) := if d ≤ n then 2^(n-d) else 0

theorem prefix_count (n : Nat) (want : Bits) :
    count n (starts want) = volume n want.length := by
  induction n generalizing want with
  | zero => cases want <;> rfl
  | succ n ih =>
    cases want with
    | nil => exact always (n+1)
    | cons b rest =>
      rw [count]
      cases b <;> simp [starts, never, ih, volume]

theorem one_route (row : Nat) (past need : Bits) (n : Nat) :
    count n (follows ask board row past need) = volume n need.length := by
  have h := funext (unique_path ask board row past need)
  rw [h, prefix_count, deadline]

def covered (past : Bits) (goals : List Goal) (ys : Bits) :=
  goals.any (fun g => follows ask board g.1 past g.2 ys)

def capacity (n : Nat) (goals : List Goal) :=
  (goals.map (fun g => volume n g.2.length)).sum

theorem total_bound (past : Bits) (n : Nat) (gs : List Goal) :
    count n (covered ask board past gs) ≤ min (2^n) (capacity n gs) := by
  refine Nat.le_min.mpr ⟨bounded n _, ?_⟩
  induction gs with
  | nil => exact Nat.le_of_eq (never n)
  | cons g gs ih =>
    have h := union_bound n (follows ask board g.1 past g.2) (covered ask board past gs)
    rw [one_route] at h
    exact Nat.le_trans h (Nat.add_le_add_left ih _)

-- A question routes each goal to exactly one sign. If no goal has
-- expired yet, disjointly routing the mass avoids wasting capacity.
theorem first_split (n a b : Nat) (fits : a ≤ 2^n) (also : b ≤ 2^n) :
    min (2^n) a + min (2^n) b = a+b := by omega

theorem overflow (n a b : Nat) (too_many : 2^n < a) :
    min (2^n) a + min (2^n) b < a+b := by omega

#print axioms deadline
#print axioms unique_path
#print axioms never
#print axioms always
#print axioms bounded
#print axioms union_bound
#print axioms prefix_count
#print axioms one_route
#print axioms total_bound
#print axioms first_split
#print axioms overflow

end Paths
