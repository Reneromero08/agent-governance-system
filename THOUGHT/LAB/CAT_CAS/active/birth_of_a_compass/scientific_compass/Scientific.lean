/-
Decision value under an announced confidence requirement.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Scientific.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
-/
import Std
set_option autoImplicit false

namespace Scientific

-- We count accepted frames. Divide by twice the frame count for the mean
-- over two equally frequent requirements. The equality holds for any two
-- actions, without independence assumptions or a probability distribution.
def gain (a b c d : Nat) :=
  min (a-b) (d-c) + min (b-a) (c-d)

theorem switch_value (a b c d : Nat) :
    max a b + max c d = max (a+c) (b+d) + gain a b c d := by
  unfold gain
  omega

theorem strict_iff (a b c d : Nat) :
    max (a+c) (b+d) < max a b + max c d <->
    (a < b /\ d < c) \/ (b < a /\ c < d) := by
  omega

-- x and y are compatible votes. The threshold is t/u.
theorem alternative_budget (x y t u : Nat) (h : t <= u) :
    (x+y)*t <= max x y*u <-> min x y*u <= (x+y)*(u-t) := by
  have split : x+y = max x y + min x y := by omega
  have eq := congrArg (fun z => z*u) split
  change (x+y)*u = (max x y + min x y)*u at eq
  rw [Nat.add_mul (max x y)] at eq
  rw [Nat.mul_sub]
  have le := Nat.mul_le_mul_left (x+y) h
  omega

-- The full R scores share a positive factor. Squaring and dividing by
-- sigma^8 / den^2 leaves num^2 for AB and 3*den^2 for AC.
theorem formula_prefers_ac (num den : Nat) (h : 0 < num) (hd : num <= den) :
    num*num < 3*(den*den) := by
  have le := Nat.mul_le_mul hd hd
  have pos := Nat.mul_pos h h
  omega

namespace Pilot

abbrev Perm := List Nat

-- Zero-based versions of the public buttons, with query 0,3.
def A : Perm := [1,0,3,2,5,4]
def B : Perm := [0,3,2,1,4,5]
def C : Perm := [5,2,1,4,3,0]

def perms : Nat -> List Perm
  | 0 => [[]]
  | n+1 => (perms n).flatMap fun p => (List.range (n+1)).map fun i => p.insertIdx i n

def commutes (a p : Perm) := (List.range 6).all fun i =>
  p.getD (a.getD i 0) 0 == a.getD (p.getD i 0) 0

def actions (r : Perm) :=
  (perms 6).filter fun p => commutes A p && commutes r p

def keep (a : Perm) (z : Nat) := (List.range 6).all fun i =>
  z.testBit i == z.testBit (a.getD i 0)

def signs (r : Perm) :=
  (List.range 64).filter fun z => keep A z && keep r z

def endpoints (p : Perm) :=
  let i := p.getD 0 0
  let j := p.getD 3 0
  (min i j, max i j)

def bins (r : Perm) := (actions r).map endpoints

set_option maxHeartbeats 4000000 in
theorem permutations_checked : (perms 6).length = 720 /\
    (bins B).length = 4 /\ (bins B).count (0,3) = 2 /\ (bins B).count (1,2) = 2 /\
    (bins C).length = 6 /\ (bins C).count (0,3) = 2 /\ (bins C).count (1,4) = 2 /\
    (bins C).count (2,5) = 2 := by
  decide +kernel

theorem signs_checked : (signs B).length = 4 /\ (signs C).length = 2 /\
    ((signs B) ++ (signs C)).all (fun z => z.testBit 0 == z.testBit 3) = true := by
  decide +kernel

def same (x i j : Nat) : Nat := (x.testBit i == x.testBit j).toNat

def majority (yes total : Nat) := max yes (total-yes)

-- Uniform on 64 sign vectors. Each unsigned image is repeated twice.
-- The allowed signs cancel at the queried endpoints.
def ab (x : Nat) := majority (same x 0 3 + same x 1 2) 2
def ac (x : Nat) := majority (same x 0 3 + same x 1 4 + same x 2 5) 3

def count (votes : Nat -> Nat) (total t u : Nat) :=
  (List.range 64).countP fun x => decide (total*t <= votes x*u)

theorem reversal :
    count ab 2 2 3 = 32 /\ count ac 3 2 3 = 64 /\
    count ab 2 1 1 = 32 /\ count ac 3 1 1 = 16 /\
    gain (count ab 2 2 3) (count ac 3 2 3) (count ab 2 1 1) (count ac 3 1 1) = 16 := by
  decide +kernel

-- Numerators of six times the posterior absolute bias on each state.
def scaled (v : Nat -> Nat) (total x : Nat) := (2*v x-total)*6/total
def moments (f : Nat -> Nat) :=
  (((List.range 64).map f).sum, ((List.range 64).map fun x => f x*f x).sum)

theorem equal_signal : moments (scaled ab 2) = (192,1152) /\
    moments (scaled ac 3) = (192,768) := by
  decide +kernel

end Pilot
end Scientific

#print axioms Scientific.switch_value
#print axioms Scientific.strict_iff
#print axioms Scientific.alternative_budget
#print axioms Scientific.formula_prefers_ac
#print axioms Scientific.Pilot.permutations_checked
#print axioms Scientific.Pilot.signs_checked
#print axioms Scientific.Pilot.reversal
#print axioms Scientific.Pilot.equal_signal
