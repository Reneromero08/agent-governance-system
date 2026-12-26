/-
Finite bounds for coarse expansion and conditional challenges.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Expansion.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 6000000
namespace Expansion

-- With true delay d > j each pair (t,t+j) has a fresh sign at t.
-- No upper endpoint of this or any preceding pair uses that sign.
theorem fresh_root (j d s t : Nat) (h : j < d) (early : s <= t) (ht : t < j) :
    Ne ((s+j) % d) t := by
  by_cases small : s+j < d
  . rw [Nat.mod_eq_of_lt small]
    omega
  . rw [Nat.mod_eq_sub_mod (by omega : d <= s+j), Nat.mod_eq_of_lt (by omega)]
    omega

theorem fair_xor (b : Bool) : ((false ^^ b) != (true ^^ b)) = true := by
  cases b <;> rfl

def bit (b : Bool) : Nat := if b then 1 else 0
def parity (a b c x y z : Bool) :=
  ((a && x) ^^ (b && y)) ^^ (c && z)

def ones (base a b c : Bool) : Nat :=
  let test := fun x y z => bit (base ^^ parity a b c x y z)
  test false false false + test true false false + test false true false +
  test true true false + test false false true + test true false true +
  test false true true + test true true true

theorem random_mask : forall base a b c : Bool,
    Ne (a,b,c) (false,false,false) -> ones base a b c = 4 := by
  decide +kernel

-- Eight independent event flips (four per reading).
def counts : Nat -> Prod Nat Nat
  | 0 => (1,0)
  | n+1 => let v := counts n
           (24*v.1+v.2, v.1+24*v.2)

theorem event_counts : counts 8 = (115449437953,37138452672) := by decide +kernel

-- At most three latent flips per 32 equally likely transition outcomes.
theorem repeat_floor (k : Nat) (hk : k <= 3) :
    7 * (32 * 25^8) <= 10 * ((32-k)*(counts 8).1 + k*(counts 8).2) := by
  rw [event_counts]
  simp
  omega

-- Super-likelihood on a binary tree with a fixed integer scale per step.
-- Time runs from the tail of a word to its head.
abbrev Word := List Bool

structure Law (scale : Nat) where
  weight : Word -> Nat
  unit : weight [] = 1
  split : forall s, weight (false :: s) + weight (true :: s) <= scale * weight s

def mass (gain : Word -> Bool -> Nat) : Word -> Nat
  | [] => 1
  | x :: s => gain s x * mass gain s

def law (scale : Nat) (gain : Word -> Bool -> Nat)
    (h : forall s, gain s false + gain s true <= scale) : Law scale where
  weight := mass gain
  unit := rfl
  split s := by
    simp only [mass, <- Nat.add_mul]
    exact Nat.mul_le_mul_right _ (h s)

-- p is the scaled null mass. q is p times the running evidence.
-- Count full null mass down to depth n with any hit in the prefix.
def hits {b : Nat} (p q : Law b) (k : Nat) : Nat -> Word -> Nat
  | 0, s => if k * p.weight s <= q.weight s then p.weight s else 0
  | n+1, s => if k * p.weight s <= q.weight s then p.weight s * b^(n+1)
               else hits p q k n (false :: s) + hits p q k n (true :: s)

theorem limit {b : Nat} (p q : Law b) (k n : Nat) (s : Word) :
    k * hits p q k n s <= q.weight s * b^n := by
-- BEGIN_PROOF:limit
  induction n generalizing s with
  | zero =>
    rw [hits, Nat.pow_zero, Nat.mul_one]
    split
    . assumption
    . simp
  | succ n ih =>
    rw [hits]
    split
    . rw [<- Nat.mul_assoc]
      exact Nat.mul_le_mul_right _ (by assumption)
    . rw [Nat.mul_add]
      have h := Nat.add_le_add (ih (false :: s)) (ih (true :: s))
      rw [<- Nat.add_mul] at h
      have step := Nat.le_trans h (Nat.mul_le_mul_right _ (q.split s))
      rw [Nat.mul_comm b, Nat.mul_assoc, Nat.mul_comm b, <- Nat.pow_succ] at step
      exact step
-- END_PROOF:limit

theorem root_bound {b : Nat} (p q : Law b) (k n : Nat) :
    k * hits p q k n [] <= b^n := by
  simpa only [Law.unit, Nat.one_mul] using limit p q k n []

-- f may be the majority of any three earlier residual signs.
def fair (m : Nat) : Law (2*m) := law _ (fun _ _ => m) (by intro s; omega)

def groupTest (f : Word -> Bool) : Law (2*4) :=
  law _ (fun s x => if x = f s then 5 else 3) (by intro s; cases f s <;> decide)

theorem gate_bound (f : Word -> Bool) (n : Nat) :
    137600 * hits (fair 4) (groupTest f) 137600 n [] <= 8^n := by
-- BEGIN_PROOF:gate_bound
  exact root_bound _ _ _ _
-- END_PROOF:gate_bound

def proposed : Law (2*5) :=
  law _ (fun _ x => if x then 7 else 3) (by intro s; decide)

theorem fair_bound (n : Nat) :
    400 * hits (fair 5) proposed 400 n [] <= 10^n :=
  root_bound _ _ _ _

-- Under a true shorter lag, success probability is at least 7/10
-- at each disjoint pair. The reciprocal factors 5/7 and 5/3 are
-- 15/21 and 35/21. The changing probabilities need not coincide.
structure Shorter where
  den : Nat
  success : Word -> Nat
  valid : forall s, success s <= den
  floor : forall s, 7*den <= 10*success s

def shorterNull (p : Shorter) : Law (21*p.den) :=
  law _ (fun s x => if x then 21*p.success s else 21*(p.den-p.success s))
    (by intro s; have := p.valid s; simp; omega)

def shorterTest (p : Shorter) : Law (21*p.den) :=
  law _ (fun s x => if x then 15*p.success s else 35*(p.den-p.success s))
    (by intro s; have := p.valid s; have := p.floor s; simp; omega)

theorem shorter_bound (p : Shorter) (n : Nat) :
    400 * hits (shorterNull p) (shorterTest p) 400 n [] <= (21*p.den)^n :=
  root_bound _ _ _ _

-- Denominators may be cleared to a common mass. Conditional bounds
-- at each history survive averaging. No independence across gates.
theorem weighted (k a b denA denB x y : Nat) (ha : k*a <= denA) (hb : k*b <= denB) :
    k*(x*a+y*b) <= x*denA + y*denB := by
  rw [Nat.mul_add, Nat.mul_left_comm k x, Nat.mul_left_comm k y]
  exact Nat.add_le_add (Nat.mul_le_mul_left _ ha) (Nat.mul_le_mul_left _ hb)

theorem pool (xs : List Nat) (k den : Nat)
    (h : forall x, List.Mem x xs -> k*x <= den) :
    k * xs.sum <= xs.length * den := by
  induction xs with
  | nil => simp
  | cons a rest ih =>
    have h1 := h a (.head _)
    have h2 := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    rw [List.sum_cons, List.length_cons, Nat.mul_add, Nat.succ_mul]
    omega

theorem shared_budget (gates : List Nat) (a b den : Nat)
    (len : gates.length <= 8*86)
    (bound : forall x, List.Mem x gates -> 137600*x <= den)
    (first : 400*a <= den) (second : 400*b <= den) :
    100 * (gates.sum + a + b) <= den := by
-- BEGIN_PROOF:shared_budget
  have h := Nat.le_trans (pool gates _ _ bound) (Nat.mul_le_mul_right den len)
  omega
-- END_PROOF:shared_budget

end Expansion

#print axioms Expansion.fresh_root
#print axioms Expansion.fair_xor
#print axioms Expansion.random_mask
#print axioms Expansion.event_counts
#print axioms Expansion.repeat_floor
#print axioms Expansion.limit
#print axioms Expansion.root_bound
#print axioms Expansion.gate_bound
#print axioms Expansion.fair_bound
#print axioms Expansion.shorter_bound
#print axioms Expansion.weighted
#print axioms Expansion.pool
#print axioms Expansion.shared_budget
