/-
Conditional error bounds for lag discovery on a finite horizon.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Timescale.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 6000000

namespace Timescale

-- Each wrong mask leaves four zeros and four ones, even conditional
-- on the comparison bit from an arbitrary past lag.
def bit (b : Bool) : Nat := if b then 1 else 0
def response (a b c x y z : Bool) :=
  ((a && x) ^^ (b && y)) ^^ (c && z)

def ones (base a b c u v w : Bool) : Nat :=
  let test := fun x y z => bit ((base ^^ response a b c x y z) ^^ response u v w x y z)
  test false false false + test true false false + test false true false +
  test true true false + test false false true + test true false true +
  test false true true + test true true true

theorem balanced : forall base a b c u v w : Bool,
    Ne (a,b,c) (u,v,w) -> ones base a b c u v w = 4 := by
  decide +kernel

-- Read words with the most recent observation first. Both likelihood
-- trees use the same per-tick denominator 16*25^4.
abbrev Word := List Bool
abbrev scale : Nat := 6250000

structure Law where
  weight : Word -> Nat
  start : weight [] = 1
  split : forall s, weight (false :: s) + weight (true :: s) = scale * weight s

inductive Lane where
  | empty
  | sampled (left right : Nat)

def Lane.mass : Lane -> Nat
  | .empty => 1
  | .sampled a b => a+b

def Lane.read (x : Bool) : Lane -> Lane
  | .empty => if x then .sampled (8*55392) (8*335233) else .sampled (8*335233) (8*55392)
  | .sampled a b =>
    let u := 15*a+b
    let v := a+15*b
    if x then .sampled (u*55392) (v*335233) else .sampled (u*335233) (v*55392)

theorem lane_split (s : Lane) :
    (s.read false).mass + (s.read true).mass = scale * s.mass := by
  cases s <;> simp [Lane.read, Lane.mass, scale] <;> omega

def total : List Lane -> Nat
  | [] => 1
  | x :: xs => x.mass * total xs

theorem tail_mass (q : List Lane) (s : Lane) :
    total (q ++ [s]) = total q * s.mass := by
  induction q with
  | nil => simp [total]
  | cons x xs ih => simp [total, ih, Nat.mul_assoc]

abbrev Bank := Prod Lane (List Lane)

def step (b : Bank) (x : Bool) : Bank :=
  match b.2 with
  | [] => (b.1.read x, [])
  | s :: ss => (s, ss ++ [b.1.read x])

def size (b : Bank) := b.1.mass * total b.2

theorem step_mass (b : Bank) (x : Bool) :
    size (step b x) = (b.1.read x).mass * total b.2 := by
  cases b with
  | mk s q =>
    cases q with
    | nil => rfl
    | cons y ys =>
      simp only [size, step, tail_mass, total]
      ac_rfl

theorem bank_split (b : Bank) :
    size (step b false) + size (step b true) = scale * size b := by
-- BEGIN_PROOF:bank_split
  rw [step_mass, step_mass, <- Nat.add_mul, lane_split, Nat.mul_assoc]
  rfl
-- END_PROOF:bank_split

-- Extra counts the lanes after the first one.
def bank (extra : Nat) : Word -> Bank
  | [] => (.empty, List.replicate extra .empty)
  | x :: xs => step (bank extra xs) x

def lagLaw (extra : Nat) : Law where
  weight s := size (bank extra s)
  start := by
    simp [bank, size, Lane.mass]
    induction extra with
    | zero => rfl
    | succ n ih => simp [List.replicate_succ, total, Lane.mass, ih]
  split s := bank_split (bank extra s)

-- Before the first return even the complete residual word has the
-- same law for every delay at least as long as the word.
def spare (n : Nat) (b : Bank) :=
  Exists (fun rest => b.1 :: b.2 = List.replicate n Lane.empty ++ rest)

theorem spare_step (m : Nat) (b : Bank) (x : Bool) (h : spare (m+2) b) :
    spare (m+1) (step b x) := by
  cases h
  rename_i rest hr
  rw [List.replicate_succ, List.replicate_succ, List.cons_append, List.cons_append] at hr
  have ht := (List.cons.inj hr).2
  refine Exists.intro (rest ++ [b.1.read x]) ?_
  unfold step
  simp only [ht, List.replicate_succ, List.cons_append, List.append_assoc]

theorem unused (s : Word) (e m : Nat) (h : s.length+m = e) :
    spare (m+1) (bank e s) := by
  induction s generalizing m with
  | nil =>
    simp at h
    subst e
    exact Exists.intro [] (by simp [bank, List.replicate_succ])
  | cons x xs ih =>
    apply spare_step
    exact ih (m+1) (by simp at h; omega)

theorem before_return (s : Word) (e : Nat) (h : s.length <= e+1) :
    (lagLaw e).weight s = 3125000^s.length := by
  change size (bank e s) = _
  induction s with
  | nil => exact (lagLaw e).start
  | cons x xs ih =>
    rw [List.length_cons] at h
    cases unused xs e (e-xs.length) (by omega)
    rename_i rest hr
    rw [List.replicate_succ, List.cons_append] at hr
    have first := (List.cons.inj hr).1
    rw [bank, step_mass, first, List.length_cons, Nat.pow_succ, Nat.mul_comm,
        <- ih (by omega)]
    unfold size
    rw [first]
    cases x <;> simp [Lane.mass, Lane.read]

-- A lagged predictor assigns half until the comparison exists, then
-- three quarters to a repeat and one quarter to a change.
def wager (past : Option Bool) (x : Bool) : Nat :=
  match past with
  | none => 3125000
  | some b => if b = x then 4687500 else 1562500

theorem wager_split (past : Option Bool) : wager past false + wager past true = scale := by
  cases past with
  | none => rfl
  | some b => cases b <;> rfl

def predictor (f : Word -> Option Bool) : Word -> Nat
  | [] => 1
  | x :: xs => wager (f xs) x * predictor f xs

def predictions (f : Word -> Option Bool) : Law where
  weight := predictor f
  start := rfl
  split s := by simp only [predictor, <- Nat.add_mul, wager_split]

def fair := predictions (fun _ => none)
def repeatAt (extra : Nat) := predictions (fun s => s[extra]?)

-- Sum the null mass of full words reaching a likelihood ratio k
-- anywhere in the next n readings, including the current prefix.
def hits (p q : Law) (k : Nat) : Nat -> Word -> Nat
  | 0, s => if k * p.weight s <= q.weight s then p.weight s else 0
  | n+1, s => if k * p.weight s <= q.weight s then p.weight s * scale^ (n+1)
               else hits p q k n (false :: s) + hits p q k n (true :: s)

theorem threshold (p q : Law) (k n : Nat) (s : Word) :
    k * hits p q k n s <= q.weight s * scale^n := by
-- BEGIN_PROOF:threshold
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
      rw [<- Nat.add_mul, q.split, Nat.mul_comm scale, Nat.mul_assoc,
          Nat.mul_comm scale, <- Nat.pow_succ] at h
      exact h
-- END_PROOF:threshold

theorem mask_bound (j n : Nat) :
    204800 * hits fair (repeatAt j) 204800 n [] <= scale^n := by
  simpa only [Law.start, Nat.one_mul] using threshold fair (repeatAt j) 204800 n []

theorem delay_bound (d j n : Nat) :
    25600 * hits (lagLaw d) (lagLaw j) 25600 n [] <= scale^n := by
  simpa only [Law.start, Nat.one_mul] using threshold (lagLaw d) (lagLaw j) 25600 n []

theorem pooled (counts : List Nat) (k den : Nat) (h : forall x, List.Mem x counts -> k*x <= den) :
    k * counts.sum <= counts.length * den := by
  induction counts with
  | nil => simp
  | cons a as ih =>
    have ht := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha := h a (.head _)
    rw [List.sum_cons, List.length_cons, Nat.mul_add, Nat.succ_mul]
    omega

theorem combined (masks delays : List Nat) (den : Nat) (pos : 0 < den)
    (hm : masks.length <= 8*128) (hd : delays.length <= 127)
    (am : forall x, List.Mem x masks -> 204800*x <= den)
    (ad : forall x, List.Mem x delays -> 25600*x <= den) :
    100 * (masks.sum + delays.sum) < den := by
  have m := Nat.le_trans (pooled masks _ _ am) (Nat.mul_le_mul_right den hm)
  have d := Nat.le_trans (pooled delays _ _ ad) (Nat.mul_le_mul_right den hd)
  omega

end Timescale

#print axioms Timescale.balanced
#print axioms Timescale.lane_split
#print axioms Timescale.tail_mass
#print axioms Timescale.step_mass
#print axioms Timescale.bank_split
#print axioms Timescale.spare_step
#print axioms Timescale.unused
#print axioms Timescale.before_return
#print axioms Timescale.wager_split
#print axioms Timescale.threshold
#print axioms Timescale.mask_bound
#print axioms Timescale.delay_bound
#print axioms Timescale.pooled
#print axioms Timescale.combined
