/-
Parity obstruction, composition and residual ambiguity.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Growth.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 growing a coordinate language from witnessed contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 5000000
set_option synthInstance.maxSize 4096

namespace Growth

abbrev Feature := Nat -> Bool

def parity (f : Feature) : List Nat -> Bool
  | [] => false
  | x :: xs => f x ^^ parity f xs

theorem add_parity (f g : Feature) (w : List Nat) :
    parity (fun x => f x ^^ g x) w = (parity f w ^^ parity g w) := by
  induction w with
  | nil => rfl
  | cons x xs ih =>
    simp only [parity, ih]
    generalize f x = a
    generalize g x = b
    generalize parity f xs = c
    generalize parity g xs = d
    revert a b c d
    decide +kernel

-- Restricting a witness to a bit is precisely multiplication by that bit.
theorem restrict (f g : Feature) (w : List Nat) :
    parity f (w.filter g) = parity (fun x => g x && f x) w := by
  induction w with
  | nil => rfl
  | cons x xs ih =>
    cases h : g x <;> simp [parity, h, ih]

def sum : List Feature -> Feature
  | [] => fun _ => false
  | f :: fs => fun x => f x ^^ sum fs x

def allEven (w : List Nat) : List Feature -> Prop
  | [] => True
  | f :: fs => parity f w = false /\ allEven w fs

theorem even_span (w : List Nat) (fs : List Feature)
    (h : allEven w fs) : parity (sum fs) w = false := by
  induction fs with
  | nil =>
    clear h
    induction w with
    | nil => rfl
    | cons x xs ih => simpa [sum, parity] using ih
  | cons f fs ih =>
    rw [allEven] at h
    change parity (fun x => f x ^^ sum fs x) w = false
    rw [add_parity, h.1, ih h.2]
    rfl

theorem obstruction (w : List Nat) (target : Feature) (fs : List Feature)
    (h : allEven w fs)
    (odd : parity target w = true) : sum fs = target -> False := by
-- BEGIN_PROOF:obstruction
  intro fitted
  rw [<- fitted, even_span w fs h] at odd
  contradiction
-- END_PROOF:obstruction

theorem new_feature (w : List Nat) (term : Feature) (fs : List Feature)
    (h : allEven w fs)
    (odd : parity term w = true) : sum fs = term -> False := by
  exact obstruction w term fs h odd

-- Coefficient on the top monomial equals the parity of the full table.
-- Two tables with the same number of ones disagree an even number of times.
theorem balance_parity (up down shared : Nat) (h : up+shared = down+shared) :
    (up+down)%2 = 0 := by
  omega

-- In chart coordinates translated so the unobserved face is at x=y=1,
-- collect the difference of two interpolants at fixed other coordinates.
def slice (a b c e x y : Bool) :=
  a ^^ (b && x) ^^ (c && y) ^^ (e && x && y)

theorem face : forall a b c e x y : Bool,
    slice a b c e false false = false ->
    slice a b c e true false = false ->
    slice a b c e false true = false ->
    slice a b c e x y = (x && y && e) := by
  decide +kernel

theorem free_bits : 2^(1+4+6+4) = 32768 := by decide +kernel

-- Count binary strings of length n with k ones by their first bit.
def ways : Nat -> Nat -> Nat
  | 0, 0 => 1
  | 0, _+1 => 0
  | _+1, 0 => 1
  | n+1, k+1 => ways n k + ways n (k+1)

theorem balanced_count : ways 16 8 = 12870 /\ ways 15 7 = 6435 /\ ways 15 8 = 6435 := by
-- BEGIN_PROOF:balanced_count
  decide +kernel
-- END_PROOF:balanced_count

theorem forced (n : Nat) : ways n 0 = 1 /\ ways n n = 1 /\
    (forall k, n < k -> ways n k = 0) := by
  induction n with
  | zero =>
    refine And.intro rfl (And.intro rfl ?_)
    intro k hk
    cases k with
    | zero => omega
    | succ k => rfl
  | succ n ih =>
    refine And.intro rfl (And.intro ?_ ?_)
    . rw [ways, ih.2.1, ih.2.2 (n+1) (by omega)]
    . intro k hk
      cases k with
      | zero => omega
      | succ k => rw [ways, ih.2.2 k (by omega), ih.2.2 (k+1) (by omega)]

theorem opposite : forall g t : Bool, (g == t) = !(g == (!t)) := by
  decide +kernel

end Growth

#print axioms Growth.add_parity
#print axioms Growth.restrict
#print axioms Growth.even_span
#print axioms Growth.obstruction
#print axioms Growth.new_feature
#print axioms Growth.balance_parity
#print axioms Growth.face
#print axioms Growth.free_bits
#print axioms Growth.balanced_count
#print axioms Growth.forced
#print axioms Growth.opposite
