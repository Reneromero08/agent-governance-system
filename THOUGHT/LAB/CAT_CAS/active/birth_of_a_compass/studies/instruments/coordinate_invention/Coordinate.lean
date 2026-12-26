/-
Finite identities for masked observations and completion from new comparisons.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Coordinate.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 6000000
set_option exponentiation.threshold 4096
set_option synthInstance.maxSize 4096

namespace Coordinate

abbrev Four := Prod Bool (Prod Bool (Prod Bool Bool))

def sign (w : Four) (g : Bool) :=
  w.1 ^^ w.2.1 ^^ w.2.2.1 ^^ w.2.2.2 ^^ g

def projected (p q r s : Bool) (w : Four) : Four :=
  (p && w.1, q && w.2.1, r && w.2.2.1, s && w.2.2.2)

-- Flip the first unobserved share, holding every context bit fixed.
def partner (p q r : Bool) (w : Four) : Four :=
  (w.1 ^^ (!p), w.2.1 ^^ (p && !q), w.2.2.1 ^^ (p && q && !r), w.2.2.2 ^^ (p && q && r))

theorem blind : forall p q r s a b c d g : Bool,
    (p && q && r && s) = false ->
    let w : Four := (a,b,c,d)
    let v := partner p q r w
    partner p q r v = w /\ projected p q r s w = projected p q r s v /\
      sign v g = !(sign w g) := by
-- BEGIN_PROOF:blind
  decide +kernel
-- END_PROOF:blind

theorem parity_transfer : forall a b orientation : Bool,
    ((a ^^ orientation) ^^ (b ^^ orientation)) = (a ^^ b) := by
  decide +kernel

def bit (v : Bool) : Nat := if v then 1 else 0

theorem twin_score : forall answer truth : Bool,
    bit (answer == truth) + bit (answer == (!truth)) = 1 := by
  decide +kernel

-- At fixed values of the six remaining bits, collect a difference of
-- two polynomials by powers of the hidden plane coordinates x and y.
def slice (a b c e x y : Bool) :=
  a ^^ (b && x) ^^ (c && y) ^^ (e && x && y)

theorem hidden_factor : forall a b c e x y : Bool,
    slice a b c e false false = false ->
    slice a b c e true false = false ->
    slice a b c e false true = false ->
    slice a b c e x y = (x && y && e) := by
  decide +kernel

-- For degree two e is constant. For degree three e is affine on
-- the remaining six bits. Read that affine function at zero and
-- the six unit vectors. This is a canonical basis, independent
-- of the particular full-rank packets selected in the run.
abbrev Seven := Prod Bool (Prod Bool (Prod Bool Four))

def affine (v : Seven) (a b c d e f : Bool) :=
  v.1 ^^ (v.2.1 && a) ^^ (v.2.2.1 && b) ^^ (v.2.2.2.1 && c) ^^
  (v.2.2.2.2.1 && d) ^^ (v.2.2.2.2.2.1 && e) ^^ (v.2.2.2.2.2.2 && f)

def probe (v : Seven) : Seven :=
  (affine v false false false false false false,
   affine v true false false false false false,
   affine v false true false false false false,
   affine v false false true false false false,
   affine v false false false true false false,
   affine v false false false false true false,
   affine v false false false false false true)

def recover (v : Seven) : Seven :=
  (v.1, v.1 ^^ v.2.1, v.1 ^^ v.2.2.1, v.1 ^^ v.2.2.2.1,
   v.1 ^^ v.2.2.2.2.1, v.1 ^^ v.2.2.2.2.2.1, v.1 ^^ v.2.2.2.2.2.2)

theorem sufficient : forall s a b c d e f : Bool,
    let v : Seven := (s,a,b,c,d,e,f)
    recover (probe v) = v := by
-- BEGIN_PROOF:sufficient
  decide +kernel
-- END_PROOF:sufficient

-- Follow-up after measurement. The difference is another affine rule.
def delta (v w : Seven) : Seven :=
  (v.1 ^^ w.1, v.2.1 ^^ w.2.1, v.2.2.1 ^^ w.2.2.1, v.2.2.2.1 ^^ w.2.2.2.1,
   v.2.2.2.2.1 ^^ w.2.2.2.2.1, v.2.2.2.2.2.1 ^^ w.2.2.2.2.2.1,
   v.2.2.2.2.2.2 ^^ w.2.2.2.2.2.2)

private theorem xor_step : forall x y r s u : Bool,
    ((x ^^ y) ^^ ((r ^^ s) && u)) = ((x ^^ (r && u)) ^^ (y ^^ (s && u))) := by
  decide +kernel

theorem affine_difference (v w : Seven) (a b c d e f : Bool) :
    affine (delta v w) a b c d e f = (affine v a b c d e f ^^ affine w a b c d e f) := by
  simp only [delta, affine, xor_step]

def both (g : Bool -> Nat) := g false + g true

def weight (v : Seven) : Nat :=
  both fun a => both fun b => both fun c => both fun d => both fun e => both fun f =>
    bit (affine v a b c d e f)

theorem affine_weight : forall s a b c d e f : Bool,
    weight (s,a,b,c,d,e,f) =
    (if a || b || c || d || e || f then 32 else if s then 64 else 0) := by
  decide +kernel

inductive Tree where
  | leaf
  | ask (left right : Tree)

def leaves : Tree -> Nat
  | .leaf => 1
  | .ask l r => leaves l + leaves r

def depth : Tree -> Nat
  | .leaf => 0
  | .ask l r => max (depth l) (depth r) + 1

theorem capacity (t : Tree) : leaves t <= 2^depth t := by
  induction t with
  | leaf => simp [leaves, depth]
  | ask l r il ir =>
    have left := Nat.le_trans il (Nat.pow_le_pow_right (by decide : 0 < 2)
                                    (Nat.le_max_left (depth l) (depth r)))
    have right := Nat.le_trans ir (Nat.pow_le_pow_right (by decide : 0 < 2)
                                     (Nat.le_max_right (depth l) (depth r)))
    rw [leaves, depth, Nat.pow_succ]
    omega

theorem six_insufficient (t : Tree) (h : depth t <= 6) : leaves t < 128 := by
  have bound := Nat.le_trans (capacity t) (Nat.pow_le_pow_right (by decide : 0 < 2) h)
  omega

-- Exact boundary at 165 out of 256 when comparing against a fair sign.
theorem purchase_cut :
    7^164 * 3^92 < 4096 * 5^256 /\ 4096 * 5^256 <= 7^165 * 3^91 := by
  decide +kernel

-- Fair validation null. Betting 2/3 on each match gives likelihood
-- ratio 2^(m+r) / 3^m after r matches out of m.
theorem validation_cut (r : Nat) (h : 2*2048 <= 3*r) :
    2^160 * 3^2048 <= 2^(2048+r) := by
  have base : 2^160 * 3^2048 <= 2^(2048+1366) := by decide +kernel
  exact Nat.le_trans base (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega))

theorem fair_mass (m r : Nat) :
    2^(m+1+r) + 2^(m+1+(r+1)) = 6 * 2^(m+r) := by
  rw [show m+1+r = m+r+1 by omega, show m+1+(r+1) = m+r+1+1 by omega]
  rw [Nat.pow_succ, Nat.pow_succ, Nat.pow_succ]
  omega

end Coordinate

#print axioms Coordinate.blind
#print axioms Coordinate.parity_transfer
#print axioms Coordinate.twin_score
#print axioms Coordinate.hidden_factor
#print axioms Coordinate.sufficient
#print axioms Coordinate.affine_difference
#print axioms Coordinate.affine_weight
#print axioms Coordinate.capacity
#print axioms Coordinate.six_insufficient
#print axioms Coordinate.purchase_cut
#print axioms Coordinate.validation_cut
#print axioms Coordinate.fair_mass
