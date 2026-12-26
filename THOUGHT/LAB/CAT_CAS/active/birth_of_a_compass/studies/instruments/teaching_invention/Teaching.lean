/-
Binary cyclic differences and a decision tree over observable outcomes.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Teaching.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false

namespace Teaching

abbrev Signal := Nat -> Bool
def zero : Signal := fun _ => false
def ones : Signal := fun _ => true
def diff (f : Signal) : Signal := fun i => f i ^^ f (i+1)
def order : Nat -> Signal -> Signal
  | 0, f => f
  | n+1, f => diff (order n f)

theorem compose (m n : Nat) (f : Signal) :
    order (m+n) f = order n (order m f) := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg diff ih

theorem cancel : forall a b c : Bool, ((a ^^ b) ^^ (b ^^ c)) = (a ^^ c) := by
  decide +kernel

theorem doubling (d : Nat) (f : Signal) (i : Nat) :
    order (2^d) f i = (f i ^^ f (i+2^d)) := by
  induction d generalizing f i with
  | zero => rfl
  | succ d ih =>
    rw [Nat.pow_succ, Nat.mul_two, compose, ih, ih, ih, cancel, Nat.add_assoc]

theorem vanishes (d : Nat) (f : Signal) (cycle : forall i, f (i+2^d) = f i) :
    order (2^d) f = zero := by
  funext i
  rw [doubling, cycle]
  cases f i <;> rfl

theorem kernel (f : Signal) (h : diff f = zero) : f = zero \/ f = ones := by
  have same (i : Nat) : f i = f 0 := by
    induction i with
    | zero => rfl
    | succ i ih =>
      have step := congrFun h i
      change (f i ^^ f (i+1)) = false at step
      rw [ih] at step
      revert step
      cases f 0 <;> cases f (i+1) <;> decide
  cases base : f 0 with
  | false =>
    left
    funext i
    rw [same, base]
    rfl
  | true =>
    right
    funext i
    rw [same, base]
    rfl

theorem last_one (n : Nat) (f : Signal) (nz : Ne f zero) (endz : order n f = zero) :
    exists h, h < n /\ order h f = ones := by
  induction n with
  | zero => exact False.elim (nz endz)
  | succ n ih =>
    cases kernel (order n f) endz with
    | inl e =>
      have previous := ih e
      cases previous with | intro j proof =>
      exact Exists.intro j (And.intro (Nat.lt_succ_of_lt proof.1) proof.2)
    | inr e => exact Exists.intro n (And.intro (Nat.lt_succ_self n) e)

theorem threshold (d : Nat) (f : Signal) (cycle : forall i, f (i+2^d) = f i)
    (nz : Ne f zero) (no : Ne f ones) :
    exists h, 0 < h /\ h < 2^d /\ order h f = ones := by
-- BEGIN_PROOF:threshold
  cases last_one _ f nz (vanishes d f cycle) with | intro h proof =>
  cases h with
  | zero => exact False.elim (no proof.2)
  | succ n => exact Exists.intro (n+1) (And.intro (Nat.zero_lt_succ n) proof)
-- END_PROOF:threshold

theorem stays_zero (k : Nat) : order k zero = zero := by
  induction k with
  | zero => rfl
  | succ k ih => rw [order, ih]; rfl

theorem higher (j h : Nat) (lt : j < h) (f : Signal)
    (z : diff (order j f) = zero) : order h f = zero := by
  have eq : h = (j+1) + (h-(j+1)) := by omega
  rw [eq, compose, order, z, stays_zero]

theorem variable_before (j h : Nat) (lt : j < h) (f : Signal)
    (hit : order h f = ones) : Ne (order j f) zero /\ Ne (order j f) ones := by
  have nonzero : Ne (diff (order j f)) zero := by
    intro z
    have bad := higher j h lt f z
    rw [hit] at bad
    exact Bool.noConfusion (congrFun bad 0)
  constructor <;> intro h0 <;> apply nonzero <;> rw [h0] <;> rfl

theorem silent_after (j h : Nat) (lt : h < j) (f : Signal)
    (hit : order h f = ones) : order j f = zero := by
  apply higher h j lt f
  rw [hit]
  rfl

-- A general binary mask is a polynomial in the shift. Expanding shift
-- as identity plus diff gives a first nonzero order j and higher terms.
def combine (f g : Signal) : Signal := fun i => f i ^^ g i
def extra (f : Signal) (j : Nat) : List Nat -> Signal
  | [] => zero
  | k :: ks => combine (order (j+1+k) f) (extra f j ks)

theorem linear (f g : Signal) : diff (combine f g) = combine (diff f) (diff g) := by
  funext i
  simp only [diff, combine]
  cases f i <;> cases g i <;> cases f (i+1) <;> cases g (i+1) <;> rfl

theorem linear_order (n : Nat) (f g : Signal) :
    order n (combine f g) = combine (order n f) (order n g) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [order, ih, linear, order, order]

theorem disappears (j h n : Nat) (ks : List Nat) (f : Signal)
    (enough : h <= j+n) (hit : order h f = ones) :
    order n (extra f j ks) = zero := by
  induction ks with
  | nil => exact stays_zero n
  | cons k ks ih =>
    have gone : order (j+1+k+n) f = zero := silent_after _ h (by omega) f hit
    rw [extra, linear_order, ih, <- compose, gone]
    rfl

-- The first nonzero order fixes the only possible split, irrespective
-- of all later terms. Thus a single mask cannot cover two heights.
theorem unique_level (j h : Nat) (ks : List Nat) (f : Signal)
    (hit : order h f = ones) :
    combine (order j f) (extra f j ks) = ones <-> h = j := by
  constructor
  . intro outcome
    by_cases le : h <= j
    . have erased : extra f j ks = zero := disappears j h 0 ks f le hit
      by_cases eq : h = j
      . exact eq
      . rw [erased, silent_after j h (by omega) f hit] at outcome
        exact Bool.noConfusion (congrFun outcome 0)
    . have positive : 0 < h-j := by omega
      have no : order (h-j) ones = zero := by
        have e : order 0 ones = ones := rfl
        exact silent_after _ 0 positive ones e
      have e := congrArg (order (h-j)) outcome
      rw [linear_order, no, disappears j h _ ks f (by omega) hit, <- compose,
          show j+(h-j) = h by omega, hit] at e
      exact Bool.noConfusion (congrFun e 0)
  . intro eq
    subst j
    have erased : extra f h ks = zero := disappears h h 0 ks f (by omega) hit
    rw [erased, hit]
    rfl

-- Once the effect is constantly one for a moving cursor, the new pair
-- supplies the old target bit. The still cursor has even read parity.
theorem measures : forall s t : Bool, ((t ^^ s) ^^ s) = t := by
  decide +kernel

theorem sealed : forall s u : Bool, ((!s) ^^ (!u)) = (s ^^ u) := by
  decide +kernel

-- If the observed comparisons are as above, a balanced search is exact.
def locate : Nat -> Nat -> Nat -> Option Nat
  | 0, _, _ => none
  | d+1, lo, h =>
    let mid := lo + 2^d
    if h == mid then some mid
    else if h < mid then locate d lo h else locate d mid h

theorem finds (d lo h : Nat) (low : lo < h) (high : h < lo + 2^d) :
    locate d lo h = some h := by
-- BEGIN_PROOF:finds
  induction d generalizing lo with
  | zero => simp at high; omega
  | succ d ih =>
    rw [Nat.pow_succ, Nat.mul_two] at high
    simp only [locate, beq_iff_eq]
    split
    . rename_i eq
      rw [eq]
    . split <;> apply ih <;> omega
-- END_PROOF:finds

-- One hit label per node, two continuing branches after failed measurements.
inductive Policy where
  | stop
  | ask (label : Nat) (earlier later : Policy)

def labels : Policy -> List Nat
  | .stop => []
  | .ask j l r => j :: (labels l ++ labels r)

def fits : Nat -> Policy -> Prop
  | _, .stop => True
  | 0, .ask _ _ _ => False
  | d+1, .ask _ l r => fits d l /\ fits d r

theorem capacity (d : Nat) (tree : Policy) (ok : fits d tree) :
    (labels tree).length < 2^d := by
  induction d generalizing tree with
  | zero =>
    cases tree with
    | stop => decide
    | ask => exact False.elim ok
  | succ d ih =>
    cases tree with
    | stop => exact Nat.pow_pos (by decide)
    | ask j l r =>
      have a := ih l ok.1
      have b := ih r ok.2
      simp only [labels, List.length_cons, List.length_append, Nat.pow_succ]
      omega

-- Post hoc. Place the only two ones at 0 and r on a ring of size
-- (2*n+1)*r with n and r positive. At each starting phase the target
-- sees the XOR of two mask entries r apart. An odd cycle cannot alternate.
theorem odd_obstruction (mask : Signal) (n r : Nat)
    (cycle : forall i, mask (i+(2*n+1)*r) = mask i) :
    Not (forall i, (mask i ^^ mask (i+r)) = true) := by
  intro hit
  have flip (i : Nat) : mask (i+r) = !mask i := by
    have step := hit i
    revert step
    cases mask i <;> cases mask (i+r) <;> decide
  have pairs (k : Nat) : mask ((2*k)*r) = mask 0 := by
    induction k with
    | zero => simp
    | succ k ih =>
      have size : (2*(k+1))*r = 2*k*r+r+r := by
        rw [Nat.mul_succ, Nat.add_mul]
        omega
      rw [size, flip, flip, ih]
      cases mask 0 <;> rfl
  have impossible := cycle 0
  rw [Nat.zero_add, Nat.add_mul, Nat.one_mul, flip, pairs] at impossible
  revert impossible
  cases mask 0 <;> decide

end Teaching

#print axioms Teaching.doubling
#print axioms Teaching.vanishes
#print axioms Teaching.last_one
#print axioms Teaching.threshold
#print axioms Teaching.variable_before
#print axioms Teaching.silent_after
#print axioms Teaching.unique_level
#print axioms Teaching.measures
#print axioms Teaching.sealed
#print axioms Teaching.finds
#print axioms Teaching.capacity
#print axioms Teaching.odd_obstruction
