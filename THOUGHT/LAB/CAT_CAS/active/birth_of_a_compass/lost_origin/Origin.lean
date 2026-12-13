/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
-/
import Std
set_option autoImplicit false
namespace OriginStudy

-- Given any word, drawing a site uniformly produces this many tickets.
def marginal (y : Nat) : Nat := if y = 0 then 9 else 2
def reset (y : Nat) : Nat :=
  if y = 0 then 8*37 + 14*65 else 8*30 + 14*2
def independent (y : Nat) : Nat := 134 * marginal y

theorem samePair (y : Nat) : reset y = independent y := by
  by_cases h : y = 0 <;> simp [reset, independent, marginal, h]

-- Arbitrary finite decision trees with a four-valued reply and
-- horizon padding at early leaves. The identifier selects an old query.
inductive Plan where
  | done (reward : Nat)
  | ask (id : Nat) (p00 p01 p10 p11 : Plan)

def mass (f : Nat → Nat) : Plan → Nat
  | .done reward => reward
  | .ask _ a b c d =>
    f 0 * (9*mass f a + 2*mass f b) + f 1 * (9*mass f c + 2*mass f d)

theorem allOldPlans (p : Plan) : mass reset p = mass independent p := by
  rw [show reset = independent from funext samePair]

def same : List Nat := [105153, 16050, 16050, 10884]
def different : List Nat := [98881, 22322, 22322, 4612]
def free : List Nat := [81, 18, 18, 4]
def get (xs : List Nat) (j : Nat) := xs[j]?.getD 0
def degrade (xs : List Nat) :=
  [17*get xs 0 + 18*get xs 1, 4*get xs 0 + 3*get xs 1,
   17*get xs 2 + 18*get xs 3, 4*get xs 2 + 3*get xs 3]

theorem garbling :
    degrade same = different.map (21 * ·) ∧
    degrade free = free.map (21 * ·) ∧
    same.sum = 148137 ∧ different.sum = 148137 ∧ free.sum = 121 := by decide +kernel

-- Direct word enumeration supplies this histogram of four latent bits.
def hidden : List Nat := [1108536, 655044, 655044, 352716, 655044, 430236, 430236, 189924, 655044, 430236, 430236, 189924, 352716, 189924, 189924, 120156]
def bit (x j : Nat) := x / (2^j) % 2
def sensor (x y j : Nat) : Nat :=
  if bit y j = 1 then 2+28*bit x j else 65-28*bit x j
def sharedCell (y : Nat) := 148137^2 *
  ((List.range 16).map fun x =>
    get hidden x * sensor x y 0 * sensor x y 1 * sensor x y 2 * sensor x y 3).sum
def freeCell (y : Nat) := 319770*22*67^4 *
  get different (y/4) * get different (y%4)
def commonDen : Nat := 148137^2 * 319770*22*67^4
def deltaNum : Nat := 7990528
def deltaDen : Nat := 109722853845
def cellOK (y : Nat) : Bool :=
  let s := sharedCell y * deltaDen
  let i := freeCell y * deltaDen
  let d := deltaNum * commonDen
  if (bit y 0 + bit y 1 + bit y 2 + bit y 3) % 2 = 0 then s == i+d else i == s+d

set_option maxHeartbeats 4000000 in
theorem fourthCell : hidden.sum = 22*319770 ∧
    (List.range 16).all cellOK = true := by decide +kernel

def marginalOK (j : Nat) : Bool :=
  (List.range 16).all fun y =>
    bit y j == 1 ||
    sharedCell y + sharedCell (y+2^j) == freeCell y + freeCell (y+2^j)

set_option maxHeartbeats 12000000 in
theorem anyThree : (List.range 4).all marginalOK = true := by decide +kernel

theorem changesJoint : freeCell 15 < sharedCell 15 := by decide +kernel

-- A disjoint list of first-stop masses in common integer units.
def sumLeft (l : List (Nat × Nat)) := (l.map Prod.fst).sum
def sumRight (l : List (Nat × Nat)) := (l.map Prod.snd).sum

theorem prefixBound (l : List (Nat × Nat)) (bar : Nat)
    (stopped : ∀ p ∈ l, bar*p.1 ≤ p.2) : bar*sumLeft l ≤ sumRight l := by
  induction l with
  | nil => simp [sumLeft, sumRight]
  | cons p ps ih =>
    have hp := stopped p (by simp)
    have hps := ih (fun q h => stopped q (List.mem_cons_of_mem _ h))
    change bar * (p.1 + sumLeft ps) ≤ p.2 + sumRight ps
    rw [Nat.mul_add]
    exact Nat.add_le_add hp hps

theorem twoGates (x y bad total : Nat) (a : 200*x ≤ total) (b : 200*y ≤ total)
    (covered : bad ≤ x+y) : 100*bad ≤ total := by omega

-- Outward bounds on squared predictive distances in units of 10^-20.
def cntLo : Nat := 1251448403223846061
def cntHi : Nat := 1251448403223846187
def arrLo : Nat := 10188692989258293175
def arrHi : Nat := 10188692989258293301
def oldFull : Nat := 23
def newFull : Nat := 1
def newCount : Nat := 341

theorem forecastBounds : cntHi < arrLo ∧ 0 < oldFull ∧
    0 < cntLo ∧ newFull*arrHi < (newFull+newCount)*cntLo := by decide +kernel

-- With a C truth, declaring I gains zero, C gains the count term,
-- R gains the count term and pays the arrangement term.
theorem survivingSignal (count arrangement : Nat)
    (c1 : cntLo ≤ count) (c2 : count ≤ cntHi)
    (a1 : arrLo ≤ arrangement) (a2 : arrangement ≤ arrHi) :
    oldFull*count < oldFull*arrangement ∧
    newFull*arrangement < (newFull+newCount)*count := by
  obtain ⟨h, ho, _, h'⟩ := forecastBounds
  exact ⟨Nat.mul_lt_mul_of_pos_left (by omega) ho,
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ a2)
      (Nat.lt_of_lt_of_le h' (Nat.mul_le_mul_left _ c1))⟩

end OriginStudy
#print axioms OriginStudy.samePair
#print axioms OriginStudy.allOldPlans
#print axioms OriginStudy.garbling
#print axioms OriginStudy.fourthCell
#print axioms OriginStudy.anyThree
#print axioms OriginStudy.changesJoint
#print axioms OriginStudy.prefixBound
#print axioms OriginStudy.twoGates
#print axioms OriginStudy.forecastBounds
#print axioms OriginStudy.survivingSignal
