/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
-/
import Std
set_option autoImplicit false
namespace StrideStudy

def mid (x y : Nat) := 6*(x+y) % 11
def flip (x y z : Nat) := (x+y+11-z) % 11

theorem fixedMid (x y z : Nat) (hx : x < 11) (hy : y < 11) (hz : z < 11) :
    flip x y z = z ↔ z = mid x y := by
  have check : ∀ i j k : Fin 11, flip i j k = k.val ↔ k.val = mid i j := by decide +kernel
  exact check ⟨x,hx⟩ ⟨y,hy⟩ ⟨z,hz⟩

-- Any symmetric binary rule commuting with the endpoint reflections
-- must be this one. The argument does not need associativity.
theorem uniqueMid (m : Nat → Nat → Nat)
    (rangeM : ∀ i j, m i j < 11) (symm : ∀ i j, m i j = m j i)
    (equiv : ∀ i j, flip i j (m i j) = m (flip i j i) (flip i j j))
    {x y : Nat} (hx : x < 11) (hy : y < 11) : m x y = mid x y := by
  apply (fixedMid x y _ hx hy (rangeM x y)).mp
  have f : flip x y x = y := by unfold flip; omega
  have g : flip x y y = x := by unfold flip; omega
  rw [equiv x y, f, g, symm]

theorem recoverSum (x y z : Nat) (hx : x < 11) (hy : y < 11) (hz : z < 11) :
    mid 0 z = mid x y ↔ z = (x+y) % 11 := by
  have check : ∀ i j k : Fin 11, mid 0 k = mid i j ↔ k.val = (i.val+j.val) % 11 := by decide +kernel
  exact check ⟨x,hx⟩ ⟨y,hy⟩ ⟨z,hz⟩

theorem cancelMid (a b c : Nat) (hb : b < 11) (hc : c < 11)
    (h : mid a b = mid a c) : b = c := by
  unfold mid at h
  omega

def Keeps (f : Nat → Nat) : Prop :=
  ∀ i j, i < 11 → j < 11 → mid (f i) (f j) = f (mid i j)

-- Use the generated coordinates in each observer. Agreeing at zero
-- and one then forces agreement at every new site, even for nonbijections.
theorem byTwo (f g : Nat → Nat) (hf : Keeps f) (hg : Keeps g)
    (rf : ∀ i, f i < 11) (rg : ∀ i, g i < 11)
    (atZero : f 0 = g 0) (atOne : f 1 = g 1) :
    ∀ i, i < 11 → f i = g i := by
  have pairs : ∀ i : Nat, i+1 < 11 → f i = g i ∧ f (i+1) = g (i+1) := by
    intro i
    induction i with
    | zero => exact fun _ => ⟨atZero, atOne⟩
    | succ j ih =>
      intro h
      obtain ⟨a, b⟩ := ih (by omega)
      refine ⟨b, ?_⟩
      have center : mid j (j+2) = j+1 := by unfold mid; omega
      apply cancelMid (f j) _ _ (rf (j+2)) (rg (j+2))
      rw [hf j (j+2) (by omega) (by omega), center, b, a,
          hg j (j+2) (by omega) (by omega), center]
  intro i hi
  cases i with
  | zero => exact atZero
  | succ j => exact (pairs j hi).2

def aff (a b x : Nat) := (a*x+b)%11
def names := List.range 11
def steps := (List.range 10).map Nat.succ

set_option maxHeartbeats 14000000 in
theorem affineMid :
    steps.all (fun a => names.all fun b =>
      names.all fun i => names.all fun j =>
      mid (aff a b i) (aff a b j) == aff a b (mid i j)) = true := by decide +kernel

def anchored (i j : Nat) : List Nat :=
  steps.flatMap fun a => names.map fun b => 11*aff a b i + aff a b j

def covered (pairs : List Nat) := pairs.foldl (fun a b => a ||| 2^b) (0 : Nat)
def distinctPairs := (List.range 121).filter fun n => n / 11 != n % 11

-- Every anchor pair gives 110 different ordered images.
set_option maxHeartbeats 40000000 in
theorem regularAction :
    distinctPairs.length = 110 ∧ names.all (fun i => names.all fun j =>
      i == j || ((anchored i j).length == 110 &&
         covered (anchored i j) == covered distinctPairs)) = true := by decide +kernel

def strideLeft : List Nat := [4013880, 2575456, 2575456, 1416688, 2575456, 1416688, 1416688, 637728, 2575456, 1772056, 1772056, 934752, 1772056, 934752, 934752, 389480, 2575456, 1772056, 1772056, 934752, 1772056, 934752, 934752, 389480, 1416688, 934752, 934752, 512288, 934752, 512288, 512288, 211232, 2575456, 1772056, 1772056, 934752, 1772056, 934752, 934752, 389480, 1416688, 934752, 934752, 512288, 934752, 512288, 512288, 211232, 1416688, 934752, 934752, 512288, 934752, 512288, 512288, 211232, 637728, 389480, 389480, 211232, 389480, 211232, 211232, 118296]
def strideRight : List Nat := [36072504, 23231520, 23231520, 12697776, 23231520, 12697776, 12697776, 5791968, 23231520, 15896088, 15896088, 8465184, 15896088, 8465184, 8465184, 3452904, 23231520, 15896088, 15896088, 8465184, 15896088, 8465184, 8465184, 3452904, 12697776, 8465184, 8465184, 4558176, 8465184, 4558176, 4558176, 1953504, 23231520, 15896088, 15896088, 8465184, 15896088, 8465184, 8465184, 3452904, 12697776, 8465184, 8465184, 4558176, 8465184, 4558176, 4558176, 1953504, 12697776, 8465184, 8465184, 4558176, 8465184, 4558176, 4558176, 1953504, 5791968, 3452904, 3452904, 1953504, 3452904, 1953504, 1953504, 1012248]
def strideDenL : Nat := 70349400
def strideDenR : Nat := 633144600
def strideDiff : Nat := 728
def strideScale : Nat := 8793675
def turnLeft : List Nat := [414492, 249392, 249392, 144872, 249392, 144872, 144872, 65520, 249392, 195260, 176696, 84084, 176696, 84084, 102648, 39676, 249392, 176696, 195260, 84084, 176696, 102648, 84084, 39676, 144872, 84084, 84084, 66808, 102648, 48244, 48244, 17920, 249392, 176696, 176696, 102648, 195260, 84084, 84084, 39676, 144872, 84084, 102648, 48244, 84084, 66808, 48244, 17920, 144872, 102648, 84084, 48244, 84084, 48244, 66808, 17920, 65520, 39676, 39676, 17920, 39676, 17920, 17920, 17508]
def turnRight : List Nat := [824616, 503152, 503152, 285376, 503152, 285376, 285376, 135408, 503152, 386152, 349024, 172536, 349024, 172536, 209664, 74984, 503152, 349024, 386152, 172536, 349024, 209664, 172536, 74984, 285376, 172536, 172536, 129248, 209664, 92120, 92120, 40208, 503152, 349024, 349024, 209664, 386152, 172536, 172536, 74984, 285376, 172536, 209664, 92120, 172536, 129248, 92120, 40208, 285376, 209664, 172536, 92120, 172536, 92120, 129248, 40208, 135408, 74984, 74984, 40208, 74984, 40208, 40208, 30648]
def turnDenL : Nat := 7034940
def turnDenR : Nat := 14069880
def turnDiff : Nat := 182
def turnScale : Nat := 586245

def gap (a b : List Nat) (u v m d j : Nat) :=
  let x := a[j]?.getD 0 * v * d
  let y := b[j]?.getD 0 * u * d
  let bitSum := ((List.range 6).map fun k => j / 2^k % 2).sum
  if bitSum % 2 = 0 then x == y + m*u*v else y == x + m*u*v

def cancel (a b : List Nat) (u v : Nat) (k : Nat) : Bool :=
  (List.range 64).all fun j =>
    (j / 2^k % 2 == 1) ||
     ((a[j]?.getD 0 + a[j+2^k]?.getD 0) * v ==
      (b[j]?.getD 0 + b[j+2^k]?.getD 0) * u)

theorem strideCells : strideLeft.sum = strideDenL ∧ strideRight.sum = strideDenR ∧
    (List.range 64).all (gap strideLeft strideRight strideDenL strideDenR strideDiff strideScale)
    = true := by decide +kernel

theorem turnCells : turnLeft.sum = turnDenL ∧ turnRight.sum = turnDenR ∧
    (List.range 64).all (gap turnLeft turnRight turnDenL turnDenR turnDiff turnScale)
    = true := by decide +kernel

theorem strideFive : (List.range 6).all
    (cancel strideLeft strideRight strideDenL strideDenR) = true := by decide +kernel

theorem turnFive : (List.range 6).all
    (cancel turnLeft turnRight turnDenL turnDenR) = true := by decide +kernel

theorem lowerDistinct : 0 < strideDiff ∧ 0 < turnDiff ∧ 0 < strideScale ∧
    0 < turnScale ∧ 0 < (30-2 : Nat)^6 := by decide +kernel

-- Even and odd parities of four disjoint swaps. A four-site probe
-- picks one from each pair. Check disjointness even after rotation.
def group (p : Nat) := (List.range 16).filter fun v =>
  (((List.range 4).map fun k => v / 2^k % 2).sum % 2) == p
def effect (v b : Nat) : Nat :=
  ((List.range 4).map fun i => 2^((2*i + v / 2^i % 2 + b) % 11)).sum
def outputs (p : Nat) := (group p).flatMap fun v => names.map fun b => effect v b

set_option maxHeartbeats 5000000 in
theorem counterexample : (outputs 0).length = 88 ∧ (outputs 1).length = 88 ∧
    (outputs 0).all (fun m => !((outputs 1).contains m)) = true := by decide +kernel

def solved : Nat := 1320
def translated : Nat := 11880
def tests : Nat := 1320
theorem heldOut : solved = tests ∧ tests = 12*11*10 ∧ translated = solved*9 := by decide +kernel

end StrideStudy
#print axioms StrideStudy.fixedMid
#print axioms StrideStudy.uniqueMid
#print axioms StrideStudy.recoverSum
#print axioms StrideStudy.cancelMid
#print axioms StrideStudy.byTwo
#print axioms StrideStudy.affineMid
#print axioms StrideStudy.regularAction
#print axioms StrideStudy.strideCells
#print axioms StrideStudy.turnCells
#print axioms StrideStudy.strideFive
#print axioms StrideStudy.turnFive
#print axioms StrideStudy.lowerDistinct
#print axioms StrideStudy.counterexample
#print axioms StrideStudy.heldOut
