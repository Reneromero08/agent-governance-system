/-
Fixed-threshold certificates and exact replay on rounded fingerprints.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Fingerprint.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
-/
import Std
set_option autoImplicit false

namespace Fingerprint

def Near (eps x y : Int) : Prop := -eps <= x-y /\ x-y <= eps

theorem same_state (eps margin truth a b : Int)
    (left : Near eps a truth) (right : Near eps b truth)
    (room : 2*eps <= margin) : Near margin a b := by
-- BEGIN_PROOF:same_state
  unfold Near at left right
  unfold Near
  constructor <;> omega
-- END_PROOF:same_state

theorem reject_wrong (eps margin ta tb a b : Int)
    (left : Near eps a ta) (right : Near eps b tb)
    (gap : Not (Near (margin+2*eps) ta tb)) :
    Not (Near margin a b) := by
-- BEGIN_PROOF:reject_wrong
  intro accepted
  apply gap
  unfold Near at left right accepted
  unfold Near
  constructor <;> omega
-- END_PROOF:reject_wrong

theorem restore : forall dirty payload : Bool,
    ((dirty ^^ payload) ^^ payload = dirty) /\
      (dirty ^^ (dirty ^^ payload) = payload) := by
  decide +kernel

abbrev Signature := List Int

def matchAt (margin : Int) (xs ys : Signature) : Bool :=
  xs.length == ys.length &&
    (xs.zip ys).all (fun (x,y) => decide (-margin <= x-y /\ x-y <= margin))

def counts (xs ys : List Signature) : Prod Nat Nat :=
  ((xs.zip ys).countP (fun (x,y) => matchAt 30 x y),
   (xs.flatMap (fun x => ys.map (matchAt 30 x))).countP id -
     (xs.zip ys).countP (fun (x,y) => matchAt 30 x y))

-- Each recorded decimal prediction is rounded to the nearest 1/1000.
-- The verifier derives these literal rows independently from the JSON.
def wave : List Signature := [
  [17025,19344,22826], [5106,17744,22083], [3765,8442,19448], [4070,6015,11909],
  [2509,7756,9641], [3208,5779,9328], [1803,6332,8889]]
def ordinary : List Signature := [
  [17025,19344,22826], [5107,17760,22097], [3760,8429,19353], [4071,6016,11914],
  [2507,7752,9634], [3207,5777,9325], [1786,6292,8841]]
def reflected : List Signature := [
  [17025,19344,22826], [5106,17744,22083], [3765,8442,19448], [4070,6015,11909],
  [2509,7756,9641], [3208,5779,9328], [1803,6332,8889]]
def unweighted : List Signature := [
  [16148,20298,23152], [4976,17481,21859], [3862,8216,19005], [3359,6903,11101],
  [3248,6645,10506], [2971,6024,9291], [2785,5625,8593]]
def waveFourth : List Signature := [[25799],[23690],[23094],[22350],[19654],[13359],[10905]]
def primeFourth : List Signature := [[25800],[23690],[23094],[22350],[19654],[13359],[10905]]

theorem census : counts wave ordinary = (5,0) /\ counts wave reflected = (7,0) /\
    counts wave unweighted = (0,0) /\ counts waveFourth primeFourth = (7,0) := by
  decide +kernel

end Fingerprint

#print axioms Fingerprint.same_state
#print axioms Fingerprint.reject_wrong
#print axioms Fingerprint.restore
#print axioms Fingerprint.census
