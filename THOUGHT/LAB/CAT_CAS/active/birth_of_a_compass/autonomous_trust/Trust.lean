/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
-/
import Std
set_option autoImplicit false
set_option maxRecDepth 4000
set_option maxHeartbeats 1500000
namespace TrustStudy

-- The weights after an update with R = p/q are represented up to
-- common scale. The uniform share contributes one copy of the total
-- to each of the 21 bins. The other 31 parts contribute 31*21 copies.
def start : List Nat := List.replicate 21 1

def update (w : List Nat) (p q : Nat) : List Nat :=
  let x := w.zipIdx.map (fun (v,i) => v*((20-i)*q+i*p))
  let total := x.sum
  x.map (fun v => 651*v+total)

def priorIs (w : List Nat) (n d : Nat) : Prop :=
  d * (w.zipIdx.map (fun (v,i) => v*i)).sum = n * (20*w.sum)

def left : List Nat := update (update start 1 1) 1 1
def right : List Nat := update (update start 3 1) 33 95

theorem commonPrior : priorIs left 1 2 ∧ priorIs right 1 2 := by
  unfold priorIs
  decide +kernel

theorem distinctSuccessors :
    priorIs (update left 3 1) 2261 3840 ∧
    priorIs (update right 3 1) 919564469 1579008000 ∧
    2261 * 1579008000 > 919564469 * 3840 ∧
    0 < (update left 3 1).sum ∧ 0 < (update right 3 1).sum := by
  unfold priorIs
  decide +kernel

-- Difference of squared errors, coordinate by coordinate, before
-- averaging over held-out settings. Only the first power of y remains.
theorem gainContrast (y u v : Int) :
    (y-u)*(y-u) - (y-v)*(y-v) = (y+y-u-v)*(v-u) := by
  simp only [Int.mul_sub, Int.mul_add, Int.mul_comm]
  omega

def halfDelta : List Int := [7028560716455936, 8032798027530240, 6615186000494592, 6710172087992320, 6737124063043584, 4610728889057280, 6586806598172672, 7134572748939264, 5372081584439296, 5911883908055040, 6811183467880448, 7569277005225984, 6014328490467328, 8083851698544640, 7688301050953728, 8482662754820096]
def halfTotal : Int := 109389519092072448
def equalDelta : List Int := [20167420861947904, -10860966380019712, 23860481568628736, -12688397229449216, 17436664507990016, -7841224374624256, 16051697777025024, -8534648932966400, 17008735032868864, -9692176246546432, 18782721025245184, -11950431667011584, 18062972001329152, -11583998196342784, 22961604117422080, -8051191676796928]
def equalTotal : Int := 73129262188699648
def onlineHarms : Nat := 5529
def halfHarms : Nat := 5740
def equalHarms : Nat := 3006
def trials : Nat := 3932160
def message_bits : Nat := 21504
def tape_bytes : Nat := 619610112
def switchesChecks : Nat := 63488
def interiorChecks : Nat := 47616

theorem primary : halfDelta.length = 16 ∧ halfDelta.sum = halfTotal ∧
    halfDelta.all (fun d => decide (d > 0)) = true := by decide +kernel

-- Even pairs have two intact blocks and odd pairs have one.
theorem schedule : equalDelta.length = 16 ∧ equalDelta.sum = equalTotal ∧
    equalDelta.zipIdx.all (fun (d,i) => if i % 2 == 0 then decide (d > 0)
                                        else decide (d < 0)) = true := by decide +kernel

theorem harms : onlineHarms + 211 = halfHarms ∧ equalHarms + 2523 = onlineHarms :=
  by decide +kernel

theorem charges : 288+31*32 = 32*40 ∧ trials = 3072*(288+31*32) ∧
    message_bits = 3072*7 ∧ tape_bytes = 3072*(288+31*40)*132 ∧
    3072*31*8 = 761856 := by decide +kernel

theorem continuations : switchesChecks = 31*32*2*32 ∧ interiorChecks = 31*32*3*16 ∧
    switchesChecks + interiorChecks = 111104 := by decide +kernel

end TrustStudy
#print axioms TrustStudy.commonPrior
#print axioms TrustStudy.distinctSuccessors
#print axioms TrustStudy.gainContrast
#print axioms TrustStudy.primary
#print axioms TrustStudy.schedule
#print axioms TrustStudy.harms
#print axioms TrustStudy.charges
#print axioms TrustStudy.continuations
