/-
Signed probes, the confidence tetrahedron and its moment projection.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Knowability.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 12000000

namespace Knowability

-- The 384-bit signed permutation representation from ../verification/Sweep.lean.
-- Four input ports numbered 0..3. Bit 2 of a wire is its sign.
-- A route packs four wires into successive three-bit fields.
def wire (a i : Nat) := (a >>> (3*i)) &&& 7
def ports := [0,1,2,3]
def orders : List Nat :=
  ports.flatMap fun i => ports.flatMap fun j =>
  ports.flatMap fun k => ports.filterMap fun l =>
    if i != j && i != k && i != l && j != k && j != l && k != l
    then some (i + 8*j + 64*k + 512*l) else none

theorem unsigned_count : orders.length = 24 := by decide +kernel

-- An integer is a set of maps. Each unsigned permutation has a block of
-- sixteen bits, one for each sign pattern in lexicographic order.
def full : Nat := 2^384 - 1
def positive (i : Nat) : Nat :=
  (match i with | 0 => 255 | 1 => 3855 | 2 => 13107 | _ => 21845)
    * (full / 65535)
def referenceColumn (i v : Nat) : Nat :=
  let bits := if v < 4 then positive i else full ^^^ positive i
  let blocks := orders.foldr (fun a acc => (acc <<< 16) +
    (if wire a i == v % 4 then 65535 else 0)) 0
  blocks &&& bits

-- Cache 32 columns for kernel reduction. Check every bit of the cache
-- against the definition above in a separate kernel proof.
def packed : Nat := 0xaaaa0000aaaa000000000000aaaa0000aaaa000000000000aaaa0000aaaa000000000000aaaa0000aaaa0000000000000000000000000000aaaa00000000aaaa00000000aaaa00000000aaaa00000000aaaa00000000aaaa00000000aaaa00000000aaaa0000000000000000000000000000aaaa0000aaaa000000000000aaaa0000aaaa000000000000aaaa0000aaaa000000000000aaaa0000aaaa00000000000000000000000000000000000000000000000000000000000000000000000055550000555500000000000055550000555500000000000055550000555500000000000055550000555500000000000000000000000000005555000000005555000000005555000000005555000000005555000000005555000000005555000000005555000000000000000000000000000055550000555500000000000055550000555500000000000055550000555500000000000055550000555500000000000000000000000000000000000000000000000000000000000000000000cccc0000cccc000000000000cccc0000cccc000000000000cccc0000cccc000000000000cccc0000cccc0000000000000000000000000000cccc0000000000000000cccccccc0000000000000000cccccccc0000000000000000cccccccc0000000000000000cccc0000000000000000000000000000cccc0000cccc000000000000cccc0000cccc000000000000cccc0000cccc000000000000cccc0000cccc00000000000000000000000000000000000000000000000000000000000000003333000033330000000000003333000033330000000000003333000033330000000000003333000033330000000000000000000000000000333300000000000000003333333300000000000000003333333300000000000000003333333300000000000000003333000000000000000000000000000033330000333300000000000033330000333300000000000033330000333300000000000033330000333300000000000000000000000000000000000000000000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f0000000000000000000000000000000000000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f0000000000000000000000000000000000000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000000000000000000000000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f0000000000000000000000000000000000000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f0000000000000000000000000000000000000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f00000000000000000f0f0f0f000000000000000000000000ff00ff00ff00ff00ff00ff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ff00ff00ff00ff00ff00ff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ff00ff00ff00ff00ff00ff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ff00ff00ff00ff00ff00ff0000ff00ff00ff00ff00ff00ff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ff00ff00ff00ff00ff00ff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ff00ff00ff00ff00ff00ff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ff00ff00ff00ff00ff00ff
def column (i v : Nat) : Nat := (packed >>> (384*(8*i+v))) &&& full

theorem columns_checked :
    ((List.range 32).all (fun k =>
      column (k/8) (k%8) == referenceColumn (k/8) (k%8))) = true := by
-- BEGIN_PROOF:columns_checked
  decide +kernel
-- END_PROOF:columns_checked

-- Match the ith wire of a m = m b. For each possible input k of m_i
-- and either sign, constrain the wire of m selected by a_i.
def compatibleRow (a r i : Nat) : Nat :=
  let j := wire a i % 4
  let flip := wire a i &&& 4
  ports.foldl (fun bits k =>
    let w := wire r k ^^^ flip
    bits ||| (column i k &&& column j w) |||
      (column i (k+4) &&& column j (w ^^^ 4))) 0

def compatible (a r : Nat) : Nat :=
  (compatibleRow a r 0 &&& compatibleRow a r 1) &&&
  (compatibleRow a r 2 &&& compatibleRow a r 3)

-- Negative readings of coordinate i. Bit k of x is 1 for a minus.
def negative (x i : Nat) : Nat :=
  ports.foldl (fun bits k =>
    bits ||| column i (if x.testBit k then k else k+4)) 0

-- Merge adjacent fields of w bits by adding their counts. With 16-bit
-- lanes the total (at most 384) fits without wrap modulo 2^16 - 1.
def mergeBits (x w : Nat) : Nat :=
  let low := full / ((1 <<< w) + 1)
  (x &&& low) + ((x >>> w) &&& low)

def pop (x : Nat) :=
  mergeBits (mergeBits (mergeBits (mergeBits x 1) 2) 4) 8 % 65535


def states := List.range 16

def signedRoute (p x : Nat) := ports.foldl
  (fun a i => a + (if x.testBit i then 4 <<< (3*i) else 0)) p

def buttons := orders.flatMap fun p => states.map (signedRoute p)

-- For any hidden frame, alternatives are the left translates by the
-- commuting maps. The translated state is uniform on the 16 sign vectors.
-- See Discovery.license and Discovery.sample in the companion study.
def dissent (x : Nat) := negative x 0 ^^^ negative x 1

-- Numerator for 6 * absolute bias. Reserve 7 for any off-grid result.
def bias (family total x : Nat) :=
  let k := pop (family &&& dissent x)
  let raw := 6 * (total - 2 * min k (total-k))
  if total != 0 && raw % total == 0 then raw / total else 7

abbrev Point := Prod Nat (Prod Nat Nat)
def profile (a : Nat) : Point :=
  let h := compatible a a
  let values := states.map (bias h (pop h))
  if values.all (fun b => [0,2,3,6].contains b) then
    (values.countP (fun b => 2 <= b), values.countP (fun b => 3 <= b), values.count 6)
  else (99,99,99)

def cloud := buttons.map profile

theorem catalogue :
    cloud.length = 384 /\ cloud.count (0,0,0) = 224 /\
    cloud.count (16,4,4) = 64 /\ cloud.count (16,16,0) = 32 /\
    cloud.count (16,16,16) = 12 /\ cloud.count (4,4,4) = 32 /\
    cloud.count (8,8,8) = 20 := by
  decide +kernel

-- Rational coordinates u,v,w with common positive denominator n.
-- Lower, middle and top cutoffs are 2/3, 3/4 and 1 respectively.
def region (n u v w : Int) :=
  0 < n /\ u <= n /\ v <= u /\ w <= v /\ 0 <= w /\ u-v <= 3*w

-- Nonnegative barycentric numerators for vertices 000, (1,1/4,1/4),
-- 110, 111. The weight denominator is 3*n.
theorem vertices (n u v w : Int) (hn : 0 < n) :
    region n u v w <-> exists a b c d : Int,
      0 <= a /\ 0 <= b /\ 0 <= c /\ 0 <= d /\ a+b+c+d = 3*n /\
      b+c+d = 3*u /\ b+4*c+4*d = 12*v /\ b+4*d = 12*w := by
  unfold region
  constructor
  . intro h
    refine Exists.intro (3*(n-u)) (Exists.intro (4*(u-v))
      (Exists.intro (3*(v-w)) (Exists.intro (3*w-u+v) ?_)))
    omega
  . intro h
    cases h with | intro a ha =>
    cases ha with | intro b hb =>
    cases hb with | intro c hc =>
    cases hc with | intro d hd =>
    omega

def first (u v w : Int) := 2*u+v+3*w
def second (u v w : Int) := 4*u+5*v+27*w

-- Bias times six takes values 0,2,3,6. The normalized moments of
-- absolute bias divide these expressions by 6*n and 36*n respectively.
theorem tails_to_moments (u v w : Int) :
    2*(u-v)+3*(v-w)+6*w = first u v w /\
    4*(u-v)+9*(v-w)+36*w = second u v w := by
  unfold first second
  omega

theorem restore (u v w : Int) :
    6*u = 5*first u v w - second u v w + 12*w /\
    3*v = second u v w - 2*first u v w - 21*w := by
  unfold first second
  omega

theorem sharp_bound (n u v w x y z : Int)
    (ha : region n u v w) (hb : region n x y z)
    (h : first u v w = first x y z) (g : second u v w = second x y z) :
    u-x = 2*(w-z) /\ v-y = 7*(z-w) /\
    12*(w-z) <= n /\ 12*(z-w) <= n := by
  unfold region at ha hb
  unfold first at h
  unfold second at g
  omega

-- Equality fixes the profiles, though several different routes can realize them.
theorem unique_endpoints (n u v w x y z : Int)
    (ha : region n u v w) (hb : region n x y z)
    (h : first u v w = first x y z) (g : second u v w = second x y z)
    (hit : 12*(w-z) = n) :
    u = n /\ 4*v = n /\ 4*w = n /\ 6*x = 5*n /\ 6*y = 5*n /\ 6*z = n := by
  have relation := sharp_bound n u v w x y z ha hb h g
  unfold region at ha hb
  omega

-- The two endpoints below also have the same participation dimension,
-- checked separately from the six-pair matrix.
theorem attained : region 12 12 3 3 /\ region 12 10 10 2 /\
    first 12 3 3 = first 10 10 2 /\ second 12 3 3 = second 10 10 2 /\
    12*((3:Int)-2) = 12 := by
  unfold region first second
  omega

theorem missing_coordinate :
    Not (exists f : Int -> Int -> Int -> Int,
         forall n u v w : Int, region n u v w -> f n (first u v w) (second u v w) = w) := by
  intro h
  cases h with | intro f hf =>
  have a := hf 12 12 3 3 attained.left
  have b := hf 12 10 10 2 attained.right.left
  rw [attained.right.right.left, attained.right.right.right.left] at a
  omega

-- Explicit one-line wires, port indices 0..3, plus 4 for a negation.
def pack (a b c d : Nat) := a + 8*b + 64*c + 512*d
def conjugates (a : Nat) := buttons.filter (fun b => compatible a b != 0)
def pilotA := conjugates (pack 0 2 3 1)
def swap := conjugates (pack 0 1 3 2)
def twist := conjugates (pack 1 2 3 4)
def pilotB := swap ++ swap ++ swap ++ swap ++ twist

def edgeA := [pack 1 2 0 3, pack 5 6 0 3, pack 5 2 4 3, pack 1 6 4 3]
def edgeB := [pack 0 1 3 2, pack 1 0 2 3, pack 5 2 3 0, pack 5 2 3 0,
              pack 1 6 3 0, pack 1 2 7 0]

def sumProfiles (plans : List Nat) : Point :=
  plans.foldl (fun (s : Point) a =>
    let p := profile a
    (s.1+p.1,s.2.1+p.2.1,s.2.2+p.2.2)) (0,0,0)

-- Compare fractions by cross multiplication. Each route has 16 states.
def hasTails (tickets : List Nat) (n x y z : Nat) :=
  let p := sumProfiles tickets
  let size := 16*tickets.length
  p.1*n = x*size /\ p.2.1*n = y*size /\ p.2.2*n = z*size

theorem plans_checked : pilotA.length = 32 /\ swap.length = 12 /\ twist.length = 48 /\
    hasTails pilotA 24 12 3 3 /\ hasTails pilotB 24 10 10 2 /\
    hasTails edgeA 12 12 3 3 /\ hasTails edgeB 12 10 10 2 := by
  unfold hasTails
  decide +kernel

-- For each ordered pair of pair-coordinates, count commuting images
-- arriving with either sign. The average is the signed-pair projector.
def axes : List (Prod Nat Nat) := [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
def imageMask (i j k l : Nat) :=
  (column i k &&& column j l) ||| (column i (k ^^^ 4) &&& column j (l ^^^ 4)) |||
  (column i l &&& column j k) ||| (column i (l ^^^ 4) &&& column j (k ^^^ 4))

def entry (a : Nat) (ij kl : Prod Nat Nat) : Int :=
  let h := compatible a a
  let good := pop (h &&& imageMask ij.1 ij.2 kl.1 kl.2)
  let bad := pop (h &&& imageMask ij.1 ij.2 kl.1 (kl.2+4))
  ((good : Int) - (bad : Int)) * (384 / pop h : Nat)

def dimensionCheck (routes : List Nat) (d : Int) :=
  let avg := fun i j => (routes.map fun a => entry a i j).sum
  let tr := (axes.map fun i => avg i i).sum
  let frob := (axes.flatMap fun i => axes.map fun j => (avg i j)^2).sum
  0 < frob /\ tr*tr = d*frob

theorem dimensions : (buttons.all (fun a => 384 % pop (compatible a a) == 0)) = true /\
    dimensionCheck pilotA 6 /\ dimensionCheck pilotB 6 /\
    dimensionCheck edgeA 3 /\ dimensionCheck edgeB 3 := by
  unfold dimensionCheck
  decide +kernel

-- Public lotteries with tails in twelfths. Supply the decoder the exact
-- pre-floor moments (scaled by 72 and 432), the verified dimension and
-- sigma in hundredths. This includes any decoder factoring through R.
theorem no_formula_decoder :
    Not (exists f : Int -> Int -> Int -> Int -> Nat,
      forall (routes : List Nat) (u v w : Nat) (d : Int),
        hasTails routes 12 u v w -> dimensionCheck routes d ->
        f (first u v w) (second u v w) d 27 = w) := by
  intro h
  cases h with | intro f hf =>
  have a := hf edgeA 12 3 3 3 plans_checked.2.2.2.2.2.1 dimensions.2.2.2.1
  have b := hf edgeB 10 10 2 3 plans_checked.2.2.2.2.2.2 dimensions.2.2.2.2
  change f 36 144 3 27 = 3 at a
  change f 36 144 3 27 = 2 at b
  omega

end Knowability

#print axioms Knowability.columns_checked
#print axioms Knowability.catalogue
#print axioms Knowability.vertices
#print axioms Knowability.tails_to_moments
#print axioms Knowability.restore
#print axioms Knowability.sharp_bound
#print axioms Knowability.unique_endpoints
#print axioms Knowability.attained
#print axioms Knowability.missing_coordinate
#print axioms Knowability.plans_checked
#print axioms Knowability.dimensions
#print axioms Knowability.no_formula_decoder
