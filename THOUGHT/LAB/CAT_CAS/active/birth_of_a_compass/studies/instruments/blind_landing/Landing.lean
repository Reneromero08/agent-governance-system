/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
-/
import Std
set_option autoImplicit false
namespace LandingStudy

-- True sign means increasing. Last coordinate is the direction on A.
abbrev World := Bool × Nat × Bool
abbrev Question := Nat × Nat × Nat
def worlds : List World :=
  [true, false].flatMap fun s =>
    (List.range 11).flatMap fun j => [(s,j,true), (s,j,false)]

def test (u : World) (q : Question) : Bool :=
  let (s,j,d) := u
  let (wait,i,ref) := q
  let endPoint :=
    if wait = 0 then i else if wait = 1 then 11 + (j + (if s then i else 11-i))%11
    else (i + (if d then 1 else 10))%11
  endPoint == ref

def panel : List Question :=
  [(2, 0, 1),
   (1, 0, 11),
   (1, 6, 17),
   (1, 6, 18),
   (1, 1, 13),
   (1, 1, 14),
   (1, 7, 20),
   (1, 7, 21),
   (1, 2, 16),
   (1, 2, 17),
   (1, 7, 12),
   (1, 7, 13),
   (1, 1, 19),
   (1, 1, 20),
   (1, 6, 15)]

def code (u : World) := panel.foldl (fun a q => 2*a + (test u q).toNat) 0

set_option maxHeartbeats 6000000 in
theorem fixedWorks : worlds.length = 44 ∧ panel.length = 15 ∧
    (worlds.map code).Nodup := by decide +kernel

-- Weight sum of 22 distinct matching signatures. There is at
-- most one of weight zero and at most k of weight one.
theorem fixedLower (empty single rest k all : Nat) (total : empty+single+rest = 22)
    (zero : empty ≤ 1) (one : single ≤ k) (incidence : single+2*rest ≤ 2*k)
    (direction : k+1 ≤ all) : 15 ≤ all := by omega

def pair (i j : Nat) : Question := (1, (6*(j+11-i))%11, 11+(6*(i+j))%11)

-- After ten negatives the last two candidates have index 10.
def recover (f : Question → Bool) : World :=
  let d := f (2,0,1)
  let k := ((List.range 10).find? (fun i => f (pair i i))).getD 10
  (f (pair k ((k+1)%11)), k, d)

set_option maxHeartbeats 4000000 in
theorem adaptiveWorks :
    worlds.all (fun u => recover (test u) == u) = true := by decide +kernel

theorem adaptiveLower (negatives all : Nat) (eliminated : 21 ≤ 2*negatives)
    (direction : negatives+1 ≤ all) : 12 ≤ all := by omega

-- Two one-bit readings have identical margins for both classes.
theorem sameMargins :
    105153+2*16050+10884 = 148137 ∧ 98881+2*22322+4612 = 148137 ∧
    16050+10884 = 22322+4612 ∧ 10884 > 4612 := by decide +kernel

theorem positivePrefix (xs : List Nat) (valid : ∀ x ∈ xs, 0 < x) :
    0 < xs.prod := by
  induction xs with
  | nil => decide
  | cons a tail ih =>
    rw [List.prod_cons]
    exact Nat.mul_pos (valid a List.mem_cons_self)
      (ih fun x hx => valid x (List.mem_cons_of_mem a hx))

-- A row (r,s,b,c) prices a read at c*r/s - b in common units.
-- Rows ordered by initial hit count. The first row has no marked site.
abbrev Price := Int × Int × Int × Int
def limits : List Price :=
  [(0, 1, 439502312310143002829511006397500, -163405649668576043166438000000000),
   (8733250, 20697931, 92459346169080644227240969059000, 94941525773637110517069120000000),
   (14429284, 20697931, 20399436786298417331757155033840, 22743610696935738655357312000000),
   (20125318, 20697931, 4811973651814211434419708673248, 4858826703712360442718054400000),
   (22784136, 20697931, 1135902520777259392584926129088, 909037186957190433886965760000),
   (25442954, 20697931, 243473972219282926279647955840, 145979384511221785569239040000),
   (28101772, 20697931, 44119246545421699455385931520, 19733617749151982184284160000),
   (30760590, 20697931, 6521886251585138001674718720, 2217783903946736923607040000),
   (33419408, 20697931, 785380015361386695726283776, 208339658305512563343360000),
   (36078226, 20697931, 79289543105804226043754496, 16818415035948637224960000),
   (38737044, 20697931, 6934776681056758343331840, 1201681973439505367040000),
   (2, 1, 552576438406338518507520, 84052349264520806400000)]

def triple : List Price :=
  [(46422937030, 35473937131, 4811973651814211434419708673248, 4858826703712360442718054400000)]

def below (q : Price) : Bool :=
  let (r,s,b,c) := q
  decide (0 < s ∧ (r = 0 ∨ 0 < c) ∧ c*r < b*s)

def above (q : Price) : Bool :=
  let (r,s,b,c) := q
  decide (0 < s ∧ 0 < c ∧ b*s < c*r)

theorem initialBounds : limits.length = 12 ∧ limits.all below = true ∧
    triple.any above = true := by decide +kernel

theorem pricingMonotone (c x y b : Int) (slope : 0 ≤ c)
    (bound : x ≤ y) (loss : c*y < b) : c*x < b :=
  Int.lt_of_le_of_lt (Int.mul_le_mul_of_nonneg_left bound slope) loss

-- Each argument is in common expected money units for the whole horizon.
theorem stop (ceiling current fee continuation : Int)
    (full : continuation ≤ ceiling) (close : ceiling-current ≤ fee) :
    continuation-fee ≤ current := by omega

def matching : Int := 379959641043283566968846189690380
def blockFee : Int := 751735272981730582080188184597120
def ceiling : Int := 792775664774813201441708737645580

theorem oneUsePrices : 0 < matching ∧ matching < blockFee ∧
    blockFee < ceiling ∧ ceiling < 2*blockFee := by decide +kernel

-- After the first block, either deploy at once with at most
-- matching value, or buy another block before any deployment.
theorem declineSingle (after : Int)
    (cap : after ≤ matching ∨ after + blockFee ≤ ceiling) : after - blockFee < 0 := by
  obtain ⟨_, h, _, h'⟩ := oneUsePrices
  omega

end LandingStudy
#print axioms LandingStudy.fixedWorks
#print axioms LandingStudy.fixedLower
#print axioms LandingStudy.adaptiveWorks
#print axioms LandingStudy.adaptiveLower
#print axioms LandingStudy.sameMargins
#print axioms LandingStudy.positivePrefix
#print axioms LandingStudy.initialBounds
#print axioms LandingStudy.pricingMonotone
#print axioms LandingStudy.stop
#print axioms LandingStudy.oneUsePrices
#print axioms LandingStudy.declineSingle
