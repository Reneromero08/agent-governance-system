/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
-/
import Std
set_option autoImplicit false
namespace Cadence

theorem price (c : Nat) :
    11*(246 + 196*c) + 196*32 = 8978 + 196*(11*c) := by omega

theorem profitable (c : Nat) : 8978 < 11*(246 + 196*c) ↔ 3 ≤ c := by
  constructor <;> intro h <;> omega

-- Conditional on s even highs, each odd bit has probability
-- (8-s)/11 of being high and the sum of its neighbor weights is 2s.
def reward (s : Fin 9) := 2*s.val*(8-s.val)

theorem passiveIdentity : ∀ s : Fin 9,
    reward s + 2*((s.val-4)+(4-s.val))^2 = 32 := by decide +kernel

theorem passiveBound (s : Fin 9) : reward s ≤ 32 := by
  have h := passiveIdentity s
  omega

theorem breakEven : ∀ s : Fin 9, reward s = 32 ↔ s.val = 4 := by decide +kernel

-- Any common-denominator weighting of the even patterns, including
-- posterior weights at a stopping history with only even probes.
theorem anyMixture (ws : List (Fin 9 × Nat)) :
    (ws.map (fun z => z.2 * reward z.1)).sum ≤
    (ws.map (fun z => z.2 * 32)).sum := by
  induction ws with
  | nil => exact Nat.le_refl 0
  | cons e rest ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (passiveBound e.1)) ih

-- Compare each branch with its best available continuation.
theorem splitControl (a b c d : Nat) :
    max (a + b) (c + d) ≤ max a c + max b d := by omega

-- The wrapper recomputes these rows from the exact search.
-- signs: hits, bordering hits, signed miss, signed hit
-- scores: hits, adjacent pairs capped at 2, best single even,
-- best planned pair, feedback starting odd, feedback starting even
-- starts: first wait, best single, best feedback for history 2
def signs : List (Nat × Nat × Int × Int) :=
  [(0, 0, -678681715462381695910950000, -223122658809742823003340000),
   (1, 0, -126243550877460057169596000, -46881933456101644665960000),
   (1, 1, -174683104843601440086468000, 1557620510039738250912000),
   (2, 0, -23674167438820278691105600, -10337806888732985568133760),
   (2, 1, -35278050447460961678532800, 1266076119907697419293440),
   (2, 2, -46881933456101644665960000, 12869959128548380406720640),
   (3, 0, -5379820456373434095972480, -2439742997350708129947392),
   (3, 1, -7858813672553209832053120, 39250218829067606133248),
   (3, 2, -10337806888732985568133760, 2518243435008843342213888),
   (4, 0, -1512154031067860748430080, -576519014772306758706688),
   (4, 1, -1975948514209284439188736, -112724531630883067948032),
   (4, 2, -2439742997350708129947392, 351069951510540622810624),
   (5, 0, -427560459148611059146240, -123692424650403336115200),
   (5, 1, -502039736960458908926464, -49213146838555486334976),
   (5, 2, -576519014772306758706688, 25266130973292363445248),
   (6, 0, -103556080008411517559808, -22428615213720235395072),
   (6, 1, -113624252329407426837504, -12360442892724326117376),
   (6, 2, -123692424650403336115200, -2292270571728416839680),
   (7, 0, -20165570413774585473024, -3316666916885215850496),
   (7, 1, -21297092813747410434048, -2185144516912390889472),
   (7, 2, -22428615213720235395072, -1053622116939565928448),
   (8, 0, -3104075428818366296064, -399455904177088880640),
   (8, 1, -3210371172851791073280, -293160160143664103424),
   (8, 2, -3316666916885215850496, -186864416110239326208),
   (9, 0, -382294256181222924288, -40328742770948456448),
   (9, 1, -390875080179155902464, -31747918773015478272),
   (9, 2, -399455904177088880640, -23167094775082500096),
   (10, 1, -39715639723275239424, -2913988587715362816),
   (10, 2, -40328742770948456448, -2300885540042145792),
   (11, 2, -3527091635388579840, -195281495586570240)]

def scores : List (Nat × Nat × Nat × Nat × Nat × Nat) :=
  [(0, 0, 0, 0, 0, 0),
   (1, 0, 0, 482187314765849161818960000, 482187314765849161818960000, 520888016497749665568752000),
   (2, 0, 0, 122936410334265400194732800, 136790590058599050831878400, 173811856525044990454958080),
   (2, 1, 0, 1282277346639499042447380480, 1282277346639499042447380480, 862287261612741487250282880),
   (3, 0, 0, 15269609236078943177136640, 15269609236078943177136640, 19277909914609081495622656),
   (3, 1, 0, 249858236233238609957231616, 249858236233238609957231616, 168722310145592503928330496),
   (3, 2, 0, 270016085560923497004056576, 270016085560923497004056576, 179113847168255802126026496),
   (4, 0, 0, 805993628252464925506560, 805993628252464925506560, 805993628252464925506560),
   (4, 1, 0, 33938681580188426356113408, 33938681580188426356113408, 23521686751206221728311808),
   (4, 2, 0, 37571301944939116301707264, 37571301944939116301707264, 25741680676143334327787008),
   (5, 0, 0, 0, 0, 0),
   (5, 1, 0, 2083486060351330568196096, 2303867660557364677928960, 1752486638891324182066176),
   (5, 2, 0, 2395361128261757223297024, 2615742728467791333029888, 2108169118322311058973696),
   (6, 1, 0, 39469456828987753328640, 39469456828987753328640, 0),
   (6, 2, 0, 66799471900230181474304, 66799471900230181474304, 0),
   (7, 2, 0, 1060914912817156431872, 1060914912817156431872, 0),
   (8, 2, 0, 0, 0, 0),
   (9, 2, 0, 0, 0, 0),
   (10, 2, 0, 0, 0, 0),
   (11, 2, 0, 0, 0, 0)]

def starts : List (Nat × Nat × Nat) :=
  [(1, 0, 263692977971628747411417600),
   (2, 0, 520888016497749665568752000),
   (3, 1557620510039738250912000, 482187314765849161818960000),
   (4, 0, 248260308529960953658224000),
   (5, 1557620510039738250912000, 482187314765849161818960000),
   (6, 0, 520888016497749665568752000),
   (7, 0, 263692977971628747411417600),
   (8, 0, 104360574172662462811104000),
   (9, 0, 263692977971628747411417600),
   (10, 0, 104360574172662462811104000),
   (11, 0, 263692977971628747411417600),
   (12, 0, 104360574172662462811104000),
   (13, 0, 263692977971628747411417600),
   (14, 0, 104360574172662462811104000),
   (15, 0, 263692977971628747411417600),
   (16, 0, 104360574172662462811104000),
   (17, 0, 263692977971628747411417600),
   (18, 0, 104360574172662462811104000),
   (19, 0, 263692977971628747411417600),
   (20, 0, 104360574172662462811104000),
   (21, 0, 263692977971628747411417600),
   (22, 0, 104360574172662462811104000)]

def signOK (z : Nat × Nat × Int × Int) : Bool :=
  let (m, b, miss, hit) := z
  decide (miss < 0 ∧ (0 < hit ↔ 0 < b ∧ m ≤ 2*b+1))

theorem profitableGaps : signs.length = 30 ∧ signs.all signOK = true := by decide +kernel

def profileOK (z : Nat × Nat × Nat × Nat × Nat × Nat) : Bool :=
  let (m, p, singleEven, plan, odd, even) := z
  let isolated := (p = 0 ∧ 1 ≤ m ∧ m ≤ 3)
  decide (singleEven = 0 ∧ plan ≤ max odd even ∧
          (odd < even ↔ isolated) ∧
          (plan < max odd even ↔ isolated ∨ (m = 5 ∧ 0 < p)))

theorem feedbackBoundary : scores.length = 20 ∧ scores.all profileOK = true := by
  decide +kernel

def optimal (col : Nat × Nat × Nat → Nat) :=
  let best := (starts.map col).foldl max 0
  (starts.filter (fun row => col row == best)).map Prod.fst

set_option maxHeartbeats 2000000 in
theorem revisitExample : starts.map Prod.fst = (List.range 22).map Nat.succ ∧
    optimal (fun z => z.2.1) = [3, 5] ∧ optimal (fun z => z.2.2) = [2, 6] := by
  decide +kernel

end Cadence
#print axioms Cadence.price
#print axioms Cadence.profitable
#print axioms Cadence.passiveIdentity
#print axioms Cadence.passiveBound
#print axioms Cadence.breakEven
#print axioms Cadence.anyMixture
#print axioms Cadence.splitControl
#print axioms Cadence.profitableGaps
#print axioms Cadence.feedbackBoundary
#print axioms Cadence.revisitExample
