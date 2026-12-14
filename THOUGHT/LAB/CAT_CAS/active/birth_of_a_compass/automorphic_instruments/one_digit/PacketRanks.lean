/- Exact association witnesses for two Picard observation histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 3500000
namespace PacketRanks

abbrev R := Fin 3
abbrev S := Fin 6
abbrev Box := Int × Int

def at3 {α : Type} (a b c : α) (i : R) : α :=
  if i = 0 then a else if i = 1 then b else c

def perm (p : S) : R → R :=
  match p.val with
  | 0 => at3 0 1 2
  | 1 => at3 0 2 1
  | 2 => at3 1 0 2
  | 3 => at3 1 2 0
  | 4 => at3 2 0 1
  | _ => at3 2 1 0

def inv (p : S) : S := if p = 3 then 4 else if p = 4 then 3 else p
def parity (p : S) : Bool := p == 1 || p == 2 || p == 5

theorem enumeration :
    (∀ p : S, ∀ i : R, perm (inv p) (perm p i) = i) ∧
    (∀ p q : S, p ≠ q → ∃ i : R, perm p i ≠ perm q i) := by
-- BEGIN_PROOF:enumeration
  decide
-- END_PROOF:enumeration

theorem cycle :
    ∀ p q : S, p ≠ q → (parity p = parity q ↔ ∀ i : R, perm p i ≠ perm q i) := by
-- BEGIN_PROOF:cycle
  decide
-- END_PROOF:cycle

theorem compose :
    ∀ a b p : S, (∀ i : R, perm a i = perm b (perm p i)) →
      (parity a = parity b ↔ parity p = false) := by
-- BEGIN_PROOF:compose
  decide
-- END_PROOF:compose

structure Data where
  x : R → Int
  y : R → Int
  bx : R → Box
  bys : R → Box
  ax : R → Box
  ay : R → Box
  first : R → Int
  second : R → Int

def slopes : Int × Int := (426585486193,705150135493)
def errors : Int × Int := (154703807828,156181429613)
def low : Data :=
  ⟨at3 (-2530) (-2380) 3415,
   at3 770 780 810,
   at3 (-2546036077695,-2517736077695) (-2394096037220,-2365796037220) (3401725300590,3430025300590),
   at3 (645627165266,771627165266) (762724647535,888724647535) (803514749115,929514749115),
   at3 (-2544430820236,-2513330820236) (-2396818705990,-2365718705990) (3398942460150,3430042460150),
   at3 (724425151610,912425151610) (637501444144,825501444144) (766073011042,954073011042),
   at3 (-315290935490) (-220393191300) 2318080027018,
   at3 (-977197648965) (-955465794609) 3263674023530⟩
def cross : Data :=
  ⟨at3 2270 2340 2345,
   at3 50 92 1120,
   at3 (2258600890868,2286900890868) (2329610686934,2357910686934) (2330665903256,2358965903256),
   at3 (-18979223002,107020776998) (25134944436,151134944436) (1060682949810,1186682949810),
   at3 (2261208399556,2292308399556) (2326778230812,2357878230812) (2329998152280,2361098152280),
   at3 (-26089228393,161910771607) (-6090957599,181909042401) (1033325307253,1221325307253),
   at3 1013523380177 1105869888765 2112728246359,
   at3 1684706278834 1702067258794 2761001021409⟩

-- Witness coordinates are given in thousandths. Boxes and slopes are in trillionths.
def inside (t : Int) (b : Box) : Bool := b.1 ≤ t && t ≤ b.2

def test (d : Data) (i j a z : R) : Bool :=
  let x := d.x i * 1000000000
  let y := d.y j * 1000000000
  let T : Int := 1000000000000
  let probe := fun c e m => inside (c*x + (y-m)*T) (-e*T,e*T)
  inside x (d.bx i) && inside y (d.bys j) &&
  inside x (d.ax a) && inside y (d.ay a) &&
  probe slopes.1 errors.1 (d.first z) && probe slopes.2 errors.2 (d.second z)

-- At low 74 every y permutation is legal for identity x-to-pilots.
theorem sixInputs :
    ∀ u : S, ∀ i : R, test low i (perm (inv u) i) i i = true ∧
      perm u (perm (inv u) i) = i := by
-- BEGIN_PROOF:sixInputs
  decide
-- END_PROOF:sixInputs

def left (p : S) (i : R) : R :=
  if i = 0 then 0 else if perm p i = 2 then 2 else 1

-- At mixed 2603 the four x permutations use identity y-to-pilots.
theorem fourInputs :
    ∀ p : S, p.val < 4 →
      (∀ i : R, test cross i (perm p i) (left p i) (perm p i) = true) ∧
      (∀ i j : R, left p i = left p j → i = j) := by
-- BEGIN_PROOF:fourInputs
  decide
-- END_PROOF:fourInputs

variable {X Y : Type}

-- Restrict any two separate encoders to the diagonal inputs (u,u).
-- The observations give a different decoder at each history.
theorem separate (f : S → X) (g : S → Y) (d e : X → Y → S)
    (a : ∀ u, d (f 0) (g u) = inv u)
    (b : ∀ u : S, u.val < 4 → e (f u) (g 0) = u) :
    (∀ i j, g i = g j → i = j) ∧
    (∀ i j : S, i.val < 4 → j.val < 4 → f i = f j → i = j) := by
-- BEGIN_PROOF:separate
  have inj : ∀ i j : S, inv i = inv j → i = j := by decide
  constructor
  · intro i j h
    apply inj
    rw [← a i, ← a j, h]
  · intro i j hi hj h
    exact (b i hi).symm.trans ((congrArg (fun z => e z (g 0)) h).trans (b j hj))
-- END_PROOF:separate

theorem noYOnly (f : S → S → Y) (d : Y → S)
    (win : ∀ p : S, p.val < 4 → d (f 0 0) = p) : False := by
-- BEGIN_PROOF:noYOnly
  have h := (win 0 (by decide)).symm.trans (win 1 (by decide))
  exact (by decide : (0 : S) ≠ 1) h
-- END_PROOF:noYOnly

def edges : List (Nat × Nat) :=
  [(0,1),(0,2),(0,3),(0,4),(1,2),(1,3),(1,4),(2,3),(2,4),(3,5),(4,5)]
def code (n : Nat) : Fin 4 :=
  match n with
  | 1 => 1
  | 2 => 2
  | 3 | 4 => 3
  | _ => 0

theorem sufficient : ∀ p ∈ edges, code p.1 ≠ code p.2 := by
-- BEGIN_PROOF:sufficient
  decide
-- END_PROOF:sufficient

-- A pair of rival assignments survives a common independent extension.
theorem extension {A B L : Type} (ok : A → Prop) (extra : B → Prop)
    (tag : A → X) (link : A → L) (a b : A) (c : B)
    (ha : ok a) (hb : ok b) (hc : extra c)
    (tie : tag a = tag b) (split : link a ≠ link b) (send : X → B → Y) :
    ∃ i j : A × B, (ok i.1 ∧ extra i.2) ∧ (ok j.1 ∧ extra j.2) ∧
      send (tag i.1) i.2 = send (tag j.1) j.2 ∧ link i.1 ≠ link j.1 := by
-- BEGIN_PROOF:extension
  exact ⟨(a,c),(b,c),⟨ha,hc⟩,⟨hb,hc⟩,congrArg (fun t => send t c) tie,split⟩
-- END_PROOF:extension

def xs : R → Int := at3 0 1 2
def boxes (e : Int) (i : R) : Box :=
  (xs i * 1000000000-e, xs i * 1000000000+e)
def centers (i : R) := xs i * 1000000000

def dense : Data :=
  ⟨xs, xs, boxes 14150000000, boxes 63000000000,
   boxes 15550000000, boxes 94000000000, centers, centers⟩

theorem denseInputs : ∀ i j k : R, test dense i j i k = true := by
-- BEGIN_PROOF:denseInputs
  decide
-- END_PROOF:denseInputs

theorem denseSeparate (f : S → X) (g : S → Y) (d : X → Y → S)
    (a : ∀ u, d (f 0) (g u) = inv u) (b : ∀ u, d (f u) (g 0) = u) :
    (∀ i j, g i = g j → i = j) ∧ (∀ i j, f i = f j → i = j) := by
-- BEGIN_PROOF:denseSeparate
  refine ⟨(separate f g d d a (fun u _ => b u)).1, ?_⟩
  intro i j h
  exact (b i).symm.trans ((congrArg (fun z => d z (g 0)) h).trans (b j))
-- END_PROOF:denseSeparate

end PacketRanks

#print axioms PacketRanks.enumeration
#print axioms PacketRanks.cycle
#print axioms PacketRanks.compose
#print axioms PacketRanks.sixInputs
#print axioms PacketRanks.fourInputs
#print axioms PacketRanks.separate
#print axioms PacketRanks.noYOnly
#print axioms PacketRanks.sufficient
#print axioms PacketRanks.extension
#print axioms PacketRanks.denseInputs
#print axioms PacketRanks.denseSeparate
