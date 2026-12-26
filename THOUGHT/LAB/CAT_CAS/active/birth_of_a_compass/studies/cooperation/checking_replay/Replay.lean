/-
A possible-history statement. The affine orbit computation in
command_space.py connects the physical game to these signatures.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 20000000
set_option maxRecDepth 8192
namespace Replay

def pairs : List Nat := [3,5,6,9,10,12,17,18,20,24,33,34,36,40,48,65,66,68,72,80,96,129,130,132,136,144,160,192]
def width (m : Nat) := ((List.range 8).filter m.testBit).length
def canHide (m : Nat) := pairs.any fun p => m &&& p == 0

theorem pairFamily :
    ∀ m : Fin 256, m.val ∈ pairs ↔ width m.val = 2 := by decide +kernel

theorem threshold :
    ∀ m : Fin 256, canHide m.val = true ↔ width m.val ≤ 6 := by decide +kernel

theorem twoReadings :
    (0 : Nat) &&& 15 = 48 &&& 15 ∧ (0 : Nat) &&& 240 ≠ 48 &&& 240 := by decide

-- Codes 0..7 record which actions showed at least one failure,
-- when no single packet showed three. Codes 8..10 record an
-- exceptional action with three or more failures in one packet.
abbrev Panel := Fin 11
abbrev Profile := Fin 8

def forced (p : Panel) : Option Profile :=
  if p.val < 7 then none else if p.val == 7 then some 0
  else if p.val == 8 then some 6 else if p.val == 9 then some 5 else some 3

def possible (p : Panel) (x : Profile) : Bool :=
  if p.val < 8 then p.val &&& x.val == 0 else forced p == some x

def extra (x : Profile) : Bool := [0,3,5,6,7].contains x
def yes (x : Profile) : List Profile := [1,2,4,x]
def no (x : Profile) : List Profile := [0,2,4,if x == 0 then 7 else x]
def helps (s : List Profile) := [1,2,4].all s.contains
def fits (ps : List Panel) (s : List Profile) := ∀ p ∈ ps, s.any (possible p) = true

theorem populations : ∀ x : Profile, extra x = true →
    (yes x).Nodup ∧ (no x).Nodup ∧ helps (yes x) = true ∧ helps (no x) = false := by
  decide +kernel

theorem panelRule : ∀ p : Panel, ∀ x : Profile, extra x = true →
    ((yes x).any (possible p) = true ↔ forced p = none ∨ forced p = some x) := by
  decide +kernel

theorem simulate : ∀ p : Panel, ∀ x : Profile, extra x = true →
    (yes x).any (possible p) = true → (no x).any (possible p) = true := by
  decide +kernel

theorem noCertainUpgrade (ps : List Panel) (x : Profile) (hx : extra x = true)
    (h : fits ps (yes x)) :
    ∃ s : List Profile, s.length = 4 ∧ s.Nodup ∧ helps s = false ∧ fits ps s := by
  exact ⟨no x, rfl, (populations x hx).2.1, (populations x hx).2.2.2,
         fun p hp => simulate p x hx (h p hp)⟩

def clash (ps : List Panel) :=
  ∃ p ∈ ps, ∃ q ∈ ps, ∃ a b, forced p = some a ∧ forced q = some b ∧ a ≠ b

theorem rangeForced : ∀ p : Panel, ∀ x : Profile, forced p = some x → extra x = true := by
  decide +kernel

theorem criterion (ps : List Panel) :
    (∃ x, extra x = true ∧ fits ps (yes x)) ↔ ¬clash ps := by
  constructor
  · rintro ⟨x, hx, h⟩ ⟨p, hp, q, hq, a, b, ha, hb, hab⟩
    have left := (panelRule p x hx).mp (h p hp)
    have right := (panelRule q x hx).mp (h q hq)
    simp [ha] at left
    simp [hb] at right
    exact hab (left.trans right.symm)
  · intro h
    by_cases existsOne : ∃ p ∈ ps, ∃ x, forced p = some x
    · obtain ⟨p, hp, x, hx⟩ := existsOne
      have ex := rangeForced p x hx
      refine ⟨x, ex, ?_⟩
      intro q hq
      apply (panelRule q x ex).mpr
      cases eq : forced q with
      | none => exact Or.inl rfl
      | some y =>
        by_cases e : x = y
        · exact Or.inr (congrArg some e.symm)
        · exact False.elim (h ⟨p, hp, q, hq, x, y, hx, eq, e⟩)
    · refine ⟨7, by decide, ?_⟩
      intro p hp
      apply (panelRule p 7 (by decide)).mpr
      cases eq : forced p with
      | none => exact Or.inl rfl
      | some y => exact False.elim (existsOne ⟨p, hp, y, eq⟩)

end Replay
#print axioms Replay.pairFamily
#print axioms Replay.threshold
#print axioms Replay.twoReadings
#print axioms Replay.populations
#print axioms Replay.panelRule
#print axioms Replay.simulate
#print axioms Replay.noCertainUpgrade
#print axioms Replay.rangeForced
#print axioms Replay.criterion
