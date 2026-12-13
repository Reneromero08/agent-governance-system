/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
-/
import Std
set_option autoImplicit false
namespace RepairStudy

-- A flip at any position applies the same operation to the value.
-- This statement works in any dimension and with any value type.
def walk {α : Type} (f : α → α) (r : α) : List Bool → α
  | [] => r
  | false :: t => walk f r t
  | true :: t => f (walk f r t)

theorem commutes {α : Type} (f : α → α) (r : α) (t : List Bool) :
    walk f (f r) t = f (walk f r t) := by
  induction t with
  | nil => rfl
  | cons b t ih => cases b <;> simp only [walk, ih]

def EdgeLaw {α : Type} (n : Nat) (f : α → α) (w : List Bool → α) : Prop :=
  ∀ p t : List Bool, p.length + 1 + t.length = n →
    w (p ++ (true :: t)) = f (w (p ++ (false :: t)))

theorem propagation {α : Type} {n : Nat} {f : α → α} {w : List Bool → α}
    (law : EdgeLaw n f w) (p t : List Bool) (len : p.length + t.length = n) :
    w (p ++ t) = walk f (w (p ++ List.replicate t.length false)) t := by
  induction t generalizing p with
  | nil => rfl
  | cons b t ih =>
    have size : (p ++ [false]).length + t.length = n := by
      simp only [List.length_append, List.length_cons, List.length_nil] at *
      omega
    have step := ih (p ++ [false]) size
    rw [List.append_assoc, List.append_assoc] at step
    simp only [List.singleton_append] at step
    rw [List.length_cons, List.replicate_succ]
    cases b with
    | false => exact step
    | true =>
      have h : p.length + 1 + t.length = n := by simp only [List.length_cons] at len; omega
      rw [law p t h, step, walk]

-- Conversely, the extension from any root has the required edges.
theorem everyEdge {α : Type} (n : Nat) (f : α → α) (r : α) :
    EdgeLaw n f (walk f r) := by
  intro p t h
  clear h
  induction p with
  | nil => rfl
  | cons b p ih => cases b <;> simp only [List.cons_append, walk, ih]

-- For a fixed edge sum 2*c the two masses are c+x and c-x.
theorem interval (c x : Int) :
    (0 ≤ c+x ∧ 0 ≤ c-x) ↔ (-c ≤ x ∧ x ≤ c) := by
  constructor <;> rintro ⟨a,b⟩ <;> constructor <;> omega

def candidates : Nat := 176
def rank : Nat := 165
def dimension : Nat := 11
def vertices : Nat := 2048

theorem parameterCount : candidates = 16*dimension ∧ candidates - rank = dimension ∧
    2^dimension = vertices := by decide +kernel

-- One selected input per switch. Exhaust all 176 possible causes of
-- each of eleven distinguished responses of probe 85.
def input : Nat := 85
def outputs : List Nat := [90, 180, 360, 720, 353, 706, 325, 650, 269, 538, 45]
def switches : List Nat := [3, 3, 3, 3, 9, 9, 12, 12, 6, 6, 3]
def count (s : Nat) : Nat := s%2 + s/2%2 + s/4%2 + s/8%2
def choose (s : Nat) : Nat :=
  (1 + s % 2) + 4*(1 + s / 2 % 2) + 16*(1 + s / 4 % 2) + 64*(1 + s / 8 % 2)

def turn (m r : Nat) : Nat := m * 2^r % 2048 + m / 2^(11-r)

set_option maxHeartbeats 1500000 in
theorem isolating : choose 0 = input ∧
    ∀ z : Fin 11, (switches[z.val]?.getD 16 < 16 ∧
      count (switches[z.val]?.getD 16) = 2 ∧ ∀ s : Fin 16, ∀ r : Fin 11,
      (turn (choose s) r = outputs[z.val]?.getD 0 ↔
        s.val = switches[z.val]?.getD 16 ∧ r = z)) := by
  decide +kernel

theorem singleRecovery (base a b : Int) (h : base + a = base + b) : a = b := by omega

-- Once offset is forgotten the coefficient at each phase is identical.
def mixed (d : Int) (xs : List Int) := (xs.map (fun x => d*x)).sum

theorem sumOnly (d : Int) (xs : List Int) : mixed d xs = d * xs.sum := by
  induction xs with
  | nil => simp [mixed]
  | cons x xs ih =>
    change d*x + mixed d xs = d*(x+xs.sum)
    rw [ih, Int.mul_add]

def balanced : List Int := [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 0]

theorem erased (d : Int) : mixed d balanced = 0 ∧ balanced ≠ List.replicate 11 0 := by
  rw [sumOnly, show balanced.sum = 0 by decide +kernel, Int.mul_zero]
  decide +kernel

-- Disjoint stopped masses in common integer units, normalized on the right.
theorem firstStop (l : List (Nat × Nat))
    (h : ∀ p ∈ l, 100*p.1 ≤ p.2) :
    100*(l.map Prod.fst).sum ≤ (l.map Prod.snd).sum := by
  induction l with
  | nil => simp
  | cons p ps ih =>
    have a := h p (by simp)
    have b := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
    simp only [List.map_cons, List.sum_cons, Nat.mul_add]
    exact Nat.add_le_add a b

def fac : Nat → Nat
  | 0 => 1
  | n+1 => (n+1)*fac n

def bin (p j : Nat) := fac 32 / (fac j * fac (32-j)) * p^j * (67-p)^(32-j)
def lower (p n : Nat) := ((List.range n).map (bin p)).sum
def den : Nat := 67^32

theorem sensorBounds : 1000000*lower 30 4 < 17*den ∧
    10000000*(den-lower 2 8) < 35*den ∧
    864*den^11 < 1000*(den-lower 30 8)^2*(lower 2 4)^9 ∧
    864*den^11 < 1000*(den-lower 30 8)^3*(lower 2 4)^8 := by decide +kernel

def calibration : Nat := 29872128
def single : Nat := 30142464
def six : Nat := 31494144

theorem cost : (55*1536+384)*352 = calibration ∧
    calibration + 2048*132 = single ∧ calibration + 6*2048*132 = six := by decide +kernel

def bad : Nat := 504219456
def missingPairs : Nat := 633832846
def missingTriple : Nat := 2290017

theorem missBounds :
    (55*1536+384)*(27*170*35 + 15*170^2)*10^12 ≤ bad*10^14 ∧
    55*44*10^12*(88000-864)^1536 ≤ missingPairs*88000^1536 ∧
    11*10^12*(22000-864)^384 ≤ missingTriple*22000^384 := by decide +kernel

theorem coverage : bad + missingPairs + missingTriple < 1141000000 ∧
    10^10 + bad + missingPairs + missingTriple < 11141000000 := by decide +kernel

end RepairStudy
#print axioms RepairStudy.commutes
#print axioms RepairStudy.propagation
#print axioms RepairStudy.everyEdge
#print axioms RepairStudy.interval
#print axioms RepairStudy.parameterCount
#print axioms RepairStudy.isolating
#print axioms RepairStudy.singleRecovery
#print axioms RepairStudy.sumOnly
#print axioms RepairStudy.erased
#print axioms RepairStudy.firstStop
#print axioms RepairStudy.sensorBounds
#print axioms RepairStudy.cost
#print axioms RepairStudy.missBounds
#print axioms RepairStudy.coverage
