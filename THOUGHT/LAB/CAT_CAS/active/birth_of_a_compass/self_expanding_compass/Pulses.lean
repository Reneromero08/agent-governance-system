/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
-/
import Std
set_option autoImplicit false
set_option maxRecDepth 8000
set_option maxHeartbeats 4000000
namespace Pulse

-- Each step XORs a phase into a dirty accumulator. A pass observes
-- its relative change and then undoes the pulses in reverse order.
def parity (v : List Bool) : Bool := v.foldr Bool.xor false

def fire (v : List Bool) (b : Bool) : Bool := v.foldl Bool.xor b

theorem foldEffect (v : List Bool) (b : Bool) : fire v b = (b ^^ parity v) := by
  induction v generalizing b with
  | nil => simp [fire, parity]
  | cons x xs ih =>
    change fire xs (b ^^ x) = (b ^^ (x ^^ parity xs))
    rw [ih, Bool.xor_assoc]

theorem undo (v : List Bool) (b : Bool) : fire v.reverse (fire v b) = b := by
  induction v generalizing b with
  | nil => rfl
  | cons x xs ih =>
    rw [List.reverse_cons]
    change fire (xs.reverse ++ [x]) (fire xs (b ^^ x)) = b
    unfold fire at *
    rw [List.foldl_append, ih]
    cases b <;> cases x <;> rfl

def pass (v : List Bool) (loan meter : Bool) : Bool × Bool :=
  let hit := fire v loan
  (fire v.reverse hit, (meter ^^ loan) ^^ hit)

theorem extract (v : List Bool) (b m : Bool) :
    pass v b m = (b, m ^^ parity v) := by
  unfold pass
  dsimp only
  rw [undo, foldEffect]
  cases m <;> cases b <;> cases parity v <;> rfl

theorem restore (v : List Bool) (b m : Bool) :
    let z := pass v b m
    pass v z.1 z.2 = (b,m) := by
  simp only [extract]
  cases m <;> cases parity v <;> rfl

-- Distributing the two contributions across an arbitrary program.
theorem combine (v : List (Bool × Bool)) :
    parity (v.map (fun x => x.1 ^^ x.2)) =
    (parity (v.map Prod.fst) ^^ parity (v.map Prod.snd)) := by
  induction v with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons]
    change ((x.1 ^^ x.2) ^^ parity (xs.map (fun t => t.1 ^^ t.2))) =
      ((x.1 ^^ parity (xs.map Prod.fst)) ^^ (x.2 ^^ parity (xs.map Prod.snd)))
    rw [ih]
    generalize parity (xs.map Prod.fst) = a
    generalize parity (xs.map Prod.snd) = b
    rcases x with ⟨c,d⟩
    cases a <;> cases b <;> cases c <;> cases d <;> rfl

-- If each individual response is preserved, adaptive queries agree too.
theorem obstruction {S A : Type} (response : S → A → Bool) (x y : S)
    (same : ∀ a, response x a = response y a) (choose : List Bool → A)
    (n : Nat) (h : List Bool) :
    Nat.repeat (fun q => response x (choose q) :: q) n h =
    Nat.repeat (fun q => response y (choose q) :: q) n h := by
  have f : (fun q => response x (choose q) :: q) = (fun q => response y (choose q) :: q) :=
    funext fun q => congrArg (fun b => b :: q) (same _)
  rw [f]

-- A bit at position delta says that a sign changes on translating
-- a four-bit preparation by delta. Basis columns list those 16 bits.
def signature (m : Nat) : Nat :=
  (if m.testBit 0 then 43690 else 0) ^^^ (if m.testBit 1 then 52428 else 0) ^^^
  (if m.testBit 2 then 61680 else 0) ^^^ (if m.testBit 3 then 65280 else 0)

abbrev Wire := Nat × Nat
structure Panel where
  publicRows : List Nat
  lines : Nat
  buttons : List Wire

def valid (p : Panel) : Bool :=
  p.lines ≤ 12 && p.publicRows.all (fun r => r < 16) &&
  p.buttons.all (fun w => w.1 < 16 && 0 < w.2 && w.2 < 2^p.lines)

def effect (p : Panel) (word : List Nat) : Wire :=
  word.foldl (fun acc k =>
    let w := p.buttons[k]?.getD (0,0)
    (acc.1 ^^^ w.1, acc.2 ^^^ w.2)) (0,0)

def usable (p : Panel) (word : List Nat) : Bool :=
  0 < word.length && word.length ≤ 8 && word.eraseDups.length == word.length &&
  word.all (fun k => k < p.buttons.length) && (effect p word).2 == 0

def covered (p : Panel) (bank : List (List Nat)) : Nat :=
  let old := p.publicRows.foldl (fun a v => a ||| signature v) 0
  bank.foldl (fun a w => a ||| signature (effect p w).1) old

def improves (p : Panel) (bank : List (List Nat)) (word : List Nat) : Bool :=
  let before := covered p bank
  valid p && bank.all (usable p) && usable p word &&
  (before ||| signature (effect p word).1) != before

-- A vector of shifts, one per loan line, encoded across all 16 deltas.
-- For every tied delta these shifts reproduce every individual signal
-- change. A uniform unknown loan can be translated by them bijectively.
def ceiling (p : Panel) (bank : List (List Nat)) (shifts : List Nat) : Bool :=
  let seen := covered p bank
  valid p && bank.all (usable p) && shifts.length == p.lines &&
  shifts.all (fun v => v < 65536) && p.buttons.all (fun w =>
    let change := shifts.zipIdx.foldl
      (fun a t => if w.2.testBit t.2 then a ^^^ t.1 else a) 0
    ((change ^^^ signature w.1) ||| seen) == seen)

end Pulse
#print axioms Pulse.foldEffect
#print axioms Pulse.undo
#print axioms Pulse.extract
#print axioms Pulse.restore
#print axioms Pulse.combine
#print axioms Pulse.obstruction
