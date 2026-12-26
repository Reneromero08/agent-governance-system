/- Experiment 32. Integer numerators throughout the two finite quantum circuits.
The only inequalities below concern real parts of decoder outputs. They hold
over every ordered field. Bool indices 0,1 mean false,true respectively. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace FormalGen.Recovery

abbrev Bit := Bool
abbrev Bob := Bit → Bit → Bit → Bit → Int
abbrev Ket := Bit → Bit → Bit → Bit → Int
abbrev Channel := Bit → Bit → Bob
def sign (x : Bit) : Int := if x then -1 else 1
def delta {A : Type} [DecidableEq A] (x y : A) : Int := if x = y then 1 else 0

-- Wire order Q0,Q1,Q2,Q3. Bell pair Q1,Q2 and |+> on Q3 cost a factor
-- of four in squared norm. Every unnormalized Hadamard then doubles it.
def ready (d : Bit) : Ket := fun a c j _ => delta a d * delta c j

inductive Op where
  | cz01 | cx13 | h0 | cz03 | h1 | cx01 | cx03
  deriving DecidableEq, Repr

def applyGate (v : Ket) : Op → Ket
  | .cz01 => fun a c j b => sign (a && c) * v a c j b
  | .cx13 => fun a c j b => v a c j (xor c b)
  | .h0   => fun a c j b => v false c j b + sign a * v true c j b
  | .cz03 => fun a c j b => sign (a && b) * v a c j b
  | .h1   => fun a c j b => v a false j b + sign c * v a true j b
  | .cx01 => fun a c j b => v a (xor a c) j b
  | .cx03 => fun a c j b => v a c j (xor a b)

def scramble : List Op := [.cz01, .cx13, .h0, .cz03, .h1, .cx01]
def repair : List Op := [.h0, .cx03]
def squaredNorm (ops : List Op) : Int :=
  ops.foldl (fun n g => if g == .h0 || g == .h1 then 2*n else n) 4

def sumBits (f : Bit → Bit → Int) : Int :=
  f false false + f false true + f true false + f true true

-- Trace Q0,Q1, keeping the same lost indices on both sides of |i><k|.
def survivors (ops : List Op) (i k : Bit) : Bob := fun j b l t =>
  let v := ops.foldl applyGate (ready i)
  let w := ops.foldl applyGate (ready k)
  sumBits fun a c => v a c j b * w a c l t

-- Bob has no argument for an interior wire, input state or reference.
inductive Correction where
  | cx23 | cz23
  deriving DecidableEq, Repr

def correct (m : Bob) : Correction → Bob
  | .cx23 => fun j b l t => m j (xor j b) l (xor l t)
  | .cz23 => fun j b l t => sign (j && b) * sign (l && t) * m j b l t

def receive (ops : List Correction) (m : Bob) (b t : Bit) : Int :=
  let r := ops.foldl correct m
  r false b false t + r true b true t

def diag : Bob := fun j b l t => 4 * delta j l * delta b t
def cross : Bob := fun j b l t => 4 * sign j * delta j l * delta (!b) t
def mix (m n : Bob) (s : Int) : Bob := fun j b l t => m j b l t + s * n j b l t
def traceB (m : Bob) : Int := sumBits fun j b => m j b j b
def gram (v : Bob) : Bob := fun j b l t => sumBits fun r u => v j b r u * v l t r u
def eigen (s : Bit) : Bob := fun j b r u =>
  2 * delta j r * delta u false * sign (b && xor s j)

theorem original_units : ∀ i k j b l t : Bit,
    survivors scramble i k j b l t =
    (if i = k then diag else cross) j b l t := by decide +kernel

theorem eigen_gram : ∀ s j b l t : Bit,
    gram (eigen s) j b l t = mix diag cross (sign s) j b l t := by decide +kernel

theorem exact_readout : squaredNorm scramble = 16 ∧
    (∀ i k b t : Bit, receive [.cz23] (survivors scramble i k) b t =
      8 * (delta i b * delta k t + delta i (!b) * delta k (!t))) := by
  decide +kernel

def corrections : List Correction := [.cx23, .cz23]

def crossing : Op → Bool
  | .cx13 | .cz03 | .cx03 => true
  | _ => false

theorem one_new_crossing : repair.countP crossing = 1 := by decide +kernel

-- All four complex matrix units, including both off-diagonal ones.
def IdentityOnUnits (ops : List Op) (p : List Correction) : Prop :=
  ∀ i k b t : Bit, receive p (survivors ops i k) b t =
    squaredNorm ops * delta i b * delta k t

theorem repaired_channel :
    squaredNorm (scramble ++ repair) = 32 ∧
    IdentityOnUnits (scramble ++ repair) corrections ∧
    (∀ i k j b l t : Bit, survivors (scramble ++ [.h0]) i k j b l t =
      2 * survivors scramble i k j b l t) := by
  unfold IdentityOnUnits
  decide +kernel

section
open Lean.Grind
variable {R : Type} [Field R] [LE R] [LT R] [Std.IsLinearOrder R]
  [Std.LawfulOrderLT R] [OrderedRing R]

-- The decoder's real matrix entries on inputs scaled by 16. These necessary
-- conditions allow a larger class than quantum channels. Positivity need only
-- be tested on Gram inputs against the two real vectors (1,+/-1).
abbrev Response (A : Type) := Bob → Bit → Bit → A

structure Admissible (D : Response R) : Prop where
  linear : ∀ (m n : Bob) (s b t : Bit),
    D (mix m n (sign s)) b t = D m b t + (if s then -D n b t else D n b t)
  normalized : ∀ m, traceB m = 16 → D m false false + D m true true = 1
  positive : ∀ (v : Bob) (s : Bit),
    0 ≤ D (gram v) false false + D (gram v) true true +
       (if s then -(D (gram v) false true + D (gram v) true false)
        else D (gram v) false true + D (gram v) true false)

def bell (D : Response R) (N : Channel) : R :=
  (D (N false false) false false + D (N false true) false true +
   D (N true false) true false + D (N true true) true true) / 4

theorem original_ceiling (D : Response R) (h : Admissible D) :
    bell D (survivors scramble) ≤ 1/2 := by
  have hn := h.normalized diag (by decide +kernel)
  have hp := h.positive (eigen false) true
  have hm := h.positive (eigen true) false
  have eq (s : Bit) : gram (eigen s) = mix diag cross (sign s) :=
    funext fun j => funext fun b => funext fun l => funext fun t => eigen_gram s j b l t
  have units (i k : Bit) : survivors scramble i k = if i = k then diag else cross :=
    funext fun j => funext fun b => funext fun l => funext fun t => original_units i k j b l t
  simp only [eq, h.linear, ↓reduceIte, Bool.false_eq_true] at hp hm
  simp only [bell, units, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte]
  grind
end
-- A theory witness may use the entire surviving port. Only an actual
-- correction list attached to that port counts as an executable witness.
inductive Code where
  | original | repaired
  deriving DecidableEq, Repr

def gates : Code → List Op
  | .original => scramble
  | .repaired => scramble ++ repair

def witness : Code → List Correction
  | .original => [.cz23]
  | .repaired => corrections

def overlap4 (c : Code) (p : List Correction) : Int :=
  sumBits fun i j => receive p (survivors (gates c) i j) i j

-- Fixed logical-row, logical-column, output-row, output-column order.
def units (c : Code) (p : List Correction) : List Int :=
  let bits := [false, true]
  bits.flatMap fun i => bits.flatMap fun j => bits.flatMap fun b =>
    bits.map fun t => receive p (survivors (gates c) i j) b t

def score (c : Code) (p : List Correction) : Rat :=
  (overlap4 c p : Rat) / (4 * (squaredNorm (gates c) : Rat))

theorem witness_scores :
    score .original (witness .original) = 1/2 ∧
    score .repaired (witness .repaired) = 1 := by decide +kernel

inductive Port where
  | q0 | q1 | q2 | q3 | ref | snapshot
  deriving DecidableEq, Repr

structure Program where
  inputs : List Port
  ops : List Correction

-- Ordered two-wire ABI. An empty instruction list still consumes the
-- receiver's two input registers and traces the syndrome.
def permitted (p : Program) : Bool := p.inputs == [.q2, .q3]

structure Bill where
  senderH : Nat
  senderTwo : Nat
  receiverTwo : Nat
  sent : Nat
  pairs : Nat
  live : Nat
  borrowed : Nat
  retired : Nat
  deriving DecidableEq, Repr

def cost (c : Code) (p : Program) : Bill :=
  let ls := gates c
  let n := ls.countP fun g => g == .h0 || g == .h1
  -- Initial preparation uses H twice and one CNOT. Count both the
  -- discarded interior and the final syndrome. Live is peak at Bob.
  ⟨2+n, 1+(ls.length-n), p.ops.length, 1, 1, 2, 0, 3⟩

def within (b lim : Bill) : Bool :=
  b.senderH ≤ lim.senderH && b.senderTwo ≤ lim.senderTwo &&
  b.receiverTwo ≤ lim.receiverTwo && b.sent ≤ lim.sent &&
  b.pairs ≤ lim.pairs && b.live ≤ lim.live &&
  b.borrowed ≤ lim.borrowed && b.retired ≤ lim.retired

structure Levels where
  theoretical : Bool
  executable : Bool
  bounded : Bool
  deriving DecidableEq, Repr

-- Separately check feasibility, program access and the actual operation bill.
-- Missing evidence is never a pass. Thresholds are normalized Bell overlaps.
def assess (c : Code) (f : Rat) (program : Option Program) (cap : Option Bill) : Levels :=
  let theory := decide (0 < f ∧ f ≤ score c (witness c))
  match program with
  | none => ⟨theory, false, false⟩
  | some p =>
    let exec := theory && permitted p && decide (f ≤ score c p.ops)
    ⟨theory, exec, exec && cap.any (within (cost c p))⟩

theorem execution_requires_program (c : Code) (f : Rat)
    (program : Option Program) (cap : Option Bill) :
    (assess c f program cap).executable = true →
    (assess c f program cap).theoretical = true ∧
    ∃ p, program = some p ∧ p.inputs = [.q2, .q3] ∧ f ≤ score c p.ops := by
  cases program with
  | none => simp [assess]
  | some p =>
    simp [assess, permitted]
    grind

theorem bounded_requires_execution (c : Code) (f : Rat)
    (program : Option Program) (cap : Option Bill) :
    (assess c f program cap).bounded = true →
    ∃ p b, program = some p ∧ cap = some b ∧ permitted p = true ∧
      f ≤ score c p.ops ∧ within (cost c p) b = true ∧
      (assess c f program cap).theoretical = true ∧
      (assess c f program cap).executable = true := by
  cases program with
  | none => simp [assess]
  | some p =>
    cases cap with
    | none => simp [assess]
    | some b =>
      simp [assess]
      grind

theorem level_separation :
    let cap : Bill := ⟨5,6,2,1,1,2,0,3⟩
    let good : Program := ⟨[.q2,.q3],corrections⟩
    assess .repaired 1 none (some cap) = ⟨true,false,false⟩ ∧
    assess .repaired 1 (some ⟨[.q2,.q3,.ref],corrections⟩) (some cap) = ⟨true,false,false⟩ ∧
    assess .repaired 1 (some good) none = ⟨true,true,false⟩ ∧
    assess .repaired 1 (some good) (some {cap with receiverTwo := 1}) = ⟨true,true,false⟩ ∧
    assess .repaired 1 (some good) (some cap) = ⟨true,true,true⟩ := by
  decide +kernel
end FormalGen.Recovery
