/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

proof.py loads this after Inventory.lean. The six explicit address
assignments suffice for the lower bounds on the entire transcript.
-/

namespace Sixteen
open Inventory Action Wiring
set_option autoImplicit false

abbrev Name := Fin 16
abbrev Example := Fin 6

-- Each hexadecimal digit is the address of one named family, from
-- least significant (family zero) to most significant (family 15).
def packed (w : Example) : Nat := match w.val with
  | 0 => 0x139cfb50746ad2e8
  | 1 => 0x9eb8d5723fa16c40
  | 2 => 0xc46fba0715e2893d
  | 3 => 0x0875c1a6d4e92bf3
  | 4 => 0x2759368ba1cf0de4
  | _ => 0x7e9386c5da41f20b

def atName (w : Example) (i : Name) : Nat := (packed w >>> (4*i.val)) &&& 15

def read (a : Name → Nat) (i : Name) (x : Bool) (p : Name) : Nat :=
  if i = p then x.toNat else
  let z := a i ^^^ a p
  if z < 2 then 2 else if z < 4 then 3 else if z < 8 then 4 else 5

def testBit (a : Name → Nat) (q i : Name) :=
  let k := read a i false q
  k == 2 || k == 4

def Matches (a : Name → Nat) :=
  (∀ i, a i < 16) ∧ (∀ i j, a i = a j → i = j) ∧
  testBit a 3 0 = true ∧ testBit a 3 1 = false ∧
  testBit a 4 1 = true ∧ testBit a 4 2 = false ∧
  testBit a 5 2 = true ∧ testBit a 5 0 = false

set_option maxHeartbeats 3000000 in
theorem admissible : ∀ w, Matches (atName w) := by
  unfold Matches
  decide +kernel

def small : Sensor Example Name := fun w => read (atName w)
def full : Sensor {a // Matches a} Name := fun w => read w.val

def A : List Name := [0,1,2]
def B : List Name := [3,4,5]
def R : List Name := [6,7,8,9,10,11,12,13,14,15]

theorem priv : Private small := by
  intro w i p ne
  simp [small, read, ne]

set_option maxHeartbeats 12000000 in
theorem geometry : Block small A B R := by
  constructor
  · decide +kernel
  · decide +kernel
  · unfold Conflict
    decide +kernel
  · unfold Conflict
    decide +kernel
  · unfold Conflict
    decide +kernel

set_option maxHeartbeats 12000000 in
theorem left : Triangle small A := by
  constructor
  · intro p
    refine ⟨(if p = 0 ∨ p = 5 then 1 else if p = 3 then 2 else 0), ?_⟩
    revert p
    dsimp only
    decide +kernel
  · exact ⟨0, by decide, 1, by decide, by decide⟩

set_option maxHeartbeats 12000000 in
theorem right : Triangle small B := by
  constructor
  · intro p
    refine ⟨(if p = 0 ∨ p = 3 then 4 else if p = 1 then 5 else 3), ?_⟩
    revert p
    dsimp only
    decide +kernel
  · exact ⟨3, by decide, 4, by decide, by decide⟩

def member (w : Example) : {a // Matches a} := ⟨atName w, admissible w⟩

variable {t : Plan Name} {c : Stock Name} {f : Nat}

theorem changing (bank : Fits t c) (good : Robust full t f) :
    32*f+29 ≤ billOf c (A++B++R) := by
  have restricted : Robust small t f :=
    fun a i x noise h => good (fun n p => member (a n p)) i x noise h
  exact changingBill 0 priv bank restricted geometry

theorem identical (bank : Fits t c) (ok : Fixed full t (fun _ _ _ => f+1))
    (same : Equal full t f) : 32*f+30 ≤ billOf c (A++B++R) := by
  have restricted : Fixed small t (fun _ _ _ => f+1) :=
    fun w i x noise h => ok (member w) i x noise h
  have uniform : Equal small t f :=
    fun i x noise h w z => same i x noise h (member w) (member z)
  exact hiddenBill 0 priv bank restricted uniform geometry left right
#print axioms admissible
#print axioms priv
#print axioms geometry
#print axioms left
#print axioms right
#print axioms changing
#print axioms identical
end Sixteen
