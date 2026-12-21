/-
FRAME: readout
OFF-FRAME: exact recovery of joint populations from anonymous counters
CARRIER: catalytic_tape
REPRO: python3 -B chime_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating higher order measurements from shared constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software observations, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Chime

structure Gate where
  a : Bool
  b : Bool
  c : Bool
  d : Bool
deriving DecidableEq

def call (g : Gate) (x y : Bool) :=
  if x then (if y then g.d else g.c) else (if y then g.b else g.a)

def both (g : Gate) : Prop :=
  (g.a ≠ g.b ∨ g.c ≠ g.d) ∧ (g.a ≠ g.c ∨ g.b ≠ g.d)
instance (g : Gate) : Decidable (both g) := by unfold both; infer_instance

def special (g : Gate) : Prop :=
  g = ⟨false,false,false,true⟩ ∨ g = ⟨false,true,true,true⟩
instance (g : Gate) : Decidable (special g) := by unfold special; infer_instance

-- On a nonconstant column distinguish zero, interior and full.
def profile (g : Gate) :=
  let d := fun x => call g x x
  let s := fun (t : Bool → Bool) => (t false).toNat + (t true).toNat
  (s d, s (fun x => call g x (d x)), s (fun x => call g (d x) x))

theorem profileLimit (a b c d e f h i : Bool) :
    let p : Gate := ⟨a,b,c,d⟩
    let q : Gate := ⟨e,f,h,i⟩
    both p → profile p = profile q → p ≠ q →
      special p ∧ (special q ∨ ¬ both q) := by
-- BEGIN_PROOF:profileLimit
  dsimp only
  revert e f h i
  cases a <;> cases b <;> cases c <;> cases d <;> decide
-- END_PROOF:profileLimit

def delta (g : Gate) : Int :=
  (g.d.toNat : Int) - g.c.toNat - g.b.toNat + g.a.toNat

theorem interaction (a b c d : Bool) :
    both ⟨a,b,c,d⟩ ↔ delta ⟨a,b,c,d⟩ ≠ 0 := by
-- BEGIN_PROOF:interaction
  revert a b c d
  decide
-- END_PROOF:interaction

-- The child count difference vector is an affine copy of the parent.
theorem column (g : Gate) (x : Bool) :
    (call g x true).toNat + (g.a.toNat : Int) =
    (call g x false).toNat + (g.b.toNat : Int) + (if x then delta g else 0) := by
-- BEGIN_PROOF:column
  cases x <;> simp [call,delta] <;> omega
-- END_PROOF:column

-- A pair of sets with intersection or union equal to both marginals
-- has no discordant rows.
theorem aligned (leftOnly rightOnly shared t : Nat)
    (observe : t = shared ∨ t = leftOnly + rightOnly + shared)
    (left : t = leftOnly + shared) (right : t = rightOnly + shared) :
    leftOnly + rightOnly = 0 := by
-- BEGIN_PROOF:aligned
  omega
-- END_PROOF:aligned

theorem opposite (leftOnly rightOnly shared a b c : Nat)
    (same : shared = a + b + c)
    (left : leftOnly + shared = a + c)
    (right : rightOnly + shared = b + c) :
    leftOnly + rightOnly = 0 := by
-- BEGIN_PROOF:opposite
  omega
-- END_PROOF:opposite

end Chime
#print axioms Chime.profileLimit
#print axioms Chime.interaction
#print axioms Chime.column
#print axioms Chime.aligned
#print axioms Chime.opposite
