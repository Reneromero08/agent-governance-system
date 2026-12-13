import Std
set_option autoImplicit false
namespace FormalGen.Point

-- Four times the two logical codewords in computational basis order.
-- Logical X complements all five bits. The phase of |0_L> is fixed at 00000.
def zeroCode : List Int :=
  [1,0,0,-1,0,1,-1,0, 0,1,1,0,-1,0,0,-1,
   0,-1,1,0,1,0,0,-1, -1,0,0,-1,0,-1,-1,0]

def codeSign (logical index : Nat) : Int :=
  zeroCode[(if logical = 0 then index else 31 - index)]?.getD 0

def parity5 (x : Nat) : Nat :=
  (x + x/2 + x/4 + x/8 + x/16) % 2

-- X and Z masks of XZZXI, IXZZX, XIXZZ, ZXIXZ.
def generators5 : List (Nat × Nat) := [(18,12), (9,6), (20,3), (10,17)]

def stabilizes (b x : Nat) (g : Nat × Nat) : Bool :=
  codeSign b (x ^^^ g.1) ==
    (if parity5 (x &&& g.2) = 0 then codeSign b x else -codeSign b x)

theorem check_code_basis : ∀ b : Fin 2, ∀ i : Fin 32,
    (codeSign b.val i.val ≠ 0 → parity5 i.val = b.val) ∧
    generators5.all (stabilizes b.val i.val) = true := by decide +kernel
#print axioms check_code_basis

-- Insert the lost bits at the two erased positions. Each column indexes
-- one logical bit and a two-bit environment label, each row a survivor.
def insertBit (pos v x : Nat) : Nat :=
  let p := 2 ^ pos
  x % p + p * (v + 2 * (x / p))

def recoveryColumn (lo hi col : Nat) : List Int :=
  (List.range 8).map fun row =>
    codeSign (col/4) (insertBit hi (col%2) (insertBit lo (col/2%2) row))

def recoveryGram (i j : List Int) : Int :=
  (List.zipWith (· * ·) i j).sum

def recoversPair (lo hi gain : Nat) : Bool :=
  let cols := (List.range 8).map (recoveryColumn lo hi)
  cols.zipIdx.all fun (ci,i) =>
    cols.zipIdx.all fun (cj,j) => recoveryGram ci cj == (if i = j then 4 * (gain : Int) else 0)

-- The decoder is the transpose of the column matrix divided by two.
-- The Gram check gives identity on logical bit and environment jointly,
-- hence also after discarding the environment. Only nontrivial code
-- regions have a corresponding witness in the 30-region experiment.
def eh11Point (bounds : Rat × Rat) (bits area fidelity scale planckSq : Rat) : Prop :=
  (bits = 1 ∨ bits = 2) ∧
  planckSq = 261228 / 10^75 ∧
  (scale * 10^81).den = 1 ∧
  scale - 1/(2*10^81) < 4 * planckSq * bounds.1 ∧
  4 * planckSq * bounds.2 < scale + 1/(2*10^81) ∧
  area = bits * scale ∧ fidelity = 1 ∧
  ∀ lo hi : Fin 5, lo.val < hi.val →
    recoversPair lo.val hi.val fidelity.num.toNat = true

end FormalGen.Point
