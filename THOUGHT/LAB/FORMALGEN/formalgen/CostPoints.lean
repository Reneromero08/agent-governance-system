import Std
set_option autoImplicit false
namespace FormalGen.Point

-- For 1 ≤ m ≤ 2 let z = (m-1)/(m+1). The logarithm series starts
-- at p = 2z, d = 1, with ratio r = z² between successive numerators.
def oddSum (r d p : Rat) : Nat → Rat
  | 0 => 0
  | n+1 => p/d + oddSum r (d+2) (p*r) n

def oddBounds (r d p : Rat) : Nat → Rat × Rat
  | 0 => (0, 2*p)
  | n+1 =>
    let tail := oddBounds r (d+2) (p*r) n
    (p/d + tail.1, p/d + tail.2)

private theorem tailBound (r d p : Rat) (n : Nat) (hr : 0 ≤ r) (half : r ≤ 1/2)
    (hd : 1 ≤ d) (hp : 0 ≤ p) :
    0 ≤ oddSum r d p n ∧ oddSum r d p n ≤ 2*p := by
  induction n generalizing d p with
  | zero => simp only [oddSum]; grind (ematch := 0)
  | succ n ih =>
    have pos : 0 < d := by grind (ematch := 0)
    have nz : d ≠ 0 := by grind (ematch := 0)
    have lo : 0 ≤ p/d := by
      apply Rat.le_of_mul_le_mul_right _ pos
      rw [Rat.zero_mul, Rat.div_mul_cancel nz]
      exact hp
    have hi : p/d ≤ p := by
      apply Rat.le_of_mul_le_mul_right _ pos
      rw [Rat.div_mul_cancel nz]
      simpa using Rat.mul_le_mul_of_nonneg_left hd hp
    have h := ih (d+2) (p*r) (by grind (ematch := 0)) (Rat.mul_nonneg hp hr)
    have small := Rat.mul_le_mul_of_nonneg_left half hp
    simp only [oddSum]
    grind (ematch := 0)

-- The bracket encloses every longer partial sum, regardless of how
-- many additional terms are taken.
theorem check_log_tail : ∀ (r d p : Rat) (n k : Nat), 0 ≤ r → r ≤ 1/2 → 1 ≤ d → 0 ≤ p →
    (oddBounds r d p n).1 ≤ oddSum r d p (n+k) ∧
    oddSum r d p (n+k) ≤ (oddBounds r d p n).2 := by
  intro r d p n k hr half hd hp
  induction n generalizing d p with
  | zero => simpa [oddBounds] using tailBound r d p k hr half hd hp
  | succ n ih =>
    have h := ih (d+2) (p*r) (by grind (ematch := 0)) (Rat.mul_nonneg hp hr)
    simp only [oddBounds, Nat.succ_add, oddSum]
    exact ⟨Rat.add_le_add_left.mpr h.1, Rat.add_le_add_left.mpr h.2⟩
#print axioms check_log_tail

-- At x in [1,2], log x is the odd series for 2 atanh ((x-1)/(x+1)).
-- The interval uses the first 16 terms and the tail above.
def lnBounds (x : Rat) : Rat × Rat :=
  let z := (x-1)/(x+1)
  oddBounds (z*z) 1 (2*z) 16

-- The SI constant is exact. Choose the least eight-significant-digit
-- decimal no lower than the heat floor. Zero erasures incur zero cost.
def eh05Point (bits temp heat free places : Rat) : Prop :=
  0 ≤ bits ∧ 0 < temp ∧ free = heat ∧
  if bits = 0 then heat = 0 ∧ places = 0 else
    let factor := (1380649 / 10^29 : Rat) * temp * bits
    let bounds := lnBounds 2
    let unit := (1 : Rat) / 10 ^ places.num.toNat
    places.den = 1 ∧ 0 < places ∧ 0 < unit ∧ (heat / unit).den = 1 ∧
    10000000 * unit ≤ heat ∧ heat ≤ 100000000 * unit ∧
    heat - unit < factor * bounds.1 ∧ factor * bounds.2 ≤ heat

-- Count the (reference, memory) pairs after controlled XOR, in quarters.
-- The ready memory copies the reference. The saturated one is independent.
def memoryTable (ready : Bool) : List Nat :=
  let seeds := [(false,false), (false,true), (true,false), (true,true)]
  let pairs := seeds.map fun (s,m) => (s, (if ready then false else m) ^^ s)
  seeds.map fun key => pairs.count key

-- For a uniform marginal the joint information contribution of a cell
-- holding two quarters is 1/2 bit. A single quarter contributes zero.
def memoryBits (table : List Nat) : Rat :=
  ((table.filter (· == 2)).length : Rat) / 2

def eh15Point (query fidelity volume runs ready ratio exponent energyRatio : Rat) : Prop :=
  0 < query ∧ 0 < fidelity ∧ fidelity ≤ 1 ∧ 0 < runs ∧
  memoryTable true = [2,0,0,2] ∧ memoryTable false = [1,1,1,1] ∧
  ready = memoryBits (memoryTable true) ∧ ready = 1 ∧ memoryBits (memoryTable false) = 0 ∧
  runs * query * energyRatio = runs * volume ∧
  exponent.den = 1 ∧ 1 ≤ exponent ∧ exponent ≤ 39 ∧
  let m := volume / 2 ^ exponent.num.toNat
  let l := lnBounds m
  let two := lnBounds 2
  -- S12/S8 and Pcrit are both sqrt(volume / log2(volume)).
  -- Both ends of the logarithm interval must give the same value to two decimal places.
  1 ≤ m ∧ m < 2 ∧ 0 < two.1 ∧ 0 ≤ l.1 ∧
  (100*ratio).den = 1 ∧ 1/200 < ratio ∧
  (ratio - 1/200)^2 * (exponent + l.2/two.1) < volume ∧
  volume < (ratio + 1/200)^2 * (exponent + l.1/two.2)

end FormalGen.Point
