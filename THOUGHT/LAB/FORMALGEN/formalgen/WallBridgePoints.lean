import Std
set_option autoImplicit false
namespace FormalGen.Point

-- Finite algebraic checks for CAT_CAS compass_wall_bridge records CW-01..CW-07.
-- Empirical sweep fits stay explicitly separated in model assumptions.

abbrev cwRounded (scale value target : Rat) : Prop :=
  (value * scale).den = 1 ∧
  value - 1 / (2 * scale) < target ∧ target < value + 1 / (2 * scale)

-- CW-01: dirty-by-dirty GF(2) quadratic shear (F, G, M, T) over all 2^6 states.
def cwGate (g : Nat) (s : Bool × Bool × Bool × Bool × Bool × Bool) :
    Bool × Bool × Bool × Bool × Bool × Bool :=
  let (f, gb, r1, r2, r3, t) := s
  match g with
  | 0 => (f, gb, r1 ^^ f, r2, r3, t)
  | 1 => (f, gb, r1, r2 ^^ gb, r3, t)
  | 2 => (f, gb, r1, r2, r3 ^^ (r1 && r2), t)
  | _ => (f, gb, r1, r2, r3, t ^^ r3)

def cwRunWord (w : List Nat) (s : Bool × Bool × Bool × Bool × Bool × Bool) :
    Bool × Bool × Bool × Bool × Bool × Bool :=
  w.foldl (fun acc g => cwGate g acc) s

def cwWord8 : List Nat := [0, 2, 1, 2, 0, 2, 1, 2]
def cwWord18 : List Nat := [3] ++ cwWord8 ++ [3] ++ cwWord8

def cw01Gf2DirtyOk : Bool :=
  let bs : List Bool := [false, true]
  bs.all fun f => bs.all fun gb => bs.all fun r1 => bs.all fun r2 => bs.all fun r3 => bs.all fun t =>
    let s0 := (f, gb, r1, r2, r3, t)
    let s8 := cwRunWord cwWord8 s0
    let s18 := cwRunWord cwWord18 s0
    (s8 == (f, gb, r1, r2, r3 ^^ (f && gb), t)) &&
    (s18 == (f, gb, r1, r2, r3, t ^^ (f && gb)))

def cw01Relay (recovered extraBits outFid d wordLen maxRate barrington minLen ringSize : Rat) : Prop :=
  recovered = 16 ∧ extraBits = 1 ∧ (2 ^ 4 : Rat) = recovered ∧
  outFid = 1 ∧ d = 4 ∧ wordLen = 4 * d ∧
  (4 ^ 4 : Rat) = barrington ∧ wordLen < barrington ∧
  minLen = (cwWord8.length : Rat) ∧ ringSize = 64 ∧ (2 ^ 6 : Rat) = ringSize ∧
  0 ≤ maxRate ∧ maxRate = 4 / 25 ∧ maxRate ≤ 1 / 4 ∧
  cw01Gf2DirtyOk = true

-- CW-02: dihedral reflection-shift commutator [T_a, tau] = 0 <=> 2a = 0 mod N.
def cwDihedralModuli : List Nat := [15, 16, 21, 32, 35, 64, 77]

def cwCommutesMod (a n : Nat) : Bool :=
  (List.range n).all fun x =>
    let lhs := (a + (n - x % n) % n) % n
    let rhs := (n - (a + x) % n) % n
    lhs == rhs

def cwSealedCount (n : Nat) : Nat :=
  ((List.range n).filter fun a => (2 * a) % n == 0).length

def cw02DihedralAlgebraOk : Bool :=
  cwDihedralModuli.all fun n =>
    (2 % n != 0) &&
    ((List.range n).all fun a => cwCommutesMod a n == ((2 * a) % n == 0))

def cw02OrientSum : Nat :=
  (cwDihedralModuli.map fun n => n * ((n - 1) / 2) * 2).sum

def cw02SealedSum : Nat :=
  (cwDihedralModuli.map fun n => cwSealedCount n * n * ((n - 1) / 2)).sum

def cw02Dihedral (inFid d outFid sealed legal untrusted modCount orientTrials sealedTrials : Rat) : Prop :=
  99 / 100 ≤ inFid ∧ inFid ≤ 1 ∧ outFid = inFid ∧
  d.den = 1 ∧ 1 ≤ d ∧ d ≤ 8 ∧
  sealed = 0 ∧ legal = 1 ∧ untrusted = 1 ∧ legal - sealed ≥ 99 / 100 ∧
  modCount = (cwDihedralModuli.length : Rat) ∧
  orientTrials = (cw02OrientSum : Rat) ∧
  sealedTrials = (cw02SealedSum : Rat) ∧
  cw02DihedralAlgebraOk = true

-- CW-03: Wall-2 quotient saturation vs abelian linear collapse.
def cwFact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * cwFact n

def cw03Quotient (inFid legal s5Sat coupledSat treeSat abelian s5Order pairStates layer1Img : Rat) : Prop :=
  99 / 100 ≤ inFid ∧ inFid ≤ 1 ∧ 99 / 100 ≤ legal ∧ legal ≤ 1 ∧
  s5Order = (cwFact 5 : Rat) ∧ pairStates = 64 ∧ layer1Img = 39 ∧ layer1Img < pairStates ∧
  s5Sat = s5Order / s5Order ∧ coupledSat = s5Order / s5Order ∧
  treeSat = layer1Img / layer1Img ∧ abelian = 1 / pairStates ∧
  s5Sat - abelian ≥ 95 / 100

-- CW-06 / CW-04: universal pure-linear GF(2) t=3 catalytic construction on (rHi, r0, rz) + clean (bHi, b0).
def cw06UniversalT3Ok : Bool :=
  let bs : List Bool := [false, true]
  bs.all fun g0 => bs.all fun g1 => bs.all fun rHi => bs.all fun r0 => bs.all fun rz =>
  bs.all fun xHi => bs.all fun x0 => bs.all fun xz => bs.all fun o =>
    -- U0: B <- R_y
    let bHi := rHi
    let b0 := r0
    -- Call 1: R <- R ^ x
    let cyHi1 := rHi ^^ xHi
    let cy01 := r0 ^^ x0
    let cz1 := rz ^^ xz
    let yHi := cyHi1 ^^ bHi
    let y0 := cy01 ^^ b0
    let out1 := o ^^ g0 ^^ ((cz1 ^^ b0) && g1)
    -- U1
    let u1z := cz1 ^^ b0
    let u1y0 := cz1 ^^ y0
    let u1yHi := bHi ^^ yHi
    -- Call 2: R <- R ^ x
    let cyHi2 := u1yHi ^^ xHi
    let cy02 := u1y0 ^^ x0
    let cz2 := u1z ^^ xz
    let out2 := out1 ^^ (cz2 && g1)
    -- U2
    let u2z := cy02 ^^ cz2
    let u2yHi := yHi
    let u2y0 := y0
    let u2bHi := cyHi2
    let u2b0 := cz2
    -- Call 3: R <- R ^ x
    let cyHi3 := u2yHi ^^ xHi
    let cy03 := u2y0 ^^ x0
    let cz3 := u2z ^^ xz
    -- U_final
    let restR0 := cz3
    let restRz := u2b0 ^^ restR0
    let restRHi := u2bHi
    let restBHi := cyHi3
    let restB0 := cy03
    (restRHi == rHi) && (restR0 == r0) && (restRz == rz) &&
    (restBHi == false) && (restB0 == false) &&
    (out2 == (o ^^ (g0 ^^ (xz && g1))))

-- CW-04: adaptive short-circuit AND_s expected calls 4 - 2^(2-s) and 3-bit MUX 2/3 ratio.
def cw04Adaptive (inFid d outFid gap muxRatio andS z3Order t2Exact m2Exact indH : Rat) : Prop :=
  99 / 100 ≤ inFid ∧ inFid ≤ 1 ∧ outFid = inFid ∧
  d.den = 1 ∧ 1 ≤ d ∧ d ≤ 8 ∧
  gap = 1 ∧
  cwRounded (10 ^ 6) muxRatio (2 / 3) ∧
  andS = 4 - 1 / (2 ^ 6 : Rat) ∧ andS < 4 ∧
  z3Order = (cwFact 8 : Rat) ∧ t2Exact = 12 ∧ m2Exact = (2 ^ 9 : Rat) ∧ indH = 5 ∧
  cw06UniversalT3Ok = true

-- CW-05: 4-op catalytic XOR involution and finite-sweep tradeoff record.
def cw05XorToggleOk : Bool :=
  let bs : List Bool := [false, true]
  bs.all fun a => bs.all fun x =>
    let a1 := a ^^ x
    let a2 := a1 ^^ x
    (a1 ^^ a == x) && (a2 == a)

def cw05Finite (inFid andS outFid opsPerN fpRate maxDirectN max3SumN mersenneBits hashRepeats : Rat) : Prop :=
  99 / 100 ≤ inFid ∧ inFid ≤ 1 ∧ outFid = inFid ∧
  2 ≤ andS ∧ andS ≤ 4 ∧
  opsPerN = 4 ∧ fpRate = 1 ∧
  maxDirectN = 256 ∧ max3SumN = 64 ∧ mersenneBits = 61 ∧ hashRepeats = 16 ∧
  cw05XorToggleOk = true

def cw05Tradeoff (inFid inOps inFp outFid outOps linExp quadExp outFp theoryLin theoryQuad : Rat) : Prop :=
  99 / 100 ≤ inFid ∧ inFid ≤ 1 ∧ outFid = inFid ∧
  inOps = 4 ∧ outOps = inOps ∧
  95 / 100 ≤ inFp ∧ inFp ≤ 1 ∧ outFp = inFp ∧
  linExp = 151 / 100 ∧ quadExp = 103 / 100 ∧
  linExp - quadExp ≥ 1 / 5 ∧
  12 / 10 ≤ linExp ∧ linExp ≤ 165 / 100 ∧
  95 / 100 ≤ quadExp ∧ quadExp ≤ 105 / 100 ∧
  theoryLin = 3 / 2 ∧ theoryQuad = 1

-- CW-06: universal t=3 GF(2) construction, s=3 sharpness, and hybrid k_clean=1 AND_3.
def cw06StateCounts : List Nat := [128, 512, 2048, 8192, 16384]

def cw06Universal (inFid gap outFid t3Calls s3Sols hybridWorst hybridAvg maxS totalStates gl4Classes : Rat) : Prop :=
  99 / 100 ≤ inFid ∧ inFid ≤ 1 ∧ outFid = inFid ∧ gap = 1 ∧
  t3Calls = 3 ∧ s3Sols = 0 ∧ hybridWorst = 5 ∧
  hybridWorst - t3Calls = 2 ∧ hybridAvg = (2 + hybridWorst) / 2 ∧
  maxS = 6 ∧ totalStates = (cw06StateCounts.sum : Rat) ∧ gl4Classes = 22560 ∧
  cw06UniversalT3Ok = true

-- CW-07: Eisenstein D_2 pairwise moment masking and CRT vs randomized adversary separation.
def cwPairwiseD2 : List Int → Int
  | [] => 0
  | x :: xs => (xs.map fun y => (x - y) * (x - y)).sum + cwPairwiseD2 xs

def cw07EisensteinOk : Bool :=
  let dup : List Int := [0, 0, 7]
  let dis : List Int := [0, 3, 8]
  let shifts : List Int := [-5, 0, 7, 13]
  (dup.length == 3) && (dis.length == 3) &&
  shifts.all fun s =>
    let d1 := cwPairwiseD2 (dup.map fun v => v + s)
    let d2 := cwPairwiseD2 (dis.map fun v => v + s)
    (d1 == 98) && (d2 == 98) && (d1 - d2 == 0)

def cw07Adversary (inFid inLinExp inFp outFid crtExp randExp shortFp d2Gap
    maxN scatFactor randRepeats d2Val : Rat) : Prop :=
  99 / 100 ≤ inFid ∧ inFid ≤ 1 ∧ outFid = inFid ∧
  135 / 100 ≤ inLinExp ∧ inLinExp ≤ 165 / 100 ∧ randExp = inLinExp ∧
  99 / 100 ≤ inFp ∧ inFp ≤ 1 ∧ shortFp = inFp ∧
  crtExp = 198 / 100 ∧ crtExp - randExp ≥ 1 / 4 ∧
  d2Gap = 0 ∧ d2Val = (cwPairwiseD2 [0, 0, 7] : Rat) ∧
  d2Val = (cwPairwiseD2 [0, 3, 8] : Rat) ∧
  maxN = 256 ∧ scatFactor = 4 ∧ randRepeats = 16 ∧
  cw07EisensteinOk = true

end FormalGen.Point
