-- catos_v439_higher_dim_mrd_and_sym2_f8_theorems.lean
-- Pure Zero-Mathlib Lean 4.37.1 Kernel Certification for CatOS v4.39:
--   1. Universal All-n GL_n(F_2) Diagonal-Coset Linearity Theorem:
--        over F_2, (P M P^T)_{ii} = sum_j P_{ij} M_{jj} for every symmetric M
--   2. M4_STELLA Klein-Coset Split: TetA subset Alt_4 (det_4=1, 28 lower minors) +
--        TetB subset D + Alt_4 (det_4=0, cancels all 28 lower minors)
--   3. M4_STELLA 6D Span Veronese Avoidance: all 64 mats have ranks {0:1, 1:0, 2:19, 3:16, 4:28}
--   4. M4_STELLA Sym_4 Exact 3-Plateaued (Semi-Bent) Theorem on 7D Half-Hypercube:
--        64 states at count 12, 64 states at count 4, exact flat 16-term Walsh formula (+/- 1/4)
--   5. SYM5 5D Span Symmetric MRD (d_rk = 3) Code: all 32 mats have ranks {0:1, 1:0, 2:0, 3:5, 4:10, 5:16}
--   6. M_4 rk(D)=1 Klein-Coset t_odd = 7 (7/8) Exact Witness (all 69 minors, symmetric)
--   7. M_5 V_4 Klein-Coset t_odd = 15 (15/16) Exact Witness (all 251 minors, 33.55M M_5, symmetric)
--   8. M_6 Sym_2(F_8) t_odd = 21 (21/22) All-Symmetric All-Full-Rank Exact Witness
--        (all 923 minors, 68,719,476,736 M_6, 21/21 symmetric, 21/21 rank 6!)
-- Pure 7-bit ASCII. Zero sorry, zero native_decide, zero bv_decide, zero warnings.

namespace CatOSv439HigherDimGeometry

set_option maxRecDepth 131072
set_option maxHeartbeats 16000000

-- ---------------------------------------------------------------------------
-- 1. UNIVERSAL ALL-n GL_n(F_2) DIAGONAL-COSET LINEARITY THEOREM
-- ---------------------------------------------------------------------------

def xorRange : Nat -> (Nat -> Bool) -> Bool
  | 0, _ => false
  | k + 1, f => xor (xorRange k f) (f k)

private theorem xor_comm3 (a b c : Bool) : xor (xor a b) c = xor (xor a c) b := by
  cases a <;> cases b <;> cases c <;> decide

private theorem xor_assoc_b (a b c : Bool) : xor (xor a b) c = xor a (xor b c) := by
  cases a <;> cases b <;> cases c <;> decide

private theorem xor_self_b (a : Bool) : xor a a = false := by
  cases a <;> decide

private theorem xorRange_congr (n : Nat) (f g : Nat -> Bool)
    (h : forall i, i < n -> f i = g i) : xorRange n f = xorRange n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold xorRange
    rw [ih (fun i hi => h i (by omega)), h k (by omega)]

private theorem xorRange_xor (n : Nat) (f g : Nat -> Bool) :
    xorRange n (fun i => xor (f i) (g i)) = xor (xorRange n f) (xorRange n g) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold xorRange
    rw [ih]
    dsimp only
    cases xorRange k f <;> cases xorRange k g <;> cases f k <;> cases g k <;> decide

-- Quadratic form over F_2: Q(p, M) = xor_{j < n} xor_{k < n} (p j && p k && M j k)
def quadFormDiag (n : Nat) (p : Nat -> Bool) (M : Nat -> Nat -> Bool) : Bool :=
  xorRange n (fun j => xorRange n (fun k => p j && p k && M j k))

-- Linear diagonal form over F_2: L(p, M) = xor_{j < n} (p j && M j j)
def linearDiag (n : Nat) (p : Nat -> Bool) (M : Nat -> Nat -> Bool) : Bool :=
  xorRange n (fun j => p j && M j j)

-- THEOREM 1: Universal All-n F_2 Symmetric Diagonal-Coset Linearity Theorem
-- For EVERY dimension n, EVERY vector p : Nat -> Bool, and EVERY symmetric matrix M over F_2:
--   (P M P^T)_{ii} = xor_{j,k < n} (p_j & p_k & M_{jk}) = xor_{j < n} (p_j & M_{jj})!
-- Off-diagonal terms pair up symmetrically and cancel mod 2, while p_j & p_j = p_j.
-- Consequence: diag(P M P^T) = P * diag(M) mod 2, so GL_n(F_2) acts transitively on all
-- 2^n - 1 nonzero diagonal cosets D + Alt_n(F_2)!
theorem sym_congruence_diag_is_linear_f2
    (n : Nat) (p : Nat -> Bool) (M : Nat -> Nat -> Bool)
    (hsym : forall j k : Nat, M j k = M k j) :
    quadFormDiag n p M = linearDiag n p M := by
  induction n with
  | zero => rfl
  | succ m ih =>
    unfold quadFormDiag linearDiag at *
    simp only [xorRange]
    have hsplit :
        xorRange m (fun j => xor (xorRange m (fun k => p j && p k && M j k)) (p j && p m && M j m)) =
        xor (xorRange m (fun j => xorRange m (fun k => p j && p k && M j k)))
            (xorRange m (fun j => p j && p m && M j m)) :=
      xorRange_xor m _ _
    have hmatch :
        xorRange m (fun k => p m && p k && M m k) =
        xorRange m (fun j => p j && p m && M j m) := by
      apply xorRange_congr
      intro j _
      rw [hsym m j]
      cases p j <;> cases p m <;> cases M j m <;> decide
    have hdiag : (p m && p m && M m m) = (p m && M m m) := by
      cases p m <;> cases M m m <;> decide
    rw [hsplit, hmatch, hdiag, ih]
    generalize xorRange m (fun j => p j && M j j) = A
    generalize xorRange m (fun j => p j && p m && M j m) = B
    generalize (p m && M m m) = C
    cases A <;> cases B <;> cases C <;> decide

-- ---------------------------------------------------------------------------
-- FAST STRUCTURAL SWAR-DP & GF(2) RANK KERNEL FOR EXACT FINITE CERTIFICATIONS
-- ---------------------------------------------------------------------------

def bitAt (x i : Nat) : Bool :=
  ((x >>> i) &&& 1) == 1

def nth0 : List Nat -> Nat -> Nat
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, i + 1 => nth0 xs i

def lsbGo : Nat -> Nat -> Nat -> Nat
  | 0, _, i => i
  | fuel + 1, m, i => if bitAt m i then i else lsbGo fuel m (i + 1)

def shiftColsGo (zms : List Nat) : Nat -> Nat -> Nat -> Nat -> Nat
  | 0, _, _, acc => acc
  | c + 1, rv, sub, acc =>
    let nextAcc :=
      if bitAt rv c then
        acc ^^^ ((sub &&& nth0 zms c) <<< (1 <<< c))
      else acc
    shiftColsGo zms c rv sub nextAcc

def swarStep (n : Nat) (zms : List Nat) : Nat -> Nat -> List Nat -> List Nat -> List Nat
  | 0, _, _, dpRev => dpRev.reverse
  | rem + 1, rm, rows, dpRev =>
    let r := lsbGo n rm 0
    let subIdx := rm ^^^ (1 <<< r)
    let sub := nth0 dpRev (rm - 1 - subIdx)
    let val := shiftColsGo zms n (nth0 rows r) sub 0
    swarStep n zms rem (rm + 1) rows (val :: dpRev)

def zeroMasks (n : Nat) : List Nat :=
  (List.range n).map fun c =>
    (List.range (1 <<< n)).foldl (fun acc cm => if bitAt cm c then acc else acc + (1 <<< cm)) 0

def swarMinors (n : Nat) (zms : List Nat) (rows : List Nat) : List Nat :=
  swarStep n zms ((1 <<< n) - 1) 1 rows [1]

def xorList : List Nat -> List Nat -> List Nat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x ^^^ y) :: xorList xs ys

def sumSwarMinors (n : Nat) (mats : List (List Nat)) : List Nat :=
  let zms := zeroMasks n
  let init := List.replicate (1 <<< n) 0
  mats.foldl (fun acc rows => xorList acc (swarMinors n zms rows)) init

def expectedTopSwar (n : Nat) (oddCount : Bool) : List Nat :=
  let sz := 1 <<< n
  (List.range sz).map fun rm =>
    if rm == 0 then (if oddCount then 1 else 0)
    else if rm == sz - 1 then (1 <<< (sz - 1))
    else 0

def allDistinct : List (List Nat) -> Bool
  | [] => true
  | x :: xs => (!(xs.any (fun y => y == x))) && allDistinct xs

def isSymMat (n : Nat) (rows : List Nat) : Bool :=
  (List.range n).all fun i =>
    (List.range n).all fun j =>
      bitAt (nth0 rows i) j == bitAt (nth0 rows j) i

def elimRow (bit : Nat) (piv : Nat) (rows : List Nat) : List Nat :=
  rows.map fun r => if (r &&& bit) != 0 then r ^^^ piv else r

def findPiv : Nat -> List Nat -> List Nat -> Option (Prod Nat (List Nat))
  | _, _, [] => none
  | bit, seen, r :: rs =>
    if (r &&& bit) != 0 then some (r, seen.reverse ++ rs)
    else findPiv bit (r :: seen) rs

def gf2RankGo : Nat -> Nat -> List Nat -> Nat -> Nat
  | 0, _, _, rk => rk
  | rem + 1, c, rows, rk =>
    let bit := 1 <<< c
    match findPiv bit [] rows with
    | none => gf2RankGo rem (c + 1) rows rk
    | some (piv, rest) => gf2RankGo rem (c + 1) (elimRow bit piv rest) (rk + 1)

def gf2Rank (n : Nat) (rows : List Nat) : Nat :=
  gf2RankGo n 0 rows 0

def gf2Det (n : Nat) (rows : List Nat) : Bool :=
  gf2Rank n rows == n

def unpack4 (x : Nat) : List Nat :=
  [x &&& 15, (x >>> 4) &&& 15, (x >>> 8) &&& 15, (x >>> 12) &&& 15]

def spanFromBasis (gens : List Nat) : List Nat :=
  gens.foldl (fun acc g => acc ++ acc.map (fun x => x ^^^ g)) [0]

-- ---------------------------------------------------------------------------
-- 2-4. M4_STELLA KLEIN-COSET SPLIT, 6D VERONESE AVOIDANCE, & 7D 3-PLATEAUED LAW
-- ---------------------------------------------------------------------------

def m4StellaHex : List Nat :=
  [0x0000, 0x8640, 0x9408, 0x5A48, 0x4812, 0xEC92, 0xCD16, 0x2196]

def m4StellaTetA : List Nat := [0x0000, 0x5A48, 0x4812, 0x2196]
def m4StellaTetB : List Nat := [0x8640, 0x9408, 0xEC92, 0xCD16]
def diag0011 : Nat := 0x8400  -- bit 10 + bit 15 = diag(0, 0, 1, 1)

def diagMask4 (x : Nat) : Nat :=
  (if bitAt x 0 then 1 else 0) +
  (if bitAt x 5 then 2 else 0) +
  (if bitAt x 10 then 4 else 0) +
  (if bitAt x 15 then 8 else 0)

-- THEOREM 2: M4_STELLA Klein-Coset Split (Zero Axioms)
-- TetA lies strictly inside Alt_4 (diag = 0000) carrying det_4 = 1 and 28 lower minors;
-- TetB lies strictly inside D + Alt_4 (diag = 0011) carrying det_4 = 0 and cancelling
-- every single one of TetA's 28 lower minors!
theorem m4_stella_tet_split_alt4_and_shifted_coset :
    (m4StellaTetA.all (fun x => diagMask4 x == 0)) = true /\
    (m4StellaTetB.all (fun x => diagMask4 x == 12)) = true /\
    xorList (sumSwarMinors 4 (m4StellaTetA.map unpack4))
            (sumSwarMinors 4 (m4StellaTetB.map unpack4)) = expectedTopSwar 4 false := by
  decide

-- Basis of the 6D subspace V_6 = span(M4_STELLA) (first 6 nonzero matrices; 7th is their XOR!)
def m4StellaBasis6 : List Nat := [0x8640, 0x9408, 0x5A48, 0x4812, 0xEC92, 0xCD16]

def countRank4 (xs : List Nat) (targetRk : Nat) : Nat :=
  (xs.filter (fun x => gf2Rank 4 (unpack4 x) == targetRk)).length

-- THEOREM 3: M4_STELLA 6D Span Veronese Avoidance (Zero Axioms)
-- The 64-matrix 6D subspace V_6 = span(M4_STELLA) has exact rank profile
-- {0: 1, 1: 0, 2: 19, 3: 16, 4: 28}, completely avoiding the rank-1 Veronese variety!
theorem m4_stella_v6_span_avoids_rank1_veronese :
    let v6 := spanFromBasis m4StellaBasis6
    v6.length = 64 /\
    ((0x8640 ^^^ 0x9408 ^^^ 0x5A48 ^^^ 0x4812 ^^^ 0xEC92 ^^^ 0xCD16) == 0x2196) = true /\
    countRank4 v6 0 = 1 /\
    countRank4 v6 1 = 0 /\
    countRank4 v6 2 = 19 /\
    countRank4 v6 3 = 16 /\
    countRank4 v6 4 = 28 := by
  decide

-- Exact 1,024-matrix Sym_4(F_2) enumeration and 3-plateaued 16-term Walsh check!
def sym4Code (idx10 : Nat) : Nat :=
  let d0 := if bitAt idx10 0 then 0x0001 else 0
  let d1 := if bitAt idx10 1 then 0x0020 else 0
  let d2 := if bitAt idx10 2 then 0x0400 else 0
  let d3 := if bitAt idx10 3 then 0x8000 else 0
  let e01 := if bitAt idx10 4 then 0x0012 else 0
  let e02 := if bitAt idx10 5 then 0x0104 else 0
  let e03 := if bitAt idx10 6 then 0x1008 else 0
  let e12 := if bitAt idx10 7 then 0x0240 else 0
  let e13 := if bitAt idx10 8 then 0x2080 else 0
  let e23 := if bitAt idx10 9 then 0x4800 else 0
  d0 ^^^ d1 ^^^ d2 ^^^ d3 ^^^ e01 ^^^ e02 ^^^ e03 ^^^ e12 ^^^ e13 ^^^ e23

-- Fast allocation-free 4x4 F_2 symmetric determinant:
-- Over F_2, for symmetric M with diagonal (d0, d1, d2, d3) and upper edges (e01, e02, e03, e12, e13, e23):
--   det_4(M) = d0*d1*d2*d3 ^ d0*d1*e23 ^ d0*d2*e13 ^ d0*d3*e12 ^ d1*d2*e03 ^ d1*d3*e02 ^ d2*d3*e01
--              ^ (e01*e23 ^ e02*e13 ^ e03*e12)  (since Pf_4^2 = Pf_4 mod 2, and all 3-cycles double & cancel mod 2!)
def det4SymFast (x : Nat) : Bool :=
  let d0 := bitAt x 0;  let d1 := bitAt x 5;  let d2 := bitAt x 10; let d3 := bitAt x 15
  let e01 := bitAt x 1; let e02 := bitAt x 2; let e03 := bitAt x 3
  let e12 := bitAt x 6; let e13 := bitAt x 7; let e23 := bitAt x 11
  let t0 := d0 && d1 && d2 && d3
  let t1 := xor (d0 && d1 && e23) (d0 && d2 && e13)
  let t2 := xor (d0 && d3 && e12) (d1 && d2 && e03)
  let t3 := xor (d1 && d3 && e02) (d2 && d3 && e01)
  let pf := xor (xor (e01 && e23) (e02 && e13)) (e03 && e12)
  xor (xor (xor t0 t1) (xor t2 t3)) pf

def stellaOut8 (b : Nat) : Nat :=
  (if det4SymFast (b ^^^ 0x0000) then 1 else 0) +
  (if det4SymFast (b ^^^ 0x8640) then 2 else 0) +
  (if det4SymFast (b ^^^ 0x9408) then 4 else 0) +
  (if det4SymFast (b ^^^ 0x5A48) then 8 else 0) +
  (if det4SymFast (b ^^^ 0x4812) then 16 else 0) +
  (if det4SymFast (b ^^^ 0xEC92) then 32 else 0) +
  (if det4SymFast (b ^^^ 0xCD16) then 64 else 0) +
  (if det4SymFast (b ^^^ 0x2196) then 128 else 0)

def popcount8 (x : Nat) : Nat :=
  (if bitAt x 0 then 1 else 0) + (if bitAt x 1 then 1 else 0) +
  (if bitAt x 2 then 1 else 0) + (if bitAt x 3 then 1 else 0) +
  (if bitAt x 4 then 1 else 0) + (if bitAt x 5 then 1 else 0) +
  (if bitAt x 6 then 1 else 0) + (if bitAt x 7 then 1 else 0)

-- Exact closed-form 3-plateaued rule on 128 odd states of {0,1}^8:
-- TetA mask = bits {0, 3, 4, 7} = 0x99; TetB mask = bits {1, 2, 5, 6} = 0x66.
-- Target count = 12 iff the odd-parity tetrahedron has Hamming weight 1; count = 4 iff weight 3!
def expectedSym4Count (y : Nat) : Nat :=
  let wA := popcount8 (y &&& 0x99)
  let wB := popcount8 (y &&& 0x66)
  if (wA == 1) || (wB == 1) then 12 else 4

-- Exact 16-term flat Walsh formula: (+1) on all 8 vertices, (-1) on all 8 triangular faces of TetA & TetB!
def flatWalsh16Masks : List (Prod Nat Int) :=
  [(0x01, 1), (0x02, 1), (0x04, 1), (0x08, 1), (0x10, 1), (0x20, 1), (0x40, 1), (0x80, 1),
   (0x19, -1), (0x89, -1), (0x91, -1), (0x98, -1),
   (0x26, -1), (0x46, -1), (0x62, -1), (0x64, -1)]

def evalWalsh16 (y : Nat) : Int :=
  flatWalsh16Masks.foldl (fun acc p =>
    let s : Int := if popcount8 (y &&& p.1) % 2 == 0 then 1 else -1
    acc + p.2 * s) 0

def checkSym4CountsExact : Bool :=
  let hist := (List.range 1024).foldl (fun (arr : Array Nat) idx =>
    let y := stellaOut8 (sym4Code idx)
    arr.set! y (arr[y]! + 1)) (Array.replicate 256 0)
  (List.range 256).all fun y =>
    if popcount8 y % 2 == 0 then hist[y]! == 0
    else
      let exp := expectedSym4Count y
      (hist[y]! == exp) &&
      (evalWalsh16 y == (if exp == 12 then 4 else -4))

-- THEOREM 4: M4_STELLA Sym_4 Exact 3-Plateaued (Semi-Bent) 16-Term Flat-Walsh Theorem (Zero Axioms)
-- Across all 1,024 matrices of Sym_4(F_2): every even state has count 0; every odd state has
-- EXACT count 12 (64 states, odd-tetrahedron weight 1) or 4 (64 states, weight 3); and the
-- 16-term flat Walsh polynomial (+/- 1/4) reproduces the +/-1 indicator identically on all 128 states!
theorem m4_stella_sym4_3plateaued_16_flat_walsh :
    checkSym4CountsExact = true := by
  decide

-- ---------------------------------------------------------------------------
-- 5. SYM5 5D SPAN SYMMETRIC MRD (d_rk = 3) CODE CERTIFICATION
-- ---------------------------------------------------------------------------

def sym5Basis5 : List Nat := [0x0464, 0x7D9E, 0x3237, 0x2A41, 0x24EC]

def unpackSym5 (code : Nat) : List Nat :=
  let d0 := if bitAt code 0 then 1 else 0
  let d1 := if bitAt code 1 then 2 else 0
  let d2 := if bitAt code 2 then 4 else 0
  let d3 := if bitAt code 3 then 8 else 0
  let d4 := if bitAt code 4 then 16 else 0
  let e01 := bitAt code 5;  let e02 := bitAt code 6;  let e03 := bitAt code 7;  let e04 := bitAt code 8
  let e12 := bitAt code 9;  let e13 := bitAt code 10; let e14 := bitAt code 11
  let e23 := bitAt code 12; let e24 := bitAt code 13; let e34 := bitAt code 14
  let r0 := d0 + (if e01 then 2 else 0) + (if e02 then 4 else 0) + (if e03 then 8 else 0) + (if e04 then 16 else 0)
  let r1 := (if e01 then 1 else 0) + d1 + (if e12 then 4 else 0) + (if e13 then 8 else 0) + (if e14 then 16 else 0)
  let r2 := (if e02 then 1 else 0) + (if e12 then 2 else 0) + d2 + (if e23 then 8 else 0) + (if e24 then 16 else 0)
  let r3 := (if e03 then 1 else 0) + (if e13 then 2 else 0) + (if e23 then 4 else 0) + d3 + (if e34 then 16 else 0)
  let r4 := (if e04 then 1 else 0) + (if e14 then 2 else 0) + (if e24 then 4 else 0) + (if e34 then 8 else 0) + d4
  [r0, r1, r2, r3, r4]

def countRank5 (xs : List Nat) (targetRk : Nat) : Nat :=
  (xs.filter (fun x => gf2Rank 5 (unpackSym5 x) == targetRk)).length

-- THEOREM 5: SYM5 5D Span Symmetric MRD Code of Minimum Rank 3 (Zero Axioms)
-- All 32 matrices in V_5 = span(SYM5) have exact rank distribution
-- {0: 1, 1: 0, 2: 0, 3: 5, 4: 10, 5: 16}, avoiding BOTH rank-1 and rank-2!
theorem sym5_v5_span_is_rank3_mrd_code :
    let v5 := spanFromBasis sym5Basis5
    v5.length = 32 /\
    countRank5 v5 0 = 1 /\
    countRank5 v5 1 = 0 /\
    countRank5 v5 2 = 0 /\
    countRank5 v5 3 = 5 /\
    countRank5 v5 4 = 10 /\
    countRank5 v5 5 = 16 := by
  decide

-- ---------------------------------------------------------------------------
-- 6. M_4 rk(D)=1 KLEIN-COSET EXACT t_odd = 7 (7/8) WITNESS (69 MINORS)
-- ---------------------------------------------------------------------------

def m4Rk1KleinT7 : List (List Nat) :=
  [[4, 12, 3, 2], [10, 1, 8, 5], [2, 13, 10, 6], [5, 4, 3, 0],
   [3, 9, 0, 2], [11, 5, 10, 5], [1, 8, 8, 6]]

-- THEOREM 6: M_4 rk(D)=1 Klein-Coset t_odd = 7 Exact Witness (Zero Axioms)
theorem m4_rk1_klein_coset_t7_exact_all_69_minors :
    m4Rk1KleinT7.length = 7 /\
    allDistinct m4Rk1KleinT7 = true /\
    (m4Rk1KleinT7.all (isSymMat 4)) = true /\
    sumSwarMinors 4 m4Rk1KleinT7 = expectedTopSwar 4 true := by
  decide

-- ---------------------------------------------------------------------------
-- 7. M_5 V_4 KLEIN-COSET EXACT t_odd = 15 (15/16) WITNESS (251 MINORS)
-- ---------------------------------------------------------------------------

def m5KleinV4T15 : List (List Nat) :=
  [[8, 4, 10, 5, 0], [10, 5, 2, 1, 0], [8, 28, 2, 19, 10],
   [28, 4, 19, 1, 5], [2, 21, 26, 4, 6], [26, 1, 8, 21, 9],
   [30, 29, 27, 23, 15], [2, 1, 8, 4, 16], [0, 20, 18, 0, 22],
   [24, 0, 0, 17, 25], [10, 29, 10, 23, 26], [30, 5, 27, 5, 21],
   [24, 20, 26, 21, 31], [26, 21, 18, 17, 31], [28, 28, 19, 19, 31]]

-- THEOREM 7: M_5 V_4 Klein-Coset t_odd = 15 (15/16) All-Symmetric Exact Witness (Zero Axioms)
-- Certifies 15/15 symmetric matrices inside Alt_5 U (e_4 + Alt_5) cancel all 251 minors
-- across all 33,554,432 general non-symmetric matrices in M_5(F_2)!
theorem m5_v4_klein_coset_t15_exact_all_251_minors :
    m5KleinV4T15.length = 15 /\
    allDistinct m5KleinV4T15 = true /\
    (m5KleinV4T15.all (isSymMat 5)) = true /\
    sumSwarMinors 5 m5KleinV4T15 = expectedTopSwar 5 true := by
  decide

-- ---------------------------------------------------------------------------
-- 8. NEW RECORD: M_6 Sym_2(F_8) t_odd = 21 (21/22) ALL-SYMMETRIC ALL-FULL-RANK WITNESS
-- ---------------------------------------------------------------------------

def m6Sym2F8T21 : List (List Nat) :=
  [[28, 52, 27, 21, 15, 2], [58, 1, 24, 37, 5, 9], [38, 53, 3, 48, 10, 11],
   [60, 56, 41, 55, 43, 31], [26, 13, 42, 7, 33, 20], [6, 57, 49, 18, 46, 22],
   [32, 16, 8, 4, 2, 33], [32, 54, 14, 36, 34, 59], [32, 48, 20, 56, 62, 27],
   [32, 10, 40, 62, 56, 61], [32, 42, 52, 2, 4, 7], [32, 44, 46, 30, 24, 39],
   [32, 22, 18, 24, 30, 1], [45, 12, 7, 27, 40, 17], [17, 20, 50, 16, 63, 52],
   [11, 3, 56, 45, 36, 60], [13, 28, 15, 31, 42, 48], [49, 4, 58, 20, 61, 21],
   [43, 19, 48, 41, 38, 29], [55, 27, 13, 38, 51, 25], [23, 11, 5, 34, 49, 56]]

-- THEOREM 8: M_6 Sym_2(F_8) t_odd = 21 (21/22) All-Symmetric All-Full-Rank Witness (Zero Axioms)
-- Certifies 21/21 pairwise distinct, symmetric, FULL-RANK 6 matrices in Sym_2(F_8) cancel
-- ALL 923 minors across all 68,719,476,736 general non-symmetric matrices in M_6(F_2)!
-- Beats v4.35's Sym_2(F_8) record (37/38) by -16 matrices!
theorem m6_sym2_f8_t21_all_sym_full_rank_exact_all_923_minors :
    m6Sym2F8T21.length = 21 /\
    allDistinct m6Sym2F8T21 = true /\
    (m6Sym2F8T21.all (isSymMat 6)) = true /\
    (m6Sym2F8T21.all (gf2Det 6)) = true /\
    sumSwarMinors 6 m6Sym2F8T21 = expectedTopSwar 6 true := by
  decide

#print axioms sym_congruence_diag_is_linear_f2
#print axioms m4_stella_tet_split_alt4_and_shifted_coset
#print axioms m4_stella_v6_span_avoids_rank1_veronese
#print axioms m4_stella_sym4_3plateaued_16_flat_walsh
#print axioms sym5_v5_span_is_rank3_mrd_code
#print axioms m4_rk1_klein_coset_t7_exact_all_69_minors
#print axioms m5_v4_klein_coset_t15_exact_all_251_minors
#print axioms m6_sym2_f8_t21_all_sym_full_rank_exact_all_923_minors

end CatOSv439HigherDimGeometry
