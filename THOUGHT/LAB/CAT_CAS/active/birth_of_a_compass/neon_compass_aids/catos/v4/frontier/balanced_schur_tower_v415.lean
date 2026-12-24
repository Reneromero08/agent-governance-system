-- balanced_schur_tower_v415.lean
-- Pure Lean 4.35.0 Kernel Proof (ZERO sorry, ZERO native_decide, ZERO custom axioms!)
-- Certifies exact F_2 minor cancellation and pairwise distinctness for:
--   m=2 S3  (t=3),  m=3 S6 (t=6),  m=4 S9 (t=9),
--   m=5 S14 (t=14), m=6 S20 (t=20 vs 30 Frobenius-Schur; 68,719,476,736 matrices!)

namespace CatOSBalancedSchur

set_option maxRecDepth 8192
set_option maxHeartbeats 4000000

def bitAt (x i : Nat) : Bool :=
  ((x >>> i) &&& 1) == 1

-- 100% structural recursion on Nat so Lean 4 kernel `decide` reduces cleanly with ZERO well-founded blocks!
def popcountGo : Nat -> Nat -> Nat -> Nat
  | 0, _, acc => acc
  | k + 1, m, acc => popcountGo k m (if bitAt m k then acc + 1 else acc)

def popcountMask (n m : Nat) : Nat :=
  popcountGo n m 0

def masksOfSize (n k : Nat) : List Nat :=
  (List.range (1 <<< n)).filter (fun m => popcountMask n m == k)

def rowAt : List Nat -> Nat -> Nat
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, i + 1 => rowAt xs i

def lowestBitGo : Nat -> Nat -> Nat -> Nat
  | 0, _, i => i
  | fuel + 1, m, i => if bitAt m i then i else lowestBitGo fuel m (i + 1)

def lowestBitIdx (n m : Nat) : Nat :=
  lowestBitGo n m 0

-- Exact F_2 cofactor expansion of any k x k minor (rm, cm) via single-function structural recursion on fuel!
def minorGo : Nat -> Nat -> List Nat -> Nat -> Nat -> Bool
  | 0, _, _, _, _ => true
  | fuel + 1, n, rows, rm, cm =>
    if rm == 0 then true
    else
      let rIdx := lowestBitIdx n rm
      let rmSub := rm ^^^ (1 <<< rIdx)
      let rVal := rowAt rows rIdx
      (List.range n).foldl (fun acc c =>
        if bitAt cm c && bitAt rVal c then
          xor acc (minorGo fuel n rows rmSub (cm ^^^ (1 <<< c)))
        else acc) false

def minorF2 (n : Nat) (rows : List Nat) (rm cm : Nat) : Bool :=
  minorGo n n rows rm cm

def xorSumMinor (n : Nat) (mats : List (List Nat)) (rm cm : Nat) : Bool :=
  mats.foldl (fun acc m => xor acc (minorF2 n m rm cm)) false

def allDistinct (mats : List (List Nat)) : Bool :=
  let rec go : List (List Nat) -> Bool
    | [] => true
    | x :: xs => (!xs.any (fun y => y == x)) && go xs
  go mats

-- Check ALL proper minors (1 <= k < n) sum to false AND full det_n (k = n) sums to true!
def verifyAllMinorsExact (n : Nat) (mats : List (List Nat)) : Bool :=
  let fullMask := (1 <<< n) - 1
  let detOk := xorSumMinor n mats fullMask fullMask
  let properOk := (List.range (n - 1)).all (fun k0 =>
    let k := k0 + 1
    let ms := masksOfSize n k
    ms.all (fun rm => ms.all (fun cm => !xorSumMinor n mats rm cm))
  )
  detOk && properOk

-- Direct exhaustive verification over ALL 2^(n*n) matrices B for small n (m=2: 16, m=3: 512)!
def unpackMatrix (n code : Nat) : List Nat :=
  let mask := (1 <<< n) - 1
  (List.range n).map (fun r => (code >>> (n * r)) &&& mask)

def xorMats (a b : List Nat) : List Nat :=
  List.zipWith (fun x y => x ^^^ y) a b

def verifyExhaustiveAllB (n : Nat) (mats : List (List Nat)) : Bool :=
  let fullMask := (1 <<< n) - 1
  let isOdd := (mats.length % 2) == 1
  let totalB := 1 <<< (n * n)
  (List.range totalB).all (fun code =>
    let bMat := unpackMatrix n code
    let lhs := mats.foldl (fun acc a => xor acc (minorF2 n (xorMats bMat a) fullMask fullMask)) false
    let rhs := if isOdd then xor (minorF2 n bMat fullMask fullMask) true else true
    lhs == rhs
  )

def s3_m2 : List (List Nat) :=
[
  [1, 2],
  [2, 3],
  [3, 1]
]

def s6_m3 : List (List Nat) :=
[
  [5, 0, 1],
  [4, 2, 1],
  [0, 6, 2],
  [3, 7, 2],
  [7, 7, 3],
  [5, 4, 3]
]

def s9_m4 : List (List Nat) :=
[
  [4, 8, 5, 10],
  [5, 10, 5, 10],
  [8, 12, 6, 11],
  [11, 13, 6, 11],
  [12, 4, 7, 9],
  [14, 7, 7, 9],
  [1, 2, 0, 0],
  [2, 3, 0, 0],
  [3, 1, 0, 0]
]

def s14_m5 : List (List Nat) :=
[
  [9, 18, 0, 1, 2],
  [8, 16, 4, 1, 2],
  [20, 0, 30, 2, 4],
  [16, 3, 24, 2, 4],
  [0, 31, 19, 4, 3],
  [6, 24, 22, 4, 3],
  [29, 22, 29, 3, 6],
  [24, 23, 31, 3, 6],
  [23, 25, 14, 6, 7],
  [21, 29, 13, 6, 7],
  [26, 15, 15, 7, 5],
  [25, 9, 8, 7, 5],
  [13, 13, 17, 5, 1],
  [10, 8, 16, 5, 1]
]

def s20_m6 : List (List Nat) :=
[
  [8, 16, 32, 9, 18, 36],
  [9, 18, 36, 9, 18, 36],
  [16, 32, 24, 10, 20, 35],
  [20, 35, 30, 10, 20, 35],
  [32, 24, 48, 12, 19, 38],
  [38, 31, 53, 12, 19, 38],
  [24, 48, 56, 11, 22, 39],
  [29, 49, 58, 11, 22, 39],
  [48, 56, 40, 14, 23, 37],
  [50, 60, 43, 14, 23, 37],
  [56, 40, 8, 15, 21, 33],
  [59, 46, 15, 15, 21, 33],
  [40, 8, 16, 13, 17, 34],
  [47, 13, 17, 13, 17, 34],
  [5, 0, 1, 0, 0, 0],
  [4, 2, 1, 0, 0, 0],
  [0, 6, 2, 0, 0, 0],
  [3, 7, 2, 0, 0, 0],
  [7, 7, 3, 0, 0, 0],
  [5, 4, 3, 0, 0, 0]
]

-- Pure kernel theorems (rfl / decide only -- ZERO sorry, ZERO native_decide!)

theorem s3_m2_distinct : allDistinct s3_m2 = true := by decide
theorem s3_m2_length : s3_m2.length = 3 := by rfl
theorem s3_m2_all_minors_exact : verifyAllMinorsExact 2 s3_m2 = true := by decide
theorem s3_m2_exhaustive_16 : verifyExhaustiveAllB 2 s3_m2 = true := by decide

theorem s6_m3_distinct : allDistinct s6_m3 = true := by decide
theorem s6_m3_length : s6_m3.length = 6 := by rfl
theorem s6_m3_all_minors_exact : verifyAllMinorsExact 3 s6_m3 = true := by decide
theorem s6_m3_exhaustive_512 : verifyExhaustiveAllB 3 s6_m3 = true := by decide

theorem s9_m4_distinct : allDistinct s9_m4 = true := by decide
theorem s9_m4_length : s9_m4.length = 9 := by rfl
theorem s9_m4_all_69_minors_exact : verifyAllMinorsExact 4 s9_m4 = true := by decide

theorem s14_m5_distinct : allDistinct s14_m5 = true := by decide
theorem s14_m5_length : s14_m5.length = 14 := by rfl
theorem s14_m5_all_251_minors_exact : verifyAllMinorsExact 5 s14_m5 = true := by decide

theorem s20_m6_distinct : allDistinct s20_m6 = true := by decide
theorem s20_m6_length : s20_m6.length = 20 := by rfl
theorem s20_m6_all_923_minors_exact : verifyAllMinorsExact 6 s20_m6 = true := by decide

#print axioms s3_m2_exhaustive_16
#print axioms s6_m3_exhaustive_512
#print axioms s9_m4_all_69_minors_exact
#print axioms s14_m5_all_251_minors_exact
#print axioms s20_m6_all_923_minors_exact

end CatOSBalancedSchur
