-- unified_schur_tower_v416.lean
-- Pure Lean 4.35.0 Kernel Proof (ZERO sorry, ZERO native_decide, ZERO custom axioms!)
-- Uses exact structural-recursion List-SWAR-DP over Nat bitsets to certify pairwise distinctness
-- and exact F_2 minor cancellation across ALL m = 2..8:
--   m=2 S3  (t=3,  all 16 matrices)
--   m=3 S6  (t=6,  all 512 matrices)
--   m=4 S9  (t=9,  all 69 minors     => 65,536 matrices)
--   m=5 S14 (t=14, all 251 minors    => 33,554,432 matrices)
--   m=6 S20 (t=20, all 923 minors    => 68,719,476,736 matrices)
--   m=7 S30 (t=30, all 3,431 minors  => 562,949,953,421,312 half-a-quadrillion matrices!)
--   m=8 S39 (t=39, all 12,869 minors => 18,446,744,073,709,551,616 18.4 quintillion matrices!)

namespace CatOSUnifiedSchurV416

set_option maxRecDepth 131072
set_option maxHeartbeats 16000000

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
    let rv := nth0 rows r
    let v := shiftColsGo zms n rv sub 0
    swarStep n zms rem (rm + 1) rows (v :: dpRev)

def swarAllMinors (n : Nat) (zms : List Nat) (rows : List Nat) : List Nat :=
  swarStep n zms ((1 <<< n) - 1) 1 rows [1]

def xorList : List Nat -> List Nat -> List Nat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x ^^^ y) :: xorList xs ys

def xorAllMats (n : Nat) (zms : List Nat) : List (List Nat) -> List Nat
  | [] => List.replicate (1 <<< n) 0
  | m :: ms => xorList (swarAllMinors n zms m) (xorAllMats n zms ms)

def expectedSyndrome (n : Nat) (isOdd : Bool) : List Nat :=
  let d0 := if isOdd then 1 else 0
  let total := 1 <<< n
  d0 :: (List.replicate (total - 2) 0 ++ [1 <<< (total - 1)])

def allDistinct : List (List Nat) -> Bool
  | [] => true
  | x :: xs => (!xs.any (fun y => y == x)) && allDistinct xs

def zm2 : List Nat := [5, 3]
def zm3 : List Nat := [85, 51, 15]
def zm4 : List Nat := [21845, 13107, 3855, 255]
def zm5 : List Nat := [1431655765, 858993459, 252645135, 16711935, 65535]
def zm6 : List Nat := [6148914691236517205, 3689348814741910323, 1085102592571150095, 71777214294589695, 281470681808895, 4294967295]
def zm7 : List Nat := [113427455640312821154458202477256070485, 68056473384187692692674921486353642291, 20016609818878733144904388672456953615, 1324055902416102970674609367438786815, 5192217631581220737344928932233215, 79228162495817593524129366015, 18446744073709551615]
def zm8 : List Nat := [38597363079105398474523661669562635951089994888546854679819194669304376546645, 23158417847463239084714197001737581570653996933128112807891516801582625927987, 6811299366900952671974763824040465167839410862684739061144563765171360567055, 450552876409790643671482431940419874915447411150352389258589821042463539455, 1766820105243087041267848467410591083712559083657179364930612997358944255, 26959946660873538060741835960174461801791452538186943042387869433855, 6277101735386680763495507056286727952657427581105975853055, 340282366920938463463374607431768211455]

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

def s30_m7 : List (List Nat) :=
[
  [17, 34, 68, 0, 1, 2, 4],
  [16, 32, 64, 8, 1, 2, 4],
  [36, 72, 0, 54, 2, 4, 8],
  [32, 64, 3, 48, 2, 4, 8],
  [67, 0, 60, 107, 4, 8, 3],
  [64, 6, 48, 96, 4, 8, 3],
  [0, 59, 101, 70, 8, 3, 6],
  [12, 48, 96, 76, 8, 3, 6],
  [53, 106, 76, 53, 3, 6, 12],
  [48, 96, 75, 59, 3, 6, 12],
  [103, 75, 58, 93, 6, 12, 11],
  [96, 69, 53, 80, 6, 12, 11],
  [69, 55, 89, 43, 12, 11, 5],
  [74, 58, 80, 42, 12, 11, 5],
  [62, 81, 37, 116, 11, 5, 10],
  [55, 80, 39, 112, 11, 5, 10],
  [82, 42, 120, 109, 5, 10, 7],
  [80, 46, 112, 110, 5, 10, 7],
  [39, 115, 105, 115, 10, 7, 14],
  [47, 112, 111, 127, 10, 7, 14],
  [118, 97, 118, 88, 7, 14, 15],
  [112, 109, 125, 93, 7, 14, 15],
  [98, 124, 83, 30, 14, 15, 13],
  [105, 121, 89, 25, 14, 15, 13],
  [123, 86, 31, 31, 15, 13, 9],
  [113, 81, 17, 16, 15, 13, 9],
  [92, 29, 29, 41, 13, 9, 1],
  [82, 18, 16, 32, 13, 9, 1],
  [25, 25, 33, 66, 9, 1, 2],
  [20, 16, 32, 64, 9, 1, 2]
]

def s39_m8 : List (List Nat) :=
[
  [16, 32, 64, 128, 17, 34, 68, 136],
  [17, 34, 68, 136, 17, 34, 68, 136],
  [32, 64, 128, 48, 18, 36, 72, 131],
  [36, 72, 131, 54, 18, 36, 72, 131],
  [64, 128, 48, 96, 20, 40, 67, 134],
  [67, 134, 60, 107, 20, 40, 67, 134],
  [128, 48, 96, 192, 24, 35, 70, 140],
  [140, 59, 101, 202, 24, 35, 70, 140],
  [48, 96, 192, 176, 19, 38, 76, 139],
  [53, 106, 199, 190, 19, 38, 76, 139],
  [96, 192, 176, 80, 22, 44, 75, 133],
  [103, 206, 191, 93, 22, 44, 75, 133],
  [192, 176, 80, 160, 28, 43, 69, 138],
  [207, 189, 89, 161, 28, 43, 69, 138],
  [176, 80, 160, 112, 27, 37, 74, 135],
  [185, 81, 162, 116, 27, 37, 74, 135],
  [80, 160, 112, 224, 21, 42, 71, 142],
  [82, 164, 120, 227, 21, 42, 71, 142],
  [160, 112, 224, 240, 26, 39, 78, 143],
  [168, 115, 230, 252, 26, 39, 78, 143],
  [112, 224, 240, 208, 23, 46, 79, 141],
  [118, 236, 251, 213, 23, 46, 79, 141],
  [224, 240, 208, 144, 30, 47, 77, 137],
  [235, 245, 218, 151, 30, 47, 77, 137],
  [240, 208, 144, 16, 31, 45, 73, 129],
  [250, 215, 158, 31, 31, 45, 73, 129],
  [208, 144, 16, 32, 29, 41, 65, 130],
  [222, 159, 29, 41, 29, 41, 65, 130],
  [144, 16, 32, 64, 25, 33, 66, 132],
  [157, 25, 33, 66, 25, 33, 66, 132],
  [4, 8, 5, 10, 0, 0, 0, 0],
  [5, 10, 5, 10, 0, 0, 0, 0],
  [8, 12, 6, 11, 0, 0, 0, 0],
  [11, 13, 6, 11, 0, 0, 0, 0],
  [12, 4, 7, 9, 0, 0, 0, 0],
  [14, 7, 7, 9, 0, 0, 0, 0],
  [1, 2, 0, 0, 0, 0, 0, 0],
  [2, 3, 0, 0, 0, 0, 0, 0],
  [3, 1, 0, 0, 0, 0, 0, 0]
]

-- Pure kernel theorems (by rfl / by decide ONLY -- ZERO sorry, ZERO native_decide!)

theorem s3_m2_distinct : allDistinct s3_m2 = true := by decide
theorem s3_m2_length : s3_m2.length = 3 := by rfl
theorem s3_m2_exact : (xorAllMats 2 zm2 s3_m2 == expectedSyndrome 2 true) = true := by decide

theorem s6_m3_distinct : allDistinct s6_m3 = true := by decide
theorem s6_m3_length : s6_m3.length = 6 := by rfl
theorem s6_m3_exact : (xorAllMats 3 zm3 s6_m3 == expectedSyndrome 3 false) = true := by decide

theorem s9_m4_distinct : allDistinct s9_m4 = true := by decide
theorem s9_m4_length : s9_m4.length = 9 := by rfl
theorem s9_m4_exact : (xorAllMats 4 zm4 s9_m4 == expectedSyndrome 4 true) = true := by decide

theorem s14_m5_distinct : allDistinct s14_m5 = true := by decide
theorem s14_m5_length : s14_m5.length = 14 := by rfl
theorem s14_m5_exact : (xorAllMats 5 zm5 s14_m5 == expectedSyndrome 5 false) = true := by decide

theorem s20_m6_distinct : allDistinct s20_m6 = true := by decide
theorem s20_m6_length : s20_m6.length = 20 := by rfl
theorem s20_m6_exact : (xorAllMats 6 zm6 s20_m6 == expectedSyndrome 6 false) = true := by decide

theorem s30_m7_distinct : allDistinct s30_m7 = true := by decide
theorem s30_m7_length : s30_m7.length = 30 := by rfl
theorem s30_m7_all_3431_minors_exact : (xorAllMats 7 zm7 s30_m7 == expectedSyndrome 7 false) = true := by decide

theorem s39_m8_distinct : allDistinct s39_m8 = true := by decide
theorem s39_m8_length : s39_m8.length = 39 := by rfl
theorem s39_m8_all_12869_minors_exact : (xorAllMats 8 zm8 s39_m8 == expectedSyndrome 8 true) = true := by decide

#print axioms s3_m2_exact
#print axioms s6_m3_exact
#print axioms s9_m4_exact
#print axioms s14_m5_exact
#print axioms s20_m6_exact
#print axioms s30_m7_all_3431_minors_exact
#print axioms s39_m8_all_12869_minors_exact

end CatOSUnifiedSchurV416
