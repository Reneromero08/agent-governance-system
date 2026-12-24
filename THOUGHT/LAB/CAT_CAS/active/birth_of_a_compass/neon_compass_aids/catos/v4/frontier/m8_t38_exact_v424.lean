-- m8_t38_exact_v424.lean (Pure Lean 4.35.0 Kernel Proof -- ZERO sorry, ZERO native_decide!)
namespace CatOSCert_m8_t38_exact_v424
set_option maxRecDepth 65536
set_option maxHeartbeats 8000000
def bitAt (x i : Nat) : Bool := ((x >>> i) &&& 1) == 1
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
    let na := if bitAt rv c then acc ^^^ ((sub &&& nth0 zms c) <<< (1 <<< c)) else acc
    shiftColsGo zms c rv sub na
def swarStep (n : Nat) (zms : List Nat) : Nat -> Nat -> List Nat -> List Nat -> List Nat
  | 0, _, _, dpRev => dpRev.reverse
  | rem + 1, rm, rows, dpRev =>
    let r := lsbGo n rm 0
    let sub := nth0 dpRev (rm - 1 - (rm ^^^ (1 <<< r)))
    let v := shiftColsGo zms n (nth0 rows r) sub 0
    swarStep n zms rem (rm + 1) rows (v :: dpRev)
def xorList : List Nat -> List Nat -> List Nat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x ^^^ y) :: xorList xs ys
def xorAllMats (n : Nat) (zms : List Nat) : List (List Nat) -> List Nat
  | [] => List.replicate (1 <<< n) 0
  | m :: ms => xorList (swarStep n zms ((1 <<< n) - 1) 1 m [1]) (xorAllMats n zms ms)
def allDistinct : List (List Nat) -> Bool
  | [] => true
  | x :: xs => (!xs.any (fun y => y == x)) && allDistinct xs
def zm : List Nat := [38597363079105398474523661669562635951089994888546854679819194669304376546645, 23158417847463239084714197001737581570653996933128112807891516801582625927987, 6811299366900952671974763824040465167839410862684739061144563765171360567055, 450552876409790643671482431940419874915447411150352389258589821042463539455, 1766820105243087041267848467410591083712559083657179364930612997358944255, 26959946660873538060741835960174461801791452538186943042387869433855, 6277101735386680763495507056286727952657427581105975853055, 340282366920938463463374607431768211455]
def witness : List (List Nat) := [
  [0, 0, 0, 0, 0, 0, 0, 0],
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
  [14, 11, 9, 7, 0, 0, 0, 0],
  [0, 2, 8, 4, 0, 0, 0, 0],
  [10, 9, 4, 11, 0, 0, 0, 0],
  [6, 1, 5, 8, 0, 0, 0, 0],
  [14, 5, 3, 1, 0, 0, 0, 0],
  [6, 7, 15, 12, 0, 0, 0, 0],
  [10, 3, 12, 13, 0, 0, 0, 0]
]
def expected : List Nat :=
  0 :: (List.replicate 254 0 ++ [1 <<< 255])
theorem witness_distinct : allDistinct witness = true := by decide
theorem witness_length : witness.length = 38 := by rfl
theorem witness_exact : (xorAllMats 8 zm witness == expected) = true := by decide
#print axioms witness_exact
end CatOSCert_m8_t38_exact_v424
