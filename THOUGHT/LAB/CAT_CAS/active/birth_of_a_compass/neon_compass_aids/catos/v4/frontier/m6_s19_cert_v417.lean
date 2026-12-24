-- m6_s19_cert_v417.lean (Pure Lean 4.35.0 Kernel Proof -- ZERO sorry, ZERO native_decide!)
namespace CatOSCert_m6_s19_cert_v417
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
def zm : List Nat := [6148914691236517205, 3689348814741910323, 1085102592571150095, 71777214294589695, 281470681808895, 4294967295]
def witness : List (List Nat) := [
  [29, 49, 58, 11, 22, 39],
  [24, 48, 56, 11, 22, 39],
  [50, 60, 43, 14, 23, 37],
  [47, 13, 17, 13, 17, 34],
  [5, 1, 1, 0, 0, 0],
  [16, 32, 24, 10, 20, 35],
  [8, 16, 32, 9, 18, 36],
  [0, 2, 0, 0, 0, 0],
  [20, 35, 30, 10, 20, 35],
  [7, 0, 1, 0, 0, 0],
  [48, 56, 40, 14, 23, 37],
  [40, 8, 16, 13, 17, 34],
  [9, 18, 36, 9, 18, 36],
  [38, 31, 53, 12, 19, 38],
  [7, 7, 3, 0, 0, 0],
  [5, 4, 3, 0, 0, 0],
  [59, 46, 15, 15, 21, 33],
  [32, 24, 48, 12, 19, 38],
  [56, 40, 8, 15, 21, 33]
]
def expected : List Nat :=
  1 :: (List.replicate 62 0 ++ [1 <<< 63])
theorem witness_distinct : allDistinct witness = true := by decide
theorem witness_length : witness.length = 19 := by rfl
theorem witness_exact : (xorAllMats 6 zm witness == expected) = true := by decide
#print axioms witness_exact
end CatOSCert_m6_s19_cert_v417
