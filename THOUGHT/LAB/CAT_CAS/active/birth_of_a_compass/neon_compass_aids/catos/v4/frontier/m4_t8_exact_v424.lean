-- m4_t8_exact_v424.lean (Pure Lean 4.35.0 Kernel Proof -- ZERO sorry, ZERO native_decide!)
namespace CatOSCert_m4_t8_exact_v424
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
def zm : List Nat := [21845, 13107, 3855, 255]
def witness : List (List Nat) := [
  [0, 0, 0, 0],
  [14, 11, 9, 7],
  [0, 2, 8, 4],
  [10, 9, 4, 11],
  [6, 1, 5, 8],
  [14, 5, 3, 1],
  [6, 7, 15, 12],
  [10, 3, 12, 13]
]
def expected : List Nat :=
  0 :: (List.replicate 14 0 ++ [1 <<< 15])
theorem witness_distinct : allDistinct witness = true := by decide
theorem witness_length : witness.length = 8 := by rfl
theorem witness_exact : (xorAllMats 4 zm witness == expected) = true := by decide
#print axioms witness_exact
end CatOSCert_m4_t8_exact_v424
