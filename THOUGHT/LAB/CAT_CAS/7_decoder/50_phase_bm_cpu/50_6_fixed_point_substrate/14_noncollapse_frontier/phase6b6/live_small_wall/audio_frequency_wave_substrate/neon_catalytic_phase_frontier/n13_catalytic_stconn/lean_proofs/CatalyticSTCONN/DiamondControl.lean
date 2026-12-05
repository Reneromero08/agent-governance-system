import CatalyticSTCONN.RecursiveCatalytic

/-!
  CatalyticSTCONN.DiamondControl
  Non-vacuous concrete instantiation on explicit p-path diamond gadgets:
    1. Negative Control 1 (p = 3, n = 5 diamond gadget):
         - s = 0, middle vertices {1, 2, 3}, t = 4, edges 0 -> {1,2,3} -> 4.
         - Exact walk count of length 5 in (I + A)^5 is 30 > 0 (true reachability = 1).
         - Raw (I + A)^5 mod 3 = 30 % 3 = 0 (FALSE NEGATIVE!), proving single-modulus F_p fails!
    2. Negative Control 2 (p = 5, n = 7 diamond gadget):
         - Exact walk count of length 7 in (I + A)^7 is 105 > 0.
         - Raw (I + A)^7 mod 5 = 105 % 5 = 0 (FALSE NEGATIVE!).
    3. Positive Non-Vacuous Instantiation of BOTH:
         - Prime-modulus Telescoping Algorithm A1 (r = 2, h = 2 -> r^(h+1) = 8 >= 5, p = 7 > 5^1, scale = 1, rfactInv = 4)
         - Power-of-2 Telescoping Algorithm A1 (r = 2, h = 2 -> r^(h+1) = 8 >= 5, M = 16 > 2! * 5^1, scale = 2, rfactInv = 1)
       showing that on diamond3 (from ANY arbitrary dirty state R_top, tau_top, H_top, stack),
       ALL dirty memory is restored identically AND entry (0, 4) receives exact Boolean reachability +1!
-/

namespace CatalyticSTCONN

/-- Explicit 5-vertex p = 3 diamond gadget:
    s = 0 -> {1, 2, 3} -> t = 4. -/
def diamond3 : Mat 5 Nat :=
  fun i j =>
    if (i.val = 0 /\ (j.val = 1 \/ j.val = 2 \/ j.val = 3)) \/
       ((i.val = 1 \/ i.val = 2 \/ i.val = 3) /\ j.val = 4)
    then 1 else 0

/-- Explicit 7-vertex p = 5 diamond gadget:
    s = 0 -> {1, 2, 3, 4, 5} -> t = 6. -/
def diamond5 : Mat 7 Nat :=
  fun i j =>
    if (i.val = 0 /\ (1 <= j.val /\ j.val <= 5)) \/
       ((1 <= i.val /\ i.val <= 5) /\ j.val = 6)
    then 1 else 0

/-- NEGATIVE CONTROL 1A: Exact (I + A)^5 walk count on diamond3 is 30 (> 0, reachable!). -/
theorem diamond3_exact_walks_len5 :
    matPowNat (iPlusA diamond3) 5 ⟨0, by omega⟩ ⟨4, by omega⟩ = 30 := by
  decide

/-- NEGATIVE CONTROL 1B: Raw (I + A)^5 mod 3 evaluates to 0 (FALSE NEGATIVE!)
    despite diamond3 having 30 > 0 directed walks from s = 0 to t = 4! -/
theorem diamond3_raw_mod3_false_negative :
    matPowNat (iPlusA diamond3) 5 ⟨0, by omega⟩ ⟨4, by omega⟩ > 0 /\
    matPowNat (iPlusA diamond3) 5 ⟨0, by omega⟩ ⟨4, by omega⟩ % 3 = 0 := by
  rw [diamond3_exact_walks_len5]
  omega

/-- NEGATIVE CONTROL 2: On 7-vertex diamond5, exact (I + A)^7 walk count is 105 > 0,
    while raw (I + A)^7 mod 5 = 0 (FALSE NEGATIVE!). -/
theorem diamond5_exact_walks_len7 :
    matPowNat (iPlusA diamond5) 7 ⟨0, by omega⟩ ⟨6, by omega⟩ = 105 := by
  decide

theorem diamond5_raw_mod5_false_negative :
    matPowNat (iPlusA diamond5) 7 ⟨0, by omega⟩ ⟨6, by omega⟩ > 0 /\
    matPowNat (iPlusA diamond5) 7 ⟨0, by omega⟩ ⟨6, by omega⟩ % 5 = 0 := by
  rw [diamond5_exact_walks_len7]
  omega

/-- Exact (I + A)^8 walk count on diamond3 (matching r^(h+1) = 2^3 = 8) is 84 > 0! -/
theorem diamond3_exact_walks_len8 :
    matPowNat (iPlusA diamond3) 8 ⟨0, by omega⟩ ⟨4, by omega⟩ = 84 := by
  decide

/-- Even at power 2^3 = 8, raw (I + A)^8 mod 3 = 84 % 3 = 0 (FALSE NEGATIVE!). -/
theorem diamond3_len8_raw_mod3_false_negative :
    matPowNat (iPlusA diamond3) 8 ⟨0, by omega⟩ ⟨4, by omega⟩ > 0 /\
    matPowNat (iPlusA diamond3) 8 ⟨0, by omega⟩ ⟨4, by omega⟩ % 3 = 0 := by
  rw [diamond3_exact_walks_len8]
  omega

/-- POSITIVE NON-VACUOUS INSTANTIATION 1 (Prime Z_7, Telescoping A1, r = 2, h = 2):
    On diamond3 (where raw mod 3 fails!), running our formalized height-3 Telescoping
    Catalytic Algorithm A1 over Z_7 (p = 7 > 5^(2-1) = 5, scale = 1, 2!^{-1} = 4 mod 7)
    from ANY arbitrary dirty state (R_top, tau_top, H_top, sub):
      - Restores tau_top, H_top, and the ENTIRE height-2 StackMem identically,
      - Adds +1 (TRUE reachability!) into R_top[0, 4],
      - Uses EXACTLY 4 * (2 * (2 + 1))^2 = 144 base calls! -/
theorem diamond3_catalytic_A1_prime7_succeeds
    (R_top tau_top : Mat 5 (Zm 7))
    (H_top : Fin 5 -> Fin 5 -> Zm 7 -> Zm 7)
    (sub : StackMem 5 7 2) :
    let hm : 0 < 7 := by omega
    let rfactInv : Zm 7 := ⟨4, by omega⟩
    let res := runTopLevelReachA1 hm 2 1 rfactInv (iPlusA diamond3) 2 R_top tau_top H_top sub
    res.1 ⟨0, by omega⟩ ⟨4, by omega⟩ = zadd (R_top ⟨0, by omega⟩ ⟨4, by omega⟩) (zofNat hm 1) /\
    res.2.1 = tau_top /\
    res.2.2.1 = H_top /\
    res.2.2.2.1 = sub /\
    res.2.2.2.2 = 144 := by
  intro hm rfactInv
  have hinv : zmul rfactInv (zofNat hm (fact 2)) = zofNat hm 1 := by decide
  have hmain := runTopLevelReachA1_exact hm 2 1 (by omega) (by omega) (by omega)
    rfactInv hinv (iPlusA diamond3) (isBoolMat_iPlusA diamond3) 2 R_top tau_top H_top sub
  dsimp only
  rw [hmain]
  dsimp only
  refine ⟨?_, rfl, rfl, rfl, rfl⟩
  have hpos : matPowNat (iPlusA diamond3) (2 ^ (2 + 1)) ⟨0, by omega⟩ ⟨4, by omega⟩ > 0 := by
    change matPowNat (iPlusA diamond3) 8 ⟨0, by omega⟩ ⟨4, by omega⟩ > 0
    rw [diamond3_exact_walks_len8]
    omega
  simp only [hpos, ↓reduceIte]

/-- POSITIVE NON-VACUOUS INSTANTIATION 2 (Power-of-2 Z_16 with r!-kept, ZERO non-power-of-2 encoding!):
    On diamond3, running Telescoping Algorithm A1 directly over Z/16Z (2^4 = 16 > 2! * 5^1 = 10,
    scale = 2, rfactInv = 1 — NO modular inversion of 2! needed!):
      - Restores tau_top, H_top, and the ENTIRE height-2 StackMem identically,
      - Adds +1 (TRUE reachability!) into R_top[0, 4],
      - Uses EXACTLY 144 base calls! -/
theorem diamond3_catalytic_A1_pow2_16_succeeds
    (R_top tau_top : Mat 5 (Zm 16))
    (H_top : Fin 5 -> Fin 5 -> Zm 16 -> Zm 16)
    (sub : StackMem 5 16 2) :
    let hm : 0 < 16 := by omega
    let rfactInv : Zm 16 := ⟨1, by omega⟩
    let res := runTopLevelReachA1 hm 2 2 rfactInv (iPlusA diamond3) 2 R_top tau_top H_top sub
    res.1 ⟨0, by omega⟩ ⟨4, by omega⟩ = zadd (R_top ⟨0, by omega⟩ ⟨4, by omega⟩) (zofNat hm 1) /\
    res.2.1 = tau_top /\
    res.2.2.1 = H_top /\
    res.2.2.2.1 = sub /\
    res.2.2.2.2 = 144 := by
  intro hm rfactInv
  have hinv : zmul rfactInv (zofNat hm (fact 2)) = zofNat hm 2 := by decide
  have hmain := runTopLevelReachA1_exact hm 2 2 (by omega) (by omega) (by omega)
    rfactInv hinv (iPlusA diamond3) (isBoolMat_iPlusA diamond3) 2 R_top tau_top H_top sub
  dsimp only
  rw [hmain]
  dsimp only
  refine ⟨?_, rfl, rfl, rfl, rfl⟩
  have hpos : matPowNat (iPlusA diamond3) (2 ^ (2 + 1)) ⟨0, by omega⟩ ⟨4, by omega⟩ > 0 := by
    change matPowNat (iPlusA diamond3) 8 ⟨0, by omega⟩ ⟨4, by omega⟩ > 0
    rw [diamond3_exact_walks_len8]
    omega
  simp only [hpos, ↓reduceIte]

end CatalyticSTCONN
