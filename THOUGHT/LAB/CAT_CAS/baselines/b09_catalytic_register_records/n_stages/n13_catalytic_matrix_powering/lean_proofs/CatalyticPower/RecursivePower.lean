-- SPDX-License-Identifier: Apache-2.0
import CatalyticPower.FiniteDiff

/-!
# Multi-Level Recursive Catalytic Matrix Powering (`A^{r^h}`)
(`CatalyticPower.RecursivePower`)

Formalizes the height-`h` recursive `r`-ary `FiniteDiff` catalytic powering
machine `execRecPower` over any `CRing K` and any associative (non-commutative)
`K`-algebra `R` (with `-r` and `r!` invertible in `K`):

- `recPower_correct` (by induction on height `h`):
  1. Exact clean restoration of ALL `h` arbitrary dirty registers `W : Fin h -> R`.
  2. Exact multi-level output `O_final = O_init + A^(r^h)`.
  3. Exact leaf oracle call count `(r + 1)^h`.
- Concrete non-vacuous instantiations on `Mat 2 (ModP 7 _)`, `Mat 3 (ModP 7 _)`,
  and `Mat 3 (ModP 11 _)`.

100% pure 7-bit ASCII. ZERO Mathlib.
-/

namespace CatalyticPower

universe u v

namespace RecursivePower

open FiniteDiff

/-- State of the height-`h` recursive catalytic powering machine:
    `W : Fin h -> R` (the `h` dirty matrix registers),
    `O : R` (the target output matrix register),
    `calls : Nat` (cumulative leaf oracle calls to `A`). -/
structure RecState (R : Type v) (h : Nat) where
  W : Fin h -> R
  O : R
  calls : Nat

/-- Split `Fin (h + 1) -> R` into lower `h` registers and top register `Fin.last h`. -/
def initRegs {R : Type v} {h : Nat} (W : Fin (h + 1) -> R) : Fin h -> R :=
  fun i => W i.castSucc

/-- Recombine lower `h` registers and top register into `Fin (h + 1) -> R`. -/
def snocRegs {R : Type v} {h : Nat} (Wlo : Fin h -> R) (wTop : R) : Fin (h + 1) -> R :=
  fun i =>
    if hlt : i.val < h then Wlo (Fin.mk i.val hlt) else wTop

theorem snocRegs_init_last {R : Type v} {h : Nat} (W : Fin (h + 1) -> R) :
    snocRegs (initRegs W) (W (Fin.last h)) = W := by
  funext i
  unfold snocRegs initRegs
  by_cases hlt : i.val < h
  . simp only [hlt, dite_true]
    have heq : (Fin.mk i.val hlt : Fin h).castSucc = i := Fin.ext rfl
    rw [heq]
  . simp only [hlt, dite_false]
    have hlast : Fin.last h = i := by
      apply Fin.ext
      have hi := i.isLt
      simp only [Fin.val_last]
      omega
    rw [hlast]

/-- Recursive loop at level `h + 1` invoking level-`h` powering machine `sub`
    on the top dirty register `wTop`, keeping lower dirty registers `Wlo` intact. -/
def recLoop (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r h : Nat)
    (sub : (Fin h -> R) -> R -> RecState R h) :
    Nat -> RecState R (h + 1) -> RecState R (h + 1)
  | 0, st =>
    let wTop := st.W (Fin.last h)
    let term := KAlg.smul (intCastK (K := K) (fdWeight r 0)) (NRing.npow wTop r)
    RecState.mk st.W (st.O + term) st.calls
  | j + 1, st =>
    let st1 := recLoop K r h sub j st
    let wlo := initRegs st1.W
    let wTop := st1.W (Fin.last h)
    let subRes := sub wlo wTop
    let term := KAlg.smul (intCastK (K := K) (fdWeight r (j + 1))) (NRing.npow subRes.O r)
    RecState.mk (snocRegs subRes.W subRes.O) (st1.O + term) (st1.calls + subRes.calls)

/-- Multi-level recursive `r`-ary `FiniteDiff` catalytic powering machine at height `h`.
    At `h = 0`, adds `A` directly to `O` (`1` leaf call).
    At `h + 1`, executes `r` forward calls to height `h` plus `1` conjugated restoring call,
    accumulating `r! * (A^{r^h})^r = r! * A^{r^{h+1}}` and rescaling by `invFactR`. -/
def execRecPower (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (invNegR invFactR : K) (A : R) :
    (h : Nat) -> (Fin h -> R) -> R -> RecState R h
  | 0, W, O =>
    RecState.mk W (O + A) 1
  | h + 1, W, O =>
    let factR : K := natCastK (K := K) (fact r)
    let negR : K := -(natCastK (K := K) r)
    let sub := execRecPower K r invNegR invFactR A h
    let st1 := recLoop K r h sub r (RecState.mk W (KAlg.smul factR O) 0)
    let wlo1 := initRegs st1.W
    let wTop1 := st1.W (Fin.last h)
    let subRestore := sub wlo1 (KAlg.smul invNegR wTop1)
    let wTopRestored := KAlg.smul negR subRestore.O
    RecState.mk
      (snocRegs subRestore.W wTopRestored)
      (KAlg.smul invFactR st1.O)
      (st1.calls + subRestore.calls)

theorem snocRegs_last {R : Type v} {h : Nat} (Wlo : Fin h -> R) (wTop : R) :
    snocRegs Wlo wTop (Fin.last h) = wTop := by
  unfold snocRegs
  have hnot : Not ((Fin.last h).val < h) := by
    simp only [Fin.val_last]
    omega
  simp only [hnot, dite_false]

theorem initRegs_snocRegs {R : Type v} {h : Nat} (Wlo : Fin h -> R) (wTop : R) :
    initRegs (snocRegs Wlo wTop) = Wlo := by
  funext i
  unfold initRegs snocRegs
  have hlt : i.castSucc.val < h := i.isLt
  simp only [hlt, dite_true]
  have heq : Fin.mk i.castSucc.val hlt = i := Fin.ext rfl
  rw [heq]

theorem recLoop_spec (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r h j : Nat)
    (sub : (Fin h -> R) -> R -> RecState R h)
    (B : R) (subCalls : Nat)
    (hsub : forall (Wlo : Fin h -> R) (T : R),
      sub Wlo T = RecState.mk Wlo (T + B) subCalls)
    (W0 : Fin (h + 1) -> R) (O0 : R) (c0 : Nat) :
    recLoop K r h sub j (RecState.mk W0 O0 c0) =
      RecState.mk
        (snocRegs (initRegs W0) (W0 (Fin.last h) + KAlg.smul (natCastK (K := K) j) B))
        (O0 + fdAccum K r (W0 (Fin.last h)) B j)
        (c0 + j * subCalls) := by
  induction j with
  | zero =>
    simp only [recLoop, fdAccum, natCastK_zero, KAlg.zero_smul, NRing.add_zero,
               Nat.zero_mul, Nat.add_zero, snocRegs_init_last]
  | succ m ih =>
    simp only [recLoop, ih, initRegs_snocRegs, snocRegs_last, hsub, fdAccum]
    have hW : (W0 (Fin.last h) + KAlg.smul (natCastK (K := K) m) B) + B =
        W0 (Fin.last h) + KAlg.smul (natCastK (K := K) (m + 1)) B := by
      change (W0 (Fin.last h) + KAlg.smul (natCastK (K := K) m) B) + B =
             W0 (Fin.last h) + KAlg.smul (natCastK (K := K) m + 1) B
      rw [KAlg.add_smul, KAlg.one_smul, NRing.add_assoc]
    have hC : c0 + m * subCalls + subCalls = c0 + (m + 1) * subCalls := by
      rw [Nat.succ_mul, Nat.add_assoc]
    rw [hW, NRing.add_assoc, hC]

/-- **THEOREM 2 (Multi-Level Recursive Catalytic Matrix Powering `A^{r^h}`):**
    By exact induction on height `h : Nat`, for EVERY `CRing K`, EVERY associative
    non-commutative `K`-algebra `R`, EVERY `r h : Nat` with invertible `-r` and `r!`
    in `K`, EVERY `A : R`, EVERY arbitrary dirty initial register vector `W : Fin h -> R`,
    and EVERY arbitrary dirty initial output `O : R`:
      1. ALL `h` dirty registers are restored exactly: `st.W = W`.
      2. The output equals `O + A^(r^h)`.
      3. The exact leaf oracle call count equals `(r + 1)^h`. -/
theorem recPower_correct (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (invNegR invFactR : K)
    (hNegR : (-(natCastK (K := K) r)) * invNegR = 1)
    (hFactR : invFactR * natCastK (K := K) (fact r) = 1)
    (A : R) (h : Nat) :
    forall (W : Fin h -> R) (O : R),
      execRecPower K r invNegR invFactR A h W O =
        RecState.mk W (O + NRing.npow A (r ^ h)) ((r + 1) ^ h) := by
  induction h with
  | zero =>
    intro W O
    simp only [execRecPower, Nat.pow_zero, NRing.npow_one]
  | succ k ih =>
    intro W O
    simp only [execRecPower]
    have hloop := recLoop_spec K r k r
      (execRecPower K r invNegR invFactR A k)
      (NRing.npow A (r ^ k)) ((r + 1) ^ k)
      ih W (KAlg.smul (natCastK (K := K) (fact r)) O) 0
    rw [hloop]
    simp only [initRegs_snocRegs, snocRegs_last, ih, Nat.zero_add]
    have hWtop :
        KAlg.smul (-(natCastK (K := K) r))
          (KAlg.smul invNegR (W (Fin.last k) + KAlg.smul (natCastK (K := K) r) (NRing.npow A (r ^ k))) +
           NRing.npow A (r ^ k)) =
        W (Fin.last k) := by
      rw [KAlg.smul_add, <- KAlg.mul_smul, hNegR, KAlg.one_smul, NRing.add_assoc,
          <- KAlg.add_smul, NRing.add_neg, KAlg.zero_smul, NRing.add_zero]
    have hO :
        KAlg.smul invFactR
          (KAlg.smul (natCastK (K := K) (fact r)) O +
           fdAccum K r (W (Fin.last k)) (NRing.npow A (r ^ k)) r) =
        O + NRing.npow A (r ^ (k + 1)) := by
      rw [nc_finitediff_identity K r (W (Fin.last k)) (NRing.npow A (r ^ k)),
          KAlg.smul_add, <- KAlg.mul_smul, <- KAlg.mul_smul, hFactR,
          KAlg.one_smul, KAlg.one_smul, <- NRing.npow_mul, Nat.pow_succ]
    have hCalls : r * (r + 1) ^ k + (r + 1) ^ k = (r + 1) ^ (k + 1) := by
      rw [Nat.pow_succ, Nat.mul_comm ((r + 1) ^ k) (r + 1), Nat.add_mul, Nat.one_mul]
    rw [hWtop, snocRegs_init_last, hO, hCalls]

-- ---------------------------------------------------------------------------
-- Concrete Non-Vacuous Matrix Instantiations (`M_2(F_7)`, `M_3(F_7)`, `M_3(F_11)`)
-- ---------------------------------------------------------------------------

private theorem lt07 : 0 < 7 := by omega
private theorem lt011 : 0 < 11 := by omega

theorem recPower_mat2_mod7_r2_h2 (A : Mat 2 (ModP 7 lt07))
    (W : Fin 2 -> Mat 2 (ModP 7 lt07)) (O : Mat 2 (ModP 7 lt07)) :
    let invNeg2 : ModP 7 lt07 := ModP.mkMod lt07 3
    let invFact2 : ModP 7 lt07 := ModP.mkMod lt07 4
    execRecPower (ModP 7 lt07) 2 invNeg2 invFact2 A 2 W O =
      RecState.mk W (O + NRing.npow A 4) 9 := by
  have hN : (-(natCastK (K := ModP 7 lt07) 2)) * ModP.mkMod lt07 3 = 1 := by
    apply ModP.ext; rfl
  have hF : ModP.mkMod lt07 4 * natCastK (K := ModP 7 lt07) (fact 2) = 1 := by
    apply ModP.ext; rfl
  exact recPower_correct (ModP 7 lt07) 2 (ModP.mkMod lt07 3) (ModP.mkMod lt07 4) hN hF A 2 W O

theorem recPower_mat2_mod7_r3_h2 (A : Mat 2 (ModP 7 lt07))
    (W : Fin 2 -> Mat 2 (ModP 7 lt07)) (O : Mat 2 (ModP 7 lt07)) :
    let invNeg3 : ModP 7 lt07 := ModP.mkMod lt07 2
    let invFact3 : ModP 7 lt07 := ModP.mkMod lt07 6
    execRecPower (ModP 7 lt07) 3 invNeg3 invFact3 A 2 W O =
      RecState.mk W (O + NRing.npow A 9) 16 := by
  have hN : (-(natCastK (K := ModP 7 lt07) 3)) * ModP.mkMod lt07 2 = 1 := by
    apply ModP.ext; rfl
  have hF : ModP.mkMod lt07 6 * natCastK (K := ModP 7 lt07) (fact 3) = 1 := by
    apply ModP.ext; rfl
  exact recPower_correct (ModP 7 lt07) 3 (ModP.mkMod lt07 2) (ModP.mkMod lt07 6) hN hF A 2 W O

theorem recPower_mat3_mod7_r2_h2 (A : Mat 3 (ModP 7 lt07))
    (W : Fin 2 -> Mat 3 (ModP 7 lt07)) (O : Mat 3 (ModP 7 lt07)) :
    let invNeg2 : ModP 7 lt07 := ModP.mkMod lt07 3
    let invFact2 : ModP 7 lt07 := ModP.mkMod lt07 4
    execRecPower (ModP 7 lt07) 2 invNeg2 invFact2 A 2 W O =
      RecState.mk W (O + NRing.npow A 4) 9 := by
  have hN : (-(natCastK (K := ModP 7 lt07) 2)) * ModP.mkMod lt07 3 = 1 := by
    apply ModP.ext; rfl
  have hF : ModP.mkMod lt07 4 * natCastK (K := ModP 7 lt07) (fact 2) = 1 := by
    apply ModP.ext; rfl
  exact recPower_correct (ModP 7 lt07) 2 (ModP.mkMod lt07 3) (ModP.mkMod lt07 4) hN hF A 2 W O

theorem recPower_mat3_mod11_r4_h2 (A : Mat 3 (ModP 11 lt011))
    (W : Fin 2 -> Mat 3 (ModP 11 lt011)) (O : Mat 3 (ModP 11 lt011)) :
    let invNeg4 : ModP 11 lt011 := ModP.mkMod lt011 8
    let invFact4 : ModP 11 lt011 := ModP.mkMod lt011 6
    execRecPower (ModP 11 lt011) 4 invNeg4 invFact4 A 2 W O =
      RecState.mk W (O + NRing.npow A 16) 25 := by
  have hN : (-(natCastK (K := ModP 11 lt011) 4)) * ModP.mkMod lt011 8 = 1 := by
    apply ModP.ext; rfl
  have hF : ModP.mkMod lt011 6 * natCastK (K := ModP 11 lt011) (fact 4) = 1 := by
    apply ModP.ext; rfl
  exact recPower_correct (ModP 11 lt011) 4 (ModP.mkMod lt011 8) (ModP.mkMod lt011 6) hN hF A 2 W O

end RecursivePower

end CatalyticPower
