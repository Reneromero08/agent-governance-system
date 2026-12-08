-- SPDX-License-Identifier: Apache-2.0
import CatalyticPower.Ring

/-!
# Multiplicative-Depth-0 Catalytic Linear Sweeps (`IMM`, `A^1..A^k`, `DET` Mahajan-Vinay)
(`CatalyticPower.DepthZeroSweep`)

Formalizes the zero-recursion multiplicative-depth-0 catalytic linear sweep:
  1. Backward sweep (`t = k down to 1`): `R[t] <- R[t] - Phi(t, R[t-1])`
  2. Base case (`t = 0`): `R[0] <- R[0] + v0`
  3. Forward sweep (`t = 1 up to k`): `R[t] <- R[t] + Phi(t, R[t-1])`
  4. Reverse restore sweep: restores EVERY dirty register `R[0..k]` exactly.

Instantiates this single master theorem cleanly for:
- Iterated matrix multiplication `IMM(A_1, ..., A_k)` and matrix powering `A^0..A^k`
  over ANY associative ring `NRing R` (including `Mat n (ModP m _)` for ALL `m >= 2`,
  with NO `p > r` restriction!).
- Matrix-Batched Mahajan-Vinay clow-sequence operator `phiMV A : Mat n K -> Mat n K`
  for division-free, characteristic-free `DET(A) mod m` and `charpoly(A) mod m`.

100% pure 7-bit ASCII. ZERO Mathlib.
-/

namespace CatalyticPower

universe u v

namespace DepthZeroSweep

/-- Update one slot of a register array `Fin m -> G`. -/
def updReg {G : Type v} {m : Nat} (R : Fin m -> G) (idx : Fin m) (val : G) : Fin m -> G :=
  fun i => if i = idx then val else R i

theorem updReg_same {G : Type v} {m : Nat} (R : Fin m -> G) (idx : Fin m) (val : G) :
    updReg R idx val idx = val := by
  unfold updReg; simp only [ite_true]

theorem updReg_ne {G : Type v} {m : Nat} (R : Fin m -> G) {i j : Fin m}
    (hne : Ne i j) (val : G) :
    updReg R j val i = R i := by
  unfold updReg; simp only [hne, ite_false]

/-- Iterative application of operators `Phi : Nat -> G -> G` starting from `v0`:
    `iterOp Phi v0 0 = v0`, `iterOp Phi v0 (t + 1) = Phi t (iterOp Phi v0 t)`. -/
def iterOp {G : Type v} (Phi : Nat -> G -> G) (v0 : G) : Nat -> G
  | 0 => v0
  | t + 1 => Phi t (iterOp Phi v0 t)

/-- Backward sweep over indices `t = 0..k-1` executed in reverse order `k-1, ..., 0`:
    `R[t+1] <- R[t+1] - Phi t (R[t])`. -/
def bwdSweep {G : Type v} [NRing G] (Phi : Nat -> G -> G) (k : Nat) :
    (m : Nat) -> m <= k -> (Fin (k + 1) -> G) -> (Fin (k + 1) -> G)
  | 0, _, R => R
  | m + 1, hm, R =>
    let idxPrev : Fin (k + 1) := Fin.mk m (Nat.lt_succ_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self m) hm))
    let idxCurr : Fin (k + 1) := Fin.mk (m + 1) (Nat.lt_succ_of_le hm)
    let R1 := updReg R idxCurr (R idxCurr + -(Phi m (R idxPrev)))
    bwdSweep Phi k m (Nat.le_of_succ_le hm) R1

theorem bwdSweep_spec {G : Type v} [NRing G] (Phi : Nat -> G -> G) (k : Nat) :
    forall (m : Nat) (hm : m <= k) (R0 : Fin (k + 1) -> G) (i : Fin (k + 1)),
      bwdSweep Phi k m hm R0 i =
        if 0 < i.val /\ i.val <= m then
          R0 i + -(Phi (i.val - 1) (R0 (Fin.mk (i.val - 1) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) i.isLt))))
        else
          R0 i := by
  intro m
  induction m with
  | zero =>
    intro hm R0 i
    unfold bwdSweep
    split
    . omega
    . rfl
  | succ t ih =>
    intro hm R0 i
    unfold bwdSweep
    dsimp only
    rw [ih (Nat.le_of_succ_le hm)]
    let idxCurr : Fin (k + 1) := Fin.mk (t + 1) (Nat.lt_succ_of_le hm)
    split
    . rename_i hle
      split
      . have hne1 : Ne i idxCurr := by
          intro hc; have hv : i.val = t + 1 := congrArg Fin.val hc; omega
        have hne2 : Ne (Fin.mk (i.val - 1) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) i.isLt) : Fin (k + 1)) idxCurr := by
          intro hc; have hv : i.val - 1 = t + 1 := congrArg Fin.val hc; omega
        rw [updReg_ne R0 hne1, updReg_ne R0 hne2]
      . omega
    . rename_i hnot
      split
      . rename_i hle2
        have heq : i.val = t + 1 := by omega
        have hi : i = idxCurr := Fin.ext heq
        subst hi
        rw [updReg_same]
        rfl
      . rename_i hnot2
        have hne1 : Ne i idxCurr := by
          intro hc; have hv : i.val = t + 1 := congrArg Fin.val hc; omega
        rw [updReg_ne R0 hne1]

/-- Forward sweep over `t = 0..m-1` in ascending order: `R[t+1] <- R[t+1] + Phi t (R[t])`. -/
def fwdSweep {G : Type v} [NRing G] (Phi : Nat -> G -> G) (k : Nat) :
    (m : Nat) -> m <= k -> (Fin (k + 1) -> G) -> (Fin (k + 1) -> G)
  | 0, _, R => R
  | m + 1, hm, R =>
    let R1 := fwdSweep Phi k m (Nat.le_of_succ_le hm) R
    let idxPrev : Fin (k + 1) := Fin.mk m (Nat.lt_succ_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self m) hm))
    let idxCurr : Fin (k + 1) := Fin.mk (m + 1) (Nat.lt_succ_of_le hm)
    updReg R1 idxCurr (R1 idxCurr + Phi m (R1 idxPrev))

/-- Complete forward computation pass (Steps 1, 2, 3):
    backward sweep -> add `v0` to slot `0` -> forward sweep. -/
def runDepth0Compute {G : Type v} [NRing G] (Phi : Nat -> G -> G) (k : Nat)
    (v0 : G) (R0 : Fin (k + 1) -> G) : Fin (k + 1) -> G :=
  let R1 := bwdSweep Phi k k (Nat.le_refl k) R0
  let R2 := updReg R1 (Fin.mk 0 (Nat.zero_lt_succ k)) (R1 (Fin.mk 0 (Nat.zero_lt_succ k)) + v0)
  fwdSweep Phi k k (Nat.le_refl k) R2

/-- Exact reverse pass (Step 4) restoring EVERY dirty register `R[0..k]` back to `R0`. -/
def runDepth0Restore {G : Type v} [NRing G] (Phi : Nat -> G -> G) (k : Nat)
    (v0 : G) (Rmid : Fin (k + 1) -> G) : Fin (k + 1) -> G :=
  let R3 := bwdSweep Phi k k (Nat.le_refl k) Rmid
  let R4 := updReg R3 (Fin.mk 0 (Nat.zero_lt_succ k)) (R3 (Fin.mk 0 (Nat.zero_lt_succ k)) + (-v0))
  fwdSweep Phi k k (Nat.le_refl k) R4

theorem fwdSweep_spec {G : Type v} [NRing G] (Phi : Nat -> G -> G)
    (hAdd : forall t x y, Phi t (x + y) = Phi t x + Phi t y)
    (k : Nat) (v0 : G) (R0 : Fin (k + 1) -> G) :
    forall (m : Nat) (hm : m <= k) (i : Fin (k + 1)),
      let R1 := bwdSweep Phi k k (Nat.le_refl k) R0
      let R2 := updReg R1 (Fin.mk 0 (Nat.zero_lt_succ k)) (R1 (Fin.mk 0 (Nat.zero_lt_succ k)) + v0)
      fwdSweep Phi k m hm R2 i =
        if i.val <= m then
          R0 i + iterOp Phi v0 i.val
        else
          R1 i := by
  intro m
  induction m with
  | zero =>
    intro hm i
    dsimp only [fwdSweep]
    split
    . rename_i h0
      have hival : i.val = 0 := Nat.eq_zero_of_le_zero h0
      have hi : i = Fin.mk 0 (Nat.zero_lt_succ k) := Fin.ext hival
      subst hi
      rw [updReg_same, bwdSweep_spec]
      split
      . omega
      . rfl
    . rename_i hgt
      have hne : Ne i (Fin.mk 0 (Nat.zero_lt_succ k)) := by
        intro hc; have hv : i.val = 0 := congrArg Fin.val hc; omega
      rw [updReg_ne _ hne]
  | succ t ih =>
    intro hm i
    dsimp only [fwdSweep]
    let idxPrev : Fin (k + 1) := Fin.mk t (Nat.lt_succ_of_lt (Nat.lt_of_lt_of_le (Nat.lt_succ_self t) hm))
    let idxCurr : Fin (k + 1) := Fin.mk (t + 1) (Nat.lt_succ_of_le hm)
    by_cases heq : i.val = t + 1
    . have hi : i = idxCurr := Fin.ext heq
      subst hi
      rw [updReg_same]
      split
      . have hprev := ih (Nat.le_of_succ_le hm) idxPrev
        have hcurr := ih (Nat.le_of_succ_le hm) idxCurr
        dsimp only at hprev hcurr
        have hle_t : idxPrev.val <= t := Nat.le_refl t
        have hgt_t : Not (idxCurr.val <= t) := Nat.not_succ_le_self t
        simp only [hle_t, ite_true] at hprev
        simp only [hgt_t, ite_false] at hcurr
        rw [hcurr, hprev, bwdSweep_spec]
        split
        . change (R0 idxCurr + -(Phi t (R0 idxPrev))) + Phi t (R0 idxPrev + iterOp Phi v0 t) =
                 R0 idxCurr + Phi t (iterOp Phi v0 t)
          rw [hAdd, NRing.add_assoc, <- NRing.add_assoc (-(Phi t (R0 idxPrev))),
              NRing.neg_add, NRing.zero_add]
        . rename_i hnot; exfalso; exact hnot (And.intro (Nat.zero_lt_succ t) hm)
      . rename_i hnot; exfalso; exact hnot (Nat.le_refl (t + 1))
    . have hne : Ne i idxCurr := by
        intro hc; have hv : i.val = t + 1 := congrArg Fin.val hc; exact heq hv
      rw [updReg_ne _ hne]
      have hih := ih (Nat.le_of_succ_le hm) i
      dsimp only at hih
      rw [hih]
      split
      . split
        . rfl
        . omega
      . split
        . omega
        . rfl

theorem iterOp_neg {G : Type v} [NRing G] (Phi : Nat -> G -> G)
    (hAdd : forall t x y, Phi t (x + y) = Phi t x + Phi t y)
    (v0 : G) (t : Nat) :
    iterOp Phi (-v0) t = -(iterOp Phi v0 t) := by
  have hNeg : forall s x, Phi s (-x) = -(Phi s x) := by
    intro s x
    apply NRing.neg_unique
    rw [<- hAdd, NRing.add_neg]
    apply NRing.add_left_cancel (a := Phi s 0)
    rw [<- hAdd, NRing.add_zero, NRing.add_zero]
  induction t with
  | zero => rfl
  | succ m ih =>
    simp only [iterOp, ih, hNeg]

/-- **THEOREM 3A (Multiplicative-Depth-0 Linear Sweep -- Exact Compute + Restore):**
    For ANY associative ring `G`, ANY sequence of additive operators `Phi : Nat -> G -> G`,
    ANY initial vector `v0 : G`, and ANY arbitrary dirty register array `R0 : Fin (k + 1) -> G`:
      1. Compute pass adds `iterOp Phi v0 t` to slot `t` for EVERY `t = 0..k` simultaneously.
      2. Restore pass restores EVERY dirty slot `t = 0..k` back to `R0 t` identically. -/
theorem depth0_linear_sweep_correct {G : Type v} [NRing G] (Phi : Nat -> G -> G)
    (hAdd : forall t x y, Phi t (x + y) = Phi t x + Phi t y)
    (k : Nat) (v0 : G) (R0 : Fin (k + 1) -> G) :
    (forall i : Fin (k + 1), runDepth0Compute Phi k v0 R0 i = R0 i + iterOp Phi v0 i.val) /\
    (runDepth0Restore Phi k v0 (runDepth0Compute Phi k v0 R0) = R0) := by
  have hComp : forall i : Fin (k + 1),
      runDepth0Compute Phi k v0 R0 i = R0 i + iterOp Phi v0 i.val := by
    intro i
    unfold runDepth0Compute
    have h := fwdSweep_spec Phi hAdd k v0 R0 k (Nat.le_refl k) i
    dsimp only at h
    have hle : i.val <= k := Nat.le_of_lt_succ i.isLt
    simp only [hle, ite_true] at h
    exact h
  refine And.intro hComp ?_
  funext i
  unfold runDepth0Restore
  have h2 := fwdSweep_spec Phi hAdd k (-v0) (runDepth0Compute Phi k v0 R0) k (Nat.le_refl k) i
  dsimp only at h2
  have hle : i.val <= k := Nat.le_of_lt_succ i.isLt
  simp only [hle, ite_true] at h2
  rw [h2, hComp i, iterOp_neg Phi hAdd v0 i.val,
      NRing.add_assoc, NRing.add_neg, NRing.add_zero]

-- ---------------------------------------------------------------------------
-- Instantiation 1: Depth-0 `IMM(A_1, ..., A_k)` and `A^0..A^k` over ANY `NRing`
-- ---------------------------------------------------------------------------

/-- Prefix product `A_{t-1} * ... * A_0` of an arbitrary matrix sequence `mats : Nat -> R`. -/
def immPrefix {R : Type v} [NRing R] (mats : Nat -> R) : Nat -> R
  | 0 => 1
  | t + 1 => mats t * immPrefix mats t

theorem depth0_imm_sweep_correct {R : Type v} [NRing R] (mats : Nat -> R)
    (k : Nat) (R0 : Fin (k + 1) -> R) :
    let Phi : Nat -> R -> R := fun t X => mats t * X
    (forall i : Fin (k + 1), runDepth0Compute Phi k 1 R0 i = R0 i + immPrefix mats i.val) /\
    (runDepth0Restore Phi k 1 (runDepth0Compute Phi k 1 R0) = R0) := by
  have hAdd : forall t (x y : R), mats t * (x + y) = mats t * x + mats t * y :=
    fun t x y => NRing.left_distrib (mats t) x y
  have hMain := depth0_linear_sweep_correct (fun t X => mats t * X) hAdd k 1 R0
  have hIter : forall t, iterOp (fun s X => mats s * X) 1 t = immPrefix mats t := by
    intro t
    induction t with
    | zero => rfl
    | succ m ih => simp only [iterOp, immPrefix, ih]
  refine And.intro ?_ hMain.2
  intro i
  rw [hMain.1 i, hIter i.val]

theorem depth0_pow_sweep_correct {R : Type v} [NRing R] (A : R)
    (k : Nat) (R0 : Fin (k + 1) -> R) :
    let Phi : Nat -> R -> R := fun _ X => X * A
    (forall i : Fin (k + 1), runDepth0Compute Phi k 1 R0 i = R0 i + NRing.npow A i.val) /\
    (runDepth0Restore Phi k 1 (runDepth0Compute Phi k 1 R0) = R0) := by
  have hAdd : forall (_ : Nat) (x y : R), (x + y) * A = x * A + y * A :=
    fun _ x y => NRing.right_distrib x y A
  have hMain := depth0_linear_sweep_correct (fun _ X => X * A) hAdd k 1 R0
  have hIter : forall t, iterOp (fun _ X => X * A) 1 t = NRing.npow A t := by
    intro t
    induction t with
    | zero => rfl
    | succ m ih => simp only [iterOp, NRing.npow, ih]
  refine And.intro ?_ hMain.2
  intro i
  rw [hMain.1 i, hIter i.val]

-- ---------------------------------------------------------------------------
-- Instantiation 2: Matrix-Batched Mahajan-Vinay Clow Operator `phiMV A`
-- ---------------------------------------------------------------------------

/-- Prefix sum of diagonal entries `sum_{r < h} Y r r` for `Y : Mat n K`. -/
def diagPrefixSum {n : Nat} {K : Type u} [CRing K] (Y : Mat n K) (h : Fin n) : K :=
  finSum (fun r : Fin n => if r.val < h.val then Y r r else 0)

/-- Matrix-Batched Mahajan-Vinay clow-sequence linear transition operator
    `phiMV A : Mat n K -> Mat n K` over ANY commutative ring `K` (division-free,
    characteristic-free, works over `ModP 2`, `ModP 6`, etc.). -/
def phiMV {n : Nat} {K : Type u} [CRing K] (A : Mat n K) (X : Mat n K) : Mat n K :=
  let Y := X * A
  fun h v =>
    if h.val < v.val then Y h v
    else if h.val = v.val then -(diagPrefixSum Y h)
    else 0

theorem diagPrefixSum_add {n : Nat} {K : Type u} [CRing K] (Y1 Y2 : Mat n K) (h : Fin n) :
    diagPrefixSum (Y1 + Y2) h = diagPrefixSum Y1 h + diagPrefixSum Y2 h := by
  unfold diagPrefixSum
  rw [<- finSum_add]
  apply finSum_congr
  intro r
  split
  . rfl
  . exact (NRing.add_zero (0 : K)).symm

theorem phiMV_add {n : Nat} {K : Type u} [CRing K] (A X1 X2 : Mat n K) :
    phiMV A (X1 + X2) = phiMV A X1 + phiMV A X2 := by
  funext h v
  change phiMV A (X1 + X2) h v = phiMV A X1 h v + phiMV A X2 h v
  have hdist : (X1 + X2) * A = X1 * A + X2 * A := NRing.right_distrib X1 X2 A
  unfold phiMV
  by_cases hlt : h.val < v.val
  . simp only [hlt, ite_true, hdist]
    rfl
  . simp only [hlt, ite_false, hdist]
    by_cases heq : h.val = v.val
    . simp only [heq, ite_true, diagPrefixSum_add, NRing.neg_add_rev]
    . simp only [heq, ite_false]
      exact (NRing.add_zero (0 : K)).symm

/-- **THEOREM 3B (Catalytic Depth-0 Mahajan-Vinay Clow Sweep Correctness):**
    Because `phiMV A` is strictly additive on ALL matrices (including full arbitrary
    dirty matrices with nonzero lower triangles!), the multiplicative-depth-0 catalytic
    sweep computes EVERY Mahajan-Vinay clow layer `iterOp (fun _ => phiMV A) I_n L`
    over ANY `CRing K` and restores ALL dirty matrix registers identically. -/
theorem depth0_mahajan_vinay_sweep_correct {n : Nat} {K : Type u} [CRing K]
    (A : Mat n K) (k : Nat) (R0 : Fin (k + 1) -> Mat n K) :
    let Phi : Nat -> Mat n K -> Mat n K := fun _ X => phiMV A X
    (forall i : Fin (k + 1),
      runDepth0Compute Phi k (1 : Mat n K) R0 i =
        R0 i + iterOp Phi (1 : Mat n K) i.val) /\
    (runDepth0Restore Phi k (1 : Mat n K)
      (runDepth0Compute Phi k (1 : Mat n K) R0) = R0) :=
  depth0_linear_sweep_correct (fun _ X => phiMV A X) (fun _ => phiMV_add A) k 1 R0

end DepthZeroSweep

end CatalyticPower
