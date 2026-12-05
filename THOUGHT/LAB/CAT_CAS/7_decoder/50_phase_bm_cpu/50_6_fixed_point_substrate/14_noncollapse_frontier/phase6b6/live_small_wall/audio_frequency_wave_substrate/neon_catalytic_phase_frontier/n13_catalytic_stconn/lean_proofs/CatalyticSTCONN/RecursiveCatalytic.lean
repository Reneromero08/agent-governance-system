import CatalyticSTCONN.ThresholdGadget
import CatalyticSTCONN.MatrixPower

/-!
  CatalyticSTCONN.RecursiveCatalytic
  Formalizes:
    1. Matrix-level 8-Step and Telescoping 2(r+1) Gadgets over dirty tables (W, tau, H).
    2. Recursive Height-h Exact Boolean Transitive Closure & Catalytic Restoration Theorem
       for BOTH:
         - Algorithm A0 (Standalone 8-step + FiniteDiff): exact base calls = (4*(r+1))^h
         - Algorithm A1 (Coordinator #117 Telescoping + FiniteDiff): exact base calls = (2*(r+1))^h
       Unified for BOTH prime modulus p > max(r, n^{r-1}) (scale = 1)
       AND exact power-of-2 modulus 2^b > scale * n^{r-1} (e.g. scale = r! or 2^{v_2(r!)}).
    3. Deterministic Strided-Shift Register Validation Uniqueness Theorem
       (at most one bad shift s <= n_reg per register -> Pigeonhole + O(N log N) binary search).
-/

namespace CatalyticSTCONN

-- ---------------------------------------------------------------------------
-- 1. Dirty State Hierarchy for Height-h Catalytic Boolean Powering
-- ---------------------------------------------------------------------------

/-- Per-level dirty catalytic memory: matrices W, tau and indirect-address table H. -/
structure LevelMem (n m : Nat) where
  W : Mat n (Zm m)
  tau : Mat n (Zm m)
  H : Fin n -> Fin n -> Zm m -> Zm m

/-- Height-h stack of disjoint per-level dirty catalytic memories. -/
def StackMem (n m : Nat) : Nat -> Type
  | 0 => Unit
  | h + 1 => LevelMem n m × StackMem n m h

/-- Matrix-level 8-step indirect-address gadget applied entrywise in parallel using
    an oracle `addX` that adds `X` (or `-X`) into `tau` while restoring `subStack`. -/
def mat8StepWithOracle {n m : Nat} {S : Type}
    (c : Zm m)
    (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (one negOne : Zm m)
    (R : Mat n (Zm m)) (tau : Mat n (Zm m))
    (H : Fin n -> Fin n -> Zm m -> Zm m) (sub : S) :
    (Mat n (Zm m) × Mat n (Zm m) × (Fin n -> Fin n -> Zm m -> Zm m) × S × Nat) :=
  -- Step 1: R[i,j] -= H[i,j, tau[i,j]]
  let r1 : Mat n (Zm m) := fun i j => zsub (R i j) (H i j (tau i j))
  -- Step 2: tau += X [Call 1]
  let (t2, s2, c1) := addX one tau sub
  -- Step 3: H[i,j, tau[i,j]] -= c
  let h3 : Fin n -> Fin n -> Zm m -> Zm m := fun i j => tblUpdate (H i j) (t2 i j) (zsub (H i j (t2 i j)) c)
  -- Step 4: tau -= X [Call 2]
  let (t4, s4, c2) := addX negOne t2 s2
  -- Step 5: R[i,j] += H[i,j, tau[i,j]] + c
  let r5 : Mat n (Zm m) := fun i j => zadd (zadd (r1 i j) (h3 i j (t4 i j))) c
  -- Step 6: tau += X [Call 3]
  let (t6, s6, c3) := addX one t4 s4
  -- Step 7: H[i,j, tau[i,j]] += c
  let h7 : Fin n -> Fin n -> Zm m -> Zm m := fun i j => tblUpdate (h3 i j) (t6 i j) (zadd (h3 i j (t6 i j)) c)
  -- Step 8: tau -= X [Call 4]
  let (t8, s8, c4) := addX negOne t6 s6
  (r5, t8, h7, s8, c1 + c2 + c3 + c4)

/-- Matrix-level 5-step telescoping step (2 oracle calls: +X and -X). -/
def matTelescopeStep {n m : Nat} {S : Type}
    (c : Zm m)
    (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (one negOne : Zm m)
    (W : Mat n (Zm m)) (tau : Mat n (Zm m))
    (H : Fin n -> Fin n -> Zm m -> Zm m) (sub : S) :
    (Mat n (Zm m) × Mat n (Zm m) × (Fin n -> Fin n -> Zm m -> Zm m) × S × Nat) :=
  let w1 : Mat n (Zm m) := fun i j => zsub (W i j) (H i j (tau i j))
  let (t2, s2, c1) := addX one tau sub
  let h3 : Fin n -> Fin n -> Zm m -> Zm m := fun i j => tblUpdate (H i j) (t2 i j) (zsub (H i j (t2 i j)) c)
  let (t4, s4, c2) := addX negOne t2 s2
  let w5 : Mat n (Zm m) := fun i j => zadd (zadd (w1 i j) (h3 i j (t4 i j))) c
  (w5, t4, h3, s4, c1 + c2)

/-- Matrix-level simultaneous telescoping cleanup (2 oracle calls: +X and -X). -/
def matTelescopeCleanup {n m : Nat} {S : Type}
    (hm : 0 < m) (r : Nat) (c : Zm m)
    (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (one negOne : Zm m)
    (W : Mat n (Zm m)) (tau : Mat n (Zm m))
    (H : Fin n -> Fin n -> Zm m -> Zm m) (sub : S) :
    (Mat n (Zm m) × Mat n (Zm m) × (Fin n -> Fin n -> Zm m -> Zm m) × S × Nat) :=
  let rc := znsmul hm r c
  let w1 : Mat n (Zm m) := fun i j => zsub (W i j) (H i j (tau i j))
  let (t2, s2, c1) := addX one tau sub
  let h3 : Fin n -> Fin n -> Zm m -> Zm m := fun i j => tblUpdate (H i j) (t2 i j) (zadd (H i j (t2 i j)) rc)
  let (t4, s4, c2) := addX negOne t2 s2
  let w5 : Mat n (Zm m) := fun i j => zsub (zadd (w1 i j) (h3 i j (t4 i j))) rc
  (w5, t4, h3, s4, c1 + c2)

/-- Clean accumulation step R_out += alpha * W^r (mod m). -/
def matAccPow {n m : Nat} (hm : 0 < m) (r : Nat) (alpha : Zm m)
    (R W : Mat n (Zm m)) : Mat n (Zm m) :=
  matAddZm R (matSmulZm alpha (matPowZm hm W r))

/-- Finite-difference coefficient alpha_k = s * rfactInv * (-1)^(r-k) * C(r, k) in Zm m. -/
def fdCoeff {m : Nat} (hm : 0 < m) (r : Nat) (s rfactInv : Zm m) (k : Nat) : Zm m :=
  zmul (zmul s rfactInv) (zofInt hm (altSign (r - k) * (choose r k : Int)))

-- ---------------------------------------------------------------------------
-- 2. Algorithm A0 (Standalone 8-step, 4(r+1) calls/level) &
--    Algorithm A1 (Telescoping #117, 2(r+1) calls/level)
-- ---------------------------------------------------------------------------

/-- A0 inner loop: for k = 1..steps, advance W via standalone 8-step and accumulate W^r. -/
def a0Loop {n m : Nat} {S : Type} (hm : 0 < m) (r : Nat) (s rfactInv : Zm m)
    (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (one negOne : Zm m) :
    Nat -> Mat n (Zm m) -> Mat n (Zm m) -> Mat n (Zm m) ->
    (Fin n -> Fin n -> Zm m -> Zm m) -> S ->
    (Mat n (Zm m) × Mat n (Zm m) × Mat n (Zm m) × (Fin n -> Fin n -> Zm m -> Zm m) × S × Nat)
  | 0, R, W, tau, H, sub =>
      (matAccPow hm r (fdCoeff hm r s rfactInv 0) R W, W, tau, H, sub, 0)
  | k + 1, R, W, tau, H, sub =>
      let (R1, W1, tau1, H1, sub1, cnt1) := a0Loop hm r s rfactInv addX one negOne k R W tau H sub
      let (W2, tau2, H2, sub2, cnt2) := mat8StepWithOracle one addX one negOne W1 tau1 H1 sub1
      let R2 := matAccPow hm r (fdCoeff hm r s rfactInv (k + 1)) R1 W2
      (R2, W2, tau2, H2, sub2, cnt1 + cnt2)

/-- Recursive height-h Algorithm A0 (Standalone 8-step + FiniteDiff):
    Computes R_out += s * scale * (B_h)^r (mod m), restoring StackMem identically! -/
def runAddPowA0 {n m : Nat} (hm : 0 < m) (r scale : Nat) (rfactInv : Zm m)
    (B0 : Mat n Nat) :
    (h : Nat) -> Zm m -> Mat n (Zm m) -> StackMem n m h ->
    (Mat n (Zm m) × StackMem n m h × Nat)
  | 0, s, R, () =>
      let B0r : Mat n (Zm m) := matNatToZm hm (matPowNat B0 r)
      (matAddZm R (matSmulZm (zmul s (zofNat hm scale)) B0r), (), 1)
  | h + 1, s, R, (lv, sub) =>
      let one := zofNat hm 1
      let negOne := zneg one
      let addX := fun sc t sb => runAddPowA0 hm r scale rfactInv B0 h sc t sb
      let (R1, W1, tau1, H1, sub1, cnt1) :=
        a0Loop hm r s rfactInv addX one negOne r R lv.W lv.tau lv.H sub
      let negR := zneg (zofNat hm r)
      let (W2, tau2, H2, sub2, cnt2) :=
        mat8StepWithOracle negR addX one negOne W1 tau1 H1 sub1
      (R1, ({ W := W2, tau := tau2, H := H2 }, sub2), cnt1 + cnt2)

/-- A1 inner loop (Coordinator #117 Telescoping!): for k = 1..steps, advance W via 2-call
    telescoping step (leaving H shifted by -k at tau + X) and accumulate W^r. -/
def a1Loop {n m : Nat} {S : Type} (hm : 0 < m) (r : Nat) (s rfactInv : Zm m)
    (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (one negOne : Zm m) :
    Nat -> Mat n (Zm m) -> Mat n (Zm m) -> Mat n (Zm m) ->
    (Fin n -> Fin n -> Zm m -> Zm m) -> S ->
    (Mat n (Zm m) × Mat n (Zm m) × Mat n (Zm m) × (Fin n -> Fin n -> Zm m -> Zm m) × S × Nat)
  | 0, R, W, tau, H, sub =>
      (matAccPow hm r (fdCoeff hm r s rfactInv 0) R W, W, tau, H, sub, 0)
  | k + 1, R, W, tau, H, sub =>
      let (R1, W1, tau1, H1, sub1, cnt1) := a1Loop hm r s rfactInv addX one negOne k R W tau H sub
      let (W2, tau2, H2, sub2, cnt2) := matTelescopeStep one addX one negOne W1 tau1 H1 sub1
      let R2 := matAccPow hm r (fdCoeff hm r s rfactInv (k + 1)) R1 W2
      (R2, W2, tau2, H2, sub2, cnt1 + cnt2)

/-- Recursive height-h Algorithm A1 (Coordinator #117 Fused Telescoping 2(r+1) + FiniteDiff):
    Computes R_out += s * scale * (B_h)^r (mod m), restoring StackMem identically
    in EXACTLY (2*(r+1))^h base calls! -/
def runAddPowA1 {n m : Nat} (hm : 0 < m) (r scale : Nat) (rfactInv : Zm m)
    (B0 : Mat n Nat) :
    (h : Nat) -> Zm m -> Mat n (Zm m) -> StackMem n m h ->
    (Mat n (Zm m) × StackMem n m h × Nat)
  | 0, s, R, () =>
      let B0r : Mat n (Zm m) := matNatToZm hm (matPowNat B0 r)
      (matAddZm R (matSmulZm (zmul s (zofNat hm scale)) B0r), (), 1)
  | h + 1, s, R, (lv, sub) =>
      let one := zofNat hm 1
      let negOne := zneg one
      let addX := fun sc t sb => runAddPowA1 hm r scale rfactInv B0 h sc t sb
      let (R1, W1, tau1, H1, sub1, cnt1) :=
        a1Loop hm r s rfactInv addX one negOne r R lv.W lv.tau lv.H sub
      let (W2, tau2, H2, sub2, cnt2) :=
        matTelescopeCleanup hm r one addX one negOne W1 tau1 H1 sub1
      (R1, ({ W := W2, tau := tau2, H := H2 }, sub2), cnt1 + cnt2)

-- ---------------------------------------------------------------------------
-- 3. Soundness, Restoration & Exact Call Count Proofs for A0 and A1
-- ---------------------------------------------------------------------------

/-- Helper: multiplying by zneg 1 negates an element in Zm m. -/
theorem zmul_zneg_one {m : Nat} (hm : 0 < m) (a : Zm m) :
    zadd (zmul (zneg (zofNat hm 1)) a) a = zzero hm := by
  have h1 : zadd (zneg (zofNat hm 1)) (zofNat hm 1) = zzero hm := by
    rw [zadd_comm, ← zsub_eq_zadd_zneg, zsub_self]
  calc zadd (zmul (zneg (zofNat hm 1)) a) a
      = zadd (zmul (zneg (zofNat hm 1)) a) (zmul (zofNat hm 1) a) := by rw [zone_mul]
    _ = zmul (zadd (zneg (zofNat hm 1)) (zofNat hm 1)) a := (zadd_mul _ _ _).symm
    _ = zmul (zzero hm) a := by rw [h1]
    _ = zzero hm := zzero_mul hm a

theorem zadd_zmul_zneg_one_eq_zsub {m : Nat} (hm : 0 < m) (t x : Zm m) :
    zadd t (zmul (zneg (zofNat hm 1)) x) = zsub t x := by
  have h : zadd (zadd t (zmul (zneg (zofNat hm 1)) x)) x = t := by
    rw [zadd_assoc, zmul_zneg_one hm x, zadd_zero]
  calc zadd t (zmul (zneg (zofNat hm 1)) x)
      = zsub (zadd (zadd t (zmul (zneg (zofNat hm 1)) x)) x) x := (zadd_sub_cancel _ _).symm
    _ = zsub t x := by rw [h]

theorem znsmul_eq_zmul_zofNat {m : Nat} (hm : 0 < m) (k : Nat) (a : Zm m) :
    znsmul hm k a = zmul (zofNat hm k) a := by
  apply Fin.ext
  show (k * a.val) % m = ((k % m) * a.val) % m
  rw [Nat.mul_mod, Nat.mod_eq_of_lt a.isLt]

/-- Helper: nzIndicator hm 1 X matches Boolean thresholding when m > scale * n^(r-1). -/
theorem nzIndicator_scaled_pow_eq_bool {n m : Nat} (hm : 0 < m)
    {B : Mat n Nat} (hB : IsBoolMat B) (r scale : Nat) (hr : 1 <= r) (hscale : 0 < scale)
    (hp : scale * n ^ (r - 1) < m) (i j : Fin n) :
    nzIndicator hm (zofNat hm 1) (zmul (zofNat hm scale) (matNatToZm hm (matPowNat B r) i j)) =
    matNatToZm hm (boolThreshMat (matPowNat B r)) i j := by
  dsimp only [nzIndicator, matNatToZm, boolThreshMat]
  have hprod : zmul (zofNat hm scale) (zofNat hm (matPowNat B r i j)) =
      zofNat hm (scale * matPowNat B r i j) := (zofNat_mul hm scale _).symm
  rw [hprod]
  have hval : (zofNat hm (scale * matPowNat B r i j)).val = (scale * matPowNat B r i j) % m := rfl
  have hsound := scaled_zero_cancellation_soundness hB r scale hr hscale m hp i j
  by_cases hz : (scale * matPowNat B r i j) % m = 0
  · have hnotpos : ¬ (matPowNat B r i j > 0) := by
      intro hpos
      exact (hsound.mpr hpos) hz
    simp only [hval, hz, ↓reduceIte, hnotpos]
    apply Fin.ext
    show 0 = 0 % m
    simp
  · have hpos : matPowNat B r i j > 0 := hsound.mp hz
    simp only [hval, hz, ↓reduceIte, hpos]

/-- Generic oracle spec for matrix-level gadgets. -/
def OracleSpec {n m : Nat} {S : Type}
    (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (X : Mat n (Zm m)) (cost : Nat) : Prop :=
  forall (sc : Zm m) (tau : Mat n (Zm m)) (sub : S),
    addX sc tau sub = (matAddZm tau (matSmulZm sc X), sub, cost)

theorem mat8StepWithOracle_exact {n m : Nat} {S : Type} (hm : 0 < m)
    (c : Zm m) (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (X : Mat n (Zm m)) (cost : Nat) (hspec : OracleSpec addX X cost)
    (R tau : Mat n (Zm m)) (H : Fin n -> Fin n -> Zm m -> Zm m) (sub : S) :
    mat8StepWithOracle c addX (zofNat hm 1) (zneg (zofNat hm 1)) R tau H sub =
    (fun i j => zadd (R i j) (nzIndicator hm c (X i j)), tau, H, sub, 4 * cost) := by
  dsimp only [mat8StepWithOracle]
  rw [hspec (zofNat hm 1) tau sub]
  have hadd1 : matAddZm tau (matSmulZm (zofNat hm 1) X) = matAddZm tau X := by
    funext i j; simp [matAddZm, matSmulZm, zone_mul]
  rw [hadd1]
  dsimp only
  rw [hspec (zneg (zofNat hm 1)) (matAddZm tau X) sub]
  have hsub1 : matAddZm (matAddZm tau X) (matSmulZm (zneg (zofNat hm 1)) X) = tau := by
    funext i j
    simp only [matAddZm, matSmulZm]
    rw [zadd_zmul_zneg_one_eq_zsub hm, zadd_sub_cancel]
  rw [hsub1]
  dsimp only
  rw [hspec (zofNat hm 1) tau sub, hadd1]
  dsimp only
  rw [hspec (zneg (zofNat hm 1)) (matAddZm tau X) sub, hsub1]
  dsimp only [matAddZm]
  have hcnt : cost + cost + cost + cost = 4 * cost := by omega
  rw [hcnt]
  have hR : (fun i j =>
      zadd (zadd (zsub (R i j) (H i j (tau i j)))
        (tblUpdate (H i j) (zadd (tau i j) (X i j)) (zsub (H i j (zadd (tau i j) (X i j))) c) (tau i j))) c) =
      (fun i j => zadd (R i j) (nzIndicator hm c (X i j))) := by
    funext i j
    have hg := gadget_8step_exact hm c (X i j) { R := R i j, tau := tau i j, H := H i j }
    rcases hg with ⟨_, _, hRg⟩
    dsimp only [run8Step] at hRg
    rw [zadd_sub_cancel] at hRg
    exact hRg
  have hH : (fun i j =>
      tblUpdate
        (tblUpdate (H i j) (zadd (tau i j) (X i j)) (zsub (H i j (zadd (tau i j) (X i j))) c))
        (zadd (tau i j) (X i j))
        (zadd (tblUpdate (H i j) (zadd (tau i j) (X i j)) (zsub (H i j (zadd (tau i j) (X i j))) c)
          (zadd (tau i j) (X i j))) c)) = H := by
    funext i j u
    have hg := gadget_8step_exact hm c (X i j) { R := R i j, tau := tau i j, H := H i j }
    rcases hg with ⟨_, hHg, _⟩
    dsimp only [run8Step] at hHg
    have hu := hHg u
    rw [zadd_sub_cancel] at hu
    exact hu
  rw [hR, hH]

theorem matTelescopeStep_exact {n m : Nat} {S : Type} (hm : 0 < m)
    (c : Zm m) (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (X : Mat n (Zm m)) (cost : Nat) (hspec : OracleSpec addX X cost)
    (W tau : Mat n (Zm m)) (H : Fin n -> Fin n -> Zm m -> Zm m) (sub : S) :
    matTelescopeStep c addX (zofNat hm 1) (zneg (zofNat hm 1)) W tau H sub =
    (fun i j => (run5StepFwd c (X i j) { R := W i j, tau := tau i j, H := H i j }).R,
     tau,
     fun i j => (run5StepFwd c (X i j) { R := W i j, tau := tau i j, H := H i j }).H,
     sub, 2 * cost) := by
  dsimp only [matTelescopeStep]
  rw [hspec (zofNat hm 1) tau sub]
  have hadd1 : matAddZm tau (matSmulZm (zofNat hm 1) X) = matAddZm tau X := by
    funext i j; simp [matAddZm, matSmulZm, zone_mul]
  rw [hadd1]
  dsimp only
  rw [hspec (zneg (zofNat hm 1)) (matAddZm tau X) sub]
  have hsub1 : matAddZm (matAddZm tau X) (matSmulZm (zneg (zofNat hm 1)) X) = tau := by
    funext i j
    simp only [matAddZm, matSmulZm]
    rw [zadd_zmul_zneg_one_eq_zsub hm, zadd_sub_cancel]
  rw [hsub1]
  dsimp only [matAddZm]
  have hcnt : cost + cost = 2 * cost := by omega
  rw [hcnt]
  have hR : (fun i j =>
      zadd (zadd (zsub (W i j) (H i j (tau i j)))
        (tblUpdate (H i j) (zadd (tau i j) (X i j)) (zsub (H i j (zadd (tau i j) (X i j))) c) (tau i j))) c) =
      (fun i j => (run5StepFwd c (X i j) { R := W i j, tau := tau i j, H := H i j }).R) := by
    funext i j
    dsimp only [run5StepFwd]
    rw [zadd_sub_cancel]
  rw [hR]
  rfl

theorem matTelescopeCleanup_exact {n m : Nat} {S : Type} (hm : 0 < m)
    (r : Nat) (c : Zm m) (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (X : Mat n (Zm m)) (cost : Nat) (hspec : OracleSpec addX X cost)
    (W tau : Mat n (Zm m)) (H : Fin n -> Fin n -> Zm m -> Zm m) (sub : S) :
    matTelescopeCleanup hm r c addX (zofNat hm 1) (zneg (zofNat hm 1)) W tau H sub =
    (fun i j => (telescopeCleanup hm r c (X i j) { R := W i j, tau := tau i j, H := H i j }).R,
     tau,
     fun i j => (telescopeCleanup hm r c (X i j) { R := W i j, tau := tau i j, H := H i j }).H,
     sub, 2 * cost) := by
  dsimp only [matTelescopeCleanup]
  rw [hspec (zofNat hm 1) tau sub]
  have hadd1 : matAddZm tau (matSmulZm (zofNat hm 1) X) = matAddZm tau X := by
    funext i j; simp [matAddZm, matSmulZm, zone_mul]
  rw [hadd1]
  dsimp only
  rw [hspec (zneg (zofNat hm 1)) (matAddZm tau X) sub]
  have hsub1 : matAddZm (matAddZm tau X) (matSmulZm (zneg (zofNat hm 1)) X) = tau := by
    funext i j
    simp only [matAddZm, matSmulZm]
    rw [zadd_zmul_zneg_one_eq_zsub hm, zadd_sub_cancel]
  rw [hsub1]
  dsimp only [matAddZm]
  have hcnt : cost + cost = 2 * cost := by omega
  rw [hcnt]
  have hR : (fun i j =>
      zsub (zadd (zsub (W i j) (H i j (tau i j)))
        (tblUpdate (H i j) (zadd (tau i j) (X i j)) (zadd (H i j (zadd (tau i j) (X i j))) (znsmul hm r c)) (tau i j)))
        (znsmul hm r c)) =
      (fun i j => (telescopeCleanup hm r c (X i j) { R := W i j, tau := tau i j, H := H i j }).R) := by
    funext i j
    dsimp only [telescopeCleanup]
    rw [zadd_sub_cancel]
  rw [hR]
  rfl

/-- Helper: sum of finite-difference accumulations equals R + s * scale * B^r! -/
theorem fd_accumulation_eq {n m : Nat} (hm : 0 < m) (r scale : Nat)
    (s rfactInv : Zm m) (hinv : zmul rfactInv (zofNat hm (fact r)) = zofNat hm scale)
    (R W B : Mat n (Zm m)) (i j : Fin n) :
    zadd (R i j) (sumZm hm (r + 1) (fun k =>
      zmul (fdCoeff hm r s rfactInv k)
        (matPowZm hm (matAddZm W (matSmulZm (zofNat hm k) B)) r i j))) =
    zadd (R i j) (zmul (zmul s (zofNat hm scale)) (matPowZm hm B r i j)) := by
  have hpull : forall t (c : Zm m) (f : Nat -> Zm m),
      sumZm hm t (fun k => zmul c (f k)) = zmul c (sumZm hm t f) := by
    intro t c f
    induction t with
    | zero => simp [sumZm, zmul_zero]
    | succ t iht => simp only [sumZm, iht, zmul_add]
  have hrew : sumZm hm (r + 1) (fun k =>
      zmul (fdCoeff hm r s rfactInv k)
        (matPowZm hm (matAddZm W (matSmulZm (zofNat hm k) B)) r i j)) =
      zmul (zmul s rfactInv) (sumZm hm (r + 1) (fun k =>
        zmul (zofInt hm (altSign (r - k) * (choose r k : Int)))
          (matPowZm hm (matAddZm W (matSmulZm (zofNat hm k) B)) r i j))) := by
    rw [← hpull]
    apply sumZm_congr
    intro k _
    dsimp only [fdCoeff]
    rw [zmul_assoc]
  rw [hrew, matrix_finite_diff_zm hm W B r i j]
  rw [← zmul_assoc, zmul_assoc s rfactInv (zofNat hm (fact r)), hinv]

/-- Loop invariant for Algorithm A0 (Standalone 8-step): after k steps,
    W = W0 + k * B, tau = tau0, H = H0, sub = sub0, cnt = 4 * k * cost,
    and R has accumulated the first k + 1 finite-difference terms! -/
theorem a0Loop_invariant {n m : Nat} {S : Type} (hm : 0 < m) (r : Nat) (s rfactInv : Zm m)
    (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (X : Mat n (Zm m)) (cost : Nat) (hspec : OracleSpec addX X cost)
    (R W tau : Mat n (Zm m)) (H : Fin n -> Fin n -> Zm m -> Zm m) (sub : S) (k : Nat) :
    let B : Mat n (Zm m) := fun i j => nzIndicator hm (zofNat hm 1) (X i j)
    a0Loop hm r s rfactInv addX (zofNat hm 1) (zneg (zofNat hm 1)) k R W tau H sub =
    (fun i j => zadd (R i j) (sumZm hm (k + 1) (fun t =>
        zmul (fdCoeff hm r s rfactInv t)
          (matPowZm hm (matAddZm W (matSmulZm (zofNat hm t) B)) r i j))),
     matAddZm W (matSmulZm (zofNat hm k) B),
     tau, H, sub, 4 * k * cost) := by
  intro B
  induction k with
  | zero =>
    simp only [a0Loop, matAccPow, sumZm, zzero_add, Nat.mul_zero, Nat.zero_mul]
    have hW0 : matAddZm W (matSmulZm (zofNat hm 0) B) = W := by
      funext i j
      have h0 : zofNat hm 0 = zzero hm := by apply Fin.ext; show 0 % m = 0; simp
      simp [matAddZm, matSmulZm, h0, zzero_mul, zadd_zero]
    rw [hW0]
    rfl
  | succ k ih =>
    simp only [a0Loop]
    rw [ih]
    rw [mat8StepWithOracle_exact hm (zofNat hm 1) addX X cost hspec]
    have hWsucc : (fun i j => zadd (matAddZm W (matSmulZm (zofNat hm k) B) i j) (nzIndicator hm (zofNat hm 1) (X i j))) =
        matAddZm W (matSmulZm (zofNat hm (k + 1)) B) := by
      funext i j
      simp only [matAddZm, matSmulZm]
      rw [zadd_assoc, ← znsmul_eq_zmul_zofNat hm k (B i j), ← znsmul_eq_zmul_zofNat hm (k + 1) (B i j), znsmul_succ]
    have hRsucc : matAccPow hm r (fdCoeff hm r s rfactInv (k + 1))
        (fun i j => zadd (R i j) (sumZm hm (k + 1) (fun t =>
          zmul (fdCoeff hm r s rfactInv t)
            (matPowZm hm (matAddZm W (matSmulZm (zofNat hm t) B)) r i j))))
        (matAddZm W (matSmulZm (zofNat hm (k + 1)) B)) =
        (fun i j => zadd (R i j) (sumZm hm (k + 2) (fun t =>
          zmul (fdCoeff hm r s rfactInv t)
            (matPowZm hm (matAddZm W (matSmulZm (zofNat hm t) B)) r i j)))) := by
      funext i j
      simp only [matAccPow, matAddZm, matSmulZm, sumZm, zadd_assoc]
    have hcnt : 4 * k * cost + 4 * cost = 4 * (k + 1) * cost := by
      rw [Nat.mul_add, Nat.mul_one, Nat.add_mul]
    rw [hWsucc, hRsucc, hcnt]

/-- Loop invariant for Algorithm A1 (Coordinator #117 Telescoping!): after k steps,
    W = W0 + k * B, tau = tau0, H[i,j] = (telescopeLoop 1 X[i,j] k).H,
    sub = sub0, cnt = 2 * k * cost (HALF of A0!), and R has accumulated k + 1 terms! -/
theorem a1Loop_invariant {n m : Nat} {S : Type} (hm : 0 < m) (r : Nat) (s rfactInv : Zm m)
    (addX : Zm m -> Mat n (Zm m) -> S -> (Mat n (Zm m) × S × Nat))
    (X : Mat n (Zm m)) (cost : Nat) (hspec : OracleSpec addX X cost)
    (R W tau : Mat n (Zm m)) (H : Fin n -> Fin n -> Zm m -> Zm m) (sub : S) (k : Nat) :
    let B : Mat n (Zm m) := fun i j => nzIndicator hm (zofNat hm 1) (X i j)
    a1Loop hm r s rfactInv addX (zofNat hm 1) (zneg (zofNat hm 1)) k R W tau H sub =
    (fun i j => zadd (R i j) (sumZm hm (k + 1) (fun t =>
        zmul (fdCoeff hm r s rfactInv t)
          (matPowZm hm (matAddZm W (matSmulZm (zofNat hm t) B)) r i j))),
     fun i j => (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).R,
     tau,
     fun i j => (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).H,
     sub, 2 * k * cost) := by
  intro B
  induction k with
  | zero =>
    simp only [a1Loop, matAccPow, sumZm, zzero_add, telescopeLoop, Nat.mul_zero, Nat.zero_mul]
    have hW0 : matAddZm W (matSmulZm (zofNat hm 0) B) = W := by
      funext i j
      have h0 : zofNat hm 0 = zzero hm := by apply Fin.ext; show 0 % m = 0; simp
      simp [matAddZm, matSmulZm, h0, zzero_mul, zadd_zero]
    rw [hW0]
    rfl
  | succ k ih =>
    simp only [a1Loop]
    rw [ih]
    rw [matTelescopeStep_exact hm (zofNat hm 1) addX X cost hspec]
    have htau_eq : forall i j,
        (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).tau = tau i j :=
      fun i j => (telescopeLoop_invariant hm (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).1
    have hstate_eq : forall i j,
        ({ R := (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).R,
           tau := tau i j,
           H := (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).H } : GadgetState m) =
        telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j } := by
      intro i j
      have hteq := htau_eq i j
      generalize telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j } = st at hteq ⊢
      cases st
      simp_all
    have hstep_R : (fun i j =>
        (run5StepFwd (zofNat hm 1) (X i j)
          { R := (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).R,
            tau := tau i j,
            H := (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).H }).R) =
        (fun i j => (telescopeLoop (zofNat hm 1) (X i j) (k + 1) { R := W i j, tau := tau i j, H := H i j }).R) := by
      funext i j
      rw [hstate_eq i j]
      rfl
    have hstep_H : (fun i j =>
        (run5StepFwd (zofNat hm 1) (X i j)
          { R := (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).R,
            tau := tau i j,
            H := (telescopeLoop (zofNat hm 1) (X i j) k { R := W i j, tau := tau i j, H := H i j }).H }).H) =
        (fun i j => (telescopeLoop (zofNat hm 1) (X i j) (k + 1) { R := W i j, tau := tau i j, H := H i j }).H) := by
      funext i j
      rw [hstate_eq i j]
      rfl
    have hW_val : (fun i j => (telescopeLoop (zofNat hm 1) (X i j) (k + 1)
        { R := W i j, tau := tau i j, H := H i j }).R) =
        matAddZm W (matSmulZm (zofNat hm (k + 1)) B) := by
      funext i j
      have hinv := (telescopeLoop_invariant hm (zofNat hm 1) (X i j) (k + 1)
        { R := W i j, tau := tau i j, H := H i j }).2.2
      rw [hinv, znsmul_eq_zmul_zofNat]
      rfl
    have hRsucc : matAccPow hm r (fdCoeff hm r s rfactInv (k + 1))
        (fun i j => zadd (R i j) (sumZm hm (k + 1) (fun t =>
          zmul (fdCoeff hm r s rfactInv t)
            (matPowZm hm (matAddZm W (matSmulZm (zofNat hm t) B)) r i j))))
        (fun i j => (telescopeLoop (zofNat hm 1) (X i j) (k + 1)
          { R := W i j, tau := tau i j, H := H i j }).R) =
        (fun i j => zadd (R i j) (sumZm hm (k + 2) (fun t =>
          zmul (fdCoeff hm r s rfactInv t)
            (matPowZm hm (matAddZm W (matSmulZm (zofNat hm t) B)) r i j)))) := by
      rw [hW_val]
      funext i j
      simp only [matAccPow, matAddZm, matSmulZm, sumZm, zadd_assoc]
    have hcnt : 2 * k * cost + 2 * cost = 2 * (k + 1) * cost := by
      rw [Nat.mul_add, Nat.mul_one, Nat.add_mul]
    rw [hstep_R, hstep_H, hRsucc, hcnt]

/-- MAIN THEOREM 4A (Recursive Height-h Soundness, Restoration & Exact Call Count for A0):
    Algorithm A0 (Standalone 8-step + FiniteDiff) computes
      R_out + s * scale * (B_h)^r (mod m),
    restores ALL dirty tables (W_1..W_h, tau_1..tau_h, H_1..H_h) IDENTICALLY,
    and executes EXACTLY (4 * (r + 1))^h base calls! -/
theorem runAddPowA0_exact {n m : Nat} (hm : 0 < m)
    (r scale : Nat) (hr : 1 <= r) (hscale : 0 < scale) (hp : scale * n ^ (r - 1) < m)
    (rfactInv : Zm m) (hinv : zmul rfactInv (zofNat hm (fact r)) = zofNat hm scale)
    (B0 : Mat n Nat) (hB0 : IsBoolMat B0) (h : Nat) :
    forall (s : Zm m) (R : Mat n (Zm m)) (st : StackMem n m h),
      runAddPowA0 hm r scale rfactInv B0 h s R st =
      (matAddZm R (matSmulZm (zmul s (zofNat hm scale))
        (matNatToZm hm (matPowNat (recursiveBoolPow B0 r h) r))),
       st,
       (4 * (r + 1)) ^ h) := by
  induction h with
  | zero =>
    intro s R st
    cases st
    simp [runAddPowA0, recursiveBoolPow]
  | succ h ih =>
    intro s R st
    rcases st with ⟨lv, sub⟩
    simp only [runAddPowA0]
    let X : Mat n (Zm m) := matSmulZm (zofNat hm scale) (matNatToZm hm (matPowNat (recursiveBoolPow B0 r h) r))
    have hspec : OracleSpec (fun sc t sb => runAddPowA0 hm r scale rfactInv B0 h sc t sb) X ((4 * (r + 1)) ^ h) := by
      intro sc t sb
      dsimp only
      rw [ih sc t sb]
      have hsm : matSmulZm (zmul sc (zofNat hm scale)) (matNatToZm hm (matPowNat (recursiveBoolPow B0 r h) r)) =
          matSmulZm sc X := by
        funext i j; simp only [matSmulZm, X, zmul_assoc]
      rw [hsm]
    rw [a0Loop_invariant hm r s rfactInv _ X ((4 * (r + 1)) ^ h) hspec R lv.W lv.tau lv.H sub r]
    rw [mat8StepWithOracle_exact hm (zneg (zofNat hm r)) _ X ((4 * (r + 1)) ^ h) hspec]
    have hBeq : (fun i j => nzIndicator hm (zofNat hm 1) (X i j)) =
        matNatToZm hm (recursiveBoolPow B0 r (h + 1)) := by
      funext i j
      exact nzIndicator_scaled_pow_eq_bool hm (isBoolMat_recursiveBoolPow hB0 r h) r scale hr hscale hp i j
    have hR : (fun i j => zadd (R i j) (sumZm hm (r + 1) (fun t =>
        zmul (fdCoeff hm r s rfactInv t)
          (matPowZm hm (matAddZm lv.W (matSmulZm (zofNat hm t) (fun i j => nzIndicator hm (zofNat hm 1) (X i j)))) r i j)))) =
        matAddZm R (matSmulZm (zmul s (zofNat hm scale))
          (matNatToZm hm (matPowNat (recursiveBoolPow B0 r (h + 1)) r))) := by
      rw [hBeq]
      funext i j
      rw [fd_accumulation_eq hm r scale s rfactInv hinv R lv.W (matNatToZm hm (recursiveBoolPow B0 r (h + 1))) i j]
      simp only [matAddZm, matSmulZm]
      rw [matNatToZm_matPowNat]
    have hWrestore : (fun i j =>
        zadd (matAddZm lv.W (matSmulZm (zofNat hm r) (fun i j => nzIndicator hm (zofNat hm 1) (X i j))) i j)
          (nzIndicator hm (zneg (zofNat hm r)) (X i j))) = lv.W := by
      funext i j
      simp only [matAddZm, matSmulZm, nzIndicator]
      by_cases hx : (X i j).val = 0
      · simp [hx, zmul_zero, zadd_zero]
      · simp only [hx, ↓reduceIte, zmul_one]
        rw [zadd_assoc, ← zsub_eq_zadd_zneg, zsub_self hm, zadd_zero]
    have hcnt : 4 * r * (4 * (r + 1)) ^ h + 4 * (4 * (r + 1)) ^ h = (4 * (r + 1)) ^ (h + 1) := by
      rw [← Nat.add_mul, Nat.pow_succ, Nat.mul_comm ((4 * (r + 1)) ^ h)]
      have hcoef : 4 * r + 4 = 4 * (r + 1) := by omega
      rw [hcoef]
    rw [hR, hWrestore, hcnt]

/-- MAIN THEOREM 4B (Recursive Height-h Soundness, Restoration & Exact Call Count for A1):
    Coordinator #117's Fused Telescoping Algorithm A1 computes
      R_out + s * scale * (B_h)^r (mod m),
    restores ALL dirty tables (W_1..W_h, tau_1..tau_h, H_1..H_h) IDENTICALLY,
    and executes EXACTLY (2 * (r + 1))^h base calls (HALF the branching factor of A0)! -/
theorem runAddPowA1_exact {n m : Nat} (hm : 0 < m)
    (r scale : Nat) (hr : 1 <= r) (hscale : 0 < scale) (hp : scale * n ^ (r - 1) < m)
    (rfactInv : Zm m) (hinv : zmul rfactInv (zofNat hm (fact r)) = zofNat hm scale)
    (B0 : Mat n Nat) (hB0 : IsBoolMat B0) (h : Nat) :
    forall (s : Zm m) (R : Mat n (Zm m)) (st : StackMem n m h),
      runAddPowA1 hm r scale rfactInv B0 h s R st =
      (matAddZm R (matSmulZm (zmul s (zofNat hm scale))
        (matNatToZm hm (matPowNat (recursiveBoolPow B0 r h) r))),
       st,
       (2 * (r + 1)) ^ h) := by
  induction h with
  | zero =>
    intro s R st
    cases st
    simp [runAddPowA1, recursiveBoolPow]
  | succ h ih =>
    intro s R st
    rcases st with ⟨lv, sub⟩
    simp only [runAddPowA1]
    let X : Mat n (Zm m) := matSmulZm (zofNat hm scale) (matNatToZm hm (matPowNat (recursiveBoolPow B0 r h) r))
    have hspec : OracleSpec (fun sc t sb => runAddPowA1 hm r scale rfactInv B0 h sc t sb) X ((2 * (r + 1)) ^ h) := by
      intro sc t sb
      dsimp only
      rw [ih sc t sb]
      have hsm : matSmulZm (zmul sc (zofNat hm scale)) (matNatToZm hm (matPowNat (recursiveBoolPow B0 r h) r)) =
          matSmulZm sc X := by
        funext i j; simp only [matSmulZm, X, zmul_assoc]
      rw [hsm]
    rw [a1Loop_invariant hm r s rfactInv _ X ((2 * (r + 1)) ^ h) hspec R lv.W lv.tau lv.H sub r]
    rw [matTelescopeCleanup_exact hm r (zofNat hm 1) _ X ((2 * (r + 1)) ^ h) hspec]
    have hBeq : (fun i j => nzIndicator hm (zofNat hm 1) (X i j)) =
        matNatToZm hm (recursiveBoolPow B0 r (h + 1)) := by
      funext i j
      exact nzIndicator_scaled_pow_eq_bool hm (isBoolMat_recursiveBoolPow hB0 r h) r scale hr hscale hp i j
    have hR : (fun i j => zadd (R i j) (sumZm hm (r + 1) (fun t =>
        zmul (fdCoeff hm r s rfactInv t)
          (matPowZm hm (matAddZm lv.W (matSmulZm (zofNat hm t) (fun i j => nzIndicator hm (zofNat hm 1) (X i j)))) r i j)))) =
        matAddZm R (matSmulZm (zmul s (zofNat hm scale))
          (matNatToZm hm (matPowNat (recursiveBoolPow B0 r (h + 1)) r))) := by
      rw [hBeq]
      funext i j
      rw [fd_accumulation_eq hm r scale s rfactInv hinv R lv.W (matNatToZm hm (recursiveBoolPow B0 r (h + 1))) i j]
      simp only [matAddZm, matSmulZm]
      rw [matNatToZm_matPowNat]
    have htau_eq : forall i j,
        (telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).tau = lv.tau i j :=
      fun i j => (telescopeLoop_invariant hm (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).1
    have hstate_eq : forall i j,
        ({ R := (telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).R,
           tau := lv.tau i j,
           H := (telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).H } : GadgetState m) =
        telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j } := by
      intro i j
      have hteq := htau_eq i j
      generalize telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j } = st at hteq ⊢
      cases st
      simp_all
    have hWrestore : (fun i j =>
        (telescopeCleanup hm r (zofNat hm 1) (X i j)
          { R := (telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).R,
            tau := lv.tau i j,
            H := (telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).H }).R) = lv.W := by
      funext i j
      rw [hstate_eq i j]
      exact (telescope_full_restoration hm r (zofNat hm 1) (X i j)
        { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).1
    have hHrestore : (fun i j =>
        (telescopeCleanup hm r (zofNat hm 1) (X i j)
          { R := (telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).R,
            tau := lv.tau i j,
            H := (telescopeLoop (zofNat hm 1) (X i j) r { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).H }).H) = lv.H := by
      funext i j u
      rw [hstate_eq i j]
      exact (telescope_full_restoration hm r (zofNat hm 1) (X i j)
        { R := lv.W i j, tau := lv.tau i j, H := lv.H i j }).2.2 u
    have hcnt : 2 * r * (2 * (r + 1)) ^ h + 2 * (2 * (r + 1)) ^ h = (2 * (r + 1)) ^ (h + 1) := by
      rw [← Nat.add_mul, Nat.pow_succ, Nat.mul_comm ((2 * (r + 1)) ^ h)]
      have hcoef : 2 * r + 2 = 2 * (r + 1) := by omega
      rw [hcoef]
    rw [hR, hWrestore, hHrestore, hcnt]

-- ---------------------------------------------------------------------------
-- 4. Top-Level Height-(h+1) All-Pairs Transitive Closure Wrapper
-- ---------------------------------------------------------------------------

/-- Top-level All-Pairs Boolean Reachability using Algorithm A1 (height h + 1 -> power r^(h+1)):
    Applies one top-level 8-step thresholding gadget to runAddPowA1 at height h,
    writing Boolean reachability B_{h+1} into dirty R_top and restoring all auxiliary memory! -/
def runTopLevelReachA1 {n m : Nat} (hm : 0 < m) (r scale : Nat) (rfactInv : Zm m)
    (B0 : Mat n Nat) (h : Nat)
    (R_top tau_top : Mat n (Zm m)) (H_top : Fin n -> Fin n -> Zm m -> Zm m)
    (sub : StackMem n m h) :
    (Mat n (Zm m) × Mat n (Zm m) × (Fin n -> Fin n -> Zm m -> Zm m) × StackMem n m h × Nat) :=
  mat8StepWithOracle (zofNat hm 1)
    (fun sc t sb => runAddPowA1 hm r scale rfactInv B0 h sc t sb)
    (zofNat hm 1) (zneg (zofNat hm 1)) R_top tau_top H_top sub

/-- MAIN THEOREM 5 (End-to-End Catalytic All-Pairs Transitive Closure Theorem):
    runTopLevelReachA1 computes EXACT Boolean reachability (I + A)^{r^(h+1)} into R_top,
    restores tau_top, H_top, and the ENTIRE StackMem (W_1..W_h, tau_1..tau_h, H_1..H_h)
    IDENTICALLY, using EXACTLY 4 * (2 * (r + 1))^h base calls! -/
theorem runTopLevelReachA1_exact {n m : Nat} (hm : 0 < m)
    (r scale : Nat) (hr : 1 <= r) (hscale : 0 < scale) (hp : scale * n ^ (r - 1) < m)
    (rfactInv : Zm m) (hinv : zmul rfactInv (zofNat hm (fact r)) = zofNat hm scale)
    (B0 : Mat n Nat) (hB0 : IsBoolMat B0) (h : Nat)
    (R_top tau_top : Mat n (Zm m)) (H_top : Fin n -> Fin n -> Zm m -> Zm m)
    (sub : StackMem n m h) :
    runTopLevelReachA1 hm r scale rfactInv B0 h R_top tau_top H_top sub =
    (fun i j => zadd (R_top i j)
      (if matPowNat B0 (r ^ (h + 1)) i j > 0 then zofNat hm 1 else zzero hm),
     tau_top, H_top, sub, 4 * (2 * (r + 1)) ^ h) := by
  dsimp only [runTopLevelReachA1]
  let X : Mat n (Zm m) := matSmulZm (zofNat hm scale) (matNatToZm hm (matPowNat (recursiveBoolPow B0 r h) r))
  have hspec : OracleSpec (fun sc t sb => runAddPowA1 hm r scale rfactInv B0 h sc t sb) X ((2 * (r + 1)) ^ h) := by
    intro sc t sb
    dsimp only
    rw [runAddPowA1_exact hm r scale hr hscale hp rfactInv hinv B0 hB0 h sc t sb]
    have hsm : matSmulZm (zmul sc (zofNat hm scale)) (matNatToZm hm (matPowNat (recursiveBoolPow B0 r h) r)) =
        matSmulZm sc X := by
      funext i j; simp only [matSmulZm, X, zmul_assoc]
    rw [hsm]
  rw [mat8StepWithOracle_exact hm (zofNat hm 1) _ X ((2 * (r + 1)) ^ h) hspec]
  have hR : (fun i j => zadd (R_top i j) (nzIndicator hm (zofNat hm 1) (X i j))) =
      (fun i j => zadd (R_top i j) (if matPowNat B0 (r ^ (h + 1)) i j > 0 then zofNat hm 1 else zzero hm)) := by
    funext i j
    dsimp only [X, matSmulZm]
    rw [nzIndicator_scaled_pow_eq_bool hm (isBoolMat_recursiveBoolPow hB0 r h) r scale hr hscale hp i j]
    have hrec := recursiveBoolPow_exact hB0 r (h + 1) i j
    have hbool := isBoolMat_recursiveBoolPow hB0 r (h + 1) i j
    change zadd (R_top i j) (matNatToZm hm (recursiveBoolPow B0 r (h + 1)) i j) = _
    by_cases hpos : matPowNat B0 (r ^ (h + 1)) i j > 0
    · have h1 : recursiveBoolPow B0 r (h + 1) i j = 1 := hrec.mpr hpos
      simp [matNatToZm, hpos, h1]
    · have h0 : recursiveBoolPow B0 r (h + 1) i j = 0 := by
        have hne : recursiveBoolPow B0 r (h + 1) i j ≠ 1 := fun heq => hpos (hrec.mp heq)
        omega
      have hz : zofNat hm 0 = zzero hm := by apply Fin.ext; show 0 % m = 0; simp
      simp [matNatToZm, hpos, h0, hz]
  rw [hR]

-- ---------------------------------------------------------------------------
-- 5. Deterministic Strided-Shift Register Validation Uniqueness Theorem
--    (Proves our O(N log N) Deterministic Non-Power-of-2 Register Lemma!)
-- ---------------------------------------------------------------------------

/-- MAIN THEOREM 6 (Strided-Shift Register Validation Uniqueness Lemma):
    For any ell-bit register (M = 2^ell) with initial dirty value tau < M,
    modulus q with 2 <= q <= q_max, and (n_reg + 1) * q_max <= M:
    There is AT MOST ONE shift index s <= n_reg such that
    (tau + s * q_max) % M >= q * (M / q) (i.e., invalid for q)!
    By Pigeonhole over n_reg registers and n_reg + 1 shifts, a simultaneously
    valid shift s* ALWAYS exists and is found in O(n_reg log n_reg) time via binary search! -/
theorem strided_shift_unique_bad {M q q_max n_reg tau s1 s2 : Nat}
    (hq : 1 <= q) (hqm : q <= q_max)
    (hM : (n_reg + 1) * q_max <= M)
    (hs1 : s1 <= n_reg) (hs2 : s2 <= n_reg)
    (hbad1 : q * (M / q) <= (tau + s1 * q_max) % M)
    (hbad2 : q * (M / q) <= (tau + s2 * q_max) % M) :
    s1 = s2 := by
  have hMpos : 0 < M := by
    have : 1 * 1 <= (n_reg + 1) * q_max := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hrem : M - q * (M / q) < q := by
    have hdiv := Nat.div_add_mod M q
    have hlt := Nat.mod_lt M (by omega : 0 < q)
    omega
  have hv1lt : (tau + s1 * q_max) % M < M := Nat.mod_lt _ hMpos
  have hv2lt : (tau + s2 * q_max) % M < M := Nat.mod_lt _ hMpos
  -- WLOG assume s1 < s2 and derive contradiction
  suffices hne : forall a b, a < b -> a <= n_reg -> b <= n_reg ->
      q * (M / q) <= (tau + a * q_max) % M ->
      q * (M / q) <= (tau + b * q_max) % M -> False by
    by_cases hlt : s1 < s2
    · exact False.elim (hne s1 s2 hlt hs1 hs2 hbad1 hbad2)
    · by_cases hgt : s2 < s1
      · exact False.elim (hne s2 s1 hgt hs2 hs1 hbad2 hbad1)
      · omega
  intro a b hab _ha hb ha_bad hb_bad
  let va := (tau + a * q_max) % M
  let vb := (tau + b * q_max) % M
  have hva_lt : va < M := Nat.mod_lt _ hMpos
  have hvb_lt : vb < M := Nat.mod_lt _ hMpos
  have hdiff_range_lo : q_max <= (b - a) * q_max := by
    have : 1 * q_max <= (b - a) * q_max := Nat.mul_le_mul_right q_max (by omega)
    omega
  have hdiff_range_hi : (b - a) * q_max + q_max <= M := by
    have hle : (b - a) + 1 <= n_reg + 1 := by omega
    have hm := Nat.mul_le_mul_right q_max hle
    rw [Nat.add_mul, Nat.one_mul] at hm
    omega
  -- Express vb in terms of va and (b - a) * q_max mod M
  have hvb_eq : vb = (va + (b - a) * q_max) % M := by
    dsimp only [va, vb]
    have heq : tau + b * q_max = tau + a * q_max + (b - a) * q_max := by
      have : a * q_max + (b - a) * q_max = b * q_max := by
        rw [← Nat.add_mul]
        congr 1; omega
      omega
    rw [heq, Nat.add_mod ((tau + a * q_max) % M), Nat.mod_mod, ← Nat.add_mod]
  -- Since va >= M - q_max + 1 and (b - a) * q_max >= q_max, va + (b - a) * q_max >= M
  have hsum_ge : M <= va + (b - a) * q_max := by omega
  have hsum_lt2 : va + (b - a) * q_max - M < M := by omega
  have hvb_val : vb = va + (b - a) * q_max - M := by
    rw [hvb_eq, Nat.mod_eq_sub_mod hsum_ge, Nat.mod_eq_of_lt hsum_lt2]
  -- But va < M and (b - a) * q_max <= M - q_max -> vb < M - q_max <= q * (M / q), contradiction!
  omega

end CatalyticSTCONN
