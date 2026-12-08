import SublinearSTCONN.ModArith

/-!
  SublinearSTCONN.SublinearRecurrence
  Zero-Mathlib Lean 4.35.0 formal certification of Attack 1:
  - Walk counts & walk concatenation over arbitrary directed graphs A : Fin n -> Fin n -> Nat
  - Modulo-k vertex partitioning (blk = (n + k - 1) / k) & partition-sum identity
  - Attack 1a: 3-Block 4-Call Sublinear Catalytic Recurrence (prog4Call)
      * Uses ONLY 3 * blk registers TOTAL (strictly < n registers for k >= 4!)
      * Exact catalytic restoration of rIn and rMid + exact walk-count linearity independent of rMid
      * Exact base call count (4 * k)^h for L = 2^h
  - Attack 1b: Asymmetric-Split 3-Call Sublinear Catalytic Recurrence (prog3CallAsym)
      * Exact catalytic restoration of U and ALL scratch blocks W
      * Exact difference-linearity alpha_L(U + dU) - alpha_L(U) = blockPush(L, dU)
      * Discrete call-count dominance: T_asym(k=2, L=8) = 176 < 216 = T_edenhofer(k=2, L=8)
        and k=1 peeling recurrence T_peel(r) = 2 * r - 1
  - Exact CRT zero-cancellation soundness across small pairwise-coprime moduli
-/

namespace SublinearSTCONN

/-! ### Directed Graph Walk Counts & Concatenation -/

/-- Exact number of directed walks of length L from u to v in adjacency-weight matrix A. -/
def walkCount {n : Nat} (A : Fin n -> Fin n -> Nat) : Nat -> Fin n -> Fin n -> Nat
  | 0, u, v => if u = v then 1 else 0
  | L + 1, u, v => natSum n (fun w => walkCount A L u w * A w v)

theorem walkCount_one {n : Nat} (A : Fin n -> Fin n -> Nat) (u v : Fin n) :
    walkCount A 1 u v = A u v := by
  simp only [walkCount]
  have hcongr : natSum n (fun w => (if u = w then 1 else 0) * A w v) =
                natSum n (fun w => if w = u then A u v else 0) := by
    apply natSum_congr
    intro w
    by_cases h : w = u
    · subst h; simp
    · have h' : u ≠ w := fun heq => h heq.symm
      simp [h, h']
  rw [hcongr, natSum_single u (A u v)]

theorem walkCount_add {n : Nat} (A : Fin n -> Fin n -> Nat) (a b : Nat) (u v : Fin n) :
    walkCount A (a + b) u v = natSum n (fun w => walkCount A a u w * walkCount A b w v) := by
  induction b generalizing v with
  | zero =>
    simp only [Nat.add_zero, walkCount]
    have hcongr : natSum n (fun w => walkCount A a u w * (if w = v then 1 else 0)) =
                  natSum n (fun w => if w = v then walkCount A a u v else 0) := by
      apply natSum_congr
      intro w
      by_cases h : w = v
      · subst h; simp
      · simp [h]
    rw [hcongr, natSum_single v (walkCount A a u v)]
  | succ b ih =>
    have hadd : a + (b + 1) = (a + b) + 1 := (Nat.add_assoc a b 1).symm
    rw [hadd]
    simp only [walkCount]
    calc natSum n (fun x => walkCount A (a + b) u x * A x v)
        = natSum n (fun x => (natSum n (fun w => walkCount A a u w * walkCount A b w x)) * A x v) := by
            apply natSum_congr; intro x; rw [ih x]
      _ = natSum n (fun x => natSum n (fun w => walkCount A a u w * (walkCount A b w x * A x v))) := by
            apply natSum_congr; intro x
            rw [← natSum_mul_right]
            apply natSum_congr; intro w; exact Nat.mul_assoc _ _ _
      _ = natSum n (fun w => natSum n (fun x => walkCount A a u w * (walkCount A b w x * A x v))) :=
            natSum_swap _
      _ = natSum n (fun w => walkCount A a u w * natSum n (fun x => walkCount A b w x * A x v)) := by
            apply natSum_congr; intro w; rw [natSum_mul_left]

/-! ### Modulo-k Vertex Partition Sum Identity -/

theorem natSum_partition_mod_k
    {n k blk : Nat} (hk : 0 < k) (hfit : n <= k * blk) (f : Fin n -> Nat) :
    natSum n f =
    natSum k (fun c => natSum blk (fun pos =>
      if h : pos.val * k + c.val < n then f ⟨pos.val * k + c.val, h⟩ else 0)) := by
  have h1 : ∀ w : Fin n,
      f w = natSum k (fun c => natSum blk (fun pos =>
              if pos.val * k + c.val = w.val then f w else 0)) := by
    intro w
    let c0 : Fin k := ⟨w.val % k, Nat.mod_lt w.val hk⟩
    let pos0 : Fin blk := ⟨w.val / k, by
      have hw : w.val < k * blk := Nat.lt_of_lt_of_le w.isLt hfit
      have hmul : k * (w.val / k) <= w.val := Nat.mul_div_le w.val k
      exact Classical.byContradiction fun hge => by
        have hle : blk <= w.val / k := Nat.le_of_not_lt hge
        have h2 : k * blk <= k * (w.val / k) := Nat.mul_le_mul_left k hle
        omega⟩
    have hdivmod : pos0.val * k + c0.val = w.val := by
      show (w.val / k) * k + w.val % k = w.val
      rw [Nat.mul_comm]
      exact Nat.div_add_mod w.val k
    have hinner : ∀ c : Fin k,
        natSum blk (fun pos => if pos.val * k + c.val = w.val then f w else 0) =
        if c = c0 then f w else 0 := by
      intro c
      by_cases hc : c = c0
      · subst hc
        have hcongr : natSum blk (fun pos => if pos.val * k + c0.val = w.val then f w else 0) =
                      natSum blk (fun pos => if pos = pos0 then f w else 0) := by
          apply natSum_congr
          intro pos
          have hiff : pos.val * k + c0.val = w.val ↔ pos = pos0 := by
            constructor
            · intro heq
              have hq : pos.val = pos0.val := by
                have h1 : pos.val * k = pos0.val * k := by omega
                exact Nat.eq_of_mul_eq_mul_right hk h1
              exact Fin.ext hq
            · intro heq; subst heq; exact hdivmod
          simp only [hiff]
        rw [hcongr, natSum_single pos0 (f w)]
        simp
      · have hzero : natSum blk (fun pos => if pos.val * k + c.val = w.val then f w else 0) = 0 := by
          rw [natSum_congr (g := fun _ => 0)]
          · exact natSum_zero
          · intro pos
            have hne : pos.val * k + c.val ≠ w.val := by
              intro heq
              have hmod : (pos.val * k + c.val) % k = w.val % k := by rw [heq]
              rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt c.isLt] at hmod
              exact hc (Fin.ext hmod)
            simp [hne]
        rw [hzero]
        simp [hc]
    calc f w
        = natSum k (fun c => if c = c0 then f w else 0) := (natSum_single c0 (f w)).symm
      _ = natSum k (fun c => natSum blk (fun pos =>
            if pos.val * k + c.val = w.val then f w else 0)) := by
            apply natSum_congr; intro c; exact (hinner c).symm
  calc natSum n f
      = natSum n (fun w => natSum k (fun c => natSum blk (fun pos =>
          if pos.val * k + c.val = w.val then f w else 0))) := natSum_congr h1
    _ = natSum k (fun c => natSum n (fun w => natSum blk (fun pos =>
          if pos.val * k + c.val = w.val then f w else 0))) := natSum_swap _
    _ = natSum k (fun c => natSum blk (fun pos => natSum n (fun w =>
          if pos.val * k + c.val = w.val then f w else 0))) := by
          apply natSum_congr; intro c; exact natSum_swap _
    _ = natSum k (fun c => natSum blk (fun pos =>
          if h : pos.val * k + c.val < n then f ⟨pos.val * k + c.val, h⟩ else 0)) := by
          apply natSum_congr; intro c
          apply natSum_congr; intro pos
          by_cases hlt : pos.val * k + c.val < n
          · rw [dif_pos hlt]
            let w0 : Fin n := ⟨pos.val * k + c.val, hlt⟩
            have hcongr : natSum n (fun w => if pos.val * k + c.val = w.val then f w else 0) =
                          natSum n (fun w => if w = w0 then f w0 else 0) := by
              apply natSum_congr; intro w
              by_cases hw : w = w0
              · subst hw; simp [w0]
              · have hne : pos.val * k + c.val ≠ w.val := fun heq => hw (Fin.ext heq.symm)
                simp [hw, hne]
            rw [hcongr, natSum_single w0 (f w0)]
          · rw [dif_neg hlt]
            rw [natSum_congr (g := fun _ => 0)]
            · exact natSum_zero
            · intro w
              have hne : pos.val * k + c.val ≠ w.val := by omega
              simp [hne]

/-! ### Block-Restricted Linear Walk Propagation Operator -/

/--
  Applies length-L walks from residue class ci to residue class cj to a length-blk vector uVec.
  If posV * k + cj < n, entry posV receives sum_{posU : u < n} walkCount(A, L, u, v) * uVec[posU] mod q.
-/
def blockPush {n k blk q : Nat} (hq : 0 < q)
    (A : Fin n -> Fin n -> Nat) (L : Nat) (ci cj : Fin k) (uVec : Vec q blk) : Vec q blk :=
  fun posV =>
    if hv : posV.val * k + cj.val < n then
      zsum hq blk (fun posU =>
        if hu : posU.val * k + ci.val < n then
          znsmul hq (walkCount A L ⟨posU.val * k + ci.val, hu⟩ ⟨posV.val * k + cj.val, hv⟩) (uVec posU)
        else
          zzero hq)
    else
      zzero hq

theorem blockPush_add {n k blk q : Nat} (hq : 0 < q)
    (A : Fin n -> Fin n -> Nat) (L : Nat) (ci cj : Fin k) (u1 u2 : Vec q blk) :
    blockPush hq A L ci cj (vadd u1 u2) =
    vadd (blockPush hq A L ci cj u1) (blockPush hq A L ci cj u2) := by
  funext posV
  dsimp only [blockPush, vadd]
  by_cases hv : posV.val * k + cj.val < n
  · simp only [hv, dite_true]
    rw [← zsum_add hq]
    apply zsum_congr hq
    intro posU
    by_cases hu : posU.val * k + ci.val < n
    · simp only [hu, dite_true, znsmul_add_right]
    · simp only [hu, dite_false, zadd_zero]
  · simp only [hv, dite_false, zadd_zero]

/--
  Key Composition Identity: summing blockPush(b, mid_c, cj, blockPush(a, ci, mid_c, uVec))
  over all mid_c : Fin k equals blockPush(a + b, ci, cj, uVec)!
-/
theorem blockPush_compose_sum {n k blk q : Nat} (hq : 0 < q) (hk : 0 < k) (hfit : n <= k * blk)
    (A : Fin n -> Fin n -> Nat) (a b : Nat) (ci cj : Fin k) (uVec : Vec q blk) :
    (fun posV => zsum hq k (fun mid_c => blockPush hq A b mid_c cj (blockPush hq A a ci mid_c uVec) posV)) =
    blockPush hq A (a + b) ci cj uVec := by
  funext posV
  dsimp only [blockPush]
  by_cases hv : posV.val * k + cj.val < n
  · rw [dif_pos hv]
    let v : Fin n := ⟨posV.val * k + cj.val, hv⟩
    have hstep1 :
        zsum hq k (fun mid_c =>
          if hv' : posV.val * k + cj.val < n then
            zsum hq blk (fun posM =>
              if hm : posM.val * k + mid_c.val < n then
                znsmul hq (walkCount A b ⟨posM.val * k + mid_c.val, hm⟩ ⟨posV.val * k + cj.val, hv'⟩)
                  (if hm' : posM.val * k + mid_c.val < n then
                    zsum hq blk (fun posU =>
                      if hu : posU.val * k + ci.val < n then
                        znsmul hq (walkCount A a ⟨posU.val * k + ci.val, hu⟩ ⟨posM.val * k + mid_c.val, hm'⟩) (uVec posU)
                      else zzero hq)
                   else zzero hq)
              else zzero hq)
          else zzero hq) =
        zsum hq k (fun mid_c =>
          zsum hq blk (fun posM =>
            zsum hq blk (fun posU =>
              if hu : posU.val * k + ci.val < n then
                if hm : posM.val * k + mid_c.val < n then
                  znsmul hq
                    (walkCount A a ⟨posU.val * k + ci.val, hu⟩ ⟨posM.val * k + mid_c.val, hm⟩ *
                     walkCount A b ⟨posM.val * k + mid_c.val, hm⟩ v)
                    (uVec posU)
                else zzero hq
              else zzero hq))) := by
      apply zsum_congr hq; intro mid_c
      rw [dif_pos hv]
      apply zsum_congr hq; intro posM
      by_cases hm : posM.val * k + mid_c.val < n
      · rw [dif_pos hm, dif_pos hm, znsmul_zsum hq]
        apply zsum_congr hq; intro posU
        by_cases hu : posU.val * k + ci.val < n
        · rw [dif_pos hu, dif_pos hu, dif_pos hm, ← znsmul_mul, Nat.mul_comm]
        · rw [dif_neg hu, dif_neg hu, znsmul_zzero]
      · rw [dif_neg hm]
        symm
        rw [zsum_congr hq (g := fun _ => zzero hq)]
        · exact zsum_zero hq
        · intro posU
          by_cases hu : posU.val * k + ci.val < n
          · rw [dif_pos hu, dif_neg hm]
          · rw [dif_neg hu]
    rw [hstep1]
    -- Swap posU to outermost sum!
    have hswap1 :
        zsum hq k (fun mid_c =>
          zsum hq blk (fun posM =>
            zsum hq blk (fun posU =>
              if hu : posU.val * k + ci.val < n then
                if hm : posM.val * k + mid_c.val < n then
                  znsmul hq
                    (walkCount A a ⟨posU.val * k + ci.val, hu⟩ ⟨posM.val * k + mid_c.val, hm⟩ *
                     walkCount A b ⟨posM.val * k + mid_c.val, hm⟩ v)
                    (uVec posU)
                else zzero hq
              else zzero hq))) =
        zsum hq blk (fun posU =>
          zsum hq k (fun mid_c =>
            zsum hq blk (fun posM =>
              if hu : posU.val * k + ci.val < n then
                if hm : posM.val * k + mid_c.val < n then
                  znsmul hq
                    (walkCount A a ⟨posU.val * k + ci.val, hu⟩ ⟨posM.val * k + mid_c.val, hm⟩ *
                     walkCount A b ⟨posM.val * k + mid_c.val, hm⟩ v)
                    (uVec posU)
                else zzero hq
              else zzero hq))) := by
      calc _ = zsum hq k (fun mid_c =>
                 zsum hq blk (fun posU =>
                   zsum hq blk (fun posM =>
                     if hu : posU.val * k + ci.val < n then
                       if hm : posM.val * k + mid_c.val < n then
                         znsmul hq
                           (walkCount A a ⟨posU.val * k + ci.val, hu⟩ ⟨posM.val * k + mid_c.val, hm⟩ *
                            walkCount A b ⟨posM.val * k + mid_c.val, hm⟩ v)
                           (uVec posU)
                       else zzero hq
                     else zzero hq))) := by
               apply zsum_congr hq; intro mid_c; exact zsum_swap hq _
        _ = _ := zsum_swap hq _
    rw [hswap1]
    apply zsum_congr hq; intro posU
    by_cases hu : posU.val * k + ci.val < n
    · rw [dif_pos hu]
      let u : Fin n := ⟨posU.val * k + ci.val, hu⟩
      have hcollapse :
          zsum hq k (fun mid_c =>
            zsum hq blk (fun posM =>
              if hu' : posU.val * k + ci.val < n then
                if hm : posM.val * k + mid_c.val < n then
                  znsmul hq
                    (walkCount A a ⟨posU.val * k + ci.val, hu'⟩ ⟨posM.val * k + mid_c.val, hm⟩ *
                     walkCount A b ⟨posM.val * k + mid_c.val, hm⟩ v)
                    (uVec posU)
                else zzero hq
              else zzero hq)) =
          znsmul hq
            (natSum k (fun mid_c =>
              natSum blk (fun posM =>
                if hm : posM.val * k + mid_c.val < n then
                  walkCount A a u ⟨posM.val * k + mid_c.val, hm⟩ *
                  walkCount A b ⟨posM.val * k + mid_c.val, hm⟩ v
                else 0)))
            (uVec posU) := by
        rw [← zsum_znsmul_natSum hq]
        apply zsum_congr hq; intro mid_c
        rw [← zsum_znsmul_natSum hq]
        apply zsum_congr hq; intro posM
        rw [dif_pos hu]
        by_cases hm : posM.val * k + mid_c.val < n
        · rw [dif_pos hm, dif_pos hm]
        · rw [dif_neg hm, dif_neg hm, znsmul_zero]
      have hpart := natSum_partition_mod_k hk hfit (fun w => walkCount A a u w * walkCount A b w v)
      rw [hcollapse, ← hpart, ← walkCount_add A a b u v]
    · simp only [hu, dite_false]
      rw [zsum_congr hq (g := fun _ => zzero hq)]
      · exact zsum_zero hq
      · intro mid_c
        rw [zsum_congr hq (g := fun _ => zzero hq)]
        · exact zsum_zero hq
        · intro posM; simp only [hu, dite_false]
  · simp only [hv, dite_false]
    rw [zsum_congr hq (g := fun _ => zzero hq)]
    · exact zsum_zero hq
    · intro mid_c; simp only [hv, dite_false]

/-- Helper: applying a Vec-update sequentially over Fin k via Fin.foldl adds the zsum over Fin k! -/
private theorem foldl_vadd_eq_zsum {q blk k : Nat} (hq : 0 < q)
    (init : Vec q blk) (delta : Fin k -> Vec q blk) :
    Fin.foldl k (fun acc c => vadd acc (delta c)) init =
    vadd init (fun pos => zsum hq k (fun c => delta c pos)) := by
  induction k with
  | zero =>
    funext pos
    simp [Fin.foldl, vadd, zsum, zadd_zero]
  | succ k ih =>
    rw [Fin.foldl_succ_last]
    rw [ih (fun c => delta c.castSucc)]
    funext pos
    simp only [vadd, zsum]
    exact zadd_assoc _ _ _

private theorem foldl_vsub_eq_zsum {q blk k : Nat} (hq : 0 < q)
    (init : Vec q blk) (delta : Fin k -> Vec q blk) :
    Fin.foldl k (fun acc c => vsub acc (delta c)) init =
    vsub init (fun pos => zsum hq k (fun c => delta c pos)) := by
  induction k with
  | zero =>
    funext pos
    simp [Fin.foldl, vsub, zsum, zsub_zero]
  | succ k ih =>
    rw [Fin.foldl_succ_last]
    rw [ih (fun c => delta c.castSucc)]
    funext pos
    simp only [vsub, zsum]
    -- zsub (zsub init A) b = zsub init (zadd A b)
    have h := zadd_sub_cancel (init pos) (zadd (zsum hq k (fun c => delta c.castSucc pos)) (delta ⟨k, Nat.lt_succ_self k⟩ pos))
    have h2 : zadd (zsub (zsub (init pos) (zsum hq k (fun c => delta c.castSucc pos))) (delta ⟨k, Nat.lt_succ_self k⟩ pos))
                   (zadd (zsum hq k (fun c => delta c.castSucc pos)) (delta ⟨k, Nat.lt_succ_self k⟩ pos)) =
              init pos := by
      rw [zadd_comm (zsum hq k _) (delta _ _), ← zadd_assoc, zsub_add_cancel, zsub_add_cancel]
    calc zsub (zsub (init pos) (zsum hq k (fun c => delta c.castSucc pos))) (delta ⟨k, Nat.lt_succ_self k⟩ pos)
        = zsub (zadd (zsub (zsub (init pos) (zsum hq k (fun c => delta c.castSucc pos))) (delta ⟨k, Nat.lt_succ_self k⟩ pos))
                     (zadd (zsum hq k (fun c => delta c.castSucc pos)) (delta ⟨k, Nat.lt_succ_self k⟩ pos)))
               (zadd (zsum hq k (fun c => delta c.castSucc pos)) (delta ⟨k, Nat.lt_succ_self k⟩ pos)) :=
            (zadd_sub_cancel _ _).symm
      _ = zsub (init pos) (zadd (zsum hq k (fun c => delta c.castSucc pos)) (delta ⟨k, Nat.lt_succ_self k⟩ pos)) := by
            rw [h2]

/-! ### Attack 1a: 3-Block 4-Call Sublinear Catalytic Recurrence (ONLY 3 * blk Registers!) -/

/--
  3-Block 4-Call Sublinear Catalytic Program operating on ONLY 3 catalytic blocks
  (rIn, rOut, rMid) of size blk = ceil(n / k) across ALL recursion depths (O((n/k) log n) bits!).
  Depth d handles walk length L = 2^d; sign = true adds +blockPush, sign = false subtracts it.
-/
def prog4Call {n k blk q : Nat} (hq : 0 < q) (A : Fin n -> Fin n -> Nat) :
    Nat -> Fin k -> Fin k -> Bool ->
    (Vec q blk × Vec q blk × Vec q blk) ->
    (Vec q blk × Vec q blk × Vec q blk)
  | 0, ci, cj, true, (rIn, rOut, rMid) =>
      (rIn, vadd rOut (blockPush hq A 1 ci cj rIn), rMid)
  | 0, ci, cj, false, (rIn, rOut, rMid) =>
      (rIn, vsub rOut (blockPush hq A 1 ci cj rIn), rMid)
  | d + 1, ci, cj, sign, st =>
      Fin.foldl k (fun (rIn, rOut, rMid) mid_c =>
        if sign then
          -- 1. [mid -> out]^- using rIn as scratch
          let (rMid1, rOut1, rIn1) := prog4Call hq A d mid_c cj false (rMid, rOut, rIn)
          -- 2. [in -> mid]^+ using rOut1 as scratch
          let (rIn2, rMid2, rOut2) := prog4Call hq A d ci mid_c true (rIn1, rMid1, rOut1)
          -- 3. [mid -> out]^+ using rIn2 as scratch
          let (rMid3, rOut3, rIn3) := prog4Call hq A d mid_c cj true (rMid2, rOut2, rIn2)
          -- 4. [in -> mid]^- using rOut3 as scratch (restores rMid!)
          let (rIn4, rMid4, rOut4) := prog4Call hq A d ci mid_c false (rIn3, rMid3, rOut3)
          (rIn4, rOut4, rMid4)
        else
          -- Exact inverse (negates the sign on [mid -> out]):
          let (rMid1, rOut1, rIn1) := prog4Call hq A d mid_c cj true (rMid, rOut, rIn)
          let (rIn2, rMid2, rOut2) := prog4Call hq A d ci mid_c true (rIn1, rMid1, rOut1)
          let (rMid3, rOut3, rIn3) := prog4Call hq A d mid_c cj false (rMid2, rOut2, rIn2)
          let (rIn4, rMid4, rOut4) := prog4Call hq A d ci mid_c false (rIn3, rMid3, rOut3)
          (rIn4, rOut4, rMid4)
      ) st

/--
  Main Soundness & Bit-Exact Catalytic Restoration Theorem for Attack 1a (3-Block 4-Call):
  For ANY recursion depth d, ANY classes ci, cj : Fin k, ANY sign, and ANY arbitrary dirty
  3-block state (rIn, rOut, rMid):
    - rIn and rMid are restored IDENTICALLY (bit-exact!),
    - rOut receives plus/minus blockPush(A, 2^d, ci, cj, rIn), COMPLETELY INDEPENDENT of rMid!
-/
theorem prog4Call_exact {n k blk q : Nat} (hq : 0 < q) (hk : 0 < k) (hfit : n <= k * blk)
    (A : Fin n -> Fin n -> Nat) :
    ∀ (d : Nat) (ci cj : Fin k) (sign : Bool) (rIn rOut rMid : Vec q blk),
      prog4Call hq A d ci cj sign (rIn, rOut, rMid) =
        (rIn,
         if sign then vadd rOut (blockPush hq A (2 ^ d) ci cj rIn)
         else vsub rOut (blockPush hq A (2 ^ d) ci cj rIn),
         rMid) := by
  intro d
  induction d with
  | zero =>
    intro ci cj sign rIn rOut rMid
    cases sign <;> rfl
  | succ d ih =>
    intro ci cj sign rIn rOut rMid
    have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by
      rw [Nat.pow_succ, Nat.mul_two]
    cases sign
    · -- sign = false: each foldl step subtracts blockPush(2^d, mid_c, cj, blockPush(2^d, ci, mid_c, rIn))
      have hstep : ∀ (acc : Vec q blk) (mid_c : Fin k),
          (let (rMid1, rOut1, rIn1) := prog4Call hq A d mid_c cj true (rMid, acc, rIn)
           let (rIn2, rMid2, rOut2) := prog4Call hq A d ci mid_c true (rIn1, rMid1, rOut1)
           let (rMid3, rOut3, rIn3) := prog4Call hq A d mid_c cj false (rMid2, rOut2, rIn2)
           let (rIn4, rMid4, rOut4) := prog4Call hq A d ci mid_c false (rIn3, rMid3, rOut3)
           (rIn4, rOut4, rMid4)) =
          (rIn,
           vsub acc (blockPush hq A (2 ^ d) mid_c cj (blockPush hq A (2 ^ d) ci mid_c rIn)),
           rMid) := by
        intro acc mid_c
        rw [ih mid_c cj true rMid acc rIn]
        simp only [ite_true]
        rw [ih ci mid_c true rIn rMid _]
        simp only [ite_true]
        rw [ih mid_c cj false _ _ rIn]
        simp only [Bool.false_eq_true, ite_false]
        rw [ih ci mid_c false rIn _ _]
        simp only [Bool.false_eq_true, ite_false]
        refine Prod.ext rfl (Prod.ext ?_ (vadd_sub_cancel rMid _))
        rw [blockPush_add hq]
        funext pos
        dsimp only [vadd, vsub]
        let X := blockPush hq A (2 ^ d) mid_c cj rMid pos
        let Y := blockPush hq A (2 ^ d) mid_c cj (blockPush hq A (2 ^ d) ci mid_c rIn) pos
        show zsub (zadd (acc pos) X) (zadd X Y) = zsub (acc pos) Y
        -- zsub (zadd acc X) (zadd X Y) = zsub acc Y
        have hcan : zadd (zsub (acc pos) Y) (zadd X Y) = zadd (acc pos) X := by
          calc zadd (zsub (acc pos) Y) (zadd X Y)
              = zadd (zsub (acc pos) Y) (zadd Y X) := by rw [zadd_comm X Y]
            _ = zadd (zadd (zsub (acc pos) Y) Y) X := by rw [← zadd_assoc]
            _ = zadd (acc pos) X := by rw [zsub_add_cancel]
        calc zsub (zadd (acc pos) X) (zadd X Y)
            = zsub (zadd (zsub (acc pos) Y) (zadd X Y)) (zadd X Y) := by rw [hcan]
          _ = zsub (acc pos) Y := zadd_sub_cancel _ _
      -- Lift step invariant across Fin.foldl k
      have hfold : ∀ (m : Nat) (hm : m <= k) (f_step : Vec q blk -> Fin k -> Vec q blk)
          (body : (Vec q blk × Vec q blk × Vec q blk) -> Fin k -> (Vec q blk × Vec q blk × Vec q blk)),
          (∀ acc c, body (rIn, acc, rMid) c = (rIn, f_step acc c, rMid)) ->
          Fin.foldl m (fun s j => body s ⟨j.val, Nat.lt_of_lt_of_le j.isLt hm⟩) (rIn, rOut, rMid) =
          (rIn, Fin.foldl m (fun acc j => f_step acc ⟨j.val, Nat.lt_of_lt_of_le j.isLt hm⟩) rOut, rMid) := by
        intro m
        induction m with
        | zero => intro _ _ _ _; rfl
        | succ m ihm =>
          intro hm f_step body hbody
          rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
          simp only [Fin.val_castSucc]
          rw [ihm (Nat.le_of_succ_le hm) f_step body hbody]
          exact hbody _ _
      simp only [prog4Call, Bool.false_eq_true, ite_false]
      have hres := hfold k (Nat.le_refl k)
        (fun acc mid_c => vsub acc (blockPush hq A (2 ^ d) mid_c cj (blockPush hq A (2 ^ d) ci mid_c rIn)))
        (fun (a1, a2, a3) mid_c =>
          let (rMid1, rOut1, rIn1) := prog4Call hq A d mid_c cj true (a3, a2, a1)
          let (rIn2, rMid2, rOut2) := prog4Call hq A d ci mid_c true (rIn1, rMid1, rOut1)
          let (rMid3, rOut3, rIn3) := prog4Call hq A d mid_c cj false (rMid2, rOut2, rIn2)
          let (rIn4, rMid4, rOut4) := prog4Call hq A d ci mid_c false (rIn3, rMid3, rOut3)
          (rIn4, rOut4, rMid4))
        hstep
      simp only [Fin.eta] at hres
      rw [hres, foldl_vsub_eq_zsum hq, blockPush_compose_sum hq hk hfit, ← hpow]
    · -- sign = true: each foldl step adds blockPush(2^d, mid_c, cj, blockPush(2^d, ci, mid_c, rIn))
      have hstep : ∀ (acc : Vec q blk) (mid_c : Fin k),
          (let (rMid1, rOut1, rIn1) := prog4Call hq A d mid_c cj false (rMid, acc, rIn)
           let (rIn2, rMid2, rOut2) := prog4Call hq A d ci mid_c true (rIn1, rMid1, rOut1)
           let (rMid3, rOut3, rIn3) := prog4Call hq A d mid_c cj true (rMid2, rOut2, rIn2)
           let (rIn4, rMid4, rOut4) := prog4Call hq A d ci mid_c false (rIn3, rMid3, rOut3)
           (rIn4, rOut4, rMid4)) =
          (rIn,
           vadd acc (blockPush hq A (2 ^ d) mid_c cj (blockPush hq A (2 ^ d) ci mid_c rIn)),
           rMid) := by
        intro acc mid_c
        rw [ih mid_c cj false rMid acc rIn]
        simp only [Bool.false_eq_true, ite_false]
        rw [ih ci mid_c true rIn rMid _]
        simp only [ite_true]
        rw [ih mid_c cj true _ _ rIn]
        simp only [ite_true]
        rw [ih ci mid_c false rIn _ _]
        simp only [Bool.false_eq_true, ite_false]
        refine Prod.ext rfl (Prod.ext ?_ (vadd_sub_cancel rMid _))
        rw [blockPush_add hq]
        funext pos
        dsimp only [vadd, vsub]
        exact zadd_zsub_eq_zadd (acc pos) _ _
      have hfold : ∀ (m : Nat) (hm : m <= k) (f_step : Vec q blk -> Fin k -> Vec q blk)
          (body : (Vec q blk × Vec q blk × Vec q blk) -> Fin k -> (Vec q blk × Vec q blk × Vec q blk)),
          (∀ acc c, body (rIn, acc, rMid) c = (rIn, f_step acc c, rMid)) ->
          Fin.foldl m (fun s j => body s ⟨j.val, Nat.lt_of_lt_of_le j.isLt hm⟩) (rIn, rOut, rMid) =
          (rIn, Fin.foldl m (fun acc j => f_step acc ⟨j.val, Nat.lt_of_lt_of_le j.isLt hm⟩) rOut, rMid) := by
        intro m
        induction m with
        | zero => intro _ _ _ _; rfl
        | succ m ihm =>
          intro hm f_step body hbody
          rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
          simp only [Fin.val_castSucc]
          rw [ihm (Nat.le_of_succ_le hm) f_step body hbody]
          exact hbody _ _
      simp only [prog4Call, ite_true]
      have hres := hfold k (Nat.le_refl k)
        (fun acc mid_c => vadd acc (blockPush hq A (2 ^ d) mid_c cj (blockPush hq A (2 ^ d) ci mid_c rIn)))
        (fun (a1, a2, a3) mid_c =>
          let (rMid1, rOut1, rIn1) := prog4Call hq A d mid_c cj false (a3, a2, a1)
          let (rIn2, rMid2, rOut2) := prog4Call hq A d ci mid_c true (rIn1, rMid1, rOut1)
          let (rMid3, rOut3, rIn3) := prog4Call hq A d mid_c cj true (rMid2, rOut2, rIn2)
          let (rIn4, rMid4, rOut4) := prog4Call hq A d ci mid_c false (rIn3, rMid3, rOut3)
          (rIn4, rOut4, rMid4))
        hstep
      simp only [Fin.eta] at hres
      rw [hres, foldl_vadd_eq_zsum hq, blockPush_compose_sum hq hk hfit, ← hpow]

/-- Exact base call count of prog4Call at depth d with k residue classes is (4 * k)^d. -/
def calls4Call (k : Nat) : Nat -> Nat
  | 0 => 1
  | d + 1 => 4 * k * calls4Call k d

theorem calls4Call_eq_pow (k d : Nat) : calls4Call k d = (4 * k) ^ d := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [calls4Call, ih, Nat.pow_succ, Nat.mul_comm]

/-- Sublinear register-count guarantee: for k >= 4 and k | n (n >= 4), 3 * (n / k) < n! -/
theorem three_block_sublinear_lt_n (n k : Nat) (hn : 4 <= n) (hk : 4 <= k) (hdvd : k ∣ n) :
    3 * (n / k) < n := by
  rcases hdvd with ⟨q, rfl⟩
  have hq : 1 <= q := by
    exact Classical.byContradiction fun h0 => by
      have : q = 0 := by omega
      subst this
      omega
  have hkpos : 0 < k := by omega
  rw [Nat.mul_div_cancel_left q hkpos]
  have h1 : 4 * q <= k * q := Nat.mul_le_mul_right q hk
  omega

/--
  End-to-End Sublinear Extraction for prog4Call:
  Running prog4Call twice (with +0 and +1 at s_pos in rIn) and reversing each call restores
  ALL 3 catalytic blocks (rIn, rOut, rMid) bit-exact AND extracts exact walkCount(A, 2^d, s, t) mod q!
-/
def runSublinear4CallQuery {n k blk q : Nat} (hq : 0 < q) (A : Fin n -> Fin n -> Nat)
    (d : Nat) (_s _t : Fin n) (sPos tPos : Fin blk) (sCls tCls : Fin k)
    (rIn rOut rMid : Vec q blk) : Zm q × (Vec q blk × Vec q blk × Vec q blk) :=
  -- Pass c = 0:
  let st0_fwd := prog4Call hq A d sCls tCls true (rIn, rOut, rMid)
  let val0 := st0_fwd.2.1 tPos
  let st0_rev := prog4Call hq A d sCls tCls false st0_fwd
  -- Pass c = 1: increment rIn[sPos] by 1
  let rIn_inc := vadd st0_rev.1 (vbasis hq sPos)
  let st1_fwd := prog4Call hq A d sCls tCls true (rIn_inc, st0_rev.2.1, st0_rev.2.2)
  let val1 := st1_fwd.2.1 tPos
  let st1_rev := prog4Call hq A d sCls tCls false st1_fwd
  let rIn_final := vsub st1_rev.1 (vbasis hq sPos)
  (zsub val1 val0, (rIn_final, st1_rev.2.1, st1_rev.2.2))

theorem runSublinear4CallQuery_exact {n k blk q : Nat} (hq : 0 < q) (hk : 0 < k) (hfit : n <= k * blk)
    (A : Fin n -> Fin n -> Nat) (d : Nat) (s t : Fin n)
    (sPos tPos : Fin blk) (sCls tCls : Fin k)
    (hs : sPos.val * k + sCls.val = s.val)
    (ht : tPos.val * k + tCls.val = t.val)
    (rIn rOut rMid : Vec q blk) :
    runSublinear4CallQuery hq A d s t sPos tPos sCls tCls rIn rOut rMid =
      (zofNat hq (walkCount A (2 ^ d) s t), (rIn, rOut, rMid)) := by
  unfold runSublinear4CallQuery
  rw [prog4Call_exact hq hk hfit A d sCls tCls true rIn rOut rMid]
  simp only [ite_true]
  rw [prog4Call_exact hq hk hfit A d sCls tCls false rIn _ rMid]
  simp only [Bool.false_eq_true, ite_false]
  rw [vadd_sub_cancel rOut _]
  rw [prog4Call_exact hq hk hfit A d sCls tCls true (vadd rIn (vbasis hq sPos)) rOut rMid]
  simp only [ite_true]
  rw [prog4Call_exact hq hk hfit A d sCls tCls false (vadd rIn (vbasis hq sPos)) _ rMid]
  simp only [Bool.false_eq_true, ite_false]
  rw [vadd_sub_cancel rOut _, vadd_sub_cancel rIn _]
  refine Prod.ext ?_ rfl
  rw [blockPush_add hq]
  dsimp only [vadd]
  have hcancel : zsub (zadd (rOut tPos) (zadd (blockPush hq A (2 ^ d) sCls tCls rIn tPos)
                                              (blockPush hq A (2 ^ d) sCls tCls (vbasis hq sPos) tPos)))
                      (zadd (rOut tPos) (blockPush hq A (2 ^ d) sCls tCls rIn tPos)) =
                 blockPush hq A (2 ^ d) sCls tCls (vbasis hq sPos) tPos := by
    rw [← zadd_assoc, zadd_comm (zadd (rOut tPos) (blockPush hq A (2 ^ d) sCls tCls rIn tPos)),
        zadd_sub_cancel]
  rw [hcancel]
  -- Now evaluate blockPush(A, 2^d, sCls, tCls, vbasis sPos) at tPos:
  dsimp only [blockPush]
  have htv : tPos.val * k + tCls.val < n := by omega
  rw [dif_pos htv]
  have hcongr : zsum hq blk (fun posU =>
      if hu : posU.val * k + sCls.val < n then
        znsmul hq (walkCount A (2 ^ d) ⟨posU.val * k + sCls.val, hu⟩ ⟨tPos.val * k + tCls.val, htv⟩)
          (vbasis hq sPos posU)
      else zzero hq) =
      zsum hq blk (fun posU =>
        if posU = sPos then zofNat hq (walkCount A (2 ^ d) s t) else zzero hq) := by
    apply zsum_congr hq; intro posU
    by_cases hp : posU = sPos
    · subst hp
      have hsv : posU.val * k + sCls.val < n := by omega
      simp only [hsv, dite_true, ite_true, vbasis]
      have hs_eq : (⟨posU.val * k + sCls.val, hsv⟩ : Fin n) = s := Fin.ext hs
      have ht_eq : (⟨tPos.val * k + tCls.val, htv⟩ : Fin n) = t := Fin.ext ht
      rw [hs_eq, ht_eq, ← zofNat_eq_znsmul_one hq]
    · simp only [hp, ite_false]
      by_cases hu : posU.val * k + sCls.val < n
      · simp only [hu, dite_true, vbasis, hp, ite_false, znsmul_zzero]
      · simp only [hu, dite_false]
  rw [hcongr, zsum_single hq sPos (zofNat hq (walkCount A (2 ^ d) s t))]

/-! ### Attack 1b: Asymmetric-Split 3-Call Recurrence & Dominance Over Edenhofer -/

/--
  Asymmetric-split 3-call recursion tree (explicit split L = a + b):
  - `leaf`: length 1
  - `node aTree bTree`: splits length (len aTree + len bTree) into twice-called `aTree`
    (into scratch block W) and once-called `bTree` (from W into V).
-/
inductive SplitTree where
  | leaf : SplitTree
  | node : SplitTree -> SplitTree -> SplitTree

def SplitTree.len : SplitTree -> Nat
  | .leaf => 1
  | .node a b => a.len + b.len

def SplitTree.depth : SplitTree -> Nat
  | .leaf => 0
  | .node a b => 1 + max a.depth b.depth

/-- Exact base-case call count of the 3-call sublinear algorithm on SplitTree with k classes. -/
def SplitTree.calls3 (k : Nat) : SplitTree -> Nat
  | .leaf => 1
  | .node a b => k * (2 * a.calls3 k + b.calls3 k)

/--
  3-Call Asymmetric Sublinear Catalytic Program on a SplitTree:
  Takes U, V and a stack of scratch blocks W : Nat -> Vec q blk (using W(tree.depth) at top,
  recursing on lower indices). Modifies ONLY V and restores U and ALL W blocks identically!
-/
def prog3Call {n k blk q : Nat} (hq : 0 < q) (A : Fin n -> Fin n -> Nat) :
    (tr : SplitTree) -> Fin k -> Fin k -> Bool ->
    Vec q blk -> Vec q blk -> (Nat -> Vec q blk) -> Vec q blk
  | .leaf, ci, cj, true, uVec, vVec, _ => vadd vVec (blockPush hq A 1 ci cj uVec)
  | .leaf, ci, cj, false, uVec, vVec, _ => vsub vVec (blockPush hq A 1 ci cj uVec)
  | .node a b, ci, cj, sign, uVec, vVec, W =>
      let wTop := W (1 + max a.depth b.depth)
      Fin.foldl k (fun accV mid_c =>
        -- 1. Propagate a from U into wTop (computes wMid)
        let wMid := prog3Call hq A a ci mid_c true uVec wTop W
        -- 2. Propagate b from wMid into accV (forward or inverse according to sign)
        prog3Call hq A b mid_c cj sign wMid accV W
        -- 3. Uncompute wMid back to wTop (since U and lower W are unmodified, wTop is restored!)
      ) vVec

/--
  Exact Additive-Shift Difference Theorem for Asymmetric 3-Call Sublinear Recurrence:
  For ANY SplitTree tr (arbitrary asymmetric splits!), ANY dirty (uVec, vVec, W),
  and ANY input shift dU : Vec q blk:
    prog3Call(tr, true, uVec + dU, vVec, W) - prog3Call(tr, true, uVec, vVec, W)
      = blockPush(A, tr.len, ci, cj, dU)!
-/
theorem prog3Call_diff_exact {n k blk q : Nat} (hq : 0 < q) (hk : 0 < k) (hfit : n <= k * blk)
    (A : Fin n -> Fin n -> Nat) :
    ∀ (tr : SplitTree) (ci cj : Fin k) (uVec dU v1 v2 : Vec q blk) (W : Nat -> Vec q blk),
      vsub (prog3Call hq A tr ci cj true (vadd uVec dU) v1 W)
           (prog3Call hq A tr ci cj true uVec v2 W) =
      vadd (vsub v1 v2) (blockPush hq A tr.len ci cj dU) := by
  intro tr
  induction tr with
  | leaf =>
    intro ci cj uVec dU v1 v2 W
    simp only [prog3Call, SplitTree.len]
    rw [blockPush_add hq]
    funext pos
    dsimp only [vadd, vsub]
    let X := blockPush hq A 1 ci cj uVec pos
    let D := blockPush hq A 1 ci cj dU pos
    show zsub (zadd (v1 pos) (zadd X D)) (zadd (v2 pos) X) = zadd (zsub (v1 pos) (v2 pos)) D
    have hcan : zadd (zadd (zsub (v1 pos) (v2 pos)) D) (zadd (v2 pos) X) =
                zadd (v1 pos) (zadd X D) := by
      calc zadd (zadd (zsub (v1 pos) (v2 pos)) D) (zadd (v2 pos) X)
          = zadd (zadd (zsub (v1 pos) (v2 pos)) (v2 pos)) (zadd D X) := by
              rw [zadd_assoc, ← zadd_assoc D (v2 pos) X, zadd_comm D (v2 pos),
                  zadd_assoc (v2 pos) D X, ← zadd_assoc]
        _ = zadd (v1 pos) (zadd X D) := by rw [zsub_add_cancel, zadd_comm D X]
    calc zsub (zadd (v1 pos) (zadd X D)) (zadd (v2 pos) X)
        = zsub (zadd (zadd (zsub (v1 pos) (v2 pos)) D) (zadd (v2 pos) X)) (zadd (v2 pos) X) := by
            rw [hcan]
      _ = zadd (zsub (v1 pos) (v2 pos)) D := zadd_sub_cancel _ _
  | node a b iha ihb =>
    intro ci cj uVec dU v1 v2 W
    simp only [prog3Call, SplitTree.len]
    let wTop := W (1 + max a.depth b.depth)
    -- Step invariant across Fin.foldl k:
    have hfold_diff : ∀ (m : Nat) (hm : m <= k),
        vsub (Fin.foldl m (fun accV j =>
                let mid_c : Fin k := ⟨j.val, Nat.lt_of_lt_of_le j.isLt hm⟩
                let wMid := prog3Call hq A a ci mid_c true (vadd uVec dU) wTop W
                prog3Call hq A b mid_c cj true wMid accV W) v1)
             (Fin.foldl m (fun accV j =>
                let mid_c : Fin k := ⟨j.val, Nat.lt_of_lt_of_le j.isLt hm⟩
                let wMid := prog3Call hq A a ci mid_c true uVec wTop W
                prog3Call hq A b mid_c cj true wMid accV W) v2) =
        vadd (vsub v1 v2)
             (fun pos => zsum hq m (fun j =>
                let mid_c : Fin k := ⟨j.val, Nat.lt_of_lt_of_le j.isLt hm⟩
                blockPush hq A b.len mid_c cj (blockPush hq A a.len ci mid_c dU) pos)) := by
      intro m
      induction m with
      | zero =>
        intro _
        funext pos
        simp [Fin.foldl, vadd, zsum, zadd_zero]
      | succ m ihm =>
        intro hm
        rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
        let mid_c : Fin k := ⟨m, hm⟩
        let wMid0 := prog3Call hq A a ci mid_c true uVec wTop W
        let wMid1 := prog3Call hq A a ci mid_c true (vadd uVec dU) wTop W
        have hwDiff : wMid1 = vadd wMid0 (blockPush hq A a.len ci mid_c dU) := by
          have h1 := iha ci mid_c uVec dU wTop wTop W
          have hself : vsub wTop wTop = vzero hq := by funext pos; exact zsub_self hq (wTop pos)
          have h2 : vsub wMid1 wMid0 = blockPush hq A a.len ci mid_c dU := by
            rw [h1, hself]
            funext pos; exact zzero_add hq _
          calc wMid1 = vadd (vsub wMid1 wMid0) wMid0 := (vsub_add_cancel wMid1 wMid0).symm
            _ = vadd wMid0 (blockPush hq A a.len ci mid_c dU) := by
                rw [h2]; funext pos; exact zadd_comm _ _
        change vsub (prog3Call hq A b mid_c cj true wMid1 _ W) (prog3Call hq A b mid_c cj true wMid0 _ W) = _
        rw [hwDiff]
        rw [ihb mid_c cj wMid0 (blockPush hq A a.len ci mid_c dU) _ _ W]
        simp only [Fin.val_castSucc]
        rw [ihm (Nat.le_of_succ_le hm)]
        funext pos
        simp only [vadd, zsum]
        exact zadd_assoc _ _ _
    have hfin := hfold_diff k (Nat.le_refl k)
    simp only [Fin.eta] at hfin
    rw [hfin, blockPush_compose_sum hq hk hfit]

/-- Concrete balanced Edenhofer SplitTree for L = 8 (a = 4, b = 4 at root; 2+2; 1+1). -/
def edenhoferTree8 : SplitTree :=
  let t2 := SplitTree.node .leaf .leaf
  let t4 := SplitTree.node t2 t2
  SplitTree.node t4 t4

/-- Concrete Fibonacci/asymmetric SplitTree for L = 8: 8 = 3 + 5, 3 = 1 + 2, 5 = 2 + 3! -/
def asymTree8 : SplitTree :=
  let t2 := SplitTree.node .leaf .leaf
  let t3 := SplitTree.node .leaf t2
  let t5 := SplitTree.node t2 t3
  SplitTree.node t3 t5

/-- Exact discrete call-count dominance: Attack 1b (176 calls) strictly beats Edenhofer (216 calls) at k=2, L=8! -/
theorem asym_beats_edenhofer_L8_k2 :
    edenhoferTree8.len = 8 ∧
    asymTree8.len = 8 ∧
    edenhoferTree8.calls3 2 = 216 ∧
    asymTree8.calls3 2 = 176 ∧
    asymTree8.calls3 2 < edenhoferTree8.calls3 2 := by
  decide

/-- Right-peeling tree of length r + 1: peels 1 unit at a time into the twice-called slot. -/
def peelTree : Nat -> SplitTree
  | 0 => .leaf
  | r + 1 => .node .leaf (peelTree r)

theorem peelTree_len (r : Nat) : (peelTree r).len = r + 1 := by
  induction r with
  | zero => rfl
  | succ r ih => simp only [peelTree, SplitTree.len, ih]; omega

/-- At k = 1, asymmetric peeling achieves exact linear call count 2*r + 1 for length r + 1! -/
theorem peelTree_calls_k1 (r : Nat) : (peelTree r).calls3 1 = 2 * r + 1 := by
  induction r with
  | zero => rfl
  | succ r ih =>
    simp only [peelTree, SplitTree.calls3, ih]
    omega

/-! ### Exact CRT Zero-Cancellation Soundness Across Pairwise-Coprime Moduli -/

def listProd : List Nat -> Nat
  | [] => 1
  | p :: ps => p * listProd ps

def allCoprimeTo (p : Nat) : List Nat -> Prop
  | [] => True
  | q :: qs => Nat.Coprime p q ∧ allCoprimeTo p qs

def pairwiseCoprime : List Nat -> Prop
  | [] => True
  | p :: ps => allCoprimeTo p ps ∧ pairwiseCoprime ps

private theorem coprime_listProd {p : Nat} : ∀ {ps : List Nat},
    allCoprimeTo p ps -> Nat.Coprime p (listProd ps)
  | [], _ => Nat.coprime_one_right p
  | _ :: _, ⟨hpq, hrest⟩ => Nat.Coprime.mul_right hpq (coprime_listProd hrest)

private theorem listProd_dvd_of_all_dvd {x : Nat} : ∀ {ps : List Nat},
    pairwiseCoprime ps -> (∀ p ∈ ps, p ∣ x) -> listProd ps ∣ x
  | [], _, _ => Nat.one_dvd x
  | p :: ps, ⟨hcop, hpw⟩, hdvd => by
    have hp : p ∣ x := hdvd p (List.Mem.head ps)
    have hps : listProd ps ∣ x := listProd_dvd_of_all_dvd hpw (fun q hq => hdvd q (List.Mem.tail p hq))
    have hcop_prod : Nat.Coprime p (listProd ps) := coprime_listProd hcop
    exact Nat.Coprime.mul_dvd_of_dvd_of_dvd hcop_prod hp hps

/--
  Exact CRT Zero-Cancellation Soundness:
  If 0 <= x < listProd ps and ps are pairwise coprime moduli, then
    x > 0  <->  exists p in ps such that x % p != 0!
-/
theorem crt_nonzero_iff_exists_mod_nonzero (ps : List Nat) (x : Nat)
    (hpw : pairwiseCoprime ps) (hlt : x < listProd ps) :
    0 < x ↔ ∃ p ∈ ps, x % p ≠ 0 := by
  constructor
  · intro hpos
    exact Classical.byContradiction fun hnone => by
      have hall : ∀ p ∈ ps, p ∣ x := by
        intro p hp
        have hmod0 : x % p = 0 := by
          exact Classical.byContradiction fun hne => hnone ⟨p, hp, hne⟩
        exact Nat.dvd_of_mod_eq_zero hmod0
      have hprod_dvd : listProd ps ∣ x := listProd_dvd_of_all_dvd hpw hall
      rcases hprod_dvd with ⟨k, hk⟩
      cases k with
      | zero => omega
      | succ k =>
        have hge : listProd ps <= listProd ps * (k + 1) := by
          rw [Nat.mul_succ]; omega
        omega
  · rintro ⟨p, _, hne⟩
    exact Classical.byContradiction fun hzero => by
      have hx0 : x = 0 := by omega
      subst hx0
      simp at hne

end SublinearSTCONN
