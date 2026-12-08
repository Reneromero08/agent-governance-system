import CatalyticSTCONN.ModArith

/-!
  CatalyticSTCONN.ThresholdGadget
  Formal verification of:
    1. The 8-Step Indirect-Address Catalytic Zero-Test / Boolean Thresholding Gadget
       (for ANY modulus m >= 2, ANY scalar c : Zm m, ANY dirty state (R0, tau0, H0), ANY x : Zm m).
    2. Coordinator #117's Fused Telescoping 2(r+1)-Call Indirect-Address Gadget
       (for ANY m >= 2, ANY r : Nat, ANY scalar c : Zm m, ANY dirty state (W0, tau0, H0), ANY x : Zm m),
       including exact loop invariant, simultaneous cleanup restoration of W, tau, H, and exact call count 2*(r+1).
    3. The 5-Step Non-Restoring Thresholding Gadget + Exact Inverse Restoration,
       and the 2-Stage CRT PopCount Zero-Test Equivalence (Candidate A3).
-/

namespace CatalyticSTCONN

section TableUpdate

variable {α β : Type} [DecidableEq α]

/-- Pointwise table update at address idx. -/
def tblUpdate (H : α -> β) (idx : α) (val : β) : α -> β :=
  fun u => if u = idx then val else H u

theorem tblUpdate_same (H : α -> β) (idx : α) (val : β) :
    tblUpdate H idx val idx = val := by
  simp [tblUpdate]

theorem tblUpdate_other (H : α -> β) (idx u : α) (val : β) (h : u ≠ idx) :
    tblUpdate H idx val u = H u := by
  simp [tblUpdate, h]

theorem tblUpdate_overwrite (H : α -> β) (idx : α) (v1 v2 : β) :
    tblUpdate (tblUpdate H idx v1) idx v2 = tblUpdate H idx v2 := by
  funext u
  by_cases h : u = idx
  · simp [tblUpdate, h]
  · simp [tblUpdate, h]

theorem tblUpdate_self (H : α -> β) (idx : α) :
    tblUpdate H idx (H idx) = H := by
  funext u
  by_cases h : u = idx
  · subst h; simp [tblUpdate]
  · simp [tblUpdate, h]

end TableUpdate

-- ---------------------------------------------------------------------------
-- 1. Standalone 8-Step Indirect-Address Catalytic Zero-Test Gadget
-- ---------------------------------------------------------------------------

/-- State of the single-entry catalytic thresholding gadget over Zm m. -/
structure GadgetState (m : Nat) where
  R : Zm m
  tau : Zm m
  H : Zm m -> Zm m

/-- Exact 8-step indirect-address catalytic zero-test / Boolean thresholding gadget:
    1. R   <- R - H[tau]
    2. tau <- tau + x           [Oracle Call #1]
    3. H[tau] <- H[tau] - c
    4. tau <- tau - x           [Oracle Call #2]
    5. R   <- R + H[tau] + c
    6. tau <- tau + x           [Oracle Call #3]
    7. H[tau] <- H[tau] + c
    8. tau <- tau - x           [Oracle Call #4]
-/
def run8Step {m : Nat} (c x : Zm m) (st : GadgetState m) : GadgetState m :=
  let r1 := zsub st.R (st.H st.tau)
  let t2 := zadd st.tau x
  let h3 := tblUpdate st.H t2 (zsub (st.H t2) c)
  let t4 := zsub t2 x
  let r5 := zadd (zadd r1 (h3 t4)) c
  let t6 := zadd t4 x
  let h7 := tblUpdate h3 t6 (zadd (h3 t6) c)
  let t8 := zsub t6 x
  { R := r5, tau := t8, H := h7 }

/-- Nonzero indicator scaled by c in Zm m. -/
def nzIndicator {m : Nat} (hm : 0 < m) (c x : Zm m) : Zm m :=
  if x.val = 0 then zzero hm else c

/-- MAIN THEOREM 1: Exactness and Complete Catalytic Restoration of the 8-Step Gadget.
    For ANY modulus m >= 2 (in fact any m > 0), ANY c : Zm m, ANY x : Zm m,
    and ANY arbitrary dirty initial state (R0, tau0, H0):
      (a) tau is restored identically: final.tau = st.tau
      (b) H is restored identically at EVERY index u: final.H u = st.H u
      (c) R receives exact Boolean threshold: final.R = R0 + (if x = 0 then 0 else c)
-/
theorem gadget_8step_exact {m : Nat} (hm : 0 < m) (c x : Zm m) (st : GadgetState m) :
    let res := run8Step c x st
    res.tau = st.tau /\
    (forall u : Zm m, res.H u = st.H u) /\
    res.R = zadd st.R (nzIndicator hm c x) := by
  dsimp only [run8Step, nzIndicator]
  have ht4 : zsub (zadd st.tau x) x = st.tau := zadd_sub_cancel st.tau x
  have ht6 : zadd (zsub (zadd st.tau x) x) x = zadd st.tau x := by rw [ht4]
  have ht8 : zsub (zadd (zsub (zadd st.tau x) x) x) x = st.tau := by rw [ht6, zadd_sub_cancel]
  refine ⟨ht8, ?_, ?_⟩
  · -- Part (b): H is restored identically at every index u : Zm m
    intro u
    rw [ht6]
    by_cases hu : u = zadd st.tau x
    · subst hu
      simp only [tblUpdate, ↓reduceIte]
      exact zsub_add_cancel (st.H (zadd st.tau x)) c
    · simp [tblUpdate, hu]
  · -- Part (c): R receives R0 + (if x.val = 0 then 0 else c)
    rw [ht4]
    by_cases hx : x.val = 0
    · simp only [hx, ↓reduceIte, zadd_zero]
      have heq : st.tau = zadd st.tau x := ((zadd_eq_left_iff st.tau x).mpr hx).symm
      have hread : tblUpdate st.H (zadd st.tau x) (zsub (st.H (zadd st.tau x)) c) st.tau =
          zsub (st.H st.tau) c := by
        rw [← heq]
        simp [tblUpdate]
      rw [hread, zadd_assoc, zsub_add_cancel, zsub_add_cancel]
    · simp only [hx, ↓reduceIte]
      have hne : st.tau ≠ zadd st.tau x := by
        intro heq
        exact hx ((zadd_eq_left_iff st.tau x).mp heq.symm)
      have hread : tblUpdate st.H (zadd st.tau x) (zsub (st.H (zadd st.tau x)) c) st.tau =
          st.H st.tau := by
        simp [tblUpdate, hne]
      rw [hread, zsub_add_cancel]

-- ---------------------------------------------------------------------------
-- 2. Non-Restoring 5-Step Gadget + Exact Inverse (2 Calls per Level)
-- ---------------------------------------------------------------------------

/-- Forward 5-step non-restoring thresholding gadget (2 oracle calls: +x and -x).
    Leaves tau restored, R shifted by nzIndicator c x, and H shifted by -c at (tau + x). -/
def run5StepFwd {m : Nat} (c x : Zm m) (st : GadgetState m) : GadgetState m :=
  let r1 := zsub st.R (st.H st.tau)
  let t2 := zadd st.tau x
  let h3 := tblUpdate st.H t2 (zsub (st.H t2) c)
  let t4 := zsub t2 x
  let r5 := zadd (zadd r1 (h3 t4)) c
  { R := r5, tau := t4, H := h3 }

/-- Exact step-by-step inverse of run5StepFwd (2 oracle calls: +x and -x). -/
def run5StepRev {m : Nat} (c x : Zm m) (st : GadgetState m) : GadgetState m :=
  let r4 := zsub (zsub st.R c) (st.H st.tau)
  let t3 := zadd st.tau x
  let h2 := tblUpdate st.H t3 (zadd (st.H t3) c)
  let t1 := zsub t3 x
  let r0 := zadd r4 (h2 t1)
  { R := r0, tau := t1, H := h2 }

theorem gadget_5step_fwd_exact {m : Nat} (hm : 0 < m) (c x : Zm m) (st : GadgetState m) :
    let res := run5StepFwd c x st
    res.tau = st.tau /\
    (forall u : Zm m, res.H u = if u = zadd st.tau x then zsub (st.H u) c else st.H u) /\
    res.R = zadd st.R (nzIndicator hm c x) := by
  dsimp only [run5StepFwd, nzIndicator]
  have ht4 : zsub (zadd st.tau x) x = st.tau := zadd_sub_cancel st.tau x
  refine ⟨ht4, ?_, ?_⟩
  · intro u
    by_cases hu : u = zadd st.tau x
    · subst hu; simp [tblUpdate]
    · simp [tblUpdate, hu]
  · rw [ht4]
    by_cases hx : x.val = 0
    · simp only [hx, ↓reduceIte, zadd_zero]
      have heq : st.tau = zadd st.tau x := ((zadd_eq_left_iff st.tau x).mpr hx).symm
      have hread : tblUpdate st.H (zadd st.tau x) (zsub (st.H (zadd st.tau x)) c) st.tau =
          zsub (st.H st.tau) c := by
        rw [← heq]; simp [tblUpdate]
      rw [hread, zadd_assoc, zsub_add_cancel, zsub_add_cancel]
    · simp only [hx, ↓reduceIte]
      have hne : st.tau ≠ zadd st.tau x := by
        intro heq; exact hx ((zadd_eq_left_iff st.tau x).mp heq.symm)
      have hread : tblUpdate st.H (zadd st.tau x) (zsub (st.H (zadd st.tau x)) c) st.tau =
          st.H st.tau := by
        simp [tblUpdate, hne]
      rw [hread, zsub_add_cancel]

/-- Exact round-trip restoration: run5StepRev c x (run5StepFwd c x st) = st! -/
theorem gadget_5step_roundtrip {m : Nat} (c x : Zm m) (st : GadgetState m) :
    let res := run5StepRev c x (run5StepFwd c x st)
    res.R = st.R /\ res.tau = st.tau /\ (forall u : Zm m, res.H u = st.H u) := by
  dsimp only [run5StepFwd, run5StepRev]
  have ht4 : zsub (zadd st.tau x) x = st.tau := zadd_sub_cancel st.tau x
  have hH : forall u : Zm m,
      tblUpdate (tblUpdate st.H (zadd st.tau x) (zsub (st.H (zadd st.tau x)) c))
        (zadd (zsub (zadd st.tau x) x) x)
        (zadd (tblUpdate st.H (zadd st.tau x) (zsub (st.H (zadd st.tau x)) c)
          (zadd (zsub (zadd st.tau x) x) x)) c) u = st.H u := by
    intro u
    rw [ht4]
    by_cases hu : u = zadd st.tau x
    · subst hu
      simp only [tblUpdate, ↓reduceIte]
      exact zsub_add_cancel _ _
    · simp [tblUpdate, hu]
  refine ⟨?_, ?_, hH⟩
  · rw [ht4]
    have hHtau :
        tblUpdate (tblUpdate st.H (zadd st.tau x) (zsub (st.H (zadd st.tau x)) c))
          (zadd st.tau x)
          (zadd (tblUpdate st.H (zadd st.tau x) (zsub (st.H (zadd st.tau x)) c) (zadd st.tau x)) c)
          st.tau = st.H st.tau := by
      have h := hH st.tau
      rw [ht4] at h
      exact h
    rw [zadd_sub_cancel, zadd_sub_cancel, ht4, hHtau, zsub_add_cancel]
  · rw [ht4, zadd_sub_cancel]

-- ---------------------------------------------------------------------------
-- 3. Coordinator #117 Fused Telescoping 2(r+1)-Call Gadget
-- ---------------------------------------------------------------------------

/-- One telescoping step (k -> k + 1) using ONLY 2 oracle calls (+x and -x).
    Identical in structure to run5StepFwd, leaving H shifted by an extra -c at (tau + x). -/
def telescopeStep {m : Nat} (c x : Zm m) (st : GadgetState m) : GadgetState m :=
  run5StepFwd c x st

/-- Run k telescoping steps sequentially (2*k oracle calls). -/
def telescopeLoop {m : Nat} (c x : Zm m) : Nat -> GadgetState m -> GadgetState m
  | 0, st => st
  | k + 1, st => telescopeStep c x (telescopeLoop c x k st)

/-- Simultaneous cleanup step (2 oracle calls: +x and -x) restoring BOTH H and W!
    1. W <- W - H[tau]
    2. tau <- tau + x              [Call 2r + 1]
    3. H[tau] <- H[tau] + r * c
    4. tau <- tau - x              [Call 2r + 2]
    5. W <- W + H[tau] - r * c
-/
def telescopeCleanup {m : Nat} (hm : 0 < m) (r : Nat) (c x : Zm m) (st : GadgetState m) : GadgetState m :=
  let rc := znsmul hm r c
  let w1 := zsub st.R (st.H st.tau)
  let t2 := zadd st.tau x
  let h3 := tblUpdate st.H t2 (zadd (st.H t2) rc)
  let t4 := zsub t2 x
  let w5 := zsub (zadd w1 (h3 t4)) rc
  { R := w5, tau := t4, H := h3 }

/-- Exact oracle call count of Coordinator #117's telescoping gadget vs standalone 8-step. -/
def telescopeOracleCalls (r : Nat) : Nat := 2 * r + 2
def standalone8StepOracleCalls (r : Nat) : Nat := 4 * r + 4

theorem telescope_calls_eq (r : Nat) : telescopeOracleCalls r = 2 * (r + 1) := by
  simp [telescopeOracleCalls]; omega

theorem telescope_calls_half_standalone (r : Nat) :
    2 * telescopeOracleCalls r = standalone8StepOracleCalls r := by
  simp [telescopeOracleCalls, standalone8StepOracleCalls]; omega

/-- LOOP INVARIANT THEOREM for Coordinator #117's Telescoping Gadget:
    After k iterations (for ANY k : Nat, ANY m > 0, ANY c, x : Zm m, ANY dirty state st):
      (a) tau_k = st.tau
      (b) H_k u = if u = st.tau + x then H_0 u - k * c else H_0 u
      (c) W_k = W_0 + k * nzIndicator(c, x)
-/
theorem telescopeLoop_invariant {m : Nat} (hm : 0 < m) (c x : Zm m) (k : Nat) (st : GadgetState m) :
    let res := telescopeLoop c x k st
    res.tau = st.tau /\
    (forall u : Zm m, res.H u = if u = zadd st.tau x then zsub (st.H u) (znsmul hm k c) else st.H u) /\
    res.R = zadd st.R (znsmul hm k (nzIndicator hm c x)) := by
  induction k with
  | zero =>
    simp [telescopeLoop, znsmul_zero, zsub_zero, zadd_zero]
  | succ k ih =>
    rcases ih with ⟨htau, hH, hR⟩
    have hstep := gadget_5step_fwd_exact hm c x (telescopeLoop c x k st)
    rcases hstep with ⟨hs_tau, hs_H, hs_R⟩
    change (run5StepFwd c x (telescopeLoop c x k st)).tau = st.tau /\
      (forall u : Zm m, (run5StepFwd c x (telescopeLoop c x k st)).H u =
        if u = zadd st.tau x then zsub (st.H u) (znsmul hm (k + 1) c) else st.H u) /\
      (run5StepFwd c x (telescopeLoop c x k st)).R = zadd st.R (znsmul hm (k + 1) (nzIndicator hm c x))
    refine ⟨?_, ?_, ?_⟩
    · rw [hs_tau, htau]
    · intro u
      rw [hs_H u, htau]
      by_cases hu : u = zadd st.tau x
      · simp only [hu, ↓reduceIte]
        rw [hH (zadd st.tau x)]
        simp only [↓reduceIte, znsmul_succ, zsub_sub_eq_zsub_zadd]
      · simp only [hu, ↓reduceIte]
        rw [hH u]
        simp only [hu, ↓reduceIte]
    · rw [hs_R, hR, zadd_assoc, ← znsmul_succ]

/-- MAIN THEOREM 2 (Coordinator #117 Simultaneous Restoration Theorem):
    Running r telescoping steps followed by the single 2-call simultaneous cleanup step
    restores W = W_0, tau = tau_0, AND H = H_0 IDENTICALLY at every index u : Zm m! -/
theorem telescope_full_restoration {m : Nat} (hm : 0 < m) (r : Nat) (c x : Zm m) (st : GadgetState m) :
    let final := telescopeCleanup hm r c x (telescopeLoop c x r st)
    final.R = st.R /\
    final.tau = st.tau /\
    (forall u : Zm m, final.H u = st.H u) := by
  have hinv := telescopeLoop_invariant hm c x r st
  rcases hinv with ⟨htau, hH, hR⟩
  dsimp only [telescopeCleanup]
  have ht2 : zadd (telescopeLoop c x r st).tau x = zadd st.tau x := by rw [htau]
  have ht4 : zsub (zadd (telescopeLoop c x r st).tau x) x = st.tau := by rw [ht2, zadd_sub_cancel]
  have hHfinal : forall u : Zm m,
      tblUpdate (telescopeLoop c x r st).H (zadd (telescopeLoop c x r st).tau x)
        (zadd ((telescopeLoop c x r st).H (zadd (telescopeLoop c x r st).tau x)) (znsmul hm r c)) u
      = st.H u := by
    intro u
    rw [ht2]
    by_cases hu : u = zadd st.tau x
    · subst hu
      simp only [tblUpdate, ↓reduceIte]
      rw [hH (zadd st.tau x)]
      simp only [↓reduceIte, zsub_add_cancel]
    · simp only [tblUpdate, hu, ↓reduceIte]
      rw [hH u]
      simp only [hu, ↓reduceIte]
  refine ⟨?_, ht4, hHfinal⟩
  rw [ht4, hHfinal st.tau, hR, htau, hH st.tau]
  by_cases hx : x.val = 0
  · have heq : st.tau = zadd st.tau x := ((zadd_eq_left_iff st.tau x).mpr hx).symm
    have hnz : nzIndicator hm c x = zzero hm := by simp [nzIndicator, hx]
    rw [hnz, znsmul_zero_right hm r, zadd_zero]
    simp only [heq.symm, ↓reduceIte]
    rw [zsub_zsub_right, zadd_assoc, zadd_comm (znsmul hm r c) (st.H st.tau),
        ← zadd_assoc, zsub_add_cancel, zadd_sub_cancel]
  · have hne : st.tau ≠ zadd st.tau x := by
      intro heq; exact hx ((zadd_eq_left_iff st.tau x).mp heq.symm)
    have hnz : nzIndicator hm c x = c := by simp [nzIndicator, hx]
    rw [hnz]
    simp only [hne, ↓reduceIte]
    rw [zadd_comm st.R (znsmul hm r c), ← zadd_sub_assoc, zadd_sub_assoc,
        zsub_add_cancel, zadd_comm, zadd_sub_cancel]
where
  znsmul_zero_right (hm : 0 < m) (k : Nat) : znsmul hm k (zzero hm) = zzero hm := by
    apply Fin.ext
    show (k * 0) % m = 0
    simp

-- ---------------------------------------------------------------------------
-- 4. 2-Stage CRT PopCount Zero-Test Theorem (Candidate A3)
-- ---------------------------------------------------------------------------

/-- Product of a list of natural numbers. -/
def listProd : List Nat -> Nat
  | [] => 1
  | q :: qs => q * listProd qs

/-- Popcount of nonzero residues of x modulo each q in qs. -/
def crtPopCount (x : Nat) : List Nat -> Nat
  | [] => 0
  | q :: qs => (if x % q = 0 then 0 else 1) + crtPopCount x qs

/-- Pairwise coprimality of a list of moduli. -/
def PairwiseCoprime : List Nat -> Prop
  | [] => True
  | q :: qs => (forall r, r ∈ qs -> Nat.Coprime q r) /\ PairwiseCoprime qs

theorem coprime_listProd {q : Nat} {qs : List Nat}
    (h : forall r, r ∈ qs -> Nat.Coprime q r) : Nat.Coprime q (listProd qs) := by
  induction qs with
  | nil => exact Nat.coprime_one_right q
  | cons r rs ih =>
    simp only [listProd]
    have hr : Nat.Coprime q r := h r (List.mem_cons_self ..)
    have hrs : Nat.Coprime q (listProd rs) := ih (fun u hu => h u (List.mem_cons_of_mem r hu))
    exact Nat.Coprime.mul_right hr hrs

theorem listProd_dvd_of_all_dvd {x : Nat} {qs : List Nat}
    (hcop : PairwiseCoprime qs)
    (hdvd : forall q, q ∈ qs -> q ∣ x) :
    listProd qs ∣ x := by
  induction qs with
  | nil => exact Nat.one_dvd x
  | cons q qs ih =>
    simp only [listProd]
    rcases hcop with ⟨hhead, htail⟩
    have hq : q ∣ x := hdvd q (List.mem_cons_self ..)
    have hqs : listProd qs ∣ x := ih htail (fun r hr => hdvd r (List.mem_cons_of_mem q hr))
    have hcp : Nat.Coprime q (listProd qs) := coprime_listProd hhead
    exact Nat.Coprime.mul_dvd_of_dvd_of_dvd hcp hq hqs

theorem crtPopCount_eq_zero_iff_all_dvd (x : Nat) (qs : List Nat) :
    crtPopCount x qs = 0 <-> (forall q, q ∈ qs -> q ∣ x) := by
  induction qs with
  | nil => simp [crtPopCount]
  | cons q qs ih =>
    simp only [crtPopCount]
    constructor
    · intro h r hr
      have h1 : (if x % q = 0 then 0 else 1) = 0 := by omega
      have h2 : crtPopCount x qs = 0 := by omega
      have hmod : x % q = 0 := by
        by_cases hm : x % q = 0
        · exact hm
        · simp [hm] at h1
      cases hr with
      | head => exact Nat.dvd_of_mod_eq_zero hmod
      | tail _ hmem => exact ih.mp h2 r hmem
    · intro h
      have hq : q ∣ x := h q (List.mem_cons_self ..)
      have hmod : x % q = 0 := Nat.mod_eq_zero_of_dvd hq
      have htail : crtPopCount x qs = 0 := ih.mpr (fun r hr => h r (List.mem_cons_of_mem q hr))
      simp [hmod, htail]

/-- MAIN THEOREM 3 (CRT PopCount Zero-Test Soundness for Candidate A3):
    For pairwise coprime moduli qs with listProd qs > x:
    crtPopCount x qs = 0 <-> x = 0! -/
theorem crtPopCount_zero_iff {x : Nat} {qs : List Nat}
    (hcop : PairwiseCoprime qs) (hlt : x < listProd qs) :
    crtPopCount x qs = 0 <-> x = 0 := by
  rw [crtPopCount_eq_zero_iff_all_dvd]
  constructor
  · intro hdvd
    have hprod : listProd qs ∣ x := listProd_dvd_of_all_dvd hcop hdvd
    rcases hprod with ⟨k, hk⟩
    cases k with
    | zero => omega
    | succ k' =>
      have : listProd qs <= listProd qs * (k' + 1) := Nat.le_mul_of_pos_right _ (Nat.succ_pos k')
      omega
  · intro hx q _
    subst hx
    exact Nat.dvd_zero q

end CatalyticSTCONN
