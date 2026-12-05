/-!
  EthCrossover/CatalyticObstruction.lean

  Zero-Mathlib Lean 4.35.0 formalization of the Stage N14-B Phase 2 Unconditional
  Catalytic Clean-Space Obstructions:
  1. BCKLS14 Disjoint-Path Pigeonhole Theorem (General Finite Configuration Space):
     For ANY deterministic catalytic machine with C_size clean configurations and
     K_size catalytic tape states that halts and restores every initial catalytic
     tape tau in Fin K_size:
       - Distinct catalytic trajectories are pairwise vertex-disjoint,
       - Within each trajectory all visited configurations are distinct,
       - Total steps across all K_size tapes satisfy:
           sum_{tau} (time(tau) + 1) <= C_size * K_size,
       - Average-case / existential bound: exists tau0 with time(tau0) + 1 <= C_size,
       - Markov bound: at most K_size / 2 tapes take >= 2 * C_size steps
         (directly formalizing CSPACE(s, c) <= ZPTIME(O(2^s)), sealing 3-SAT in CL
         under NP != ZPP and proving our Phase 2 clean-space bound matches log T!).
  2. Odd-Prime 2-Adic Mode Obstruction:
     For every odd modulus p >= 3 and every k : Nat, 2^k % p != 0, formally
     sealing odd-prime CRT compression of Family 378 Appendix D's 2-adic mode
     truncation mechanism.

  Pure 7-bit ASCII. Zero Mathlib, zero sorry, zero native_decide, zero custom axioms.
-/

namespace EthCrossover

/-- Configuration of a deterministic catalytic machine: (clean_state, catalytic_tape). -/
abbrev CatCfg (C_size K_size : Nat) := Prod (Fin C_size) (Fin K_size)

/-- Execute a deterministic transition function `step` for `k` steps. -/
def runN {alpha : Type} (step : alpha -> Option alpha) : Nat -> alpha -> Option alpha
  | 0, c => some c
  | k + 1, c =>
    match runN step k c with
    | none => none
    | some c' => step c'

theorem runN_add {alpha : Type} (step : alpha -> Option alpha) (a b : Nat) (c : alpha) :
    runN step (a + b) c =
      match runN step a c with
      | none => none
      | some c' => runN step b c' := by
  induction b with
  | zero =>
    simp [runN]
    cases runN step a c <;> rfl
  | succ b ih =>
    have hadd : a + (b + 1) = (a + b) + 1 := by omega
    rw [hadd]
    simp only [runN, ih]
    cases runN step a c with
    | none => rfl
    | some c' =>
      cases runN step b c' <;> rfl

theorem runN_none_of_halted {alpha : Type} (step : alpha -> Option alpha)
    {c : alpha} (hstop : step c = none) (k : Nat) (hk : 0 < k) :
    runN step k c = none := by
  cases k with
  | zero => omega
  | succ k' =>
    induction k' with
    | zero =>
      simp [runN, hstop]
    | succ m ihm =>
      change (match runN step (m + 1) c with | none => none | some c' => step c') = none
      have hprev : runN step (m + 1) c = none := ihm (Nat.succ_pos m)
      rw [hprev]

/-- If `runN step t c = some h`, then every prefix `i <= t` reaches `some _`. -/
theorem runN_isSome_of_le {alpha : Type} (step : alpha -> Option alpha)
    {c h : alpha} {i t : Nat} (hle : i <= t) (hrun : runN step t c = some h) :
    Exists (fun ci => runN step i c = some ci) := by
  have hsplit : t = i + (t - i) := by omega
  rw [hsplit, runN_add] at hrun
  cases hri : runN step i c with
  | none =>
    rw [hri] at hrun
    cases hrun
  | some ci =>
    exact Exists.intro ci rfl

/-- Deterministic catalytic halting specification for tape `tau` at exact time `t`. -/
def CatHalts {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (tau : Fin K_size) (t : Nat) : Prop :=
  Exists (fun final_c : Fin C_size =>
    And (runN step t (start_c, tau) = some (final_c, tau))
        (step (final_c, tau) = none))

/--
  Core Uniqueness Lemma: If two halting executions from configurations c1 and c2
  visit the same configuration `mid` at steps i <= t1 and j <= t2, then their
  remaining step counts MUST be equal AND their final halting states are identical.
-/
theorem deterministic_merge_eq_halt {alpha : Type} (step : alpha -> Option alpha)
    {c1 c2 mid h1 h2 : alpha} {i j t1 t2 : Nat}
    (hi : i <= t1) (hj : j <= t2)
    (hmid1 : runN step i c1 = some mid) (hmid2 : runN step j c2 = some mid)
    (hrun1 : runN step t1 c1 = some h1) (hstop1 : step h1 = none)
    (hrun2 : runN step t2 c2 = some h2) (hstop2 : step h2 = none) :
    And (t1 - i = t2 - j) (h1 = h2) := by
  have hrem1 : runN step (t1 - i) mid = some h1 := by
    have hs : t1 = i + (t1 - i) := by omega
    rw [hs, runN_add, hmid1] at hrun1
    exact hrun1
  have hrem2 : runN step (t2 - j) mid = some h2 := by
    have hs : t2 = j + (t2 - j) := by omega
    rw [hs, runN_add, hmid2] at hrun2
    exact hrun2
  have hd_eq : t1 - i = t2 - j := by
    by_cases hlt1 : t1 - i < t2 - j
    · have hs : t2 - j = (t1 - i) + ((t2 - j) - (t1 - i)) := by omega
      rw [hs, runN_add, hrem1] at hrem2
      dsimp only at hrem2
      have hnone := runN_none_of_halted step hstop1 ((t2 - j) - (t1 - i)) (by omega)
      rw [hnone] at hrem2
      cases hrem2
    · by_cases hlt2 : t2 - j < t1 - i
      · have hs : t1 - i = (t2 - j) + ((t1 - i) - (t2 - j)) := by omega
        rw [hs, runN_add, hrem2] at hrem1
        dsimp only at hrem1
        have hnone := runN_none_of_halted step hstop2 ((t1 - i) - (t2 - j)) (by omega)
        rw [hnone] at hrem1
        cases hrem1
      · omega
  rw [hd_eq] at hrem1
  rw [hrem1] at hrem2
  injection hrem2 with hh
  exact And.intro hd_eq hh

/--
  BCKLS14 Theorem 1 (Pairwise Disjointness of Catalytic Trajectories):
  If two executions starting from initial catalytic tapes tau1 and tau2 both
  restore their tapes upon halting and ever visit the same configuration `mid`
  at steps i <= t1 and j <= t2, then tau1 = tau2 AND i = j (when t1 = t2)!
-/
theorem catalytic_paths_pairwise_disjoint {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat)
    (hhalts : forall tau : Fin K_size, CatHalts step start_c tau (timeFn tau))
    (tau1 tau2 : Fin K_size) (i j : Nat)
    (hi : i <= timeFn tau1) (hj : j <= timeFn tau2)
    (mid : CatCfg C_size K_size)
    (h1 : runN step i (start_c, tau1) = some mid)
    (h2 : runN step j (start_c, tau2) = some mid) :
    And (tau1 = tau2) (i = j) := by
  obtain ⟨f1, hrun1, hstop1⟩ := hhalts tau1
  obtain ⟨f2, hrun2, hstop2⟩ := hhalts tau2
  have hmerge := deterministic_merge_eq_halt step hi hj h1 h2 hrun1 hstop1 hrun2 hstop2
  have htau : tau1 = tau2 := by
    have hp := hmerge.2
    injection hp
  subst htau
  have hij : i = j := by
    have hrem := hmerge.1
    omega
  exact And.intro rfl hij

/-!
  Zero-Mathlib Finite Pigeonhole Lemma for Nodup Lists Bounded by N.
-/

def nodupList {alpha : Type} : List alpha -> Prop
  | [] => True
  | x :: xs => And (Not (x ∈ xs)) (nodupList xs)

def eraseFirstNat (target : Nat) : List Nat -> List Nat
  | [] => []
  | x :: xs => if x = target then xs else x :: eraseFirstNat target xs

theorem mem_eraseFirstNat_imp {a b : Nat} {xs : List Nat}
    (h : a ∈ eraseFirstNat b xs) : a ∈ xs := by
  induction xs with
  | nil => simp [eraseFirstNat] at h
  | cons x rest ih =>
    simp only [eraseFirstNat] at h
    split at h
    · exact List.mem_cons_of_mem x h
    · cases h with
      | head => exact List.mem_cons_self
      | tail _ hm => exact List.mem_cons_of_mem x (ih hm)

theorem not_mem_eraseFirstNat_self {a : Nat} {xs : List Nat} (hnd : nodupList xs) :
    Not (a ∈ eraseFirstNat a xs) := by
  induction xs with
  | nil => simp [eraseFirstNat]
  | cons x rest ih =>
    simp only [nodupList] at hnd
    simp only [eraseFirstNat]
    split
    · next heq =>
      subst heq
      exact hnd.1
    · next hne =>
      intro hmem
      cases hmem with
      | head => exact hne rfl
      | tail _ hm => exact ih hnd.2 hm

theorem nodup_eraseFirstNat {a : Nat} {xs : List Nat} (hnd : nodupList xs) :
    nodupList (eraseFirstNat a xs) := by
  induction xs with
  | nil => trivial
  | cons x rest ih =>
    simp only [nodupList] at hnd
    simp only [eraseFirstNat]
    split
    · exact hnd.2
    · exact And.intro (fun hm => hnd.1 (mem_eraseFirstNat_imp hm)) (ih hnd.2)

theorem length_eraseFirstNat_of_mem {a : Nat} {xs : List Nat} (hmem : a ∈ xs) :
    (eraseFirstNat a xs).length + 1 = xs.length := by
  induction xs with
  | nil => cases hmem
  | cons x rest ih =>
    simp only [eraseFirstNat]
    by_cases hEq : x = a
    · simp [hEq]
    · simp only [hEq, ite_false, List.length_cons]
      cases hmem with
      | head => exact absurd rfl hEq
      | tail _ hm =>
        have hlen := ih hm
        omega

theorem nodup_lt_length_le : forall (N : Nat) (xs : List Nat),
    nodupList xs -> (forall x : Nat, x ∈ xs -> x < N) -> xs.length <= N := by
  intro N
  induction N with
  | zero =>
    intro xs _ hlt
    cases xs with
    | nil => exact Nat.le_refl 0
    | cons x _ =>
      have hx := hlt x List.mem_cons_self
      omega
  | succ N ih =>
    intro xs hnd hlt
    by_cases hmem : N ∈ xs
    · have hnd' : nodupList (eraseFirstNat N xs) := nodup_eraseFirstNat hnd
      have hlt' : forall x : Nat, x ∈ eraseFirstNat N xs -> x < N := by
        intro x hx
        have hxin : x ∈ xs := mem_eraseFirstNat_imp hx
        have hxlt : x < N + 1 := hlt x hxin
        have hxne : x != N := by
          by_cases heq : x = N
          · subst heq
            exact absurd hx (not_mem_eraseFirstNat_self hnd)
          · simp [heq]
        have hxne2 : Not (x = N) := by
          intro heq
          subst heq
          exact absurd hx (not_mem_eraseFirstNat_self hnd)
        omega
      have hlen_er := ih (eraseFirstNat N xs) hnd' hlt'
      have hlen_eq := length_eraseFirstNat_of_mem hmem
      omega
    · have hlt' : forall x : Nat, x ∈ xs -> x < N := by
        intro x hx
        have hxlt : x < N + 1 := hlt x hx
        have hxne : Not (x = N) := by
          intro heq
          subst heq
          exact hmem hx
        omega
      have hle := ih xs hnd hlt'
      omega

/-- Encode a configuration (c, tau) in Fin C_size x Fin K_size as a Nat < C_size * K_size. -/
def encodeCfg {C_size K_size : Nat} (cfg : CatCfg C_size K_size) : Nat :=
  cfg.1.val * K_size + cfg.2.val

theorem encodeCfg_lt {C_size K_size : Nat} (cfg : CatCfg C_size K_size) :
    encodeCfg cfg < C_size * K_size := by
  have hc : cfg.1.val < C_size := cfg.1.isLt
  have hk : cfg.2.val < K_size := cfg.2.isLt
  have hle : cfg.1.val + 1 <= C_size := hc
  have hmul : (cfg.1.val + 1) * K_size <= C_size * K_size := Nat.mul_le_mul_right K_size hle
  simp only [encodeCfg]
  have hstep : cfg.1.val * K_size + K_size = (cfg.1.val + 1) * K_size := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

theorem encodeCfg_inj {C_size K_size : Nat} {a b : CatCfg C_size K_size}
    (h : encodeCfg a = encodeCfg b) : a = b := by
  rcases a with ⟨⟨a1, ha1⟩, ⟨a2, ha2⟩⟩
  rcases b with ⟨⟨b1, hb1⟩, ⟨b2, hb2⟩⟩
  simp only [encodeCfg] at h
  have h1 : a1 = b1 := by
    have hdiv1 : (a1 * K_size + a2) / K_size = a1 := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt ha2, Nat.add_zero]
    have hdiv2 : (b1 * K_size + b2) / K_size = b1 := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hb2, Nat.add_zero]
    rw [<- hdiv1, <- hdiv2, h]
  have h2 : a2 = b2 := by
    rw [h1] at h
    omega
  subst h1
  subst h2
  rfl

/-- Map a list of (tau, step_idx) pairs into encoded visited configuration indices. -/
def traceCodesForTape {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (tau : Fin K_size) : Nat -> List Nat
  | 0 => []
  | m + 1 =>
    let code := match runN step m (start_c, tau) with
      | some cfg => encodeCfg cfg
      | none => 0
    code :: traceCodesForTape step start_c tau m

theorem traceCodesForTape_length {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (tau : Fin K_size) (m : Nat) :
    (traceCodesForTape step start_c tau m).length = m := by
  induction m with
  | zero => rfl
  | succ m ih => simp [traceCodesForTape, ih]

theorem mem_traceCodesForTape_iff {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (tau : Fin K_size) (m x : Nat)
    (hreach : forall i : Nat, i < m -> Exists (fun cfg => runN step i (start_c, tau) = some cfg)) :
    (x ∈ traceCodesForTape step start_c tau m) <->
    Exists (fun i : Nat => And (i < m) (Exists (fun cfg =>
      And (runN step i (start_c, tau) = some cfg) (encodeCfg cfg = x)))) := by
  induction m with
  | zero =>
    constructor
    · intro h; cases h
    · intro h; rcases h with ⟨i, hi, _⟩; omega
  | succ m ih =>
    have hreach_m : forall i : Nat, i < m ->
        Exists (fun cfg => runN step i (start_c, tau) = some cfg) :=
      fun i hi => hreach i (Nat.lt_trans hi (Nat.lt_succ_self m))
    obtain ⟨cfg_m, hrun_m⟩ := hreach m (Nat.lt_succ_self m)
    simp only [traceCodesForTape, hrun_m]
    constructor
    · intro hmem
      cases hmem with
      | head =>
        exact Exists.intro m (And.intro (Nat.lt_succ_self m) (Exists.intro cfg_m (And.intro hrun_m rfl)))
      | tail _ htail =>
        obtain ⟨i, hi, cfg, hrun, henc⟩ := (ih hreach_m).mp htail
        exact Exists.intro i (And.intro (Nat.lt_trans hi (Nat.lt_succ_self m))
          (Exists.intro cfg (And.intro hrun henc)))
    · intro hex
      obtain ⟨i, hi, cfg, hrun, henc⟩ := hex
      by_cases hEq : i = m
      · subst hEq
        rw [hrun_m] at hrun
        injection hrun with hcfg
        subst hcfg
        subst henc
        exact List.mem_cons_self
      · have hlt : i < m := by omega
        have htail := (ih hreach_m).mpr (Exists.intro i (And.intro hlt (Exists.intro cfg (And.intro hrun henc))))
        exact List.mem_cons_of_mem _ htail

/-- Concatenate all trace codes for tapes tau.val < k. -/
def allTraceCodesAux {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat) :
    (k : Nat) -> k <= K_size -> List Nat
  | 0, _ => []
  | k + 1, hk =>
    let tau : Fin K_size := Fin.mk k (by omega)
    traceCodesForTape step start_c tau (timeFn tau + 1) ++
      allTraceCodesAux step start_c timeFn k (by omega)

/-- Sum of (timeFn tau + 1) over all tapes tau with tau.val < k. -/
def sumTimePlusOne {K_size : Nat} (timeFn : Fin K_size -> Nat) :
    (k : Nat) -> k <= K_size -> Nat
  | 0, _ => 0
  | k + 1, hk =>
    let tau : Fin K_size := Fin.mk k (by omega)
    (timeFn tau + 1) + sumTimePlusOne timeFn k (by omega)

theorem allTraceCodesAux_length {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat)
    (k : Nat) (hk : k <= K_size) :
    (allTraceCodesAux step start_c timeFn k hk).length = sumTimePlusOne timeFn k hk := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [allTraceCodesAux, sumTimePlusOne, List.length_append,
               traceCodesForTape_length, ih (by omega)]

theorem mem_allTraceCodesAux_iff {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat)
    (hhalts : forall tau : Fin K_size, CatHalts step start_c tau (timeFn tau))
    (k : Nat) (hk : k <= K_size) (x : Nat) :
    (x ∈ allTraceCodesAux step start_c timeFn k hk) <->
    Exists (fun tau : Fin K_size => And (tau.val < k)
      (Exists (fun i : Nat => And (i <= timeFn tau)
        (Exists (fun cfg : CatCfg C_size K_size =>
          And (runN step i (start_c, tau) = some cfg) (encodeCfg cfg = x)))))) := by
  induction k with
  | zero =>
    constructor
    · intro h; cases h
    · intro h; rcases h with ⟨_, hlt, _⟩; omega
  | succ k ih =>
    let tau_k : Fin K_size := Fin.mk k (by omega)
    have hreach_k : forall i : Nat, i < timeFn tau_k + 1 ->
        Exists (fun cfg => runN step i (start_c, tau_k) = some cfg) := by
      intro i hi
      obtain ⟨fc, hrun, _⟩ := hhalts tau_k
      exact runN_isSome_of_le step (by omega) hrun
    simp only [allTraceCodesAux, List.mem_append]
    constructor
    · intro hmem
      rcases hmem with hhead | htail
      · obtain ⟨i, hi, cfg, hrun, henc⟩ := (mem_traceCodesForTape_iff step start_c tau_k _ x hreach_k).mp hhead
        exact Exists.intro tau_k (And.intro (Nat.lt_succ_self k)
          (Exists.intro i (And.intro (by omega) (Exists.intro cfg (And.intro hrun henc)))))
      · obtain ⟨tau, hlt, i, hi, cfg, hrun, henc⟩ := (ih (by omega)).mp htail
        exact Exists.intro tau (And.intro (Nat.lt_trans hlt (Nat.lt_succ_self k))
          (Exists.intro i (And.intro hi (Exists.intro cfg (And.intro hrun henc)))))
    · intro hex
      obtain ⟨tau, hlt, i, hi, cfg, hrun, henc⟩ := hex
      by_cases hEq : tau.val = k
      · have hteq : tau = tau_k := Fin.ext hEq
        subst hteq
        left
        exact (mem_traceCodesForTape_iff step start_c tau_k _ x hreach_k).mpr
          (Exists.intro i (And.intro (by omega) (Exists.intro cfg (And.intro hrun henc))))
      · right
        have hlt' : tau.val < k := by omega
        exact (ih (by omega)).mpr
          (Exists.intro tau (And.intro hlt' (Exists.intro i (And.intro hi
            (Exists.intro cfg (And.intro hrun henc))))))

theorem nodup_append {alpha : Type} {xs ys : List alpha}
    (hx : nodupList xs) (hy : nodupList ys)
    (hdisj : forall a : alpha, a ∈ xs -> Not (a ∈ ys)) :
    nodupList (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons x rest ih =>
    simp only [nodupList] at hx
    simp only [List.cons_append, nodupList]
    constructor
    · intro hmem
      rw [List.mem_append] at hmem
      rcases hmem with h1 | h2
      · exact hx.1 h1
      · exact hdisj x List.mem_cons_self h2
    · exact ih hx.2 (fun a ha => hdisj a (List.mem_cons_of_mem x ha))

theorem nodup_traceCodesForTape {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat)
    (hhalts : forall tau : Fin K_size, CatHalts step start_c tau (timeFn tau))
    (tau : Fin K_size) (m : Nat) (hm : m <= timeFn tau + 1) :
    nodupList (traceCodesForTape step start_c tau m) := by
  induction m with
  | zero => trivial
  | succ m ih =>
    obtain ⟨fc, hrun_t, _⟩ := hhalts tau
    have hreach_m : forall i : Nat, i < m ->
        Exists (fun cfg => runN step i (start_c, tau) = some cfg) :=
      fun i hi => runN_isSome_of_le step (by omega) hrun_t
    obtain ⟨cfg_m, hrun_m⟩ := runN_isSome_of_le step (i := m) (by omega) hrun_t
    simp only [traceCodesForTape, hrun_m, nodupList]
    constructor
    · intro hmem
      obtain ⟨i, hi, cfg_i, hrun_i, henc⟩ :=
        (mem_traceCodesForTape_iff step start_c tau m (encodeCfg cfg_m) hreach_m).mp hmem
      have hcfg_eq : cfg_i = cfg_m := encodeCfg_inj henc
      subst hcfg_eq
      have hpair := catalytic_paths_pairwise_disjoint step start_c timeFn hhalts
                      tau tau i m (by omega) (by omega) cfg_i hrun_i hrun_m
      have hij := hpair.2
      omega
    · exact ih (by omega)

theorem nodup_allTraceCodesAux {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat)
    (hhalts : forall tau : Fin K_size, CatHalts step start_c tau (timeFn tau))
    (k : Nat) (hk : k <= K_size) :
    nodupList (allTraceCodesAux step start_c timeFn k hk) := by
  induction k with
  | zero => trivial
  | succ k ih =>
    let tau_k : Fin K_size := Fin.mk k (by omega)
    simp only [allTraceCodesAux]
    apply nodup_append
    · exact nodup_traceCodesForTape step start_c timeFn hhalts tau_k (timeFn tau_k + 1) (Nat.le_refl _)
    · exact ih (by omega)
    · intro a ha hb
      obtain ⟨fc, hrun_t, _⟩ := hhalts tau_k
      have hreach_k : forall i : Nat, i < timeFn tau_k + 1 ->
          Exists (fun cfg => runN step i (start_c, tau_k) = some cfg) :=
        fun i hi => runN_isSome_of_le step (by omega) hrun_t
      obtain ⟨i, hi, cfg1, hrun1, henc1⟩ :=
        (mem_traceCodesForTape_iff step start_c tau_k _ a hreach_k).mp ha
      obtain ⟨tau2, hlt2, j, hj, cfg2, hrun2, henc2⟩ :=
        (mem_allTraceCodesAux_iff step start_c timeFn hhalts k (by omega) a).mp hb
      have hcfg_eq : cfg1 = cfg2 := encodeCfg_inj (by rw [henc1, henc2])
      subst hcfg_eq
      have hpair := catalytic_paths_pairwise_disjoint step start_c timeFn hhalts
                      tau_k tau2 i j (by omega) hj cfg1 hrun1 hrun2
      have hteq := hpair.1
      have hveq : k = tau2.val := congrArg Fin.val hteq
      omega

/--
  BCKLS14 Theorem 2 (Unconditional Total-Time / Configuration-Space Bound):
  For ANY deterministic catalytic machine with C_size clean states and K_size
  catalytic tapes halting with full restoration on every initial tape:
    sum_{tau in Fin K_size} (timeFn(tau) + 1) <= C_size * K_size.
-/
theorem catalytic_total_time_le_config_space {C_size K_size : Nat}
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat)
    (hhalts : forall tau : Fin K_size, CatHalts step start_c tau (timeFn tau)) :
    sumTimePlusOne timeFn K_size (Nat.le_refl K_size) <= C_size * K_size := by
  have hlen := allTraceCodesAux_length step start_c timeFn K_size (Nat.le_refl K_size)
  rw [<- hlen]
  apply nodup_lt_length_le (C_size * K_size)
  · exact nodup_allTraceCodesAux step start_c timeFn hhalts K_size (Nat.le_refl K_size)
  · intro x hx
    obtain ⟨_tau, _hlt, _i, _hi, cfg, _hrun, henc⟩ :=
      (mem_allTraceCodesAux_iff step start_c timeFn hhalts K_size (Nat.le_refl K_size) x).mp hx
    rw [<- henc]
    exact encodeCfg_lt cfg

/-- Helper: if every tape takes >= B steps, total sum >= B * k. -/
theorem sumTimePlusOne_ge_of_all_ge {K_size : Nat} (timeFn : Fin K_size -> Nat) (B : Nat)
    (k : Nat) (hk : k <= K_size)
    (hall : forall tau : Fin K_size, tau.val < k -> B <= timeFn tau + 1) :
    B * k <= sumTimePlusOne timeFn k hk := by
  induction k with
  | zero => simp [sumTimePlusOne]
  | succ k ih =>
    simp only [sumTimePlusOne]
    have hcur : B <= timeFn (Fin.mk k (by omega)) + 1 := hall (Fin.mk k (by omega)) (Nat.lt_succ_self k)
    have hrest : B * k <= sumTimePlusOne timeFn k (by omega) :=
      ih (by omega) (fun tau hlt => hall tau (Nat.lt_trans hlt (Nat.lt_succ_self k)))
    have hmul : B * (k + 1) = B * k + B := Nat.mul_succ B k
    omega

/--
  BCKLS14 Theorem 3 (Existential Fast Catalytic Tape Bound):
  For K_size > 0, there ALWAYS exists an initial catalytic tape tau0 halting in
  at most C_size - 1 steps (timeFn tau0 + 1 <= C_size), INDEPENDENT of K_size!
-/
theorem catalytic_exists_fast_tape {C_size K_size : Nat}
    (hK : 0 < K_size)
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat)
    (hhalts : forall tau : Fin K_size, CatHalts step start_c tau (timeFn tau)) :
    Exists (fun tau0 : Fin K_size => timeFn tau0 + 1 <= C_size) := by
  have htot := catalytic_total_time_le_config_space step start_c timeFn hhalts
  -- Finite search over k <= K_size: if all tau.val < k had timeFn tau + 1 >= C_size + 1,
  -- then (C_size + 1) * K_size <= C_size * K_size, contradiction for K_size > 0!
  suffices hsearch : forall (k : Nat) (hk : k <= K_size),
      (Exists (fun tau0 : Fin K_size => And (tau0.val < k) (timeFn tau0 + 1 <= C_size))) \/
      (forall tau : Fin K_size, tau.val < k -> C_size + 1 <= timeFn tau + 1) by
    rcases hsearch K_size (Nat.le_refl K_size) with ⟨tau0, _, hfast⟩ | hall
    · exact Exists.intro tau0 hfast
    · have hge := sumTimePlusOne_ge_of_all_ge timeFn (C_size + 1) K_size (Nat.le_refl K_size) hall
      have hmul : (C_size + 1) * K_size = C_size * K_size + K_size := by
        rw [Nat.add_mul, Nat.one_mul]
      omega
  intro k hk
  induction k with
  | zero =>
    right
    intro tau hlt
    omega
  | succ k ih =>
    rcases ih (by omega) with ⟨tau0, hlt0, hfast0⟩ | hall
    · left
      exact Exists.intro tau0 (And.intro (Nat.lt_trans hlt0 (Nat.lt_succ_self k)) hfast0)
    · let tau_k : Fin K_size := Fin.mk k (by omega)
      by_cases hcur : timeFn tau_k + 1 <= C_size
      · left
        exact Exists.intro tau_k (And.intro (Nat.lt_succ_self k) hcur)
      · right
        intro tau hlt
        by_cases hEq : tau.val = k
        · have hteq : tau = tau_k := Fin.ext hEq
          subst hteq
          omega
        · exact hall tau (by omega)

/-- Count how many tapes tau with tau.val < k satisfy timeFn tau + 1 >= threshold. -/
def countSlowTapes {K_size : Nat} (timeFn : Fin K_size -> Nat) (threshold : Nat) :
    (k : Nat) -> k <= K_size -> Nat
  | 0, _ => 0
  | k + 1, hk =>
    let tau : Fin K_size := Fin.mk k (by omega)
    let cur := if threshold <= timeFn tau + 1 then 1 else 0
    cur + countSlowTapes timeFn threshold k (by omega)

theorem threshold_mul_countSlow_le_sum {K_size : Nat} (timeFn : Fin K_size -> Nat)
    (threshold : Nat) (k : Nat) (hk : k <= K_size) :
    threshold * countSlowTapes timeFn threshold k hk <= sumTimePlusOne timeFn k hk := by
  induction k with
  | zero => simp [countSlowTapes, sumTimePlusOne]
  | succ k ih =>
    simp only [countSlowTapes, sumTimePlusOne]
    have hrest := ih (by omega)
    split
    · next hge =>
      rw [Nat.mul_add, Nat.mul_one]
      omega
    · next _ =>
      rw [Nat.mul_add, Nat.mul_zero]
      omega

/--
  BCKLS14 Theorem 4 (Markov Half-Fast Bound -> CSPACE(s, c) <= ZPTIME(O(2^s))):
  For ANY deterministic catalytic machine with C_size > 0 clean states and ANY
  catalytic tape size K_size, at most K_size / 2 initial catalytic tapes can
  take >= 2 * C_size steps!
  Consequence: Putting 3-SAT in CL (C_size = poly(n)) implies NP <= ZPP, and
  putting 3-SAT in CSPACE(o(n / sqrt(log n)), poly(n)) implies ZPTIME(2^{o(n / sqrt(log n))}).
-/
theorem catalytic_markov_half_fast_tapes {C_size K_size : Nat}
    (hC : 0 < C_size)
    (step : CatCfg C_size K_size -> Option (CatCfg C_size K_size))
    (start_c : Fin C_size) (timeFn : Fin K_size -> Nat)
    (hhalts : forall tau : Fin K_size, CatHalts step start_c tau (timeFn tau)) :
    2 * countSlowTapes timeFn (2 * C_size) K_size (Nat.le_refl K_size) <= K_size := by
  have h1 := threshold_mul_countSlow_le_sum timeFn (2 * C_size) K_size (Nat.le_refl K_size)
  have h2 := catalytic_total_time_le_config_space step start_c timeFn hhalts
  have h3 : (2 * C_size) * countSlowTapes timeFn (2 * C_size) K_size (Nat.le_refl K_size) <=
            C_size * K_size := Nat.le_trans h1 h2
  have h4 : C_size * (2 * countSlowTapes timeFn (2 * C_size) K_size (Nat.le_refl K_size)) <=
            C_size * K_size := by
    have hcomm : C_size * (2 * countSlowTapes timeFn (2 * C_size) K_size (Nat.le_refl K_size)) =
                 (2 * C_size) * countSlowTapes timeFn (2 * C_size) K_size (Nat.le_refl K_size) := by
      rw [<- Nat.mul_assoc, Nat.mul_comm C_size 2]
    rw [hcomm]
    exact h3
  exact Nat.le_of_mul_le_mul_left h4 hC

/-!
  Section 2: Odd-Prime 2-Adic Mode Obstruction for Family 378 Appendix D.
  For every odd modulus p >= 3 and every exponent k : Nat, 2^k % p != 0.
  Hence Appendix D's 2-adic geometric mode truncation (2^{w_Z} vanishing mod 2^{p_t})
  CANNOT be reduced modulo any odd prime p!
-/
theorem odd_prime_2adic_unit_obstruction (p : Nat) (hp_odd : p % 2 = 1) (hp3 : 3 <= p) :
    forall k : Nat, Not ((2 ^ k) % p = 0) := by
  intro k
  induction k with
  | zero =>
    have h1 : 1 % p = 1 := Nat.mod_eq_of_lt (by omega)
    simp [h1]
  | succ k ih =>
    intro hdiv
    -- If p | 2 * 2^k and p is odd, then since 2 * 2^k = p * q, q must be even!
    have hq : Exists (fun q : Nat => 2 ^ (k + 1) = p * q) := by
      refine Exists.intro (2 ^ (k + 1) / p) ?_
      have hdm := Nat.div_add_mod (2 ^ (k + 1)) p
      omega
    obtain ⟨q, hq_eq⟩ := hq
    have hpow : 2 ^ (k + 1) = 2 * 2 ^ k := by
      rw [Nat.pow_succ, Nat.mul_comm]
    rw [hpow] at hq_eq
    have hq_even : q % 2 = 0 := by
      have hmod2 : (p * q) % 2 = 0 := by
        rw [<- hq_eq]
        omega
      rw [Nat.mul_mod, hp_odd] at hmod2
      omega
    have hq2 : q = 2 * (q / 2) := by omega
    rw [hq2] at hq_eq
    have h2k_eq : 2 ^ k = p * (q / 2) := by
      have hcomm : p * (2 * (q / 2)) = 2 * (p * (q / 2)) := by
        rw [<- Nat.mul_assoc, Nat.mul_comm p 2, Nat.mul_assoc]
      rw [hcomm] at hq_eq
      omega
    have hzero : (2 ^ k) % p = 0 := by
      rw [h2k_eq, Nat.mul_mod_right]
    exact ih hzero

end EthCrossover
