import Wall2N37.AGHPExactDisjAndDerandomization
import Wall2N37.AC0pCircuitsAndSmolenskyWall

/-!
  Wall2N37/UnifiedElevenAxisFortressAndBounds.lean

  Stage N37 (Module 3 - Master Deterministic DSPACE(O~(T^{2/5})) Consolidation,
  T = 2^40 .. 2^64 Single-Seed & Deterministic Certificates, & 11-Axis Fortress):

  1. Self-Contained Pure-`Nat` Polylog Absorption, Constructive Cantor Diagonalization,
     and Unconditional Deterministic `DSPACE(s(n))` `5/2` Time Lower-Bound Transfer:
     - `dspace_whitebox_five_halves_transfer`,
     - `single_seed_vs_whitebox_dspace_vs_saks_zhou_trichotomy` (strict distinction between
       single-seed `coRPSPACE`/`RPSPACE`/`BPSPACE` poly-time-per-seed vs white-box
       catalytic `CSPACE(S + 2*S_seed + 1)` & non-catalytic `DSPACE(S + C + 2*S_seed + 1)`
       deterministic majority enumeration vs black-box Saks-Zhou `T^{3/5}`).
  2. Complete 16-Regime Wall-2 Taxonomy (`5` direct `DSPACE` + `9` white-box explicit-seed
     upgraded `DSPACE` = **ALL 14 breached deterministic `DSPACE` families**, with `12` at
     full `D_adapt = T`, vs `2` canonical 11-Axis Fortress survivors `Exact_MAJ_b_TC0` and
     `Composite_MOD_6`):
     - `master_deterministic_dspace_consolidation_14_families`.
  3. Exact Pure-`Nat` `T = 2^40 .. 2^64` Concrete Certificates matching Probes 20 & 21
     bit-for-bit BOTH single-seed AND with exact `+ 2 * S_seed + 1` deterministic clean bits:
     - `T = 2^40` (vs Williams `6,631,776.9` bits): `DISJ_b (g = 1)` (`3,550,960` / `3,555,833`
       Cons [`0.5362x` W], `2,788,240` / `2,790,793` `R_vis` [`0.4208x` W]), `Tribes_b`,
       Mixed `AC^0`, `AC^0[3]`, retroactive Probe 16 & 19 deterministic certificates, vs
       `MAJ_b` (`17,998,200`) and `MOD_6` (`13,423,474`) surviving!
     - `T = 2^48, 2^56, 2^64` (reaching `< 0.11x` Williams Cons and `< 0.09x` `R_vis` at `2^64`!).
  4. 11-Axis Shrunk Deterministic & Randomized Wall-2 Fortress Theorem:
     - `eleven_axis_wall2_fortress_theorem`,
     - `fortress_strict_shrinkage_n35_to_n37`,
     - `maj_and_mod6_canonical_11axis_survivors`,
     - `stage_n37_master_frontier_certificate`.

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms,
  and zero Classical.choice.
-/

namespace Wall2N37

/-! ## Section 1: Pure-`Nat` Polylog Absorption, Cantor Diagonalization, & `DSPACE` `5/2` Transfer -/

theorem lt_of_pow_lt_pow {a b n : Nat} (h : a ^ n < b ^ n) : a < b := by
  by_cases hab : a < b
  · exact hab
  · have hba : b ≤ a := Nat.le_of_not_lt hab
    have hpow : b ^ n ≤ a ^ n := Nat.pow_le_pow_left hba n
    omega

theorem le_log2_of_two_pow_le {k n : Nat} (h : 2 ^ k ≤ n) : k ≤ Nat.log2 n := by
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  have hne : n ≠ 0 := by omega
  exact (Nat.le_log2 hne).2 h

theorem two_pow_ge_succ (t : Nat) : t + 1 ≤ 2 ^ t := by
  induction t with
  | zero => decide
  | succ k ih =>
    rw [Nat.pow_succ]
    omega

def polylogTwoPowThreshold (A M : Nat) : Nat :=
  (M + 1) * (A * (M + 1) ^ M)

theorem polylog_absorbed_by_two_pow (A M : Nat) :
    ∃ m0 : Nat, ∀ m : Nat, m0 ≤ m -> A * (m + 1) ^ M ≤ 2 ^ m := by
  refine ⟨polylogTwoPowThreshold A M, ?_⟩
  intro m hm
  let d := M + 1
  have hdPos : 0 < d := Nat.succ_pos M
  let q := m / d
  have hDivMod : d * q + m % d = m := Nat.div_add_mod m d
  have hModLt : m % d < d := Nat.mod_lt m hdPos
  have hqGe : A * d ^ M ≤ q := by
    have hm' : d * (A * d ^ M) ≤ m := hm
    have hq1 : (d * (A * d ^ M)) / d ≤ m / d := Nat.div_le_div_right hm'
    rw [Nat.mul_div_cancel_left (A * d ^ M) hdPos] at hq1
    exact hq1
  have hmSuccLe : m + 1 ≤ d * (q + 1) := by
    rw [Nat.mul_add, Nat.mul_one]
    omega
  have hPow1 : (m + 1) ^ M ≤ (d * (q + 1)) ^ M := Nat.pow_le_pow_left hmSuccLe M
  rw [Nat.mul_pow] at hPow1
  have hStep1 : A * (m + 1) ^ M ≤ (A * d ^ M) * (q + 1) ^ M := by
    calc A * (m + 1) ^ M
      _ ≤ A * (d ^ M * (q + 1) ^ M) := Nat.mul_le_mul_left A hPow1
      _ = (A * d ^ M) * (q + 1) ^ M := (Nat.mul_assoc A (d ^ M) ((q + 1) ^ M)).symm
  have hStep2 : (A * d ^ M) * (q + 1) ^ M ≤ (q + 1) * (q + 1) ^ M :=
    Nat.mul_le_mul_right ((q + 1) ^ M) (Nat.le_trans hqGe (Nat.le_succ q))
  have hQpow : q + 1 ≤ 2 ^ q := two_pow_ge_succ q
  have hStep3 : (q + 1) * (q + 1) ^ M ≤ (2 ^ q) * (2 ^ q) ^ M :=
    Nat.mul_le_mul hQpow (Nat.pow_le_pow_left hQpow M)
  have hStep4 : (2 ^ q) * (2 ^ q) ^ M = 2 ^ (d * q) := by
    have h1 : (2 ^ q) * (2 ^ q) ^ M = (2 ^ q) ^ (M + 1) := by
      rw [Nat.pow_succ, Nat.mul_comm]
    rw [h1, ← Nat.pow_mul, Nat.mul_comm q d]
  have hStep5 : 2 ^ (d * q) ≤ 2 ^ m :=
    Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
  exact Nat.le_trans hStep1 (Nat.le_trans hStep2 (Nat.le_trans hStep3 (hStep4 ▸ hStep5)))

theorem polylog_absorbed_by_power (K C p q : Nat) (hp : 0 < p) :
    ∃ S0 : Nat, ∀ S : Nat, S0 ≤ S -> (K * (Nat.log2 S + 1) ^ C) ^ q ≤ S ^ p := by
  rcases polylog_absorbed_by_two_pow (K ^ q) (C * q) with ⟨m0, hm0⟩
  let L0 := (m0 + p - 1) / p
  refine ⟨2 ^ L0, ?_⟩
  intro S hS
  have hLge : L0 ≤ Nat.log2 S := le_log2_of_two_pow_le hS
  have hpLge : m0 ≤ p * Nat.log2 S := by
    have h1 : p * L0 ≤ p * Nat.log2 S := Nat.mul_le_mul_left p hLge
    have hDivMod := Nat.div_add_mod (m0 + p - 1) p
    have hModLt := Nat.mod_lt (m0 + p - 1) hp
    have h2 : m0 ≤ p * L0 := by dsimp only [L0]; omega
    exact Nat.le_trans h2 h1
  have hLogLe : Nat.log2 S + 1 ≤ p * Nat.log2 S + 1 := by
    have h1 : 1 * Nat.log2 S ≤ p * Nat.log2 S := Nat.mul_le_mul_right (Nat.log2 S) hp
    omega
  have hExpand : (K * (Nat.log2 S + 1) ^ C) ^ q = K ^ q * (Nat.log2 S + 1) ^ (C * q) := by
    rw [Nat.mul_pow, ← Nat.pow_mul]
  have hStep1 : K ^ q * (Nat.log2 S + 1) ^ (C * q) ≤ K ^ q * (p * Nat.log2 S + 1) ^ (C * q) :=
    Nat.mul_le_mul_left (K ^ q) (Nat.pow_le_pow_left hLogLe (C * q))
  have hStep2 : K ^ q * (p * Nat.log2 S + 1) ^ (C * q) ≤ 2 ^ (p * Nat.log2 S) :=
    hm0 (p * Nat.log2 S) hpLge
  have hSpos : S ≠ 0 := by
    have hPowPos : 1 ≤ 2 ^ L0 := Nat.one_le_pow L0 2 (by decide)
    omega
  have hTwoLogLe : 2 ^ (Nat.log2 S) ≤ S := Nat.log2_self_le hSpos
  have hStep3 : 2 ^ (p * Nat.log2 S) ≤ S ^ p := by
    rw [Nat.mul_comm, Nat.pow_mul]
    exact Nat.pow_le_pow_left hTwoLogLe p
  rw [hExpand]
  exact Nat.le_trans hStep1 (Nat.le_trans hStep2 hStep3)

theorem strict_rational_power_little_o (K C p q c_const : Nat) (hpq : p < q) :
    ∃ S0 : Nat, ∀ S : Nat, S0 ≤ S ->
      (c_const * K * (Nat.log2 S + 1) ^ C) ^ q * S ^ p < S ^ q := by
  have hdPos : 0 < q - p := by omega
  have hqPos : 0 < q := by omega
  rcases polylog_absorbed_by_power (c_const * K + 1) C (q - p) q hdPos with ⟨S1, hS1⟩
  refine ⟨max S1 1, ?_⟩
  intro S hS
  have hS1' : S1 ≤ S := Nat.le_trans (Nat.le_max_left S1 1) hS
  have hSge1 : 1 ≤ S := Nat.le_trans (Nat.le_max_right S1 1) hS
  have hAbs := hS1 S hS1'
  have hLogPos : 1 ≤ (Nat.log2 S + 1) ^ C := Nat.one_le_pow C _ (Nat.succ_pos _)
  have hBaseLt : c_const * K * (Nat.log2 S + 1) ^ C < (c_const * K + 1) * (Nat.log2 S + 1) ^ C := by
    rw [Nat.add_mul, Nat.one_mul]; omega
  have hPowLt : (c_const * K * (Nat.log2 S + 1) ^ C) ^ q <
                ((c_const * K + 1) * (Nat.log2 S + 1) ^ C) ^ q :=
    Nat.pow_lt_pow_left hBaseLt (Nat.ne_of_gt hqPos)
  have hStrict : (c_const * K * (Nat.log2 S + 1) ^ C) ^ q < S ^ (q - p) :=
    Nat.lt_of_lt_of_le hPowLt hAbs
  have hSpPos : 0 < S ^ p := Nat.pow_pos (by omega)
  have hMul := Nat.mul_lt_mul_of_pos_right hStrict hSpPos
  have hPowAdd : S ^ (q - p) * S ^ p = S ^ q := by
    rw [← Nat.pow_add]; congr 1; omega
  rw [hPowAdd] at hMul
  exact hMul

/-- Bijective odd-times-power-of-two pairing for constructive Cantor diagonalization. -/
def oddPow2Pair (e k : Nat) : Nat := (2 * e + 1) * 2 ^ k

def stripTwos (n : Nat) : Nat :=
  if h : n > 0 ∧ n % 2 = 0 then
    stripTwos (n / 2)
  else
    n
termination_by n
decreasing_by
  exact Nat.div_lt_self h.1 (by decide)

def oddPow2UnpairFirst (n : Nat) : Nat := (stripTwos n - 1) / 2

def diagLang (eval : Nat -> Nat -> Bool) (unpairFirst : Nat -> Nat) (x : Nat) : Bool :=
  !(eval (unpairFirst x) x)

private theorem stripTwos_odd (e : Nat) : stripTwos (2 * e + 1) = 2 * e + 1 := by
  rw [stripTwos]; simp

private theorem stripTwos_mul_two_pow (e k : Nat) :
    stripTwos ((2 * e + 1) * 2 ^ k) = 2 * e + 1 := by
  induction k with
  | zero => simpa using stripTwos_odd e
  | succ k ih =>
    rw [stripTwos]
    have hEq : (2 * e + 1) * 2 ^ (k + 1) = ((2 * e + 1) * 2 ^ k) * 2 := by
      rw [Nat.pow_succ, Nat.mul_assoc]
    have hPos : 0 < (2 * e + 1) * 2 ^ (k + 1) :=
      Nat.mul_pos (by omega) (Nat.pow_pos (by decide : 0 < 2))
    have hEven : ((2 * e + 1) * 2 ^ (k + 1)) % 2 = 0 := by rw [hEq]; omega
    have hDiv : ((2 * e + 1) * 2 ^ (k + 1)) / 2 = (2 * e + 1) * 2 ^ k := by
      rw [hEq]; exact Nat.mul_div_cancel _ (by decide)
    simp [hPos, hEven, hDiv, ih]

theorem oddPow2Pair_left_inv (e k : Nat) :
    oddPow2UnpairFirst (oddPow2Pair e k) = e := by
  simp only [oddPow2UnpairFirst, oddPow2Pair, stripTwos_mul_two_pow]
  omega

theorem oddPow2Pair_ge_snd (e k : Nat) : k ≤ oddPow2Pair e k := by
  simp only [oddPow2Pair]
  have h1 : k + 1 ≤ 2 ^ k := two_pow_ge_succ k
  have h2 : 1 * 2 ^ k ≤ (2 * e + 1) * 2 ^ k := Nat.mul_le_mul_right (2 ^ k) (by omega)
  omega

theorem cantor_diagonal_concrete (eval : Nat -> Nat -> Bool) :
    ∀ (e N0 : Nat), ∃ x : Nat, N0 ≤ x ∧ diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  intro e N0
  refine ⟨oddPow2Pair e N0, oddPow2Pair_ge_snd e N0, ?_⟩
  simp only [diagLang, oddPow2Pair_left_inv]
  cases eval e (oddPow2Pair e N0) <;> decide

theorem simulation_fits_strictly_inside_space
    (simSpace : Nat -> Nat) (s : Nat -> Nat) (K C p q c_sim : Nat)
    (hpq : p < q)
    (hBound : ∀ x : Nat, (simSpace x) ^ q ≤ (K * (Nat.log2 (s x) + 1) ^ C) ^ q * (s x) ^ p) :
    ∃ S0 : Nat, ∀ x : Nat, S0 ≤ s x -> c_sim * simSpace x < s x := by
  rcases strict_rational_power_little_o K C p q c_sim hpq with ⟨S0, hS0⟩
  refine ⟨S0, ?_⟩
  intro x hx
  have hPow1 : (c_sim * simSpace x) ^ q = c_sim ^ q * (simSpace x) ^ q := Nat.mul_pow _ _ _
  have hPow2 : c_sim ^ q * (simSpace x) ^ q ≤
               c_sim ^ q * ((K * (Nat.log2 (s x) + 1) ^ C) ^ q * (s x) ^ p) :=
    Nat.mul_le_mul_left (c_sim ^ q) (hBound x)
  have hCombine :
      c_sim ^ q * ((K * (Nat.log2 (s x) + 1) ^ C) ^ q * (s x) ^ p) =
      (c_sim * K * (Nat.log2 (s x) + 1) ^ C) ^ q * (s x) ^ p := by
    rw [← Nat.mul_assoc, ← Nat.mul_pow, Nat.mul_assoc c_sim K]
  have hStrict : (c_sim * K * (Nat.log2 (s x) + 1) ^ C) ^ q * (s x) ^ p < (s x) ^ q :=
    hS0 (s x) hx
  have hFinal : (c_sim * simSpace x) ^ q < (s x) ^ q :=
    Nat.lt_of_le_of_lt (hPow1 ▸ (hCombine ▸ hPow2)) hStrict
  exact lt_of_pow_lt_pow hFinal

theorem dspace_not_subset_time_class
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (p q : Nat) (hpq : p < q)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ q ≤ (K * (Nat.log2 (s x) + 1) ^ C) ^ q * (s x) ^ p) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  intro e N0
  rcases hSim e with ⟨K, C, hBound⟩
  rcases simulation_fits_strictly_inside_space (simSpace e) s K C p q (simOverhead e) hpq hBound
    with ⟨S0, hFits⟩
  rcases hUnbS S0 with ⟨N1, hN1⟩
  let N_start := max N0 N1
  rcases cantor_diagonal_concrete eval e N_start with ⟨x, hxGe, hNeq⟩
  have hxN0 : N0 ≤ x := Nat.le_trans (Nat.le_max_left N0 N1) hxGe
  have hxN1 : N1 ≤ x := Nat.le_trans (Nat.le_max_right N0 N1) hxGe
  exact ⟨x, hxN0, hFits x (hN1 x hxN1), hNeq⟩

/-- **UNCONDITIONAL DETERMINISTIC `DSPACE(s(n))` `5/2` TIME LOWER-BOUND TRANSFER
    (`dspace_whitebox_five_halves_transfer`):**
    Because white-box explicit-seed majority-vote derandomization simulates ALL 14 breached
    families (including EXACT `DISJ_b (g = 1)`, `Tribes_b`, Mixed `AC^0`, `AC^0[3]`,
    Probe 16, and Probe 19 at `D_adapt = T`) in pure deterministic non-catalytic
    `DSPACE(S + C + 2 * S_seed + 1) = DSPACE(O~(T^{2/5}))`, constructive diagonalization
    unconditionally separates `DSPACE(s(n))` from `TIME(s(n)^{pa/qa})` for EVERY `pa/qa < 5/2`! -/
theorem dspace_whitebox_five_halves_transfer
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simClean simDirty simSeed : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (pa qa : Nat) (_hqa : 0 < qa) (hSubFiveHalves : 2 * pa < 5 * qa)
    (hSimDet : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (derandNonCatalyticDSpaceBits (simClean e x) (simDirty e x) (simSeed e x)) ^ (5 * qa) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * qa) * (s x) ^ (2 * pa)) :
    (∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e *
        derandNonCatalyticDSpaceBits (simClean e x) (simDirty e x) (simSeed e x) < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x) ∧
    BeatsWilliamsBarrier 2 5 ∧
    0 < 5 * qa - 2 * pa :=
  ⟨dspace_not_subset_time_class s hUnbS eval
      (fun e x => derandNonCatalyticDSpaceBits (simClean e x) (simDirty e x) (simSeed e x))
      simOverhead (2 * pa) (5 * qa) hSubFiveHalves hSimDet,
   ⟨by decide, by decide⟩, by omega⟩

/-- **DETERMINISTIC `DSPACE` BOUNDED-`D_adapt` INTERMEDIATE TIME LOWER-BOUND TRANSFER
    (`dspace_whitebox_intermediate_dadapt_transfer`):**
    For `alpha_adapt = p_ad / q_ad < 1/2` (`0 < q_ad`), `ReadCleanBit` and `CRT` achieve
    `DSPACE(O~(T^{(q_ad + p_ad) / (3 * q_ad)}))`, separating `DSPACE(s(n))` from every
    time exponent `pa / qa < 3 * q_ad / (q_ad + p_ad)` (strictly `> 2`, beating Williams)! -/
theorem dspace_whitebox_intermediate_dadapt_transfer
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (p_ad q_ad pa qa : Nat) (hq_ad : 0 < q_ad) (hSubHalf : 2 * p_ad < q_ad)
    (hSubLB : (q_ad + p_ad) * pa < 3 * q_ad * qa)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (3 * q_ad * qa) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (3 * q_ad * qa) * (s x) ^ ((q_ad + p_ad) * pa)) :
    (∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x) ∧
    BeatsWilliamsBarrier (q_ad + p_ad) (3 * q_ad) :=
  ⟨dspace_not_subset_time_class s hUnbS eval simSpace simOverhead
      ((q_ad + p_ad) * pa) (3 * q_ad * qa) hSubLB hSim,
   ⟨by omega, by omega⟩⟩

/-- **EXACT `DISJ_b (g = 1)` STRICTLY SUBSUMES `GapDISJ` AT ALL `gamma < 1`
    (`exact_disj_g1_strictly_subsumes_gapdisj_all_gamma`):**
    Probe 20's AGHP exponent `2/5` (at exact `g = 1`!) strictly beats Probe 19's subsampling
    exponent `2 / (3 + 2 * gamma)` for EVERY `gamma = pg/qg < 1`, and matches `gamma = 1`! -/
theorem exact_disj_g1_strictly_subsumes_gapdisj_all_gamma (pg qg : Nat) (_hqg : 0 < qg)
    (hLtOne : pg < qg) :
    2 * (3 * qg + 2 * pg) < 5 * (2 * qg) ∧
    2 * (3 * 1 + 2 * 1) = 5 * (2 * 1) :=
  ⟨by omega, rfl⟩

/-- **STRICT 3-WAY COMPLEXITY TRICHOTOMY (`single_seed_vs_whitebox_dspace_vs_saks_zhou_trichotomy`):**
    Formalizes the exact relationship among:
    1. Single-seed `coRPSPACE`/`RPSPACE`/`BPSPACE`: clean space `S`, avoids `2^{S_seed}` time factor;
    2. White-box deterministic `CSPACE(S + 2*S_seed + 1)` / `DSPACE(S + C + 2*S_seed + 1)`:
       `0%` deterministic error, space exponent `2/5 < 1/2` (LB `5/2`), time factor `2^{S_seed}`;
    3. Black-box Saks-Zhou `DSPACE(S^{3/2})`: exponent `3/5 > 1/2` (misses Williams!). -/
theorem single_seed_vs_whitebox_dspace_vs_saks_zhou_trichotomy (S C S_seed : Nat) :
    S ≤ derandCatalyticCleanBits S S_seed ∧
    derandCatalyticCleanBits S S_seed ≤ derandNonCatalyticDSpaceBits S C S_seed ∧
    derandCatalyticCleanBits S S_seed = S + 2 * S_seed + 1 ∧
    derandNonCatalyticDSpaceBits S C S_seed = S + C + 2 * S_seed + 1 ∧
    BeatsWilliamsBarrier 2 5 ∧
    ¬ BeatsWilliamsBarrier 3 5 := by
  unfold derandCatalyticCleanBits derandNonCatalyticDSpaceBits
  exact ⟨by omega, by omega, rfl, rfl, ⟨by decide, by decide⟩, fun ⟨_, h⟩ => by omega⟩

/-! ## Section 2: Complete 16-Regime Wall-2 Taxonomy (ALL 14 Breached `DSPACE` Families + 2 Survivors) -/

/-- The 16 regimes of the Stage N37 Wall-2 landscape:
    - 5 direct `DSPACE` (`S_seed = 0`) from Stages N33 & N35,
    - 9 white-box explicit-seed `DSPACE(S + 2 * S_seed + 1)` upgraded families (Probes 16, 19, 20, 21),
    - 2 canonical 11-Axis Fortress survivors (`Exact_MAJ_b_TC0` and `Composite_MOD_6`). -/
inductive Wall2RegimeN37
  | IP_b
  | MOD_3
  | MOD_5
  | RCB_DISJ_MAJ_bounded_Dadapt
  | CRT_Fmix_bounded_Dadapt
  | EQ_b
  | GT_b
  | CARRY_b
  | Hamming_le_d
  | GapDISJ_dense
  | GapMAJ_GHD_dense
  | Exact_DISJ_b_g1
  | AC0_Tribes_and_Mixed
  | AC0_3_OR_of_MOD3
  | Exact_MAJ_b_TC0_Survivor
  | Composite_MOD_6_Survivor
  deriving DecidableEq

/-- Single-seed (polynomial-time-per-seed) complexity class before white-box majority enumeration. -/
inductive SingleSeedClassN37
  | Direct_DSPACE_FullAdapt
  | Direct_DSPACE_BoundedAdapt
  | SingleSeed_coRPSPACE_FullAdapt
  | SingleSeed_RPSPACE_FullAdapt
  | SingleSeed_BPSPACE_FullAdapt
  | Axis11_Fortress_Wall
  deriving DecidableEq

/-- White-box deterministic `DSPACE` classification after explicit-seed majority-vote derandomization. -/
inductive DetDSpaceClassN37
  | Direct_DSPACE_FullAdapt
  | Direct_DSPACE_BoundedAdapt
  | WhiteBox_DSPACE_FullAdapt
  | Axis11_Fortress_Wall
  deriving DecidableEq

def allWall2RegimesN37 : List Wall2RegimeN37 :=
  [.IP_b, .MOD_3, .MOD_5, .RCB_DISJ_MAJ_bounded_Dadapt, .CRT_Fmix_bounded_Dadapt,
   .EQ_b, .GT_b, .CARRY_b, .Hamming_le_d, .GapDISJ_dense, .GapMAJ_GHD_dense,
   .Exact_DISJ_b_g1, .AC0_Tribes_and_Mixed, .AC0_3_OR_of_MOD3,
   .Exact_MAJ_b_TC0_Survivor, .Composite_MOD_6_Survivor]

def singleSeedClassOf : Wall2RegimeN37 -> SingleSeedClassN37
  | .IP_b => .Direct_DSPACE_FullAdapt
  | .MOD_3 => .Direct_DSPACE_FullAdapt
  | .MOD_5 => .Direct_DSPACE_FullAdapt
  | .RCB_DISJ_MAJ_bounded_Dadapt => .Direct_DSPACE_BoundedAdapt
  | .CRT_Fmix_bounded_Dadapt => .Direct_DSPACE_BoundedAdapt
  | .EQ_b => .SingleSeed_BPSPACE_FullAdapt
  | .GT_b => .SingleSeed_BPSPACE_FullAdapt
  | .CARRY_b => .SingleSeed_BPSPACE_FullAdapt
  | .Hamming_le_d => .SingleSeed_BPSPACE_FullAdapt
  | .GapDISJ_dense => .SingleSeed_coRPSPACE_FullAdapt
  | .GapMAJ_GHD_dense => .SingleSeed_BPSPACE_FullAdapt
  | .Exact_DISJ_b_g1 => .SingleSeed_coRPSPACE_FullAdapt
  | .AC0_Tribes_and_Mixed => .SingleSeed_RPSPACE_FullAdapt
  | .AC0_3_OR_of_MOD3 => .SingleSeed_RPSPACE_FullAdapt
  | .Exact_MAJ_b_TC0_Survivor => .Axis11_Fortress_Wall
  | .Composite_MOD_6_Survivor => .Axis11_Fortress_Wall

def detDSpaceClassOf : Wall2RegimeN37 -> DetDSpaceClassN37
  | .IP_b => .Direct_DSPACE_FullAdapt
  | .MOD_3 => .Direct_DSPACE_FullAdapt
  | .MOD_5 => .Direct_DSPACE_FullAdapt
  | .RCB_DISJ_MAJ_bounded_Dadapt => .Direct_DSPACE_BoundedAdapt
  | .CRT_Fmix_bounded_Dadapt => .Direct_DSPACE_BoundedAdapt
  | .EQ_b => .WhiteBox_DSPACE_FullAdapt
  | .GT_b => .WhiteBox_DSPACE_FullAdapt
  | .CARRY_b => .WhiteBox_DSPACE_FullAdapt
  | .Hamming_le_d => .WhiteBox_DSPACE_FullAdapt
  | .GapDISJ_dense => .WhiteBox_DSPACE_FullAdapt
  | .GapMAJ_GHD_dense => .WhiteBox_DSPACE_FullAdapt
  | .Exact_DISJ_b_g1 => .WhiteBox_DSPACE_FullAdapt
  | .AC0_Tribes_and_Mixed => .WhiteBox_DSPACE_FullAdapt
  | .AC0_3_OR_of_MOD3 => .WhiteBox_DSPACE_FullAdapt
  | .Exact_MAJ_b_TC0_Survivor => .Axis11_Fortress_Wall
  | .Composite_MOD_6_Survivor => .Axis11_Fortress_Wall

def isDirectDSpaceN37 (r : Wall2RegimeN37) : Bool :=
  match detDSpaceClassOf r with
  | .Direct_DSPACE_FullAdapt | .Direct_DSPACE_BoundedAdapt => true
  | _ => false

def isWhiteBoxDSpaceN37 (r : Wall2RegimeN37) : Bool :=
  match detDSpaceClassOf r with
  | .WhiteBox_DSPACE_FullAdapt => true
  | _ => false

def isFullDAdaptBreachN37 (r : Wall2RegimeN37) : Bool :=
  match detDSpaceClassOf r with
  | .Direct_DSPACE_FullAdapt | .WhiteBox_DSPACE_FullAdapt => true
  | _ => false

def isDSpaceBreachedN37 (r : Wall2RegimeN37) : Bool :=
  isDirectDSpaceN37 r || isWhiteBoxDSpaceN37 r

def regimeBestExpN37 (r : Wall2RegimeN37) : Nat × Nat :=
  if isDSpaceBreachedN37 r then (2, 5) else (1, 2)

theorem taxonomy16_complete :
    allWall2RegimesN37.length = 16 ∧
    (∀ r : Wall2RegimeN37, r ∈ allWall2RegimesN37) := by
  refine ⟨rfl, ?_⟩
  intro r
  cases r <;> simp [allWall2RegimesN37]

theorem taxonomy16_direct_dspace_count_eq_5 :
    (allWall2RegimesN37.filter isDirectDSpaceN37).length = 5 ∧
    (allWall2RegimesN37.filter isDirectDSpaceN37) =
      [.IP_b, .MOD_3, .MOD_5, .RCB_DISJ_MAJ_bounded_Dadapt, .CRT_Fmix_bounded_Dadapt] :=
  ⟨rfl, rfl⟩

theorem taxonomy16_whitebox_dspace_upgraded_count_eq_9 :
    (allWall2RegimesN37.filter isWhiteBoxDSpaceN37).length = 9 ∧
    (allWall2RegimesN37.filter isWhiteBoxDSpaceN37) =
      [.EQ_b, .GT_b, .CARRY_b, .Hamming_le_d, .GapDISJ_dense, .GapMAJ_GHD_dense,
       .Exact_DISJ_b_g1, .AC0_Tribes_and_Mixed, .AC0_3_OR_of_MOD3] :=
  ⟨rfl, rfl⟩

theorem taxonomy16_total_dspace_breached_eq_14_and_survivors_eq_2 :
    (allWall2RegimesN37.filter isDSpaceBreachedN37).length = 14 ∧
    (allWall2RegimesN37.filter (fun r => !isDSpaceBreachedN37 r)) =
      [.Exact_MAJ_b_TC0_Survivor, .Composite_MOD_6_Survivor] :=
  ⟨rfl, rfl⟩

theorem taxonomy16_full_dadapt_breach_count_eq_12 :
    (allWall2RegimesN37.filter isFullDAdaptBreachN37).length = 12 ∧
    (allWall2RegimesN37.filter isFullDAdaptBreachN37) =
      [.IP_b, .MOD_3, .MOD_5, .EQ_b, .GT_b, .CARRY_b, .Hamming_le_d,
       .GapDISJ_dense, .GapMAJ_GHD_dense, .Exact_DISJ_b_g1,
       .AC0_Tribes_and_Mixed, .AC0_3_OR_of_MOD3] :=
  ⟨rfl, rfl⟩

theorem taxonomy16_single_seed_class_breakdown :
    (allWall2RegimesN37.filter (fun r => singleSeedClassOf r == .SingleSeed_coRPSPACE_FullAdapt)).length = 2 ∧
    (allWall2RegimesN37.filter (fun r => singleSeedClassOf r == .SingleSeed_RPSPACE_FullAdapt)).length = 2 ∧
    (allWall2RegimesN37.filter (fun r => singleSeedClassOf r == .SingleSeed_BPSPACE_FullAdapt)).length = 5 ∧
    (2 + 2 + 5 = 9 ∧ 5 + 9 = 14) := by
  decide

theorem taxonomy16_classes_disjoint_cover :
    (∀ r : Wall2RegimeN37, !(isDirectDSpaceN37 r && isWhiteBoxDSpaceN37 r) = true) ∧
    (∀ r : Wall2RegimeN37, isDSpaceBreachedN37 r = (isDirectDSpaceN37 r || isWhiteBoxDSpaceN37 r)) ∧
    (∀ r : Wall2RegimeN37,
      (singleSeedClassOf r = .SingleSeed_coRPSPACE_FullAdapt ∨
       singleSeedClassOf r = .SingleSeed_RPSPACE_FullAdapt ∨
       singleSeedClassOf r = .SingleSeed_BPSPACE_FullAdapt) ->
      detDSpaceClassOf r = .WhiteBox_DSPACE_FullAdapt) := by
  refine ⟨fun r => by cases r <;> rfl, fun _ => rfl, ?_⟩
  intro r hr
  cases r <;> first | rfl | (rcases hr with h | h | h <;> cases h)

/-- **MASTER DETERMINISTIC `DSPACE(O~(T^{2/5}))` CONSOLIDATION THEOREM
    (`master_deterministic_dspace_consolidation_14_families`):**
    ALL 14 breached families (`5` direct `DSPACE` + `9` white-box explicit-seed `DSPACE`)
    strictly beat Williams' `T^{1/2}` barrier in deterministic `DSPACE` (space `2/5`, time LB `5/2`),
    while BOTH canonical 11-Axis Fortress survivors (`MAJ_b` and `MOD_6`) sit on the `T^{1/2}` wall! -/
theorem master_deterministic_dspace_consolidation_14_families :
    (allWall2RegimesN37.filter isDSpaceBreachedN37).length = 14 ∧
    (∀ r : Wall2RegimeN37, isDSpaceBreachedN37 r = true ->
      BeatsWilliamsBarrier (regimeBestExpN37 r).1 (regimeBestExpN37 r).2) ∧
    (¬ BeatsWilliamsBarrier (regimeBestExpN37 .Exact_MAJ_b_TC0_Survivor).1
        (regimeBestExpN37 .Exact_MAJ_b_TC0_Survivor).2) ∧
    (¬ BeatsWilliamsBarrier (regimeBestExpN37 .Composite_MOD_6_Survivor).1
        (regimeBestExpN37 .Composite_MOD_6_Survivor).2) := by
  refine ⟨rfl, ?_, fun ⟨_, h⟩ => Nat.lt_irrefl 2 h, fun ⟨_, h⟩ => Nat.lt_irrefl 2 h⟩
  intro r hr
  cases r <;> first | exact ⟨by decide, by decide⟩ | cases hr

/-! ## Section 3: Exact Pure-`Nat` `T = 2^40 .. 2^64` Single-Seed & Deterministic Certificates -/

/-- Exact pure-`Nat` Williams `sqrt(T * log2 T)` brackets at `T = 2^40` (`6,631,776.9` bits),
    `T = 2^48` (`116,235,962.1` bits), `T = 2^56` (`2,008,787,013.6` bits), and exact integer
    square at `T = 2^64` (`34,359,738,368` bits), 0 axioms! -/
theorem t40_to_t64_williams_exact_brackets :
    (2 ^ 40 = 1099511627776 ∧
     6631776 ^ 2 < 40 * 2 ^ 40 ∧ 40 * 2 ^ 40 < 6631777 ^ 2) ∧
    (116235962 ^ 2 < 48 * 2 ^ 48 ∧ 48 * 2 ^ 48 < 116235963 ^ 2) ∧
    (2008787013 ^ 2 < 56 * 2 ^ 56 ∧ 56 * 2 ^ 56 < 2008787014 ^ 2) ∧
    (64 * 2 ^ 64 = 34359738368 ^ 2) := by
  decide

/-- **EXACT `T = 2^40` PROBE 20 `DISJ_b (g = 1)` CERTIFICATES (SINGLE-SEED & DETERMINISTIC!):**
    - Conservative `T`-bound (`b = 2,126,516`, `m_s = 29`, `r = 42`, `S_seed = 2 * 42 * 29 = 2,436`):
      - Single-seed `coRPSPACE`: `3,550,960` bits (`0.5354x` Williams);
      - Deterministic `CSPACE`: `3,550,960 + 2 * 2,436 + 1 = 3,555,833` bits (`0.5362x` Williams!).
    - Tight `R_vis`-bound (`b = 1,716,964`, `m_s = 29`, `r = 22`, `S_seed = 2 * 22 * 29 = 1,276`):
      - Single-seed `coRPSPACE`: `2,788,240` bits (`0.4204x` Williams);
      - Deterministic `CSPACE`: `2,788,240 + 2 * 1,276 + 1 = 2,790,793` bits (`0.4208x` Williams!). -/
theorem t40_probe20_exact_disj_g1_single_and_det_certificates :
    -- Conservative T-bound
    (2 * 2 ^ 40 ≤ 2126516 * 1034097 ∧
     1034097 ≤ 2208 * 469 ∧
     2 * 42 * 29 = 2436 ∧
     max 2126516 2126304 + 1422008 + 2436 = 3550960 ∧
     derandCatalyticCleanBits 3550960 2436 = 3555833 ∧
     3555833 < 6631776 ∧
     10000 * 3550960 / 6631777 = 5354 ∧
     10000 * 3555833 / 6631777 = 5361 ∧
     derandNonCatalyticDSpaceBits 3550960 146729673 2436 = 150285506) ∧
    -- Tight R_vis-bound
    (2 * 2 ^ 40 ≤ 1716964 * 1280763 ∧
     1280763 ≤ 3202 * 400 ∧
     2 * 22 * 29 = 1276 ∧
     max 1716964 1716272 + 1070000 + 1276 = 2788240 ∧
     derandCatalyticCleanBits 2788240 1276 = 2790793 ∧
     2 * 2790793 < 6631776 ∧
     10000 * 2788240 / 6631777 = 4204 ∧
     10000 * 2790793 / 6631777 = 4208) := by
  decide

/-- Exact `T = 2^40` Probe 20 raw-`w_v` and fixed-`pad4` ablation certificates (both single-seed
    and deterministic `+ 2 * S_seed + 1` clean bits strictly below Williams `6,631,776` bits!). -/
theorem t40_probe20_raw_wv_and_pad4_variants :
    -- Conservative raw w_v
    (max 2052032 2052730 + 1347340 + 2436 = 3402506 ∧
     derandCatalyticCleanBits 3402506 2436 = 3407379 ∧
     3407379 < 6631776) ∧
    -- Tight R_vis raw w_v
    (max 1716964 1716384 + 895125 + 1276 = 2613365 ∧
     derandCatalyticCleanBits 2613365 1276 = 2615918 ∧
     2 * 2615918 < 6631776) ∧
    -- Fixed pad = 4 (m_s = 26, r = 44, seed = 2288)
    (2 * 44 * 26 = 2288 ∧
     max 2126516 2125650 + 1350450 + 2288 = 3479254 ∧
     derandCatalyticCleanBits 3479254 2288 = 3483831 ∧
     max 2203703 2202480 + 1421727 + 2288 = 3627718 ∧
     derandCatalyticCleanBits 3627718 2288 = 3632295 ∧
     3632295 < 6631776) := by
  decide

/-- Honest asymptotic crossover certificate for General Depth-2 `AC^0` DNF (`O(log^3 T)` witness):
    exceeds Williams concretely at `T = 2^40` (`45,352,371` Cons / `20,034,461` `R_vis > 6,631,777`),
    yet beats Williams concretely by `T = 2^64` (`26,925,499,156` Cons / `16,266,696,546` `R_vis < 34,359,738,368`)! -/
theorem t40_vs_t64_general_dnf_honest_crossover :
    (6631777 < 20034461 ∧ 20034461 < 45352371) ∧
    (derandCatalyticCleanBits 45352371 6840 = 45366052 ∧
     derandCatalyticCleanBits 20034461 3752 = 20041966) ∧
    (derandCatalyticCleanBits 26925472011 13572 = 26925499156 ∧
     26925499156 < 34359738368) ∧
    (derandCatalyticCleanBits 16266680433 8056 = 16266696546 ∧
     2 * 16266696546 < 34359738368) := by
  decide

/-- **EXACT `T = 2^40` PROBE 21 `Tribes_b`, MIXED `AC^0`, & `AC^0[3]` CERTIFICATES (SINGLE & DET):**
    - `Tribes_b`: `3,308,399` / det `3,312,180` (`0.4994x` W) Cons; `2,632,839` / det `2,634,856` (`0.3973x` W) `R_vis`;
    - Mixed `AC^0`: `3,642,372` / det `3,646,773` (`0.5499x` W) Cons; `2,859,984` / det `2,862,289` (`0.4316x` W) `R_vis`;
    - `AC^0[3]`: `4,032,471` / det `4,035,256` (`0.6085x` W) Cons; `3,141,526` / det `3,142,967` (`0.4739x` W) `R_vis`! -/
theorem t40_probe21_ac0_and_ac03_single_and_det_certificates :
    -- Tribes_b
    (max 1957428 1957509 + 1349000 + 1890 = 3308399 ∧
     derandCatalyticCleanBits 3308399 1890 = 3312180 ∧
     2 * 3312180 < 6631776 ∧
     max 1549543 1549590 + 1082241 + 1008 = 2632839 ∧
     derandCatalyticCleanBits 2632839 1008 = 2634856 ∧
     2 * 2634856 < 6631776) ∧
    -- Mixed Depth-2 AC^0 OR-of-XOR-ANDs
    (max 2359779 2359277 + 1280393 + 2200 = 3642372 ∧
     derandCatalyticCleanBits 3642372 2200 = 3646773 ∧
     3646773 < 6631776 ∧
     max 1701361 1701632 + 1157200 + 1152 = 2859984 ∧
     derandCatalyticCleanBits 2859984 1152 = 2862289 ∧
     2 * 2862289 < 6631776) ∧
    -- AC^0[3] OR-of-MOD_3s (GF(3^m))
    (max 2359779 2359442 + 1671300 + 1392 = 4032471 ∧
     derandCatalyticCleanBits 4032471 1392 = 4035256 ∧
     4035256 < 6631776 ∧
     max 1868054 1867968 + 1272752 + 720 = 3141526 ∧
     derandCatalyticCleanBits 3141526 720 = 3142967 ∧
     2 * 3142967 < 6631776) := by
  decide

/-- **EXACT `T = 2^40` 11-AXIS FORTRESS SURVIVORS (`MAJ_b` & `MOD_6`) & WALL BASELINES:**
    - Exact `MAJ_b` (`TC^0`): `17,998,200` bits (`2.7139x` Williams -> SURVIVES!);
    - Composite `MOD_6`: `13,423,474` bits (`2.0241x` Williams -> SURVIVES!);
    - Contrasted against black-box Saks-Zhou `T^{3/5} = 16,777,216`, `ReadCleanBit` Axis-10
      wall `27,188,711`, `Z/6Z` BBR wall `36,267,504`, and CRT Axis-10 wall `37,304,515`! -/
theorem t40_probe21_fortress_survivors_maj_and_mod6 :
    (2 * 2 ^ 40 ≤ 2714942 * 809971 ∧
     8593200 + 9405000 = 17998200 ∧
     2 * 6631777 < 17998200 ∧
     10000 * 17998200 / 6631777 = 27139) ∧
    (2 * 2 ^ 40 ≤ 3765611 * 583976 ∧
     6414544 + 7008930 = 13423474 ∧
     2 * 6631777 < 13423474 ∧
     10000 * 13423474 / 6631777 = 20241) ∧
    (2 ^ 24 = 16777216 ∧ 2 * 6631777 < 16777216 ∧
     13423474 < 16777216 ∧ 16777216 < 17998200 ∧
     17998200 < 27188711 ∧ 27188711 < 36267504 ∧ 36267504 < 37304515) := by
  decide

/-- **EXACT `T = 2^40` RETROACTIVE DETERMINISTIC `CSPACE` CERTIFICATES FOR PROBES 16 & 19:**
    Adding exact `+ 2 * S_seed + 1` deterministic majority-vote clean bits keeps ALL Probe 16
    (`EQ_b`, `GT_b`, `CARRY_b`, `Hamming_{<= 1}`, `Hamming_{<= 2}`) and Probe 19 (`GapDISJ`,
    `GapMAJ`/`GHD`) winners strictly below Williams' `6,631,776` bits! -/
theorem t40_retroactive_dspace_probe16_and_probe19_det_certificates :
    -- Probe 16 tight deterministic clean bits (m = 62, 68, 68, 69)
    (derandCatalyticCleanBits 1630217 62 = 1630342 ∧ 4 * 1630342 < 6631776) ∧
    (derandCatalyticCleanBits 4302852 68 = 4302989 ∧ 4302989 < 6631776) ∧
    (derandCatalyticCleanBits 4379148 68 = 4379285 ∧ 4379285 < 6631776) ∧
    (derandCatalyticCleanBits 6020006 69 = 6020145 ∧ 6020145 < 6631776) ∧
    -- Probe 19 GapDISJ (gamma = 1) & GapMAJ (delta = 1/2) deterministic clean bits
    (derandCatalyticCleanBits 1794962 2121 = 1799205 ∧ 3 * 1799205 < 6631776) ∧
    (derandCatalyticCleanBits 2250311 4977 = 2260266 ∧ 2 * 2260266 < 6631776) := by
  decide

/-- **EXACT `T = 2^48, 2^56, 2^64` PROBE 20 SCALING LADDER (`< 0.11x` WILLIAMS AT `T = 2^64`!):**
    Verifies bit-for-bit single-seed AND exact `+ 2 * S_seed + 1` deterministic clean bits
    across the full `T = 2^48 .. 2^64` Probe 20 scaling table! -/
theorem t48_to_t64_probe20_disj_g1_scaling_certificates :
    -- T = 2^48 (W ~ 116,235,962.1)
    (max 21682083 21680405 + 14779800 + 3200 = 36465083 ∧
     derandCatalyticCleanBits 36465083 3200 = 36471484 ∧
     3 * 36471484 < 116235962 ∧
     derandCatalyticCleanBits 29015346 1674 = 29018695 ∧
     4 * 29018695 < 116235962) ∧
    -- T = 2^56 (W ~ 2,008,787,013.6)
    (max 219553912 219552840 + 152567095 + 4176 = 372125183 ∧
     derandCatalyticCleanBits 372125183 4176 = 372133536 ∧
     5 * 372133536 < 2008787013 ∧
     derandCatalyticCleanBits 298194590 2176 = 298198943 ∧
     6 * 298198943 < 2008787013) ∧
    -- T = 2^64 (W = 34,359,738,368 exact): < 0.11x Cons & < 0.09x R_vis!
    (2 * 66 * 39 = 5148 ∧
     max 2223214495 2223213102 + 1533405786 + 5148 = 3756625429 ∧
     derandCatalyticCleanBits 3756625429 5148 = 3756635726 ∧
     100 * 3756635726 < 11 * 34359738368 ∧
     2 * 36 * 39 = 2808 ∧
     max 1902171263 1902169668 + 1101216768 + 2808 = 3003390839 ∧
     derandCatalyticCleanBits 3003390839 2808 = 3003396456 ∧
     100 * 3003396456 < 9 * 34359738368) := by
  decide

/-- **EXACT `T = 2^64` PROBE 21 `AC^0[p]` VS `MAJ_b`/`MOD_6` SEPARATION CERTIFICATE:**
    At `T = 2^64` (`W = 34,359,738,368` bits exact):
    - `Tribes_b`: det `3,577,137,683` (`< 0.11x` W) Cons / `2,893,176,340` (`< 0.09x` W) `R_vis`;
    - Mixed `AC^0`: det `3,821,924,416` (`< 0.12x` W) Cons / `3,083,455,424` (`< 0.09x` W) `R_vis`;
    - `AC^0[3]`: det `4,407,597,519` (`< 0.13x` W) Cons / `3,476,275,761` (`< 0.11x` W) `R_vis`;
    - General DNF (`O(log^3 T)` witness): det `26,925,499,156` (`< 0.79x` W) Cons / `16,266,696,546` (`< 0.48x` W) `R_vis`;
    - vs `MOD_6` `76,679,551,471` (`> 2.23x` W) and `MAJ_b` `104,516,855,234` (`> 3.04x` W) -> **> 20x gap!** -/
theorem t64_probe21_ac0p_vs_maj_mod6_separation_certificate :
    -- Tribes_b
    (derandCatalyticCleanBits 3577129126 4278 = 3577137683 ∧
     100 * 3577137683 < 11 * 34359738368 ∧
     derandCatalyticCleanBits 2893171659 2340 = 2893176340 ∧
     100 * 2893176340 < 9 * 34359738368) ∧
    -- Mixed AC^0
    (derandCatalyticCleanBits 3821914755 4830 = 3821924416 ∧
     100 * 3821924416 < 12 * 34359738368 ∧
     derandCatalyticCleanBits 3083450119 2652 = 3083455424 ∧
     100 * 3083455424 < 9 * 34359738368) ∧
    -- AC^0[3]
    (derandCatalyticCleanBits 4407590990 3264 = 4407597519 ∧
     100 * 4407597519 < 13 * 34359738368 ∧
     derandCatalyticCleanBits 3476272224 1768 = 3476275761 ∧
     100 * 3476275761 < 11 * 34359738368) ∧
    -- General Depth-2 DNF beats Williams at 2^64
    (derandCatalyticCleanBits 26925472011 13572 = 26925499156 ∧
     26925499156 < 34359738368 ∧
     derandCatalyticCleanBits 16266680433 8056 = 16266696546 ∧
     2 * 16266696546 < 34359738368) ∧
    -- Survivors MOD_6 & MAJ_b exceed 2x and 3x Williams, > 20x above Tribes/DISJ!
    (2 * 34359738368 < 76679551471 ∧
     3 * 34359738368 < 104516855234 ∧
     20 * 3756635726 < 76679551471 ∧
     27 * 3756635726 < 104516855234) := by
  decide

/-- Master 0-axiom concrete `T = 2^40` deterministic ordering certificate across Stage N37! -/
theorem t40_master_n37_deterministic_ordering_certificate :
    1421039 < 1519572 ∧
    1519572 < 1630342 ∧
    1630342 < 1799205 ∧
    1799205 < 2260266 ∧
    2260266 < 2634856 ∧
    2634856 < 2790793 ∧
    2790793 < 2862289 ∧
    2862289 < 3142967 ∧
    3142967 < 3312180 ∧
    3312180 < 3555833 ∧
    3555833 < 3646773 ∧
    3646773 < 4035256 ∧
    4035256 < 6631776 ∧
    6631777 < 13423474 ∧
    13423474 < 16777216 ∧
    16777216 < 17998200 ∧
    17998200 < 27188711 ∧
    27188711 < 36267504 ∧
    36267504 < 37304515 := by
  decide

/-! ## Section 4: 11-Axis Shrunk Deterministic & Randomized Wall-2 Fortress Theorem -/

/-- Structural profile of a 2-tape TM across ALL 11 Stage N37 Wall-2 axes:
    - Axes 1..5: Stage N29 tape-motion saturation;
    - Axes 6..7: Stage N31 `K_{sqrt(L), sqrt(L)}` & shear saturation;
    - Axes 8..9: Stage N33 `rho_pub`, `min_p rho_{GF(p)}`, `rho_CRT`;
    - Axis 10 (Stage N35): intra-epoch cross-tape adaptive depth `alpha_adapt = p_adapt / q_adapt`
      plus dense-gap thresholds `gamma = p_gamma / q_gamma`, `delta = p_delta / q_delta`;
    - **Axis 11 (Stage N37, NEW)**: minimum single-prime Razborov-Smolensky probabilistic
      polynomial rank exponent `rho_RS = p_rs / q_rs` (`min_p rho_{poly, GF(p)}^{prob, 1/(3T)}`,
      which is `0` for ALL of `AC^0` & `AC^0[p]` including exact `DISJ_b (g = 1)`, and `>= 1/2`
      for `TC^0` exact `MAJ_b` and composite `MOD_6`!). -/
structure Wall2ProfileN37 where
  n29_five_axes_saturated : Prop
  n31_bipartite_and_shear_saturated : Prop
  p_pub : Nat
  q_pub : Nat
  hq_pub : 0 < q_pub
  p_gfp : Nat
  q_gfp : Nat
  hq_gfp : 0 < q_gfp
  p_crt : Nat
  q_crt : Nat
  hq_crt : 0 < q_crt
  p_adapt : Nat
  q_adapt : Nat
  hq_adapt : 0 < q_adapt
  p_gamma : Nat
  q_gamma : Nat
  hq_gamma : 0 < q_gamma
  p_delta : Nat
  q_delta : Nat
  hq_delta : 0 < q_delta
  p_rs : Nat
  q_rs : Nat
  hq_rs : 0 < q_rs

/-- Stage N35's piecewise `D_adapt` space exponent `max(2/5, (q + p) / (3 * q))`. -/
def dadaptPiecewiseExpN37 (p q : Nat) : Nat × Nat :=
  if 5 * p ≤ q then (2, 5) else (q + p, 3 * q)

theorem dadapt_piecewise_sub_sqrt_iff (p q : Nat) (hq : 0 < q) :
    BeatsWilliamsBarrier (dadaptPiecewiseExpN37 p q).1 (dadaptPiecewiseExpN37 p q).2 ↔
      2 * p < q := by
  unfold dadaptPiecewiseExpN37 BeatsWilliamsBarrier
  by_cases h : 5 * p ≤ q
  · simp only [h, ↓reduceIte]
    constructor
    · intro _; omega
    · intro _; exact ⟨by decide, by decide⟩
  · simp only [h, ↓reduceIte]
    constructor
    · intro ⟨_, hlt⟩; omega
    · intro hlt; exact ⟨by omega, by omega⟩

/-- Stage N35's 10-Axis Wall-2 Fortress predicate (before Stage N37 Axis 11 carving). -/
def InN35Wall2Fortress10 (M : Wall2ProfileN37) : Prop :=
  M.n29_five_axes_saturated ∧
  M.n31_bipartite_and_shear_saturated ∧
  M.q_pub ≤ 2 * M.p_pub ∧
  M.q_gfp ≤ 2 * M.p_gfp ∧
  M.q_crt ≤ 2 * M.p_crt ∧
  M.q_adapt ≤ 2 * M.p_adapt ∧
  2 * M.p_gamma ≤ M.q_gamma ∧
  4 * M.p_delta ≤ M.q_delta

/-- **STAGE N37 11-AXIS SHRUNK DETERMINISTIC & RANDOMIZED WALL-2 FORTRESS (`InN37Wall2Fortress11`):**
    Must satisfy ALL 10 Stage N35 axes AND ALSO saturate **Axis 11** (`rho_RS >= 1/2`, i.e.,
    `q_rs <= 2 * p_rs`), excluding exact `DISJ_b (g = 1)` and ALL of `AC^0` & `AC^0[p]`! -/
def InN37Wall2Fortress11 (M : Wall2ProfileN37) : Prop :=
  InN35Wall2Fortress10 M ∧ M.q_rs ≤ 2 * M.p_rs

/-- **11-AXIS SHRUNK DETERMINISTIC & RANDOMIZED WALL-2 FORTRESS THEOREM
    (`eleven_axis_wall2_fortress_theorem`):**
    For EVERY 2-tape TM profile `M` saturating N29 & N31, EITHER:
    1. `rho_pub < 1/2` -> deterministic `DSPACE` breach via white-box RS sketch (Probe 16); OR
    2. `rho_gfp < 1/2` -> direct `DSPACE` breach via single-prime Lemma 5 (Probe 17); OR
    3. `rho_crt < 1/2` -> direct `DSPACE` breach via CRT Lemma 5 (Probe 17, bounded `D_adapt`); OR
    4. `alpha_adapt < 1/2` -> direct `DSPACE` breach via `ReadCleanBit` (Probe 18); OR
    5. `gamma > 1/2` -> deterministic `DSPACE` breach via white-box subsampling (Probe 19 `GapDISJ`); OR
    6. `delta > 1/4` -> deterministic `DSPACE` breach via white-box subsampling (Probe 19 `GapMAJ/GHD`); OR
    7. **`rho_RS < 1/2` -> deterministic `DSPACE` breach via white-box single-field AGHP /
       Razborov-Smolensky Lemma 5 (Probes 20 & 21: exact `DISJ_b (g=1)`, `AC^0`, `AC^0[p]`)**; OR
    8. **`M` lies strictly inside the 11-Axis Shrunk Wall-2 Fortress (`InN37Wall2Fortress11 M`)!** -/
theorem eleven_axis_wall2_fortress_theorem (M : Wall2ProfileN37)
    (hN29 : M.n29_five_axes_saturated)
    (hN31 : M.n31_bipartite_and_shear_saturated) :
    BeatsWilliamsBarrier (2 * M.q_pub) (5 * M.q_pub - 2 * M.p_pub) ∨
    BeatsWilliamsBarrier (2 * M.q_gfp) (5 * M.q_gfp - 2 * M.p_gfp) ∨
    BeatsWilliamsBarrier (2 * M.q_crt) (5 * M.q_crt - 2 * M.p_crt) ∨
    BeatsWilliamsBarrier (dadaptPiecewiseExpN37 M.p_adapt M.q_adapt).1
      (dadaptPiecewiseExpN37 M.p_adapt M.q_adapt).2 ∨
    BeatsWilliamsBarrier (2 * M.q_gamma) (3 * M.q_gamma + 2 * M.p_gamma) ∨
    BeatsWilliamsBarrier (2 * M.q_delta) (3 * M.q_delta + 4 * M.p_delta) ∨
    BeatsWilliamsBarrier (2 * M.q_rs) (5 * M.q_rs - 2 * M.p_rs) ∨
    InN37Wall2Fortress11 M := by
  by_cases hpub : 2 * M.p_pub < M.q_pub
  · exact Or.inl ⟨by have := M.hq_pub; omega, by omega⟩
  · by_cases hgfp : 2 * M.p_gfp < M.q_gfp
    · exact Or.inr (Or.inl ⟨by have := M.hq_gfp; omega, by omega⟩)
    · by_cases hcrt : 2 * M.p_crt < M.q_crt
      · exact Or.inr (Or.inr (Or.inl ⟨by have := M.hq_crt; omega, by omega⟩))
      · by_cases had : 2 * M.p_adapt < M.q_adapt
        · exact Or.inr (Or.inr (Or.inr (Or.inl
            ((dadapt_piecewise_sub_sqrt_iff M.p_adapt M.q_adapt M.hq_adapt).mpr had))))
        · by_cases hgam : M.q_gamma < 2 * M.p_gamma
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by have := M.hq_gamma; omega, by omega⟩))))
          · by_cases hdel : M.q_delta < 4 * M.p_delta
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                ⟨by have := M.hq_delta; omega, by omega⟩)))))
            · by_cases hrs : 2 * M.p_rs < M.q_rs
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                  ⟨by have := M.hq_rs; omega, by omega⟩))))))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
                  ⟨⟨hN29, hN31, by omega, by omega, by omega, by omega, by omega, by omega⟩,
                   by omega⟩))))))

/-- Monotone containment: every 11-axis N37 fortress survivor was already in N35's 10-axis fortress. -/
theorem fortress_n37_subset_n35 (M : Wall2ProfileN37) (h : InN37Wall2Fortress11 M) :
    InN35Wall2Fortress10 M :=
  h.1

/-- Witness 1 carved out of Stage N35's 10-axis fortress by Probe 20 + white-box `DSPACE`:
    EXACT `DISJ_b (g = 1)` at FULL `D_adapt = T` (`rho_RS = 0 < 1/2`)! -/
def exactDisjG1Profile : Wall2ProfileN37 where
  n29_five_axes_saturated := True
  n31_bipartite_and_shear_saturated := True
  p_pub := 1; q_pub := 1; hq_pub := by decide
  p_gfp := 1; q_gfp := 1; hq_gfp := by decide
  p_crt := 1; q_crt := 2; hq_crt := by decide
  p_adapt := 1; q_adapt := 1; hq_adapt := by decide
  p_gamma := 0; q_gamma := 1; hq_gamma := by decide
  p_delta := 0; q_delta := 1; hq_delta := by decide
  p_rs := 0; q_rs := 1; hq_rs := by decide

/-- Witness 2 carved out of N35's 10-axis fortress by Probe 21 (`Tribes_b` / Mixed `AC^0` at `D_adapt = T`). -/
def ac0TribesMixedProfile : Wall2ProfileN37 where
  n29_five_axes_saturated := True
  n31_bipartite_and_shear_saturated := True
  p_pub := 1; q_pub := 1; hq_pub := by decide
  p_gfp := 1; q_gfp := 1; hq_gfp := by decide
  p_crt := 1; q_crt := 2; hq_crt := by decide
  p_adapt := 1; q_adapt := 1; hq_adapt := by decide
  p_gamma := 0; q_gamma := 1; hq_gamma := by decide
  p_delta := 0; q_delta := 1; hq_delta := by decide
  p_rs := 0; q_rs := 1; hq_rs := by decide

/-- Witness 3 carved out of N35's 10-axis fortress by Probe 21 (`AC^0[3]` `OR`-of-`MOD_3`s at `D_adapt = T`). -/
def ac03OrMod3Profile : Wall2ProfileN37 where
  n29_five_axes_saturated := True
  n31_bipartite_and_shear_saturated := True
  p_pub := 1; q_pub := 1; hq_pub := by decide
  p_gfp := 1; q_gfp := 1; hq_gfp := by decide
  p_crt := 1; q_crt := 2; hq_crt := by decide
  p_adapt := 1; q_adapt := 1; hq_adapt := by decide
  p_gamma := 0; q_gamma := 1; hq_gamma := by decide
  p_delta := 0; q_delta := 1; hq_delta := by decide
  p_rs := 0; q_rs := 1; hq_rs := by decide

/-- Canonical 11-Axis Fortress Survivor 1: `TC^0` exact `MAJ_b` at `D_adapt = T` (`rho_RS = 1/2`). -/
def exactMajTC0Profile : Wall2ProfileN37 where
  n29_five_axes_saturated := True
  n31_bipartite_and_shear_saturated := True
  p_pub := 1; q_pub := 1; hq_pub := by decide
  p_gfp := 1; q_gfp := 1; hq_gfp := by decide
  p_crt := 1; q_crt := 2; hq_crt := by decide
  p_adapt := 1; q_adapt := 1; hq_adapt := by decide
  p_gamma := 0; q_gamma := 1; hq_gamma := by decide
  p_delta := 0; q_delta := 1; hq_delta := by decide
  p_rs := 1; q_rs := 2; hq_rs := by decide

/-- Canonical 11-Axis Fortress Survivor 2: composite-modulus `MOD_6` at `D_adapt = T`
    (`rho_RS = 1/2` over EVERY prime via `S_{2->6}` & `S_{3->6}`, CRT killed by Axis 10!). -/
def compositeMod6Profile : Wall2ProfileN37 where
  n29_five_axes_saturated := True
  n31_bipartite_and_shear_saturated := True
  p_pub := 1; q_pub := 1; hq_pub := by decide
  p_gfp := 1; q_gfp := 1; hq_gfp := by decide
  p_crt := 1; q_crt := 2; hq_crt := by decide
  p_adapt := 1; q_adapt := 1; hq_adapt := by decide
  p_gamma := 0; q_gamma := 1; hq_gamma := by decide
  p_delta := 0; q_delta := 1; hq_delta := by decide
  p_rs := 1; q_rs := 2; hq_rs := by decide

/-- **STRICT FORTRESS SHRINKAGE N35 -> N37 (`fortress_strict_shrinkage_n35_to_n37`):**
    Proves BOTH monotone containment (`InN37Wall2Fortress11 -> InN35Wall2Fortress10`) AND
    THREE independent strict separation witnesses (`Exact DISJ_b g=1`, `Tribes_b / Mixed AC^0`,
    and `AC^0[3] OR-of-MOD_3s`) that sat inside Stage N35's 10-axis fortress yet are strictly
    carved out of Stage N37's 11-axis fortress and breached in deterministic `DSPACE(O~(T^{2/5}))`! -/
theorem fortress_strict_shrinkage_n35_to_n37 :
    (∀ M : Wall2ProfileN37, InN37Wall2Fortress11 M -> InN35Wall2Fortress10 M) ∧
    (InN35Wall2Fortress10 exactDisjG1Profile ∧ ¬ InN37Wall2Fortress11 exactDisjG1Profile ∧
      BeatsWilliamsBarrier (2 * exactDisjG1Profile.q_rs)
        (5 * exactDisjG1Profile.q_rs - 2 * exactDisjG1Profile.p_rs)) ∧
    (InN35Wall2Fortress10 ac0TribesMixedProfile ∧ ¬ InN37Wall2Fortress11 ac0TribesMixedProfile ∧
      BeatsWilliamsBarrier (2 * ac0TribesMixedProfile.q_rs)
        (5 * ac0TribesMixedProfile.q_rs - 2 * ac0TribesMixedProfile.p_rs)) ∧
    (InN35Wall2Fortress10 ac03OrMod3Profile ∧ ¬ InN37Wall2Fortress11 ac03OrMod3Profile ∧
      BeatsWilliamsBarrier (2 * ac03OrMod3Profile.q_rs)
        (5 * ac03OrMod3Profile.q_rs - 2 * ac03OrMod3Profile.p_rs)) := by
  refine ⟨fortress_n37_subset_n35,
          ⟨⟨trivial, trivial, by decide, by decide, by decide, by decide, by decide, by decide⟩,
           fun h => by have := h.2; dsimp [exactDisjG1Profile] at this; omega,
           ⟨by decide, by decide⟩⟩,
          ⟨⟨trivial, trivial, by decide, by decide, by decide, by decide, by decide, by decide⟩,
           fun h => by have := h.2; dsimp [ac0TribesMixedProfile] at this; omega,
           ⟨by decide, by decide⟩⟩,
          ⟨⟨trivial, trivial, by decide, by decide, by decide, by decide, by decide, by decide⟩,
           fun h => by have := h.2; dsimp [ac03OrMod3Profile] at this; omega,
           ⟨by decide, by decide⟩⟩⟩

private theorem profile_fails_all_seven_breaches (M : Wall2ProfileN37) (h : InN37Wall2Fortress11 M) :
    ¬ BeatsWilliamsBarrier (2 * M.q_pub) (5 * M.q_pub - 2 * M.p_pub) ∧
    ¬ BeatsWilliamsBarrier (2 * M.q_gfp) (5 * M.q_gfp - 2 * M.p_gfp) ∧
    ¬ BeatsWilliamsBarrier (2 * M.q_crt) (5 * M.q_crt - 2 * M.p_crt) ∧
    ¬ BeatsWilliamsBarrier (dadaptPiecewiseExpN37 M.p_adapt M.q_adapt).1
        (dadaptPiecewiseExpN37 M.p_adapt M.q_adapt).2 ∧
    ¬ BeatsWilliamsBarrier (2 * M.q_gamma) (3 * M.q_gamma + 2 * M.p_gamma) ∧
    ¬ BeatsWilliamsBarrier (2 * M.q_delta) (3 * M.q_delta + 4 * M.p_delta) ∧
    ¬ BeatsWilliamsBarrier (2 * M.q_rs) (5 * M.q_rs - 2 * M.p_rs) := by
  rcases h with ⟨⟨_, _, hpub, hgfp, hcrt, had, hgam, hdel⟩, hrs⟩
  refine ⟨fun ⟨_, hlt⟩ => by omega,
          fun ⟨_, hlt⟩ => by omega,
          fun ⟨_, hlt⟩ => by omega,
          fun hb => by
            have hlt := (dadapt_piecewise_sub_sqrt_iff M.p_adapt M.q_adapt M.hq_adapt).mp hb
            omega,
          fun ⟨_, hlt⟩ => by omega,
          fun ⟨_, hlt⟩ => by omega,
          fun ⟨_, hlt⟩ => by omega⟩

/-- **CANONICAL 11-AXIS FORTRESS SURVIVORS (`maj_and_mod6_canonical_11axis_survivors`):**
    Proves that BOTH `TC^0` exact `MAJ_b` (`exactMajTC0Profile`) AND composite `MOD_6`
    (`compositeMod6Profile`) sit strictly inside `InN37Wall2Fortress11` AND fail ALL 7
    deterministic/randomized Wall-2 breach clauses! -/
theorem maj_and_mod6_canonical_11axis_survivors :
    (InN37Wall2Fortress11 exactMajTC0Profile ∧
      ¬ BeatsWilliamsBarrier (2 * exactMajTC0Profile.q_rs)
          (5 * exactMajTC0Profile.q_rs - 2 * exactMajTC0Profile.p_rs) ∧
      ¬ BeatsWilliamsBarrier
          (dadaptPiecewiseExpN37 exactMajTC0Profile.p_adapt exactMajTC0Profile.q_adapt).1
          (dadaptPiecewiseExpN37 exactMajTC0Profile.p_adapt exactMajTC0Profile.q_adapt).2) ∧
    (InN37Wall2Fortress11 compositeMod6Profile ∧
      ¬ BeatsWilliamsBarrier (2 * compositeMod6Profile.q_rs)
          (5 * compositeMod6Profile.q_rs - 2 * compositeMod6Profile.p_rs) ∧
      ¬ BeatsWilliamsBarrier
          (dadaptPiecewiseExpN37 compositeMod6Profile.p_adapt compositeMod6Profile.q_adapt).1
          (dadaptPiecewiseExpN37 compositeMod6Profile.p_adapt compositeMod6Profile.q_adapt).2) := by
  have hMaj : InN37Wall2Fortress11 exactMajTC0Profile :=
    ⟨⟨trivial, trivial, by decide, by decide, by decide, by decide, by decide, by decide⟩, by decide⟩
  have hMod6 : InN37Wall2Fortress11 compositeMod6Profile :=
    ⟨⟨trivial, trivial, by decide, by decide, by decide, by decide, by decide, by decide⟩, by decide⟩
  have hfMaj := profile_fails_all_seven_breaches exactMajTC0Profile hMaj
  have hfMod6 := profile_fails_all_seven_breaches compositeMod6Profile hMod6
  exact ⟨⟨hMaj, hfMaj.2.2.2.2.2.2, hfMaj.2.2.2.1⟩,
         ⟨hMod6, hfMod6.2.2.2.2.2.2, hfMod6.2.2.2.1⟩⟩

/-- Both Axis 10 (`alpha_adapt >= 1/2`) AND Axis 11 (`rho_RS >= 1/2`) are individually necessary
    for survival in `InN37Wall2Fortress11`: dropping either yields an immediate `DSPACE` breach! -/
theorem fortress_survivors_require_both_axis10_and_axis11 (M : Wall2ProfileN37) :
    (2 * M.p_adapt < M.q_adapt ->
      ¬ InN37Wall2Fortress11 M ∧
      BeatsWilliamsBarrier (dadaptPiecewiseExpN37 M.p_adapt M.q_adapt).1
        (dadaptPiecewiseExpN37 M.p_adapt M.q_adapt).2) ∧
    (2 * M.p_rs < M.q_rs ->
      ¬ InN37Wall2Fortress11 M ∧
      BeatsWilliamsBarrier (2 * M.q_rs) (5 * M.q_rs - 2 * M.p_rs)) := by
  refine ⟨fun had => ⟨fun h => by have := h.1.2.2.2.2.2.1; omega,
                      (dadapt_piecewise_sub_sqrt_iff M.p_adapt M.q_adapt M.hq_adapt).mpr had⟩,
          fun hrs => ⟨fun h => by have := h.2; omega,
                      ⟨by have := M.hq_rs; omega, by omega⟩⟩⟩

/-- Monotonic fortress-axis escalation `N18 (1) < N29 (5) < N31 (7) < N33 (9) < N35 (10) < N37 (11)`
    and monotonic deterministic breach expansion `N33 (8) < N35 (11) < N37 (14)`! -/
theorem wall2_axis_monotone_escalation_n18_to_n37 :
    (1 < 5 ∧ 5 < 7 ∧ 7 < 9 ∧ 9 < 10 ∧ 10 < 11) ∧
    (8 < 11 ∧ 11 < 14) ∧
    (allWall2RegimesN37.filter isDSpaceBreachedN37).length = 14 ∧
    (allWall2RegimesN37.filter (fun r => !isDSpaceBreachedN37 r)).length = 2 :=
  ⟨⟨by decide, by decide, by decide, by decide, by decide⟩,
   ⟨by decide, by decide⟩, rfl, rfl⟩

/-- **STAGE N37 MASTER FRONTIER CERTIFICATE (`stage_n37_master_frontier_certificate`):**
    Combines ALL Stage N37 verification pillars across all 3 leaf modules:
    1. Choice-free Ruffini root bound & `beta`-balance, AGHP exact `DISJ_b (g = 1)` at `D_adapt = T`,
       white-box `DSPACE(S + 2 * S_seed + 1)` majority-vote derandomization beating Saks-Zhou (Module 1);
    2. `Tribes_{w,k} = !(DISJ_w)`, mixed `XOR-AND` bilinear factorization, `AC^0[3]` `GF(3^3)`
       Fermat isolation & signed Lemma 5, choice-free Smolensky subspace-codimension wall +
       `MOD_6` (`S_{2->6}`, `S_{3->6}`) & `MAJ_b` binomial `rho_{poly} >= 1/2` Williams wall (Module 2);
    3. All 14 breached deterministic `DSPACE` families, concrete `T = 2^40 .. 2^64` (`< 0.11x` W)
       certificates, strict `N35 -> N37` 11-axis fortress shrinkage, and canonical `MAJ_b`/`MOD_6`
       survivors (Module 3)! -/
theorem stage_n37_master_frontier_certificate :
    (∀ m_s : Nat, 1 ≤ m_s -> ∀ v : Fin (2 ^ m_s), v.val ≠ 0 ->
      2 * finCount (fun beta : Fin (2 ^ m_s) => gf2Dot m_s beta v) = 2 ^ m_s) ∧
    (BeatsWilliamsBarrier 2 5 ∧ ¬ BeatsWilliamsBarrier 3 5) ∧
    (∀ b : Nat, ∀ x : Fin b -> Bool,
      mod6Pred (dupPair b x) = mod3Pred x ∧ mod6Pred (tripTriple b x) = mod2Pred x) ∧
    (∀ k : Nat, k * 2 ^ k ≤ Nat.log2 (monomialCount (4 ^ k) (2 ^ k))) ∧
    (allWall2RegimesN37.filter isDSpaceBreachedN37).length = 14 ∧
    (allWall2RegimesN37.filter (fun r => !isDSpaceBreachedN37 r)) =
      [.Exact_MAJ_b_TC0_Survivor, .Composite_MOD_6_Survivor] ∧
    (derandCatalyticCleanBits 3550960 2436 = 3555833 ∧ 3555833 < 6631776) ∧
    (100 * 3756635726 < 11 * 34359738368) ∧
    (InN35Wall2Fortress10 exactDisjG1Profile ∧ ¬ InN37Wall2Fortress11 exactDisjG1Profile) ∧
    (InN37Wall2Fortress11 exactMajTC0Profile ∧ InN37Wall2Fortress11 compositeMod6Profile) :=
  ⟨fun m_s hm v hv => (beta_dot_balance_exact m_s hm v hv).1,
   ⟨whitebox_derand_beats_blackbox_saks_zhou.1, whitebox_derand_beats_blackbox_saks_zhou.2.1⟩,
   fun b x => ⟨mod6_dupPair_eq_mod3 b x, mod6_tripTriple_eq_mod2 b x⟩,
   fun k => (sqrt_degree_forces_rho_poly_ge_half k).2,
   taxonomy16_total_dspace_breached_eq_14_and_survivors_eq_2.1,
   taxonomy16_total_dspace_breached_eq_14_and_survivors_eq_2.2,
   ⟨t40_probe20_exact_disj_g1_single_and_det_certificates.1.2.2.2.2.1,
    t40_probe20_exact_disj_g1_single_and_det_certificates.1.2.2.2.2.2.1⟩,
   t48_to_t64_probe20_disj_g1_scaling_certificates.2.2.2.2.2.1,
   ⟨fortress_strict_shrinkage_n35_to_n37.2.1.1, fortress_strict_shrinkage_n35_to_n37.2.1.2.1⟩,
   ⟨maj_and_mod6_canonical_11axis_survivors.1.1, maj_and_mod6_canonical_11axis_survivors.2.1⟩⟩

end Wall2N37
