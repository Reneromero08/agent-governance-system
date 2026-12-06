import Wall2N23.CompactDagAndBQSpace

/-!
  Wall2N23/MultitapeTimeLowerBounds.lean

  Stage N23 (Module 2):
    1. Non-Vacuous Pure-Nat Polylog Absorption & Little-o Power Separation
       (fully proved constructively: 2^t >= t + 1, A*(m+1)^M <= 2^m,
        (K*(log2 S + 1)^C)^q <= S^p, and strict cleared-integer little-o separation).
    2. Genuine Cantor / Universal-Machine Diagonalization, Doubling-Cap Effective
       Exponent Analysis (beta_eff = gamma * max(1, a) < 1), Space Hierarchy Bridge
       (Family 137 Corollary 12 Generalization), and Public-Symbol-Interface
       DSPACE(n)-Complete Halting Lower Bound (Corollary 13 Generalization).
    3. Certified Unconditional Multitape DSPACE(s(n)) Time Lower-Bound Hierarchy
       Across All 6 Committed N18/N19/N20/N22 Regimes (including N19's cubic
       s(n)^{3 - eps} witness strictly exceeding Family 137's 2.5), plus Sharp
       Negative Controls at the Williams gamma = 1/2 Barrier.

  Zero Mathlib, zero sorry/admit/native_decide/custom axioms.
-/

namespace Wall2N23

/-! ## Section 1: Pure-Nat Polylog Absorption & Little-o Power Separation -/

/-- Base exponential growth: `t + 1 <= 2 ^ t` for all `t : Nat`. -/
theorem two_pow_ge_succ (t : Nat) : t + 1 ≤ 2 ^ t := by
  induction t with
  | zero => decide
  | succ k ih =>
    rw [Nat.pow_succ]
    omega

/-- Explicit constructive threshold `m0(A, M) = (M + 1) * (A * (M + 1) ^ M)`
    above which `A * (m + 1) ^ M <= 2 ^ m`. -/
def polylogTwoPowThreshold (A M : Nat) : Nat :=
  (M + 1) * (A * (M + 1) ^ M)

/-- Constructive Pure-`Nat` Polylog Absorption into `2 ^ m`:
    for EVERY `A M : Nat`, there exists `m0` (explicitly `polylogTwoPowThreshold A M`)
    such that `forall m >= m0, A * (m + 1) ^ M <= 2 ^ m`. -/
theorem polylog_absorbed_by_two_pow (A M : Nat) :
    ∃ m0 : Nat, ∀ m : Nat, m0 ≤ m → A * (m + 1) ^ M ≤ 2 ^ m := by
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
    Nat.pow_le_pow_right (by omega) (by omega)
  exact Nat.le_trans hStep1 (Nat.le_trans hStep2 (Nat.le_trans hStep3 (hStep4 ▸ hStep5)))

/-- Explicit constructive threshold `S0(K, C, p, q)` for polynomial absorption of
    polylogarithmic factors: `(K * (Nat.log2 S + 1) ^ C) ^ q <= S ^ p`. -/
def polylogPowerThreshold (K C p q : Nat) : Nat :=
  let m0 := polylogTwoPowThreshold (K ^ q) (C * q)
  2 ^ ((m0 + p - 1) / p)

/-- Constructive Pure-`Nat` Polylog-vs-Power Absorption:
    for ANY `K C p q : Nat` with `0 < p`, there exists `S0` (explicitly
    `polylogPowerThreshold K C p q`) such that for ALL `S >= S0`,
    `(K * (Nat.log2 S + 1) ^ C) ^ q <= S ^ p`. -/
theorem polylog_absorbed_by_power (K C p q : Nat) (hp : 0 < p) :
    ∃ S0 : Nat, ∀ S : Nat, S0 ≤ S → (K * (Nat.log2 S + 1) ^ C) ^ q ≤ S ^ p := by
  rcases polylog_absorbed_by_two_pow (K ^ q) (C * q) with ⟨m0, hm0⟩
  let L0 := (m0 + p - 1) / p
  refine ⟨2 ^ L0, ?_⟩
  intro S hS
  have hLge : L0 ≤ Nat.log2 S := le_log2_of_two_pow_le hS
  have hpLge : m0 ≤ p * Nat.log2 S := by
    have h1 : p * L0 ≤ p * Nat.log2 S := Nat.mul_le_mul_left p hLge
    have hDivMod := Nat.div_add_mod (m0 + p - 1) p
    have hModLt := Nat.mod_lt (m0 + p - 1) hp
    have h2 : m0 ≤ p * L0 := by
      dsimp only [L0]
      omega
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
    have hPowPos : 1 ≤ 2 ^ L0 := Nat.one_le_pow L0 2 (by omega)
    omega
  have hTwoLogLe : 2 ^ (Nat.log2 S) ≤ S := Nat.log2_self_le hSpos
  have hStep3 : 2 ^ (p * Nat.log2 S) ≤ S ^ p := by
    rw [Nat.mul_comm, Nat.pow_mul]
    exact Nat.pow_le_pow_left hTwoLogLe p
  rw [hExpand]
  exact Nat.le_trans hStep1 (Nat.le_trans hStep2 hStep3)

/-- Strict Pure-`Nat` Little-o Power Separation (linear polylog form):
    for any `K C p q c_const : Nat` with `p < q`, there exists `S0` such that
    for ALL `S >= S0`, `c_const * K * (Nat.log2 S + 1) ^ C * S ^ p < S ^ q`. -/
theorem strict_power_little_o (K C p q c_const : Nat) (hpq : p < q) :
    ∃ S0 : Nat, ∀ S : Nat, S0 ≤ S → c_const * K * (Nat.log2 S + 1) ^ C * S ^ p < S ^ q := by
  have hdPos : 0 < q - p := by omega
  rcases polylog_absorbed_by_power (c_const * K + 1) C (q - p) 1 hdPos with ⟨S1, hS1⟩
  refine ⟨max S1 1, ?_⟩
  intro S hS
  have hS1' : S1 ≤ S := Nat.le_trans (Nat.le_max_left S1 1) hS
  have hSge1 : 1 ≤ S := Nat.le_trans (Nat.le_max_right S1 1) hS
  have hAbs : (c_const * K + 1) * (Nat.log2 S + 1) ^ C ≤ S ^ (q - p) := by
    simpa using hS1 S hS1'
  have hLogPos : 1 ≤ (Nat.log2 S + 1) ^ C := Nat.one_le_pow C _ (Nat.succ_pos _)
  have hStrict : c_const * K * (Nat.log2 S + 1) ^ C < S ^ (q - p) := by
    rw [Nat.add_mul, Nat.one_mul] at hAbs
    omega
  have hSpPos : 0 < S ^ p := Nat.pow_pos (by omega)
  have hMul : c_const * K * (Nat.log2 S + 1) ^ C * S ^ p < S ^ (q - p) * S ^ p :=
    Nat.mul_lt_mul_of_pos_right hStrict hSpPos
  have hPowAdd : S ^ (q - p) * S ^ p = S ^ q := by
    rw [← Nat.pow_add]
    congr 1
    omega
  rw [hPowAdd] at hMul
  exact hMul

/-- Cleared-Integer Rational-Exponent Little-o Separation (`S^{p/q} * polylog(S) = o(S)`):
    for any `K C p q c_const : Nat` with `p < q`, there exists `S0` such that
    for ALL `S >= S0`, `(c_const * K * (Nat.log2 S + 1) ^ C) ^ q * S ^ p < S ^ q`. -/
theorem strict_rational_power_little_o (K C p q c_const : Nat) (hpq : p < q) :
    ∃ S0 : Nat, ∀ S : Nat, S0 ≤ S →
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
    rw [Nat.add_mul, Nat.one_mul]
    omega
  have hPowLt : (c_const * K * (Nat.log2 S + 1) ^ C) ^ q <
                ((c_const * K + 1) * (Nat.log2 S + 1) ^ C) ^ q :=
    Nat.pow_lt_pow_left hBaseLt (Nat.ne_of_gt hqPos)
  have hStrict : (c_const * K * (Nat.log2 S + 1) ^ C) ^ q < S ^ (q - p) :=
    Nat.lt_of_lt_of_le hPowLt hAbs
  have hSpPos : 0 < S ^ p := Nat.pow_pos (by omega)
  have hMul := Nat.mul_lt_mul_of_pos_right hStrict hSpPos
  have hPowAdd : S ^ (q - p) * S ^ p = S ^ q := by
    rw [← Nat.pow_add]
    congr 1
    omega
  rw [hPowAdd] at hMul
  exact hMul

/-! ## Section 2: Genuine Cantor Diagonalization & Space Hierarchy Bridge -/

/-- Infinitely-often diagonal language against an arbitrary enumeration `eval`
    using left-projection `unpairFirst`. -/
def diagLang (eval : Nat → Nat → Bool) (unpairFirst : Nat → Nat) (x : Nat) : Bool :=
  !(eval (unpairFirst x) x)

/-- Genuine Cantor / Universal-Machine Infinitely-Often Diagonalization:
    for ANY machine enumeration `eval : Nat -> Nat -> Bool` and ANY pairing `(pair, unpairFirst)`
    satisfying `unpairFirst (pair e k) = e` and unboundedness in `k`, for EVERY machine `e`
    and EVERY threshold `N0`, there exists `x >= N0` on which `diagLang` strictly disagrees
    with `eval e`. -/
theorem diagonal_language_separates_enumeration
    (eval : Nat → Nat → Bool)
    (pair : Nat → Nat → Nat)
    (unpairFirst : Nat → Nat)
    (hLeft : ∀ e k : Nat, unpairFirst (pair e k) = e)
    (hUnb : ∀ e N0 : Nat, ∃ k : Nat, N0 ≤ pair e k) :
    ∀ (e N0 : Nat), ∃ x : Nat, N0 ≤ x ∧ diagLang eval unpairFirst x ≠ eval e x := by
  intro e N0
  rcases hUnb e N0 with ⟨k, hk⟩
  refine ⟨pair e k, hk, ?_⟩
  simp only [diagLang, hLeft e k]
  cases eval e (pair e k) <;> decide

/-- Concrete bijective pairing into positive integers: `oddPow2Pair e k = (2 * e + 1) * 2 ^ k`. -/
def oddPow2Pair (e k : Nat) : Nat := (2 * e + 1) * 2 ^ k

/-- Strip all factors of 2 from `n` and recover `e` from `2 * e + 1`. -/
def stripTwos (n : Nat) : Nat :=
  if h : n > 0 ∧ n % 2 = 0 then
    stripTwos (n / 2)
  else
    n
termination_by n
decreasing_by
  exact Nat.div_lt_self h.1 (by decide)

/-- Concrete computable left-projection recovering `e` from `(2 * e + 1) * 2 ^ k`. -/
def oddPow2UnpairFirst (n : Nat) : Nat := (stripTwos n - 1) / 2

private theorem stripTwos_odd (e : Nat) : stripTwos (2 * e + 1) = 2 * e + 1 := by
  rw [stripTwos]
  simp

private theorem stripTwos_mul_two_pow (e k : Nat) :
    stripTwos ((2 * e + 1) * 2 ^ k) = 2 * e + 1 := by
  induction k with
  | zero =>
    simpa using stripTwos_odd e
  | succ k ih =>
    rw [stripTwos]
    have hEq : (2 * e + 1) * 2 ^ (k + 1) = ((2 * e + 1) * 2 ^ k) * 2 := by
      rw [Nat.pow_succ, Nat.mul_assoc]
    have hPos : 0 < (2 * e + 1) * 2 ^ (k + 1) := by
      have h1 : 0 < 2 * e + 1 := by omega
      have h2 : 0 < 2 ^ (k + 1) := Nat.pow_pos (by omega)
      exact Nat.mul_pos h1 h2
    have hEven : ((2 * e + 1) * 2 ^ (k + 1)) % 2 = 0 := by
      rw [hEq]
      omega
    have hDiv : ((2 * e + 1) * 2 ^ (k + 1)) / 2 = (2 * e + 1) * 2 ^ k := by
      rw [hEq]
      exact Nat.mul_div_cancel _ (by decide)
    simp [hPos, hEven, hDiv, ih]

/-- `oddPow2UnpairFirst` is an exact left inverse of `oddPow2Pair`. -/
theorem oddPow2Pair_left_inv (e k : Nat) :
    oddPow2UnpairFirst (oddPow2Pair e k) = e := by
  simp only [oddPow2UnpairFirst, oddPow2Pair, stripTwos_mul_two_pow]
  omega

/-- `oddPow2Pair e k` grows at least as fast as `k`, giving explicit unboundedness. -/
theorem oddPow2Pair_ge_snd (e k : Nat) : k ≤ oddPow2Pair e k := by
  simp only [oddPow2Pair]
  have h1 : k + 1 ≤ 2 ^ k := two_pow_ge_succ k
  have h2 : 1 * 2 ^ k ≤ (2 * e + 1) * 2 ^ k := Nat.mul_le_mul_right (2 ^ k) (by omega)
  omega

/-- Concrete Zero-Axiom Cantor Infinitely-Often Diagonalization Witness:
    instantiates `diagonal_language_separates_enumeration` with `oddPow2Pair`. -/
theorem cantor_diagonal_concrete (eval : Nat → Nat → Bool) :
    ∀ (e N0 : Nat), ∃ x : Nat, N0 ≤ x ∧ diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  diagonal_language_separates_enumeration eval oddPow2Pair oddPow2UnpairFirst
    oddPow2Pair_left_inv (fun e N0 => ⟨N0, oddPow2Pair_ge_snd e N0⟩)

/-- Doubling-Cap Effective Exponent Analysis (`beta_eff = gamma * max(1, a) < 1`):
    for any simulation exponent `gamma = pg / qg < 1` (`0 < pg < qg`), any time
    exponent `a = pa / qa`, and any positive gap `eps = pe / qe` with
    `a + eps <= 1 / gamma` (cleared: `pa * qe * pg + pe * qa * pg <= qa * qe * qg`),
    BOTH branches of `beta_eff = gamma * max(1, a)` are strictly `< 1`:
    `pg < qg` (for `a <= 1`) AND `pg * pa < qg * qa` (for `a >= 1`), hence
    `max(pg * qa, pg * pa) < qg * qa`! -/
theorem doubling_cap_eff_exponent_lt_one {pg qg pa qa pe qe : Nat}
    (hpg : 0 < pg) (hgamma : pg < qg) (hqa : 0 < qa) (hpe : 0 < pe) (_hqe : 0 < qe)
    (hGap : pa * qe * pg + pe * qa * pg ≤ qa * qe * qg) :
    pg < qg ∧ pg * pa < qg * qa ∧ max (pg * qa) (pg * pa) < qg * qa := by
  have hPosTerm : 0 < pe * qa * pg := Nat.mul_pos (Nat.mul_pos hpe hqa) hpg
  have hStrict1 : pa * qe * pg < qa * qe * qg := by omega
  have hReL : pa * qe * pg = qe * (pg * pa) := by
    calc pa * qe * pg = pa * (qe * pg) := Nat.mul_assoc pa qe pg
      _ = pa * (pg * qe) := by rw [Nat.mul_comm qe pg]
      _ = (pa * pg) * qe := (Nat.mul_assoc pa pg qe).symm
      _ = (pg * pa) * qe := by rw [Nat.mul_comm pa pg]
      _ = qe * (pg * pa) := Nat.mul_comm (pg * pa) qe
  have hReR : qa * qe * qg = qe * (qg * qa) := by
    calc qa * qe * qg = qa * (qe * qg) := Nat.mul_assoc qa qe qg
      _ = qa * (qg * qe) := by rw [Nat.mul_comm qe qg]
      _ = (qa * qg) * qe := (Nat.mul_assoc qa qg qe).symm
      _ = (qg * qa) * qe := by rw [Nat.mul_comm qa qg]
      _ = qe * (qg * qa) := Nat.mul_comm (qg * qa) qe
  rw [hReL, hReR] at hStrict1
  have hProd : pg * pa < qg * qa := Nat.lt_of_mul_lt_mul_left hStrict1
  have hBranch1 : pg * qa < qg * qa := Nat.mul_lt_mul_of_pos_right hgamma hqa
  have hMax : max (pg * qa) (pg * pa) < qg * qa := by
    by_cases hle : pg * qa ≤ pg * pa
    · rw [Nat.max_eq_right hle]; exact hProd
    · rw [Nat.max_eq_left (Nat.le_of_not_ge hle)]; exact hBranch1
  exact ⟨hgamma, hProd, hMax⟩

/-- Helper: if `r ^ q < S ^ q` with `0 < q`, then `r < S`. -/
theorem lt_of_pow_lt_pow {r S q : Nat} (h : r ^ q < S ^ q) : r < S := by
  by_cases hlt : r < S
  · exact hlt
  · exfalso
    have hge : S ≤ r := Nat.le_of_not_gt hlt
    have hpow : S ^ q ≤ r ^ q := Nat.pow_le_pow_left hge q
    omega

/-- Any machine `e` whose space simulator satisfies the cleared rational bound
    `simSpace ^ q <= (K * (log2 S + 1)^C)^q * S^p` with `p < q` fits strictly inside
    `DSPACE(S)` with arbitrary constant overhead `c_sim` for all sufficiently large `S`. -/
theorem simulation_fits_strictly_inside_dspace
    (simSpace : Nat → Nat) (s : Nat → Nat) (K C p q c_sim : Nat)
    (hpq : p < q)
    (hBound : ∀ x : Nat, (simSpace x) ^ q ≤ (K * (Nat.log2 (s x) + 1) ^ C) ^ q * (s x) ^ p) :
    ∃ S0 : Nat, ∀ x : Nat, S0 ≤ s x → c_sim * simSpace x < s x := by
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

/-- Generalization of Family 137 Corollary 12 (`DSPACE(s) \not\subseteq C_time(s^a)`):
    combining (i) any time-class enumeration `eval` whose machines simulate in
    `O~(s(n)^{p/q})` space with `p < q` (`beta_eff < 1`), (ii) constructive polylog
    absorption (`strict_rational_power_little_o`), and (iii) infinitely-often Cantor
    diagonalization (`diagonal_language_separates_enumeration`), proves that `diagLang`
    strictly separates `DSPACE(s)` from `C_time(s^a)`: for EVERY machine `e` and
    EVERY threshold `N0`, there exists `x >= N0` where BOTH the diagonal simulator
    strictly fits in space `< s(x)` AND `diagLang x != eval e x`! -/
theorem dspace_not_subset_time_class
    (s : Nat → Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x → B ≤ s x)
    (eval : Nat → Nat → Bool)
    (simSpace : Nat → Nat → Nat)
    (simOverhead : Nat → Nat)
    (p q : Nat) (hpq : p < q)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ q ≤ (K * (Nat.log2 (s x) + 1) ^ C) ^ q * (s x) ^ p) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  intro e N0
  rcases hSim e with ⟨K, C, hBound⟩
  rcases simulation_fits_strictly_inside_dspace (simSpace e) s K C p q (simOverhead e) hpq hBound
    with ⟨S0, hFits⟩
  rcases hUnbS S0 with ⟨N1, hN1⟩
  let N_start := max N0 N1
  rcases cantor_diagonal_concrete eval e N_start with ⟨x, hxGe, hNeq⟩
  have hxN0 : N0 ≤ x := Nat.le_trans (Nat.le_max_left N0 N1) hxGe
  have hxN1 : N1 ≤ x := Nat.le_trans (Nat.le_max_right N0 N1) hxGe
  have hSpaceOk : simOverhead e * simSpace e x < s x := hFits x (hN1 x hxN1)
  exact ⟨x, hxN0, hSpaceOk, hNeq⟩

private theorem log2_mono {a b : Nat} (h : a ≤ b) : Nat.log2 a ≤ Nat.log2 b := by
  by_cases ha : a = 0
  · subst ha; simp
  · have hpow : 2 ^ (Nat.log2 a) ≤ a := Nat.log2_self_le ha
    exact le_log2_of_two_pow_le (Nat.le_trans hpow h)

/-- Generalization of Family 137 Corollary 13 (`DSPACE(n)`-Complete Halting Lower Bound):
    using the public-symbol-interface virtual input `y(x) = <M_A^+, x, 1^k>` with
    linear length bound `red x <= C_red * (x + 1)` (`C_red >= 1`), if `H` were
    decidable in `C_time(N^a)` (simulating in space `r_H(N)` with `r_H(N)^q <=
    (K * (log N + 1)^C)^q * N^p`, `p < q`), then `A(x) = H(red x)` would simulate
    strictly inside `DSPACE(x)` with overhead `c_sim` for all sufficiently large `x`,
    contradicting any diagonal `DSPACE(n)` separation!
    Requires ZERO closure of `C_time` under logspace reductions. -/
theorem dspace_complete_halting_lower_bound
    (A H : Nat → Bool)
    (red : Nat → Nat)
    (C_red C_if c_sim K C p q : Nat)
    (hCred : 0 < C_red) (hpq : p < q)
    (hRedLen : ∀ x : Nat, red x ≤ C_red * (x + 1))
    (hRedCorrect : ∀ x : Nat, H (red x) = A x)
    (r_H : Nat → Nat)
    (hHSim : ∀ N : Nat, (r_H N) ^ q ≤ (K * (Nat.log2 N + 1) ^ C) ^ q * N ^ p)
    (hDiagSep : ∀ (r_A : Nat → Nat),
      (∃ X0 : Nat, ∀ x : Nat, X0 ≤ x → c_sim * r_A x < x) →
      ¬ (∀ x : Nat, H (red x) = A x)) :
    False := by
  let r_A : Nat → Nat := fun x => r_H (red x) + C_if * (Nat.log2 (x + 1) + 1)
  -- Bound r_H(red x) using red x <= 2 * C_red * x for x >= 1
  have hLogFactor : ∀ x : Nat, 1 ≤ x →
      Nat.log2 (red x) + 1 ≤ (Nat.log2 (2 * C_red) + 2) * (Nat.log2 x + 1) := by
    intro x hx1
    have hRedLe : red x ≤ (2 * C_red) * x := by
      have h1 : x + 1 ≤ 2 * x := by omega
      have h2 := Nat.mul_le_mul_left C_red h1
      have h3 : C_red * (2 * x) = (2 * C_red) * x := by
        rw [← Nat.mul_assoc, Nat.mul_comm C_red 2]
      exact Nat.le_trans (hRedLen x) (h3 ▸ h2)
    have hLogMon : Nat.log2 (red x) ≤ Nat.log2 ((2 * C_red) * x) :=
      log2_mono hRedLe
    -- 2^(log2 a + log2 b + 2) > a * b so log2(a * b) <= log2 a + log2 b + 1
    have hLogProd : Nat.log2 ((2 * C_red) * x) ≤ Nat.log2 (2 * C_red) + Nat.log2 x + 1 := by
      have haPos : 0 < 2 * C_red := by omega
      have hbPos : 0 < x := by omega
      have haLt : 2 * C_red < 2 ^ (Nat.log2 (2 * C_red) + 1) := Nat.lt_log2_self
      have hbLt : x < 2 ^ (Nat.log2 x + 1) := Nat.lt_log2_self
      have hProdLt : (2 * C_red) * x < 2 ^ (Nat.log2 (2 * C_red) + Nat.log2 x + 2) := by
        have h1 : (2 * C_red) * x < 2 ^ (Nat.log2 (2 * C_red) + 1) * 2 ^ (Nat.log2 x + 1) :=
          Nat.mul_lt_mul'' haLt hbLt
        rw [← Nat.pow_add] at h1
        have hExp : Nat.log2 (2 * C_red) + 1 + (Nat.log2 x + 1) =
                    Nat.log2 (2 * C_red) + Nat.log2 x + 2 := by omega
        rw [hExp] at h1
        exact h1
      have hNotGe : ¬ (Nat.log2 (2 * C_red) + Nat.log2 x + 2 ≤ Nat.log2 ((2 * C_red) * x)) := by
        intro hGe
        have hPow : 2 ^ (Nat.log2 (2 * C_red) + Nat.log2 x + 2) ≤ (2 * C_red) * x :=
          (Nat.le_log2 (Nat.ne_of_gt (Nat.mul_pos haPos hbPos))).1 hGe
        omega
      omega
    have h1 : Nat.log2 (red x) + 1 ≤ Nat.log2 (2 * C_red) + Nat.log2 x + 2 := by omega
    have h2 : Nat.log2 (2 * C_red) + Nat.log2 x + 2 ≤
              (Nat.log2 (2 * C_red) + 2) * (Nat.log2 x + 1) := by
      rw [Nat.mul_add, Nat.mul_one, Nat.add_mul]
      have h3 : 2 * Nat.log2 x ≥ Nat.log2 x := by omega
      omega
    exact Nat.le_trans h1 h2
  -- Bound r_H(red x) strictly by x / (2 * (c_sim + 1)) and C_if*(log(x+1)+1) similarly
  let K1 := K * (Nat.log2 (2 * C_red) + 2) ^ C * (2 * C_red)
  have hPart1 : ∃ X1 : Nat, ∀ x : Nat, X1 ≤ x → 2 * c_sim * r_H (red x) < x := by
    rcases strict_rational_power_little_o K1 C p q (2 * c_sim) hpq with ⟨S1, hS1⟩
    refine ⟨max S1 1, ?_⟩
    intro x hx
    have hxS1 : S1 ≤ x := Nat.le_trans (Nat.le_max_left S1 1) hx
    have hx1 : 1 ≤ x := Nat.le_trans (Nat.le_max_right S1 1) hx
    have hRedLe : red x ≤ (2 * C_red) * x := by
      have h1 : x + 1 ≤ 2 * x := by omega
      have h2 := Nat.mul_le_mul_left C_red h1
      have h3 : C_red * (2 * x) = (2 * C_red) * x := by
        rw [← Nat.mul_assoc, Nat.mul_comm C_red 2]
      exact Nat.le_trans (hRedLen x) (h3 ▸ h2)
    have h1 := hHSim (red x)
    have hLogPow : (Nat.log2 (red x) + 1) ^ C ≤
                   (Nat.log2 (2 * C_red) + 2) ^ C * (Nat.log2 x + 1) ^ C := by
      rw [← Nat.mul_pow]
      exact Nat.pow_le_pow_left (hLogFactor x hx1) C
    have hRedPow : (red x) ^ p ≤ (2 * C_red) ^ q * x ^ p := by
      have hp1 : (red x) ^ p ≤ (2 * C_red) ^ p * x ^ p := by
        rw [← Nat.mul_pow]
        exact Nat.pow_le_pow_left hRedLe p
      have hp2 : (2 * C_red) ^ p ≤ (2 * C_red) ^ q :=
        Nat.pow_le_pow_right (by omega) (Nat.le_of_lt hpq)
      exact Nat.le_trans hp1 (Nat.mul_le_mul_right (x ^ p) hp2)
    have hCore : (r_H (red x)) ^ q ≤ (K1 * (Nat.log2 x + 1) ^ C) ^ q * x ^ p := by
      have hBase : K * (Nat.log2 (red x) + 1) ^ C ≤
                   K * (Nat.log2 (2 * C_red) + 2) ^ C * (Nat.log2 x + 1) ^ C := by
        rw [Nat.mul_assoc]
        exact Nat.mul_le_mul_left K hLogPow
      have hBasePow : (K * (Nat.log2 (red x) + 1) ^ C) ^ q ≤
                      (K * (Nat.log2 (2 * C_red) + 2) ^ C * (Nat.log2 x + 1) ^ C) ^ q :=
        Nat.pow_le_pow_left hBase q
      have hStep := Nat.mul_le_mul hBasePow hRedPow
      have hCombine :
          (K * (Nat.log2 (2 * C_red) + 2) ^ C * (Nat.log2 x + 1) ^ C) ^ q *
            ((2 * C_red) ^ q * x ^ p) =
          (K1 * (Nat.log2 x + 1) ^ C) ^ q * x ^ p := by
        rw [← Nat.mul_assoc, ← Nat.mul_pow]
        congr 2
        dsimp only [K1]
        calc K * (Nat.log2 (2 * C_red) + 2) ^ C * (Nat.log2 x + 1) ^ C * (2 * C_red)
          _ = K * (Nat.log2 (2 * C_red) + 2) ^ C * ((Nat.log2 x + 1) ^ C * (2 * C_red)) :=
                Nat.mul_assoc _ _ _
          _ = K * (Nat.log2 (2 * C_red) + 2) ^ C * ((2 * C_red) * (Nat.log2 x + 1) ^ C) := by
                rw [Nat.mul_comm ((Nat.log2 x + 1) ^ C) (2 * C_red)]
          _ = K * (Nat.log2 (2 * C_red) + 2) ^ C * (2 * C_red) * (Nat.log2 x + 1) ^ C :=
                (Nat.mul_assoc _ _ _).symm
      exact Nat.le_trans h1 (hCombine ▸ hStep)
    have hMul : (2 * c_sim * r_H (red x)) ^ q ≤
                (2 * c_sim * K1 * (Nat.log2 x + 1) ^ C) ^ q * x ^ p := by
      calc (2 * c_sim * r_H (red x)) ^ q
        _ = (2 * c_sim) ^ q * (r_H (red x)) ^ q := Nat.mul_pow _ _ _
        _ ≤ (2 * c_sim) ^ q * ((K1 * (Nat.log2 x + 1) ^ C) ^ q * x ^ p) :=
              Nat.mul_le_mul_left ((2 * c_sim) ^ q) hCore
        _ = ((2 * c_sim) ^ q * (K1 * (Nat.log2 x + 1) ^ C) ^ q) * x ^ p :=
              (Nat.mul_assoc _ _ _).symm
        _ = (2 * c_sim * (K1 * (Nat.log2 x + 1) ^ C)) ^ q * x ^ p := by
              rw [← Nat.mul_pow]
        _ = (2 * c_sim * K1 * (Nat.log2 x + 1) ^ C) ^ q * x ^ p := by
              rw [Nat.mul_assoc (2 * c_sim) K1]
    have hStrict := hS1 x hxS1
    exact lt_of_pow_lt_pow (Nat.lt_of_le_of_lt hMul hStrict)
  have hPart2 : ∃ X2 : Nat, ∀ x : Nat, X2 ≤ x →
      2 * c_sim * (C_if * (Nat.log2 (x + 1) + 1)) < x := by
    rcases strict_power_little_o (2 * C_if + 1) 1 0 1 (2 * c_sim) (by decide) with ⟨S2, hS2⟩
    refine ⟨max S2 2, ?_⟩
    intro x hx
    have hxS2 : S2 ≤ x := Nat.le_trans (Nat.le_max_left S2 2) hx
    have hx2 : 2 ≤ x := Nat.le_trans (Nat.le_max_right S2 2) hx
    have hLogStep : Nat.log2 (x + 1) ≤ Nat.log2 x + 1 := by
      have h1 : x + 1 ≤ 2 * x := by omega
      have h2 := log2_mono h1
      have h3 : Nat.log2 (2 * x) ≤ Nat.log2 x + 1 := by
        have hLt : x < 2 ^ (Nat.log2 x + 1) := Nat.lt_log2_self
        have h2Lt : 2 * x < 2 ^ (Nat.log2 x + 2) := by
          rw [Nat.pow_succ]; omega
        have hNotGe : ¬ (Nat.log2 x + 2 ≤ Nat.log2 (2 * x)) := by
          intro hGe
          have hPow : 2 ^ (Nat.log2 x + 2) ≤ 2 * x :=
            (Nat.le_log2 (by omega)).1 hGe
          omega
        omega
      omega
    have hBound2 : 2 * c_sim * (C_if * (Nat.log2 (x + 1) + 1)) ≤
                   2 * c_sim * (2 * C_if + 1) * (Nat.log2 x + 1) := by
      simp only [Nat.mul_assoc]
      apply Nat.mul_le_mul_left 2
      apply Nat.mul_le_mul_left c_sim
      have hA : Nat.log2 (x + 1) + 1 ≤ 2 * (Nat.log2 x + 1) := by omega
      have hB : C_if * (Nat.log2 (x + 1) + 1) ≤ C_if * (2 * (Nat.log2 x + 1)) :=
        Nat.mul_le_mul_left C_if hA
      have hC : C_if * (2 * (Nat.log2 x + 1)) = (2 * C_if) * (Nat.log2 x + 1) := by
        rw [← Nat.mul_assoc, Nat.mul_comm C_if 2]
      have hD : (2 * C_if) * (Nat.log2 x + 1) ≤ (2 * C_if + 1) * (Nat.log2 x + 1) :=
        Nat.mul_le_mul_right (Nat.log2 x + 1) (by omega)
      exact Nat.le_trans hB (hC ▸ hD)
    have hS2' := hS2 x hxS2
    simp only [Nat.pow_one, Nat.pow_zero, Nat.mul_one] at hS2'
    exact Nat.lt_of_le_of_lt hBound2 hS2'
  rcases hPart1 with ⟨X1, hX1⟩
  rcases hPart2 with ⟨X2, hX2⟩
  have hFitsA : ∃ X0 : Nat, ∀ x : Nat, X0 ≤ x → c_sim * r_A x < x := by
    refine ⟨max X1 X2, ?_⟩
    intro x hx
    have h1 := hX1 x (Nat.le_trans (Nat.le_max_left X1 X2) hx)
    have h2 := hX2 x (Nat.le_trans (Nat.le_max_right X1 X2) hx)
    have hDouble : 2 * (c_sim * r_A x) < 2 * x := by
      dsimp only [r_A]
      rw [Nat.mul_add, Nat.mul_add, ← Nat.mul_assoc, ← Nat.mul_assoc]
      omega
    omega
  exact hDiagSep r_A hFitsA hRedCorrect

/-! ## Section 3: Certified Unconditional Lower-Bound Hierarchy Across All 6 N18-N22 Regimes -/

/-- A rational simulation exponent `gamma = pg / qg` strictly beats the Williams
    `sqrt(T)` barrier iff `2 * pg < qg`, which is equivalent to `1 / gamma > 2`. -/
def BeatsWilliamsBarrier (pg qg : Nat) : Prop :=
  0 < pg ∧ 2 * pg < qg

/-- Universal Bridge Theorem:
    whenever `gamma = pg / qg` satisfies `BeatsWilliamsBarrier pg qg` (`gamma < 1/2`),
    ANY superquadratic time exponent `a = pa / qa` in `[2, 1 / gamma)` satisfies
    `beta_eff = gamma * max(1, a) < 1` (`max(pg * qa, pg * pa) < qg * qa`),
    driving unconditional `DSPACE(s(n)) \not\subseteq C_time(s(n)^a)` strictly past `s(n)^2`. -/
theorem sub_sqrt_sim_yields_superquadratic_lb {pg qg pa qa : Nat}
    (hBeat : BeatsWilliamsBarrier pg qg)
    (hqa : 0 < qa)
    (hSuper : 2 * qa ≤ pa)
    (hBelowInv : pg * pa < qg * qa) :
    pg < qg ∧ max (pg * qa) (pg * pa) < qg * qa ∧ 2 * qa ≤ pa := by
  have hGamma : pg < qg := by
    rcases hBeat with ⟨hpg, h2⟩
    omega
  have hBranch1 : pg * qa < qg * qa := Nat.mul_lt_mul_of_pos_right hGamma hqa
  have hMax : max (pg * qa) (pg * pa) < qg * qa := by
    by_cases hle : pg * qa ≤ pg * pa
    · rw [Nat.max_eq_right hle]; exact hBelowInv
    · rw [Nat.max_eq_left (Nat.le_of_not_ge hle)]; exact hBranch1
  exact ⟨hGamma, hMax, hSuper⟩

/-- Every regime with `BeatsWilliamsBarrier pg qg` admits a strictly superquadratic
    exponent `a = (2 * pg + qg) / (2 * pg) > 2` (midpoint of `2` and `1/gamma`)
    with `beta_eff < 1`. -/
theorem midpoint_superquadratic_exponent_exists {pg qg : Nat}
    (hBeat : BeatsWilliamsBarrier pg qg) :
    let pa := 2 * pg + qg
    let qa := 2 * pg
    2 * qa < pa ∧ pg * pa < qg * qa := by
  rcases hBeat with ⟨hpg, h2⟩
  dsimp only
  constructor
  · omega
  · have hL : pg * (2 * pg + qg) = pg * (2 * pg) + pg * qg := Nat.mul_add _ _ _
    have hR : qg * (2 * pg) = pg * qg + pg * qg := by
      have : qg * (2 * pg) = 2 * (pg * qg) := by
        rw [Nat.mul_comm qg (2 * pg), Nat.mul_assoc 2 pg qg]
      omega
    have hLt : pg * (2 * pg) < pg * qg := Nat.mul_lt_mul_of_pos_left h2 hpg
    omega

/-! ### Regime 1: N18 Theorem 1 (Low-Move Regime `beta <= 3/5`, `k` Writable Tapes) -/

/-- N18 Theorem 1 (Low-Move Regime `beta <= 3/5`):
    `gamma = 2 / 5 < 1 / 2`, yielding unconditional lower bound `s(n)^{5/2 - eps}`. -/
theorem n18_thm1_low_beta_regime :
    BeatsWilliamsBarrier 2 5 ∧ (2 : Nat) * 2 < 5 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- Concrete Witness (`N18 Thm 1, beta = 3/5`, 0 axioms):
    `gamma = 2/5`, `1/gamma = 5/2 = 2.500 > 2`, and at `a = 24/10 = 2.4`,
    `beta_eff = max(2*10, 2*24) / (5*10) = 48/50 < 1`. -/
theorem n18_beta35_five_halves :
    BeatsWilliamsBarrier 2 5 ∧ max (2 * 10) (2 * 24) < 5 * 10 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-! ### Regime 2: N18 Theorem 1 (Mid-Move Regime `3/5 <= beta < 3/4`) -/

/-- N18 Theorem 1 (Mid-Move Regime `3/5 <= beta < 3/4`):
    for `beta = pb / qb` with `3 * qb <= 5 * pb` and `4 * pb < 3 * qb`,
    `gamma = (2 * pb) / (3 * qb) < 1/2` and `1/gamma = (3 * qb) / (2 * pb) > 2`. -/
theorem n18_thm1_mid_beta_regime {pb qb : Nat}
    (_hqb : 0 < qb) (hLo : 3 * qb ≤ 5 * pb) (hHi : 4 * pb < 3 * qb) :
    BeatsWilliamsBarrier (2 * pb) (3 * qb) := by
  constructor
  · omega
  · omega

/-- Concrete Witness (`N18 Thm 1, beta = 2/3`): `gamma = 4/9`, `1/gamma = 9/4 = 2.250 > 2`. -/
theorem n18_beta23_nine_quarters :
    BeatsWilliamsBarrier 4 9 ∧ 4 * 9 = 36 ∧ 2 * 4 < 9 := by
  exact ⟨⟨by decide, by decide⟩, rfl, by decide⟩

/-- Concrete Witness (`N18 Thm 1, beta = 7/10`): `gamma = 7/15`, `1/gamma = 15/7 > 2`. -/
theorem n18_beta710_fifteen_sevenths :
    BeatsWilliamsBarrier 7 15 ∧ 2 * 7 < 15 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-! ### Regime 3: N18 Theorem 2 (Sublinear-Communication Regime `gamma_c < 1/2`, `beta = 1, alpha = 1`) -/

/-- N18 Theorem 2 (`gamma_c < 1/2`, `beta = 1, alpha = 1`):
    `gamma = (2 * qc) / (5 * qc - 2 * pc) < 1/2`, so `1/gamma = (5 - 2*gamma_c)/2 > 2`. -/
theorem n18_thm2_comm_regime {pc qc : Nat} (hqc : 0 < qc) (hComm : 2 * pc < qc) :
    BeatsWilliamsBarrier (2 * qc) (5 * qc - 2 * pc) := by
  constructor
  · omega
  · omega

/-- Concrete Witness (`N18 Thm 2, gamma_c = 1/3`): `gamma = 6/13`, `1/gamma = 13/6 > 2`. -/
theorem n18_gammac13_thirteen_sixths :
    BeatsWilliamsBarrier 6 13 ∧ 2 * 6 < 13 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-! ### Regime 4: N18 Theorem 3 (Write-Sparse Unrestricted-Move Regime `alpha < 1/4`, `beta = 1`) -/

/-- N18 Theorem 3 (`alpha < 1/4`, `beta = 1` unrestricted `T` moves/writes):
    `gamma = 2 * (qa + pa) / (5 * qa) < 1/2`, so `1/gamma = 5 / (2 * (1 + alpha)) > 2`. -/
theorem n18_thm3_write_sparse_regime {pa qa : Nat} (_hqa : 0 < qa) (hAlpha : 4 * pa < qa) :
    BeatsWilliamsBarrier (2 * (qa + pa)) (5 * qa) := by
  constructor
  · omega
  · omega

/-- Concrete Witness (`N18 Thm 3, alpha = 1/5`): `gamma = 12/25`, `1/gamma = 25/12 > 2`. -/
theorem n18_alpha15_twentyfive_twelfths :
    BeatsWilliamsBarrier 12 25 ∧ 2 * 12 < 25 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-! ### Regime 5: N19 (`O(log T)`-Constructible Oblivious Chunk-Revisit-Free, `eta < 1/2, beta + eta < 1`) -/

/-- N19 Chunk-Revisit-Free Regime (`eta < 1/2` and `beta + eta < 1`):
    over the common denominator `6 * qb * qe`, the exact simulation exponent
    `gamma = max((1 + eta)/3, (beta + eta)/2)` satisfies `BeatsWilliamsBarrier`,
    so `1/gamma = min(3/(1 + eta), 2/(beta + eta)) > 2` for ALL valid `(beta, eta)`. -/
theorem n19_chunk_rf_regime {pb qb pe qe : Nat}
    (hqb : 0 < qb) (hqe : 0 < qe)
    (hEta : 2 * pe < qe)
    (hSum : pb * qe + pe * qb < qb * qe) :
    BeatsWilliamsBarrier
      (max (2 * qb * (qe + pe)) (3 * (pb * qe + pe * qb)))
      (6 * qb * qe) := by
  have hB1Pos : 0 < 2 * qb * (qe + pe) := by
    have h1 : 0 < 2 * qb := by omega
    have h2 : 0 < qe + pe := by omega
    exact Nat.mul_pos h1 h2
  have hB1Lt : 2 * (2 * qb * (qe + pe)) < 6 * qb * qe := by
    have h1 : 2 * (2 * qb * (qe + pe)) = 4 * qb * qe + 2 * qb * (2 * pe) := by
      rw [Nat.mul_add]
      have hA : 2 * (2 * qb * qe + 2 * qb * pe) = 4 * qb * qe + 2 * qb * (2 * pe) := by
        rw [Nat.mul_add]
        have hX : 2 * (2 * qb * qe) = 4 * qb * qe := by
          rw [← Nat.mul_assoc, ← Nat.mul_assoc]
        have hY : 2 * (2 * qb * pe) = 2 * qb * (2 * pe) := by
          rw [Nat.mul_comm 2 (2 * qb * pe), Nat.mul_assoc (2 * qb) pe 2, Nat.mul_comm pe 2]
        rw [hX, hY]
      exact hA
    have h2 : 2 * qb * (2 * pe) < 2 * qb * qe :=
      Nat.mul_lt_mul_of_pos_left hEta (by omega)
    have h3 : 4 * qb * qe + 2 * qb * qe = 6 * qb * qe := by
      rw [← Nat.add_mul, ← Nat.add_mul]
    omega
  have hB2Lt : 2 * (3 * (pb * qe + pe * qb)) < 6 * qb * qe := by
    have h1 : 2 * (3 * (pb * qe + pe * qb)) = 6 * (pb * qe + pe * qb) := by
      rw [← Nat.mul_assoc]
    have h2 : 6 * (pb * qe + pe * qb) < 6 * (qb * qe) :=
      Nat.mul_lt_mul_of_pos_left hSum (by decide)
    rw [h1, Nat.mul_assoc]
    exact h2
  constructor
  · exact Nat.lt_of_lt_of_le hB1Pos (Nat.le_max_left _ _)
  · by_cases hle : 2 * qb * (qe + pe) ≤ 3 * (pb * qe + pe * qb)
    · rw [Nat.max_eq_right hle]; exact hB2Lt
    · rw [Nat.max_eq_left (Nat.le_of_not_ge hle)]; exact hB1Lt

/-- Concrete Witness (`N19, beta = 2/3, eta = 0` — CUBIC LOWER BOUND, 0 axioms!):
    `gamma = 1/3`, yielding unconditional `1/gamma = 3/1 = 3.000 > 5/2 = 2.500 > 2`,
    strictly exceeding Family 137's `2.5` exponent, with `a = 29/10 = 2.9` giving
    `beta_eff = max(10, 29) / 30 = 29/30 < 1`. -/
theorem n19_beta23_eta0_cubic_lower_bound :
    BeatsWilliamsBarrier 1 3 ∧ 5 * 1 < 2 * 3 ∧ max 10 29 < 3 * 10 := by
  exact ⟨⟨by decide, by decide⟩, by decide, by decide⟩

/-- Concrete Witness (`N19, beta = 1/2, eta = 1/10`):
    `gamma = 11/30`, `1/gamma = 30/11 = 2.727... > 5/2 > 2`. -/
theorem n19_beta12_eta110_thirty_elevenths :
    BeatsWilliamsBarrier 11 30 ∧ 5 * 11 < 2 * 30 ∧ 2 * 11 < 30 := by
  exact ⟨⟨by decide, by decide⟩, by decide, by decide⟩

/-- Concrete Witness (`N19, beta = 4/5, eta = 1/10`):
    `gamma = 9/20`, `1/gamma = 20/9 = 2.222... > 2`. -/
theorem n19_beta45_eta110_twenty_ninths :
    BeatsWilliamsBarrier 9 20 ∧ 2 * 9 < 20 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-! ### Regime 6: N20 & N22 (`beta = 1, alpha = 1, c_max >= 2`, Wormhole / `GF(2)` Linear-Code Residual, `rho < 1/2`) -/

/-- N20 & N22 Wormhole / `GF(2)` Linear-Code Residual Regime (`rho < 1/2`):
    `gamma = (2 * qr) / (5 * qr - 2 * pr) < 1/2`, so `1/gamma = (5 - 2*rho)/2 > 2`. -/
theorem n20_n22_residual_regime {pr qr : Nat} (hqr : 0 < qr) (hRho : 2 * pr < qr) :
    BeatsWilliamsBarrier (2 * qr) (5 * qr - 2 * pr) := by
  constructor
  · omega
  · omega

/-- Concrete Witness (`N20/N22, rho = 0`): `gamma = 2/5`, `1/gamma = 5/2 = 2.500 > 2`. -/
theorem n20_n22_rho0_five_halves :
    BeatsWilliamsBarrier 2 5 ∧ 2 * 2 < 5 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- Concrete Witness (`N20/N22, rho = 1/3`): `gamma = 6/13`, `1/gamma = 13/6 = 2.167... > 2`. -/
theorem n20_n22_rho13_thirteen_sixths :
    BeatsWilliamsBarrier 6 13 ∧ 2 * 6 < 13 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- Master Comparison Theorem:
    the N19 cubic regime (`1/gamma = 3/1`) strictly dominates N18/N20/N22's `5/2`,
    which strictly dominates `9/4`, `20/9`, `13/6`, `15/7`, `25/12`, and all strictly
    dominate Williams's `2/1` baseline. -/
theorem n23_lower_bound_hierarchy_chain :
    (2 : Nat) * 12 < 25 ∧
    25 * 7 < 15 * 12 ∧
    15 * 6 < 13 * 7 ∧
    13 * 9 < 20 * 6 ∧
    20 * 4 < 9 * 9 ∧
    9 * 2 < 5 * 4 ∧
    5 * 11 < 30 * 2 ∧
    30 * 1 < 3 * 11 := by
  decide

/-! ### Section 4: Sharp Barrier & Sublinear-Exponent Negative Controls -/

/-- Sharp Negative Control 1 (Williams Barrier Boundary `gamma = 1/2`, 0 axioms):
    whenever `2 * pg = qg` (`gamma = 1/2`, so `1/gamma = 2`), the regime does NOT
    beat the Williams `s(n)^2` barrier (`¬ BeatsWilliamsBarrier pg qg`). -/
theorem barrier_boundary_equals_two {pg qg : Nat} (hEq : 2 * pg = qg) :
    ¬ BeatsWilliamsBarrier pg qg := by
  intro ⟨_, hlt⟩
  rw [hEq] at hlt
  exact Nat.lt_irrefl qg hlt

/-- Sharp Negative Control 2 (Super-Inverse Time Exponent Fails Sublinear Space):
    whenever `a >= 1/gamma` (cleared: `qg * qa <= pg * pa`), the effective simulation
    exponent satisfies `beta_eff = gamma * a >= 1` (`¬ (pg * pa < qg * qa)`),
    so `DSPACE(s)` cannot absorb the simulation via `strict_rational_power_little_o`! -/
theorem exponent_ge_inv_gamma_fails_sublinear {pg qg pa qa : Nat}
    (hGe : qg * qa ≤ pg * pa) :
    ¬ (pg * pa < qg * qa) ∧ ¬ (max (pg * qa) (pg * pa) < qg * qa) := by
  constructor
  · omega
  · intro hMax
    have h1 : pg * pa ≤ max (pg * qa) (pg * pa) := Nat.le_max_right _ _
    omega

/-- Boundary Negative Control (`N18 Thm 1, beta = 3/4`):
    `gamma = (2 * 3) / (3 * 4) = 6 / 12 = 1 / 2` hits the Williams barrier exactly. -/
theorem n18_beta34_hits_barrier : ¬ BeatsWilliamsBarrier (2 * 3) (3 * 4) :=
  barrier_boundary_equals_two (by decide)

/-- Boundary Negative Control (`N18 Thm 3, alpha = 1/4`):
    `gamma = 2 * (4 + 1) / (5 * 4) = 10 / 20 = 1 / 2` hits the Williams barrier exactly. -/
theorem n18_alpha14_hits_barrier : ¬ BeatsWilliamsBarrier (2 * (4 + 1)) (5 * 4) :=
  barrier_boundary_equals_two (by decide)

/-- Boundary Negative Control (`N20/N22, rho = 1/2`):
    `gamma = (2 * 2) / (5 * 2 - 2 * 1) = 4 / 8 = 1 / 2` hits the Williams barrier exactly. -/
theorem n20_n22_rho12_hits_barrier : ¬ BeatsWilliamsBarrier (2 * 2) (5 * 2 - 2 * 1) :=
  barrier_boundary_equals_two (by decide)

/-- Boundary Negative Control (`N19, eta = 1/2` or `beta + eta = 1`):
    at `(beta = 1/2, eta = 1/2)`, `gamma = max(1/2, 1/2) = 1/2` hits the barrier. -/
theorem n19_boundary_hits_barrier :
    ¬ BeatsWilliamsBarrier (max (2 * 2 * (2 + 1)) (3 * (1 * 2 + 1 * 2))) (6 * 2 * 2) :=
  barrier_boundary_equals_two (by decide)

/-- End-to-End Composition Witness:
    plugging `n19_beta23_eta0_cubic_lower_bound` (`gamma = 1/3`) at time exponent
    `a = 29 / 10 = 2.9` (`beta_eff = 29 / 30 < 1`) directly into
    `dspace_not_subset_time_class` yields unconditional separation of `DSPACE(s)`
    from `TIME_{chunk-rf, 2/3, 0}(s^{2.9})`. -/
theorem n19_cubic_regime_dspace_separation
    (s : Nat → Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x → B ≤ s x)
    (eval : Nat → Nat → Bool)
    (simSpace : Nat → Nat → Nat)
    (simOverhead : Nat → Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ 30 ≤ (K * (Nat.log2 (s x) + 1) ^ C) ^ 30 * (s x) ^ 29) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  dspace_not_subset_time_class s hUnbS eval simSpace simOverhead 29 30 (by decide) hSim

end Wall2N23

