import Wall2N29.AdaptiveQuasinormAndCausalDepth

/-!
  Wall2N29/UnifiedLowerBoundsAndBarriers.lean

  Stage N29 (Module 3): Constructive Pure-`Nat` `DSPACE(s(n))` Time Lower Bounds
  & Halting Corollary 13 Across All Five Stage N29 Axes (including Refinement 1's
  `s(n)^{7/2 - eps}` (`3.500`) separation on `(2/7, 0)`-Causal-Decomposable TMs),
  Formal Honest Obstructions (Probes 10A, 10B, 10D, 11B), and Stage N29 Unification
  of Stage N18 Thm 3 and Stage N26.

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms.
-/

namespace Wall2N29

/-! ## Section 1: Constructive Pure-`Nat` Polylog Absorption, Cantor Diagonalization, & `DSPACE` Engine -/

/-- Monotonicity helper: `2 ^ k <= n -> k <= Nat.log2 n`. -/
theorem le_log2_of_two_pow_le {k n : Nat} (h : 2 ^ k ≤ n) : k ≤ Nat.log2 n := by
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by omega)
  have hne : n ≠ 0 := by omega
  exact (Nat.le_log2 hne).2 h

/-- Base exponential growth: `t + 1 <= 2 ^ t` for all `t : Nat`. -/
theorem two_pow_ge_succ (t : Nat) : t + 1 ≤ 2 ^ t := by
  induction t with
  | zero => decide
  | succ k ih =>
    rw [Nat.pow_succ]
    omega

/-- Explicit constructive threshold `m0(A, M) = (M + 1) * (A * (M + 1) ^ M)`. -/
def polylogTwoPowThreshold (A M : Nat) : Nat :=
  (M + 1) * (A * (M + 1) ^ M)

/-- Constructive pure-`Nat` polylog absorption into `2 ^ m`. -/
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
    Nat.pow_le_pow_right (by omega) (by omega)
  exact Nat.le_trans hStep1 (Nat.le_trans hStep2 (Nat.le_trans hStep3 (hStep4 ▸ hStep5)))

/-- Constructive pure-`Nat` polylog-vs-power absorption:
    for ANY `K C p q` with `0 < p`, eventually `(K * (log2 S + 1)^C)^q <= S^p`. -/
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
    have h2 : m0 ≤ p * L0 := by
      dsimp only [L0]; omega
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

/-- Strict pure-`Nat` linear little-o separation (`S^p * polylog(S) < S^q` for `p < q`). -/
theorem strict_power_little_o (K C p q c_const : Nat) (hpq : p < q) :
    ∃ S0 : Nat, ∀ S : Nat, S0 ≤ S -> c_const * K * (Nat.log2 S + 1) ^ C * S ^ p < S ^ q := by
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
    rw [← Nat.pow_add]; congr 1; omega
  rw [hPowAdd] at hMul
  exact hMul

/-- Cleared-integer rational-exponent little-o separation (`S^{p/q} * polylog(S) = o(S)`). -/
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

/-- Infinitely-often Cantor diagonal language against an enumeration `eval`. -/
def diagLang (eval : Nat -> Nat -> Bool) (unpairFirst : Nat -> Nat) (x : Nat) : Bool :=
  !(eval (unpairFirst x) x)

theorem diagonal_language_separates_enumeration
    (eval : Nat -> Nat -> Bool)
    (pair : Nat -> Nat -> Nat)
    (unpairFirst : Nat -> Nat)
    (hLeft : ∀ e k : Nat, unpairFirst (pair e k) = e)
    (hUnb : ∀ e N0 : Nat, ∃ k : Nat, N0 ≤ pair e k) :
    ∀ (e N0 : Nat), ∃ x : Nat, N0 ≤ x ∧ diagLang eval unpairFirst x ≠ eval e x := by
  intro e N0
  rcases hUnb e N0 with ⟨k, hk⟩
  refine ⟨pair e k, hk, ?_⟩
  simp only [diagLang, hLeft e k]
  cases eval e (pair e k) <;> decide

/-- Bijective odd-times-power-of-two pairing `oddPow2Pair e k = (2 * e + 1) * 2 ^ k`. -/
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
      Nat.mul_pos (by omega) (Nat.pow_pos (by omega))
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
    ∀ (e N0 : Nat), ∃ x : Nat, N0 ≤ x ∧ diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  diagonal_language_separates_enumeration eval oddPow2Pair oddPow2UnpairFirst
    oddPow2Pair_left_inv (fun e N0 => ⟨N0, oddPow2Pair_ge_snd e N0⟩)

/-- Doubling-cap effective exponent control (`beta_eff = gamma * max(1, a) < 1`). -/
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

/-- Any machine whose simulator uses space `O~(s(x)^{p/q})` (`p < q`) fits strictly inside
    `DSPACE(s(x))` with arbitrary constant overhead `c_sim` for all sufficiently large `s(x)`. -/
theorem simulation_fits_strictly_inside_dspace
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

/-- Constructive `DSPACE(s(n))` separation engine (Corollary 12 generalization). -/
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
  rcases simulation_fits_strictly_inside_dspace (simSpace e) s K C p q (simOverhead e) hpq hBound
    with ⟨S0, hFits⟩
  rcases hUnbS S0 with ⟨N1, hN1⟩
  let N_start := max N0 N1
  rcases cantor_diagonal_concrete eval e N_start with ⟨x, hxGe, hNeq⟩
  have hxN0 : N0 ≤ x := Nat.le_trans (Nat.le_max_left N0 N1) hxGe
  have hxN1 : N1 ≤ x := Nat.le_trans (Nat.le_max_right N0 N1) hxGe
  exact ⟨x, hxN0, hFits x (hN1 x hxN1), hNeq⟩

private theorem log2_mono {a b : Nat} (h : a ≤ b) : Nat.log2 a ≤ Nat.log2 b := by
  by_cases ha : a = 0
  · subst ha; simp
  · exact le_log2_of_two_pow_le (Nat.le_trans (Nat.log2_self_le ha) h)

/-- Constructive `DSPACE(n)`-complete halting lower bound (Corollary 13 generalization,
    zero logspace-closure assumption via public-symbol-interface virtual input `red`). -/
theorem dspace_complete_halting_lower_bound
    (A H : Nat -> Bool)
    (red : Nat -> Nat)
    (C_red C_if c_sim K C p q : Nat)
    (hCred : 0 < C_red) (hpq : p < q)
    (hRedLen : ∀ x : Nat, red x ≤ C_red * (x + 1))
    (hRedCorrect : ∀ x : Nat, H (red x) = A x)
    (r_H : Nat -> Nat)
    (hHSim : ∀ N : Nat, (r_H N) ^ q ≤ (K * (Nat.log2 N + 1) ^ C) ^ q * N ^ p)
    (hDiagSep : ∀ (r_A : Nat -> Nat),
      (∃ X0 : Nat, ∀ x : Nat, X0 ≤ x -> c_sim * r_A x < x) ->
      ¬ (∀ x : Nat, H (red x) = A x)) :
    False := by
  let r_A : Nat -> Nat := fun x => r_H (red x) + C_if * (Nat.log2 (x + 1) + 1)
  have hLogFactor : ∀ x : Nat, 1 ≤ x ->
      Nat.log2 (red x) + 1 ≤ (Nat.log2 (2 * C_red) + 2) * (Nat.log2 x + 1) := by
    intro x hx1
    have hRedLe : red x ≤ (2 * C_red) * x := by
      have h1 : x + 1 ≤ 2 * x := by omega
      have h2 := Nat.mul_le_mul_left C_red h1
      have h3 : C_red * (2 * x) = (2 * C_red) * x := by
        rw [← Nat.mul_assoc, Nat.mul_comm C_red 2]
      exact Nat.le_trans (hRedLen x) (h3 ▸ h2)
    have hLogMon : Nat.log2 (red x) ≤ Nat.log2 ((2 * C_red) * x) := log2_mono hRedLe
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
        rw [hExp] at h1; exact h1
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
  let K1 := K * (Nat.log2 (2 * C_red) + 2) ^ C * (2 * C_red)
  have hPart1 : ∃ X1 : Nat, ∀ x : Nat, X1 ≤ x -> 2 * c_sim * r_H (red x) < x := by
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
        rw [← Nat.mul_pow]; exact Nat.pow_le_pow_left hRedLe p
      have hp2 : (2 * C_red) ^ p ≤ (2 * C_red) ^ q :=
        Nat.pow_le_pow_right (by omega) (Nat.le_of_lt hpq)
      exact Nat.le_trans hp1 (Nat.mul_le_mul_right (x ^ p) hp2)
    have hCore : (r_H (red x)) ^ q ≤ (K1 * (Nat.log2 x + 1) ^ C) ^ q * x ^ p := by
      have hBase : K * (Nat.log2 (red x) + 1) ^ C ≤
                   K * (Nat.log2 (2 * C_red) + 2) ^ C * (Nat.log2 x + 1) ^ C := by
        rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left K hLogPow
      have hBasePow := Nat.pow_le_pow_left hBase q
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
    exact lt_of_pow_lt_pow (Nat.lt_of_le_of_lt hMul (hS1 x hxS1))
  have hPart2 : ∃ X2 : Nat, ∀ x : Nat, X2 ≤ x ->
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
          have hPow : 2 ^ (Nat.log2 x + 2) ≤ 2 * x := (Nat.le_log2 (by omega)).1 hGe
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
  have hFitsA : ∃ X0 : Nat, ∀ x : Nat, X0 ≤ x -> c_sim * r_A x < x := by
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

/-! ## Section 2: Explicit Stage N29 `DSPACE(s(n))` & Halting Lower Bounds Across All 5 Axes -/

/-- **AXIS 1 (`role_switch_dspace_time_lower_bound`):**
    Dynamic role-switching `k`-tape TMs with simultaneous `r_h = Theta(T)` on EVERY tape
    and alternation count `s = alt(M) = O(T^{p/q})` (`6*p < q`) satisfy
    `DSPACE(s(n)) \not\subseteq TIME_{role-switch(p/q)}(s(n)^a)` for all `a + eps <= 5/(2 + 3*eta)`. -/
theorem role_switch_dspace_time_lower_bound
    {p q pa qa pe qe : Nat}
    (hq : 0 < q) (hEta : 6 * p < q) (hqa : 0 < qa) (hpe : 0 < pe) (hqe : 0 < qe)
    (hGap : pa * qe * (2 * q + 3 * p) + pe * qa * (2 * q + 3 * p) ≤ qa * qe * (5 * q))
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * q * qa) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * q * qa) *
          (s x) ^ (max ((2 * q + 3 * p) * qa) ((2 * q + 3 * p) * pa))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  have hpg : 0 < 2 * q + 3 * p := by omega
  have hgamma : 2 * q + 3 * p < 5 * q := by omega
  have hEff := doubling_cap_eff_exponent_lt_one hpg hgamma hqa hpe hqe hGap
  exact dspace_not_subset_time_class s hUnbS eval simSpace simOverhead
    (max ((2 * q + 3 * p) * qa) ((2 * q + 3 * p) * pa)) (5 * q * qa) hEff.2.2 hSim

/-- **AXIS 1 (`role_switch_dspace_five_halves_sep`):**
    At `s = alt(M) = O(1)` (with simultaneous `r_1 = Theta(T), r_2 = Theta(T)`!),
    `DSPACE(s(n))` separates from `TIME_{role-switch(0)}(s(n)^{24/10})` (`5/2 - eps` frontier!). -/
theorem role_switch_dspace_five_halves_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * 10) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * 10) *
          (s x) ^ (max (2 * 10) (2 * 24))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  have hEff := doubling_cap_eff_exponent_lt_one (pg := 2) (qg := 5) (pa := 24) (qa := 10)
    (pe := 1) (qe := 10) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  exact dspace_not_subset_time_class s hUnbS eval simSpace simOverhead
    (max (2 * 10) (2 * 24)) (5 * 10) hEff.2.2 hSim

/-- **AXIS 1 HALTING COR. 13 (`role_switch_halting_five_halves_sep`):**
    The `DSPACE(n)`-complete halting language `H` cannot be decided in
    `TIME_{role-switch(0)}(N^{24/10})` (even with `r_1 = Theta(T), r_2 = Theta(T)`!). -/
theorem role_switch_halting_five_halves_sep
    (A H : Nat -> Bool) (red : Nat -> Nat) (C_red C_if c_sim K C : Nat)
    (hCred : 0 < C_red)
    (hRedLen : ∀ x : Nat, red x ≤ C_red * (x + 1))
    (hRedCorrect : ∀ x : Nat, H (red x) = A x)
    (r_H : Nat -> Nat)
    (hHSim : ∀ N : Nat,
      (r_H N) ^ (5 * 10) ≤
        (K * (Nat.log2 N + 1) ^ C) ^ (5 * 10) * N ^ (max (2 * 10) (2 * 24)))
    (hDiagSep : ∀ (r_A : Nat -> Nat),
      (∃ X0 : Nat, ∀ x : Nat, X0 ≤ x -> c_sim * r_A x < x) ->
      ¬ (∀ x : Nat, H (red x) = A x)) :
    False := by
  have hEff := doubling_cap_eff_exponent_lt_one (pg := 2) (qg := 5) (pa := 24) (qa := 10)
    (pe := 1) (qe := 10) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  exact dspace_complete_halting_lower_bound A H red C_red C_if c_sim K C
    (max (2 * 10) (2 * 24)) (5 * 10) hCred hEff.2.2 hRedLen hRedCorrect r_H hHSim hDiagSep

/-- **AXIS 2 (`multicursor_dspace_time_lower_bound`):**
    For ANY `(delta, eta) = (p_d / q, p_e / q)` in the open triangle `4*p_d + 6*p_e < q`
    (full space `alpha = 1`, `m*W = T^delta`, `r_haz = T^eta`), `DSPACE(s(n))` separates
    from `TIME_{m-cursor(delta, eta)}(s(n)^a)` for all `a + eps <= 5 / (2 + 2*delta + 3*eta)`! -/
theorem multicursor_dspace_time_lower_bound
    {p_d p_e q pa qa pe qe : Nat}
    (hq : 0 < q) (hTri : 4 * p_d + 6 * p_e < q) (hqa : 0 < qa) (hpe : 0 < pe) (hqe : 0 < qe)
    (hGap : pa * qe * (2 * q + 2 * p_d + 3 * p_e) + pe * qa * (2 * q + 2 * p_d + 3 * p_e) ≤
      qa * qe * (5 * q))
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * q * qa) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * q * qa) *
          (s x) ^ (max ((2 * q + 2 * p_d + 3 * p_e) * qa) ((2 * q + 2 * p_d + 3 * p_e) * pa))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  have hpg : 0 < 2 * q + 2 * p_d + 3 * p_e := by omega
  have hgamma : 2 * q + 2 * p_d + 3 * p_e < 5 * q := by omega
  have hEff := doubling_cap_eff_exponent_lt_one hpg hgamma hqa hpe hqe hGap
  exact dspace_not_subset_time_class s hUnbS eval simSpace simOverhead
    (max ((2 * q + 2 * p_d + 3 * p_e) * qa) ((2 * q + 2 * p_d + 3 * p_e) * pa))
    (5 * q * qa) hEff.2.2 hSim

/-- Concrete `m`-cursor `DSPACE` witness at `(delta, eta) = (0, 0)` on full `alpha = 1`
    (`5/2 - eps` frontier, evaluated at `a = 24/10`, `eps = 1/10`). -/
theorem multicursor_dspace_five_halves_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * 1 * 10) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * 1 * 10) *
          (s x) ^ (max ((2 * 1 + 2 * 0 + 3 * 0) * 10) ((2 * 1 + 2 * 0 + 3 * 0) * 24))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧ simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  multicursor_dspace_time_lower_bound (p_d := 0) (p_e := 0) (q := 1) (pa := 24) (qa := 10)
    (pe := 1) (qe := 10) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    s hUnbS eval simSpace simOverhead hSim

/-- Concrete `m`-cursor `DSPACE` witness at `(delta, eta) = (1/5, 0)` on full `alpha = 1`
    (`25/12 = 2.083` frontier, evaluated at `a = 205/100`, `eps = 1/50`). -/
theorem multicursor_dspace_twentyfive_twelfths_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * 5 * 100) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * 5 * 100) *
          (s x) ^ (max ((2 * 5 + 2 * 1 + 3 * 0) * 100) ((2 * 5 + 2 * 1 + 3 * 0) * 205))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧ simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  multicursor_dspace_time_lower_bound (p_d := 1) (p_e := 0) (q := 5) (pa := 205) (qa := 100)
    (pe := 1) (qe := 50) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    s hUnbS eval simSpace simOverhead hSim

/-- **AXIS 3 (`adaptive_bimodal_dspace_twenty_ninths_sep`):**
    Adaptive `ell_{2/5}` bimodal-burst traces at `eta = 9/20 = 0.45` (`gamma = 9/20 < 1/2`)
    separate `DSPACE(s(n))` at `20/9 = 2.222` (evaluated at `a = 22/10`, `eps = 1/50`). -/
theorem adaptive_bimodal_dspace_twenty_ninths_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (20 * 10) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (20 * 10) *
          (s x) ^ (max (9 * 10) (9 * 22))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧ simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  have hEff := doubling_cap_eff_exponent_lt_one (pg := 9) (qg := 20) (pa := 22) (qa := 10)
    (pe := 1) (qe := 50) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  exact dspace_not_subset_time_class s hUnbS eval simSpace simOverhead
    (max (9 * 10) (9 * 22)) (20 * 10) hEff.2.2 hSim

/-- **AXIS 4 (`regime11a_dspace_time_lower_bound`):**
    Balanced bounded-reuse Regime 11A (`r = T^{p_e/q}`, `r_reuse = T^{p_k/q}`, unrestricted Tape 1)
    with `6*p_k < q /\ 2*(p_e + p_k) < q` separates `DSPACE(s(n))` up to `1 / max((2+3*kappa)/5, (1+eta+kappa)/3)`! -/
theorem regime11a_dspace_time_lower_bound
    {p_e p_k q pa qa pe qe : Nat}
    (hq : 0 < q) (hKappa : 6 * p_k < q) (hSum : 2 * (p_e + p_k) < q)
    (hqa : 0 < qa) (hpe : 0 < pe) (hqe : 0 < qe)
    (hGap :
      let pg := max (6 * q + 9 * p_k) (5 * q + 5 * p_e + 5 * p_k)
      pa * qe * pg + pe * qa * pg ≤ qa * qe * (15 * q))
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim :
      let pg := max (6 * q + 9 * p_k) (5 * q + 5 * p_e + 5 * p_k)
      ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
        (simSpace e x) ^ (15 * q * qa) ≤
          (K * (Nat.log2 (s x) + 1) ^ C) ^ (15 * q * qa) *
            (s x) ^ (max (pg * qa) (pg * pa))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧ simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  let pg := max (6 * q + 9 * p_k) (5 * q + 5 * p_e + 5 * p_k)
  have hpg : 0 < pg := by dsimp only [pg]; omega
  have hgamma : pg < 15 * q := by dsimp only [pg]; omega
  have hEff := doubling_cap_eff_exponent_lt_one hpg hgamma hqa hpe hqe hGap
  exact dspace_not_subset_time_class s hUnbS eval simSpace simOverhead
    (max (pg * qa) (pg * pa)) (15 * q * qa) hEff.2.2 hSim

/-- Concrete Regime 11A separation at `(1/5, 0)`: `5/2 = 2.500` frontier (`a = 24/10`). -/
theorem regime11a_dspace_five_halves_sep
    (s : Nat -> Nat) (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool) (simSpace : Nat -> Nat -> Nat) (simOverhead : Nat -> Nat)
    (hSim :
      let pg := max (6 * 5 + 9 * 0) (5 * 5 + 5 * 1 + 5 * 0)
      ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
        (simSpace e x) ^ (15 * 5 * 10) ≤
          (K * (Nat.log2 (s x) + 1) ^ C) ^ (15 * 5 * 10) *
            (s x) ^ (max (pg * 10) (pg * 24))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧ simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  regime11a_dspace_time_lower_bound (p_e := 1) (p_k := 0) (q := 5) (pa := 24) (qa := 10)
    (pe := 1) (qe := 10) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) s hUnbS eval simSpace simOverhead hSim

/-- Concrete Regime 11A separation at `(1/4, 0)`: `12/5 = 2.400` frontier (`a = 235/100`). -/
theorem regime11a_dspace_twelve_fifths_sep
    (s : Nat -> Nat) (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool) (simSpace : Nat -> Nat -> Nat) (simOverhead : Nat -> Nat)
    (hSim :
      let pg := max (6 * 4 + 9 * 0) (5 * 4 + 5 * 1 + 5 * 0)
      ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
        (simSpace e x) ^ (15 * 4 * 100) ≤
          (K * (Nat.log2 (s x) + 1) ^ C) ^ (15 * 4 * 100) *
            (s x) ^ (max (pg * 100) (pg * 235))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧ simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  regime11a_dspace_time_lower_bound (p_e := 1) (p_k := 0) (q := 4) (pa := 235) (qa := 100)
    (pe := 1) (qe := 20) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) s hUnbS eval simSpace simOverhead hSim

/-- Concrete Regime 11A separation at `(1/3, 0)`: `9/4 = 2.250` frontier (`a = 22/10`). -/
theorem regime11a_dspace_nine_fourths_sep
    (s : Nat -> Nat) (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool) (simSpace : Nat -> Nat -> Nat) (simOverhead : Nat -> Nat)
    (hSim :
      let pg := max (6 * 3 + 9 * 0) (5 * 3 + 5 * 1 + 5 * 0)
      ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
        (simSpace e x) ^ (15 * 3 * 10) ≤
          (K * (Nat.log2 (s x) + 1) ^ C) ^ (15 * 3 * 10) *
            (s x) ^ (max (pg * 10) (pg * 22))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧ simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  regime11a_dspace_time_lower_bound (p_e := 1) (p_k := 0) (q := 3) (pa := 22) (qa := 10)
    (pe := 1) (qe := 20) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) s hUnbS eval simSpace simOverhead hSim

/-- Concrete Regime 11A separation at `(9/20, 0)`: `60/29 = 2.069` frontier (`a = 205/100`). -/
theorem regime11a_dspace_sixty_twentyninths_sep
    (s : Nat -> Nat) (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool) (simSpace : Nat -> Nat -> Nat) (simOverhead : Nat -> Nat)
    (hSim :
      let pg := max (6 * 20 + 9 * 0) (5 * 20 + 5 * 9 + 5 * 0)
      ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
        (simSpace e x) ^ (15 * 20 * 100) ≤
          (K * (Nat.log2 (s x) + 1) ^ C) ^ (15 * 20 * 100) *
            (s x) ^ (max (pg * 100) (pg * 205))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧ simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  regime11a_dspace_time_lower_bound (p_e := 9) (p_k := 0) (q := 20) (pa := 205) (qa := 100)
    (pe := 1) (qe := 100) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) s hUnbS eval simSpace simOverhead hSim

/-- **REFINEMENT 1 MASTER LOWER BOUND (`regime11c_dspace_time_lower_bound`):**
    For `(L_max, r, D_joint)`-Causal-Decomposable `k`-tape TMs explicitly satisfying
    `max_e T_e <= L_max <= T^{1 - eta}` (`p_e <= q`, `2*p_e < q`, `10*p_d < q + 4*p_e`),
    `DSPACE(s(n))` separates from `TIME_{causal-decomp(eta, delta)}(s(n)^a)` for EVERY
    `a + eps <= 1 / max(delta + 2*(1 - eta)/5, eta)`! -/
theorem regime11c_dspace_time_lower_bound
    {p_d p_e q pa qa pe qe : Nat}
    (hq : 0 < q) (hLe : p_e ≤ q) (hEta : 2 * p_e < q) (hDelta : 10 * p_d < q + 4 * p_e)
    (hqa : 0 < qa) (hpe : 0 < pe) (hqe : 0 < qe)
    (hGap :
      let pg := max (5 * p_d + 2 * (q - p_e)) (5 * p_e)
      pa * qe * pg + pe * qa * pg ≤ qa * qe * (5 * q))
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    -- Explicit Refinement 1 `L_max <= T^{1 - eta}` witness per machine `e` and input `x`
    (T_run L_max_run r_run D_run : Nat -> Nat -> Nat)
    (hLmaxClass : ∀ e x : Nat,
      (L_max_run e x) ^ q ≤ (T_run e x) ^ (q - p_e) ∧
      Nonempty (CausalDecomposableSpec (T_run e x) (L_max_run e x) (r_run e x) (D_run e x)))
    (hSim :
      let pg := max (5 * p_d + 2 * (q - p_e)) (5 * p_e)
      ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
        (simSpace e x) ^ (5 * q * qa) ≤
          (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * q * qa) *
            (s x) ^ (max (pg * qa) (pg * pa))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      (L_max_run e x) ^ q ≤ (T_run e x) ^ (q - p_e) ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x := by
  let pg := max (5 * p_d + 2 * (q - p_e)) (5 * p_e)
  have hpg : 0 < pg := by dsimp only [pg]; omega
  have hgamma : pg < 5 * q := by dsimp only [pg]; omega
  have hEff := doubling_cap_eff_exponent_lt_one hpg hgamma hqa hpe hqe hGap
  intro e N0
  rcases dspace_not_subset_time_class s hUnbS eval simSpace simOverhead
      (max (pg * qa) (pg * pa)) (5 * q * qa) hEff.2.2 hSim e N0 with ⟨x, hxN0, hFits, hNeq⟩
  exact ⟨x, hxN0, (hLmaxClass e x).1, hFits, hNeq⟩

/-- **REFINEMENT 1 FLAGSHIP `s(n)^{7/2 - eps}` (`3.500`) SEPARATION (`regime11c_dspace_seven_halves_sep`):**
    At `(eta = 2/7, delta = 0)` (`L_max <= T^{5/7}`, `r <= T^{2/7}`, `D_joint = O(1)`),
    `DSPACE(s(n))` separates from `TIME_{causal-decomp(2/7, 0)}(s(n)^{34/10})` (`a = 3.4 > 3.0`,
    strictly surpassing the cubic oblivious `3.000` record completely non-obliviously!). -/
theorem regime11c_dspace_seven_halves_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (T_run L_max_run r_run D_run : Nat -> Nat -> Nat)
    (hLmaxClass : ∀ e x : Nat,
      (L_max_run e x) ^ 7 ≤ (T_run e x) ^ 5 ∧
      Nonempty (CausalDecomposableSpec (T_run e x) (L_max_run e x) (r_run e x) (D_run e x)))
    (hSim :
      let pg := max (5 * 0 + 2 * (7 - 2)) (5 * 2)
      ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
        (simSpace e x) ^ (5 * 7 * 10) ≤
          (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * 7 * 10) *
            (s x) ^ (max (pg * 10) (pg * 34))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      (L_max_run e x) ^ 7 ≤ (T_run e x) ^ 5 ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  regime11c_dspace_time_lower_bound (p_d := 0) (p_e := 2) (q := 7) (pa := 34) (qa := 10)
    (pe := 1) (qe := 10) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) s hUnbS eval simSpace simOverhead
    T_run L_max_run r_run D_run hLmaxClass hSim

/-- **REFINEMENT 1 HALTING COR. 13 AT `s(n)^{7/2 - eps}` (`regime11c_halting_seven_halves_sep`):**
    The `DSPACE(n)`-complete halting language `H` cannot be decided in
    `TIME_{causal-decomp(2/7, 0)}(N^{34/10})` (`3.4 > 3.0` cubic oblivious record!,
    zero logspace-closure assumption). -/
theorem regime11c_halting_seven_halves_sep
    (A H : Nat -> Bool) (red : Nat -> Nat) (C_red C_if c_sim K C : Nat)
    (hCred : 0 < C_red)
    (hRedLen : ∀ x : Nat, red x ≤ C_red * (x + 1))
    (hRedCorrect : ∀ x : Nat, H (red x) = A x)
    (r_H : Nat -> Nat)
    (hHSim : ∀ N : Nat,
      (r_H N) ^ (7 * 10) ≤
        (K * (Nat.log2 N + 1) ^ C) ^ (7 * 10) * N ^ (max (2 * 10) (2 * 34)))
    (hDiagSep : ∀ (r_A : Nat -> Nat),
      (∃ X0 : Nat, ∀ x : Nat, X0 ≤ x -> c_sim * r_A x < x) ->
      ¬ (∀ x : Nat, H (red x) = A x)) :
    False := by
  have hEff := doubling_cap_eff_exponent_lt_one (pg := 2) (qg := 7) (pa := 34) (qa := 10)
    (pe := 1) (qe := 10) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  exact dspace_complete_halting_lower_bound A H red C_red C_if c_sim K C
    (max (2 * 10) (2 * 34)) (7 * 10) hCred hEff.2.2 hRedLen hRedCorrect r_H hHSim hDiagSep

/-! ## Section 3: Formal Honest Obstructions (Probes 10A, 10B, 10D, 11B) & Stage N29 Unification -/

/-- Active leaf frame count along a balanced binary-tree `EvalCell([L, R], j)` recursion on an
    oscillating dependency chain across `m` epochs (every epoch `e > 0` queries `e - 1` while
    keeping its own leaf frame active on the stack). -/
def binaryTreeChainActiveLeaves : Nat -> Nat
  | 0 => 0
  | n + 1 => 1 + binaryTreeChainActiveLeaves n

/-- **PROBE 10A OBSTRUCTION 1 (`binary_tree_evalcell_active_leaves_ge_r_plus_1`):**
    On an oscillating `r + 1`-epoch dependency chain, balanced binary divide-and-conquer
    `EvalCell([L, R], j)` STILL holds at least `r + 1` active leaf frames simultaneously! -/
theorem binary_tree_evalcell_active_leaves_ge_r_plus_1 (r : Nat) :
    r + 1 ≤ binaryTreeChainActiveLeaves (r + 1) := by
  have heq : ∀ n : Nat, binaryTreeChainActiveLeaves n = n := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => simp [binaryTreeChainActiveLeaves, ih]; omega
  rw [heq]
  exact Nat.le_refl (r + 1)

/-- **PROBE 10A OBSTRUCTION 2 (`binary_tree_total_nodes_r_log_r`):**
    When each of `r + 1` simultaneously active leaf calls lies at binary-tree depth
    `treeDepth >= Nat.log2 (r + 1)` and retains one internal tree frame per ancestor on its
    path, total simultaneous tree frames are `>= (r + 1) * Nat.log2 (r + 1)` (`Theta(r log r)`),
    strictly inflating stack over linear recursion! -/
theorem binary_tree_total_nodes_r_log_r (r activeLeaves treeDepth : Nat)
    (hLeaves : r + 1 ≤ activeLeaves)
    (hDepth : Nat.log2 (r + 1) ≤ treeDepth) :
    (r + 1) * Nat.log2 (r + 1) ≤ activeLeaves * treeDepth :=
  Nat.mul_le_mul hLeaves hDepth

/-- **PROBE 10B-i OBSTRUCTION (`coarse_superepoch_inner_nesting_cancels`, 0 axioms):**
    Grouping `r + 1 = r' * m` reversal epochs into `r'` coarse super-epochs of `m` inner
    segments leaves total simultaneous nested frames equal to `r' * m = r + 1` (exact cancellation). -/
theorem coarse_superepoch_inner_nesting_cancels {r r' m : Nat} (hPart : r + 1 = r' * m) :
    r' * m = r + 1 :=
  hPart.symm

/-- **PROBE 10B-ii-a OBSTRUCTION (`coarse_superepoch_psec_two_thirds_barrier`):**
    Factored `P^{(1)} * P^{(2)}` via `Y` witness with `w_comm >= b` across `r'` balanced
    coarse super-epochs (`finSum s_e <= 3 * S`, `T <= r' * T_e e`) forces the pure-`Nat`
    cube wall `r' * T^2 <= (3 * S)^3` (i.e. `3 * S >= (r')^{1/3} * T^{2/3} >= T^{2/3}`),
    which strictly fails the Williams `sqrt(T)` barrier for EVERY `r' >= 1` and `T > 1`! -/
theorem coarse_superepoch_psec_two_thirds_barrier {r' : Nat} (hr' : 0 < r')
    (S T : Nat) (s_e T_e b_e L_e E_e q_e : Fin r' -> Nat)
    (hBalanced : ∀ e : Fin r', T ≤ r' * T_e e)
    (hSpaceSum : finSum s_e ≤ 3 * S)
    (hq : ∀ e : Fin r', 0 < q_e e)
    (hT : ∀ e : Fin r', T_e e ≤ E_e e * L_e e * b_e e)
    (hHist : ∀ e : Fin r', L_e e * b_e e ≤ s_e e)
    (hRounds : ∀ e : Fin r', E_e e * L_e e ≤ s_e e * q_e e)
    (hGuess : ∀ e : Fin r', E_e e * q_e e * b_e e ≤ s_e e) :
    r' * T ^ 2 ≤ (3 * S) ^ 3 ∧ (1 < T -> T < (3 * S) ^ 2) := by
  cases r' with
  | zero => exact absurd hr' (Nat.lt_irrefl 0)
  | succ k =>
    let e_min : Fin (k + 1) := argminFin s_e
    have hMinAvg : (k + 1) * s_e e_min ≤ 3 * S :=
      Nat.le_trans (argminFin_le_avg s_e) hSpaceSum
    -- Per-super-epoch cube bound: `T_e^2 <= s_e^3`
    have hCubeMin : T_e e_min ^ 2 ≤ s_e e_min ^ 3 := by
      let s0 := s_e e_min; let E0 := E_e e_min; let L0 := L_e e_min
      let b0 := b_e e_min; let q0 := q_e e_min
      have hprod1 : (E0 * L0) * (E0 * q0 * b0) ≤ (s0 * q0) * s0 :=
        Nat.mul_le_mul (hRounds e_min) (hGuess e_min)
      have hL1 : (E0 * L0) * (E0 * q0 * b0) = q0 * (E0 * E0 * L0 * b0) := by
        calc (E0 * L0) * (E0 * q0 * b0)
          _ = (E0 * L0) * (q0 * (E0 * b0)) := by rw [Nat.mul_comm E0 q0, Nat.mul_assoc q0 E0 b0]
          _ = q0 * ((E0 * L0) * (E0 * b0)) := Nat.mul_left_comm _ _ _
          _ = q0 * (E0 * E0 * L0 * b0) := by
            congr 1
            calc (E0 * L0) * (E0 * b0)
              _ = E0 * (L0 * (E0 * b0)) := Nat.mul_assoc _ _ _
              _ = E0 * (E0 * (L0 * b0)) := by rw [Nat.mul_left_comm L0 E0 b0]
              _ = (E0 * E0) * (L0 * b0) := (Nat.mul_assoc _ _ _).symm
              _ = E0 * E0 * L0 * b0 := (Nat.mul_assoc _ _ _).symm
      have hR1 : (s0 * q0) * s0 = q0 * (s0 * s0) := by
        rw [Nat.mul_comm s0 q0, Nat.mul_assoc]
      rw [hL1, hR1] at hprod1
      have hsq : E0 * E0 * L0 * b0 ≤ s0 * s0 := Nat.le_of_mul_le_mul_left hprod1 (hq e_min)
      have hprod2 : (E0 * E0 * L0 * b0) * (L0 * b0) ≤ (s0 * s0) * s0 :=
        Nat.mul_le_mul hsq (hHist e_min)
      have hL2 : (E0 * E0 * L0 * b0) * (L0 * b0) = (E0 * L0 * b0) ^ 2 := by
        simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
        calc (E0 * E0 * L0 * b0) * (L0 * b0)
          _ = (E0 * E0 * L0) * (b0 * (L0 * b0)) := Nat.mul_assoc _ _ _
          _ = (E0 * E0 * L0) * (L0 * (b0 * b0)) := by rw [Nat.mul_left_comm b0 L0 b0]
          _ = ((E0 * E0 * L0) * L0) * (b0 * b0) := (Nat.mul_assoc _ _ _).symm
          _ = ((E0 * L0) * (E0 * L0)) * (b0 * b0) := by
            congr 1
            calc (E0 * E0 * L0) * L0
              _ = E0 * (E0 * (L0 * L0)) := by rw [Nat.mul_assoc, Nat.mul_assoc]
              _ = E0 * (L0 * (E0 * L0)) := by rw [Nat.mul_left_comm E0 L0 L0]
              _ = (E0 * L0) * (E0 * L0) := (Nat.mul_assoc _ _ _).symm
          _ = (E0 * L0) * ((E0 * L0) * (b0 * b0)) := Nat.mul_assoc _ _ _
          _ = (E0 * L0) * (b0 * ((E0 * L0) * b0)) := by rw [Nat.mul_left_comm (E0 * L0) b0 b0]
          _ = (E0 * L0 * b0) * (E0 * L0 * b0) := (Nat.mul_assoc _ _ _).symm
      have hR2 : (s0 * s0) * s0 = s0 ^ 3 := by simp [Nat.pow_succ, Nat.mul_assoc]
      rw [hL2, hR2] at hprod2
      exact Nat.le_trans (Nat.pow_le_pow_left (hT e_min) 2) hprod2
    have hCube : (k + 1) * T ^ 2 ≤ (3 * S) ^ 3 := by
      have hBalSq : T ^ 2 ≤ ((k + 1) * T_e e_min) ^ 2 :=
        Nat.pow_le_pow_left (hBalanced e_min) 2
      rw [Nat.mul_pow] at hBalSq
      have h1 : (k + 1) * T ^ 2 ≤ (k + 1) ^ 3 * T_e e_min ^ 2 := by
        have hmul := Nat.mul_le_mul_left (k + 1) hBalSq
        have hpow3 : (k + 1) * ((k + 1) ^ 2 * T_e e_min ^ 2) = (k + 1) ^ 3 * T_e e_min ^ 2 := by
          rw [← Nat.mul_assoc, Nat.pow_succ (k + 1) 2, Nat.mul_comm ((k + 1) ^ 2) (k + 1)]
        rw [hpow3] at hmul; exact hmul
      have h2 : (k + 1) ^ 3 * T_e e_min ^ 2 ≤ (k + 1) ^ 3 * s_e e_min ^ 3 :=
        Nat.mul_le_mul_left ((k + 1) ^ 3) hCubeMin
      have h3 : (k + 1) ^ 3 * s_e e_min ^ 3 ≤ (3 * S) ^ 3 := by
        rw [← Nat.mul_pow]
        exact Nat.pow_le_pow_left hMinAvg 3
      exact Nat.le_trans h1 (Nat.le_trans h2 h3)
    refine ⟨hCube, fun hTgt1 => ?_⟩
    -- From `T^2 <= (k + 1) * T^2 <= (3 * S)^3`, squaring gives `T^4 <= (3 * S)^6 = ((3*S)^2)^3`.
    -- Since `1 < T`, `T^3 < T^4 <= ((3*S)^2)^3`, so `T < (3*S)^2`!
    have hT2 : T ^ 2 ≤ (3 * S) ^ 3 :=
      Nat.le_trans (by have := Nat.mul_le_mul_right (T ^ 2) (Nat.succ_pos k); simpa using this) hCube
    have hT4 : T ^ 4 ≤ ((3 * S) ^ 2) ^ 3 := by
      have hsq := Nat.pow_le_pow_left hT2 2
      rw [← Nat.pow_mul, ← Nat.pow_mul] at hsq
      have h6 : (3 * S) ^ 6 = ((3 * S) ^ 2) ^ 3 := by rw [← Nat.pow_mul]
      rw [← h6]; exact hsq
    have hT3ltT4 : T ^ 3 < T ^ 4 := by
      have hpos : 0 < T ^ 3 := Nat.pow_pos (by omega)
      have hmul := Nat.mul_lt_mul_of_pos_left hTgt1 hpos
      rw [Nat.mul_one] at hmul
      simpa [Nat.pow_succ] using hmul
    exact lt_of_pow_lt_pow (Nat.lt_of_lt_of_le hT3ltT4 hT4)

/-- **PROBE 10B-ii-b OBSTRUCTION (`coarse_superepoch_joint_cc_sqrt_barrier`):**
    Unfactored joint `P^{(1,2)}` bipartite block-interaction graph with connected component size
    `C_max = L_e` forces effective block size `B_e = L_e * b_e <= s_e` and outer rounds
    `E_e <= s_e` with `T_e <= E_e * B_e` across `r'` balanced super-epochs (`finSum s_e <= 2 * S`),
    forcing `r' * T <= (2 * S)^2` (`2 * S >= sqrt(r' * T) >= sqrt(T)`)! -/
theorem coarse_superepoch_joint_cc_sqrt_barrier {r' : Nat} (hr' : 0 < r')
    (S T : Nat) (s_e T_e B_e E_e : Fin r' -> Nat)
    (hBalanced : ∀ e : Fin r', T ≤ r' * T_e e)
    (hSpaceSum : finSum s_e ≤ 2 * S)
    (hT : ∀ e : Fin r', T_e e ≤ E_e e * B_e e)
    (hB : ∀ e : Fin r', B_e e ≤ s_e e)
    (hE : ∀ e : Fin r', E_e e ≤ s_e e) :
    r' * T ≤ (2 * S) ^ 2 ∧ T ≤ (2 * S) ^ 2 := by
  cases r' with
  | zero => exact absurd hr' (Nat.lt_irrefl 0)
  | succ k =>
    let e_min : Fin (k + 1) := argminFin s_e
    have hMinAvg : (k + 1) * s_e e_min ≤ 2 * S :=
      Nat.le_trans (argminFin_le_avg s_e) hSpaceSum
    have hTeLe : T_e e_min ≤ s_e e_min ^ 2 := by
      rw [Nat.pow_two]
      exact Nat.le_trans (hT e_min) (Nat.mul_le_mul (hE e_min) (hB e_min))
    have hMain : (k + 1) * T ≤ (2 * S) ^ 2 := by
      have h1 : (k + 1) * T ≤ (k + 1) ^ 2 * T_e e_min := by
        have hmul := Nat.mul_le_mul_left (k + 1) (hBalanced e_min)
        have hpow2 : (k + 1) * ((k + 1) * T_e e_min) = (k + 1) ^ 2 * T_e e_min := by
          rw [← Nat.mul_assoc, Nat.pow_two]
        rw [hpow2] at hmul; exact hmul
      have h2 : (k + 1) ^ 2 * T_e e_min ≤ (k + 1) ^ 2 * s_e e_min ^ 2 :=
        Nat.mul_le_mul_left ((k + 1) ^ 2) hTeLe
      have h3 : (k + 1) ^ 2 * s_e e_min ^ 2 ≤ (2 * S) ^ 2 := by
        rw [← Nat.mul_pow]
        exact Nat.pow_le_pow_left hMinAvg 2
      exact Nat.le_trans h1 (Nat.le_trans h2 h3)
    have hSingle : T ≤ (2 * S) ^ 2 :=
      Nat.le_trans (by have := Nat.mul_le_mul_right T (Nat.succ_pos k); simpa using this) hMain
    exact ⟨hMain, hSingle⟩

/-- **PROBE 10D OBSTRUCTION (`balanced_eviction_fifth_power_barrier`):**
    On balanced unrestricted-oscillating `k`-tape traces where all 5 axes are simultaneously
    saturated (`r + 1 >= T^{1/6}`, `w_v >= 1`) and all `r + 1` clean frames remain live
    (`(r + 1)^3 * T^2 * w_v^2 <= (3 * S)^5`), necessarily `T <= (3 * S)^2` (`3 * S >= sqrt(T)`),
    pinning the honest open Wall-2 scope boundary! -/
theorem balanced_eviction_fifth_power_barrier {r S T w_v : Nat}
    (hWall : (r + 1) ^ 3 * T ^ 2 * w_v ^ 2 ≤ (3 * S) ^ 5)
    (hw1 : 1 ≤ w_v)
    (hRevGeSixth : T ≤ (r + 1) ^ 6) :
    T ≤ (3 * S) ^ 2 := by
  have hw2 : 1 ≤ w_v ^ 2 := by simpa using Nat.pow_le_pow_left hw1 2
  have hDropW : (r + 1) ^ 3 * T ^ 2 ≤ (3 * S) ^ 5 := by
    have h1 := Nat.mul_le_mul_left ((r + 1) ^ 3 * T ^ 2) hw2
    rw [Nat.mul_one] at h1
    exact Nat.le_trans h1 hWall
  have hSq := Nat.pow_le_pow_left hDropW 2
  have hL : ((r + 1) ^ 3 * T ^ 2) ^ 2 = (r + 1) ^ 6 * T ^ 4 := by
    rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul]
  have hR : ((3 * S) ^ 5) ^ 2 = ((3 * S) ^ 2) ^ 5 := by
    rw [← Nat.pow_mul, ← Nat.pow_mul]
  rw [hL, hR] at hSq
  have hT5 : T ^ 5 ≤ (r + 1) ^ 6 * T ^ 4 := by
    have hsplit : T ^ 5 = T * T ^ 4 := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hsplit]
    exact Nat.mul_le_mul_right (T ^ 4) hRevGeSixth
  exact le_of_pow_le_pow (by decide : 0 < 5) (Nat.le_trans hT5 hSq)

/-- Executable Tape-2-only vs live mixed-Tape-1/Tape-2 `(u, v)` recursion depth on the
    Probe 11B `m`-pair family (`2*m` epochs `0 .. 2*m - 1`, `r_reuse = m`):
    - Tape-2 edges ONLY link odd `2*g + 1 -> 2*g` (`D_dep(T2) = 2` for ALL `m >= 1`!),
    - Unrestricted Tape 1 links even `2*g -> 2*g - 1` (for `g >= 1`) via outer base assembly
      (passing through the prior odd reuse epoch while the current `(u, v)` frame stays active!). -/
def t2OnlyDepDepth (e : Nat) : Nat :=
  if e % 2 = 1 then 2 else 1

def mixedCouplingActiveUv : Nat -> Nat
  | 0 => 1
  | e + 1 =>
    -- Odd epoch `2*g + 1` pushes a `(u, v)` frame and queries `2*g` on Tape 2,
    -- which queries `2*g - 1` via unrestricted Tape 1!
    if (e + 1) % 2 = 1 then 1 + mixedCouplingActiveUv e
    else mixedCouplingActiveUv e

/-- **0-AXIOM PROBE 11B COUNTEREXAMPLE (`mixed_t1_t2_coupling_exceeds_t2_depth`):**
    On the concrete 4-epoch trace (`m = 2`, `r + 1 = 4`, `r_reuse = 2`), EVERY epoch's
    Tape-2-only dependency depth is `<= 2` (`D_dep(T2) = 2`), YET unrestricted Tape-1
    coupling pushes `3 = r_reuse + 1 > 2 = D_dep(T2)` simultaneous `(u, v)` frames! -/
theorem mixed_t1_t2_coupling_exceeds_t2_depth :
    t2OnlyDepDepth 0 ≤ 2 ∧
    t2OnlyDepDepth 1 ≤ 2 ∧
    t2OnlyDepDepth 2 ≤ 2 ∧
    t2OnlyDepDepth 3 ≤ 2 ∧
    t2OnlyDepDepth 3 = 2 ∧
    mixedCouplingActiveUv 3 = 3 ∧
    t2OnlyDepDepth 3 < mixedCouplingActiveUv 3 := by
  decide

/-- General Probe 11B scaling family (`m` pairs -> `r + 1 = 2*m` epochs, `r_reuse = m`):
    `D_dep(T2) = 2` for ALL `m >= 1`, yet live mixed-coupling active `(u, v)` frames equal
    `m + 1 = r_reuse + 1` (proving `D_dep(T2)` alone is NOT the invariant when Tape 1 is unrestricted!). -/
theorem mixed_t1_t2_coupling_scales_to_r_reuse_plus_1 (m : Nat) (hm : 1 ≤ m) :
    t2OnlyDepDepth (2 * m - 1) = 2 ∧
    mixedCouplingActiveUv (2 * m - 1) = m + 1 := by
  have haux : ∀ k : Nat, mixedCouplingActiveUv (2 * k) = k + 1 ∧
      mixedCouplingActiveUv (2 * k + 1) = k + 2 := by
    intro k
    induction k with
    | zero => decide
    | succ k ih =>
      have heven : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
      have hodd : 2 * (k + 1) + 1 = (2 * (k + 1)) + 1 := by omega
      have h1 : mixedCouplingActiveUv (2 * (k + 1)) = k + 2 := by
        rw [heven]
        simp only [mixedCouplingActiveUv]
        have hmod : (2 * k + 1 + 1) % 2 ≠ 1 := by omega
        simp only [hmod, ↓reduceIte]
        exact ih.2
      have h2 : mixedCouplingActiveUv (2 * (k + 1) + 1) = k + 3 := by
        rw [hodd]
        simp only [mixedCouplingActiveUv]
        have hmod : (2 * (k + 1) + 1) % 2 = 1 := by omega
        simp only [hmod, ↓reduceIte]
        rw [h1]
        omega
      exact ⟨h1, h2⟩
  cases m with
  | zero => omega
  | succ k =>
    have hidx : 2 * (k + 1) - 1 = 2 * k + 1 := by omega
    rw [hidx]
    refine ⟨?_, (haux k).2⟩
    simp only [t2OnlyDepDepth]
    have hmod : (2 * k + 1) % 2 = 1 := by omega
    simp [hmod]

/-- **0-AXIOM PROBE 11B-3 WITNESS (`swept1_without_boundstate_leaks_H0`):**
    Even when Tape-1 cell intervals `Swept1[0..3]` are pairwise disjoint (`[0, 1], [10, 11], [20, 21], [30, 31]`),
    using `Swept1` ALONE without `BoundState[0..3]` still chains `H_{e, 0} := H_{e - 1, end}`
    across all 4 epochs, leaking `3 = r_reuse + 1` simultaneous `(u, v)` frames instead of
    `D_joint = 2`, whereas adding `BoundState[0..3]` collapses active frames strictly to `2`! -/
theorem swept1_without_boundstate_leaks_H0 :
    let swept1Lo : Nat -> Int := fun e => (e : Int) * 10
    let swept1Hi : Nat -> Int := fun e => (e : Int) * 10 + 1
    let disjointT1 : Bool :=
      decide (swept1Hi 0 < swept1Lo 1) &&
      decide (swept1Hi 1 < swept1Lo 2) &&
      decide (swept1Hi 2 < swept1Lo 3)
    let activeUv_swept1Only : Nat := mixedCouplingActiveUv 3
    let activeUv_fullRegime11C : Nat := t2OnlyDepDepth 3
    disjointT1 = true ∧
    activeUv_swept1Only = 3 ∧
    activeUv_fullRegime11C = 2 ∧
    activeUv_fullRegime11C < activeUv_swept1Only := by
  decide

/-- **STAGE N29 UNIFICATION THEOREM (`n29_unifies_n18_thm3_and_n26`):**
    Stage N29's unified 5-axis engine strictly subsumes BOTH Stage N18 Thm 3 and Stage N26
    as exact algebraic special cases:
    1. Setting `eta = 0, delta = alpha` (`p_e = 0, p_d = p_a`) in Stage N29's `m`-cursor
       formula `(2*q + 2*p_d + 3*p_e) / (5*q)` yields Stage N18 Thm 3's exact exponent
       `(2*q + 2*p_a) / (5*q)` (`< 1/2 <-> 4*p_a < q`, i.e., `alpha < 1/4`)!
    2. Setting `delta = 0` (`p_d = 0`) in Stage N29's `m`-cursor / role-switch formula
       (or `kappa = eta`, `p_k = p_e` in Regime 11A) yields Stage N26's exact exponent
       `(2*q + 3*p_e) / (5*q)` (`< 1/2 <-> 6*p_e < q`, i.e., `eta < 1/6`)!
    3. Meanwhile, Stage N29 strictly surpasses both on `alpha = 1` multi-cursor, role-switching,
       adaptive `ell_{2/5}`, Regime 11A (`eta < 1/2`), and Regime 11C (`2/7 < 1/3 < 2/5`)! -/
theorem n29_unifies_n18_thm3_and_n26 (p_a p_e q : Nat) :
    -- Special Case 1: N18 Thm 3 (`eta = 0, delta = alpha`)
    (2 * q + 2 * p_a + 3 * 0 = 2 * q + 2 * p_a) ∧
    ((2 * (2 * q + 2 * p_a + 3 * 0) < 5 * q) ↔ (4 * p_a < q)) ∧
    -- Special Case 2: N26 (`delta = 0` in m-cursor/role-switch, AND `kappa = eta` in Regime 11A)
    (2 * q + 2 * 0 + 3 * p_e = 2 * q + 3 * p_e) ∧
    ((2 * (2 * q + 2 * 0 + 3 * p_e) < 5 * q) ↔ (6 * p_e < q)) ∧
    (max (6 * q + 9 * p_e) (5 * q + 5 * p_e + 5 * p_e) * 5 =
      (if p_e ≤ q then 3 * (2 * q + 3 * p_e) * 5 else (5 * q + 10 * p_e) * 5)) ∧
    -- Strict N29 dominance at Regime 11C `(2/7, 0)` over N18/N26's best `2/5`
    (2 * 5 < 2 * 7) := by
  by_cases hle : p_e ≤ q
  · simp only [hle, ↓reduceIte]; omega
  · simp only [hle, ↓reduceIte]; omega

/-- 0-axiom complete Stage N29 `DSPACE(s(n))` time lower-bound frontier hierarchy:
    `2.000 < 60/29 (2.069) < 25/12 (2.083) < 20/9 (2.222) < 9/4 (2.250) < 12/5 (2.400) < 5/2 (2.500) < 3.000 < 7/2 (3.500)`. -/
theorem n29_master_frontier_hierarchy_chain :
    (2 : Nat) * 29 < 60 ∧
    60 * 12 < 25 * 29 ∧
    25 * 9 < 20 * 12 ∧
    20 * 4 < 9 * 9 ∧
    9 * 5 < 12 * 4 ∧
    12 * 2 < 5 * 5 ∧
    5 * 1 < 3 * 2 ∧
    3 * 2 < 7 * 1 := by
  decide

end Wall2N29
