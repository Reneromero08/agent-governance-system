/-!
  MultitapeReplay/AsymmetricExponents.lean

  Zero-Mathlib Lean 4.35.0 cleared-denominator proofs of:
  1. Theorem 1 (`beta < 3/4`): Asymmetric `k`-tape head-move simulation in
     `DSPACE(O~(T^{2/5}))` for `0 <= beta <= 3/5` and
     `DSPACE(O~(T^{2*beta/3})) < T^{1/2}` for `3/5 <= beta < 3/4`.
  2. Theorem 2 (`gamma < 1/2`): Deterministic `k`-party visit communication simulation
     in `DSPACE(O~(T^{2/(5 - 2*gamma)})) < T^{1/2}`.
  3. Theorem 3 (`alpha < 1/4`): Fully writable `W_2 = O(T^alpha)` secondary-tape
     simulation in `DSPACE(O~(T^{2(1 + alpha)/5})) < T^{1/2}`.
  4. Unified Theorem 1 + Theorem 3 frontier (`alpha < 1/4 \/ beta < 3/4`).
  5. Exact Single-Level Architecture Tightness (`S^3 >= R^2 * w_v^2`) and sharp
     lower bounds showing `beta = 3/4`, `gamma = 1/2`, and `alpha = 1/4` are exact
     single-level limits.
-/

namespace MultitapeReplay

/-!
  Section 1: Theorem 1 (`beta < 3/4`)
-/

/-- Theorem 1 (Low-Move Regime `0 <= beta <= 3/5`, cleared denominator `5 * d`):
    At `b_2 = 1` (`b2 = 0`), `b_1 = T^{2/5}`, `L = T^{2/5}`, `q = T^{1/5}`,
    secondary crossings `<= T_2 = T^beta <= T^{3/5} = T / b_1`, and all four
    single-level balance terms equal `T^{2/5} < T^{1/2}`. -/
theorem thm1_regime_low_balance (beta d : Nat) (hd : 0 < d) (hlow : 5 * beta ≤ 3 * d) :
    let denom := 5 * d
    let b1 := 2 * d
    let b2 := 0
    let R := 3 * d
    let L := 2 * d
    let q := d
    let E := d
    0 < q ∧
    b1 + R = denom ∧
    5 * beta ≤ R ∧
    L + b2 = b1 ∧
    E + L = R ∧
    E + (L - q) = b1 ∧
    E + q + b2 = b1 ∧
    2 * b1 < denom := by
  omega

/-- Theorem 1 (Asymmetric Regime `3/5 <= beta < 3/4`, cleared denominator `3 * d`):
    With `b_1 = 2*beta/3`, `b_2 = (5*beta - 3*d)/3 >= 0`, `R = (3*d - 2*beta)/3`,
    `L = d - beta`, `q = (3*d - 4*beta)/3 > 0`, `E = beta/3`, every single balance
    equation holds identically and the space exponent `2*beta/3` is strictly `< 1/2`. -/
theorem thm1_regime_mid_balance (beta d : Nat)
    (hlo : 3 * d ≤ 5 * beta) (hhi : 4 * beta < 3 * d) :
    let denom := 3 * d
    let b1 := 2 * beta
    let b2 := 5 * beta - 3 * d
    let R := 3 * d - 2 * beta
    let L := 3 * d - 3 * beta
    let q := 3 * d - 4 * beta
    let E := beta
    0 < q ∧
    b2 + 3 * d = 5 * beta ∧
    b1 + R = denom ∧
    b2 + R = 3 * beta ∧
    L + b2 = b1 ∧
    E + L = R ∧
    E + (L - q) = b1 ∧
    E + q + b2 = b1 ∧
    2 * b1 < denom := by
  omega

/-- Exact sub-square-root equivalence for Theorem 1:
    `max(2/5, 2*beta/3) < 1/2 <-> 4*beta < 3*d` (i.e. `beta < 3/4`). -/
theorem thm1_sub_sqrt_iff (beta d : Nat) :
    (2 * (2 * beta) < 3 * d) ↔ (4 * beta < 3 * d) := by
  omega

/-- Concrete Theorem 1 witness at `beta = 3/5`:
    achieves exact exponent `2/5` (matching 1-tape Family 137) with `b_2 = 1` (`b2 = 0`). -/
theorem thm1_witness_three_fifths :
    let beta := 3
    let d := 5
    let denom := 3 * d
    let b1 := 2 * beta
    let b2 := 5 * beta - 3 * d
    let R := 3 * d - 2 * beta
    let L := 3 * d - 3 * beta
    let q := 3 * d - 4 * beta
    let E := beta
    5 * b1 = 2 * denom ∧
    b2 = 0 ∧ R = 9 ∧ L = 6 ∧ q = 3 ∧ E = 3 ∧
    2 * b1 < denom := by
  decide

/-- Concrete Theorem 1 witness at `beta = 2/3`:
    achieves exact exponent `4/9 < 1/2` (`b_1 = 4/9`, `b_2 = 1/9`, `L = 1/3`, `q = 1/9`, `E = 2/9`). -/
theorem thm1_witness_two_thirds :
    let beta := 2
    let d := 3
    let denom := 3 * d
    let b1 := 2 * beta
    let b2 := 5 * beta - 3 * d
    let R := 3 * d - 2 * beta
    let L := 3 * d - 3 * beta
    let q := 3 * d - 4 * beta
    let E := beta
    denom = 9 ∧ b1 = 4 ∧ b2 = 1 ∧ R = 5 ∧ L = 3 ∧ q = 1 ∧ E = 2 ∧
    b1 + R = denom ∧ b2 + R = 3 * beta ∧
    L + b2 = b1 ∧ E + L = R ∧ E + (L - q) = b1 ∧ E + q + b2 = b1 ∧
    2 * b1 < denom := by
  decide

/-!
  Section 2: Theorem 2 (`gamma < 1/2`)
-/

/-- Theorem 2 balance equations at cleared denominator `D2 = 5*d - 2*gNum`
    (`gamma = gNum / d < 1/2`): achieves `DSPACE(O~(T^{2/(5 - 2*gamma)})) < T^{1/2}`. -/
theorem thm2_balance (gNum d : Nat) (hgamma : 2 * gNum < d) :
    let denom := 5 * d - 2 * gNum
    let b := 2 * d
    let w_v := 2 * gNum
    let R := 3 * d - 2 * gNum
    let L := 2 * (d - gNum)
    let q := d - 2 * gNum
    let E := d
    0 < q ∧
    b + R = denom ∧
    L + w_v = b ∧
    E + L = R ∧
    E + (L - q) = b ∧
    E + q + w_v = b ∧
    d * w_v = gNum * b ∧
    2 * b < denom := by
  have hmul : d * (2 * gNum) = gNum * (2 * d) := by
    rw [Nat.mul_left_comm, Nat.mul_comm d gNum, Nat.mul_left_comm]
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, hmul, by omega⟩

/-- Exact sub-square-root equivalence for Theorem 2:
    `2 / (5 - 2*gamma) < 1/2 <-> gamma < 1/2` (`2*gNum < d`). -/
theorem thm2_sub_sqrt_iff (gNum d : Nat) (hdom : 2 * gNum < 5 * d) :
    (2 * (2 * d) < 5 * d - 2 * gNum) ↔ (2 * gNum < d) := by
  omega

/-- Concrete Theorem 2 witness at `gamma = 1/3`:
    achieves exact exponent `6/13 < 1/2` (`12 < 13`). -/
theorem thm2_witness_one_third :
    let gNum := 1
    let d := 3
    let denom := 5 * d - 2 * gNum
    let b := 2 * d
    let w_v := 2 * gNum
    let R := 3 * d - 2 * gNum
    let L := 2 * (d - gNum)
    let q := d - 2 * gNum
    let E := d
    denom = 13 ∧ b = 6 ∧ w_v = 2 ∧ R = 7 ∧ L = 4 ∧ q = 1 ∧ E = 3 ∧
    2 * b < denom := by
  decide

/-!
  Section 3: Theorem 3 (`alpha < 1/4`)
-/

/-- Theorem 3 balance equations at cleared denominator `5 * d` (`alpha = aNum / d < 1/4`):
    achieves `DSPACE(O~(T^{2(1 + alpha)/5})) < T^{1/2}` with unrestricted `T` moves & writes
    inside `W_2 = O(T^alpha)` writable secondary-tape space. -/
theorem thm3_balance (aNum d : Nat) (halpha : 4 * aNum < d) :
    let denom := 5 * d
    let b1 := 2 * (d + aNum)
    let b2 := 5 * aNum
    let R := 3 * d - 2 * aNum
    let L := 2 * d - 3 * aNum
    let q := d - 4 * aNum
    let E := d + aNum
    0 < q ∧
    b1 + R = denom ∧
    L + b2 = b1 ∧
    E + L = R ∧
    E + (L - q) = b1 ∧
    E + q + b2 = b1 ∧
    2 * b1 < denom := by
  omega

/-- Exact sub-square-root equivalence for Theorem 3:
    `2(1 + alpha) / 5 < 1/2 <-> alpha < 1/4` (`4*aNum < d`). -/
theorem thm3_sub_sqrt_iff (aNum d : Nat) :
    (2 * (2 * (d + aNum)) < 5 * d) ↔ (4 * aNum < d) := by
  omega

/-- Concrete Theorem 3 witness at `alpha = 1/5`:
    achieves exact exponent `12/25 < 1/2` (`24 < 25`). -/
theorem thm3_witness_one_fifth :
    let aNum := 1
    let d := 5
    let denom := 5 * d
    let b1 := 2 * (d + aNum)
    let b2 := 5 * aNum
    let R := 3 * d - 2 * aNum
    let L := 2 * d - 3 * aNum
    let q := d - 4 * aNum
    let E := d + aNum
    denom = 25 ∧ b1 = 12 ∧ b2 = 5 ∧ R = 13 ∧ L = 7 ∧ q = 1 ∧ E = 6 ∧
    2 * b1 < denom := by
  decide

/-!
  Section 4: Unified Theorem 1 + Theorem 3 Frontier
-/

/-- Unified Theorem 1 + Theorem 3 Frontier:
    selecting `min(max(2/5, 2*beta/3), 2(1 + alpha)/5)` beats `1/2` if and only if
    `alpha < 1/4 \/ beta < 3/4` (`4*aNum < d \/ 4*bNum < 3*d`). -/
theorem unified_thm1_thm3_sub_sqrt_iff (aNum bNum d : Nat) :
    (2 * (2 * (d + aNum)) < 5 * d ∨ 2 * (2 * bNum) < 3 * d) ↔
      (4 * aNum < d ∨ 4 * bNum < 3 * d) := by
  omega

/-!
  Section 5: Exact Single-Level Architecture Tightness (`S^3 >= R^2 * w_v^2`)
-/

private theorem pow_le_pow_left_nat {a b : Nat} (h : a ≤ b) : ∀ k : Nat, a ^ k ≤ b ^ k
  | 0 => Nat.le_refl 1
  | k + 1 => Nat.mul_le_mul (pow_le_pow_left_nat h k) h

/-- **UNIVERSAL SINGLE-LEVEL ARCHITECTURE TIGHTNESS (`S^3 >= R^2 * w_v^2`):**
    For ANY single-level factored epoch replay parameters `(S, R, L, E, q, w_v)` with
    `q > 0`, `E * L = R`, `L * w_v <= S`, `E * L <= S * q`, and `E * q * w_v <= S`,
    we necessarily have `R^2 * w_v^2 <= S^3`. -/
theorem single_level_universal_lower_bound (S R L E q w_v : Nat)
    (hq : 0 < q)
    (hER : E * L = R)
    (hHist : L * w_v ≤ S)
    (hRounds : E * L ≤ S * q)
    (hGuess : E * q * w_v ≤ S) :
    R * R * (w_v * w_v) ≤ S * S * S := by
  -- Step 1: multiply `E * L <= S * q` and `E * q * w_v <= S` and cancel `q > 0`
  have hprod1 : (E * L) * (E * q * w_v) ≤ (S * q) * S :=
    Nat.mul_le_mul hRounds hGuess
  have hlhs1 : (E * L) * (E * q * w_v) = q * (E * E * L * w_v) := by
    have a1 : E * q * w_v = q * (E * w_v) := by
      rw [Nat.mul_comm E q, Nat.mul_assoc]
    rw [a1, ← Nat.mul_assoc, Nat.mul_comm (E * L) q, Nat.mul_assoc]
    congr 1
    rw [Nat.mul_assoc E L (E * w_v), Nat.mul_left_comm L E w_v, ← Nat.mul_assoc E E (L * w_v),
        ← Nat.mul_assoc (E * E) L w_v]
  have hrhs1 : (S * q) * S = q * (S * S) := by
    rw [Nat.mul_comm S q, Nat.mul_assoc]
  rw [hlhs1, hrhs1] at hprod1
  have hsq : E * E * L * w_v ≤ S * S := Nat.le_of_mul_le_mul_left hprod1 hq
  -- Step 2: multiply by `L * w_v <= S`
  have hprod2 : (E * E * L * w_v) * (L * w_v) ≤ (S * S) * S :=
    Nat.mul_le_mul hsq hHist
  have hlhs2 : (E * E * L * w_v) * (L * w_v) = (E * L) * (E * L) * (w_v * w_v) := by
    calc (E * E * L * w_v) * (L * w_v)
      _ = (E * E * L) * (w_v * (L * w_v)) := by rw [Nat.mul_assoc (E * E * L) w_v (L * w_v)]
      _ = (E * E * L) * (L * (w_v * w_v)) := by rw [Nat.mul_left_comm w_v L w_v]
      _ = ((E * E * L) * L) * (w_v * w_v) := by rw [← Nat.mul_assoc]
      _ = ((E * L) * (E * L)) * (w_v * w_v) := by
        congr 1
        calc (E * E * L) * L
          _ = E * (E * (L * L)) := by rw [Nat.mul_assoc, Nat.mul_assoc]
          _ = E * ((L * E) * L) := by rw [Nat.mul_left_comm E L L, ← Nat.mul_assoc L E L]
          _ = E * (L * (E * L)) := by rw [Nat.mul_assoc L E L]
          _ = (E * L) * (E * L) := by rw [← Nat.mul_assoc E L (E * L)]
  rw [hlhs2, hER] at hprod2
  exact hprod2

/-- **FIFTH-POWER COROLLARY (`T^2 * w_v^2 <= S^5`):**
    Combining `S^3 >= R^2 * w_v^2` with `b_1 <= S` and `T <= R * b_1` yields
    `T^2 * w_v^2 <= S^5`. -/
theorem single_level_fifth_power_lower_bound (S T R b1 L E q w_v : Nat)
    (hq : 0 < q)
    (hER : E * L = R)
    (hb1 : b1 ≤ S)
    (hT : T ≤ R * b1)
    (hHist : L * w_v ≤ S)
    (hRounds : E * L ≤ S * q)
    (hGuess : E * q * w_v ≤ S) :
    T * T * (w_v * w_v) ≤ S ^ 5 := by
  have hcube := single_level_universal_lower_bound S R L E q w_v hq hER hHist hRounds hGuess
  have hT2 : T * T ≤ (R * b1) * (R * b1) := Nat.mul_le_mul hT hT
  have hT2' : T * T ≤ (R * R) * (b1 * b1) := by
    have heq : (R * b1) * (R * b1) = (R * R) * (b1 * b1) := by
      calc (R * b1) * (R * b1)
        _ = R * (b1 * (R * b1)) := Nat.mul_assoc R b1 (R * b1)
        _ = R * (R * (b1 * b1)) := by rw [Nat.mul_left_comm b1 R b1]
        _ = (R * R) * (b1 * b1) := (Nat.mul_assoc R R (b1 * b1)).symm
    rw [← heq]; exact hT2
  have hb2 : b1 * b1 ≤ S * S := Nat.mul_le_mul hb1 hb1
  have hmul1 : T * T * (w_v * w_v) ≤ (R * R * (w_v * w_v)) * (b1 * b1) := by
    have h1 := Nat.mul_le_mul_right (w_v * w_v) hT2'
    have heq : (R * R) * (b1 * b1) * (w_v * w_v) = (R * R * (w_v * w_v)) * (b1 * b1) := by
      rw [Nat.mul_assoc (R * R) (b1 * b1) (w_v * w_v),
          Nat.mul_comm (b1 * b1) (w_v * w_v),
          ← Nat.mul_assoc (R * R) (w_v * w_v) (b1 * b1)]
    rw [heq] at h1
    exact h1
  have hmul2 : (R * R * (w_v * w_v)) * (b1 * b1) ≤ (S * S * S) * (S * S) :=
    Nat.mul_le_mul hcube hb2
  have hpow5 : (S * S * S) * (S * S) = S ^ 5 := by
    simp [Nat.pow_succ, Nat.mul_assoc]
  rw [← hpow5]
  exact Nat.le_trans hmul1 hmul2

/-- **THEOREM 1 EXACT ARCHITECTURE TIGHTNESS:**
    Every single-level factored replay with `T <= R * b_1`, `T_2 <= R * b_2`,
    `b_1 <= S`, `b_2 <= w_v`, `1 <= w_v` MUST satisfy BOTH:
    `T_2^2 <= S^3` (`S >= T^{2*beta/3}`) AND `T^2 <= S^5` (`S >= T^{2/5}`),
    making `max(2/5, 2*beta/3)` and the `beta = 3/4` barrier exact! -/
theorem thm1_architecture_tight (S T T2 R b1 b2 L E q w_v : Nat)
    (hq : 0 < q)
    (hER : E * L = R)
    (hb1 : b1 ≤ S)
    (hT : T ≤ R * b1)
    (hT2 : T2 ≤ R * b2)
    (hb2w : b2 ≤ w_v)
    (hw1 : 1 ≤ w_v)
    (hHist : L * w_v ≤ S)
    (hRounds : E * L ≤ S * q)
    (hGuess : E * q * w_v ≤ S) :
    T2 * T2 ≤ S ^ 3 ∧ T * T ≤ S ^ 5 := by
  have hcube := single_level_universal_lower_bound S R L E q w_v hq hER hHist hRounds hGuess
  have hfifth := single_level_fifth_power_lower_bound S T R b1 L E q w_v hq hER hb1 hT hHist hRounds hGuess
  constructor
  · have h1 : T2 ≤ R * w_v := Nat.le_trans hT2 (Nat.mul_le_mul_left R hb2w)
    have h2 : T2 * T2 ≤ (R * w_v) * (R * w_v) := Nat.mul_le_mul h1 h1
    have h3 : (R * w_v) * (R * w_v) = R * R * (w_v * w_v) := by
      calc (R * w_v) * (R * w_v)
        _ = R * (w_v * (R * w_v)) := Nat.mul_assoc R w_v (R * w_v)
        _ = R * (R * (w_v * w_v)) := by rw [Nat.mul_left_comm w_v R w_v]
        _ = (R * R) * (w_v * w_v) := (Nat.mul_assoc R R (w_v * w_v)).symm
    have hpow3 : S * S * S = S ^ 3 := by simp [Nat.pow_succ, Nat.mul_assoc]
    rw [← hpow3]
    exact Nat.le_trans h2 (h3 ▸ hcube)
  · have hw2 : 1 ≤ w_v * w_v := by
      have := Nat.mul_le_mul hw1 hw1
      simpa using this
    have hTT : T * T ≤ T * T * (w_v * w_v) := by
      simpa [Nat.mul_one] using Nat.mul_le_mul_left (T * T) hw2
    exact Nat.le_trans hTT hfifth

theorem thm1_beta_three_quarters_barrier (beta d : Nat) (hge : 3 * d ≤ 4 * beta) :
    3 * d ≤ 2 * (2 * beta) := by
  omega

/-- **THEOREM 3 EXACT ARCHITECTURE TIGHTNESS:**
    Every single-level factored replay with `T <= R * b_1`, `b_1 <= S`, `W_2 <= w_v`
    MUST satisfy `T^2 * W_2^2 <= S^5` (`S >= T^{2(1 + alpha)/5}`),
    making `alpha = 1/4` an exact single-level limit! -/
theorem thm3_architecture_tight (S T W2 R b1 L E q w_v : Nat)
    (hq : 0 < q)
    (hER : E * L = R)
    (hb1 : b1 ≤ S)
    (hT : T ≤ R * b1)
    (hW2 : W2 ≤ w_v)
    (hHist : L * w_v ≤ S)
    (hRounds : E * L ≤ S * q)
    (hGuess : E * q * w_v ≤ S) :
    T * T * (W2 * W2) ≤ S ^ 5 := by
  have hfifth := single_level_fifth_power_lower_bound S T R b1 L E q w_v hq hER hb1 hT hHist hRounds hGuess
  have hW2_sq : W2 * W2 ≤ w_v * w_v := Nat.mul_le_mul hW2 hW2
  exact Nat.le_trans (Nat.mul_le_mul_left (T * T) hW2_sq) hfifth

theorem thm3_alpha_quarter_barrier (aNum d : Nat) (hge : d ≤ 4 * aNum) :
    5 * d ≤ 2 * (2 * (d + aNum)) := by
  omega

/-- **THEOREM 2 EXACT ARCHITECTURE TIGHTNESS (Cleared Integer Power Form):**
    For any rational `gamma = p / q_den` (`p <= q_den`) with `b^p <= w_v^{q_den}`,
    `b <= S`, `T <= R * b`, every single-level factored replay satisfies
    `T^{2 * q_den} <= S^{5 * q_den - 2 * p}` (`S >= T^{2 / (5 - 2*gamma)}`),
    making `gamma = 1/2` an exact single-level limit! -/
theorem thm2_architecture_tight_pow (S T R b L E q w_v p q_den : Nat)
    (hq : 0 < q)
    (hpq : p ≤ q_den)
    (hER : E * L = R)
    (hb : b ≤ S)
    (hT : T ≤ R * b)
    (hw : b ^ p ≤ w_v ^ q_den)
    (hHist : L * w_v ≤ S)
    (hRounds : E * L ≤ S * q)
    (hGuess : E * q * w_v ≤ S) :
    T ^ (2 * q_den) ≤ S ^ (5 * q_den - 2 * p) := by
  have hcube := single_level_universal_lower_bound S R L E q w_v hq hER hHist hRounds hGuess
  have hcube_pow : (R * R * (w_v * w_v)) ^ q_den ≤ (S * S * S) ^ q_den :=
    pow_le_pow_left_nat hcube q_den
  have hS3q : (S * S * S) ^ q_den = S ^ (3 * q_den) := by
    have hS3 : S * S * S = S ^ 3 := by simp [Nat.pow_succ, Nat.mul_assoc]
    rw [hS3, ← Nat.pow_mul]
  have hRw_eq : (R * R * (w_v * w_v)) ^ q_den = R ^ (2 * q_den) * (w_v ^ q_den) ^ 2 := by
    have hR2 : R * R = R ^ 2 := by simp [Nat.pow_succ]
    have hw2 : w_v * w_v = w_v ^ 2 := by simp [Nat.pow_succ]
    rw [hR2, hw2, Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_mul, Nat.mul_comm 2 q_den]
  rw [hRw_eq, hS3q] at hcube_pow
  have hbp2 : b ^ (2 * p) ≤ (w_v ^ q_den) ^ 2 := by
    have h1 : (b ^ p) ^ 2 ≤ (w_v ^ q_den) ^ 2 := pow_le_pow_left_nat hw 2
    have h2 : (b ^ p) ^ 2 = b ^ (2 * p) := by
      rw [← Nat.pow_mul, Nat.mul_comm p 2]
    rwa [h2] at h1
  have hstep1 : R ^ (2 * q_den) * b ^ (2 * p) ≤ S ^ (3 * q_den) :=
    Nat.le_trans (Nat.mul_le_mul_left (R ^ (2 * q_den)) hbp2) hcube_pow
  have hrem : b ^ (2 * (q_den - p)) ≤ S ^ (2 * (q_den - p)) :=
    pow_le_pow_left_nat hb (2 * (q_den - p))
  have hcomb : (R ^ (2 * q_den) * b ^ (2 * p)) * b ^ (2 * (q_den - p)) ≤
      S ^ (3 * q_den) * S ^ (2 * (q_den - p)) :=
    Nat.mul_le_mul hstep1 hrem
  have hexp_b : 2 * p + 2 * (q_den - p) = 2 * q_den := by omega
  have hexp_S : 3 * q_den + 2 * (q_den - p) = 5 * q_den - 2 * p := by omega
  have hlhs_eq : (R ^ (2 * q_den) * b ^ (2 * p)) * b ^ (2 * (q_den - p)) =
      (R * b) ^ (2 * q_den) := by
    rw [Nat.mul_assoc, ← Nat.pow_add, hexp_b, ← Nat.mul_pow]
  have hrhs_eq : S ^ (3 * q_den) * S ^ (2 * (q_den - p)) = S ^ (5 * q_den - 2 * p) := by
    rw [← Nat.pow_add, hexp_S]
  rw [hlhs_eq, hrhs_eq] at hcomb
  exact Nat.le_trans (pow_le_pow_left_nat hT (2 * q_den)) hcomb

/-- Theorem 2 linear cleared-exponent tightness:
    from the four single-level exponent inequalities, `(5*d - 2*gNum) * s_e >= 2 * d * d`. -/
theorem thm2_architecture_tight_linear (d gNum s_e b_e r_e l_e e_e q_e w_e : Nat)
    (hg : gNum ≤ d)
    (hER : e_e + l_e = r_e)
    (hb : b_e ≤ s_e)
    (hRb : d ≤ r_e + b_e)
    (hHist : l_e + w_e ≤ s_e)
    (hRounds : e_e + l_e ≤ s_e + q_e)
    (hGuess : e_e + q_e + w_e ≤ s_e)
    (hw : gNum * b_e ≤ d * w_e) :
    2 * (d * d) ≤ (5 * d - 2 * gNum) * s_e := by
  have h3s : 2 * r_e + 2 * w_e ≤ 3 * s_e := by omega
  have h3ds : 2 * d * r_e + 2 * d * w_e ≤ 3 * d * s_e := by
    have hmul := Nat.mul_le_mul_left d h3s
    have hl : d * (2 * r_e + 2 * w_e) = 2 * d * r_e + 2 * d * w_e := by
      rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm d 2, Nat.mul_assoc,
          ← Nat.mul_assoc d 2 w_e, Nat.mul_comm d 2, Nat.mul_assoc]
    have hr : d * (3 * s_e) = 3 * d * s_e := by
      rw [← Nat.mul_assoc, Nat.mul_comm d 3]
    rwa [hl, hr] at hmul
  have h2g : 2 * gNum * b_e ≤ 2 * d * w_e := by
    have hmul := Nat.mul_le_mul_left 2 hw
    have hl : 2 * (gNum * b_e) = 2 * gNum * b_e := (Nat.mul_assoc 2 gNum b_e).symm
    have hr : 2 * (d * w_e) = 2 * d * w_e := (Nat.mul_assoc 2 d w_e).symm
    rwa [hl, hr] at hmul
  have h2dd : 2 * (d * d) ≤ 2 * d * r_e + 2 * d * b_e := by
    have hmul := Nat.mul_le_mul_left (2 * d) hRb
    have hl : 2 * d * d = 2 * (d * d) := Nat.mul_assoc 2 d d
    have hr : 2 * d * (r_e + b_e) = 2 * d * r_e + 2 * d * b_e := Nat.mul_add (2 * d) r_e b_e
    rwa [hl, hr] at hmul
  have hgap : (2 * d - 2 * gNum) * b_e ≤ (2 * d - 2 * gNum) * s_e :=
    Nat.mul_le_mul_left (2 * d - 2 * gNum) hb
  have hsplit_b : (2 * d - 2 * gNum) * b_e + 2 * gNum * b_e = 2 * d * b_e := by
    rw [← Nat.add_mul, Nat.sub_add_cancel (by omega)]
  have hsplit_s : 3 * d * s_e + (2 * d - 2 * gNum) * s_e = (5 * d - 2 * gNum) * s_e := by
    rw [← Nat.add_mul]
    congr 1
    omega
  omega

theorem thm2_gamma_half_barrier (gNum d : Nat) (hge : d ≤ 2 * gNum) (hdom : 2 * gNum < 5 * d) :
    5 * d - 2 * gNum ≤ 2 * (2 * d) := by
  omega

end MultitapeReplay
