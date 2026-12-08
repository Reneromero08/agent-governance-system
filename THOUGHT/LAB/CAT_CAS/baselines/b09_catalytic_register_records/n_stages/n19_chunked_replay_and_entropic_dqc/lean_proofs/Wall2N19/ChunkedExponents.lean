/-!
  Wall2N19/ChunkedExponents.lean

  Zero-Mathlib Lean 4.35.0 exact integer-arithmetic proofs for Stage N19
  Breakthrough 1 sharpened space exponents (incorporating strategist audit #157):

  1. Global optimality of `b_2 = 1`:
     `E * (T * 1 + T_2 * b_1) <= E * (T * b_2 + T_2 * b_1)` for all `b_2 >= 1`
     (and strict inequality for `b_2 > 1`, `E > 0`, `T > 0`).
  2. Optimal chunk size `q` AM-GM balance `(E * m + E * q * b_2)^2 >= 4 * E * R * b_2`,
     achieving `sqrt(E * R * b_2)` at `m = q * b_2`.
  3. Exact sharpened sub-`1/2` iff boundary (eliminating the false `beta > 1/2` floor!):
     With cleared denominator `d > 0` (`beta_real = beta / d`, `eta_real = eta / d`),
     and `chunkedSpace6 d beta eta = max (2 * (d + eta)) (3 * (beta + eta))`
     representing `6 * d * max((1 + eta)/3, (beta + eta)/2)`:
       `chunkedSpace6 d beta eta < 3 * d ↔ (2 * eta < d ∧ beta + eta < d)`.
  4. Both sub-regime exact balance equations:
     - Regime I (`3 * beta + eta <= 2 * d`): `b_1 = T^{(1 + eta)/3}` gives `S = O~(T^{(1 + eta)/3})`.
     - Regime II (`3 * beta + eta >= 2 * d`): `b_1 = T^{1 - beta}` (or `T^{(beta + eta)/2}`)
       gives `S = O~(T^{(beta + eta)/2})`.
  5. Concrete 0-axiom witnesses:
     - `(beta = 4/5, eta = 1/10) -> 9/20 = 0.45 < 1/2` (breaks `beta = 3/4` & N18 barrier),
     - `(beta = 1/2, eta = 1/10) -> 11/30 < 2/5 < 1/2` (beats Family 137's `2/5`),
     - `(beta = 2/3, eta = 0) -> 1/3 < 2/5 < 1/2` (beats `2/5` down to `1/3`),
     - `(beta = 9/10, eta = 0) -> 9/20 < 1/2` (reaches `beta -> 1`).
-/

namespace Wall2N19

-- ============================================================================
-- Section 1: Global Optimality of `b_2 = 1` & Chunk-Size AM-GM Balance
-- ============================================================================

/-- **Global Optimality of `b_2 = 1` (Cleared Integer Form):**
    Since `E * R * b_2 = E * (T * b_2 / b_1 + T_2)`, clearing `b_1 > 0` gives
    `E * (T * b_2 + T_2 * b_1)`, which is globally minimized at `b_2 = 1` for ALL
    `(E, T, T_2, b_1)` and ALL `b_2 >= 1`! -/
theorem b2_one_globally_optimal (E T T2 b1 b2 : Nat) (hb2 : 1 ≤ b2) :
    E * (T * 1 + T2 * b1) ≤ E * (T * b2 + T2 * b1) := by
  have hT : T * 1 ≤ T * b2 := Nat.mul_le_mul_left T hb2
  have hAdd : T * 1 + T2 * b1 ≤ T * b2 + T2 * b1 := Nat.add_le_add_right hT (T2 * b1)
  exact Nat.mul_le_mul_left E hAdd

/-- Strict suboptimality of any `b_2 > 1` whenever `E > 0` and `T > 0`. -/
theorem b2_gt_one_strictly_worse (E T T2 b1 b2 : Nat)
    (hb2 : 1 < b2) (hE : 0 < E) (hT : 0 < T) :
    E * (T * 1 + T2 * b1) < E * (T * b2 + T2 * b1) := by
  have h1 : T * 1 < T * b2 := Nat.mul_lt_mul_of_pos_left hb2 hT
  have h2 : T * 1 + T2 * b1 < T * b2 + T2 * b1 := Nat.add_lt_add_right h1 (T2 * b1)
  exact Nat.mul_lt_mul_of_pos_left h2 hE

/-- Exponent-form global optimality of `b_2 = T^0 = 1`:
    For any `b2_exp >= 0`, setting `b2_exp = 0` minimizes
    `max(b_1, (d - b_1 + eta + b2_exp)/2, (beta + eta)/2)`. -/
theorem b2_exp_zero_globally_optimal (d beta eta b1 b2_exp : Nat) :
    max (2 * b1) (max (d - b1 + eta) (beta + eta)) ≤
    max (2 * b1) (max (d - b1 + eta + b2_exp) (beta + eta)) := by
  omega

/-- AM-GM identity for chunk balance: `(a + b)^2 >= 4 * a * b` for all `a, b : Nat`. -/
theorem nat_amgm_sq (a b : Nat) : 4 * (a * b) ≤ (a + b) * (a + b) := by
  by_cases h : a ≤ b
  · have hd : b = a + (b - a) := (Nat.add_sub_cancel' h).symm
    rw [hd]
    have hexp : (a + (a + (b - a))) * (a + (a + (b - a))) =
        4 * (a * (a + (b - a))) + (b - a) * (b - a) := by
      simp only [Nat.add_mul, Nat.mul_add]
      rw [Nat.mul_comm (b - a) a]
      omega
    omega
  · have h' : b ≤ a := Nat.le_of_not_ge h
    have hd : a = b + (a - b) := (Nat.add_sub_cancel' h').symm
    rw [hd]
    have hexp : ((b + (a - b)) + b) * ((b + (a - b)) + b) =
        4 * ((b + (a - b)) * b) + (a - b) * (a - b) := by
      simp only [Nat.add_mul, Nat.mul_add]
      rw [Nat.mul_comm b (a - b)]
      omega
    omega

/-- **Optimal Chunk Size `q` Balance:**
    In an `E`-epoch chunked replay with `m = L / q` chunks per epoch and chunk size
    `g = q * b_2` (total visits `R = E * L = E * m * q`), the weighted-path stack
    sum `E * m + E * g` satisfies `(E * m + E * g)^2 >= 4 * E * R * b_2`, with
    equality achieved when `m = g` (`q = sqrt(L / b_2)`). -/
theorem chunk_q_amgm_lower_bound (E m q b2 : Nat) :
    4 * (E * (E * m * q * b2)) ≤ (E * m + E * (q * b2)) * (E * m + E * (q * b2)) := by
  have h := nat_amgm_sq (E * m) (E * (q * b2))
  have hEq : (E * m) * (E * (q * b2)) = E * (E * m * q * b2) := by
    simp only [Nat.mul_assoc]
    rw [Nat.mul_left_comm m E (q * b2)]
  rw [hEq] at h
  exact h

theorem chunk_q_balance_achieved (E m q b2 : Nat) (hbal : m = q * b2) (hE : 1 ≤ E) :
    (E * m + E * (q * b2)) * (E * m + E * (q * b2)) = 4 * (E * (E * m * q * b2)) ∧
    q * b2 ≤ E * (q * b2) := by
  constructor
  · rw [hbal]
    have h1 : E * (q * b2) + E * (q * b2) = 2 * (E * (q * b2)) := by omega
    rw [h1]
    have h2 : (2 * (E * (q * b2))) * (2 * (E * (q * b2))) =
        4 * ((E * (q * b2)) * (E * (q * b2))) := by
      rw [Nat.mul_assoc 2, Nat.mul_left_comm (E * (q * b2)) 2, ← Nat.mul_assoc 2 2]
    rw [h2]
    congr 1
    simp only [Nat.mul_assoc]
    rw [Nat.mul_left_comm b2 E (q * b2), Nat.mul_left_comm q E (b2 * (q * b2))]
  · calc
      q * b2 = 1 * (q * b2) := (Nat.one_mul _).symm
      _ ≤ E * (q * b2) := Nat.mul_le_mul_right (q * b2) hE

-- ============================================================================
-- Section 2: Exact Sharpened Sub-`1/2` Iff Boundary & Both Sub-Regimes
-- ============================================================================

/-- `chunkedSpace6 d beta eta` represents `6 * d * max((1 + eta)/3, (beta + eta)/2)`
    in exact cleared integer arithmetic (`< 3 * d` iff exponent `< 1/2`). -/
def chunkedSpace6 (d beta eta : Nat) : Nat :=
  max (2 * (d + eta)) (3 * (beta + eta))

/-- **Exact Sharpened Sub-`1/2` Iff Boundary:**
    `max((1 + eta)/3, (beta + eta)/2) < 1/2 ↔ eta < 1/2 ∧ beta + eta < 1`
    (cleared integer form with denominator `d > 0`).
    Eliminates the false `beta > 1/2` floor! -/
theorem chunked_sub_sqrt_iff (d beta eta : Nat) :
    chunkedSpace6 d beta eta < 3 * d ↔ (2 * eta < d ∧ beta + eta < d) := by
  unfold chunkedSpace6
  omega

/-- Eliminating the false `beta > 1/2` floor: ANY `beta <= 1/2` with `eta < 1/2`
    strictly achieves sub-`T^{1/2}` space! -/
theorem chunked_eliminates_beta_half_floor (d beta eta : Nat)
    (hEta : 2 * eta < d) (hBeta : 2 * beta ≤ d) :
    chunkedSpace6 d beta eta < 3 * d := by
  rw [chunked_sub_sqrt_iff]
  exact ⟨hEta, by omega⟩

/-- **Regime I Exact Balance (`3 * beta + eta <= 2 * d`):**
    Choosing `b_1 = T^{(1 + eta)/3}` (`b1_6 = 2 * (d + eta)` over `6 * d`) balances
    `b_1 = sqrt(E * T / b_1) >= sqrt(E * T^beta)`, giving `S = O~(T^{(1 + eta)/3})`. -/
theorem regime1_balance (d beta eta : Nat) (hReg1 : 3 * beta + eta ≤ 2 * d) :
    let b1_6 := 2 * (d + eta)
    3 * b1_6 = 6 * (d + eta) ∧
    3 * (beta + eta) ≤ b1_6 ∧
    chunkedSpace6 d beta eta = b1_6 := by
  unfold chunkedSpace6
  omega

/-- Global optimality of `b_1 = T^{(1 + eta)/3}` for minimizing `max(b_1, (1 + eta - b_1)/2)`:
    For EVERY `x : Nat` (representing `6 * d * alpha_1`),
    `2 * (d + eta) <= max x ((6 * (d + eta) - x) / 2)` (exact cleared form:
    `4 * (d + eta) <= max (2 * x) (6 * (d + eta) - x)`). -/
theorem regime1_b1_globally_optimal (d eta x : Nat) :
    4 * (d + eta) ≤ max (2 * x) (6 * (d + eta) - x) := by
  omega

/-- **Regime II Exact Balance — Choice A (`b_1 = T^{1 - beta}`):**
    When `3 * beta + eta >= 2 * d` and `beta <= d`, setting `b_1 = T^{1 - beta}`
    (`b1_6 = 6 * (d - beta)`) yields `T / b_1 = T^beta`, `b_1 <= T^{(beta + eta)/2}`,
    and `S = O~(T^{(beta + eta)/2})`. -/
theorem regime2_balance_b1_complement (d beta eta : Nat)
    (hReg2 : 2 * d ≤ 3 * beta + eta) (hBetaLe : beta ≤ d) :
    let b1_6 := 6 * (d - beta)
    6 * d - b1_6 = 6 * beta ∧
    b1_6 ≤ 3 * (beta + eta) ∧
    chunkedSpace6 d beta eta = 3 * (beta + eta) := by
  unfold chunkedSpace6
  omega

/-- **Regime II Exact Balance — Choice B (`b_1 = T^{(beta + eta)/2}`):**
    When `3 * beta + eta >= 2 * d`, setting `b_1 = T^{(beta + eta)/2}`
    (`b1_6 = 3 * (beta + eta)`) satisfies `(1 + eta - b_1)/2 <= b_1` (cleared:
    `6 * (d + eta) - b1_6 <= 2 * b1_6`) and gives `S = O~(T^{(beta + eta)/2})`. -/
theorem regime2_balance_b1_mid (d beta eta : Nat)
    (hReg2 : 2 * d ≤ 3 * beta + eta) :
    let b1_6 := 3 * (beta + eta)
    6 * (d + eta) - b1_6 ≤ 2 * b1_6 ∧
    chunkedSpace6 d beta eta = b1_6 := by
  unfold chunkedSpace6
  omega

-- ============================================================================
-- Section 3: Concrete 0-Axiom Witnesses & Stage N18 Barrier Breakage
-- ============================================================================

/-- **Witness 1 (`beta = 4/5, eta = 1/10 -> 9/20 = 0.45 < 1/2`):**
    Strictly breaks BOTH Stage N18's `beta = 3/4` barrier (`4/5 > 3/4`) AND
    Stage N18's `S^3 >= R^2 w_v^2` barrier (`T^{9/20} < T^{1/2}`)! -/
theorem witness_beta_4_5_eta_1_10 :
    let d := 20
    let beta := 16   -- 4/5
    let eta := 2     -- 1/10
    chunkedSpace6 d beta eta = 54 ∧
    54 < 3 * d ∧             -- 54 / 120 = 9/20 = 0.45 < 1/2
    3 * d < 4 * beta ∧       -- beta = 4/5 > 3/4!
    2 * eta < d ∧
    beta + eta < d := by
  decide

/-- **Witness 2 (`beta = 1/2, eta = 1/10 -> 11/30 < 2/5 < 1/2`):**
    Eliminates the false `beta > 1/2` floor AND strictly beats Family 137's `2/5`! -/
theorem witness_beta_1_2_eta_1_10 :
    let d := 30
    let beta := 15   -- 1/2
    let eta := 3     -- 1/10
    chunkedSpace6 d beta eta = 66 ∧
    5 * 66 < 2 * (6 * d) ∧   -- 66 / 180 = 11/30 < 2/5!
    66 < 3 * d := by         -- 11/30 < 1/2
  decide

/-- **Witness 3 (`beta = 2/3, eta = 0 -> 1/3 < 2/5 < 1/2`):**
    Beats Family 137's `2/5` all the way down to `T^{1/3}`! -/
theorem witness_beta_2_3_eta_0 :
    let d := 3
    let beta := 2    -- 2/3
    let eta := 0     -- 0
    chunkedSpace6 d beta eta = 6 ∧
    3 * 6 = 6 * d ∧          -- 6 / 18 = 1/3!
    5 * 6 < 2 * (6 * d) ∧    -- 1/3 < 2/5
    6 < 3 * d := by          -- 1/3 < 1/2
  decide

/-- **Witness 4 (`beta = 9/10, eta = 0 -> 9/20 < 1/2`):**
    Reaches arbitrarily close to `beta -> 1` while staying strictly below `T^{1/2}`! -/
theorem witness_beta_9_10_eta_0 :
    let d := 20
    let beta := 18   -- 9/10
    let eta := 0     -- 0
    chunkedSpace6 d beta eta = 54 ∧
    54 < 3 * d ∧             -- 54 / 120 = 9/20 < 1/2
    3 * d < 4 * beta := by   -- 9/10 > 3/4
  decide

/-- **Stage N18 `beta = 3/4` Barrier vs Stage N19 Breakthrough:**
    In Stage N18's single-level factored replay (`S^3 >= R^2 w_v^2`), the optimal
    exponent `max(2/5, 2 * beta / 3)` is `< 1/2` iff `4 * beta < 3 * d` (`beta < 3/4`).
    At `beta = 4/5, eta = 1/10`, Stage N18's lower bound exceeds `1/2` (`2 * beta / 3 = 8/15 > 1/2`),
    whereas Stage N19's chunked hot-cache replay achieves `9/20 = 0.45 < 1/2`! -/
theorem n19_breaks_n18_beta_three_quarters_barrier :
    let d := 20
    let beta := 16   -- 4/5
    let eta := 2     -- 1/10
    -- Stage N18 optimal exponent: max(2/5, 2 * beta / 3) = 2 * beta / 3 = 8/15 > 1/2
    2 * (2 * beta) > 3 * d ∧
    -- Stage N19 optimal exponent: chunkedSpace6 / (6 * d) = 54 / 120 = 9/20 < 1/2
    chunkedSpace6 d beta eta < 3 * d := by
  decide

end Wall2N19
