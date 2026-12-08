-- SPDX-License-Identifier: Apache-2.0
/-!
# Exact Natural-Number Exponent Separation & `Θ(m^4)` Scalar-Count Theorems (`CatalyticT1.Separations`)

Pure `Nat` arithmetic proofs (zero Mathlib, zero `native_decide`, zero `sorry`) certifying:
  1. `m4_r4_sl2_beats_n8b`:
       `log_11 6 < 3/4 < log_13 8 < 30/37 < log_7 5`
       (`prog4reg_m4_sl2_t6_x11` beats Stage N8-B `prog8_d2_x13` and Donahue `prog5_x7`!)
  2. `m4_r5_beats_vinc_m6_and_n8b`:
       `log_13 6 < 7/10 < log_19 8 < 17/24 < log_7 4 < 3/4 < log_13 8`
       (`prog5reg_m4_sl3_t6_x13` & `prog5reg_m4_par_t6_x13` at `Θ(m^4)` scalars beat BOTH
        Stage N8-B's `Θ(m^4)` record AND Vinciguerra's `Θ(m^6)` record!)
  3. `m4_r5_par_t8_world_record`:
       `log_23 8 < 2/3 < log_13 6 < 7/10 < log_7 4 < 3/4 < log_13 8`
       (`prog5reg_m4_par_t8_x23` at `3/2 m^4 + 9/2 m^2` scalars breaks the `2/3` barrier,
        beating Stage N9-B's `Θ(m^6)` record `log_13 6` AND Stage N8-B's `Θ(m^4)` record `log_13 8`!)
  4. `m4_r6_par_t7_separation`:
       `log_21 7 < 9/14 < log_23 8 < 2/3`
  5. `m4_scalar_count_beats_vinc_m6`:
       Exact `Nat` scalar-count inequalities (multiplied by 6 to clear fractions, matching
       Vinciguerra Thm. 5.2 homogeneous lifting `2m^2 + ∑ C(m^2 + w_i - 1, w_i)`):
         - `wt = (1, 1, 1, 2)` (`1/2 m^4 + 11/2 m^2`) uses STRICTLY FEWER scalars than
           Vinciguerra's `r = 4, wt = (1, 2, 3)` (`1/6 m^6 + m^4 + 23/6 m^2`) for ALL `m ≥ 2`!
         - `wt = (1, 2, 2, 2)` (`3/2 m^4 + 9/2 m^2`) uses STRICTLY FEWER scalars than
           Vinciguerra's `r = 4, wt = (1, 2, 3)` for ALL `m ≥ 3` (and exact tie at `m = 2`)!
         - `wt = (1, 2, 2, 2, 2)` (`2 m^4 + 5 m^2`) uses STRICTLY FEWER scalars than
           Vinciguerra's `r = 4, wt = (1, 2, 3)` for ALL `m ≥ 3`!
-/

namespace CatalyticT1

/-- `log_11 6 < 3/4 < log_13 8 < 30/37 < log_7 5`. -/
theorem m4_r4_sl2_beats_n8b :
    (6 ^ 4 < 11 ^ 3) ∧ (13 ^ 3 < 8 ^ 4) ∧
    (8 ^ 37 < 13 ^ 30) ∧ (7 ^ 30 < 5 ^ 37) := by
  decide

/--
**Stage N10-T1 `(1/2 m^4)`-Leading Matrix-Powering World Record Beat (`prog5reg_m4_sl3_t6_x13`):**
  * `6 ^ 10 < 13 ^ 7`  (`log_13 6 < 7/10 = 0.70`)
  * `19 ^ 7 < 8 ^ 10`  (`7/10 < log_19 8`)
  * `8 ^ 24 < 19 ^ 17` and `7 ^ 17 < 4 ^ 24` (`log_19 8 < 17/24 < log_7 4`)
  * `4 ^ 4 < 7 ^ 3` and `13 ^ 3 < 8 ^ 4` (`log_7 4 < 3/4 < log_13 8`)
-/
theorem m4_r5_beats_vinc_m6_and_n8b :
    (6 ^ 10 < 13 ^ 7) ∧ (19 ^ 7 < 8 ^ 10) ∧
    (8 ^ 24 < 19 ^ 17) ∧ (7 ^ 17 < 4 ^ 24) ∧
    (4 ^ 4 < 7 ^ 3) ∧ (13 ^ 3 < 8 ^ 4) := by
  decide

/--
**Stage N10-T1 `Θ(m^4)` All-Time Matrix-Powering World Record Beat (`prog5reg_m4_par_t8_x23`):**
  * `8 ^ 3 < 23 ^ 2`  (`log_23 8 < 2/3`!)
  * `13 ^ 2 < 6 ^ 3`  (`2/3 < log_13 6`, strictly beating Stage N9-B's `Θ(m^6)` record!)
  * `6 ^ 10 < 13 ^ 7` and `7 ^ 7 < 4 ^ 10` (`log_13 6 < 7/10 < log_7 4`)
  * `4 ^ 4 < 7 ^ 3` and `13 ^ 3 < 8 ^ 4` (`log_7 4 < 3/4 < log_13 8`, beating Stage N8-B!)
-/
theorem m4_r5_par_t8_world_record :
    (8 ^ 3 < 23 ^ 2) ∧ (13 ^ 2 < 6 ^ 3) ∧
    (6 ^ 10 < 13 ^ 7) ∧ (7 ^ 7 < 4 ^ 10) ∧
    (4 ^ 4 < 7 ^ 3) ∧ (13 ^ 3 < 8 ^ 4) := by
  decide

/-- `r = 6, t = 7` parallel `Θ(m^4)` separation: `log_21 7 < 9/14 < log_23 8 < 2/3`. -/
theorem m4_r6_par_t7_separation :
    (7 ^ 14 < 21 ^ 9) ∧ (23 ^ 9 < 8 ^ 14) ∧ (8 ^ 3 < 23 ^ 2) := by
  decide

/--
**Exact Vinciguerra Thm. 5.2 Matrix-Lift Scalar Register Count Comparison (× 6 to stay in `Nat`):**
Let `S_vinc_6 m = m^6 + 6*m^4 + 23*m^2` be `6 × (2m^2 + m^2 + C(m^2+1,2) + C(m^2+2,3))` for `wt = (1,2,3)`.
  1. `wt = (1, 1, 1, 2)`: `6 × (1/2 m^4 + 11/2 m^2) = 3*m^4 + 33*m^2 < S_vinc_6 m` for ALL `m ≥ 2`.
  2. `wt = (1, 2, 2, 2)`: `6 × (3/2 m^4 + 9/2 m^2)  = 9*m^4 + 27*m^2 < S_vinc_6 m` for ALL `m ≥ 3`
     (and exact equality `252 = 252` at `m = 2`).
  3. `wt = (1, 2, 2, 2, 2)`: `6 × (2 m^4 + 5 m^2) = 12*m^4 + 30*m^2 < S_vinc_6 m` for ALL `m ≥ 3`.
-/
theorem m4_scalar_count_beats_vinc_m6 :
    (∀ m : Nat, 2 ≤ m → 3 * m ^ 4 + 33 * m ^ 2 < m ^ 6 + 6 * m ^ 4 + 23 * m ^ 2) ∧
    (9 * 2 ^ 4 + 27 * 2 ^ 2 = 2 ^ 6 + 6 * 2 ^ 4 + 23 * 2 ^ 2) ∧
    (∀ m : Nat, 3 ≤ m → 9 * m ^ 4 + 27 * m ^ 2 < m ^ 6 + 6 * m ^ 4 + 23 * m ^ 2) ∧
    (∀ m : Nat, 3 ≤ m → 12 * m ^ 4 + 30 * m ^ 2 < m ^ 6 + 6 * m ^ 4 + 23 * m ^ 2) := by
  refine ⟨?_, by decide, ?_, ?_⟩
  · intro m hm
    have hm2 : 4 ≤ m ^ 2 := by
      have := Nat.mul_le_mul hm hm
      simpa [Nat.pow_succ] using this
    have hm4 : 16 ≤ m ^ 4 := by
      have := Nat.mul_le_mul hm2 hm2
      simpa [Nat.pow_succ, Nat.mul_assoc] using this
    have hpow : m ^ 6 = m ^ 4 * m ^ 2 := by
      rw [← Nat.pow_add]
    have h4 : m ^ 4 = m ^ 2 * m ^ 2 := by
      rw [← Nat.pow_add]
    have h1 : 10 < m ^ 4 + 3 * m ^ 2 := by omega
    have hm2pos : 0 < m ^ 2 := by omega
    have h2 : 10 * m ^ 2 < (m ^ 4 + 3 * m ^ 2) * m ^ 2 := Nat.mul_lt_mul_of_pos_right h1 hm2pos
    rw [Nat.add_mul, ← hpow, Nat.mul_assoc, ← h4] at h2
    omega
  · intro m hm
    have hm2 : 9 ≤ m ^ 2 := by
      have := Nat.mul_le_mul hm hm
      simpa [Nat.pow_succ] using this
    have h4 : m ^ 4 = m ^ 2 * m ^ 2 := by
      rw [← Nat.pow_add]
    have hpow : m ^ 6 = m ^ 4 * m ^ 2 := by
      rw [← Nat.pow_add]
    have h3m2 : 3 * m ^ 2 + 4 < m ^ 4 := by
      have h9 : 9 * m ^ 2 ≤ m ^ 4 := by
        rw [h4]
        exact Nat.mul_le_mul_right (m ^ 2) hm2
      omega
    have hm2pos : 0 < m ^ 2 := by omega
    have h2 : (3 * m ^ 2 + 4) * m ^ 2 < m ^ 4 * m ^ 2 := Nat.mul_lt_mul_of_pos_right h3m2 hm2pos
    rw [Nat.add_mul, Nat.mul_assoc, ← h4, ← hpow] at h2
    omega
  · intro m hm
    have hm2 : 9 ≤ m ^ 2 := by
      have := Nat.mul_le_mul hm hm
      simpa [Nat.pow_succ] using this
    have h4 : m ^ 4 = m ^ 2 * m ^ 2 := by
      rw [← Nat.pow_add]
    have hpow : m ^ 6 = m ^ 4 * m ^ 2 := by
      rw [← Nat.pow_add]
    have h6m2 : 6 * m ^ 2 + 7 < m ^ 4 := by
      have h9 : 9 * m ^ 2 ≤ m ^ 4 := by
        rw [h4]
        exact Nat.mul_le_mul_right (m ^ 2) hm2
      omega
    have hm2pos : 0 < m ^ 2 := by omega
    have h2 : (6 * m ^ 2 + 7) * m ^ 2 < m ^ 4 * m ^ 2 := Nat.mul_lt_mul_of_pos_right h6m2 hm2pos
    rw [Nat.add_mul, Nat.mul_assoc, ← h4, ← hpow] at h2
    omega

end CatalyticT1
