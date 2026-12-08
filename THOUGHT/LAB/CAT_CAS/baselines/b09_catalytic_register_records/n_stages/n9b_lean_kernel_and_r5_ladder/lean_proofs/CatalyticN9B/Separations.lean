-- SPDX-License-Identifier: Apache-2.0
/-!
# Exact Natural-Number Exponent Separation, Optimality, & Slope-Obstruction Theorems

Pure `Nat` arithmetic proofs (zero Mathlib, zero `native_decide`, zero `sorry`) certifying:
  1. `r4_t6_world_record_beat`:
       `log_13 6 < 7/10 < log_19 8 < 17/24 < log_7 4`
       (Stage N9-B `prog4reg_t6_x13` beats BOTH Stage N8-B `prog4reg_t8_x19` AND Vinciguerra Thm. 2.3!)
     and `log_13 6 < 58/83 < log_10 5`.
  2. `r4_slope3_global_optimality`:
       `t = 6` is the UNIQUE global integer minimizer of `log_{3t - 5} t` across ALL `t ≥ 4`.
  3. `r4_world_record_beat` & `r4_slope3_ge8_optimality`:
       Stage N8-B `prog4reg_t8_x19` separation and `t ≥ 8` global optimality.
  4. `matrix_pow_m4_world_record_beat`:
       Stage N8-B `prog8_d2_x13` (`Θ(m^4)`-scalar matrix powering) beats Donahue `prog5_x7`.
  5. `r5_slope4_ge6_obstruction`:
       For EVERY integer `t ≥ 6`, `log_9 4 < 12/19 < log_{4t - 7} t`
       (proving `t = 5` is the ONLY point on the `r = 5` slope-4 family below Vinciguerra's `log_9 4`).
  6. `r6_slope5_ge5_obstruction`:
       For EVERY integer `t ≥ 5`, `log_11 4 < 11/19 < log_{5t - 9} t`
       (proving Vinciguerra's `t = 4` is ALREADY the unique global integer minimizer of the `r = 6` slope-5 family!).
-/

namespace CatalyticN9B

private theorem nat_pow_le_pow_left {a b : Nat} (h : a ≤ b) : ∀ n : Nat, a ^ n ≤ b ^ n
  | 0 => Nat.le_refl 1
  | n + 1 => by
    simp only [Nat.pow_succ]
    exact Nat.mul_le_mul (nat_pow_le_pow_left h n) h

private theorem nat_mul_pow (a b : Nat) : ∀ n : Nat, (a * b) ^ n = a ^ n * b ^ n
  | 0 => rfl
  | n + 1 => by
    simp only [Nat.pow_succ, nat_mul_pow a b n]
    calc
      a ^ n * b ^ n * (a * b) = a ^ n * (b ^ n * a * b) := by
        rw [Nat.mul_assoc, ← Nat.mul_assoc (b ^ n) a b]
      _ = a ^ n * (a * b ^ n * b) := by rw [Nat.mul_comm (b ^ n) a]
      _ = (a ^ n * a) * (b ^ n * b) := by rw [Nat.mul_assoc, Nat.mul_assoc]

/--
**Stage N9-B All-Time `r = 4` World Record Beat (`prog4reg_t6_x13`):**
  * `6 ^ 10 < 13 ^ 7`  (`log_13 6 < 7/10 = 0.70`)
  * `19 ^ 7 < 8 ^ 10`  (`7/10 < log_19 8`, strictly beating Stage N8-B!)
  * `8 ^ 24 < 19 ^ 17` and `7 ^ 17 < 4 ^ 24` (`log_19 8 < 17/24 < log_7 4`, Vinciguerra Thm. 2.3)
  * `6 ^ 83 < 13 ^ 58` and `10 ^ 58 < 5 ^ 83` (`log_13 6 < 58/83 < log_10 5`)
-/
theorem r4_t6_world_record_beat :
    (6 ^ 10 < 13 ^ 7) ∧ (19 ^ 7 < 8 ^ 10) ∧
    (8 ^ 24 < 19 ^ 17) ∧ (7 ^ 17 < 4 ^ 24) ∧
    (6 ^ 83 < 13 ^ 58) ∧ (10 ^ 58 < 5 ^ 83) := by
  decide

/--
**Global Integer Optimality of `t = 6` on the ENTIRE `r = 4` Slope-3 Family `d(t) = 3t - 5` (`t ≥ 4`):**
Certifies `log_13 6 < 58/83 < log_{3t - 5} t` for EVERY integer `t ≥ 4` with `t ≠ 6`:
  1. `6 ^ 83 < 13 ^ 58`, and
  2. `∀ t : Nat, 4 ≤ t → t ≠ 6 → (3 * t - 5) ^ 58 < t ^ 83`.
-/
theorem r4_slope3_global_optimality :
    (6 ^ 83 < 13 ^ 58) ∧
    (∀ t : Nat, 4 ≤ t → t ≠ 6 → (3 * t - 5) ^ 58 < t ^ 83) := by
  refine ⟨by decide, ?_⟩
  intro t ht4 ht6
  by_cases hlt : t < 13
  · have hcases :
        t = 4 ∨ t = 5 ∨ t = 7 ∨ t = 8 ∨ t = 9 ∨ t = 10 ∨ t = 11 ∨ t = 12 := by omega
    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  · have ht13 : 13 ≤ t := by omega
    have h1 : (3 * t - 5) ^ 58 ≤ (3 * t) ^ 58 := nat_pow_le_pow_left (by omega) 58
    have h2 : (3 * t) ^ 58 = 3 ^ 58 * t ^ 58 := nat_mul_pow 3 t 58
    have h3 : 3 ^ 58 < 13 ^ 25 := by decide
    have h4 : 13 ^ 25 ≤ t ^ 25 := nat_pow_le_pow_left ht13 25
    have h5 : 0 < t ^ 58 := Nat.pow_pos (by omega)
    have h6 : 3 ^ 58 * t ^ 58 < t ^ 25 * t ^ 58 :=
      Nat.mul_lt_mul_of_pos_right (Nat.lt_of_lt_of_le h3 h4) h5
    have h7 : t ^ 25 * t ^ 58 = t ^ 83 := (Nat.pow_add t 25 58).symm
    exact Nat.lt_of_le_of_lt h1 (by rw [h2, ← h7]; exact h6)

/-- Stage N8-B `r = 4` World Record #1 separation (`log_19 8 < 17/24 < log_7 4`). -/
theorem r4_world_record_beat :
    (8 ^ 24 < 19 ^ 17) ∧ (7 ^ 17 < 4 ^ 24) ∧
    (25 ^ 17 < 10 ^ 24) ∧ (15 ^ 17 < 7 ^ 24) := by
  decide

/-- Stage N8-B global optimality of `t = 8` for `t ≥ 8` on `3t - 5`. -/
theorem r4_slope3_ge8_optimality :
    (8 ^ 24 < 19 ^ 17) ∧
    (∀ t : Nat, 9 ≤ t → (3 * t - 5) ^ 17 < t ^ 24) := by
  refine ⟨by decide, ?_⟩
  intro t ht9
  by_cases hlt : t < 15
  · have hcases : t = 9 ∨ t = 10 ∨ t = 11 ∨ t = 12 ∨ t = 13 ∨ t = 14 := by omega
    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  · have ht15 : 15 ≤ t := by omega
    have h1 : (3 * t - 5) ^ 17 ≤ (3 * t) ^ 17 := nat_pow_le_pow_left (by omega) 17
    have h2 : (3 * t) ^ 17 = 3 ^ 17 * t ^ 17 := nat_mul_pow 3 t 17
    have h3 : 3 ^ 17 < 15 ^ 7 := by decide
    have h4 : 15 ^ 7 ≤ t ^ 7 := nat_pow_le_pow_left ht15 7
    have h5 : 0 < t ^ 17 := Nat.pow_pos (by omega)
    have h6 : 3 ^ 17 * t ^ 17 < t ^ 7 * t ^ 17 :=
      Nat.mul_lt_mul_of_pos_right (Nat.lt_of_lt_of_le h3 h4) h5
    have h7 : t ^ 7 * t ^ 17 = t ^ 24 := (Nat.pow_add t 7 17).symm
    exact Nat.lt_of_le_of_lt h1 (by rw [h2, ← h7]; exact h6)

/-- Stage N8-B World Record #2 (`Θ(m^4)` matrix powering): `log_13 8 < 30/37 < log_7 5`. -/
theorem matrix_pow_m4_world_record_beat :
    (8 ^ 37 < 13 ^ 30) ∧ (7 ^ 30 < 5 ^ 37) := by
  decide

/--
**`r = 5` Slope-4 Obstruction for ALL `t ≥ 6` (`N = 4t - 7`):**
Via rational separator `12 / 19 = 0.6315789...`, certifies:
  `log_9 4 < 12 / 19 < log_{4t - 7} t` for EVERY integer `t ≥ 6`!
  1. `4 ^ 19 < 9 ^ 12` (`log_9 4 < 12/19`), and
  2. `∀ t : Nat, 6 ≤ t → (4 * t - 7) ^ 12 < t ^ 19` (`12/19 < log_{4t - 7} t`).
Hence `t = 5` (`N = 13`) is the ONLY integer on the `r = 5` slope-4 law that beats Vinciguerra's `log_9 4`.
-/
theorem r5_slope4_ge6_obstruction :
    (4 ^ 19 < 9 ^ 12) ∧
    (∀ t : Nat, 6 ≤ t → (4 * t - 7) ^ 12 < t ^ 19) := by
  refine ⟨by decide, ?_⟩
  intro t ht6
  by_cases hlt : t < 11
  · have hcases : t = 6 ∨ t = 7 ∨ t = 8 ∨ t = 9 ∨ t = 10 := by omega
    rcases hcases with rfl | rfl | rfl | rfl | rfl <;> decide
  · have ht11 : 11 ≤ t := by omega
    have h1 : (4 * t - 7) ^ 12 ≤ (4 * t) ^ 12 := nat_pow_le_pow_left (by omega) 12
    have h2 : (4 * t) ^ 12 = 4 ^ 12 * t ^ 12 := nat_mul_pow 4 t 12
    have h3 : 4 ^ 12 < 11 ^ 7 := by decide
    have h4 : 11 ^ 7 ≤ t ^ 7 := nat_pow_le_pow_left ht11 7
    have h5 : 0 < t ^ 12 := Nat.pow_pos (by omega)
    have h6 : 4 ^ 12 * t ^ 12 < t ^ 7 * t ^ 12 :=
      Nat.mul_lt_mul_of_pos_right (Nat.lt_of_lt_of_le h3 h4) h5
    have h7 : t ^ 7 * t ^ 12 = t ^ 19 := (Nat.pow_add t 7 12).symm
    exact Nat.lt_of_le_of_lt h1 (by rw [h2, ← h7]; exact h6)

/--
**`r = 6` Slope-5 Global Obstruction for ALL `t ≥ 5` (`N = 5t - 9`):**
Via rational separator `11 / 19 = 0.578947...`, certifies:
  `log_11 4 < 11 / 19 < log_{5t - 9} t` for EVERY integer `t ≥ 5`!
  1. `4 ^ 19 < 11 ^ 11` (`log_11 4 < 11/19`), and
  2. `∀ t : Nat, 5 ≤ t → (5 * t - 9) ^ 11 < t ^ 19` (`11/19 < log_{5t - 9} t`).
Hence Vinciguerra's `t = 4 → x^11` is ALREADY the unique global integer minimizer of `log_{5t - 9} t` for all `t ≥ 4`!
-/
theorem r6_slope5_ge5_obstruction :
    (4 ^ 19 < 11 ^ 11) ∧
    (∀ t : Nat, 5 ≤ t → (5 * t - 9) ^ 11 < t ^ 19) := by
  refine ⟨by decide, ?_⟩
  intro t ht5
  by_cases hlt : t < 10
  · have hcases : t = 5 ∨ t = 6 ∨ t = 7 ∨ t = 8 ∨ t = 9 := by omega
    rcases hcases with rfl | rfl | rfl | rfl | rfl <;> decide
  · have ht10 : 10 ≤ t := by omega
    have h1 : (5 * t - 9) ^ 11 ≤ (5 * t) ^ 11 := nat_pow_le_pow_left (by omega) 11
    have h2 : (5 * t) ^ 11 = 5 ^ 11 * t ^ 11 := nat_mul_pow 5 t 11
    have h3 : 5 ^ 11 < 10 ^ 8 := by decide
    have h4 : 10 ^ 8 ≤ t ^ 8 := nat_pow_le_pow_left ht10 8
    have h5 : 0 < t ^ 11 := Nat.pow_pos (by omega)
    have h6 : 5 ^ 11 * t ^ 11 < t ^ 8 * t ^ 11 :=
      Nat.mul_lt_mul_of_pos_right (Nat.lt_of_lt_of_le h3 h4) h5
    have h7 : t ^ 8 * t ^ 11 = t ^ 19 := (Nat.pow_add t 8 11).symm
    exact Nat.lt_of_le_of_lt h1 (by rw [h2, ← h7]; exact h6)

end CatalyticN9B
