-- SPDX-License-Identifier: Apache-2.0
/-!
# Stage N11-B Exact Nat Exponent Separations & Vinciguerra Thm. 5.2 Scalar-Count Dominance

Zero-Mathlib, zero-axiom exact integer inequalities certifying every Stage N11-B Pareto
world-record separation over Vinciguerra (2025) and Stage N10 Track T1.
-/

namespace CatalyticN11

/--
`prog6reg_m4_sl3_par2_t6_x15` (`r=6, t=6, N=15, S(m) = m^4 + 6 m^2`):
  * Exponent separation via rational separator `53 / 80 = 0.6625`:
      `log_15 6 < 53 / 80 < log_23 8 < 2 / 3`
    (`6^80 < 15^53`, `23^53 < 8^80`, `8^3 < 23^2`).
  * Scalar-count dominance for ALL `m ≥ 2` against Stage N10's `prog5reg_m4_par_t8_x23`
    (`3/2 m^4 + 9/2 m^2`): `2*(m^4 + 6 m^2) < 3 m^4 + 9 m^2` iff `3 m^2 < m^4`.
-/
theorem sl3_par2_t6_x15_strictly_dominates_n10_t8_x23 :
    (6 ^ 80 < 15 ^ 53) ∧ (23 ^ 53 < 8 ^ 80) ∧ (8 ^ 3 < 23 ^ 2) ∧
    (∀ m : Nat, 2 ≤ m → 2 * (m ^ 4 + 6 * m ^ 2) < 3 * m ^ 4 + 9 * m ^ 2) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro m hm
  have h1 : 4 ≤ m * m := Nat.mul_le_mul hm hm
  have h2 : 3 < m * m := by omega
  have hpos : 0 < m * m := by omega
  have h3 : 3 * (m * m) < (m * m) * (m * m) := Nat.mul_lt_mul_of_pos_right h2 hpos
  have hm2 : m ^ 2 = m * m := by
    change m ^ 1 * m = m * m
    simp [Nat.pow_succ, Nat.pow_zero]
  have hm4 : m ^ 4 = (m * m) * (m * m) := by
    have : m ^ 4 = (m * m) * (m * m) := by
      calc
        m ^ 4 = m ^ 2 * m ^ 2 := by
          change m ^ (2 + 2) = m ^ 2 * m ^ 2
          exact Nat.pow_add m 2 2
        _ = (m * m) * (m * m) := by rw [hm2]
    exact this
  rw [hm2, hm4]
  omega

/--
`prog6reg_m4_par4_t7_x21` (`r=6, t=7, N=21, S(m) = 2 m^4 + 5 m^2`):
  * Breaks `0.64 = 16 / 25` and beats `log_15 6`:
      `log_21 7 < 16 / 25 < log_15 6` (`7^25 < 21^16` and `15^16 < 6^25`).
  * Uses strictly fewer scalars than Vinciguerra's `Θ(m^6)` `r=4` program
    (`1/6 m^6 + m^4 + 23/6 m^2`) for ALL `m ≥ 3` (`6 * (2 m^4 + 5 m^2) < m^6 + 6 m^4 + 23 m^2`).
-/
theorem par4_t7_x21_breaks_064_and_beats_vinc_m6 :
    (7 ^ 25 < 21 ^ 16) ∧ (15 ^ 16 < 6 ^ 25) ∧
    (∀ m : Nat, 3 ≤ m → 6 * (2 * m ^ 4 + 5 * m ^ 2) < m ^ 6 + 6 * m ^ 4 + 23 * m ^ 2) := by
  refine ⟨by decide, by decide, ?_⟩
  intro m hm
  have hsq : 9 ≤ m * m := Nat.mul_le_mul hm hm
  have hm2 : m ^ 2 = m * m := by simp [Nat.pow_succ, Nat.pow_zero]
  have hm4 : m ^ 4 = m ^ 2 * m ^ 2 := by
    change m ^ (2 + 2) = m ^ 2 * m ^ 2; exact Nat.pow_add m 2 2
  have hm6 : m ^ 6 = m ^ 4 * m ^ 2 := by
    change m ^ (4 + 2) = m ^ 4 * m ^ 2; exact Nat.pow_add m 4 2
  have hpos2 : 0 < m ^ 2 := by rw [hm2]; omega
  have hpos4 : 0 < m ^ 4 := by rw [hm4]; exact Nat.mul_pos hpos2 hpos2
  have h7 : 7 ≤ m ^ 2 := by rw [hm2]; omega
  have h64 : 7 * m ^ 4 ≤ m ^ 6 := by
    rw [hm6, Nat.mul_comm (m ^ 4) (m ^ 2)]
    exact Nat.mul_le_mul_right (m ^ 4) h7
  have h7m2 : 7 * m ^ 2 < m ^ 4 := by
    rw [hm4]
    have h8 : 7 < m ^ 2 := by rw [hm2]; omega
    exact Nat.mul_lt_mul_of_pos_right h8 hpos2
  omega

/--
`prog7reg_m4_sl2_par4_t5_x10` (`t=5, N=10`), `prog7reg_m4_sl2_par4_t6_x17` (`t=6, N=17`),
and `prog6reg_m4_par4_t8_x27` (`t=8, N=27`, `S(m) = 2 m^4 + 5 m^2`):
  1. `log_10 5 < 7 / 10` (`5^10 < 10^7`) at only `t = 5` accesses.
  2. `log_17 6 < 19 / 30 < log_21 7` (`6^30 < 17^19` and `21^19 < 7^30`).
  3. Exact identity `log_27 8 = log_9 4 = log_3 2` (`8^2 = 4^3` and `27^2 = 9^3`)
     and `log_27 8 < 12 / 19 < log_17 6` (`8^19 < 27^12` and `17^12 < 6^19`) —
     matching Vinciguerra's `r = 5` `Θ(m^8)` exponent at `2 m^4 + 5 m^2` scalars!
  4. Scalar count `2 m^4 + 5 m^2` is strictly smaller than Vinciguerra's `r = 5` `Θ(m^8)`
     count `2 m^2 + C(m^2 + 4, 4) - 1 = 1/24 m^8 + 5/12 m^6 + 35/24 m^4 + 49/12 m^2`
     for ALL `m ≥ 2` (`77` at `m=2`, `732` at `m=3`, `4876` at `m=4`, `186044096` at `m=16`)!
-/
theorem n11_frontier_exponent_and_m8_dominance :
    (5 ^ 10 < 10 ^ 7) ∧
    (6 ^ 30 < 17 ^ 19) ∧ (21 ^ 19 < 7 ^ 30) ∧
    (8 ^ 2 = 4 ^ 3) ∧ (27 ^ 2 = 9 ^ 3) ∧
    (8 ^ 19 < 27 ^ 12) ∧ (17 ^ 12 < 6 ^ 19) ∧
    (∀ m : Nat, 2 ≤ m →
      24 * (2 * m ^ 4 + 5 * m ^ 2) < m ^ 8 + 10 * m ^ 6 + 35 * m ^ 4 + 98 * m ^ 2) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, ?_⟩
  intro m hm
  by_cases hlt : m < 5
  · have hc : m = 2 ∨ m = 3 ∨ m = 4 := by omega
    rcases hc with rfl | rfl | rfl <;> decide
  · have hm5 : 5 ≤ m := by omega
    have hm2 : m ^ 2 = m * m := by simp [Nat.pow_succ, Nat.pow_zero]
    have h25 : 25 ≤ m ^ 2 := by rw [hm2]; exact Nat.mul_le_mul hm5 hm5
    have hm4 : m ^ 4 = m ^ 2 * m ^ 2 := by
      change m ^ (2 + 2) = m ^ 2 * m ^ 2; exact Nat.pow_add m 2 2
    have hm6 : m ^ 6 = m ^ 4 * m ^ 2 := by
      change m ^ (4 + 2) = m ^ 4 * m ^ 2; exact Nat.pow_add m 4 2
    have hpos2 : 0 < m ^ 2 := by omega
    have hpos4 : 0 < m ^ 4 := by rw [hm4]; exact Nat.mul_pos hpos2 hpos2
    have h6_ge : 25 * m ^ 4 ≤ m ^ 6 := by
      rw [hm6, Nat.mul_comm (m ^ 4) (m ^ 2)]
      exact Nat.mul_le_mul_right (m ^ 4) h25
    have h4_gt : 30 * m ^ 2 < 25 * m ^ 4 := by
      have h1 : 30 * m ^ 2 ≤ 30 * m ^ 4 := by
        rw [hm4]
        have hle : m ^ 2 ≤ m ^ 2 * m ^ 2 := Nat.le_mul_of_pos_right _ hpos2
        exact Nat.mul_le_mul_left 30 hle
      have h2 : 30 * m ^ 2 < 25 * (25 * m ^ 2) := by omega
      have h3 : 25 * m ^ 2 ≤ m ^ 4 := by
        rw [hm4]
        exact Nat.mul_le_mul_right (m ^ 2) h25
      have h4 : 25 * (25 * m ^ 2) ≤ 25 * m ^ 4 := Nat.mul_le_mul_left 25 h3
      exact Nat.lt_of_lt_of_le h2 h4
    omega

end CatalyticN11
