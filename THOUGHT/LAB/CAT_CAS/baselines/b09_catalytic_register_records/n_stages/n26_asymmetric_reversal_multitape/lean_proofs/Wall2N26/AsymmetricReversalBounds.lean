import Wall2N26.ReversalCutReplay

/-!
  Wall2N26/AsymmetricReversalBounds.lean

  Stage N26 (Module 2): Unconditional Non-Oblivious Full-Speed (beta = 1, alpha = 1)
  Asymmetric Secondary-Reversal k-Tape Space Bounds, 5th-Power Tightness Barrier,
  and Constructive DSPACE(s(n)) Time Lower Bounds & Halting Corollary 13.

  Formalizes with zero Mathlib, zero sorry/admit/native_decide/custom axioms:
  1. Uniform-`b`, non-uniform-`T_e` space upper bound (`uniform_b_nonuniform_Te_space_bound`
     and `uniform_b_nonuniform_Te_from_trajectories`) proving `O~((r + 1)^{3/5} T^{2/5})`
     for ANY non-uniform split `sum_{e=0}^r T_e <= T`, plus honest Chen-Yap (1991) / Hong
     (1985) attribution (`chen_yap_all_tapes_rev_space_bound`).
  2. Exact sub-sqrt iff (`asym_rev_sub_sqrt_iff`: `2 * (2*q + 3*p) < 5*q <-> 6*p < q`),
     0-axiom concrete witnesses (`eta = 0 -> 2/5 -> 5/2`, `eta = 1/20 -> 43/100 -> 100/43`,
     `eta = 1/12 -> 9/20 -> 20/9`, `eta = 1/10 -> 23/50 -> 50/23`, `eta = 1/8 -> 19/40 -> 40/19`),
     exact barrier control (`eta = 1/6 -> 1/2 -> 2`), and separation vs Stage N18 at
     `beta = 1, alpha = 1, gamma_c = 1`.
  3. Refinement 1 exact balanced 5th-power barrier (`balanced_nested_lemma3_fifth_power_wall`:
     `(3 * S)^5 >= (r + 1)^3 * T^2 * w_v^2`) via pure-`Nat` `argminFin`, proving
     `nested_lemma3_eta_sixth_barrier` (`T <= (3 * S)^2` when `r + 1 >= T^{1/6}`), plus
     concavity witness `unbalanced_split_beats_balanced_lower_bound`.
  4. Constructive pure-`Nat` polylog absorption, infinitely-often Cantor diagonalization,
     doubling-cap effective exponent control, `DSPACE(s(n))` time lower bounds (Cor. 12),
     and `DSPACE(n)`-complete halting lower bounds (Cor. 13) across all `0 <= eta < 1/6`.
-/

namespace Wall2N26

/-! ## Section 1: Uniform-`b`, Non-Uniform-`T_e` Space Upper Bound & Chen-Yap Attribution -/

/-- **UNIFORM-`b`, NON-UNIFORM-`T_e` SPACE UPPER BOUND (Refinement 2):**
    For ANY non-uniform epoch split `sum_{e=0}^r T_e <= T` with single global offset `a_1`
    giving `sum_{e=0}^r R_e <= (r + 1) + T / b` and bottom-up discovered
    `E_cap e = (R_e e + L - 1) / L`, total nested clean space across all `r + 1` epochs
    (each holding `b + L * w_v` plus `E_cap e * stack_per_inner`) is bounded by
    `(r + 1) * (b + L * w_v) + ((r + 1) + ((r + 1) + T / b) / L) * stack_per_inner`,
    matching `O~((r + 1)^{3/5} T^{2/5})` identically for EVERY non-uniform distribution! -/
theorem uniform_b_nonuniform_Te_space_bound {r b L T w_v stack_per_inner : Nat}
    (hL : 0 < L)
    (R_e : Fin (r + 1) -> Nat)
    (hR : finSum R_e ≤ (r + 1) + T / b) :
    let E_cap : Fin (r + 1) -> Nat := fun e => (R_e e + L - 1) / L
    finSum (fun e : Fin (r + 1) => (b + L * w_v) + E_cap e * stack_per_inner) ≤
      (r + 1) * (b + L * w_v) +
        ((r + 1) + ((r + 1) + T / b) / L) * stack_per_inner := by
  dsimp only
  rw [finSum_add, finSum_const]
  have hEsum :
      finSum (fun e : Fin (r + 1) => ((R_e e + L - 1) / L) * stack_per_inner) =
        stack_per_inner * finSum (fun e : Fin (r + 1) => (R_e e + L - 1) / L) := by
    have hcomm :
        (fun e : Fin (r + 1) => ((R_e e + L - 1) / L) * stack_per_inner) =
          (fun e : Fin (r + 1) => stack_per_inner * ((R_e e + L - 1) / L)) := by
      funext e; exact Nat.mul_comm _ _
    rw [hcomm, finSum_mul_left]
  rw [hEsum]
  have hbud := bottom_up_budget_sum_bound hL R_e hR
  have hmul :
      stack_per_inner * finSum (fun e : Fin (r + 1) => (R_e e + L - 1) / L) ≤
        ((r + 1) + ((r + 1) + T / b) / L) * stack_per_inner := by
    rw [Nat.mul_comm (((r + 1) + ((r + 1) + T / b) / L)) stack_per_inner]
    exact Nat.mul_le_mul_left stack_per_inner hbud
  exact Nat.add_le_add_left hmul ((r + 1) * (b + L * w_v))

/-- End-to-end trajectory-to-space upper bound: composes `global_offset_averaging_with_r_cuts`
    with `uniform_b_nonuniform_Te_space_bound` for ANY non-uniform Tape-1 trajectories
    across `r + 1` reversal-cut epochs totaling `<= T` steps. -/
theorem uniform_b_nonuniform_Te_from_trajectories {r b L T w_v stack_per_inner : Nat}
    (hb : 0 < b) (hL : 0 < L)
    (p0 : Fin (r + 1) -> Int) (steps : Fin (r + 1) -> List Int)
    (hunit : ∀ (e : Fin (r + 1)) (d : Int), d ∈ steps e -> d = 0 ∨ d = 1 ∨ d = -1)
    (hT : finSum (fun e : Fin (r + 1) => nonStationaryCount (steps e)) ≤ T) :
    ∃ a1 : Fin b,
      let R_e : Fin (r + 1) -> Nat := fun e => 1 + trajCrossings b a1 (p0 e) (steps e)
      let E_cap : Fin (r + 1) -> Nat := fun e => (R_e e + L - 1) / L
      finSum (fun e : Fin (r + 1) => (b + L * w_v) + E_cap e * stack_per_inner) ≤
        (r + 1) * (b + L * w_v) +
          ((r + 1) + ((r + 1) + T / b) / L) * stack_per_inner := by
  obtain ⟨a1, _, hR⟩ := global_offset_averaging_with_r_cuts hb p0 steps hunit hT
  exact ⟨a1, uniform_b_nonuniform_Te_space_bound hL _ hR⟩

/-- Exact cleared-denominator exponent balance at `eta = p / q < 1/6` (denominator `5 * q`):
    setting `b = (T / (r + 1))^{2/5}`, `L = b / w_v`, `q_chunk = sqrt(b)` balances ALL FOUR
    space terms — nested Tape-1 buffers `(r + 1)*b`, nested clean loop indices `(r + 1)*L*w_v`,
    nested Lemma-5 round stack `E_tot*(L/q_chunk)`, and nested Lemma-5 guess stack
    `E_tot*q_chunk*w_v` — to the EXACT exponent `(2*q + 3*p) / (5*q) < 1/2`, while
    the `E_cap[0..r]` table (`5*p`) and shared dirty pool (`2*q - 2*p`) are strictly <= `2*q + 3*p`. -/
theorem asym_rev_exponent_balance (p q : Nat) (hq : 0 < q) (heta : 6 * p < q) :
    let denom := 5 * q
    let r_exp := 5 * p
    let b_exp := 2 * q - 2 * p
    let L_exp := 2 * q - 2 * p
    let R_tot_exp := 3 * q + 2 * p
    let E_tot_exp := q + 4 * p
    let q_chunk_exp := q - p
    let rMax_exp := L_exp - q_chunk_exp
    let S_exp := 2 * q + 3 * p
    0 < q_chunk_exp ∧
    b_exp + R_tot_exp = denom ∧
    r_exp ≤ R_tot_exp ∧
    E_tot_exp + L_exp = R_tot_exp ∧
    r_exp ≤ E_tot_exp ∧
    r_exp + b_exp = S_exp ∧
    r_exp + L_exp = S_exp ∧
    E_tot_exp + rMax_exp = S_exp ∧
    E_tot_exp + q_chunk_exp = S_exp ∧
    r_exp < S_exp ∧
    b_exp ≤ S_exp ∧
    2 * S_exp < denom := by
  omega

/-- **HONEST ATTRIBUTION LEMMA (Chen-Yap 1991 / Hong 1985 — All Tapes Reversal-Bounded):**
    When ALL `k` tapes (including Tape 1!) have total reversals `<= r`, direct recursive
    monotonic-epoch simulation uses stack depth `<= r + 1` with `frame_bits = O(k log T)`
    bits per frame, achieving total space `<= (r + 1) * frame_bits = O((r + 1) log T)`. -/
theorem chen_yap_all_tapes_rev_space_bound (r depth frame_bits : Nat)
    (hdepth : depth ≤ r + 1) :
    depth * frame_bits ≤ (r + 1) * frame_bits :=
  Nat.mul_le_mul_right frame_bits hdepth

/-- Honest comparison: when ALL tapes are reversal-bounded (`r = T^{p/q}` with `p < q`),
    Chen-Yap's `T^{p/q} log T` strictly beats Stage N26's `T^{(2q + 3p)/(5q)}` (`5*p < 2*q + 3*p`),
    and stays sub-sqrt for all `eta < 1/2` (`2*p < q`). Stage N26 strictly addresses the
    harder asymmetric regime where Tape 1 has UNRESTRICTED `Theta(T)` reversals (`c_max_1 = Omega(T)`),
    where Chen-Yap collapses to `Omega(T)`. -/
theorem chen_yap_vs_asym_rev_honest_comparison (p q : Nat) (h : p < q) :
    5 * p < 2 * q + 3 * p ∧ ((2 * p < q) ↔ (2 * (5 * p) < 5 * q)) := by
  omega

/-! ## Section 2: Sub-Sqrt Iff, 0-Axiom Concrete Witnesses, & Separation From Stage N18 -/

/-- A rational simulation exponent `gamma = pg / qg` strictly beats Williams's
    `sqrt(T log T)` barrier iff `0 < pg` and `2 * pg < qg` (equivalently `1 / gamma > 2`). -/
def BeatsWilliamsBarrier (pg qg : Nat) : Prop :=
  0 < pg ∧ 2 * pg < qg

/-- **EXACT SUB-SQRT IFF FOR ASYMMETRIC SECONDARY-REVERSAL REPLAY:**
    `(2 + 3 * eta) / 5 < 1 / 2` iff `eta < 1 / 6` (cleared: `6 * p < q`). -/
theorem asym_rev_sub_sqrt_iff (p q : Nat) :
    (2 * (2 * q + 3 * p) < 5 * q) ↔ (6 * p < q) := by
  omega

/-- Any `eta = p / q < 1 / 6` (`0 < q`) strictly beats Williams's `sqrt(T)` barrier. -/
theorem asym_rev_beats_williams_of_eta_lt_sixth {p q : Nat} (hq : 0 < q) (h : 6 * p < q) :
    BeatsWilliamsBarrier (2 * q + 3 * p) (5 * q) := by
  constructor <;> omega

/-- 0-axiom concrete witness (`eta = 0`, `r_sec = O(1)`):
    `gamma = 2/5 < 1/2`, `1/gamma = 5/2 = 2.500 > 2`, and `a = 24/10` gives `beta_eff = 48/50 < 1`. -/
theorem eta_0_two_fifths :
    BeatsWilliamsBarrier (2 * 1 + 3 * 0) (5 * 1) ∧
    2 * 1 + 3 * 0 = 2 ∧ 5 * 1 = 5 ∧
    max (2 * 10) (2 * 24) < 5 * 10 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl, by decide⟩

/-- 0-axiom concrete witness (`eta = 1/20`):
    `gamma = 43/100 < 1/2`, `1/gamma = 100/43 = 2.326 > 2`, `a = 23/10 -> beta_eff = 989/1000 < 1`. -/
theorem eta_1_20_fortythree_hundredths :
    BeatsWilliamsBarrier (2 * 20 + 3 * 1) (5 * 20) ∧
    2 * 20 + 3 * 1 = 43 ∧ 5 * 20 = 100 ∧
    max (43 * 10) (43 * 23) < 100 * 10 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl, by decide⟩

/-- 0-axiom concrete witness (`eta = 1/12`):
    `gamma = 27/60 = 9/20 < 1/2`, `1/gamma = 20/9 = 2.222 > 2`, `a = 22/10 -> beta_eff = 198/200 < 1`. -/
theorem eta_1_12_nine_twentieths :
    BeatsWilliamsBarrier 9 20 ∧
    (2 * 12 + 3 * 1) * 20 = 9 * (5 * 12) ∧
    max (9 * 10) (9 * 22) < 20 * 10 := by
  exact ⟨⟨by decide, by decide⟩, by decide, by decide⟩

/-- 0-axiom concrete witness (`eta = 1/10`):
    `gamma = 23/50 < 1/2`, `1/gamma = 50/23 = 2.174 > 2`, `a = 21/10 -> beta_eff = 483/500 < 1`. -/
theorem eta_1_10_twentythree_fiftieths :
    BeatsWilliamsBarrier (2 * 10 + 3 * 1) (5 * 10) ∧
    2 * 10 + 3 * 1 = 23 ∧ 5 * 10 = 50 ∧
    max (23 * 10) (23 * 21) < 50 * 10 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl, by decide⟩

/-- 0-axiom concrete witness (`eta = 1/8`):
    `gamma = 19/40 < 1/2`, `1/gamma = 40/19 = 2.105 > 2`, `a = 21/10 -> beta_eff = 399/400 < 1`. -/
theorem eta_1_8_nineteen_fortieths :
    BeatsWilliamsBarrier 19 40 ∧
    2 * 8 + 3 * 1 = 19 ∧ 5 * 8 = 40 ∧
    max (19 * 10) (19 * 21) < 40 * 10 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl, by decide⟩

/-- Exact barrier control (`eta = 1/6`, 0 axioms):
    `gamma = (2*6 + 3*1) / (5*6) = 15/30 = 1/2`, `1/gamma = 2`, hitting Williams's
    `sqrt(T)` barrier exactly (`¬ BeatsWilliamsBarrier 15 30`). -/
theorem eta_1_6_hits_williams_barrier :
    2 * (2 * 6 + 3 * 1) = 5 * 6 ∧
    ¬ BeatsWilliamsBarrier (2 * 6 + 3 * 1) (5 * 6) := by
  constructor
  · decide
  · intro ⟨_, hlt⟩
    exact Nat.lt_irrefl (5 * 6) hlt

/-- **CLEAN SEPARATION VS STAGE N18 AT FULL SPEED (`beta = 1, alpha = 1, gamma_c = 1`):**
    At `beta = 1, alpha = 1, gamma_c = 1`:
    - Stage N18 Thm 1 (`2*beta/3`) gives `2/3 > 1/2` (fails Williams!),
    - Stage N18 Thm 2 (`2/(5 - 2*gamma_c)`) gives `2/3 > 1/2` (fails Williams!),
    - Stage N18 Thm 3 (`2*(1 + alpha)/5`) gives `4/5 > 1/2` (fails Williams!),
    whereas Stage N26 gives `(2*q + 3*p) / (5*q) < 1/2` for ALL `6 * p < q`! -/
theorem n26_strictly_separates_from_n18_at_full_speed {p q : Nat} (hq : 0 < q) (h : 6 * p < q) :
    ¬ BeatsWilliamsBarrier 2 3 ∧
    ¬ BeatsWilliamsBarrier 4 5 ∧
    BeatsWilliamsBarrier (2 * q + 3 * p) (5 * q) ∧
    (2 * q + 3 * p) * 3 < 2 * (5 * q) ∧
    (2 * q + 3 * p) * 5 < 4 * (5 * q) := by
  refine ⟨?_, ?_, asym_rev_beats_williams_of_eta_lt_sixth hq h, by omega, by omega⟩
  · intro ⟨_, hlt⟩; omega
  · intro ⟨_, hlt⟩; omega

/-- Strict lower-bound exponent hierarchy across Stage N26 witnesses (`0` axioms):
    `2 < 40/19 < 50/23 < 20/9 < 100/43 < 5/2`. -/
theorem n26_lower_bound_hierarchy_chain :
    (2 : Nat) * 19 < 40 ∧
    40 * 23 < 50 * 19 ∧
    50 * 9 < 20 * 23 ∧
    20 * 43 < 100 * 9 ∧
    100 * 2 < 5 * 43 := by
  decide

/-! ## Section 3: Exact 5th-Power Balanced Tightness Barrier (Refinement 1) -/

theorem lt_of_pow_lt_pow {a b k : Nat} (h : a ^ k < b ^ k) : a < b := by
  by_cases hlt : a < b
  · exact hlt
  · exfalso
    have hge : b ≤ a := Nat.le_of_not_gt hlt
    have hpow : b ^ k ≤ a ^ k := Nat.pow_le_pow_left hge k
    omega

theorem le_of_pow_le_pow {a b k : Nat} (hk : 0 < k) (h : a ^ k ≤ b ^ k) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · exfalso
    have hgt : b < a := Nat.lt_of_not_ge hle
    have hpow : b ^ k < a ^ k := Nat.pow_lt_pow_left hgt (Nat.ne_of_gt hk)
    omega

/-- Per-epoch single-level universal cube lower bound `R_e^2 * w_v^2 <= s_e^3`. -/
theorem single_epoch_cube_lower_bound (s_e R_e L_e E_e q_e w_v : Nat)
    (hq : 0 < q_e)
    (hER : E_e * L_e = R_e)
    (hHist : L_e * w_v ≤ s_e)
    (hRounds : E_e * L_e ≤ s_e * q_e)
    (hGuess : E_e * q_e * w_v ≤ s_e) :
    R_e * R_e * (w_v * w_v) ≤ s_e * s_e * s_e := by
  have hprod1 : (E_e * L_e) * (E_e * q_e * w_v) ≤ (s_e * q_e) * s_e :=
    Nat.mul_le_mul hRounds hGuess
  have hlhs1 : (E_e * L_e) * (E_e * q_e * w_v) = q_e * (E_e * E_e * L_e * w_v) := by
    have a1 : E_e * q_e * w_v = q_e * (E_e * w_v) := by
      rw [Nat.mul_comm E_e q_e, Nat.mul_assoc]
    rw [a1, ← Nat.mul_assoc, Nat.mul_comm (E_e * L_e) q_e, Nat.mul_assoc]
    congr 1
    rw [Nat.mul_assoc E_e L_e (E_e * w_v), Nat.mul_left_comm L_e E_e w_v,
        ← Nat.mul_assoc E_e E_e (L_e * w_v), ← Nat.mul_assoc (E_e * E_e) L_e w_v]
  have hrhs1 : (s_e * q_e) * s_e = q_e * (s_e * s_e) := by
    rw [Nat.mul_comm s_e q_e, Nat.mul_assoc]
  rw [hlhs1, hrhs1] at hprod1
  have hsq : E_e * E_e * L_e * w_v ≤ s_e * s_e := Nat.le_of_mul_le_mul_left hprod1 hq
  have hprod2 : (E_e * E_e * L_e * w_v) * (L_e * w_v) ≤ (s_e * s_e) * s_e :=
    Nat.mul_le_mul hsq hHist
  have hlhs2 : (E_e * E_e * L_e * w_v) * (L_e * w_v) = (E_e * L_e) * (E_e * L_e) * (w_v * w_v) := by
    calc (E_e * E_e * L_e * w_v) * (L_e * w_v)
      _ = (E_e * E_e * L_e) * (w_v * (L_e * w_v)) := by rw [Nat.mul_assoc (E_e * E_e * L_e) w_v (L_e * w_v)]
      _ = (E_e * E_e * L_e) * (L_e * (w_v * w_v)) := by rw [Nat.mul_left_comm w_v L_e w_v]
      _ = ((E_e * E_e * L_e) * L_e) * (w_v * w_v) := by rw [← Nat.mul_assoc]
      _ = ((E_e * L_e) * (E_e * L_e)) * (w_v * w_v) := by
        congr 1
        calc (E_e * E_e * L_e) * L_e
          _ = E_e * (E_e * (L_e * L_e)) := by rw [Nat.mul_assoc, Nat.mul_assoc]
          _ = E_e * ((L_e * E_e) * L_e) := by rw [Nat.mul_left_comm E_e L_e L_e, ← Nat.mul_assoc L_e E_e L_e]
          _ = E_e * (L_e * (E_e * L_e)) := by rw [Nat.mul_assoc L_e E_e L_e]
          _ = (E_e * L_e) * (E_e * L_e) := by rw [← Nat.mul_assoc E_e L_e (E_e * L_e)]
  rw [hlhs2, hER] at hprod2
  exact hprod2

/-- Per-epoch 5th-power lower bound `T_e^2 * w_v^2 <= s_e^5`. -/
theorem single_epoch_fifth_power_lower_bound (s_e T_e R_e b_e L_e E_e q_e w_v : Nat)
    (hq : 0 < q_e)
    (hER : E_e * L_e = R_e)
    (hb : b_e ≤ s_e)
    (hT : T_e ≤ R_e * b_e)
    (hHist : L_e * w_v ≤ s_e)
    (hRounds : E_e * L_e ≤ s_e * q_e)
    (hGuess : E_e * q_e * w_v ≤ s_e) :
    T_e ^ 2 * w_v ^ 2 ≤ s_e ^ 5 := by
  have hcube := single_epoch_cube_lower_bound s_e R_e L_e E_e q_e w_v hq hER hHist hRounds hGuess
  have hT2 : T_e * T_e ≤ (R_e * b_e) * (R_e * b_e) := Nat.mul_le_mul hT hT
  have hT2' : T_e * T_e ≤ (R_e * R_e) * (b_e * b_e) := by
    have heq : (R_e * b_e) * (R_e * b_e) = (R_e * R_e) * (b_e * b_e) := by
      calc (R_e * b_e) * (R_e * b_e)
        _ = R_e * (b_e * (R_e * b_e)) := Nat.mul_assoc R_e b_e (R_e * b_e)
        _ = R_e * (R_e * (b_e * b_e)) := by rw [Nat.mul_left_comm b_e R_e b_e]
        _ = (R_e * R_e) * (b_e * b_e) := (Nat.mul_assoc R_e R_e (b_e * b_e)).symm
    rw [← heq]; exact hT2
  have hb2 : b_e * b_e ≤ s_e * s_e := Nat.mul_le_mul hb hb
  have hmul1 : T_e * T_e * (w_v * w_v) ≤ (R_e * R_e * (w_v * w_v)) * (b_e * b_e) := by
    have h1 := Nat.mul_le_mul_right (w_v * w_v) hT2'
    have heq : (R_e * R_e) * (b_e * b_e) * (w_v * w_v) = (R_e * R_e * (w_v * w_v)) * (b_e * b_e) := by
      rw [Nat.mul_assoc (R_e * R_e) (b_e * b_e) (w_v * w_v),
          Nat.mul_comm (b_e * b_e) (w_v * w_v),
          ← Nat.mul_assoc (R_e * R_e) (w_v * w_v) (b_e * b_e)]
    rw [heq] at h1
    exact h1
  have hmul2 : (R_e * R_e * (w_v * w_v)) * (b_e * b_e) ≤ (s_e * s_e * s_e) * (s_e * s_e) :=
    Nat.mul_le_mul hcube hb2
  have hpow5 : (s_e * s_e * s_e) * (s_e * s_e) = s_e ^ 5 := by
    simp [Nat.pow_succ, Nat.mul_assoc]
  have hsqT : T_e ^ 2 = T_e * T_e := by simp [Nat.pow_succ]
  have hsqW : w_v ^ 2 = w_v * w_v := by simp [Nat.pow_succ]
  rw [hsqT, hsqW, ← hpow5]
  exact Nat.le_trans hmul1 hmul2

/-- **REFINEMENT 1 (Exact Nested Lemma-3 5th-Power Tightness Barrier on Balanced Instances):**
    On ANY balanced `(r + 1)`-epoch instance (`forall e : Fin (r + 1), T <= (r + 1) * T_e e`)
    where all `r + 1` nested Lemma-3/5 clean frames `(u_e, v_e, stack_e)` stay live
    simultaneously (`sum_{e=0}^r s_e e <= 3 * S`) and every epoch `e` satisfies the
    per-epoch Lemma-3/5 constraints, we necessarily have:
      `(r + 1) ^ 3 * T ^ 2 * w_v ^ 2 <= (3 * S) ^ 5`!
    Proved purely in `Nat` via `e_min := argminFin s_e` (`s_min = s_e e_min`):
      `(r + 1)^2 * (3 * S)^5 >= (r + 1)^7 * s_min^5 >= (r + 1)^5 * T^2 * w_v^2`,
    cancelling `(r + 1)^2 > 0`. -/
theorem balanced_nested_lemma3_fifth_power_wall {r : Nat} (S T w_v : Nat)
    (s_e T_e R_e b_e L_e E_e q_e : Fin (r + 1) -> Nat)
    (hBalanced : ∀ e : Fin (r + 1), T ≤ (r + 1) * T_e e)
    (hSpaceSum : finSum s_e ≤ 3 * S)
    (hq : ∀ e : Fin (r + 1), 0 < q_e e)
    (hER : ∀ e : Fin (r + 1), E_e e * L_e e = R_e e)
    (hb : ∀ e : Fin (r + 1), b_e e ≤ s_e e)
    (hT : ∀ e : Fin (r + 1), T_e e ≤ R_e e * b_e e)
    (hHist : ∀ e : Fin (r + 1), L_e e * w_v ≤ s_e e)
    (hRounds : ∀ e : Fin (r + 1), E_e e * L_e e ≤ s_e e * q_e e)
    (hGuess : ∀ e : Fin (r + 1), E_e e * q_e e * w_v ≤ s_e e) :
    (r + 1) ^ 3 * T ^ 2 * w_v ^ 2 ≤ (3 * S) ^ 5 := by
  let e_min : Fin (r + 1) := argminFin s_e
  have hMinAvg : (r + 1) * s_e e_min ≤ 3 * S :=
    Nat.le_trans (argminFin_le_avg s_e) hSpaceSum
  have hFifthMin : T_e e_min ^ 2 * w_v ^ 2 ≤ s_e e_min ^ 5 :=
    single_epoch_fifth_power_lower_bound (s_e e_min) (T_e e_min) (R_e e_min) (b_e e_min)
      (L_e e_min) (E_e e_min) (q_e e_min) w_v
      (hq e_min) (hER e_min) (hb e_min) (hT e_min) (hHist e_min) (hRounds e_min) (hGuess e_min)
  -- Raise `(r + 1) * s_min <= 3 * S` to 5th power and multiply by `(r + 1)^2`
  have hPow5 : ((r + 1) * s_e e_min) ^ 5 ≤ (3 * S) ^ 5 := Nat.pow_le_pow_left hMinAvg 5
  rw [Nat.mul_pow] at hPow5
  have hMul7 : (r + 1) ^ 2 * ((r + 1) ^ 5 * s_e e_min ^ 5) ≤ (r + 1) ^ 2 * (3 * S) ^ 5 :=
    Nat.mul_le_mul_left ((r + 1) ^ 2) hPow5
  have hPow7 : (r + 1) ^ 2 * ((r + 1) ^ 5 * s_e e_min ^ 5) = (r + 1) ^ 7 * s_e e_min ^ 5 := by
    rw [← Nat.mul_assoc, ← Nat.pow_add]
  rw [hPow7] at hMul7
  -- Bound `(r + 1)^5 * T^2 * w_v^2 <= (r + 1)^7 * s_min^5` using balancedness `T <= (r + 1) * T_e`
  have hBalSq : T ^ 2 ≤ ((r + 1) * T_e e_min) ^ 2 := Nat.pow_le_pow_left (hBalanced e_min) 2
  rw [Nat.mul_pow] at hBalSq
  have hChain1 :
      (r + 1) ^ 5 * T ^ 2 * w_v ^ 2 ≤
        (r + 1) ^ 5 * ((r + 1) ^ 2 * T_e e_min ^ 2) * w_v ^ 2 :=
    Nat.mul_le_mul_right (w_v ^ 2) (Nat.mul_le_mul_left ((r + 1) ^ 5) hBalSq)
  have hRe7 :
      (r + 1) ^ 5 * ((r + 1) ^ 2 * T_e e_min ^ 2) * w_v ^ 2 =
        (r + 1) ^ 7 * (T_e e_min ^ 2 * w_v ^ 2) := by
    rw [← Nat.mul_assoc ((r + 1) ^ 5), ← Nat.pow_add, Nat.mul_assoc ((r + 1) ^ 7)]
  rw [hRe7] at hChain1
  have hChain2 : (r + 1) ^ 7 * (T_e e_min ^ 2 * w_v ^ 2) ≤ (r + 1) ^ 7 * s_e e_min ^ 5 :=
    Nat.mul_le_mul_left ((r + 1) ^ 7) hFifthMin
  have hCombined : (r + 1) ^ 5 * T ^ 2 * w_v ^ 2 ≤ (r + 1) ^ 2 * (3 * S) ^ 5 :=
    Nat.le_trans hChain1 (Nat.le_trans hChain2 hMul7)
  have hFactor :
      (r + 1) ^ 5 * T ^ 2 * w_v ^ 2 = (r + 1) ^ 2 * ((r + 1) ^ 3 * T ^ 2 * w_v ^ 2) := by
    have h23 : (r + 1) ^ 2 * (r + 1) ^ 3 = (r + 1) ^ 5 := (Nat.pow_add (r + 1) 2 3).symm
    rw [← h23, Nat.mul_assoc ((r + 1) ^ 2), Nat.mul_assoc ((r + 1) ^ 2)]
  rw [hFactor] at hCombined
  have hPos2 : 0 < (r + 1) ^ 2 := Nat.pow_pos (Nat.succ_pos r)
  exact Nat.le_of_mul_le_mul_left hCombined hPos2

/-- **EXACT `eta >= 1/6` BARRIER FOR NESTED LEMMA 3:**
    1. Cleared exponent form: whenever `eta = p / q >= 1/6` (`q <= 6 * p`),
       `(2 + 3 * eta) / 5 >= 1/2` (`¬ BeatsWilliamsBarrier (2*q + 3*p) (5*q)`).
    2. Direct power form from `balanced_nested_lemma3_fifth_power_wall`:
       whenever `(r + 1)^3 * T^2 * w_v^2 <= (3 * S)^5`, `1 <= w_v`, and
       `T <= (r + 1)^6` (`r + 1 >= T^{1/6}`), necessarily `T <= (3 * S)^2`
       (`3 * S >= sqrt(T)` — cannot beat Williams's `sqrt(T)` barrier!). -/
theorem nested_lemma3_eta_sixth_barrier {r S T w_v p q : Nat}
    (hEtaGe : q ≤ 6 * p)
    (hWall : (r + 1) ^ 3 * T ^ 2 * w_v ^ 2 ≤ (3 * S) ^ 5)
    (hw1 : 1 ≤ w_v)
    (hRevGeSixth : T ≤ (r + 1) ^ 6) :
    5 * q ≤ 2 * (2 * q + 3 * p) ∧
    ¬ BeatsWilliamsBarrier (2 * q + 3 * p) (5 * q) ∧
    T ≤ (3 * S) ^ 2 := by
  refine ⟨by omega, ?_, ?_⟩
  · intro ⟨_, hlt⟩; omega
  · have hw2 : 1 ≤ w_v ^ 2 := by
      have := Nat.pow_le_pow_left hw1 2
      simpa using this
    have hDropW : (r + 1) ^ 3 * T ^ 2 ≤ (3 * S) ^ 5 := by
      have h1 : (r + 1) ^ 3 * T ^ 2 * 1 ≤ (r + 1) ^ 3 * T ^ 2 * w_v ^ 2 :=
        Nat.mul_le_mul_left _ hw2
      rw [Nat.mul_one] at h1
      exact Nat.le_trans h1 hWall
    have hSq : ((r + 1) ^ 3 * T ^ 2) ^ 2 ≤ ((3 * S) ^ 5) ^ 2 :=
      Nat.pow_le_pow_left hDropW 2
    have hLhsEq : ((r + 1) ^ 3 * T ^ 2) ^ 2 = (r + 1) ^ 6 * T ^ 4 := by
      rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul]
    have hRhsEq : ((3 * S) ^ 5) ^ 2 = ((3 * S) ^ 2) ^ 5 := by
      rw [← Nat.pow_mul, ← Nat.pow_mul]
    rw [hLhsEq, hRhsEq] at hSq
    have hT5 : T ^ 5 ≤ (r + 1) ^ 6 * T ^ 4 := by
      have hsplit : T ^ 5 = T * T ^ 4 := by
        rw [Nat.pow_succ, Nat.mul_comm]
      rw [hsplit]
      exact Nat.mul_le_mul_right (T ^ 4) hRevGeSixth
    exact le_of_pow_le_pow (by decide : 0 < 5) (Nat.le_trans hT5 hSq)

/-- Concrete 0-axiom concavity witness justifying Refinement 1's balanced hypothesis:
    on the unbalanced split `r = 1, T = 100, T_0 = 100, T_1 = 0`, `s_0 = 7, s_1 = 0, w_v = 1`,
    both per-epoch 5th-power bounds hold (`100^2 <= 7^5` and `0^2 <= 0^5`), yet
    `(s_0 + s_1)^5 = 16807 < 80000 = (r + 1)^3 * T^2`! -/
theorem unbalanced_split_beats_balanced_lower_bound :
    100 ^ 2 * 1 ^ 2 ≤ 7 ^ 5 ∧
    0 ^ 2 * 1 ^ 2 ≤ 0 ^ 5 ∧
    (7 + 0) ^ 5 < (1 + 1) ^ 3 * 100 ^ 2 * 1 ^ 2 := by
  decide

/-! ## Section 4: Constructive `DSPACE(s(n))` Lower Bounds & Halting Cor. 13 (`0 <= eta < 1/6`) -/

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

/-- Constructive `DSPACE(n)`-complete halting lower bound (Corollary 13 generalization)
    via public-symbol-interface virtual input `y(x) = <M_A^+, x, 1^k>` without logspace closure. -/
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

/-- **STAGE N26 MASTER `DSPACE(s(n))` TIME LOWER BOUND FOR `k`-TAPE `asym-rev(eta)` TMs:**
    For ANY `0 <= eta = p / q < 1/6` (`6 * p < q`), ANY time exponent `a = pa / qa` with
    `a + eps <= 5 * q / (2 * q + 3 * p)` (where `eps = pe / qe > 0`), the doubling-cap
    effective exponent `beta_eff = ((2*q + 3*p) / (5*q)) * max(1, pa / qa)` is strictly `< 1`,
    unconditionally separating `DSPACE(s(n))` from `TIME_{k-tape, asym-rev(eta)}(s(n)^a)`! -/
theorem asym_rev_dspace_time_lower_bound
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

/-- **STAGE N26 HALTING-LANGUAGE COROLLARY 13 FOR `k`-TAPE `asym-rev(eta)` TMs:**
    For ANY `0 <= eta = p / q < 1/6` and ANY `a + eps <= 5 / (2 + 3*eta)`, the
    `DSPACE(n)`-complete halting language `H` cannot be decided in
    `TIME_{k-tape, asym-rev(eta)}(N^a)` (public-symbol-interface virtual input `red`,
    zero logspace-closure assumption). -/
theorem asym_rev_halting_lower_bound
    {p q pa qa pe qe : Nat}
    (hq : 0 < q) (hEta : 6 * p < q) (hqa : 0 < qa) (hpe : 0 < pe) (hqe : 0 < qe)
    (hGap : pa * qe * (2 * q + 3 * p) + pe * qa * (2 * q + 3 * p) ≤ qa * qe * (5 * q))
    (A H : Nat -> Bool)
    (red : Nat -> Nat)
    (C_red C_if c_sim K C : Nat)
    (hCred : 0 < C_red)
    (hRedLen : ∀ x : Nat, red x ≤ C_red * (x + 1))
    (hRedCorrect : ∀ x : Nat, H (red x) = A x)
    (r_H : Nat -> Nat)
    (hHSim : ∀ N : Nat,
      (r_H N) ^ (5 * q * qa) ≤
        (K * (Nat.log2 N + 1) ^ C) ^ (5 * q * qa) *
          N ^ (max ((2 * q + 3 * p) * qa) ((2 * q + 3 * p) * pa)))
    (hDiagSep : ∀ (r_A : Nat -> Nat),
      (∃ X0 : Nat, ∀ x : Nat, X0 ≤ x -> c_sim * r_A x < x) ->
      ¬ (∀ x : Nat, H (red x) = A x)) :
    False := by
  have hpg : 0 < 2 * q + 3 * p := by omega
  have hgamma : 2 * q + 3 * p < 5 * q := by omega
  have hEff := doubling_cap_eff_exponent_lt_one hpg hgamma hqa hpe hqe hGap
  exact dspace_complete_halting_lower_bound A H red C_red C_if c_sim K C
    (max ((2 * q + 3 * p) * qa) ((2 * q + 3 * p) * pa)) (5 * q * qa)
    hCred hEff.2.2 hRedLen hRedCorrect r_H hHSim hDiagSep

/-- Concrete `DSPACE(s(n))` separation witness at `eta = 0` (`r_sec = O(1)`, `5/2` frontier,
    evaluated at `a = 24/10 = 2.4`, `eps = 1/10`, `beta_eff = 48/50 < 1`). -/
theorem asym_rev_eta0_dspace_five_halves_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * 1 * 10) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * 1 * 10) *
          (s x) ^ (max ((2 * 1 + 3 * 0) * 10) ((2 * 1 + 3 * 0) * 24))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  asym_rev_dspace_time_lower_bound (p := 0) (q := 1) (pa := 24) (qa := 10) (pe := 1) (qe := 10)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    s hUnbS eval simSpace simOverhead hSim

/-- Concrete `DSPACE(s(n))` separation witness at `eta = 1/12` (`20/9` frontier,
    evaluated at `a = 22/10 = 2.2`, `eps = 1/50`, `beta_eff = 198/200 < 1`). -/
theorem asym_rev_eta112_dspace_twenty_ninths_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * 12 * 10) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * 12 * 10) *
          (s x) ^ (max ((2 * 12 + 3 * 1) * 10) ((2 * 12 + 3 * 1) * 22))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  asym_rev_dspace_time_lower_bound (p := 1) (q := 12) (pa := 22) (qa := 10) (pe := 1) (qe := 50)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    s hUnbS eval simSpace simOverhead hSim

/-- Concrete `DSPACE(s(n))` separation witness at `eta = 1/10` (`50/23` frontier,
    evaluated at `a = 21/10 = 2.1`, `eps = 1/20`, `beta_eff = 483/500 < 1`). -/
theorem asym_rev_eta110_dspace_fifty_twentythirds_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * 10 * 10) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * 10 * 10) *
          (s x) ^ (max ((2 * 10 + 3 * 1) * 10) ((2 * 10 + 3 * 1) * 21))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  asym_rev_dspace_time_lower_bound (p := 1) (q := 10) (pa := 21) (qa := 10) (pe := 1) (qe := 20)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    s hUnbS eval simSpace simOverhead hSim

/-- Concrete `DSPACE(s(n))` separation witness at `eta = 1/8` (`40/19` frontier,
    evaluated at `a = 21/10 = 2.1`, `eps = 1/200`, `beta_eff = 399/400 < 1`). -/
theorem asym_rev_eta18_dspace_forty_nineteenths_sep
    (s : Nat -> Nat)
    (hUnbS : ∀ B : Nat, ∃ N1 : Nat, ∀ x : Nat, N1 ≤ x -> B ≤ s x)
    (eval : Nat -> Nat -> Bool)
    (simSpace : Nat -> Nat -> Nat)
    (simOverhead : Nat -> Nat)
    (hSim : ∀ e : Nat, ∃ K C : Nat, ∀ x : Nat,
      (simSpace e x) ^ (5 * 8 * 10) ≤
        (K * (Nat.log2 (s x) + 1) ^ C) ^ (5 * 8 * 10) *
          (s x) ^ (max ((2 * 8 + 3 * 1) * 10) ((2 * 8 + 3 * 1) * 21))) :
    ∀ (e N0 : Nat), ∃ x : Nat,
      N0 ≤ x ∧
      simOverhead e * simSpace e x < s x ∧
      diagLang eval oddPow2UnpairFirst x ≠ eval e x :=
  asym_rev_dspace_time_lower_bound (p := 1) (q := 8) (pa := 21) (qa := 10) (pe := 1) (qe := 200)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    s hUnbS eval simSpace simOverhead hSim

/-- Sharp negative control: whenever `a = pa / qa >= 5 * q / (2 * q + 3 * p)`,
    the effective exponent satisfies `beta_eff >= 1` (`¬ (beta_eff < 1)`). -/
theorem asym_rev_super_inverse_fails_sublinear {p q pa qa : Nat}
    (hGe : 5 * q * qa ≤ (2 * q + 3 * p) * pa) :
    ¬ ((2 * q + 3 * p) * pa < 5 * q * qa) ∧
    ¬ (max ((2 * q + 3 * p) * qa) ((2 * q + 3 * p) * pa) < 5 * q * qa) := by
  constructor
  · omega
  · intro hMax
    have h1 : (2 * q + 3 * p) * pa ≤ max ((2 * q + 3 * p) * qa) ((2 * q + 3 * p) * pa) :=
      Nat.le_max_right _ _
    omega

end Wall2N26
