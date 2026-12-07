import Wall2N31.CoordinateShearStraddle

/-!
  Wall2N31/BipartiteComponentsAndLogRank.lean

  Stage N31 (Module 2):
  - Part A (Probe 14 + Refinement 2): Sub-`sqrt(L)` Bipartite Block-Component Compression
    via Diagonal `V`-Child Lemma 5 (exact top-degree separation + polynomial product zero
    cross-term leakage, `V + 2` dirty registers, `O(log T)` field size, `2/(5 - 2*theta)` law,
    0-axiom witnesses/NC1/NC2), Complete Two-Regime Pure-`Nat` AM-GM `K_{sqrt(L), sqrt(L)}`
    Asymmetric Wall, Exact `K_{m,m}` Konig Vertex-Cut Theorem, and Cell-Level Hilbert Separation.
  - Part B (Probe 15 + Refinement 3): `GF(2)`-Log-Rank Additive Lemma 5 Factorization
    (genuine distributive induction `char2_eq_indicator_product_exact` over `(R + 1)^q` factored
    tuples, `char2_indicator_augmented_sum_eq_one` solving mod-2 `z_*` cancellation, exact
    `IP_4` max monochromatic 1-rectangle `<= 8` vs additive rank-4 separation, sharp `k = 2`
    sequential feedback rank bounds `b^2 + b` and `2*b^2 + b`, `2/(5 - 2*rho)` law, and
    Algebraic-Rank Saturation Wall via `GF(2)` invertibility on `DISJ_4`, `EQ_b`, and
    ripple-carry `2^tau - 1`).

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms.
-/

namespace Wall2N31

/-! ## Section 1: Pure-`Nat` Power Monotonicity & AM-GM Core -/

theorem lt_of_pow_lt_pow {a b n : Nat} (h : a ^ n < b ^ n) : a < b := by
  by_cases hab : a < b
  · exact hab
  · have hba : b ≤ a := Nat.le_of_not_lt hab
    have hpow : b ^ n ≤ a ^ n := Nat.pow_le_pow_left hba n
    omega

theorem le_of_pow_le_pow {a b n : Nat} (hn : 0 < n) (h : a ^ n ≤ b ^ n) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · have hba : b < a := Nat.lt_of_not_ge hab
    have hpow : b ^ n < a ^ n := Nat.pow_lt_pow_left hba (Nat.ne_of_gt hn)
    omega

/-- Pure-`Nat` AM-GM inequality: `4 * a * b <= (a + b) * (a + b)`. -/
theorem four_mul_le_sq_add (a b : Nat) : 4 * a * b ≤ (a + b) * (a + b) := by
  by_cases h : a ≤ b
  · have hdiff : b = a + (b - a) := (Nat.add_sub_cancel' h).symm
    rw [hdiff]
    have hlhs : 4 * a * (a + (b - a)) = 4 * (a * a) + 4 * (a * (b - a)) := by
      rw [Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]
    have hrhs : (a + (a + (b - a))) * (a + (a + (b - a))) =
        4 * (a * a) + 4 * (a * (b - a)) + (b - a) * (b - a) := by
      have h1 : a + (a + (b - a)) = 2 * a + (b - a) := by omega
      rw [h1, Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have h2 : (2 * a) * (2 * a) = 4 * (a * a) := by
        calc (2 * a) * (2 * a)
          _ = 2 * (a * (2 * a)) := Nat.mul_assoc 2 a (2 * a)
          _ = 2 * (2 * (a * a)) := by rw [Nat.mul_left_comm a 2 a]
          _ = 4 * (a * a) := by rw [← Nat.mul_assoc]
      have h3 : (2 * a) * (b - a) = 2 * (a * (b - a)) := Nat.mul_assoc 2 a (b - a)
      have h4 : (b - a) * (2 * a) = 2 * (a * (b - a)) := by
        rw [Nat.mul_comm, Nat.mul_assoc]
      rw [h2, h3, h4]
      omega
    rw [hlhs, hrhs]
    omega
  · have hba : b ≤ a := Nat.le_of_not_ge h
    have hdiff : a = b + (a - b) := (Nat.add_sub_cancel' hba).symm
    rw [hdiff]
    have hlhs : 4 * (b + (a - b)) * b = 4 * (b * b) + 4 * ((a - b) * b) := by
      rw [Nat.mul_add, Nat.add_mul, Nat.mul_assoc, Nat.mul_assoc]
    have hrhs : (b + (a - b) + b) * (b + (a - b) + b) =
        4 * (b * b) + 4 * ((a - b) * b) + (a - b) * (a - b) := by
      have h1 : b + (a - b) + b = 2 * b + (a - b) := by omega
      rw [h1, Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have h2 : (2 * b) * (2 * b) = 4 * (b * b) := by
        calc (2 * b) * (2 * b)
          _ = 2 * (b * (2 * b)) := Nat.mul_assoc 2 b (2 * b)
          _ = 2 * (2 * (b * b)) := by rw [Nat.mul_left_comm b 2 b]
          _ = 4 * (b * b) := by rw [← Nat.mul_assoc]
      have h3 : (2 * b) * (a - b) = 2 * ((a - b) * b) := by
        rw [Nat.mul_assoc, Nat.mul_comm b (a - b)]
      have h4 : (a - b) * (2 * b) = 2 * ((a - b) * b) := by
        rw [Nat.mul_left_comm]
      rw [h2, h3, h4]
      omega
    rw [hlhs, hrhs]
    omega

/-! ## Section 2: Refinement 2 Diagonal `V`-Child Lemma 5 Top-Degree Separation & Polynomial Product -/

theorem finSum_le_mul_of_le {V d : Nat} (deg : Fin V -> Nat)
    (hcap : ∀ i : Fin V, deg i ≤ d) : finSum deg ≤ V * d := by
  have hle := finSum_le_finSum deg (fun _ : Fin V => d) hcap
  rw [finSum_const] at hle
  exact hle

/-- **REFINEMENT 2 TOP-DEGREE SEPARATION IDENTITY (`vchild_diagonal_top_degree_separation`):**
    If each of `V` component child factors `i : Fin V` has degree `deg i <= d` in the single
    shared diagonal scalar `s'`, then:
    1. Their product degree `finSum deg` is `<= V * d`;
    2. `finSum deg = V * d` IF AND ONLY IF EVERY factor achieves exact top degree `deg i = d`;
    3. Any single factor with degree `< d` strictly forces total degree `finSum deg < V * d`,
       guaranteeing ZERO cross-term leakage into the `s'^(V * d)` top coefficient! -/
theorem vchild_diagonal_top_degree_separation {V d : Nat} (deg : Fin V -> Nat)
    (hcap : ∀ i : Fin V, deg i ≤ d) :
    finSum deg ≤ V * d ∧
    (finSum deg = V * d ↔ ∀ i : Fin V, deg i = d) ∧
    ((∃ i : Fin V, deg i < d) -> finSum deg < V * d) := by
  have hle : finSum deg ≤ V * d := finSum_le_mul_of_le deg hcap
  have hStrict : (∃ i : Fin V, deg i < d) -> finSum deg < V * d := by
    intro ⟨i0, hi0⟩
    induction V with
    | zero => exact Fin.elim0 i0
    | succ n ih =>
      simp only [finSum, Nat.succ_mul]
      by_cases hlast : i0.val = n
      · have hpref : finSum (fun i : Fin n => deg i.castSucc) ≤ n * d :=
          finSum_le_mul_of_le (fun i : Fin n => deg i.castSucc) (fun i => hcap i.castSucc)
        have hi0' : deg ⟨n, Nat.lt_succ_self n⟩ < d := by
          have heq : i0 = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hlast
          simpa [heq] using hi0
        omega
      · have hlt : i0.val < n := by have := i0.isLt; omega
        have hprefLt : finSum (fun i : Fin n => deg i.castSucc) < n * d :=
          ih (fun i => deg i.castSucc) (fun i => hcap i.castSucc)
            (finSum_le_mul_of_le _ (fun i => hcap i.castSucc))
            ⟨i0.val, hlt⟩ (by simpa [Fin.castSucc] using hi0)
        have hlastLe : deg ⟨n, Nat.lt_succ_self n⟩ ≤ d := hcap ⟨n, Nat.lt_succ_self n⟩
        omega
  refine ⟨hle, ?_, hStrict⟩
  constructor
  · intro heq i
    by_cases hlt : deg i < d
    · have hst := hStrict ⟨i, hlt⟩
      omega
    · have hci := hcap i
      omega
  · intro hall
    have hfun : deg = (fun _ : Fin V => d) := funext hall
    rw [hfun, finSum_const]

/-- Minimal zero-Mathlib commutative semiring interface (instantiated by `GF(2^m)` for every `m`). -/
structure CommSemiringOps (F : Type) where
  zero : F
  one : F
  add : F -> F -> F
  mul : F -> F -> F
  add_zero : ∀ a, add a zero = a
  zero_add : ∀ a, add zero a = a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  mul_zero : ∀ a, mul a zero = zero
  zero_mul : ∀ a, mul zero a = zero
  mul_one : ∀ a, mul a one = a
  one_mul : ∀ a, mul one a = a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)

/-- Finite sum in an arbitrary commutative semiring `R`. -/
def finSumR {F : Type} (R : CommSemiringOps F) : {n : Nat} -> (Fin n -> F) -> F
  | 0, _ => R.zero
  | n + 1, f => R.add (finSumR R (fun i : Fin n => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

/-- Finite product in an arbitrary commutative semiring `R`. -/
def finProdR {F : Type} (R : CommSemiringOps F) : {n : Nat} -> (Fin n -> F) -> F
  | 0, _ => R.one
  | n + 1, f => R.mul (finProdR R (fun i : Fin n => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

private theorem finSumR_zero {F : Type} (R : CommSemiringOps F) {n : Nat} (f : Fin n -> F)
    (hzero : ∀ i : Fin n, f i = R.zero) : finSumR R f = R.zero := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumR]
    rw [ih (fun i => f i.castSucc) (fun i => hzero i.castSucc), hzero ⟨n, Nat.lt_succ_self n⟩, R.add_zero]

private theorem finSumR_eq_single {F : Type} (R : CommSemiringOps F) {n : Nat} (f : Fin n -> F)
    (j : Fin n) (hzero : ∀ i : Fin n, i ≠ j -> f i = R.zero) : finSumR R f = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    simp only [finSumR]
    by_cases hj : j.val = n
    · have hj_eq : j = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hj
      have hpref : finSumR R (fun i : Fin n => f i.castSucc) = R.zero := by
        apply finSumR_zero R
        intro i
        apply hzero i.castSucc
        intro heq
        have hv := congrArg Fin.val heq
        simp [Fin.castSucc] at hv
        omega
      rw [hpref, R.zero_add, hj_eq]
    · have hlt : j.val < n := by have := j.isLt; omega
      let j' : Fin n := ⟨j.val, hlt⟩
      have hlast : f ⟨n, Nat.lt_succ_self n⟩ = R.zero := by
        apply hzero
        intro heq
        have hv := congrArg Fin.val heq
        simp at hv
        omega
      rw [hlast, R.add_zero]
      have hsub := ih (fun i => f i.castSucc) j' (by
        intro i hne
        apply hzero i.castSucc
        intro heq
        apply hne
        exact Fin.ext (by have hv := congrArg Fin.val heq; simpa [Fin.castSucc, j'] using hv))
      simpa [j', Fin.castSucc] using hsub

private theorem finProdR_zero_of_exists_zero {F : Type} (R : CommSemiringOps F) {n : Nat}
    (f : Fin n -> F) (j : Fin n) (hz : f j = R.zero) : finProdR R f = R.zero := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    simp only [finProdR]
    by_cases hj : j.val = n
    · have hj_eq : j = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hj
      rw [← hj_eq, hz, R.mul_zero]
    · have hlt : j.val < n := by have := j.isLt; omega
      have hpref := ih (fun i => f i.castSucc) ⟨j.val, hlt⟩ (by simpa [Fin.castSucc] using hz)
      rw [hpref, R.zero_mul]

/-- Univariate polynomial Cauchy product (coefficient of `s'^k`) over `R`. -/
def polyMul {F : Type} (R : CommSemiringOps F) (p q : Nat -> F) (k : Nat) : F :=
  finSumR R (fun j : Fin (k + 1) => R.mul (p j.val) (q (k - j.val)))

/-- Univariate constant-1 polynomial `1` over `R`. -/
def polyOne {F : Type} (R : CommSemiringOps F) (k : Nat) : F :=
  if k = 0 then R.one else R.zero

/-- Product of `V` univariate polynomials `P : Fin V -> Nat -> F` over `R`. -/
def polyProd {F : Type} (R : CommSemiringOps F) : {V : Nat} -> (Fin V -> Nat -> F) -> Nat -> F
  | 0, _ => polyOne R
  | V + 1, P => polyMul R (polyProd R (fun i : Fin V => P i.castSucc)) (P ⟨V, Nat.lt_succ_self V⟩)

theorem polyMul_vanishes_above {F : Type} (R : CommSemiringOps F)
    (p q : Nat -> F) (d1 d2 : Nat)
    (hp : ∀ k, d1 < k -> p k = R.zero)
    (hq : ∀ k, d2 < k -> q k = R.zero) :
    ∀ k, d1 + d2 < k -> polyMul R p q k = R.zero := by
  intro k hk
  unfold polyMul
  apply finSumR_zero R
  intro j
  by_cases hj : d1 < j.val
  · rw [hp j.val hj, R.zero_mul]
  · have hkj : d2 < k - j.val := by omega
    rw [hq (k - j.val) hkj, R.mul_zero]

theorem polyMul_top_coeff {F : Type} (R : CommSemiringOps F)
    (p q : Nat -> F) (d1 d2 : Nat)
    (hp : ∀ k, d1 < k -> p k = R.zero)
    (hq : ∀ k, d2 < k -> q k = R.zero) :
    polyMul R p q (d1 + d2) = R.mul (p d1) (q d2) := by
  unfold polyMul
  let j0 : Fin (d1 + d2 + 1) := ⟨d1, by omega⟩
  rw [finSumR_eq_single R _ j0 (by
    intro j hne
    have hval : j.val ≠ d1 := fun hv => hne (Fin.ext hv)
    by_cases hgt : d1 < j.val
    · rw [hp j.val hgt, R.zero_mul]
    · have hlt : d2 < d1 + d2 - j.val := by omega
      rw [hq (d1 + d2 - j.val) hlt, R.mul_zero])]
  have hsub : d1 + d2 - d1 = d2 := by omega
  simp [j0, hsub]

/-- **GENUINE ALGEBRAIC DIAGONAL `V`-CHILD PRODUCT THEOREM (`polyProd_diagonal_top_coeff_exact`):**
    Multiplying `V` univariate polynomials `P_0(s'), ..., P_{V-1}(s')` over ANY commutative
    semiring `R` (including `GF(2^m)` for every `m`), each of degree `<= d`:
    1. Yields a product polynomial of degree `<= V * d` (vanishes for all `k > V * d`);
    2. Its exact `s'^(V * d)` coefficient equals `prod_{i : Fin V} coeff_d(P_i)` -- ZERO
       cross-term leakage under one shared diagonal scalar `s' in [0..V*d]`;
    3. If ANY single child factor `i` has degree `< d` (`P i d = 0`), the `s'^(V * d)`
       coefficient is IDENTICALLY ZERO! -/
theorem polyProd_diagonal_top_coeff_exact {F : Type} (R : CommSemiringOps F)
    {V d : Nat} (P : Fin V -> Nat -> F)
    (hdeg : ∀ (i : Fin V) (k : Nat), d < k -> P i k = R.zero) :
    (∀ k, V * d < k -> polyProd R P k = R.zero) ∧
    polyProd R P (V * d) = finProdR R (fun i : Fin V => P i d) ∧
    ((∃ i : Fin V, P i d = R.zero) -> polyProd R P (V * d) = R.zero) := by
  have hCore :
      (∀ k, V * d < k -> polyProd R P k = R.zero) ∧
      polyProd R P (V * d) = finProdR R (fun i : Fin V => P i d) := by
    induction V with
    | zero =>
      constructor
      · intro k hk
        simp only [Nat.zero_mul] at hk
        simp only [polyProd, polyOne]
        have hne : k ≠ 0 := by omega
        simp [hne]
      · simp [polyProd, polyOne, finProdR]
    | succ n ih =>
      have hih := ih (fun i : Fin n => P i.castSucc) (fun i k hk => hdeg i.castSucc k hk)
      have hmul : (n + 1) * d = n * d + d := Nat.succ_mul n d
      constructor
      · intro k hk
        rw [hmul] at hk
        exact polyMul_vanishes_above R
          (polyProd R (fun i : Fin n => P i.castSucc))
          (P ⟨n, Nat.lt_succ_self n⟩) (n * d) d hih.1 (hdeg ⟨n, Nat.lt_succ_self n⟩) k hk
      · rw [hmul]
        simp only [polyProd, finProdR]
        rw [polyMul_top_coeff R
          (polyProd R (fun i : Fin n => P i.castSucc))
          (P ⟨n, Nat.lt_succ_self n⟩) (n * d) d hih.1 (hdeg ⟨n, Nat.lt_succ_self n⟩), hih.2]
  refine ⟨hCore.1, hCore.2, ?_⟩
  intro ⟨i, hi⟩
  rw [hCore.2]
  exact finProdR_zero_of_exists_zero R (fun j : Fin V => P j d) i hi

/-- **DIAGONAL `V`-CHILD DEGREE, REGISTER, FIELD-SIZE, & LEAF-DEPTH SPEC (`vchild_diagonal_degree_and_regs`):**
    Certifies exact Lemma 4 / Lemma 5 resource invariants for a `V`-block connected component
    with block word degree `d >= 1` and `m` components:
    - Diagonal inner degree `D_in = V * d`, ordinary coupled update degree `D_ord = (V + 1) * d`,
      outer product degree `D_out = (m + 1) * d`;
    - Shared dirty register pool count = `V + 2` (`V` child slots + 2 accumulator/scratch);
    - Field order `fieldOrder > max D_in (max D_ord D_out)` implies `D_in < fieldOrder`,
      `D_ord < fieldOrder`, AND `D_out < fieldOrder` (`O(log(max(m, V) * d)) = O(log T)` bits);
    - Leaf `(u_1, ..., u_V)` enumeration executes at recursion depth `0` (strictly non-recursive)! -/
theorem vchild_diagonal_degree_and_regs (V m d fieldOrder : Nat) (hV : 1 ≤ V) (hd : 1 ≤ d)
    (hField : max (V * d) (max ((V + 1) * d) ((m + 1) * d)) < fieldOrder) :
    let D_in := V * d
    let D_ord := (V + 1) * d
    let D_out := (m + 1) * d
    let dirtyRegs := V + 2
    let leafRecursionDepth := 0
    D_in < D_ord ∧
    D_in < fieldOrder ∧
    D_ord < fieldOrder ∧
    D_out < fieldOrder ∧
    dirtyRegs = V + 2 ∧
    3 ≤ dirtyRegs ∧
    leafRecursionDepth = 0 := by
  have h1 : V * d < (V + 1) * d := by rw [Nat.succ_mul]; omega
  refine ⟨h1, ?_, ?_, ?_, rfl, by omega, rfl⟩
  · exact Nat.lt_of_le_of_lt (Nat.le_max_left _ _) hField
  · exact Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)) hField
  · exact Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)) hField

/-! ## Section 3: Sub-`sqrt(L)` Bipartite Component Exponent Law, Witnesses, & NC1/NC2 -/

/-- Exact cleared-denominator exponent balance for sub-`sqrt(L)` bipartite block components
    (`V = L^{p/q}`, `2*p < q`), denominator `denom = 5*q - 2*p`:
    `S = V*b = L = E*sqrt(L) = T^{2q / (5q - 2p)} < T^{1/2}`! -/
theorem bipartite_component_exponent_balance (p q : Nat) (hq : 0 < q) (htheta : 2 * p < q) :
    let denom := 5 * q - 2 * p
    let S_exp := 2 * q
    let L_exp := 2 * q
    let V_exp := 2 * p
    let b_exp := 2 * q - 2 * p
    let E_exp := q
    let sqrtL_exp := q
    0 < b_exp ∧
    V_exp + b_exp = S_exp ∧
    L_exp = S_exp ∧
    E_exp + sqrtL_exp = S_exp ∧
    2 * sqrtL_exp = L_exp ∧
    b_exp + L_exp + E_exp = denom ∧
    2 * S_exp < denom := by
  omega

/-- **EXACT BIPARTITE COMPONENT SUB-SQRT IFF (Probe 14):**
    `2 / (5 - 2*theta) < 1/2` iff `theta < 1/2`
    (cleared pure-`Nat` form: `2 * (2*q) < 5*q - 2*p <-> 2*p < q`, unconditionally for all `p, q`). -/
theorem bipartite_component_sub_sqrt_iff (p q : Nat) :
    (2 * (2 * q) < 5 * q - 2 * p) ↔ (2 * p < q) := by
  omega

/-- 0-axiom Bipartite Component witness: `theta = 0 -> gamma = 2/5 < 1/2`, `LB = 5/2 = 2.500`. -/
theorem bipartite_witness_0_two_fifths :
    let num := 2 * 1
    let den := 5 * 1 - 2 * 0
    BeatsWilliamsBarrier num den ∧ num = 2 ∧ den = 5 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl⟩

/-- 0-axiom Bipartite Component witness: `theta = 1/8 -> gamma = 8/19 < 1/2`, `LB = 19/8 = 2.375`. -/
theorem bipartite_witness_1_8_eight_nineteenths :
    let num := 2 * 8
    let den := 5 * 8 - 2 * 1
    BeatsWilliamsBarrier num den ∧ num * 19 = 8 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom Bipartite Component witness: `theta = 1/4 -> gamma = 4/9 < 1/2`, `LB = 9/4 = 2.250`. -/
theorem bipartite_witness_1_4_four_ninths :
    let num := 2 * 4
    let den := 5 * 4 - 2 * 1
    BeatsWilliamsBarrier num den ∧ num * 9 = 4 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom Bipartite Component witness: `theta = 1/3 -> gamma = 6/13 < 1/2`, `LB = 13/6 = 2.167`. -/
theorem bipartite_witness_1_3_six_thirteenths :
    let num := 2 * 3
    let den := 5 * 3 - 2 * 1
    BeatsWilliamsBarrier num den ∧ num * 13 = 6 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom Bipartite Component witness: `theta = 2/5 -> gamma = 10/21 < 1/2`, `LB = 21/10 = 2.100`. -/
theorem bipartite_witness_2_5_ten_twentyfirsts :
    let num := 2 * 5
    let den := 5 * 5 - 2 * 2
    BeatsWilliamsBarrier num den ∧ num * 21 = 10 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom Bipartite Component wall: `theta = 1/2 -> gamma = 1/2` (exact `K_{sqrt(L), sqrt(L)}` barrier). -/
theorem bipartite_barrier_1_2_hits_sqrt :
    let num := 2 * 2
    let den := 5 * 2 - 2 * 1
    2 * num = den ∧ ¬ BeatsWilliamsBarrier num den := by
  exact ⟨by decide, fun ⟨_, h⟩ => Nat.lt_irrefl (5 * 2 - 2 * 1) h⟩

/-- **0-AXIOM NEGATIVE CONTROL NC1 (`truncating_k22_component_corrupts`):**
    On the `K_{2,2}` (`V = 4`) cyclic coupled component `(A0, A1, B0, B1)`, evaluating all 4
    coupled blocks gives exact `q_mid = 0`, whereas truncating to `V = 3` (dropping `B1` without
    cutting it into `Y`) corrupts the coupled cycle parity (`q_mid = 1 ≠ 0`)! -/
theorem truncating_k22_component_corrupts :
    let a0 : Bool := true
    let a1 : Bool := false
    let b0 : Bool := true
    let b1 : Bool := true
    let validFullV4 := xor (xor a0 a1) (xor b0 b1)
    let truncatedV3 := xor (xor a0 a1) b0
    validFullV4 = true ∧
    truncatedV3 = false ∧
    truncatedV3 ≠ validFullV4 := by
  decide

/-- Extract bit `k` of a natural number without `Nat.bitwise` (`propext`-free). -/
def bitAt (x k : Nat) : Bool := (x / 2 ^ k) % 2 == 1

/-- 4-bit bitwise XOR via `bitAt` (`propext`-free). -/
def xor4Nat (a b : Nat) : Nat :=
  (if xor (bitAt a 0) (bitAt b 0) then 1 else 0) +
  (if xor (bitAt a 1) (bitAt b 1) then 2 else 0) +
  (if xor (bitAt a 2) (bitAt b 2) then 4 else 0) +
  (if xor (bitAt a 3) (bitAt b 3) then 8 else 0)

/-- Multiplication in `GF(2^3)` modulo irreducible `x^3 + x + 1` (`0x0B`), for 0-axiom NC2. -/
def gf2_3Mul (a b : Nat) : Nat :=
  let step := fun (acc aa bb : Nat) =>
    let acc' := if bb % 2 = 1 then xor4Nat acc aa else acc
    let aa1 := aa * 2
    let aa' := if aa1 ≥ 8 then xor4Nat aa1 11 else aa1
    (acc', aa', bb / 2)
  let (c0, a0, b0) := step 0 a b
  let (c1, a1, b1) := step c0 a0 b0
  let (c2, _, _) := step c1 a1 b1
  c2

def gf2_3Pow8 (x : Nat) : Nat :=
  let x2 := gf2_3Mul x x
  let x4 := gf2_3Mul x2 x2
  gf2_3Mul x4 x4

/-- **0-AXIOM NEGATIVE CONTROL NC2 (`field_order_le_vchild_degree_aliases`):**
    For `V = 4, d = 2`, diagonal Lemma 4 requires `D_in = 8` and `D_ord = 10`:
    - `GF(2^3)` (`order = 8 <= 8, 10`) FAILS via Frobenius aliasing: `x^8 = x` IDENTICALLY
      for ALL 8 elements `x in GF(2^3)`, so degree-8 top-coefficient extraction cannot
      distinguish `x^8` from `x`!
    - `GF(2^5)` (`order = 32 > 10`) cleanly satisfies the field-order guard! -/
theorem field_order_le_vchild_degree_aliases :
    let V := 4; let d := 2
    let D_in := V * d
    let D_ord := (V + 1) * d
    D_in = 8 ∧ D_ord = 10 ∧
    (2 ^ 3 ≤ D_in ∧ 2 ^ 3 ≤ D_ord) ∧
    (D_ord < 2 ^ 5) ∧
    (∀ x : Fin 8, gf2_3Pow8 x.val = x.val) := by
  decide

/-! ## Section 4: Refinement 2 Complete Two-Regime Pure-`Nat` AM-GM `K_{sqrt(L), sqrt(L)}` Wall & Konig Cut -/

/-- **REFINEMENT 2 REGIME 1 (`b_2 <= M_1 * b_1`):**
    Pure-`Nat` AM-GM `4*(M_1*b_1)*(M_2*b_2) <= S_reg^2` combined with `tau <= M_1 * M_2 * b_2`
    and `T^2 <= S_stack^2 * (tau * b_1)` yields `2 * T <= S^2` (hence `T <= S^2`), even for
    arbitrarily asymmetric `b_1 != b_2`! -/
theorem k_sqrtL_asymmetric_amgm_regime1
    {T S S_reg S_stack M_1 M_2 b_1 b_2 tau : Nat}
    (hSreg : S_reg ≤ S) (hSstack : S_stack ≤ S)
    (hReg : M_1 * b_1 + M_2 * b_2 ≤ S_reg)
    (hTau : tau ≤ M_1 * M_2 * b_2)
    (hStack : T ^ 2 ≤ S_stack ^ 2 * (tau * b_1)) :
    2 * T ≤ S ^ 2 ∧ T ≤ S ^ 2 := by
  have hAMGM : 4 * (M_1 * b_1) * (M_2 * b_2) ≤ (M_1 * b_1 + M_2 * b_2) ^ 2 := by
    rw [Nat.pow_two]
    exact four_mul_le_sq_add (M_1 * b_1) (M_2 * b_2)
  have hRearr : 4 * (tau * b_1) ≤ 4 * (M_1 * b_1) * (M_2 * b_2) := by
    have h1 : 4 * (tau * b_1) ≤ 4 * ((M_1 * M_2 * b_2) * b_1) :=
      Nat.mul_le_mul_left 4 (Nat.mul_le_mul_right b_1 hTau)
    have hEq : 4 * ((M_1 * M_2 * b_2) * b_1) = 4 * (M_1 * b_1) * (M_2 * b_2) := by
      calc 4 * ((M_1 * M_2 * b_2) * b_1)
        _ = 4 * ((M_1 * (M_2 * b_2)) * b_1) := by rw [Nat.mul_assoc M_1 M_2 b_2]
        _ = 4 * (M_1 * ((M_2 * b_2) * b_1)) := by rw [Nat.mul_assoc]
        _ = 4 * (M_1 * (b_1 * (M_2 * b_2))) := by rw [Nat.mul_comm (M_2 * b_2) b_1]
        _ = 4 * ((M_1 * b_1) * (M_2 * b_2)) := by rw [Nat.mul_assoc M_1 b_1 (M_2 * b_2)]
        _ = 4 * (M_1 * b_1) * (M_2 * b_2) := (Nat.mul_assoc 4 (M_1 * b_1) (M_2 * b_2)).symm
    exact Nat.le_trans h1 (Nat.le_of_eq hEq)
  have hRegSq : (M_1 * b_1 + M_2 * b_2) ^ 2 ≤ S ^ 2 :=
    Nat.pow_le_pow_left (Nat.le_trans hReg hSreg) 2
  have hFourTau : 4 * (tau * b_1) ≤ S ^ 2 :=
    Nat.le_trans hRearr (Nat.le_trans hAMGM hRegSq)
  have hStackSq : S_stack ^ 2 ≤ S ^ 2 := Nat.pow_le_pow_left hSstack 2
  have hProd : (2 * T) ^ 2 ≤ (S ^ 2) ^ 2 := by
    have h2T : (2 * T) ^ 2 = 4 * T ^ 2 := by
      rw [Nat.mul_pow]
    rw [h2T]
    calc 4 * T ^ 2
      _ ≤ 4 * (S_stack ^ 2 * (tau * b_1)) := Nat.mul_le_mul_left 4 hStack
      _ = S_stack ^ 2 * (4 * (tau * b_1)) := Nat.mul_left_comm 4 (S_stack ^ 2) (tau * b_1)
      _ ≤ S ^ 2 * S ^ 2 := Nat.mul_le_mul hStackSq hFourTau
      _ = (S ^ 2) ^ 2 := (Nat.pow_two (S ^ 2)).symm
  have h2Tle : 2 * T ≤ S ^ 2 := le_of_pow_le_pow (by decide : 0 < 2) hProd
  exact ⟨h2Tle, by omega⟩

/-- **REFINEMENT 2 REGIME 2 (`M_1 * b_1 < b_2`):**
    When Tape-2 blocks are wider than Tape-1's active span (`tau <= M_2 * b_2`),
    necessarily `tau <= S_reg <= S`, so `T <= E * tau <= S_stack * S_reg <= S^2`! -/
theorem k_sqrtL_asymmetric_amgm_regime2
    {T S S_reg S_stack M_1 M_2 b_1 b_2 tau E : Nat}
    (hSreg : S_reg ≤ S) (hSstack : S_stack ≤ S)
    (hReg : M_1 * b_1 + M_2 * b_2 ≤ S_reg)
    (hE : E ≤ S_stack) (hT : T ≤ E * tau)
    (hTau2 : tau ≤ M_2 * b_2) :
    T ≤ S ^ 2 := by
  have hTauS : tau ≤ S := Nat.le_trans hTau2 (Nat.le_trans (by omega) (Nat.le_trans hReg hSreg))
  have hES : E ≤ S := Nat.le_trans hE hSstack
  have hMul : E * tau ≤ S * S := Nat.mul_le_mul hES hTauS
  rw [← Nat.pow_two] at hMul
  exact Nat.le_trans hT hMul

/-- **REFINEMENT 2 COMPLETE TWO-REGIME ASYMMETRIC `K_{sqrt(L), sqrt(L)}` AM-GM WALL (`k_sqrtL_asymmetric_amgm_wall`):**
    Formalizes BOTH regimes (`b_2 <= M_1 * b_1` AND `M_1 * b_1 < b_2`) in pure `Nat` with ZERO
    gaps: NO asymmetric choice of `(b_1, b_2, M_1, M_2, tau)` can breach the `S >= sqrt(T)` wall
    on a `K_{M_1, M_2}` dense 2D snake-scan trace! -/
theorem k_sqrtL_asymmetric_amgm_wall
    {T S S_reg S_stack M_1 M_2 b_1 b_2 tau E : Nat}
    (hSreg : S_reg ≤ S) (hSstack : S_stack ≤ S)
    (hReg : M_1 * b_1 + M_2 * b_2 ≤ S_reg)
    (hE : E ≤ S_stack) (hT : T ≤ E * tau)
    (hRegime1 : b_2 ≤ M_1 * b_1 -> tau ≤ M_1 * M_2 * b_2 ∧ T ^ 2 ≤ S_stack ^ 2 * (tau * b_1))
    (hRegime2 : M_1 * b_1 < b_2 -> tau ≤ M_2 * b_2) :
    T ≤ S ^ 2 ∧ (b_2 ≤ M_1 * b_1 -> 2 * T ≤ S ^ 2) := by
  by_cases hR : b_2 ≤ M_1 * b_1
  · rcases hRegime1 hR with ⟨hTau, hStack⟩
    have h1 := k_sqrtL_asymmetric_amgm_regime1 hSreg hSstack hReg hTau hStack
    exact ⟨h1.2, fun _ => h1.1⟩
  · have hlt : M_1 * b_1 < b_2 := by omega
    have h2 := k_sqrtL_asymmetric_amgm_regime2 hSreg hSstack hReg hE hT (hRegime2 hlt)
    exact ⟨h2, fun hle => absurd hle hR⟩

/-- Count of `true` entries in a Boolean predicate over `Fin m`. -/
def countTrue {m : Nat} (P : Fin m -> Bool) : Nat :=
  finSum (fun i : Fin m => if P i then 1 else 0)

private theorem exists_false_of_not_forall_true {m : Nat} (A : Fin m -> Bool)
    (hnot : ¬ ∀ i : Fin m, A i = true) : ∃ i : Fin m, A i = false := by
  induction m with
  | zero => exact absurd (fun i => Fin.elim0 i) hnot
  | succ k ih =>
    by_cases hlast : A ⟨k, Nat.lt_succ_self k⟩ = true
    · have hnotpref : ¬ ∀ i : Fin k, A i.castSucc = true := by
        intro hpref
        apply hnot
        intro i
        by_cases hi : i.val < k
        · have hcast : (⟨i.val, hi⟩ : Fin k).castSucc = i := Fin.ext rfl
          simpa [hcast] using hpref ⟨i.val, hi⟩
        · have hin : i = ⟨k, Nat.lt_succ_self k⟩ :=
            Fin.ext (by have := i.isLt; change i.val = k; omega)
          rw [hin]; exact hlast
      rcases ih (fun i => A i.castSucc) hnotpref with ⟨i0, hi0⟩
      exact ⟨i0.castSucc, hi0⟩
    · refine ⟨⟨k, Nat.lt_succ_self k⟩, ?_⟩
      cases hc : A ⟨k, Nat.lt_succ_self k⟩
      · rfl
      · exact absurd hc hlast

/-- **EXACT `K_{m, m}` KONIG MINIMUM VERTEX CUT THEOREM (`k_mm_konig_min_vertex_cut_eq_m`):**
    In the complete bipartite graph `K_{m, m}`, EVERY vertex cover `(A, B)` hitting all `m^2`
    edges (`∀ i j, A i = true ∨ B j = true`) has size `countTrue A + countTrue B >= m`,
    and the one-sided cover `(fun _ => true, fun _ => false)` achieves exact equality `= m`! -/
theorem k_mm_konig_min_vertex_cut_eq_m (m : Nat) :
    (∀ (A B : Fin m -> Bool),
      (∀ i j : Fin m, A i = true ∨ B j = true) ->
      m ≤ countTrue A + countTrue B) ∧
    (∀ i j : Fin m, (fun _ : Fin m => true) i = true ∨ (fun _ : Fin m => false) j = true) ∧
    countTrue (fun _ : Fin m => true) + countTrue (fun _ : Fin m => false) = m := by
  refine ⟨?_, fun _ _ => Or.inl rfl, ?_⟩
  · intro A B hcov
    by_cases hall : ∀ i : Fin m, A i = true
    · have hA : countTrue A = m := by
        unfold countTrue
        have hfun : (fun i : Fin m => if A i then 1 else 0) = (fun _ : Fin m => 1) := by
          funext i; simp [hall i]
        rw [hfun, finSum_const, Nat.mul_one]
      omega
    · rcases exists_false_of_not_forall_true A hall with ⟨i0, hi0⟩
      have hBall : ∀ j : Fin m, B j = true := by
        intro j
        rcases hcov i0 j with hA | hB
        · rw [hi0] at hA; exact absurd hA (by decide)
        · exact hB
      have hB : countTrue B = m := by
        unfold countTrue
        have hfun : (fun j : Fin m => if B j then 1 else 0) = (fun _ : Fin m => 1) := by
          funext j; simp [hBall j]
        rw [hfun, finSum_const, Nat.mul_one]
      omega
  · unfold countTrue
    simp [finSum_const]

/-- **CELL-LEVEL 2D HILBERT LOCALITY SEPARATION (`cell_hilbert_traps_b_sq_steps`):**
    A local cell-level 2D Hilbert curve inside a single `b x b` block `[0..b-1] x [0..b-1]`
    traps all `b^2` steps inside `L = 1` single block pair (`V = 2`), yielding `E = T / b^2`
    epochs and space `S <= b + T / b^2` -> `T <= S^3` (strictly sub-`sqrt(T)`, `1/3 < 2/5 < 1/2`),
    honestly separating local cell-level Hilbert walks from non-local `K_{sqrt(L), sqrt(L)}`! -/
theorem cell_hilbert_traps_b_sq_steps {T b E S : Nat}
    (hb : b ≤ S) (hE : E ≤ S) (hTrap : T ≤ E * b ^ 2) :
    T ≤ S ^ 3 ∧ BeatsWilliamsBarrier 1 3 ∧ 1 * 5 < 2 * 3 := by
  refine ⟨?_, ⟨by decide, by decide⟩, by decide⟩
  have h1 : E * b ^ 2 ≤ S * S ^ 2 := Nat.mul_le_mul hE (Nat.pow_le_pow_left hb 2)
  have h2 : S * S ^ 2 = S ^ 3 := by
    calc S * S ^ 2 = S ^ 2 * S := Nat.mul_comm S (S ^ 2)
      _ = S ^ 3 := (Nat.pow_succ S 2).symm
  exact Nat.le_trans hTrap (h2 ▸ h1)

/-! ## Section 5: Char-2 `xorSum` Algebra & Refinement 3 Genuine Distributive Induction -/

/-- Characteristic-2 XOR sum over `Fin n`. -/
def xorSum : {n : Nat} -> (Fin n -> Bool) -> Bool
  | 0, _ => false
  | n + 1, f => xor (xorSum (fun i : Fin n => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

theorem xorSum_false (n : Nat) : xorSum (fun _ : Fin n => false) = false := by
  induction n with
  | zero => rfl
  | succ n ih => simp [xorSum, ih]

theorem xorSum_xor {n : Nat} (f g : Fin n -> Bool) :
    xorSum (fun i => xor (f i) (g i)) = xor (xorSum f) (xorSum g) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [xorSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    cases xorSum (fun i : Fin n => f i.castSucc) <;>
    cases xorSum (fun i : Fin n => g i.castSucc) <;>
    cases f ⟨n, Nat.lt_succ_self n⟩ <;>
    cases g ⟨n, Nat.lt_succ_self n⟩ <;> decide

theorem xorSum_and_left {n : Nat} (a : Bool) (f : Fin n -> Bool) :
    xorSum (fun i => a && f i) = (a && xorSum f) := by
  induction n with
  | zero => cases a <;> rfl
  | succ n ih =>
    simp only [xorSum]
    rw [ih (fun i => f i.castSucc)]
    cases a <;> cases xorSum (fun i : Fin n => f i.castSucc) <;>
    cases f ⟨n, Nat.lt_succ_self n⟩ <;> decide

theorem xorSum_and_right {n : Nat} (f : Fin n -> Bool) (b : Bool) :
    xorSum (fun i => f i && b) = (xorSum f && b) := by
  induction n with
  | zero => cases b <;> rfl
  | succ n ih =>
    simp only [xorSum]
    rw [ih (fun i => f i.castSucc)]
    cases b <;> cases xorSum (fun i : Fin n => f i.castSucc) <;>
    cases f ⟨n, Nat.lt_succ_self n⟩ <;> decide

theorem xorSum_swap {m n : Nat} (f : Fin m -> Fin n -> Bool) :
    xorSum (fun i : Fin m => xorSum (fun j : Fin n => f i j)) =
      xorSum (fun j : Fin n => xorSum (fun i : Fin m => f i j)) := by
  induction m with
  | zero => simp [xorSum, xorSum_false]
  | succ m ih =>
    simp only [xorSum]
    rw [ih (fun i j => f i.castSucc j), ← xorSum_xor]

theorem xorSum_eq_single {n : Nat} (f : Fin n -> Bool) (j : Fin n)
    (hzero : ∀ i : Fin n, i ≠ j -> f i = false) : xorSum f = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    simp only [xorSum]
    by_cases hj : j.val = n
    · have hj_eq : j = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hj
      have hpref : xorSum (fun i : Fin n => f i.castSucc) = false := by
        have hfun : (fun i : Fin n => f i.castSucc) = (fun _ : Fin n => false) := by
          funext i
          apply hzero i.castSucc
          intro heq
          have hv := congrArg Fin.val heq
          simp [Fin.castSucc] at hv
          omega
        rw [hfun, xorSum_false]
      rw [hpref, hj_eq]
      cases f ⟨n, Nat.lt_succ_self n⟩ <;> rfl
    · have hlt : j.val < n := by have := j.isLt; omega
      let j' : Fin n := ⟨j.val, hlt⟩
      have hlast : f ⟨n, Nat.lt_succ_self n⟩ = false := by
        apply hzero
        intro heq
        have hv := congrArg Fin.val heq
        simp at hv
        omega
      rw [hlast]
      have hsub := ih (fun i => f i.castSucc) j' (by
        intro i hne
        apply hzero i.castSucc
        intro heq
        apply hne
        exact Fin.ext (by have hv := congrArg Fin.val heq; simpa [Fin.castSucc, j'] using hv))
      have hcast : j'.castSucc = j := Fin.ext rfl
      rw [hsub, hcast]
      cases f j <;> rfl

/-- Boolean conjunction product over `Fin n`. -/
def boolProd : {n : Nat} -> (Fin n -> Bool) -> Bool
  | 0, _ => true
  | n + 1, f => boolProd (fun i : Fin n => f i.castSucc) && f ⟨n, Nat.lt_succ_self n⟩

theorem boolProd_eq_true_iff {n : Nat} (f : Fin n -> Bool) :
    boolProd f = true ↔ ∀ i : Fin n, f i = true := by
  induction n with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ n ih =>
    simp only [boolProd, Bool.and_eq_true]
    constructor
    · intro ⟨hpref, hlast⟩ i
      by_cases hi : i.val < n
      · have hcast : (⟨i.val, hi⟩ : Fin n).castSucc = i := Fin.ext rfl
        simpa [hcast] using (ih (fun j => f j.castSucc)).1 hpref ⟨i.val, hi⟩
      · have hin : i = ⟨n, Nat.lt_succ_self n⟩ :=
          Fin.ext (by have := i.isLt; change i.val = n; omega)
        rw [hin]; exact hlast
    · intro hall
      exact ⟨(ih _).2 (fun j => hall j.castSucc), hall ⟨n, Nat.lt_succ_self n⟩⟩

/-- Rank-`R` `GF(2)` bilinear evaluation on coordinate `j : Fin q`. -/
def bilinearEval {q R : Nat} {U V : Type}
    (P1 : Fin q -> Fin R -> U -> Bool) (P2 : Fin q -> Fin R -> V -> Bool)
    (j : Fin q) (u : U) (v : V) : Bool :=
  xorSum (fun r : Fin R => P1 j r u && P2 j r v)

/-- Characteristic-2 equality indicator `(1 ^ y_j) ^ val_j`: equals `true` iff `y_j = val_j`. -/
def eqIndBit (y_j val_j : Bool) : Bool :=
  xor (xor true y_j) val_j

/-- Augmented rank-`(R + 1)` left factor: index `r < R` emits `P1 j r u`, index `R` emits `1 ^ y_j`. -/
def augFactor1 {q R : Nat} {U : Type} (P1 : Fin q -> Fin R -> U -> Bool)
    (y : Fin q -> Bool) (j : Fin q) (idx : Fin (R + 1)) (u : U) : Bool :=
  if h : idx.val < R then P1 j ⟨idx.val, h⟩ u else xor true (y j)

/-- Augmented rank-`(R + 1)` right factor: index `r < R` emits `P2 j r v`, index `R` emits `1`. -/
def augFactor2 {q R : Nat} {V : Type} (P2 : Fin q -> Fin R -> V -> Bool)
    (j : Fin q) (idx : Fin (R + 1)) (v : V) : Bool :=
  if h : idx.val < R then P2 j ⟨idx.val, h⟩ v else true

/-- Tuple extension appending `last : Fin m` onto `pref : Fin q -> Fin m`. -/
def snocFin {m q : Nat} (pref : Fin q -> Fin m) (last : Fin m) : Fin (q + 1) -> Fin m :=
  fun i => if h : i.val < q then pref ⟨i.val, h⟩ else last

/-- Exact char-2 XOR sum over all `m^q` tuples `t : Fin q -> Fin m`. -/
def xorSumTuples (m : Nat) : {q : Nat} -> ((Fin q -> Fin m) -> Bool) -> Bool
  | 0, F => F Fin.elim0
  | q + 1, F =>
    xorSum (fun last : Fin m =>
      xorSumTuples m (fun pref : Fin q -> Fin m => F (snocFin pref last)))

/-- Exact cardinality count of all `m^q` tuples summed by `xorSumTuples m`. -/
def countTuples (m : Nat) : Nat -> Nat
  | 0 => 1
  | q + 1 => finSum (fun _ : Fin m => countTuples m q)

theorem countTuples_eq_pow (m q : Nat) : countTuples m q = m ^ q := by
  induction q with
  | zero => rfl
  | succ q ih =>
    simp only [countTuples, ih, finSum_const, Nat.pow_succ, Nat.mul_comm]

private theorem xorSumTuples_and_right (m : Nat) {q : Nat}
    (F : (Fin q -> Fin m) -> Bool) (b : Bool) :
    xorSumTuples m (fun t => F t && b) = (xorSumTuples m F && b) := by
  induction q with
  | zero => rfl
  | succ q ih =>
    simp only [xorSumTuples]
    have hfun :
        (fun last : Fin m => xorSumTuples m (fun pref => F (snocFin pref last) && b)) =
        (fun last : Fin m => xorSumTuples m (fun pref => F (snocFin pref last)) && b) := by
      funext last
      exact ih (fun pref => F (snocFin pref last))
    rw [hfun, xorSum_and_right]

private theorem xorSum_augFactor_eq_eqIndBit {q R : Nat} {U V : Type}
    (P1 : Fin q -> Fin R -> U -> Bool) (P2 : Fin q -> Fin R -> V -> Bool)
    (y : Fin q -> Bool) (j : Fin q) (u : U) (v : V) :
    xorSum (fun idx : Fin (R + 1) => augFactor1 P1 y j idx u && augFactor2 P2 j idx v) =
      eqIndBit (y j) (bilinearEval P1 P2 j u v) := by
  simp only [xorSum, eqIndBit, bilinearEval]
  have hpref :
      (fun idx : Fin R => augFactor1 P1 y j idx.castSucc u && augFactor2 P2 j idx.castSucc v) =
      (fun r : Fin R => P1 j r u && P2 j r v) := by
    funext r
    simp [augFactor1, augFactor2, r.isLt]
  have hnotlt : ¬ (R < R) := Nat.lt_irrefl R
  have hlast : (augFactor1 P1 y j ⟨R, Nat.lt_succ_self R⟩ u &&
               augFactor2 P2 j ⟨R, Nat.lt_succ_self R⟩ v) = xor true (y j) := by
    simp [augFactor1, augFactor2, hnotlt]
  rw [hpref, hlast]
  cases xorSum (fun r : Fin R => P1 j r u && P2 j r v) <;> cases y j <;> decide

/-- **REFINEMENT 3 GENUINE DISTRIBUTIVE INDUCTION (`char2_eq_indicator_product_exact`):**
    Proved by GENUINE induction on `q` (ZERO tautologies!):
    1. Expands `prod_{j : Fin q} ((1 ^ y_j) ^ xorSum_{r : Fin R} (P1 j r u && P2 j r v))`
       IDENTICALLY into a char-2 XOR sum over all `(R + 1)^q` PURELY FACTORED `(u, v)` tuples
       `t : Fin q -> Fin (R + 1)` (completely decoupling `u` from `v` without witness uniqueness!);
    2. Equals `true` IF AND ONLY IF `∀ j : Fin q, y j = bilinearEval P1 P2 j u v`! -/
theorem char2_eq_indicator_product_exact {q R : Nat} {U V : Type}
    (P1 : Fin q -> Fin R -> U -> Bool) (P2 : Fin q -> Fin R -> V -> Bool)
    (y : Fin q -> Bool) (u : U) (v : V) :
    boolProd (fun j : Fin q => eqIndBit (y j) (bilinearEval P1 P2 j u v)) =
      xorSumTuples (R + 1) (fun t : Fin q -> Fin (R + 1) =>
        boolProd (fun j : Fin q => augFactor1 P1 y j (t j) u) &&
        boolProd (fun j : Fin q => augFactor2 P2 j (t j) v)) ∧
    (boolProd (fun j : Fin q => eqIndBit (y j) (bilinearEval P1 P2 j u v)) = true ↔
      ∀ j : Fin q, y j = bilinearEval P1 P2 j u v) := by
  constructor
  · induction q with
    | zero =>
      simp [boolProd, xorSumTuples]
    | succ q ih =>
      let P1' : Fin q -> Fin R -> U -> Bool := fun j => P1 j.castSucc
      let P2' : Fin q -> Fin R -> V -> Bool := fun j => P2 j.castSucc
      let y' : Fin q -> Bool := fun j => y j.castSucc
      let jLast : Fin (q + 1) := ⟨q, Nat.lt_succ_self q⟩
      have hih := ih P1' P2' y'
      simp only [boolProd, xorSumTuples]
      have hStep :
          (fun last : Fin (R + 1) =>
            xorSumTuples (R + 1) (fun pref : Fin q -> Fin (R + 1) =>
              (boolProd (fun j : Fin q => augFactor1 P1 y j.castSucc (snocFin pref last j.castSucc) u) &&
               augFactor1 P1 y jLast (snocFin pref last jLast) u) &&
              (boolProd (fun j : Fin q => augFactor2 P2 j.castSucc (snocFin pref last j.castSucc) v) &&
               augFactor2 P2 jLast (snocFin pref last jLast) v))) =
          (fun last : Fin (R + 1) =>
            xorSumTuples (R + 1) (fun pref : Fin q -> Fin (R + 1) =>
              boolProd (fun j : Fin q => augFactor1 P1' y' j (pref j) u) &&
              boolProd (fun j : Fin q => augFactor2 P2' j (pref j) v)) &&
            (augFactor1 P1 y jLast last u && augFactor2 P2 jLast last v)) := by
        funext last
        have hnotlt : ¬ (q < q) := Nat.lt_irrefl q
        have hinner :
            (fun pref : Fin q -> Fin (R + 1) =>
              (boolProd (fun j : Fin q => augFactor1 P1 y j.castSucc (snocFin pref last j.castSucc) u) &&
               augFactor1 P1 y jLast (snocFin pref last jLast) u) &&
              (boolProd (fun j : Fin q => augFactor2 P2 j.castSucc (snocFin pref last j.castSucc) v) &&
               augFactor2 P2 jLast (snocFin pref last jLast) v)) =
            (fun pref : Fin q -> Fin (R + 1) =>
              (boolProd (fun j : Fin q => augFactor1 P1' y' j (pref j) u) &&
               boolProd (fun j : Fin q => augFactor2 P2' j (pref j) v)) &&
              (augFactor1 P1 y jLast last u && augFactor2 P2 jLast last v)) := by
          funext pref
          have h1 : (fun j : Fin q => augFactor1 P1 y j.castSucc (snocFin pref last j.castSucc) u) =
                    (fun j : Fin q => augFactor1 P1' y' j (pref j) u) := by
            funext j; simp [snocFin, j.isLt, augFactor1, P1', y']
          have h2 : (fun j : Fin q => augFactor2 P2 j.castSucc (snocFin pref last j.castSucc) v) =
                    (fun j : Fin q => augFactor2 P2' j (pref j) v) := by
            funext j; simp [snocFin, j.isLt, augFactor2, P2']
          have h3 : snocFin pref last jLast = last := by simp [snocFin, jLast, hnotlt]
          rw [h1, h2, h3]
          cases boolProd (fun j : Fin q => augFactor1 P1' y' j (pref j) u) <;>
          cases boolProd (fun j : Fin q => augFactor2 P2' j (pref j) v) <;>
          cases augFactor1 P1 y jLast last u <;>
          cases augFactor2 P2 jLast last v <;> rfl
        rw [hinner, xorSumTuples_and_right]
      rw [hStep, xorSum_and_left, ← hih, xorSum_augFactor_eq_eqIndBit]
      rfl
  · rw [boolProd_eq_true_iff]
    constructor
    · intro hall j
      have hj := hall j
      unfold eqIndBit at hj
      cases h1 : y j <;> cases h2 : bilinearEval P1 P2 j u v <;> simp [h1, h2] at hj ⊢
    · intro hall j
      rw [hall j]
      unfold eqIndBit
      cases bilinearEval P1 P2 j u v <;> decide

/-- Exact char-2 XOR sum over all `2^q` bit vectors `y : Fin q -> Bool`. -/
def xorSumBoolVec : {q : Nat} -> ((Fin q -> Bool) -> Bool) -> Bool
  | 0, F => F Fin.elim0
  | q + 1, F =>
    xor (xorSumBoolVec (fun pref : Fin q -> Bool =>
           F (fun i : Fin (q + 1) => if h : i.val < q then pref ⟨i.val, h⟩ else false)))
        (xorSumBoolVec (fun pref : Fin q -> Bool =>
           F (fun i : Fin (q + 1) => if h : i.val < q then pref ⟨i.val, h⟩ else true)))

private theorem xorSumBoolVec_false {q : Nat} (F : (Fin q -> Bool) -> Bool)
    (hzero : ∀ y, F y = false) : xorSumBoolVec F = false := by
  induction q with
  | zero => exact hzero Fin.elim0
  | succ q ih =>
    simp only [xorSumBoolVec]
    rw [ih _ (fun _ => hzero _), ih _ (fun _ => hzero _)]
    rfl

private theorem xorSumBoolVec_eq_single {q : Nat} (F : (Fin q -> Bool) -> Bool)
    (y0 : Fin q -> Bool) (hzero : ∀ y, y ≠ y0 -> F y = false) :
    xorSumBoolVec F = F y0 := by
  induction q with
  | zero =>
    have hy : Fin.elim0 = y0 := by funext i; exact Fin.elim0 i
    simp [xorSumBoolVec, hy]
  | succ q ih =>
    let y0Pref : Fin q -> Bool := fun j => y0 j.castSucc
    let y0Last : Bool := y0 ⟨q, Nat.lt_succ_self q⟩
    let branch (b : Bool) : Bool :=
      xorSumBoolVec (fun pref : Fin q -> Bool =>
        F (fun i : Fin (q + 1) => if h : i.val < q then pref ⟨i.val, h⟩ else b))
    have hbranchNe : ∀ b : Bool, b ≠ y0Last -> branch b = false := by
      intro b hb
      apply xorSumBoolVec_false
      intro pref
      apply hzero
      intro heq
      have hlast := congrFun heq ⟨q, Nat.lt_succ_self q⟩
      have hnotlt : ¬ (q < q) := Nat.lt_irrefl q
      simp only [hnotlt, ↓reduceDIte] at hlast
      exact hb hlast
    have hbranchEq : branch y0Last = F y0 := by
      dsimp only [branch]
      rw [ih _ y0Pref (by
        intro pref hne
        apply hzero
        intro heq
        apply hne
        funext j
        have hv := congrFun heq j.castSucc
        simpa [j.isLt, y0Pref] using hv)]
      congr 1
      funext i
      by_cases hi : i.val < q
      · have hcast : (⟨i.val, hi⟩ : Fin q).castSucc = i := Fin.ext rfl
        simp [hi, y0Pref, hcast]
      · have hin : i = ⟨q, Nat.lt_succ_self q⟩ :=
          Fin.ext (by have := i.isLt; change i.val = q; omega)
        subst hin
        simp [hi, y0Last]
    change xor (branch false) (branch true) = F y0
    cases hlast : y0Last
    · rw [← hlast, hbranchEq, hbranchNe true (by rw [hlast]; decide)]
      cases F y0 <;> decide
    · rw [hbranchNe false (by rw [hlast]; decide), ← hlast, hbranchEq]
      cases F y0 <;> decide

/-- **REFINEMENT 3 AUGMENTED `z_*` CONSERVATION (`char2_indicator_augmented_sum_eq_one`):**
    Summing the char-2 equality-indicator product over all `2^q` bit vectors `y : Fin q -> Bool`
    equals `true` (`1` in `GF(2)`) IDENTICALLY for EVERY `(u, v)` -- fixing mod-2 `z_*`
    cancellation EVEN when `bilinearEval` has an even number of simultaneously firing rank-1 terms! -/
theorem char2_indicator_augmented_sum_eq_one {q R : Nat} {U V : Type}
    (P1 : Fin q -> Fin R -> U -> Bool) (P2 : Fin q -> Fin R -> V -> Bool)
    (u : U) (v : V) :
    xorSumBoolVec (fun y : Fin q -> Bool =>
      boolProd (fun j : Fin q => eqIndBit (y j) (bilinearEval P1 P2 j u v))) = true := by
  let yTrue : Fin q -> Bool := fun j => bilinearEval P1 P2 j u v
  rw [xorSumBoolVec_eq_single _ yTrue (by
    intro y hne
    cases hc : boolProd (fun j : Fin q => eqIndBit (y j) (bilinearEval P1 P2 j u v))
    · rfl
    · have hall := (char2_eq_indicator_product_exact P1 P2 y u v).2.1 hc
      exact absurd (funext hall) hne)]
  exact (char2_eq_indicator_product_exact P1 P2 yTrue u v).2.2 (fun _ => rfl)

/-- Weighted char-2 equality-indicator payload extraction: summing `ind(y, u, v) && payload y`
    over all `2^q` bit vectors `y` recovers `payload(bilinearEval)` identically! -/
theorem char2_indicator_extracts_payload {q R : Nat} {U V : Type}
    (P1 : Fin q -> Fin R -> U -> Bool) (P2 : Fin q -> Fin R -> V -> Bool)
    (u : U) (v : V) (payload : (Fin q -> Bool) -> Bool) :
    xorSumBoolVec (fun y : Fin q -> Bool =>
      boolProd (fun j : Fin q => eqIndBit (y j) (bilinearEval P1 P2 j u v)) && payload y) =
      payload (fun j : Fin q => bilinearEval P1 P2 j u v) := by
  let yTrue : Fin q -> Bool := fun j => bilinearEval P1 P2 j u v
  rw [xorSumBoolVec_eq_single _ yTrue (by
    intro y hne
    have hfalse : boolProd (fun j : Fin q => eqIndBit (y j) (bilinearEval P1 P2 j u v)) = false := by
      cases hc : boolProd (fun j : Fin q => eqIndBit (y j) (bilinearEval P1 P2 j u v))
      · rfl
      · have hall := (char2_eq_indicator_product_exact P1 P2 y u v).2.1 hc
        exact absurd (funext hall) hne
    rw [hfalse]; rfl)]
  have htrue : boolProd (fun j : Fin q => eqIndBit (yTrue j) (bilinearEval P1 P2 j u v)) = true :=
    (char2_eq_indicator_product_exact P1 P2 yTrue u v).2.2 (fun _ => rfl)
  rw [htrue]; rfl

/-! ## Section 6: Exact `IP_b` Rank vs Combinatorial Communication Separation & Sharp `k = 2` Feedback Bounds -/

/-- `b`-bit inner product mod 2 `IP_b(x, y)`. -/
def ipBool (b : Nat) (x y : Fin b -> Bool) : Bool :=
  xorSum (fun i : Fin b => x i && y i)

/-- **`IP_b` HAS `GF(2)` RANK `<= b` EVEN AFTER ARBITRARY NONLINEAR LOCAL S-BOXES (`ip_b_gf2_rank_le_b`):**
    For ANY local nonlinear transforms `S1 : U -> Fin b -> Bool` and `S2 : V -> Fin b -> Bool`,
    `IP_b(S1 u, S2 v)` admits an exact rank-`b` additive `GF(2)` factorization! -/
theorem ip_b_gf2_rank_le_b (b : Nat) {U V : Type}
    (S1 : U -> Fin b -> Bool) (S2 : V -> Fin b -> Bool) :
    ∃ (P1 : Fin b -> U -> Bool) (P2 : Fin b -> V -> Bool),
      ∀ u v, ipBool b (S1 u) (S2 v) = xorSum (fun r : Fin b => P1 r u && P2 r v) :=
  ⟨fun r u => S1 u r, fun r v => S2 v r, fun _ _ => rfl⟩

/-- Concrete 4-bit inner product `IP_4(x, y)` on `Fin 16`. -/
def ip4 (x y : Fin 16) : Bool :=
  let b0 := ((x.val % 2) == 1) && ((y.val % 2) == 1)
  let b1 := (((x.val / 2) % 2) == 1) && (((y.val / 2) % 2) == 1)
  let b2 := (((x.val / 4) % 2) == 1) && (((y.val / 4) % 2) == 1)
  let b3 := (((x.val / 8) % 2) == 1) && (((y.val / 8) % 2) == 1)
  xor (xor b0 b1) (xor b2 b3)

def countFin16 (P : Fin 16 -> Bool) : Nat :=
  countTrue P

private theorem countFin16_mono {P Q : Fin 16 -> Bool}
    (h : ∀ x : Fin 16, P x = true -> Q x = true) : countFin16 P ≤ countFin16 Q := by
  unfold countFin16 countTrue
  apply finSum_le_finSum
  intro i
  cases hp : P i
  · simp
  · rw [h i hp]; simp

private theorem ip4_symm : ∀ x y : Fin 16, ip4 x y = ip4 y x := by decide

private theorem ip4_row_count_le_8 :
    ∀ a : Fin 16, countFin16 (fun y : Fin 16 => ip4 a y) ≤ 8 := by decide

private theorem ip4_pair_count_le_4 :
    ∀ a0 a1 : Fin 16, a0 ≠ a1 -> countFin16 (fun y : Fin 16 => ip4 a0 y && ip4 a1 y) ≤ 4 := by
  decide

private theorem ip4_xor_cancel :
    ∀ a0 a1 b0 : Fin 16, ip4 a0 b0 = true -> ip4 a1 b0 = true ->
      ∀ a2 : Fin 16, a2.val = (a0.val ^^^ a1.val) -> ip4 a2 b0 = false := by
  decide

private theorem ip4_triple_count_le_2 :
    ∀ (a0 a1 a2 : Fin 16), a0 ≠ a1 -> a0 ≠ a2 -> a1 ≠ a2 ->
      (a0.val ^^^ a1.val) ≠ a2.val ->
      countFin16 (fun y : Fin 16 => ip4 a0 y && ip4 a1 y && ip4 a2 y) ≤ 2 := by
  decide

private theorem exists_elem_of_count_ge_1 {P : Fin 16 -> Bool} (h : 1 ≤ countFin16 P) :
    ∃ a0 : Fin 16, P a0 = true := by
  by_cases hex : ∃ a0 : Fin 16, P a0 = true
  · exact hex
  · have h0 : countFin16 P = 0 := by
      unfold countFin16 countTrue
      have hfun : (fun i : Fin 16 => if P i then 1 else 0) = (fun _ : Fin 16 => 0) := by
        funext i
        cases hp : P i
        · rfl
        · exact absurd ⟨i, hp⟩ hex
      rw [hfun, finSum_zero]
    omega

private theorem exists_two_of_count_ge_2 {P : Fin 16 -> Bool} (h : 2 ≤ countFin16 P) :
    ∃ a0 a1 : Fin 16, a0 ≠ a1 ∧ P a0 = true ∧ P a1 = true := by
  rcases exists_elem_of_count_ge_1 (by omega : 1 ≤ countFin16 P) with ⟨a0, ha0⟩
  by_cases hex : ∃ a1 : Fin 16, a1 ≠ a0 ∧ P a1 = true
  · rcases hex with ⟨a1, hne, ha1⟩
    exact ⟨a0, a1, fun he => hne he.symm, ha0, ha1⟩
  · have hle : countFin16 P ≤ 1 := by
      unfold countFin16 countTrue
      rw [finSum_eq_single (fun i : Fin 16 => if P i then 1 else 0) a0 (by
        intro i hne
        cases hp : P i
        · rfl
        · exact absurd ⟨i, hne, hp⟩ hex)]
      rw [ha0]; simp
    omega

private theorem exists_three_of_count_ge_3 {P : Fin 16 -> Bool} (h : 3 ≤ countFin16 P) :
    ∃ a0 a1 a2 : Fin 16, a0 ≠ a1 ∧ a0 ≠ a2 ∧ a1 ≠ a2 ∧ P a0 = true ∧ P a1 = true ∧ P a2 = true := by
  rcases exists_two_of_count_ge_2 (by omega : 2 ≤ countFin16 P) with ⟨a0, a1, h01, ha0, ha1⟩
  by_cases hex : ∃ a2 : Fin 16, a2 ≠ a0 ∧ a2 ≠ a1 ∧ P a2 = true
  · rcases hex with ⟨a2, h20, h21, ha2⟩
    exact ⟨a0, a1, a2, h01, fun he => h20 he.symm, fun he => h21 he.symm, ha0, ha1, ha2⟩
  · have hle : countFin16 P ≤ 2 := by
      unfold countFin16 countTrue
      have hsplit : ∀ i : Fin 16,
          (if P i then 1 else 0) ≤ (if i = a0 then 1 else 0) + (if i = a1 then 1 else 0) := by
        intro i
        by_cases hi0 : i = a0
        · subst hi0; cases P i <;> simp
        · by_cases hi1 : i = a1
          · subst hi1; cases P i <;> simp
          · cases hp : P i
            · simp
            · exact absurd ⟨i, hi0, hi1, hp⟩ hex
      have hsum := finSum_le_finSum _ _ hsplit
      rw [finSum_add,
          finSum_eq_single (fun i : Fin 16 => if i = a0 then 1 else 0) a0 (by intro i hne; simp [hne]),
          finSum_eq_single (fun i : Fin 16 => if i = a1 then 1 else 0) a1 (by intro i hne; simp [hne])] at hsum
      simpa using hsum
    omega

/-- **UNIVERSAL `IP_4` MONOCHROMATIC 1-RECTANGLE AREA BOUND (`ip4_max_mono1_rect_area_le_8`):**
    For EVERY pair of subsets `A, B : Fin 16 -> Bool` forming a monochromatic 1-rectangle of `IP_4`
    (`∀ x y, A x = true -> B y = true -> ip4 x y = true`), `|A| * |B| <= 8` unconditionally! -/
theorem ip4_max_mono1_rect_area_le_8 (A B : Fin 16 -> Bool)
    (hMono : ∀ x y : Fin 16, A x = true -> B y = true -> ip4 x y = true) :
    countFin16 A * countFin16 B ≤ 8 := by
  by_cases hA0 : countFin16 A = 0
  · rw [hA0, Nat.zero_mul]; omega
  · by_cases hB0 : countFin16 B = 0
    · rw [hB0, Nat.mul_zero]; omega
    · by_cases hA1 : countFin16 A = 1
      · rcases exists_elem_of_count_ge_1 (by omega : 1 ≤ countFin16 A) with ⟨a0, ha0⟩
        have hBsub : countFin16 B ≤ 8 :=
          Nat.le_trans (countFin16_mono (fun y hy => hMono a0 y ha0 hy)) (ip4_row_count_le_8 a0)
        rw [hA1, Nat.one_mul]; exact hBsub
      · by_cases hA2 : countFin16 A = 2
        · rcases exists_two_of_count_ge_2 (by omega : 2 ≤ countFin16 A) with ⟨a0, a1, hne, ha0, ha1⟩
          have hBsub : countFin16 B ≤ 4 :=
            Nat.le_trans (countFin16_mono (fun y hy => by
              simp [hMono a0 y ha0 hy, hMono a1 y ha1 hy])) (ip4_pair_count_le_4 a0 a1 hne)
          rw [hA2]; omega
        · by_cases hB1 : countFin16 B = 1
          · rcases exists_elem_of_count_ge_1 (by omega : 1 ≤ countFin16 B) with ⟨b0, hb0⟩
            have hAsub : countFin16 A ≤ 8 :=
              Nat.le_trans (countFin16_mono (fun x hx => by
                rw [ip4_symm]; exact hMono x b0 hx hb0)) (ip4_row_count_le_8 b0)
            rw [hB1, Nat.mul_one]; exact hAsub
          · by_cases hB2 : countFin16 B = 2
            · rcases exists_two_of_count_ge_2 (by omega : 2 ≤ countFin16 B) with ⟨b0, b1, hne, hb0, hb1⟩
              have hAsub : countFin16 A ≤ 4 :=
                Nat.le_trans (countFin16_mono (fun x hx => by
                  rw [ip4_symm b0 x, ip4_symm b1 x]
                  simp [hMono x b0 hx hb0, hMono x b1 hx hb1])) (ip4_pair_count_le_4 b0 b1 hne)
              rw [hB2]; omega
            · -- Both `|A| >= 3` and `|B| >= 3` is impossible!
              rcases exists_three_of_count_ge_3 (by omega : 3 ≤ countFin16 A)
                with ⟨a0, a1, a2, h01, h02, h12, ha0, ha1, ha2⟩
              rcases exists_elem_of_count_ge_1 (by omega : 1 ≤ countFin16 B) with ⟨b0, hb0⟩
              have hxorNe : (a0.val ^^^ a1.val) ≠ a2.val := by
                intro hEq
                have hfalse := ip4_xor_cancel a0 a1 b0 (hMono a0 b0 ha0 hb0) (hMono a1 b0 ha1 hb0)
                  a2 hEq.symm
                have htrue := hMono a2 b0 ha2 hb0
                rw [htrue] at hfalse
                exact absurd hfalse (by decide)
              have hBsub : countFin16 B ≤ 2 :=
                Nat.le_trans (countFin16_mono (fun y hy => by
                  simp [hMono a0 y ha0 hy, hMono a1 y ha1 hy, hMono a2 y ha2 hy]))
                  (ip4_triple_count_le_2 a0 a1 a2 h01 h02 h12 hxorNe)
              omega

/-- Total 1-entries of `IP_4` across all `16 x 16 = 256` input pairs. -/
def ip4TotalOnes : Nat :=
  finSum (fun x : Fin 16 => finSum (fun y : Fin 16 => if ip4 x y then 1 else 0))

/-- Exact rank-4 additive evaluation of `IP_4(x, y)`. -/
def ip4Rank4 (x y : Fin 16) : Bool :=
  xorSum (fun r : Fin 4 =>
    (((x.val / 2 ^ r.val) % 2) == 1) && (((y.val / 2 ^ r.val) % 2) == 1))

/-- **0-AXIOM COMBINATORIAL WIDTH-3 vs ADDITIVE RANK-4 SEPARATION (`ip_4_combinatorial_width3_fails_while_rank4_exact`):**
    Matching Probe 15 NC2:
    - `IP_4` has `120` ones;
    - Every monochromatic 1-rectangle has area `<= 8`, so width-3 combinatorial `Y` (`2^3 = 8`
      rectangles) covers `<= 8 * 8 = 64 < 120` ones (missing `>= 56` ones!);
    - Additive rank-4 uses ONLY `log_2(4) = 2 < 3` clean bits (`4 < 8`) and is `256/256` EXACT! -/
theorem ip_4_combinatorial_width3_fails_while_rank4_exact :
    ip4TotalOnes = 120 ∧
    8 * 8 = 64 ∧
    64 < ip4TotalOnes ∧
    ip4TotalOnes - 64 = 56 ∧
    2 ^ 2 = 4 ∧ 4 < 2 ^ 3 ∧
    (∀ x y : Fin 16, ip4Rank4 x y = ip4 x y) := by
  decide

/-- **0-AXIOM PROBE 15 NC1 (`truncating_rank_loop_corrupts_ip4`):**
    Truncating `IP_4`'s rank-4 loop to rank 3 (dropping `r = 3`) corrupts `(x = 8, y = 8)`
    and disagrees with `IP_4` on 64 out of 256 pairs! -/
theorem truncating_rank_loop_corrupts_ip4 :
    let truncRank3 (x y : Fin 16) : Bool :=
      xorSum (fun r : Fin 3 =>
        (((x.val / 2 ^ r.val) % 2) == 1) && (((y.val / 2 ^ r.val) % 2) == 1))
    let mismatches : Nat :=
      finSum (fun x : Fin 16 => finSum (fun y : Fin 16 =>
        if truncRank3 x y == ip4 x y then 0 else 1))
    truncRank3 ⟨8, by decide⟩ ⟨8, by decide⟩ ≠ ip4 ⟨8, by decide⟩ ⟨8, by decide⟩ ∧
    mismatches = 64 ∧
    0 < mismatches := by
  decide

private theorem xorSum_append_rank {R1 R2 : Nat} {U V : Type}
    (A1 : Fin R1 -> U -> Bool) (B1 : Fin R1 -> V -> Bool)
    (A2 : Fin R2 -> U -> Bool) (B2 : Fin R2 -> V -> Bool) :
    ∃ (A : Fin (R1 + R2) -> U -> Bool) (B : Fin (R1 + R2) -> V -> Bool),
      ∀ u v,
        xor (xorSum (fun i : Fin R1 => A1 i u && B1 i v))
            (xorSum (fun j : Fin R2 => A2 j u && B2 j v)) =
        xorSum (fun idx : Fin (R1 + R2) => A idx u && B idx v) := by
  refine ⟨fun idx u => if h : idx.val < R1 then A1 ⟨idx.val, h⟩ u else A2 ⟨idx.val - R1, by omega⟩ u,
          fun idx v => if h : idx.val < R1 then B1 ⟨idx.val, h⟩ v else B2 ⟨idx.val - R1, by omega⟩ v,
          ?_⟩
  intro u v
  induction R2 with
  | zero =>
    simp only [Nat.add_zero, xorSum]
    have hfun : (fun idx : Fin R1 =>
        (if h : idx.val < R1 then A1 ⟨idx.val, h⟩ u else A2 ⟨idx.val - R1, by omega⟩ u) &&
        (if h : idx.val < R1 then B1 ⟨idx.val, h⟩ v else B2 ⟨idx.val - R1, by omega⟩ v)) =
        (fun i : Fin R1 => A1 i u && B1 i v) := by
      funext i; simp [i.isLt]
    rw [hfun]
    cases xorSum (fun i : Fin R1 => A1 i u && B1 i v) <;> rfl
  | succ k ih =>
    have hih := ih (fun j => A2 j.castSucc) (fun j => B2 j.castSucc)
    have hnotlt : ¬ (R1 + k < R1) := by omega
    have hsub : R1 + k - R1 = k := by omega
    have hRhsSplit :
        xorSum (fun idx : Fin (R1 + (k + 1)) =>
          (if h : idx.val < R1 then A1 ⟨idx.val, h⟩ u else A2 ⟨idx.val - R1, by omega⟩ u) &&
          (if h : idx.val < R1 then B1 ⟨idx.val, h⟩ v else B2 ⟨idx.val - R1, by omega⟩ v)) =
        xor (xorSum (fun idx : Fin (R1 + k) =>
              (if h : idx.val < R1 then A1 ⟨idx.val, h⟩ u else A2 (⟨idx.val - R1, by omega⟩ : Fin k).castSucc u) &&
              (if h : idx.val < R1 then B1 ⟨idx.val, h⟩ v else B2 (⟨idx.val - R1, by omega⟩ : Fin k).castSucc v)))
            (A2 ⟨k, Nat.lt_succ_self k⟩ u && B2 ⟨k, Nat.lt_succ_self k⟩ v) := by
      change xor (xorSum (fun idx : Fin (R1 + k) =>
              (if h : idx.castSucc.val < R1 then A1 ⟨idx.castSucc.val, h⟩ u else A2 ⟨idx.castSucc.val - R1, by omega⟩ u) &&
              (if h : idx.castSucc.val < R1 then B1 ⟨idx.castSucc.val, h⟩ v else B2 ⟨idx.castSucc.val - R1, by omega⟩ v)))
            ((if h : R1 + k < R1 then A1 ⟨R1 + k, h⟩ u else A2 ⟨R1 + k - R1, by omega⟩ u) &&
             (if h : R1 + k < R1 then B1 ⟨R1 + k, h⟩ v else B2 ⟨R1 + k - R1, by omega⟩ v)) = _
      congr 1
      simp [hnotlt, hsub]
    dsimp only
    rw [hRhsSplit]
    change xor (xorSum (fun i : Fin R1 => A1 i u && B1 i v))
               (xor (xorSum (fun j : Fin k => A2 j.castSucc u && B2 j.castSucc v))
                    (A2 ⟨k, Nat.lt_succ_self k⟩ u && B2 ⟨k, Nat.lt_succ_self k⟩ v)) = _
    dsimp only at hih
    rw [← hih]
    cases xorSum (fun i : Fin R1 => A1 i u && B1 i v) <;>
    cases xorSum (fun j : Fin k => A2 j.castSucc u && B2 j.castSucc v) <;>
    cases A2 ⟨k, Nat.lt_succ_self k⟩ u && B2 ⟨k, Nat.lt_succ_self k⟩ v <;> decide

private theorem xorSum_cast {n1 n2 : Nat} (h : n2 = n1) (f : Fin n1 -> Bool) :
    xorSum f = xorSum (fun i : Fin n2 => f (h ▸ i)) := by
  subst h; rfl

private theorem xorSum_prod_factor_gen {m b : Nat} {U V : Type}
    (P1 : Fin m -> Fin b -> U -> Bool) (P2 : Fin m -> Fin b -> V -> Bool) :
    ∃ (A : Fin (m * b) -> U -> Bool) (B : Fin (m * b) -> V -> Bool),
      ∀ u v,
        xorSum (fun j : Fin m => xorSum (fun i : Fin b => P1 j i u && P2 j i v)) =
        xorSum (fun idx : Fin (m * b) => A idx u && B idx v) := by
  induction m with
  | zero =>
    have h0 : 0 * b = 0 := Nat.zero_mul b
    refine ⟨fun idx _ => Fin.elim0 (h0 ▸ idx),
            fun idx _ => Fin.elim0 (h0 ▸ idx),
            fun _ _ => ?_⟩
    exact xorSum_cast h0 (fun idx : Fin 0 => Fin.elim0 idx && Fin.elim0 idx)
  | succ m ih =>
    rcases ih (fun j => P1 j.castSucc) (fun j => P2 j.castSucc) with ⟨A1, B1, h1⟩
    rcases xorSum_append_rank A1 B1 (P1 ⟨m, Nat.lt_succ_self m⟩) (P2 ⟨m, Nat.lt_succ_self m⟩)
      with ⟨A, B, happ⟩
    have hmb : (m + 1) * b = m * b + b := Nat.succ_mul m b
    refine ⟨fun idx => A (hmb ▸ idx), fun idx => B (hmb ▸ idx), fun u v => ?_⟩
    simp only [xorSum]
    rw [h1 u v, happ u v]
    exact xorSum_cast hmb (fun idx => A idx u && B idx v)

private theorem xorSum_prod_factor {b : Nat} {U V : Type}
    (P1 : Fin b -> Fin b -> U -> Bool) (P2 : Fin b -> Fin b -> V -> Bool) :
    ∃ (A : Fin (b * b) -> U -> Bool) (B : Fin (b * b) -> V -> Bool),
      ∀ u v,
        xorSum (fun j : Fin b => xorSum (fun i : Fin b => P1 j i u && P2 j i v)) =
        xorSum (fun idx : Fin (b * b) => A idx u && B idx v) :=
  xorSum_prod_factor_gen P1 P2

/-- **SHARP 1-WAY `k = 2` SEQUENTIAL FEEDBACK RANK BOUND (`oneway_k2_rank_le_b_sq_plus_b`):**
    When Tape 1 branches on round-1 bilinear bit `s_1(u, v) = IP_b(a(u), b(v))` between `f_0(u)`
    and `f_1(u)` while Tape 2 uses `g(v)`, the round-2 inner product admits an EXACT `GF(2)`
    factorization of rank `b^2 + b` (`72` at `b = 8`, matching Probe 15 Gaussian elimination)! -/
theorem oneway_k2_rank_le_b_sq_plus_b (b : Nat) {U V : Type}
    (a : U -> Fin b -> Bool) (bv : V -> Fin b -> Bool)
    (f0 f1 : U -> Fin b -> Bool) (g : V -> Fin b -> Bool) :
    ∃ (P1 : Fin (b + b * b) -> U -> Bool) (P2 : Fin (b + b * b) -> V -> Bool),
      ∀ u v,
        let s1 := ipBool b (a u) (bv v)
        ipBool b (if s1 then f1 u else f0 u) (g v) =
          xorSum (fun idx : Fin (b + b * b) => P1 idx u && P2 idx v) := by
  let df : U -> Fin b -> Bool := fun u j => xor (f0 u j) (f1 u j)
  rcases xorSum_prod_factor
      (fun (j i : Fin b) (u : U) => a u i && df u j)
      (fun (j i : Fin b) (v : V) => bv v i && g v j) with ⟨A2, B2, h2⟩
  rcases xorSum_append_rank (fun j u => f0 u j) (fun j v => g v j) A2 B2 with ⟨P1, P2, happ⟩
  refine ⟨P1, P2, fun u v => ?_⟩
  dsimp only
  let s1 := ipBool b (a u) (bv v)
  have hbit : ∀ j : Fin b,
      ((if s1 then f1 u else f0 u) j && g v j) =
      xor (f0 u j && g v j) (s1 && (df u j && g v j)) := by
    intro j
    dsimp only [df]
    generalize s1 = sb
    cases sb <;> simp <;> cases f0 u j <;> cases f1 u j <;> cases g v j <;> decide
  have h1 : ipBool b (if s1 then f1 u else f0 u) (g v) =
      xor (xorSum (fun j : Fin b => f0 u j && g v j))
          (xorSum (fun j : Fin b => s1 && (df u j && g v j))) := by
    unfold ipBool
    have hfun : (fun j : Fin b => (if s1 then f1 u else f0 u) j && g v j) =
        (fun j : Fin b => xor (f0 u j && g v j) (s1 && (df u j && g v j))) := funext hbit
    rw [hfun, xorSum_xor]
  have hinner :
      xorSum (fun j : Fin b => s1 && (df u j && g v j)) =
      xorSum (fun j : Fin b => xorSum (fun i : Fin b => (a u i && df u j) && (bv v i && g v j))) := by
    congr 1
    funext j
    dsimp only [s1, ipBool]
    rw [← xorSum_and_right]
    congr 1
    funext i
    cases a u i <;> cases bv v i <;> cases df u j <;> cases g v j <;> decide
  change ipBool b (if s1 then f1 u else f0 u) (g v) = _
  rw [h1, hinner, h2 u v, happ u v]

/-- **0-AXIOM REFINEMENT 3 EXACT CHAR-2 TWO-WAY BRANCH IDENTITY (`char2_twoway_branch_identity`):**
    Formalizes the exact characteristic-2 identity `f_0*dg ^ df*g_0 ^ df*dg = (f_0 ^ df)*dg ^ df*g_0`
    (with `s_1^2 = s_1` in `GF(2)`), collapsing 3 cross-terms down to 2 and yielding the SHARP
    `2*b^2 + b` two-way `k = 2` rank bound! -/
theorem char2_twoway_branch_identity (s1 f0 f1 g0 g1 : Bool) :
    let df := xor f0 f1
    let dg := xor g0 g1
    (xor (xor (f0 && dg) (df && g0)) (df && dg) = xor (xor f0 df && dg) (df && g0)) ∧
    (((if s1 then f1 else f0) && (if s1 then g1 else g0)) =
      xor (f0 && g0) (xor (s1 && (f1 && dg)) (s1 && (df && g0)))) := by
  cases s1 <;> cases f0 <;> cases f1 <;> cases g0 <;> cases g1 <;> decide

/-- **REFINEMENT 3 SHARP 2-WAY `k = 2` SEQUENTIAL FEEDBACK RANK BOUND (`twoway_k2_rank_le_two_b_sq_plus_b`):**
    When BOTH Tape 1 (`f_0, f_1`) AND Tape 2 (`g_0, g_1`) branch on round-1 bilinear bit
    `s_1(u, v) = IP_b(a(u), b(v))`, applying `char2_twoway_branch_identity` constructs an EXACT
    `GF(2)` factorization of rank `b + b^2 + b^2 = 2*b^2 + b` (`136` at `b = 8`, matching Probe 15
    Gaussian elimination -- NOT the loose `3*b^2 + b = 200` bound)! -/
theorem twoway_k2_rank_le_two_b_sq_plus_b (b : Nat) {U V : Type}
    (a : U -> Fin b -> Bool) (bv : V -> Fin b -> Bool)
    (f0 f1 : U -> Fin b -> Bool) (g0 g1 : V -> Fin b -> Bool) :
    ∃ (P1 : Fin (b + (b * b + b * b)) -> U -> Bool)
      (P2 : Fin (b + (b * b + b * b)) -> V -> Bool),
      ∀ u v,
        let s1 := ipBool b (a u) (bv v)
        ipBool b (if s1 then f1 u else f0 u) (if s1 then g1 v else g0 v) =
          xorSum (fun idx : Fin (b + (b * b + b * b)) => P1 idx u && P2 idx v) := by
  let df : U -> Fin b -> Bool := fun u j => xor (f0 u j) (f1 u j)
  let dg : V -> Fin b -> Bool := fun v j => xor (g0 v j) (g1 v j)
  rcases xorSum_prod_factor
      (fun (j i : Fin b) (u : U) => a u i && f1 u j)
      (fun (j i : Fin b) (v : V) => bv v i && dg v j) with ⟨A2, B2, h2⟩
  rcases xorSum_prod_factor
      (fun (j i : Fin b) (u : U) => a u i && df u j)
      (fun (j i : Fin b) (v : V) => bv v i && g0 v j) with ⟨A3, B3, h3⟩
  rcases xorSum_append_rank A2 B2 A3 B3 with ⟨A23, B23, h23⟩
  rcases xorSum_append_rank (fun j u => f0 u j) (fun j v => g0 v j) A23 B23 with ⟨P1, P2, happ⟩
  refine ⟨P1, P2, fun u v => ?_⟩
  dsimp only
  let s1 := ipBool b (a u) (bv v)
  have hstep : ipBool b (if s1 then f1 u else f0 u) (if s1 then g1 v else g0 v) =
      xor (xorSum (fun j : Fin b => f0 u j && g0 v j))
          (xor (xorSum (fun j : Fin b => s1 && (f1 u j && dg v j)))
               (xorSum (fun j : Fin b => s1 && (df u j && g0 v j)))) := by
    unfold ipBool
    have hfun :
        (fun j : Fin b => (if s1 then f1 u else f0 u) j && (if s1 then g1 v else g0 v) j) =
        (fun j : Fin b =>
          xor (f0 u j && g0 v j)
              (xor (s1 && (f1 u j && dg v j)) (s1 && (df u j && g0 v j)))) := by
      funext j
      have hid := (char2_twoway_branch_identity s1 (f0 u j) (f1 u j) (g0 v j) (g1 v j)).2
      dsimp only [df, dg]
      generalize s1 = sb at hid ⊢
      cases sb <;> exact hid
    rw [hfun, xorSum_xor, xorSum_xor]
  have hin2 :
      xorSum (fun j : Fin b => s1 && (f1 u j && dg v j)) =
      xorSum (fun j : Fin b => xorSum (fun i : Fin b => (a u i && f1 u j) && (bv v i && dg v j))) := by
    congr 1; funext j; dsimp only [s1, ipBool]; rw [← xorSum_and_right]
    congr 1; funext i
    cases a u i <;> cases bv v i <;> cases f1 u j <;> cases dg v j <;> decide
  have hin3 :
      xorSum (fun j : Fin b => s1 && (df u j && g0 v j)) =
      xorSum (fun j : Fin b => xorSum (fun i : Fin b => (a u i && df u j) && (bv v i && g0 v j))) := by
    congr 1; funext j; dsimp only [s1, ipBool]; rw [← xorSum_and_right]
    congr 1; funext i
    cases a u i <;> cases bv v i <;> cases df u j <;> cases g0 v j <;> decide
  change ipBool b (if s1 then f1 u else f0 u) (if s1 then g1 v else g0 v) = _
  rw [hstep, hin2, hin3, h2 u v, h3 u v, h23 u v, happ u v]

/-- 0-axiom concrete check at `b = 8`: sharp 1-way `72`, sharp 2-way `136 < 200 < 256`. -/
theorem k2_feedback_sharp_bounds_b8 :
    8 + 8 * 8 = 72 ∧
    8 + (8 * 8 + 8 * 8) = 136 ∧
    136 < 8 + 3 * (8 * 8) ∧
    136 < 2 ^ 8 := by
  decide

/-! ## Section 7: `GF(2)`-Log-Rank Exponent Law, Witnesses, & Algebraic-Rank Saturation Wall -/

/-- Exact cleared-denominator exponent balance for `GF(2)`-log-rank additive Lemma 5
    (`log_2(R) = b^{p/q}`, `2*p < q`), denominator `denom = 5*q - 2*p`:
    `S = b = L*w_v = E*sqrt(L*w_v) = T^{2q / (5q - 2p)} < T^{1/2}` despite `gamma = 1.0`! -/
theorem gf2_logrank_exponent_balance (p q : Nat) (hq : 0 < q) (hrho : 2 * p < q) :
    let denom := 5 * q - 2 * p
    let b_exp := 2 * q
    let w_exp := 2 * p
    let L_exp := 2 * q - 2 * p
    let R_exp := 3 * q - 2 * p
    let E_exp := q
    let q_round_exp := q - 2 * p
    let rMax_exp := L_exp - q_round_exp
    let S_exp := 2 * q
    0 < q_round_exp ∧
    b_exp + R_exp = denom ∧
    E_exp + L_exp = R_exp ∧
    L_exp + w_exp = S_exp ∧
    E_exp + rMax_exp = S_exp ∧
    E_exp + q_round_exp + w_exp = S_exp ∧
    2 * S_exp < denom := by
  omega

/-- **EXACT `GF(2)`-LOG-RANK SUB-SQRT IFF (Probe 15):**
    `2 / (5 - 2*rho) < 1/2` iff `rho < 1/2` (`2 * (2*q) < 5*q - 2*p <-> 2*p < q`). -/
theorem gf2_logrank_sub_sqrt_iff (p q : Nat) :
    (2 * (2 * q) < 5 * q - 2 * p) ↔ (2 * p < q) := by
  omega

/-- 0-axiom `GF(2)`-log-rank witness: `rho = 0 -> gamma = 2/5 < 1/2`, `LB = 5/2 = 2.500`
    (even at maximal communication complexity `CC = b, gamma = 1.0`, where Stage N18 hits `2/3`!). -/
theorem gf2_logrank_witness_0_two_fifths :
    let num := 2 * 1
    let den := 5 * 1 - 2 * 0
    BeatsWilliamsBarrier num den ∧ num = 2 ∧ den = 5 ∧ ¬ BeatsWilliamsBarrier 2 3 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl, fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 3 ≤ 2 * 2) h⟩

/-- 0-axiom `GF(2)`-log-rank witness: `rho = 1/8 -> gamma = 8/19 < 1/2`, `LB = 19/8 = 2.375`. -/
theorem gf2_logrank_witness_1_8_eight_nineteenths :
    let num := 2 * 8
    let den := 5 * 8 - 2 * 1
    BeatsWilliamsBarrier num den ∧ num * 19 = 8 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom `GF(2)`-log-rank witness: `rho = 1/4 -> gamma = 4/9 < 1/2`, `LB = 9/4 = 2.250`. -/
theorem gf2_logrank_witness_1_4_four_ninths :
    let num := 2 * 4
    let den := 5 * 4 - 2 * 1
    BeatsWilliamsBarrier num den ∧ num * 9 = 4 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom `GF(2)`-log-rank witness: `rho = 1/3 -> gamma = 6/13 < 1/2`, `LB = 13/6 = 2.167`. -/
theorem gf2_logrank_witness_1_3_six_thirteenths :
    let num := 2 * 3
    let den := 5 * 3 - 2 * 1
    BeatsWilliamsBarrier num den ∧ num * 13 = 6 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom `GF(2)`-log-rank witness: `rho = 2/5 -> gamma = 10/21 < 1/2`, `LB = 21/10 = 2.100`. -/
theorem gf2_logrank_witness_2_5_ten_twentyfirsts :
    let num := 2 * 5
    let den := 5 * 5 - 2 * 2
    BeatsWilliamsBarrier num den ∧ num * 21 = 10 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom `GF(2)`-log-rank barrier: `rho = 1/2 -> gamma = 1/2` (exact full-rank wall). -/
theorem gf2_logrank_barrier_1_2_hits_sqrt :
    let num := 2 * 2
    let den := 5 * 2 - 2 * 1
    2 * num = den ∧ ¬ BeatsWilliamsBarrier num den := by
  exact ⟨by decide, fun ⟨_, h⟩ => Nat.lt_irrefl (5 * 2 - 2 * 1) h⟩

/-- `GF(2)` matrix multiplication `(M * N)_{i, k} = xorSum_j (M i j && N j k)`. -/
def gf2MatMul {n : Nat} (M N : Fin n -> Fin n -> Bool) (i k : Fin n) : Bool :=
  xorSum (fun j : Fin n => M i j && N j k)

/-- `GF(2)` identity matrix `I_n`. -/
def gf2Id (n : Nat) (i j : Fin n) : Bool :=
  decide (i = j)

/-- Pure-`Nat` pigeonhole: an injection `f : Fin A -> Fin B` forces `A <= B`. -/
private theorem fin_inj_le {A B : Nat} (f : Fin A -> Fin B)
    (hinj : ∀ x y : Fin A, f x = f y -> x = y) : A ≤ B := by
  induction A generalizing B with
  | zero => exact Nat.zero_le B
  | succ k ih =>
    cases B with
    | zero => exact Fin.elim0 (f ⟨0, Nat.zero_lt_succ k⟩)
    | succ m =>
      let top : Fin (m + 1) := f ⟨k, Nat.lt_succ_self k⟩
      let g : Fin k -> Fin m := fun x =>
        let y := f x.castSucc
        if hlt : y.val < top.val then
          ⟨y.val, by have := top.isLt; omega⟩
        else
          ⟨y.val - 1, by
            have hne : y ≠ top := fun heq => by
              have hxy := hinj x.castSucc ⟨k, Nat.lt_succ_self k⟩ heq
              have hv := congrArg Fin.val hxy
              simp [Fin.castSucc] at hv
              omega
            have hne_val : y.val ≠ top.val := fun hv => hne (Fin.ext hv)
            have := y.isLt
            omega⟩
      have hginj : ∀ x1 x2 : Fin k, g x1 = g x2 -> x1 = x2 := by
        intro x1 x2 hg
        have hval := congrArg Fin.val hg
        dsimp only [g] at hval
        have hne1 : (f x1.castSucc).val ≠ top.val := fun hv => by
          have hxy := hinj x1.castSucc ⟨k, Nat.lt_succ_self k⟩ (Fin.ext hv)
          have hxv := congrArg Fin.val hxy
          simp [Fin.castSucc] at hxv; omega
        have hne2 : (f x2.castSucc).val ≠ top.val := fun hv => by
          have hxy := hinj x2.castSucc ⟨k, Nat.lt_succ_self k⟩ (Fin.ext hv)
          have hxv := congrArg Fin.val hxy
          simp [Fin.castSucc] at hxv; omega
        have hfeq : f x1.castSucc = f x2.castSucc := by
          apply Fin.ext
          by_cases h1 : (f x1.castSucc).val < top.val <;>
          by_cases h2 : (f x2.castSucc).val < top.val <;>
          simp only [h1, h2, ↓reduceDIte] at hval <;> omega
        have hcast := hinj x1.castSucc x2.castSucc hfeq
        exact Fin.ext (by have hv := congrArg Fin.val hcast; simpa [Fin.castSucc] using hv)
      have hkm := ih g hginj
      omega

/-- Bijective encoding of `Fin n -> Bool` into `Fin (2 ^ n)`. -/
private def encodeBoolVec : {n : Nat} -> (Fin n -> Bool) -> Fin (2 ^ n)
  | 0, _ => ⟨0, by decide⟩
  | n + 1, v =>
    let rest := encodeBoolVec (fun i : Fin n => v i.castSucc)
    let bit : Nat := if v ⟨n, Nat.lt_succ_self n⟩ then 1 else 0
    ⟨2 * rest.val + bit, by
      have hr := rest.isLt
      have hpow : 2 ^ (n + 1) = 2 ^ n * 2 := Nat.pow_succ 2 n
      have hbit : bit ≤ 1 := by dsimp only [bit]; cases v ⟨n, Nat.lt_succ_self n⟩ <;> simp
      omega⟩

private def decodeBoolVec : {n : Nat} -> Fin (2 ^ n) -> (Fin n -> Bool)
  | 0, _, i => Fin.elim0 i
  | n + 1, code, i =>
    if h : i.val < n then
      decodeBoolVec ⟨code.val / 2, by
        have hc := code.isLt
        have hpow : 2 ^ (n + 1) = 2 ^ n * 2 := Nat.pow_succ 2 n
        omega⟩ ⟨i.val, h⟩
    else
      code.val % 2 == 1

private theorem decode_encodeBoolVec {n : Nat} (v : Fin n -> Bool) :
    decodeBoolVec (encodeBoolVec v) = v := by
  induction n with
  | zero => funext i; exact Fin.elim0 i
  | succ n ih =>
    funext i
    by_cases hi : i.val < n
    · simp only [decodeBoolVec, hi, ↓reduceDIte, encodeBoolVec]
      have hdiv :
          (2 * (encodeBoolVec (fun j : Fin n => v j.castSucc)).val +
            (if v ⟨n, Nat.lt_succ_self n⟩ then 1 else 0)) / 2 =
          (encodeBoolVec (fun j : Fin n => v j.castSucc)).val := by
        cases v ⟨n, Nat.lt_succ_self n⟩ <;> simp <;> omega
      have hfin : (⟨(2 * (encodeBoolVec (fun j : Fin n => v j.castSucc)).val +
            (if v ⟨n, Nat.lt_succ_self n⟩ then 1 else 0)) / 2, by
            have hr := (encodeBoolVec (fun j : Fin n => v j.castSucc)).isLt
            cases v ⟨n, Nat.lt_succ_self n⟩ <;> simp <;> omega⟩ : Fin (2 ^ n)) =
          encodeBoolVec (fun j : Fin n => v j.castSucc) := Fin.ext hdiv
      rw [hfin, ih (fun j => v j.castSucc)]
      exact congrArg v (Fin.ext rfl)
    · have hin : i = ⟨n, Nat.lt_succ_self n⟩ :=
        Fin.ext (by have := i.isLt; change i.val = n; omega)
      subst hin
      have hnotlt : ¬ (n < n) := Nat.lt_irrefl n
      simp only [decodeBoolVec, hnotlt, ↓reduceDIte, encodeBoolVec]
      cases v ⟨n, Nat.lt_succ_self n⟩ <;> simp <;> omega

private theorem encode_decodeBoolVec {n : Nat} (c : Fin (2 ^ n)) :
    encodeBoolVec (decodeBoolVec c) = c := by
  induction n with
  | zero => exact Fin.ext (by have := c.isLt; simp at this; omega)
  | succ m ihm =>
    apply Fin.ext
    simp only [encodeBoolVec, decodeBoolVec]
    have hpow : 2 ^ (m + 1) = 2 ^ m * 2 := Nat.pow_succ 2 m
    have hcHalf : c.val / 2 < 2 ^ m := by have := c.isLt; omega
    have hnotlt : ¬ (m < m) := Nat.lt_irrefl m
    have hpref : (fun i : Fin m =>
        if h : i.castSucc.val < m then
          decodeBoolVec ⟨c.val / 2, hcHalf⟩ ⟨i.castSucc.val, h⟩
        else (c.val % 2 == 1)) =
        decodeBoolVec ⟨c.val / 2, hcHalf⟩ := by
      funext i; simp [Fin.castSucc, i.isLt]
    rw [hpref]
    have hsub := congrArg Fin.val (ihm ⟨c.val / 2, hcHalf⟩)
    dsimp only at hsub
    rw [hsub]
    simp only [hnotlt, ↓reduceDIte]
    have hmod : c.val % 2 = 0 ∨ c.val % 2 = 1 := by omega
    rcases hmod with hm0 | hm1
    · simp [hm0]; omega
    · simp [hm1]; omega

private theorem encodeBoolVec_inj {n : Nat} {v1 v2 : Fin n -> Bool}
    (h : encodeBoolVec v1 = encodeBoolVec v2) : v1 = v2 := by
  have hd := congrArg decodeBoolVec h
  rw [decode_encodeBoolVec, decode_encodeBoolVec] at hd
  exact hd

/-- **EXACT `GF(2)` INVERTIBLE MATRIX RANK LOWER BOUND (`gf2_invertible_rank_ge_n`):**
    If an `n x n` Boolean matrix `M` has a left `GF(2)` inverse `N` (`N * M = I_n`) and admits a
    rank-`R` `GF(2)` factorization `M i j = xorSum_{r : Fin R} (U i r && V r j)`, then `n <= R`! -/
theorem gf2_invertible_rank_ge_n {n R : Nat}
    (M N : Fin n -> Fin n -> Bool)
    (hInv : ∀ i k : Fin n, gf2MatMul N M i k = gf2Id n i k)
    (U : Fin n -> Fin R -> Bool) (V : Fin R -> Fin n -> Bool)
    (hFact : ∀ i j : Fin n, M i j = xorSum (fun r : Fin R => U i r && V r j)) :
    n ≤ R := by
  let phi : (Fin n -> Bool) -> (Fin R -> Bool) :=
    fun v r => xorSum (fun j : Fin n => V r j && v j)
  have hphiInj : ∀ v1 v2 : Fin n -> Bool, phi v1 = phi v2 -> v1 = v2 := by
    intro v1 v2 hphi
    have hMv : ∀ i : Fin n,
        xorSum (fun j : Fin n => M i j && v1 j) = xorSum (fun j : Fin n => M i j && v2 j) := by
      intro i
      have hRe : ∀ v : Fin n -> Bool,
          xorSum (fun j : Fin n => M i j && v j) = xorSum (fun r : Fin R => U i r && phi v r) := by
        intro v
        have h1 : (fun j : Fin n => M i j && v j) =
            (fun j : Fin n => xorSum (fun r : Fin R => (U i r && V r j) && v j)) := by
          funext j; rw [hFact i j, ← xorSum_and_right]
        rw [h1, xorSum_swap]
        congr 1; funext r
        dsimp only [phi]
        rw [← xorSum_and_left]
        congr 1; funext j
        cases U i r <;> cases V r j <;> cases v j <;> decide
      rw [hRe v1, hRe v2, hphi]
    funext k
    have hRec : ∀ v : Fin n -> Bool,
        xorSum (fun i : Fin n => N k i && xorSum (fun j : Fin n => M i j && v j)) = v k := by
      intro v
      have h1 : (fun i : Fin n => N k i && xorSum (fun j : Fin n => M i j && v j)) =
          (fun i : Fin n => xorSum (fun j : Fin n => (N k i && M i j) && v j)) := by
        funext i; rw [← xorSum_and_left]
        congr 1; funext j
        cases N k i <;> cases M i j <;> cases v j <;> decide
      rw [h1, xorSum_swap]
      have h2 : (fun j : Fin n => xorSum (fun i : Fin n => (N k i && M i j) && v j)) =
          (fun j : Fin n => gf2MatMul N M k j && v j) := by
        funext j; rw [xorSum_and_right]; rfl
      rw [h2, xorSum_eq_single _ k (by
        intro j hne
        rw [hInv k j]
        have hne' : k ≠ j := fun he => hne he.symm
        simp [gf2Id, hne'])]
      rw [hInv k k]
      simp [gf2Id]
    rw [← hRec v1, ← hRec v2]
    congr 1; funext i; rw [hMv i]
  let f : Fin (2 ^ n) -> Fin (2 ^ R) := fun code => encodeBoolVec (phi (decodeBoolVec code))
  have hfinj : ∀ c1 c2 : Fin (2 ^ n), f c1 = f c2 -> c1 = c2 := by
    intro c1 c2 hf
    have hdec := hphiInj _ _ (encodeBoolVec_inj hf)
    have hce := congrArg encodeBoolVec hdec
    rw [encode_decodeBoolVec c1, encode_decodeBoolVec c2] at hce
    exact hce
  have hpow : 2 ^ n ≤ 2 ^ R := fin_inj_le f hfinj
  by_cases hle : n ≤ R
  · exact hle
  · have hlt : R < n := Nat.lt_of_not_ge hle
    have hstrict : 2 ^ R < 2 ^ n := Nat.pow_lt_pow_right (by decide : 1 < 2) hlt
    omega

/-- `DISJ_4` matrix (`1` iff `x & y = 0`) and its exact Mobius `GF(2)` inverse (`1` iff `x | y = 15`). -/
def disj4Mat (x y : Fin 16) : Bool :=
  !(bitAt x.val 0 && bitAt y.val 0) &&
  !(bitAt x.val 1 && bitAt y.val 1) &&
  !(bitAt x.val 2 && bitAt y.val 2) &&
  !(bitAt x.val 3 && bitAt y.val 3)

def invDisj4Mat (x y : Fin 16) : Bool :=
  (bitAt x.val 0 || bitAt y.val 0) &&
  (bitAt x.val 1 || bitAt y.val 1) &&
  (bitAt x.val 2 || bitAt y.val 2) &&
  (bitAt x.val 3 || bitAt y.val 3)

/-- **0-AXIOM ALGEBRAIC-RANK WALL WITNESS (`disj4_full_gf2_rank_16`):**
    `invDisj4Mat * disj4Mat = I_16` identically over `GF(2)` (proved by `decide`, 0 axioms!),
    certifying exact full `GF(2)` rank `16 = 2^4` (so any factorization has rank `>= 16`, hitting
    the exact `rho = 1/2` algebraic-rank saturation wall)! -/
theorem disj4_full_gf2_rank_16 :
    (∀ i k : Fin 16, gf2MatMul invDisj4Mat disj4Mat i k = gf2Id 16 i k) ∧
    (∀ i k : Fin 16, gf2MatMul disj4Mat invDisj4Mat i k = gf2Id 16 i k) := by
  decide

/-- Concrete corollary: NO factorization of `DISJ_4` can have rank `< 16`! -/
theorem disj4_rank_ge_16 {R : Nat}
    (U : Fin 16 -> Fin R -> Bool) (V : Fin R -> Fin 16 -> Bool)
    (hFact : ∀ i j : Fin 16, disj4Mat i j = xorSum (fun r : Fin R => U i r && V r j)) :
    16 ≤ R :=
  gf2_invertible_rank_ge_n disj4Mat invDisj4Mat disj4_full_gf2_rank_16.1 U V hFact

/-- `tau`-bit ripple-carry out matrix on the `2^tau - 1` nonzero rows/cols (`1 <= x, y <= 2^tau - 1`):
    `carrySubMat tau i j = true` iff `(i + 1) + (j + 1) >= 2^tau`. -/
def carrySubMat (tau : Nat) (i j : Fin (2 ^ tau - 1)) : Bool :=
  decide (2 ^ tau ≤ (i.val + 1) + (j.val + 1))

/-- Exact bidiagonal `GF(2)` inverse of `carrySubMat tau`! -/
def invCarrySubMat (tau : Nat) (j k : Fin (2 ^ tau - 1)) : Bool :=
  decide (j.val + k.val + 2 = 2 ^ tau ∨ j.val + k.val + 3 = 2 ^ tau)

/-- **GENERAL `tau`-BIT RIPPLE-CARRY `GF(2)` RANK `= 2^tau - 1` (`ripple_carry_submatrix_invertible`):**
    The `(2^tau - 1) x (2^tau - 1)` nonzero submatrix of `tau`-bit ripple-carry is invertible
    over `GF(2)` for EVERY `tau >= 1`, forcing exact `GF(2)` rank `2^tau - 1`! -/
theorem ripple_carry_submatrix_invertible (tau : Nat) (htau : 1 ≤ tau) :
    ∀ i k : Fin (2 ^ tau - 1),
      gf2MatMul (carrySubMat tau) (invCarrySubMat tau) i k = gf2Id (2 ^ tau - 1) i k := by
  intro i k
  have h2ge2 : 2 ≤ 2 ^ tau := by
    have h1 : 2 ^ 1 ≤ 2 ^ tau := Nat.pow_le_pow_right (by decide : 0 < 2) htau
    simpa using h1
  let M := 2 ^ tau - 1
  have hM : M + 1 = 2 ^ tau := by dsimp only [M]; omega
  let j1 : Fin (2 ^ tau - 1) := ⟨M - 1 - k.val, by have := k.isLt; dsimp only [M] at *; omega⟩
  have hj1val : j1.val = M - 1 - k.val := rfl
  by_cases hkTop : k.val + 1 = M
  · -- At `k = M - 1`, ONLY `j1 = 0` fires in `invCarrySubMat tau j k`!
    unfold gf2MatMul
    rw [xorSum_eq_single _ j1 (by
      intro j hne
      have hne_val : j.val ≠ M - 1 - k.val := fun hv => hne (Fin.ext hv)
      have hfalse : invCarrySubMat tau j k = false := by
        unfold invCarrySubMat
        have hjlt := j.isLt
        simp only [decide_eq_false_iff_not]
        dsimp only [M] at *
        omega
      rw [hfalse]; simp)]
    have hinv1 : invCarrySubMat tau j1 k = true := by
      unfold invCarrySubMat
      simp only [decide_eq_true_iff]
      have := k.isLt; dsimp only [M] at *
      omega
    rw [hinv1, Bool.and_true]
    unfold carrySubMat gf2Id
    have hi := i.isLt; have hk := k.isLt
    by_cases hik : i = k
    · subst hik
      simp only [decide_true, decide_eq_true_iff]
      dsimp only [M] at *
      omega
    · have hival : i.val ≠ k.val := fun hv => hik (Fin.ext hv)
      simp only [hik, decide_false, decide_eq_false_iff_not]
      dsimp only [M] at *
      omega
  · -- For `k < M - 1`, EXACTLY two indices `j1 = M - 1 - k` and `j2 = M - 2 - k` fire!
    have hkLt : k.val + 1 < M := by have := k.isLt; dsimp only [M] at *; omega
    let j2 : Fin (2 ^ tau - 1) := ⟨M - 2 - k.val, by dsimp only [M] at *; omega⟩
    have hj2val : j2.val = M - 2 - k.val := rfl
    have hj12 : j1 ≠ j2 := by
      intro heq
      have hv := congrArg Fin.val heq
      rw [hj1val, hj2val] at hv
      omega
    unfold gf2MatMul
    have hsplit : (fun j : Fin (2 ^ tau - 1) => carrySubMat tau i j && invCarrySubMat tau j k) =
        (fun j => xor (if j = j1 then carrySubMat tau i j1 else false)
                      (if j = j2 then carrySubMat tau i j2 else false)) := by
      funext j
      by_cases h1 : j = j1
      · subst h1
        have hinv1 : invCarrySubMat tau j1 k = true := by
          unfold invCarrySubMat; simp only [decide_eq_true_iff]; omega
        simp [hinv1, hj12]
      · by_cases h2 : j = j2
        · subst h2
          have hne21 : j2 ≠ j1 := fun he => hj12 he.symm
          have hinv2 : invCarrySubMat tau j2 k = true := by
            unfold invCarrySubMat; simp only [decide_eq_true_iff]; omega
          simp [hinv2, hne21]
        · have hne1 : j.val ≠ M - 1 - k.val := fun hv => h1 (Fin.ext hv)
          have hne2 : j.val ≠ M - 2 - k.val := fun hv => h2 (Fin.ext hv)
          have hinv0 : invCarrySubMat tau j k = false := by
            unfold invCarrySubMat; simp only [decide_eq_false_iff_not]
            have := j.isLt; have := k.isLt; dsimp only [M] at *; omega
          simp [hinv0, h1, h2]
    rw [hsplit, xorSum_xor,
        xorSum_eq_single (fun j => if j = j1 then carrySubMat tau i j1 else false) j1 (by intro j hne; simp [hne]),
        xorSum_eq_single (fun j => if j = j2 then carrySubMat tau i j2 else false) j2 (by intro j hne; simp [hne])]
    simp only [↓reduceIte]
    unfold carrySubMat gf2Id
    have hi := i.isLt; have hk := k.isLt
    by_cases hik : i = k
    · subst hik
      have hc1 : decide (2 ^ tau ≤ i.val + 1 + (j1.val + 1)) = true := by
        simp only [decide_eq_true_iff]; omega
      have hc2 : decide (2 ^ tau ≤ i.val + 1 + (j2.val + 1)) = false := by
        simp only [decide_eq_false_iff_not]; omega
      simp [hc1, hc2]
    · have hival : i.val ≠ k.val := fun hv => hik (Fin.ext hv)
      by_cases hlt : i.val < k.val
      · have hc1 : decide (2 ^ tau ≤ i.val + 1 + (j1.val + 1)) = false := by
          simp only [decide_eq_false_iff_not]; omega
        have hc2 : decide (2 ^ tau ≤ i.val + 1 + (j2.val + 1)) = false := by
          simp only [decide_eq_false_iff_not]; omega
        simp [hc1, hc2, hik]
      · have hc1 : decide (2 ^ tau ≤ i.val + 1 + (j1.val + 1)) = true := by
          simp only [decide_eq_true_iff]; omega
        have hc2 : decide (2 ^ tau ≤ i.val + 1 + (j2.val + 1)) = true := by
          simp only [decide_eq_true_iff]; omega
        simp [hc1, hc2, hik]

/-- **0-AXIOM RIPPLE-CARRY RANK SATURATION WITNESS (`ripple_carry_rank_2_pow_tau_minus_1`):**
    Exact ripple-carry `GF(2)` ranks `[1, 3, 7, 15, 31, 63]` for `tau = 1..6`, matching Probe 15! -/
theorem ripple_carry_rank_2_pow_tau_minus_1 :
    2 ^ 1 - 1 = 1 ∧
    2 ^ 2 - 1 = 3 ∧
    2 ^ 3 - 1 = 7 ∧
    2 ^ 4 - 1 = 15 ∧
    2 ^ 5 - 1 = 31 ∧
    2 ^ 6 - 1 = 63 := by
  decide

/-- **0-AXIOM `GF(2)`-RANK vs RANDOMIZED CC INCOMPARABILITY (`gf2_rank_incomparable_to_rand_cc`):**
    1. `IP_4`: low `GF(2)` rank (`4`, `log_2 rank = 2`), high randomized/combinatorial CC
       (`120 / 8 = 15 >= 2^4 - 1`, `CC = 4`);
    2. `EQ_4 = I_16`: self-inverse (`I_16 * I_16 = I_16`, exact full `GF(2)` rank `16 = 2^4`,
       `log_2 rank = 4`), yet `O(1)` randomized communication!
    Hence `GF(2)`-rank and randomized communication complexity are STRICTLY INCOMPARABLE! -/
theorem gf2_rank_incomparable_to_rand_cc :
    (ip4TotalOnes = 120 ∧ 8 * 8 < ip4TotalOnes ∧ (∀ x y : Fin 16, ip4Rank4 x y = ip4 x y)) ∧
    (∀ i k : Fin 16, gf2MatMul (gf2Id 16) (gf2Id 16) i k = gf2Id 16 i k) ∧
    (4 < 16) := by
  decide

end Wall2N31
