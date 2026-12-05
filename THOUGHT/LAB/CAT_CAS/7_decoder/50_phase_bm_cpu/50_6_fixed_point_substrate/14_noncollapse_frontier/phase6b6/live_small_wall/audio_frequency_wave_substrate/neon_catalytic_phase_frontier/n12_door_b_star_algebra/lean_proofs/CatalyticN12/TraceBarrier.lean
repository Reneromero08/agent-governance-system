-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12.Barrier
import CatalyticN12.TruncPoly

/-!
# Theorem B: Cyclic-Cut Trace & Multi-Trace Barrier (`CatalyticN12.TraceBarrier`)

Proves an unconditional barrier over ANY commutative unital ring `K` for arbitrary
(ungraded, unbounded-degree, unbounded-register) clean passive non-commutative register
programs whose passive scalar output register `O_scalar` may accumulate ARBITRARY
multivariate polynomials in traces of non-commutative register words:
  `O_scalar ← O_scalar + P(tr(W_1(R)), ..., tr(W_k(R)))`.

Using the cyclic shift `X = ε • P_N` in `Mat (TruncPoly K (N + 1)) N` (over `K[ε]/(ε^{N+1})`)
and the cyclic cut subalgebra `S_circ(c)`:
  1. **`trace_passive_barrier`**: For every `N ≥ 2` with `tracePassAccessCount prog ≤ N`,
     any clean multi-trace passive program computing `O_scalar ← O_scalar + ∑_k c_k • tr(X^k)`
     (or `O_scalar + tr(f(X))`) satisfies `FiniteDiff.natCastK N * KAlg.coeff f N = 0`
     (hence `KAlg.coeff f N = 0` over `Int`, `Rat`, char `0`, or char `p > N`).
  2. Non-vacuity & sharpness:
     * `nonvac_circShift_trace_nonzero`: `tr((ε • P_4)^4)` has `ε^4` coefficient `4 ≠ 0`.
     * `traceFdProg_correct`: finite differences achieve `(k! : K) • tr(X^k)` in `k + 1` accesses
       (so `N = t - 1` is sharp!).
     * `nonvac_trace_t4_no_trX4`: no clean `t ≤ 4` multi-trace program over `Int` computes `tr(X^4)`.
-/

namespace CatalyticN12
namespace TraceBarrier

universe u v

-- =========================================================================
-- 1. Cyclic Distance & Cyclic Shift `X = ε • P_N`
-- =========================================================================

/-- Forward cyclic distance from `i` to `c` on `Z / N Z` (`i, c < N`). -/
def circDist (N i c : Nat) : Nat := (c + N - i) % N

theorem circDist_lt {N i c : Nat} (hN : 1 ≤ N) : circDist N i c < N :=
  Nat.mod_lt _ (by omega)

theorem circDist_eq_of_le {N i c : Nat} (hc : c < N) (hle : i ≤ c) :
    circDist N i c = c - i := by
  unfold circDist
  have h1 : c + N - i = (c - i) + N := by omega
  rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]

theorem circDist_eq_of_gt {N i c : Nat} (hi : i < N) (hgt : c < i) :
    circDist N i c = c + N - i := by
  unfold circDist
  exact Nat.mod_eq_of_lt (by omega)

theorem circDist_step {N i c k : Nat} (hi : i < N) (hc : c < N)
    (hk : k ≤ circDist N i c) :
    circDist N ((i + k) % N) c = circDist N i c - k := by
  by_cases hle : i ≤ c
  · have hD : circDist N i c = c - i := circDist_eq_of_le hc hle
    rw [hD] at hk ⊢
    have hmod : (i + k) % N = i + k := Nat.mod_eq_of_lt (by omega)
    rw [hmod, circDist_eq_of_le hc (by omega)]
    omega
  · have hgt : c < i := by omega
    have hD : circDist N i c = c + N - i := circDist_eq_of_gt hi hgt
    rw [hD] at hk ⊢
    by_cases hwrap : i + k < N
    · have hmod : (i + k) % N = i + k := Nat.mod_eq_of_lt hwrap
      rw [hmod, circDist_eq_of_gt hwrap (by omega)]
      omega
    · have h1 : i + k = (i + k - N) + N := by omega
      have hmod : (i + k) % N = i + k - N := by
        calc
          (i + k) % N = ((i + k - N) + N) % N := congrArg (· % N) h1
          _ = (i + k - N) % N := Nat.add_mod_right _ _
          _ = i + k - N := Nat.mod_eq_of_lt (by omega)
      rw [hmod, circDist_eq_of_le hc (by omega)]
      omega

theorem mod_add_ne_self {N i d : Nat} (hi : i < N) (hd1 : 1 ≤ d) (hdN : d < N) :
    (i + d) % N ≠ i := by
  by_cases hlt : i + d < N
  · rw [Nat.mod_eq_of_lt hlt]; omega
  · have h1 : i + d = (i + d - N) + N := by omega
    have hmod : (i + d) % N = i + d - N := by
      calc
        (i + d) % N = ((i + d - N) + N) % N := congrArg (· % N) h1
        _ = (i + d - N) % N := Nat.add_mod_right _ _
        _ = i + d - N := Nat.mod_eq_of_lt (by omega)
    rw [hmod]; omega

/-- Cyclic shift matrix `X = ε • P_N` in `Mat (TruncPoly K (N + 1)) N`. -/
def circShift (K : Type u) [CRing K] (N : Nat) : Mat (TruncPoly K (N + 1)) N :=
  fun i j => ⟨fun d => if j.val = (i.val + 1) % N ∧ d.val = 1 then 1 else 0⟩

section CircMat

variable {K : Type u} [CRing K]

theorem circShift_npow_coeff {N : Nat} (hN : 1 ≤ N) (k : Nat) (hk : k ≤ N)
    (i j : Fin N) (d : Fin (N + 1)) :
    (NRing.npow (circShift K N) k i j).coeff d =
      if j.val = (i.val + k) % N ∧ d.val = k then 1 else 0 := by
  induction k generalizing j d with
  | zero =>
    simp only [NRing.npow_zero, Mat.one_apply, Nat.add_zero, Nat.mod_eq_of_lt i.isLt]
    by_cases hij : i = j
    · subst hij
      simp [TruncPoly.one_coeff]
    · have hne : j.val ≠ i.val := fun h => hij (Fin.ext h.symm)
      simp only [hij, hne, false_and, ↓reduceIte, TruncPoly.zero_coeff]
  | succ m ih =>
    simp only [NRing.npow_succ, Mat.mul_apply, TruncPoly.finSum_coeff]
    have hNpos : 0 < N := by omega
    let predJ : Fin N := ⟨(j.val + N - 1) % N, Nat.mod_lt (j.val + N - 1) hNpos⟩
    have hpred_step : (predJ.val + 1) % N = j.val := by
      dsimp only [predJ]
      by_cases hj0 : j.val = 0
      · have h0 : 0 + N - 1 = N - 1 := by omega
        have h1 : (0 + N - 1) % N = N - 1 := by rw [h0, Nat.mod_eq_of_lt (by omega)]
        rw [hj0, h1]
        have h2 : N - 1 + 1 = N := by omega
        rw [h2, Nat.mod_self]
      · have hjlt : j.val - 1 < N := by have := j.isLt; omega
        have h1 : j.val + N - 1 = (j.val - 1) + N := by omega
        rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hjlt]
        have h2 : j.val - 1 + 1 = j.val := by omega
        rw [h2, Nat.mod_eq_of_lt j.isLt]
    rw [NRing.finSum_single predJ]
    · simp only [TruncPoly.mul_coeff]
      by_cases hd0 : d.val = 0
      · simp only [hd0, sumRange, CRing.zero_add, Nat.sub_zero]
        rw [TruncPoly.coeffAt_lt (circShift K N predJ j) (Nat.zero_lt_succ N)]
        simp [circShift, NRing.mul_zero]
      · have hd1 : 1 ≤ d.val := by omega
        rw [sumRange_single (d.val + 1) (d.val - 1) (by omega)]
        · have hsub : d.val - (d.val - 1) = 1 := by omega
          have hdm1_lt : d.val - 1 < N + 1 := by have := d.isLt; omega
          have h1_lt : 1 < N + 1 := by omega
          rw [hsub, TruncPoly.coeffAt_lt _ hdm1_lt, TruncPoly.coeffAt_lt _ h1_lt]
          rw [ih (by omega) predJ ⟨d.val - 1, hdm1_lt⟩]
          have hcs : (circShift K N predJ j).coeff ⟨1, h1_lt⟩ = 1 := by
            simp [circShift, hpred_step]
          rw [hcs, NRing.mul_one]
          have hiff :
              (predJ.val = (i.val + m) % N ∧ d.val - 1 = m) ↔
                (j.val = (i.val + (m + 1)) % N ∧ d.val = m + 1) := by
            constructor
            · rintro ⟨h1, h2⟩
              refine ⟨?_, by omega⟩
              rw [← hpred_step, h1, Nat.mod_add_mod, Nat.add_assoc]
            · rintro ⟨h1, h2⟩
              refine ⟨?_, by omega⟩
              dsimp only [predJ]
              rw [h1]
              have hadd1 : (i.val + (m + 1)) % N + N - 1 = (i.val + m) % N + N ∨
                  (i.val + (m + 1)) % N + N - 1 = (i.val + m) % N := by
                have hlt1 := Nat.mod_lt (i.val + m) (show 0 < N by omega)
                by_cases hwrap : (i.val + m) % N + 1 < N
                · have heq : (i.val + (m + 1)) % N = (i.val + m) % N + 1 := by
                    have h3 : i.val + (m + 1) = (i.val + m) + 1 := by omega
                    rw [h3, Nat.add_mod]
                    by_cases hN1 : N = 1
                    · omega
                    · rw [Nat.mod_eq_of_lt (a := 1) (by omega), Nat.mod_eq_of_lt hwrap]
                  left; omega
                · have heq0 : (i.val + m) % N = N - 1 := by omega
                  have heq : (i.val + (m + 1)) % N = 0 := by
                    have h3 : i.val + (m + 1) = (i.val + m) + 1 := by omega
                    rw [h3, Nat.add_mod, heq0]
                    by_cases hN1 : N = 1
                    · subst hN1; simp
                    · rw [Nat.mod_eq_of_lt (a := 1) (by omega)]
                      have h4 : N - 1 + 1 = N := by omega
                      rw [h4, Nat.mod_self]
                  right; omega
              rcases hadd1 with hl | hr
              · rw [hl, Nat.add_mod_right, Nat.mod_mod]
              · rw [hr, Nat.mod_mod]
          by_cases hcond : predJ.val = (i.val + m) % N ∧ d.val - 1 = m
          · have hcond' := hiff.mp hcond
            simp [hcond, hcond']
          · have hcond' : ¬ (j.val = (i.val + (m + 1)) % N ∧ d.val = m + 1) :=
              fun hc => hcond (hiff.mpr hc)
            simp [hcond, hcond']
        · intro e he hne
          have hsub_ne : d.val - e ≠ 1 := by omega
          have hsub_lt : d.val - e < N + 1 := by have := d.isLt; omega
          rw [TruncPoly.coeffAt_lt (circShift K N predJ j) hsub_lt]
          simp [circShift, hsub_ne, NRing.mul_zero]
    · intro r hr
      simp only [TruncPoly.mul_coeff]
      apply sumRange_eq_zero
      intro e he
      have hsub_lt : d.val - e < N + 1 := by have := d.isLt; omega
      rw [TruncPoly.coeffAt_lt (circShift K N r j) hsub_lt]
      have hne_step : j.val ≠ (r.val + 1) % N := by
        intro heq
        apply hr
        apply Fin.ext
        dsimp only [predJ]
        rw [heq]
        by_cases hwrap : r.val + 1 < N
        · rw [Nat.mod_eq_of_lt hwrap]
          have h1 : r.val + 1 + N - 1 = r.val + N := by omega
          rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt r.isLt]
        · have hrN : r.val = N - 1 := by have := r.isLt; omega
          have h0 : (r.val + 1) % N = 0 := by
            have h2 : r.val + 1 = N := by omega
            rw [h2, Nat.mod_self]
          rw [h0]
          have h3 : 0 + N - 1 = N - 1 := by omega
          rw [h3, Nat.mod_eq_of_lt (by omega), hrN]
      simp [circShift, hne_step, NRing.mul_zero]

theorem circShift_npow_gt_zero {N : Nat} (hN : 1 ≤ N) (k : Nat) (hk : N < k) :
    NRing.npow (circShift K N) k = 0 := by
  have hN1 : NRing.npow (circShift K N) (N + 1) = 0 := by
    apply Mat.ext
    intro i j
    apply TruncPoly.ext
    intro d
    simp only [NRing.npow_succ, Mat.mul_apply, Mat.zero_apply, TruncPoly.zero_coeff,
      TruncPoly.finSum_coeff]
    apply NRing.finSum_eq_zero
    intro r
    simp only [TruncPoly.mul_coeff]
    apply sumRange_eq_zero
    intro e he
    have he_lt : e < N + 1 := by have := d.isLt; omega
    have hsub_lt : d.val - e < N + 1 := by have := d.isLt; omega
    rw [TruncPoly.coeffAt_lt _ he_lt, TruncPoly.coeffAt_lt _ hsub_lt,
      circShift_npow_coeff hN N (Nat.le_refl N)]
    by_cases h1 : e = N
    · have hsub0 : d.val - e = 0 := by have := d.isLt; omega
      simp [circShift, hsub0, NRing.mul_zero]
    · simp [h1, NRing.zero_mul]
  have hk_eq : k = (N + 1) + (k - (N + 1)) := by omega
  rw [hk_eq]
  generalize k - (N + 1) = t
  induction t with
  | zero => simpa using hN1
  | succ s ih =>
    rw [← Nat.add_assoc, NRing.npow_succ, ih, NRing.zero_mul]

theorem trace_circShift_npow_coeff_N {N : Nat} (hN : 1 ≤ N) (k : Nat) :
    (Mat.trace (NRing.npow (circShift K N) k)).coeff ⟨N, Nat.lt_succ_self N⟩ =
      if k = N then FiniteDiff.natCastK N else 0 := by
  by_cases hkN : k = N
  · subst hkN
    simp only [↓reduceIte, Mat.trace, TruncPoly.finSum_coeff]
    have hpt : ∀ i : Fin k,
        (NRing.npow (circShift K k) k i i).coeff ⟨k, Nat.lt_succ_self k⟩ = 1 := by
      intro i
      rw [circShift_npow_coeff hN k (Nat.le_refl k)]
      simp [Nat.add_mod_right, Nat.mod_eq_of_lt i.isLt]
    rw [NRing.finSum_congr hpt]
    exact Mat.finSum_const_one k
  · simp only [hkN, ↓reduceIte, Mat.trace, TruncPoly.finSum_coeff]
    by_cases hlt : k < N
    · apply NRing.finSum_eq_zero
      intro i
      rw [circShift_npow_coeff hN k (by omega)]
      have hne : ¬ (N = k) := by omega
      simp [hne]
    · rw [circShift_npow_gt_zero hN k (by omega)]
      exact NRing.finSum_eq_zero _ (fun _ => rfl)

theorem trace_circShift_zero {N : Nat} (hN2 : 2 ≤ N) :
    Mat.trace (circShift K N) = 0 := by
  apply TruncPoly.ext
  intro d
  simp only [Mat.trace, TruncPoly.finSum_coeff, TruncPoly.zero_coeff]
  apply NRing.finSum_eq_zero
  intro i
  have hne : i.val ≠ (i.val + 1) % N := (mod_add_ne_self i.isLt (by omega) (by omega)).symm
  simp [circShift, hne]

-- =========================================================================
-- 2. Cyclically Graded, Scalar-Constant & Cyclic-Cut Subalgebras
-- =========================================================================

/-- Cyclically graded matrix: entry `(i, j)` at `ε^d` vanishes unless `j ≡ i + d (mod N)`. -/
def IsCircGraded {N : Nat} (M : Mat (TruncPoly K (N + 1)) N) : Prop :=
  ∀ (i j : Fin N) (d : Fin (N + 1)), j.val ≠ (i.val + d.val) % N → (M i j).coeff d = 0

/-- Constant-term scalar diagonal: `(M i i).coeff 0 = μ` for all `i : Fin N`. -/
def HasScalarConst {N : Nat} (M : Mat (TruncPoly K (N + 1)) N) (μ : K) : Prop :=
  ∀ i : Fin N, (M i i).coeff ⟨0, Nat.zero_lt_succ N⟩ = μ

/-- Cyclic cut subalgebra `S_circ(c)`: `(M i j).coeff d = 0` whenever `circDist N i c < d`. -/
def InCircCut {N : Nat} (c : Fin N) (M : Mat (TruncPoly K (N + 1)) N) : Prop :=
  ∀ (i j : Fin N) (d : Fin (N + 1)), circDist N i.val c.val < d.val → (M i j).coeff d = 0

theorem isCircGraded_zero {N : Nat} : IsCircGraded (0 : Mat (TruncPoly K (N + 1)) N) :=
  fun _ _ _ _ => rfl

theorem isCircGraded_one {N : Nat} : IsCircGraded (1 : Mat (TruncPoly K (N + 1)) N) := by
  intro i j d hne
  simp only [Mat.one_apply]
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte, TruncPoly.one_coeff]
    by_cases hd0 : d.val = 0
    · exfalso; apply hne; rw [hd0, Nat.add_zero, Nat.mod_eq_of_lt i.isLt]
    · simp [hd0]
  · simp [hij]

theorem isCircGraded_circShift (N : Nat) : IsCircGraded (circShift K N) := by
  intro i j d hne
  simp only [circShift]
  by_cases h : j.val = (i.val + 1) % N ∧ d.val = 1
  · exfalso; apply hne; rw [h.2]; exact h.1
  · simp [h]

theorem isCircGraded_add {N : Nat} {A B : Mat (TruncPoly K (N + 1)) N}
    (hA : IsCircGraded A) (hB : IsCircGraded B) : IsCircGraded (A + B) := by
  intro i j d hne
  simp only [Mat.add_apply, TruncPoly.add_coeff, hA i j d hne, hB i j d hne, NRing.add_zero]

theorem isCircGraded_smul {N : Nat} (k : K) {A : Mat (TruncPoly K (N + 1)) N}
    (hA : IsCircGraded A) : IsCircGraded (KAlg.act k A) := by
  intro i j d hne
  simp only [Mat.kalgTrunc_smul_coeff, hA i j d hne, NRing.mul_zero]

theorem isCircGraded_mul {N : Nat} {A B : Mat (TruncPoly K (N + 1)) N}
    (hA : IsCircGraded A) (hB : IsCircGraded B) : IsCircGraded (A * B) := by
  intro i j d hne
  simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
  apply NRing.finSum_eq_zero
  intro r
  simp only [TruncPoly.mul_coeff]
  apply sumRange_eq_zero
  intro e he
  have he_lt : e < N + 1 := by have := d.isLt; omega
  have hsub_lt : d.val - e < N + 1 := by have := d.isLt; omega
  rw [TruncPoly.coeffAt_lt (A i r) he_lt, TruncPoly.coeffAt_lt (B r j) hsub_lt]
  by_cases hr : r.val = (i.val + e) % N
  · have hj : j.val ≠ (r.val + (d.val - e)) % N := by
      intro heq
      apply hne
      rw [heq, hr, Nat.mod_add_mod]
      have hsum : i.val + e + (d.val - e) = i.val + d.val := by omega
      rw [hsum]
    rw [hB r j ⟨d.val - e, hsub_lt⟩ hj, NRing.mul_zero]
  · rw [hA i r ⟨e, he_lt⟩ hr, NRing.zero_mul]

theorem hasScalarConst_zero {N : Nat} : HasScalarConst (0 : Mat (TruncPoly K (N + 1)) N) 0 :=
  fun _ => rfl

theorem hasScalarConst_one {N : Nat} : HasScalarConst (1 : Mat (TruncPoly K (N + 1)) N) 1 := by
  intro i; simp [Mat.one_apply]

theorem hasScalarConst_circShift (N : Nat) : HasScalarConst (circShift K N) 0 := by
  intro i; simp [circShift]

theorem hasScalarConst_add {N : Nat} {A B : Mat (TruncPoly K (N + 1)) N} {μA μB : K}
    (hA : HasScalarConst A μA) (hB : HasScalarConst B μB) :
    HasScalarConst (A + B) (μA + μB) := by
  intro i
  simp only [Mat.add_apply, TruncPoly.add_coeff]
  rw [hA i, hB i]

theorem hasScalarConst_smul {N : Nat} (k : K) {A : Mat (TruncPoly K (N + 1)) N} {μ : K}
    (hA : HasScalarConst A μ) : HasScalarConst (KAlg.act k A) (k * μ) := by
  intro i
  simp only [Mat.kalgTrunc_smul_coeff]
  rw [hA i]

theorem hasScalarConst_mul {N : Nat} {A B : Mat (TruncPoly K (N + 1)) N} {μA μB : K}
    (hAg : IsCircGraded A) (hAd : HasScalarConst A μA) (hBd : HasScalarConst B μB) :
    HasScalarConst (A * B) (μA * μB) := by
  intro i
  simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
  rw [NRing.finSum_single i]
  · rw [TruncPoly.mul_zero_deg _ _ rfl, hAd i, hBd i]
  · intro r hr
    rw [TruncPoly.mul_zero_deg _ _ rfl]
    have hne : r.val ≠ (i.val + 0) % N := by
      rw [Nat.add_zero, Nat.mod_eq_of_lt i.isLt]
      exact fun h => hr (Fin.ext h)
    rw [hAg i r ⟨0, Nat.zero_lt_succ N⟩ hne, NRing.zero_mul]

theorem inCircCut_zero {N : Nat} (c : Fin N) :
    InCircCut c (0 : Mat (TruncPoly K (N + 1)) N) := fun _ _ _ _ => rfl

theorem inCircCut_one {N : Nat} (c : Fin N) :
    InCircCut c (1 : Mat (TruncPoly K (N + 1)) N) := by
  intro i j d hd
  simp only [Mat.one_apply]
  by_cases hij : i = j
  · subst hij
    have hd0 : d.val ≠ 0 := by omega
    simp [hd0]
  · simp [hij]

theorem inCircCut_add {N : Nat} {c : Fin N} {A B : Mat (TruncPoly K (N + 1)) N}
    (hA : InCircCut c A) (hB : InCircCut c B) : InCircCut c (A + B) := by
  intro i j d hd
  simp only [Mat.add_apply, TruncPoly.add_coeff, hA i j d hd, hB i j d hd, NRing.add_zero]

theorem inCircCut_smul {N : Nat} {c : Fin N} (k : K) {A : Mat (TruncPoly K (N + 1)) N}
    (hA : InCircCut c A) : InCircCut c (KAlg.act k A) := by
  intro i j d hd
  simp only [Mat.kalgTrunc_smul_coeff, hA i j d hd, NRing.mul_zero]

/-- **KEY ALGEBRA CLOSURE:** `IsCircGraded ∧ InCircCut c` is closed under matrix multiplication! -/
theorem inCircCut_mul {N : Nat} {c : Fin N} {A B : Mat (TruncPoly K (N + 1)) N}
    (hAg : IsCircGraded A) (hAc : InCircCut c A) (hBc : InCircCut c B) :
    InCircCut c (A * B) := by
  intro i j d hd
  simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
  apply NRing.finSum_eq_zero
  intro r
  simp only [TruncPoly.mul_coeff]
  apply sumRange_eq_zero
  intro e he
  have he_lt : e < N + 1 := by have := d.isLt; omega
  have hsub_lt : d.val - e < N + 1 := by have := d.isLt; omega
  rw [TruncPoly.coeffAt_lt (A i r) he_lt, TruncPoly.coeffAt_lt (B r j) hsub_lt]
  by_cases h1 : circDist N i.val c.val < e
  · rw [hAc i r ⟨e, he_lt⟩ h1, NRing.zero_mul]
  · by_cases hr : r.val = (i.val + e) % N
    · have hle : e ≤ circDist N i.val c.val := by omega
      have hdist_r : circDist N r.val c.val = circDist N i.val c.val - e := by
        rw [hr]; exact circDist_step i.isLt c.isLt hle
      have h2 : circDist N r.val c.val < d.val - e := by omega
      rw [hBc r j ⟨d.val - e, hsub_lt⟩ h2, NRing.mul_zero]
    · rw [hAg i r ⟨e, he_lt⟩ hr, NRing.zero_mul]

/-- **KEY TRACE VANISHING:** If `M` is `IsCircGraded` and `InCircCut c`, then `tr(M)` is a
    pure constant polynomial (`IsConstPoly (Mat.trace M)`), i.e., vanishes at ALL `ε^d` (`d ≥ 1`)! -/
theorem trace_isConstPoly_of_circCut {N : Nat} (hN : 1 ≤ N) {c : Fin N}
    {M : Mat (TruncPoly K (N + 1)) N} (hMg : IsCircGraded M) (hMc : InCircCut c M) :
    TruncPoly.IsConstPoly (Mat.trace M) := by
  intro d hd
  simp only [Mat.trace, TruncPoly.finSum_coeff]
  apply NRing.finSum_eq_zero
  intro i
  by_cases hdN : d.val < N
  · have hne : i.val ≠ (i.val + d.val) % N := (mod_add_ne_self i.isLt hd hdN).symm
    exact hMg i i d hne
  · have hd_eq : d.val = N := by have := d.isLt; omega
    have hlt : circDist N i.val c.val < d.val := by
      rw [hd_eq]; exact circDist_lt hN
    exact hMc i i d hlt

-- =========================================================================
-- 3. Truncation, Agreement, and Exact Degree-`d` Linearization
-- =========================================================================

theorem truncPolyMat_isCircGraded {N : Nat} (d : Nat) {M : Mat (TruncPoly K (N + 1)) N}
    (hM : IsCircGraded M) : IsCircGraded (Mat.truncPolyMat d M) := by
  intro i j e hne
  by_cases hlt : e.val < d
  · rw [Mat.truncPolyMat_lt d M i j hlt]; exact hM i j e hne
  · exact Mat.truncPolyMat_ge d M i j (by omega)

theorem truncPolyMat_hasScalarConst {N : Nat} {d : Nat} (hd : 1 ≤ d)
    {M : Mat (TruncPoly K (N + 1)) N} {μ : K} (hM : HasScalarConst M μ) :
    HasScalarConst (Mat.truncPolyMat d M) μ := by
  intro i
  rw [Mat.truncPolyMat_lt d M i i (by simp; omega)]
  exact hM i

theorem truncPolyMat_idem {N : Nat} (d : Nat) (M : Mat (TruncPoly K (N + 1)) N) :
    Mat.truncPolyMat d (Mat.truncPolyMat d M) = Mat.truncPolyMat d M := by
  apply Mat.ext
  intro i j
  apply TruncPoly.ext
  intro e
  by_cases hlt : e.val < d
  · rw [Mat.truncPolyMat_lt d _ i j hlt]
  · rw [Mat.truncPolyMat_ge d _ i j (by omega), Mat.truncPolyMat_ge d _ i j (by omega)]

theorem mul_circ_agree_lt {N : Nat} (d : Nat) {A A' B B' : Mat (TruncPoly K (N + 1)) N}
    (hA : ∀ i j (e : Fin (N + 1)), e.val < d → (A i j).coeff e = (A' i j).coeff e)
    (hB : ∀ i j (e : Fin (N + 1)), e.val < d → (B i j).coeff e = (B' i j).coeff e) :
    ∀ i j (e : Fin (N + 1)), e.val < d → ((A * B) i j).coeff e = ((A' * B') i j).coeff e := by
  intro i j e he
  simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
  apply NRing.finSum_congr
  intro r
  exact TruncPoly.mul_agree_lt d (hA i r) (hB r j) e he

/-- Exact degree-`d` linearization of multiplication of cyclically graded matrices (`1 ≤ d`). -/
theorem mul_circ_deg_linear {N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    {A B : Mat (TruncPoly K (N + 1)) N} {μA μB : K}
    (hAg : IsCircGraded A) (hBg : IsCircGraded B)
    (hAd : HasScalarConst A μA) (hBd : HasScalarConst B μB)
    (i j : Fin N) :
    ((A * B) i j).coeff d =
      ((Mat.truncPolyMat d.val A * Mat.truncPolyMat d.val B) i j).coeff d +
        μA * (B i j).coeff d + (A i j).coeff d * μB := by
  simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
  have hpt : ∀ r : Fin N,
      (A i r * B r j).coeff d =
        (Mat.truncPolyMat d.val A i r * Mat.truncPolyMat d.val B r j).coeff d +
          (A i r).coeff ⟨0, Nat.zero_lt_succ N⟩ * (B r j).coeff d +
            (A i r).coeff d * (B r j).coeff ⟨0, Nat.zero_lt_succ N⟩ := by
    intro r
    exact TruncPoly.mul_deg_linear hd (A i r) (B r j)
  rw [NRing.finSum_congr hpt, NRing.finSum_add, NRing.finSum_add]
  have hS1 :
      NRing.finSum (fun r : Fin N => (A i r).coeff ⟨0, Nat.zero_lt_succ N⟩ * (B r j).coeff d) =
        μA * (B i j).coeff d := by
    rw [NRing.finSum_single i]
    · rw [hAd i]
    · intro r hr
      have hne : r.val ≠ (i.val + 0) % N := by
        rw [Nat.add_zero, Nat.mod_eq_of_lt i.isLt]
        exact fun h => hr (Fin.ext h)
      rw [hAg i r ⟨0, Nat.zero_lt_succ N⟩ hne, NRing.zero_mul]
  have hS2 :
      NRing.finSum (fun r : Fin N => (A i r).coeff d * (B r j).coeff ⟨0, Nat.zero_lt_succ N⟩) =
        (A i j).coeff d * μB := by
    rw [NRing.finSum_single j]
    · rw [hBd j]
    · intro r hr
      have hne : j.val ≠ (r.val + 0) % N := by
        rw [Nat.add_zero, Nat.mod_eq_of_lt r.isLt]
        exact fun h => hr (Fin.ext h.symm)
      rw [hBg r j ⟨0, Nat.zero_lt_succ N⟩ hne, NRing.mul_zero]
  rw [hS1, hS2]

-- =========================================================================
-- 4. Lifting Properties to `NCPoly.evalWord`, `NCPoly.evalPoly`, `execGenProg`
-- =========================================================================

theorem evalWord_isCircGraded {m N : Nat} (w : List (Fin m))
    (regs : Fin m → Mat (TruncPoly K (N + 1)) N) (h : ∀ r, IsCircGraded (regs r)) :
    IsCircGraded (NCPoly.evalWord w regs) := by
  induction w with
  | nil => exact isCircGraded_one
  | cons a ws ih => exact isCircGraded_mul (h a) ih

theorem evalPoly_isCircGraded {m N : Nat} (p : NCPoly K m)
    (regs : Fin m → Mat (TruncPoly K (N + 1)) N) (h : ∀ r, IsCircGraded (regs r)) :
    IsCircGraded (NCPoly.evalPoly p regs) := by
  induction p with
  | nil => exact isCircGraded_zero
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    exact isCircGraded_add (isCircGraded_smul c (evalWord_isCircGraded w regs h)) ih

theorem evalWord_hasScalarConst {m N : Nat} (w : List (Fin m))
    (regs : Fin m → Mat (TruncPoly K (N + 1)) N) (μ : Fin m → K)
    (hg : ∀ r, IsCircGraded (regs r)) (hd : ∀ r, HasScalarConst (regs r) (μ r)) :
    HasScalarConst (NCPoly.evalWord w regs) (NCPoly.evalWordScalar w μ) := by
  induction w with
  | nil => exact hasScalarConst_one
  | cons a ws ih => exact hasScalarConst_mul (hg a) (hd a) ih

theorem evalPoly_hasScalarConst {m N : Nat} (p : NCPoly K m)
    (regs : Fin m → Mat (TruncPoly K (N + 1)) N) (μ : Fin m → K)
    (hg : ∀ r, IsCircGraded (regs r)) (hd : ∀ r, HasScalarConst (regs r) (μ r)) :
    HasScalarConst (NCPoly.evalPoly p regs) (NCPoly.evalPolyScalar p μ) := by
  induction p with
  | nil => exact hasScalarConst_zero
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    exact hasScalarConst_add
      (hasScalarConst_smul c (evalWord_hasScalarConst w regs μ hg hd)) ih

theorem evalWord_inCircCut {m N : Nat} (c : Fin N) (w : List (Fin m))
    (regs : Fin m → Mat (TruncPoly K (N + 1)) N)
    (hg : ∀ r, IsCircGraded (regs r)) (hc : ∀ r, InCircCut c (regs r)) :
    InCircCut c (NCPoly.evalWord w regs) := by
  induction w with
  | nil => exact inCircCut_one c
  | cons a ws ih => exact inCircCut_mul (hg a) (hc a) ih

theorem evalPoly_inCircCut {m N : Nat} (c : Fin N) (p : NCPoly K m)
    (regs : Fin m → Mat (TruncPoly K (N + 1)) N)
    (hg : ∀ r, IsCircGraded (regs r)) (hc : ∀ r, InCircCut c (regs r)) :
    InCircCut c (NCPoly.evalPoly p regs) := by
  induction p with
  | nil => exact inCircCut_zero c
  | cons term ps ih =>
    rcases term with ⟨k, w⟩
    exact inCircCut_add (inCircCut_smul k (evalWord_inCircCut c w regs hg hc)) ih

theorem evalWord_circ_agree_lt {m N : Nat} (d : Nat) (w : List (Fin m))
    (regs regs' : Fin m → Mat (TruncPoly K (N + 1)) N)
    (hag : ∀ r i j (e : Fin (N + 1)), e.val < d → (regs r i j).coeff e = (regs' r i j).coeff e) :
    ∀ i j (e : Fin (N + 1)), e.val < d →
      (NCPoly.evalWord w regs i j).coeff e = (NCPoly.evalWord w regs' i j).coeff e := by
  induction w with
  | nil => intro _ _ _ _; rfl
  | cons a ws ih => exact mul_circ_agree_lt d (hag a) ih

theorem evalPoly_circ_agree_lt {m N : Nat} (d : Nat) (p : NCPoly K m)
    (regs regs' : Fin m → Mat (TruncPoly K (N + 1)) N)
    (hag : ∀ r i j (e : Fin (N + 1)), e.val < d → (regs r i j).coeff e = (regs' r i j).coeff e) :
    ∀ i j (e : Fin (N + 1)), e.val < d →
      (NCPoly.evalPoly p regs i j).coeff e = (NCPoly.evalPoly p regs' i j).coeff e := by
  induction p with
  | nil => intro _ _ _ _; rfl
  | cons term ps ih =>
    rcases term with ⟨k, w⟩
    intro i j e he
    simp only [NCPoly.evalPoly, Mat.add_apply, TruncPoly.add_coeff, Mat.kalgTrunc_smul_coeff]
    rw [evalWord_circ_agree_lt d w regs regs' hag i j e he, ih i j e he]

theorem evalWord_circ_deg_linear {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    (w : List (Fin m)) (regs : Fin m → Mat (TruncPoly K (N + 1)) N) (μ : Fin m → K)
    (hg : ∀ r, IsCircGraded (regs r)) (hdiag : ∀ r, HasScalarConst (regs r) (μ r))
    (i j : Fin N) :
    (NCPoly.evalWord w regs i j).coeff d =
      (NCPoly.evalWord w (fun r => Mat.truncPolyMat d.val (regs r)) i j).coeff d +
        NRing.finSum (fun r : Fin m => NCPoly.derivWord r w μ * (regs r i j).coeff d) := by
  let tregs : Fin m → Mat (TruncPoly K (N + 1)) N := fun r => Mat.truncPolyMat d.val (regs r)
  have htg : ∀ r, IsCircGraded (tregs r) := fun r => truncPolyMat_isCircGraded d.val (hg r)
  have htd : ∀ r, HasScalarConst (tregs r) (μ r) :=
    fun r => truncPolyMat_hasScalarConst hd (hdiag r)
  have hag : ∀ r x y (e : Fin (N + 1)), e.val < d.val → (regs r x y).coeff e = (tregs r x y).coeff e :=
    fun r x y _ he => (Mat.truncPolyMat_lt d.val (regs r) x y he).symm
  induction w with
  | nil =>
    simp only [NCPoly.evalWord, NCPoly.derivWord, NRing.zero_mul]
    rw [NRing.finSum_zero, NRing.add_zero]
  | cons a ws ih =>
    simp only [NCPoly.evalWord]
    have hmul := mul_circ_deg_linear hd (hg a) (evalWord_isCircGraded ws regs hg)
      (hdiag a) (evalWord_hasScalarConst ws regs μ hg hdiag) i j
    have hmul_t := mul_circ_deg_linear hd (htg a) (evalWord_isCircGraded ws tregs htg)
      (htd a) (evalWord_hasScalarConst ws tregs μ htg htd) i j
    have hta0 : (tregs a i j).coeff d = 0 := Mat.truncPolyMat_ge d.val (regs a) i j (Nat.le_refl _)
    have hteq : Mat.truncPolyMat d.val (NCPoly.evalWord ws regs) =
        Mat.truncPolyMat d.val (NCPoly.evalWord ws tregs) := by
      apply Mat.ext; intro x y; apply TruncPoly.ext; intro e
      by_cases hlt : e.val < d.val
      · rw [Mat.truncPolyMat_lt d.val _ x y hlt, Mat.truncPolyMat_lt d.val _ x y hlt]
        exact evalWord_circ_agree_lt d.val ws regs tregs hag x y e hlt
      · rw [Mat.truncPolyMat_ge d.val _ x y (by omega), Mat.truncPolyMat_ge d.val _ x y (by omega)]
    rw [hta0, NRing.zero_mul, NRing.add_zero, truncPolyMat_idem, ← hteq] at hmul_t
    have hsum :
        NRing.finSum (fun r : Fin m => NCPoly.derivWord r (a :: ws) μ * (regs r i j).coeff d) =
          (regs a i j).coeff d * NCPoly.evalWordScalar ws μ +
            μ a * NRing.finSum (fun r : Fin m => NCPoly.derivWord r ws μ * (regs r i j).coeff d) := by
      have hterm : ∀ r : Fin m,
          NCPoly.derivWord r (a :: ws) μ * (regs r i j).coeff d =
            (if a = r then NCPoly.evalWordScalar ws μ * (regs r i j).coeff d else 0) +
              μ a * (NCPoly.derivWord r ws μ * (regs r i j).coeff d) := by
        intro r
        simp only [NCPoly.derivWord, NRing.right_distrib, CRing.mul_assoc]
        split
        · rfl
        · rw [NRing.zero_mul]
      rw [NRing.finSum_congr hterm, NRing.finSum_add]
      have h1 : NRing.finSum (fun r : Fin m =>
          if a = r then NCPoly.evalWordScalar ws μ * (regs r i j).coeff d else 0) =
          (regs a i j).coeff d * NCPoly.evalWordScalar ws μ := by
        rw [NRing.finSum_single a]
        · simp only [↓reduceIte, CRing.mul_comm]
        · intro r hr
          have hne : a ≠ r := Ne.symm hr
          simp [hne]
      rw [h1, NRing.finSum_mul_left]
    rw [hmul, ih, CRing.left_distrib, hsum, hmul_t]
    let t1 := ((Mat.truncPolyMat d.val (regs a) * Mat.truncPolyMat d.val (NCPoly.evalWord ws regs)) i j).coeff d
    let t2 := μ a * (NCPoly.evalWord ws tregs i j).coeff d
    let t3 := μ a * NRing.finSum (fun r => NCPoly.derivWord r ws μ * (regs r i j).coeff d)
    let t4 := (regs a i j).coeff d * NCPoly.evalWordScalar ws μ
    change (t1 + (t2 + t3)) + t4 = (t1 + t2) + (t4 + t3)
    calc
      (t1 + (t2 + t3)) + t4 = ((t1 + t2) + t3) + t4 := by rw [← CRing.add_assoc t1 t2 t3]
      _ = (t1 + t2) + (t3 + t4) := CRing.add_assoc (t1 + t2) t3 t4
      _ = (t1 + t2) + (t4 + t3) := by rw [CRing.add_comm t3 t4]

theorem evalPoly_circ_deg_linear {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    (p : NCPoly K m) (regs : Fin m → Mat (TruncPoly K (N + 1)) N) (μ : Fin m → K)
    (hg : ∀ r, IsCircGraded (regs r)) (hdiag : ∀ r, HasScalarConst (regs r) (μ r))
    (i j : Fin N) :
    (NCPoly.evalPoly p regs i j).coeff d =
      (NCPoly.evalPoly p (fun r => Mat.truncPolyMat d.val (regs r)) i j).coeff d +
        NRing.finSum (fun r : Fin m => NCPoly.derivPoly r p μ * (regs r i j).coeff d) := by
  induction p with
  | nil =>
    simp only [NCPoly.evalPoly, NCPoly.derivPoly, Mat.zero_apply, TruncPoly.zero_coeff, NRing.zero_mul]
    rw [NRing.finSum_zero, NRing.add_zero]
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    simp only [NCPoly.evalPoly, Mat.add_apply, TruncPoly.add_coeff, Mat.kalgTrunc_smul_coeff]
    rw [evalWord_circ_deg_linear hd w regs μ hg hdiag i j, ih, CRing.left_distrib]
    have hsum :
        NRing.finSum (fun r : Fin m => NCPoly.derivPoly r ((c, w) :: ps) μ * (regs r i j).coeff d) =
          c * NRing.finSum (fun r : Fin m => NCPoly.derivWord r w μ * (regs r i j).coeff d) +
            NRing.finSum (fun r : Fin m => NCPoly.derivPoly r ps μ * (regs r i j).coeff d) := by
      have hpt : ∀ r : Fin m,
          NCPoly.derivPoly r ((c, w) :: ps) μ * (regs r i j).coeff d =
            c * (NCPoly.derivWord r w μ * (regs r i j).coeff d) +
              NCPoly.derivPoly r ps μ * (regs r i j).coeff d := by
        intro r
        simp only [NCPoly.derivPoly, NRing.right_distrib, CRing.mul_assoc]
      rw [NRing.finSum_congr hpt, NRing.finSum_add, NRing.finSum_mul_left]
    rw [hsum]
    let s1 := c * (NCPoly.evalWord w (fun r => Mat.truncPolyMat d.val (regs r)) i j).coeff d
    let s2 := c * NRing.finSum (fun r => NCPoly.derivWord r w μ * (regs r i j).coeff d)
    let s3 := (NCPoly.evalPoly ps (fun r => Mat.truncPolyMat d.val (regs r)) i j).coeff d
    let s4 := NRing.finSum (fun r => NCPoly.derivPoly r ps μ * (regs r i j).coeff d)
    change (s1 + s2) + (s3 + s4) = (s1 + s3) + (s2 + s4)
    calc
      (s1 + s2) + (s3 + s4) = ((s1 + s2) + s3) + s4 := (CRing.add_assoc (s1 + s2) s3 s4).symm
      _ = (s1 + (s2 + s3)) + s4 := by rw [CRing.add_assoc s1 s2 s3]
      _ = (s1 + (s3 + s2)) + s4 := by rw [CRing.add_comm s2 s3]
      _ = ((s1 + s3) + s2) + s4 := by rw [← CRing.add_assoc s1 s3 s2]
      _ = (s1 + s3) + (s2 + s4) := CRing.add_assoc (s1 + s3) s2 s4

theorem execGenInstr_isCircGraded {m N : Nat} (ins : GenInstr K m)
    {regs : Fin m → Mat (TruncPoly K (N + 1)) N} (hg : ∀ r, IsCircGraded (regs r)) :
    ∀ r, IsCircGraded (execGenInstr ins (circShift K N) regs r) := by
  intro r
  cases ins with
  | shear i p _ =>
    simp only [execGenInstr]
    by_cases hri : r = i
    · subst hri; rw [upd_same]; exact isCircGraded_add (hg r) (evalPoly_isCircGraded p regs hg)
    · rw [upd_ne _ _ hri]; exact hg r
  | access i lam =>
    simp only [execGenInstr]
    by_cases hri : r = i
    · subst hri; rw [upd_same]; exact isCircGraded_add (hg r) (isCircGraded_smul lam (isCircGraded_circShift N))
    · rw [upd_ne _ _ hri]; exact hg r

theorem execGenProg_isCircGraded {m N : Nat} (prog : List (GenInstr K m))
    {regs : Fin m → Mat (TruncPoly K (N + 1)) N} (hg : ∀ r, IsCircGraded (regs r)) :
    ∀ r, IsCircGraded (execGenProg prog (circShift K N) regs r) := by
  induction prog generalizing regs with
  | nil => exact hg
  | cons ins rest ih => exact ih (execGenInstr_isCircGraded ins hg)

theorem execGenInstr_hasScalarConst {m N : Nat} (ins : GenInstr K m)
    {regs : Fin m → Mat (TruncPoly K (N + 1)) N} {μ : Fin m → K}
    (hg : ∀ r, IsCircGraded (regs r)) (hd : ∀ r, HasScalarConst (regs r) (μ r)) :
    ∀ r, HasScalarConst (execGenInstr ins (circShift K N) regs r) (Barrier.diagStep ins μ r) := by
  intro r
  cases ins with
  | shear i p _ =>
    simp only [execGenInstr, Barrier.diagStep]
    by_cases hri : r = i
    · subst hri; rw [upd_same, upd_same]
      exact hasScalarConst_add (hd r) (evalPoly_hasScalarConst p regs μ hg hd)
    · rw [upd_ne _ _ hri, upd_ne _ _ hri]; exact hd r
  | access i lam =>
    simp only [execGenInstr, Barrier.diagStep]
    by_cases hri : r = i
    · subst hri; rw [upd_same]
      have h0 : HasScalarConst (KAlg.act lam (circShift K N)) (lam * 0) :=
        hasScalarConst_smul lam (hasScalarConst_circShift N)
      rw [NRing.mul_zero] at h0
      have hadd := hasScalarConst_add (hd r) h0
      rw [NRing.add_zero] at hadd
      exact hadd
    · rw [upd_ne _ _ hri]; exact hd r

theorem execGenProg_hasScalarConst {m N : Nat} (prog : List (GenInstr K m))
    {regs : Fin m → Mat (TruncPoly K (N + 1)) N} {μ : Fin m → K}
    (hg : ∀ r, IsCircGraded (regs r)) (hd : ∀ r, HasScalarConst (regs r) (μ r)) :
    ∀ r, HasScalarConst (execGenProg prog (circShift K N) regs r) (Barrier.diagExec prog μ r) := by
  induction prog generalizing regs μ with
  | nil => exact hd
  | cons ins rest ih =>
    exact ih (execGenInstr_isCircGraded ins hg) (execGenInstr_hasScalarConst ins hg hd)

theorem execGenInstr_circ_agree_lt {m N : Nat} (d : Nat) (ins : GenInstr K m)
    {regs regs' : Fin m → Mat (TruncPoly K (N + 1)) N}
    (hag : ∀ r i j (e : Fin (N + 1)), e.val < d → (regs r i j).coeff e = (regs' r i j).coeff e) :
    ∀ r i j (e : Fin (N + 1)), e.val < d →
      (execGenInstr ins (circShift K N) regs r i j).coeff e =
        (execGenInstr ins (circShift K N) regs' r i j).coeff e := by
  intro r i j e he
  cases ins with
  | shear idx p _ =>
    simp only [execGenInstr]
    by_cases hri : r = idx
    · subst hri; simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]
      rw [hag r i j e he, evalPoly_circ_agree_lt d p regs regs' hag i j e he]
    · simp only [upd_ne _ _ hri]; exact hag r i j e he
  | access idx lam =>
    simp only [execGenInstr]
    by_cases hri : r = idx
    · subst hri; simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]; rw [hag r i j e he]
    · simp only [upd_ne _ _ hri]; exact hag r i j e he

theorem execGenProg_circ_agree_lt {m N : Nat} (d : Nat) (prog : List (GenInstr K m))
    {regs regs' : Fin m → Mat (TruncPoly K (N + 1)) N}
    (hag : ∀ r i j (e : Fin (N + 1)), e.val < d → (regs r i j).coeff e = (regs' r i j).coeff e) :
    ∀ r i j (e : Fin (N + 1)), e.val < d →
      (execGenProg prog (circShift K N) regs r i j).coeff e =
        (execGenProg prog (circShift K N) regs' r i j).coeff e := by
  induction prog generalizing regs regs' with
  | nil => exact hag
  | cons ins rest ih => exact ih (execGenInstr_circ_agree_lt d ins hag)

theorem execGenInstr_circ_shift {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    (ins : GenInstr K m) {regs regs' : Fin m → Mat (TruncPoly K (N + 1)) N} {μ : Fin m → K}
    (hg : ∀ r, IsCircGraded (regs r)) (hg' : ∀ r, IsCircGraded (regs' r))
    (hdiag : ∀ r, HasScalarConst (regs r) (μ r))
    (hag : ∀ r i j (e : Fin (N + 1)), e.val < d.val → (regs r i j).coeff e = (regs' r i j).coeff e)
    (a b : Fin N) {Δ : Fin m → K}
    (hΔ : ∀ r, (regs' r a b).coeff d = (regs r a b).coeff d + Δ r) :
    ∀ r, (execGenInstr ins (circShift K N) regs' r a b).coeff d =
      (execGenInstr ins (circShift K N) regs r a b).coeff d + Barrier.linInstr ins μ Δ r := by
  have hdiag' : ∀ r, HasScalarConst (regs' r) (μ r) := fun r x => by
    rw [← hag r x x ⟨0, Nat.zero_lt_succ N⟩ (by simp; omega)]; exact hdiag r x
  have htrunc_eq :
      (fun r => Mat.truncPolyMat d.val (regs' r)) = (fun r => Mat.truncPolyMat d.val (regs r)) := by
    funext r; apply Mat.ext; intro x y; apply TruncPoly.ext; intro e
    by_cases hlt : e.val < d.val
    · rw [Mat.truncPolyMat_lt d.val _ x y hlt, Mat.truncPolyMat_lt d.val _ x y hlt]
      exact (hag r x y e hlt).symm
    · rw [Mat.truncPolyMat_ge d.val _ x y (by omega), Mat.truncPolyMat_ge d.val _ x y (by omega)]
  intro r
  cases ins with
  | shear idx p _ =>
    simp only [execGenInstr, Barrier.linInstr, Barrier.transv]
    by_cases hri : r = idx
    · subst hri
      simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]
      rw [hΔ r, evalPoly_circ_deg_linear hd p regs' μ hg' hdiag' a b,
        evalPoly_circ_deg_linear hd p regs μ hg hdiag a b, htrunc_eq]
      have hsum :
          NRing.finSum (fun s => NCPoly.derivPoly s p μ * (regs' s a b).coeff d) =
            NRing.finSum (fun s => NCPoly.derivPoly s p μ * (regs s a b).coeff d) +
              NRing.finSum (fun s => NCPoly.derivPoly s p μ * Δ s) := by
        rw [← NRing.finSum_add]
        apply NRing.finSum_congr
        intro s
        rw [hΔ s, CRing.left_distrib]
      rw [hsum]
      let x1 := (regs r a b).coeff d; let x2 := Δ r
      let y1 := (NCPoly.evalPoly p (fun s => Mat.truncPolyMat d.val (regs s)) a b).coeff d
      let y2 := NRing.finSum (fun s => NCPoly.derivPoly s p μ * (regs s a b).coeff d)
      let y3 := NRing.finSum (fun s => NCPoly.derivPoly s p μ * Δ s)
      change (x1 + x2) + (y1 + (y2 + y3)) = (x1 + (y1 + y2)) + (x2 + y3)
      calc
        (x1 + x2) + (y1 + (y2 + y3))
            = (x1 + x2) + ((y1 + y2) + y3) := by rw [← CRing.add_assoc y1 y2 y3]
        _ = ((x1 + x2) + (y1 + y2)) + y3 := (CRing.add_assoc (x1 + x2) (y1 + y2) y3).symm
        _ = (x1 + (x2 + (y1 + y2))) + y3 := by rw [CRing.add_assoc x1 x2 (y1 + y2)]
        _ = (x1 + ((y1 + y2) + x2)) + y3 := by rw [CRing.add_comm x2 (y1 + y2)]
        _ = ((x1 + (y1 + y2)) + x2) + y3 := by rw [← CRing.add_assoc x1 (y1 + y2) x2]
        _ = (x1 + (y1 + y2)) + (x2 + y3) := CRing.add_assoc (x1 + (y1 + y2)) x2 y3
    · simp only [upd_ne _ _ hri]; exact hΔ r
  | access idx lam =>
    simp only [execGenInstr, Barrier.linInstr]
    by_cases hri : r = idx
    · subst hri; simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]
      rw [hΔ r, CRing.add_assoc, CRing.add_comm (Δ r), ← CRing.add_assoc]
    · simp only [upd_ne _ _ hri]; exact hΔ r

theorem execGenProg_circ_shift {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    (prog : List (GenInstr K m)) {regs regs' : Fin m → Mat (TruncPoly K (N + 1)) N} {μ : Fin m → K}
    (hg : ∀ r, IsCircGraded (regs r)) (hg' : ∀ r, IsCircGraded (regs' r))
    (hdiag : ∀ r, HasScalarConst (regs r) (μ r))
    (hag : ∀ r i j (e : Fin (N + 1)), e.val < d.val → (regs r i j).coeff e = (regs' r i j).coeff e)
    (a b : Fin N) {Δ : Fin m → K}
    (hΔ : ∀ r, (regs' r a b).coeff d = (regs r a b).coeff d + Δ r) :
    ∀ r, (execGenProg prog (circShift K N) regs' r a b).coeff d =
      (execGenProg prog (circShift K N) regs r a b).coeff d + Barrier.linExec prog μ Δ r := by
  induction prog generalizing regs regs' μ Δ with
  | nil => exact hΔ
  | cons ins rest ih =>
    exact ih
      (execGenInstr_isCircGraded ins hg)
      (execGenInstr_isCircGraded ins hg')
      (execGenInstr_hasScalarConst ins hg hdiag)
      (execGenInstr_circ_agree_lt d.val ins hag)
      (execGenInstr_circ_shift hd ins hg hg' hdiag hag a b hΔ)

-- =========================================================================
-- 5. Cyclic-Cut Inductive Construction (`exists_good_circ`)
-- =========================================================================

def GoodCircUpTo {m N : Nat} (prog : List (GenInstr K m)) (cutFn : Nat → Fin N)
    (d : Nat) (R0 : Fin m → Mat (TruncPoly K (N + 1)) N) : Prop :=
  (∀ r, IsCircGraded (R0 r)) ∧
  (∀ r, HasScalarConst (R0 r) 0) ∧
  (∀ p1 p2, p1 ++ p2 = prog →
    ∀ r, InCircCut (cutFn (genAccessCount p1))
      (Mat.truncPolyMat d (execGenProg p1 (circShift K N) R0 r)))

def pullZCirc {m N : Nat} (p : List (GenInstr K m))
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) N) (a b : Fin N) (d : Fin (N + 1)) : Fin m → K :=
  Barrier.linExecInv p (fun _ => 0) (fun r => (execGenProg p (circShift K N) R0 r a b).coeff d)

theorem pullZCirc_step_const {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    {prog p1 p2 : List (GenInstr K m)} {ins : GenInstr K m}
    (hsplit : p1 ++ (ins :: p2) = prog)
    {cutFn : Nat → Fin N} {R0 : Fin m → Mat (TruncPoly K (N + 1)) N}
    (hgood : GoodCircUpTo prog cutFn d.val R0)
    (a b : Fin N)
    (hcross : circDist N a.val (cutFn (genAccessCount p1)).val < d.val)
    (hacc : Barrier.accessOk d.val ins) :
    pullZCirc (p1 ++ [ins]) R0 a b d = pullZCirc p1 R0 a b d := by
  rcases hgood with ⟨hg0, hd0, hcut⟩
  let st := execGenProg p1 (circShift K N) R0
  let μ := Barrier.diagExec p1 (fun _ => 0)
  have hgst : ∀ r, IsCircGraded (st r) := execGenProg_isCircGraded p1 hg0
  have hdst : ∀ r, HasScalarConst (st r) (μ r) := execGenProg_hasScalarConst p1 hg0 hd0
  have hst_cut : ∀ r, InCircCut (cutFn (genAccessCount p1)) (Mat.truncPolyMat d.val (st r)) :=
    hcut p1 (ins :: p2) hsplit
  have hst_tr_g : ∀ r, IsCircGraded (Mat.truncPolyMat d.val (st r)) :=
    fun r => truncPolyMat_isCircGraded d.val (hgst r)
  have hstep :
      (fun r => (execGenInstr ins (circShift K N) st r a b).coeff d) =
        Barrier.linInstr ins μ (fun r => (st r a b).coeff d) := by
    funext r
    cases ins with
    | shear idx q _ =>
      simp only [execGenInstr, Barrier.linInstr, Barrier.transv]
      by_cases hri : r = idx
      · subst hri
        simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]
        rw [evalPoly_circ_deg_linear hd q st μ hgst hdst a b]
        have hq0 : (NCPoly.evalPoly q (fun s => Mat.truncPolyMat d.val (st s)) a b).coeff d = 0 :=
          evalPoly_inCircCut (cutFn (genAccessCount p1)) q _ hst_tr_g hst_cut a b d hcross
        rw [hq0, CRing.zero_add]
      · simp only [upd_ne _ _ hri]
    | access idx lam =>
      simp only [execGenInstr, Barrier.linInstr]
      have hd2 : 2 ≤ d.val := hacc
      by_cases hri : r = idx
      · subst hri
        simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff, Mat.kalgTrunc_smul_coeff, circShift]
        have hne : ¬ (b.val = (a.val + 1) % N ∧ d.val = 1) := by omega
        simp [hne, NRing.mul_zero, NRing.add_zero]
      · simp only [upd_ne _ _ hri]
  unfold pullZCirc
  rw [execGenProg_append, Barrier.linExecInv_append]
  have h1 : execGenProg [ins] (circShift K N) st = execGenInstr ins (circShift K N) st := rfl
  rw [h1, hstep]
  have h2 : Barrier.linExecInv [ins] μ (Barrier.linInstr ins μ (fun r => (st r a b).coeff d)) =
      (fun r => (st r a b).coeff d) := by
    simp only [Barrier.linExecInv, Barrier.linInstr_inv_left]
  rw [h2]

theorem pullZCirc_slice_const {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    {prog p1 mid p2 : List (GenInstr K m)}
    (hsplit : (p1 ++ mid) ++ p2 = prog)
    {cutFn : Nat → Fin N} {R0 : Fin m → Mat (TruncPoly K (N + 1)) N}
    (hgood : GoodCircUpTo prog cutFn d.val R0)
    (a b : Fin N)
    (hcross : ∀ q1 ins q2, q1 ++ (ins :: q2) = mid →
      circDist N a.val (cutFn (genAccessCount (p1 ++ q1))).val < d.val)
    (hacc : d.val = 1 → genAccessCount mid = 0) :
    pullZCirc (p1 ++ mid) R0 a b d = pullZCirc p1 R0 a b d := by
  induction mid generalizing p1 with
  | nil => simp
  | cons ins rest ih =>
    have hsplit1 : p1 ++ (ins :: (rest ++ p2)) = prog := by
      simpa [List.append_assoc] using hsplit
    have hcr0 := hcross [] ins rest rfl
    simp only [List.append_nil] at hcr0
    have hacc_ins : Barrier.accessOk d.val ins := by
      cases ins with
      | shear _ _ _ => trivial
      | access _ _ =>
        by_cases hd1 : d.val = 1
        · have hz := hacc hd1; simp [genAccessCount] at hz
        · change 2 ≤ d.val; omega
    have hstep := pullZCirc_step_const hd hsplit1 hgood a b hcr0 hacc_ins
    have hsplit2 : ((p1 ++ [ins]) ++ rest) ++ p2 = prog := by
      simpa [List.append_assoc] using hsplit
    have hcross2 : ∀ q1 ins' q2, q1 ++ (ins' :: q2) = rest →
        circDist N a.val (cutFn (genAccessCount ((p1 ++ [ins]) ++ q1))).val < d.val := by
      intro q1 ins' q2 hq
      have hq' : (ins :: q1) ++ (ins' :: q2) = ins :: rest := by simp [hq]
      simpa [List.append_assoc] using hcross (ins :: q1) ins' q2 hq'
    have hacc2 : d.val = 1 → genAccessCount rest = 0 := by
      intro hd1
      have hz := hacc hd1
      cases ins with
      | shear _ _ _ => simpa [genAccessCount] using hz
      | access _ _ => simp [genAccessCount] at hz
    have hrest := ih hsplit2 hcross2 hacc2
    simpa [List.append_assoc, hstep] using hrest

/-- Add a cyclically graded degree-`d` perturbation to `R0`. -/
def addCircDeg {m N : Nat} (d : Nat) (R0 : Fin m → Mat (TruncPoly K (N + 1)) N)
    (delta : Fin N → Fin m → K) : Fin m → Mat (TruncPoly K (N + 1)) N :=
  fun r i j => ⟨fun e =>
    if e.val = d ∧ j.val = (i.val + d) % N then (R0 r i j).coeff e + delta i r
    else (R0 r i j).coeff e⟩

theorem addCircDeg_isCircGraded {m N : Nat} (d : Nat)
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) N) (delta : Fin N → Fin m → K)
    (hg : ∀ r, IsCircGraded (R0 r)) :
    ∀ r, IsCircGraded (addCircDeg d R0 delta r) := by
  intro r i j e hne
  dsimp only [addCircDeg]
  have hfalse : ¬ (e.val = d ∧ j.val = (i.val + d) % N) := by
    rintro ⟨he, hj⟩; apply hne; rw [he]; exact hj
  simp [hfalse, hg r i j e hne]

theorem addCircDeg_hasScalarConst {m N : Nat} {d : Nat} (hd : 1 ≤ d)
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) N) (delta : Fin N → Fin m → K)
    (hdiag : ∀ r, HasScalarConst (R0 r) 0) :
    ∀ r, HasScalarConst (addCircDeg d R0 delta r) 0 := by
  intro r i
  dsimp only [addCircDeg]
  have hne : ¬ (0 = d ∧ i.val = (i.val + d) % N) := by omega
  simp only [hne, ↓reduceIte]
  exact hdiag r i

theorem addCircDeg_agree_lt {m N : Nat} (d : Nat)
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) N) (delta : Fin N → Fin m → K) :
    ∀ r i j (e : Fin (N + 1)), e.val < d →
      (R0 r i j).coeff e = (addCircDeg d R0 delta r i j).coeff e := by
  intro r i j e he
  dsimp only [addCircDeg]
  have hne : ¬ (e.val = d ∧ j.val = (i.val + d) % N) := by omega
  simp [hne]

theorem addCircDeg_at_d {m N : Nat} {d : Fin (N + 1)}
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) N) (delta : Fin N → Fin m → K)
    {a b : Fin N} (hab : b.val = (a.val + d.val) % N) :
    ∀ r, (addCircDeg d.val R0 delta r a b).coeff d = (R0 r a b).coeff d + delta a r := by
  intro r
  simp [addCircDeg, hab]

theorem goodCircUpTo_one_zero {m N : Nat} (prog : List (GenInstr K m)) (cutFn : Nat → Fin N) :
    GoodCircUpTo prog cutFn 1 (fun _ => (0 : Mat (TruncPoly K (N + 1)) N)) := by
  refine ⟨fun _ => isCircGraded_zero, fun _ => hasScalarConst_zero, ?_⟩
  intro p1 p2 _ r i j d hd
  exact Mat.truncPolyMat_ge 1 _ i j (by omega)

/-- Wrapped cyclic cut schedule `wrapCutCirc`: `k ↦ k` for `k < t`, wrapping to `0` at `k = t`. -/
def wrapCutCirc (t N : Nat) (ht : t ≤ N) (hN : 1 ≤ N) (k : Nat) : Fin N :=
  if h : k < t then ⟨k, by omega⟩ else ⟨0, by omega⟩

theorem step_circ {m N : Nat} (hN : 1 ≤ N) (prog : List (GenInstr K m))
    (ht : genAccessCount prog ≤ N)
    {d : Nat} (hd1 : 1 ≤ d) (hdN : d ≤ N)
    (hrestore : ∀ R0 : Fin m → Mat (TruncPoly K (N + 1)) N,
      (∀ r, IsCircGraded (R0 r)) → (∀ r, HasScalarConst (R0 r) 0) →
      ∀ r (a b : Fin N),
        (execGenProg prog (circShift K N) R0 r a b).coeff ⟨d, by omega⟩ =
          (R0 r a b).coeff ⟨d, by omega⟩)
    {R0 : Fin m → Mat (TruncPoly K (N + 1)) N}
    (hgood : GoodCircUpTo prog (wrapCutCirc (genAccessCount prog) N ht hN) d R0)
    (hzero_ge : ∀ r (a b : Fin N) (e : Fin (N + 1)), d ≤ e.val → (R0 r a b).coeff e = 0) :
    ∃ R1 : Fin m → Mat (TruncPoly K (N + 1)) N,
      GoodCircUpTo prog (wrapCutCirc (genAccessCount prog) N ht hN) (d + 1) R1 ∧
      (∀ r (a b : Fin N) (e : Fin (N + 1)), d + 1 ≤ e.val → (R1 r a b).coeff e = 0) := by
  let t := genAccessCount prog
  let cutFn := wrapCutCirc t N ht hN
  let dFin : Fin (N + 1) := ⟨d, by omega⟩
  rcases hgood with ⟨hg0, hd0, hcut0⟩
  have hgood_full : GoodCircUpTo prog cutFn d R0 := ⟨hg0, hd0, hcut0⟩
  have hzero_d : ∀ r (a b : Fin N), (R0 r a b).coeff dFin = 0 :=
    fun r a b => hzero_ge r a b dFin (Nat.le_refl d)
  let delta : Fin N → Fin m → K := fun a r =>
    if h1 : 1 ≤ a.val ∧ a.val + d ≤ N ∧ a.val < t then
      -(pullZCirc (Barrier.splitAtAccess a.val prog).1 R0 a
          ⟨(a.val + d) % N, Nat.mod_lt _ (by omega)⟩ dFin r)
    else 0
  let R1 := addCircDeg d R0 delta
  have hg1 : ∀ r, IsCircGraded (R1 r) := addCircDeg_isCircGraded d R0 delta hg0
  have hd1' : ∀ r, HasScalarConst (R1 r) 0 := addCircDeg_hasScalarConst hd1 R0 delta hd0
  have hag : ∀ r i j (e : Fin (N + 1)), e.val < d → (R0 r i j).coeff e = (R1 r i j).coeff e :=
    addCircDeg_agree_lt d R0 delta
  refine ⟨R1, ⟨hg1, hd1', ?_⟩, ?_⟩
  · intro p1 p2 hsplit r a b e hcross
    by_cases hge : d + 1 ≤ e.val
    · exact Mat.truncPolyMat_ge (d + 1) _ a b hge
    · rw [Mat.truncPolyMat_lt (d + 1) _ a b (by omega)]
      by_cases hlt : e.val < d
      · rw [← execGenProg_circ_agree_lt d p1 hag r a b e hlt]
        have hprev := hcut0 p1 p2 hsplit r a b e hcross
        rw [Mat.truncPolyMat_lt d _ a b hlt] at hprev
        exact hprev
      · have he_eq : e = dFin := Fin.ext (by dsimp [dFin]; omega)
        subst he_eq
        by_cases hgrad : b.val = (a.val + d) % N
        · have hk_le : genAccessCount p1 ≤ t := by
            have := genAccessCount_append p1 p2; rw [hsplit] at this; omega
          have hshift := execGenProg_circ_shift (d := dFin) hd1 p1 hg0 hg1 hd0 hag a b
            (addCircDeg_at_d (d := dFin) R0 delta hgrad) r
          rw [hshift]
          have hpull :
              (execGenProg p1 (circShift K N) R0 r a b).coeff dFin =
                Barrier.linExec p1 (fun _ => 0) (pullZCirc p1 R0 a b dFin) r := by
            have := congrFun (Barrier.linExec_inv_right p1 (fun _ => 0)
              (fun s => (execGenProg p1 (circShift K N) R0 s a b).coeff dFin)) r
            exact this.symm
          rw [hpull]
          rw [← congrFun (Barrier.linExec_add p1 (fun _ => 0) (pullZCirc p1 R0 a b dFin) (delta a)) r]
          suffices hz : (fun s => pullZCirc p1 R0 a b dFin s + delta a s) = (fun _ => 0) by
            rw [hz, Barrier.linExec_zero]
          -- Case split: Case 1 (a = 0 or a + d > N) vs Case 2 (1 ≤ a and a + d ≤ N)
          by_cases ha0 : a.val = 0
          · -- Subcase 1a: a = 0 -> delta a = 0
            have hdelta0 : delta a = (fun _ => 0) := by funext s; simp [delta, ha0]
            rw [hdelta0]
            funext s
            rw [NRing.add_zero]
            by_cases hk_lt : genAccessCount p1 < t
            · have hcut_val : (cutFn (genAccessCount p1)).val = genAccessCount p1 := by
                simp [cutFn, wrapCutCirc, hk_lt]
              have hdist_val : circDist N a.val (cutFn (genAccessCount p1)).val = genAccessCount p1 := by
                rw [ha0, hcut_val, circDist_eq_of_le (by omega) (Nat.zero_le _)]
                omega
              rw [hdist_val] at hcross
              have hconst := pullZCirc_slice_const (d := dFin) hd1
                (p1 := []) (mid := p1) (p2 := p2) (by simpa using hsplit) hgood_full a b
                (by
                  intro q1 ins q2 hq
                  have hq_le : genAccessCount q1 ≤ genAccessCount p1 := by
                    have h1 := genAccessCount_append q1 (ins :: q2); rw [hq] at h1; omega
                  have hq_lt : genAccessCount q1 < t := by omega
                  have hcw : (cutFn (genAccessCount ([] ++ q1))).val = genAccessCount q1 := by
                    simp [cutFn, wrapCutCirc, hq_lt]
                  rw [ha0, hcw, circDist_eq_of_le (by omega) (Nat.zero_le _)]
                  dsimp [dFin]; omega)
                (by intro hd1_eq; dsimp [dFin] at hcross hd1_eq; omega)
              simp only [List.nil_append] at hconst
              rw [hconst]
              change (R0 s a b).coeff dFin = 0
              exact hzero_d s a b
            · have hkt : genAccessCount p1 = t := by omega
              have hp2_acc : genAccessCount p2 = 0 := by
                have h1 := genAccessCount_append p1 p2; rw [hsplit] at h1; omega
              have hconst := pullZCirc_slice_const (d := dFin) hd1
                (p1 := p1) (mid := p2) (p2 := []) (by simpa using hsplit) hgood_full a b
                (by
                  intro q1 ins q2 hq
                  have hq1_acc : genAccessCount q1 = 0 := by
                    have h1 := genAccessCount_append q1 (ins :: q2); rw [hq] at h1; omega
                  have htot : genAccessCount (p1 ++ q1) = t := by
                    rw [genAccessCount_append, hkt, hq1_acc, Nat.add_zero]
                  have hcw : (cutFn (genAccessCount (p1 ++ q1))).val = 0 := by
                    simp [cutFn, wrapCutCirc, htot]
                  rw [ha0, hcw, circDist_eq_of_le (by omega) (Nat.le_refl 0)]
                  dsimp [dFin]; omega)
                (by intro _; exact hp2_acc)
              rw [hsplit] at hconst
              rw [← hconst]
              have hrest_eq :
                  (fun r' => (execGenProg prog (circShift K N) R0 r' a b).coeff dFin) = (fun _ => 0) := by
                funext r'
                rw [hrestore R0 hg0 hd0 r' a b, hzero_d r' a b]
              unfold pullZCirc
              rw [hrest_eq, Barrier.linExecInv_zero]
          · by_cases hwrap : N < a.val + d
            · -- Subcase 1b: 1 ≤ a and a + d > N (so d ≥ 2!) -> delta a = 0
              have hd2 : 2 ≤ d := by have := a.isLt; omega
              have hdelta0 : delta a = (fun _ => 0) := by
                funext s; dsimp only [delta]
                have hnot : ¬ (1 ≤ a.val ∧ a.val + d ≤ N ∧ a.val < t) := by omega
                simp [hnot]
              rw [hdelta0]
              funext s
              rw [NRing.add_zero]
              by_cases hleft : genAccessCount p1 < a.val ∧ genAccessCount p1 < t
              · -- pullZ is constant from [] to p1!
                have hcut_val : (cutFn (genAccessCount p1)).val = genAccessCount p1 := by
                  simp [cutFn, wrapCutCirc, hleft.2]
                rw [hcut_val, circDist_eq_of_gt a.isLt hleft.1] at hcross
                have hconst := pullZCirc_slice_const (d := dFin) hd1
                  (p1 := []) (mid := p1) (p2 := p2) (by simpa using hsplit) hgood_full a b
                  (by
                    intro q1 ins q2 hq
                    have hq_le : genAccessCount q1 ≤ genAccessCount p1 := by
                      have h1 := genAccessCount_append q1 (ins :: q2); rw [hq] at h1; omega
                    have hq_lt : genAccessCount q1 < t := by omega
                    have hcw : (cutFn (genAccessCount ([] ++ q1))).val = genAccessCount q1 := by
                      simp [cutFn, wrapCutCirc, hq_lt]
                    rw [hcw, circDist_eq_of_gt a.isLt (by omega)]
                    dsimp [dFin] at hcross ⊢; omega)
                  (by intro hd1_eq; dsimp [dFin] at hd1_eq; omega)
                simp only [List.nil_append] at hconst
                rw [hconst]
                change (R0 s a b).coeff dFin = 0
                exact hzero_d s a b
              · -- Either a.val ≤ genAccessCount p1 < t, or genAccessCount p1 = t:
                -- pullZ is constant from p1 ALL THE WAY to prog!
                have hconst := pullZCirc_slice_const (d := dFin) hd1
                  (p1 := p1) (mid := p2) (p2 := []) (by simpa using hsplit) hgood_full a b
                  (by
                    intro q1 ins q2 hq
                    have htot_le : genAccessCount (p1 ++ q1) ≤ t := by
                      have h1 := genAccessCount_append (p1 ++ q1) (ins :: q2)
                      have h2 : (p1 ++ q1) ++ (ins :: q2) = prog := by
                        rw [List.append_assoc, hq, hsplit]
                      rw [h2] at h1; omega
                    have htot_ge : genAccessCount p1 ≤ genAccessCount (p1 ++ q1) := by
                      rw [genAccessCount_append]; omega
                    by_cases hq_lt : genAccessCount (p1 ++ q1) < t
                    · have hcw : (cutFn (genAccessCount (p1 ++ q1))).val = genAccessCount (p1 ++ q1) := by
                        simp [cutFn, wrapCutCirc, hq_lt]
                      have hge_a : a.val ≤ genAccessCount (p1 ++ q1) := by omega
                      rw [hcw, circDist_eq_of_le (by omega) hge_a]
                      dsimp [dFin]; omega
                    · have hcw : (cutFn (genAccessCount (p1 ++ q1))).val = 0 := by
                        simp [cutFn, wrapCutCirc, hq_lt]
                      rw [hcw, circDist_eq_of_gt a.isLt (by omega)]
                      dsimp [dFin]; omega)
                  (by intro hd1_eq; dsimp [dFin] at hd1_eq; omega)
                rw [hsplit] at hconst
                rw [← hconst]
                have hrest_eq :
                    (fun r' => (execGenProg prog (circShift K N) R0 r' a b).coeff dFin) = (fun _ => 0) := by
                  funext r'
                  rw [hrestore R0 hg0 hd0 r' a b, hzero_d r' a b]
                unfold pullZCirc
                rw [hrest_eq, Barrier.linExecInv_zero]
            · -- Case 2: 1 ≤ a.val ∧ a.val + d ≤ N!
              have ha1 : 1 ≤ a.val := by omega
              have had_le : a.val + d ≤ N := by omega
              have hk_lt : genAccessCount p1 < t := by
                by_cases hlt_t : genAccessCount p1 < t
                · exact hlt_t
                · have hcw : (cutFn (genAccessCount p1)).val = 0 := by
                    simp [cutFn, wrapCutCirc, hlt_t]
                  rw [hcw, circDist_eq_of_gt a.isLt (by omega)] at hcross
                  dsimp [dFin] at hcross; omega
              have hcut_val : (cutFn (genAccessCount p1)).val = genAccessCount p1 := by
                simp [cutFn, wrapCutCirc, hk_lt]
              rw [hcut_val] at hcross
              have ha_le_k : a.val ≤ genAccessCount p1 := by
                by_cases hle : a.val ≤ genAccessCount p1
                · exact hle
                · rw [circDist_eq_of_gt a.isLt (by omega)] at hcross
                  dsimp [dFin] at hcross; omega
              rw [circDist_eq_of_le (by omega) ha_le_k] at hcross
              have ha_lt_t : a.val < t := by omega
              rcases Barrier.splitAtAccess_prefix_of_ge a.val hsplit ha_le_k with ⟨mid, hmid⟩
              have hstart_acc : genAccessCount (Barrier.splitAtAccess a.val prog).1 = a.val :=
                Barrier.splitAtAccess_count a.val prog (by omega)
              have hconst := pullZCirc_slice_const (d := dFin) hd1
                (p1 := (Barrier.splitAtAccess a.val prog).1) (mid := mid) (p2 := p2)
                (by rw [hmid, hsplit]) hgood_full a b
                (by
                  intro q1 ins q2 hq
                  have hq1_le : genAccessCount q1 ≤ genAccessCount mid := by
                    have h1 := genAccessCount_append q1 (ins :: q2); rw [hq] at h1; omega
                  have hmid_acc : a.val + genAccessCount mid = genAccessCount p1 := by
                    have h1 := genAccessCount_append (Barrier.splitAtAccess a.val prog).1 mid
                    rw [hmid, hstart_acc] at h1; omega
                  have htot : genAccessCount ((Barrier.splitAtAccess a.val prog).1 ++ q1) =
                      a.val + genAccessCount q1 := by
                    rw [genAccessCount_append, hstart_acc]
                  have hlt_t : a.val + genAccessCount q1 < t := by omega
                  have hcw : (cutFn (genAccessCount ((Barrier.splitAtAccess a.val prog).1 ++ q1))).val =
                      a.val + genAccessCount q1 := by
                    simp [cutFn, wrapCutCirc, htot, hlt_t]
                  rw [hcw, circDist_eq_of_le (by omega) (by omega)]
                  dsimp [dFin] at hcross ⊢; omega)
                (by
                  intro hd1_eq
                  have h1 := genAccessCount_append (Barrier.splitAtAccess a.val prog).1 mid
                  rw [hmid, hstart_acc] at h1
                  dsimp [dFin] at hcross hd1_eq; omega)
              rw [hmid] at hconst
              have hb_eq : (⟨(a.val + d) % N, Nat.mod_lt _ (by omega)⟩ : Fin N) = b :=
                Fin.ext hgrad.symm
              funext s
              have hdel : delta a s =
                  -(pullZCirc (Barrier.splitAtAccess a.val prog).1 R0 a b dFin s) := by
                dsimp only [delta]
                have hcond : 1 ≤ a.val ∧ a.val + d ≤ N ∧ a.val < t := ⟨ha1, had_le, ha_lt_t⟩
                simp only [hcond, and_self, ↓reduceDIte, hb_eq]
              rw [hdel, hconst, CRing.add_neg]
        · exact execGenProg_isCircGraded p1 hg1 r a b dFin hgrad
  · intro r a b e hge
    dsimp only [R1, addCircDeg]
    have hne : ¬ (e.val = d ∧ b.val = (a.val + d) % N) := by omega
    simp only [hne, ↓reduceIte]
    exact hzero_ge r a b e (by omega)

theorem exists_good_circ {m N : Nat} (hN : 1 ≤ N) (prog : List (GenInstr K m))
    (ht : genAccessCount prog ≤ N) (dMax : Nat) (hd1 : 1 ≤ dMax) (hdMax : dMax ≤ N + 1)
    (hrestore : ∀ d, 1 ≤ d → d < dMax →
      ∀ R0 : Fin m → Mat (TruncPoly K (N + 1)) N,
        (∀ r, IsCircGraded (R0 r)) → (∀ r, HasScalarConst (R0 r) 0) →
        ∀ r (a b : Fin N) (hdlt : d < N + 1),
          (execGenProg prog (circShift K N) R0 r a b).coeff ⟨d, hdlt⟩ =
            (R0 r a b).coeff ⟨d, hdlt⟩) :
    ∃ R0 : Fin m → Mat (TruncPoly K (N + 1)) N,
      GoodCircUpTo prog (wrapCutCirc (genAccessCount prog) N ht hN) dMax R0 ∧
      (∀ r (a b : Fin N) (e : Fin (N + 1)), dMax ≤ e.val → (R0 r a b).coeff e = 0) := by
  induction dMax with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      refine ⟨fun _ => 0, goodCircUpTo_one_zero prog _, ?_⟩
      intro _ _ _ _ _; rfl
    | succ k' =>
      have hk1 : 1 ≤ k' + 1 := by omega
      rcases ih hk1 (by omega) (fun d hd1' hdlt => hrestore d hd1' (by omega)) with ⟨R0, hgood, hzero⟩
      exact step_circ hN prog ht hk1 (by omega)
        (fun R0 hg hd r a b => hrestore (k' + 1) hk1 (by omega) R0 hg hd r a b (by omega))
        hgood hzero

end CircMat

-- =========================================================================
-- 6. Multi-Trace Passive Programs & THEOREM B
-- =========================================================================

/-- A polynomial in traces of NC register polynomials:
    `∑ (c, [p_1, ..., p_r]) ↦ c • tr(p_1(R)) * ... * tr(p_r(R))`. -/
abbrev TracePoly (K : Type u) (m : Nat) := List (K × List (NCPoly K m))

/-- Passive register instruction whose scalar output `O_scalar` accumulates arbitrary
    polynomials in traces `P(tr(W_1(R)), ..., tr(W_k(R)))`. -/
inductive TracePassInstr (K : Type u) (m : Nat) where
  | shear (i : Fin m) (p : NCPoly K m) (hNoVar : NCPoly.NoVar i p)
  | accessWork (i : Fin m) (lam : K)
  | accessOut (lam : K)
  | outputTrace (tp : TracePoly K m)

section TraceSemantics

variable {K : Type u} [CRing K]

def tracePassAccessCount {m : Nat} : List (TracePassInstr K m) → Nat
  | [] => 0
  | TracePassInstr.shear _ _ _ :: rest => tracePassAccessCount rest
  | TracePassInstr.accessWork _ _ :: rest => 1 + tracePassAccessCount rest
  | TracePassInstr.accessOut _ :: rest => 1 + tracePassAccessCount rest
  | TracePassInstr.outputTrace _ :: rest => tracePassAccessCount rest

def tracePassWorkProg {m : Nat} : List (TracePassInstr K m) → List (GenInstr K m)
  | [] => []
  | TracePassInstr.shear i p h :: rest => GenInstr.shear i p h :: tracePassWorkProg rest
  | TracePassInstr.accessWork i lam :: rest => GenInstr.access i lam :: tracePassWorkProg rest
  | TracePassInstr.accessOut _ :: rest => tracePassWorkProg rest
  | TracePassInstr.outputTrace _ :: rest => tracePassWorkProg rest

omit [CRing K] in
theorem tracePassWorkProg_accessCount_le {m : Nat} (prog : List (TracePassInstr K m)) :
    genAccessCount (tracePassWorkProg prog) ≤ tracePassAccessCount prog := by
  induction prog with
  | nil => exact Nat.le_refl 0
  | cons ins rest ih =>
    cases ins <;> simp [tracePassWorkProg, genAccessCount, tracePassAccessCount] <;> omega

def evalTraceProd {S A : Type v} [CRing S] [KAlg K S] [KAlg K A] {m : Nat}
    (tr : A → S) (ps : List (NCPoly K m)) (regs : Fin m → A) : S :=
  match ps with
  | [] => 1
  | p :: rest => tr (NCPoly.evalPoly p regs) * evalTraceProd tr rest regs

def evalTracePoly {S A : Type v} [CRing S] [KAlg K S] [KAlg K A] {m : Nat}
    (tr : A → S) (tp : TracePoly K m) (regs : Fin m → A) : S :=
  match tp with
  | [] => 0
  | (c, ps) :: rest => KAlg.act c (evalTraceProd tr ps regs) + evalTracePoly tr rest regs

def execTracePassInstr {S A : Type v} [CRing S] [KAlg K S] [KAlg K A] {m : Nat}
    (tr : A → S) (ins : TracePassInstr K m) (X : A) (st : (Fin m → A) × S) : (Fin m → A) × S :=
  match ins with
  | TracePassInstr.shear i p _ => (upd st.1 i (st.1 i + NCPoly.evalPoly p st.1), st.2)
  | TracePassInstr.accessWork i lam => (upd st.1 i (st.1 i + KAlg.act lam X), st.2)
  | TracePassInstr.accessOut lam => (st.1, st.2 + KAlg.act lam (tr X))
  | TracePassInstr.outputTrace tp => (st.1, st.2 + evalTracePoly tr tp st.1)

def execTracePassProg {S A : Type v} [CRing S] [KAlg K S] [KAlg K A] {m : Nat}
    (tr : A → S) (prog : List (TracePassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : S) :
    (Fin m → A) × S :=
  match prog with
  | [] => (R0, O0)
  | ins :: rest =>
    let st' := execTracePassInstr tr ins X (R0, O0)
    execTracePassProg tr rest X st'.1 st'.2

theorem execTracePassProg_work {S A : Type v} [CRing S] [KAlg K S] [KAlg K A] {m : Nat}
    (tr : A → S) (prog : List (TracePassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : S) :
    (execTracePassProg tr prog X R0 O0).1 = execGenProg (tracePassWorkProg prog) X R0 := by
  induction prog generalizing R0 O0 with
  | nil => rfl
  | cons ins rest ih =>
    cases ins <;>
      simp [execTracePassProg, execTracePassInstr, tracePassWorkProg, execGenProg, execGenInstr, ih]

/-- Evaluate `∑_k c_k • tr(X^k)` starting at exponent `k0`. -/
def evalTraceFrom {S A : Type v} [CRing S] [KAlg K S] [KAlg K A]
    (tr : A → S) (k0 : Nat) (f : List K) (X : A) : S :=
  match f with
  | [] => 0
  | c :: cs => KAlg.act c (tr (NRing.npow X k0)) + evalTraceFrom tr (k0 + 1) cs X

theorem evalTraceFrom_circShift_coeff_N {N : Nat} (hN : 1 ≤ N)
    (k0 : Nat) (f : List K) :
    (evalTraceFrom Mat.trace k0 f (circShift K N)).coeff ⟨N, Nat.lt_succ_self N⟩ =
      if k0 ≤ N then KAlg.coeff f (N - k0) * FiniteDiff.natCastK N else 0 := by
  induction f generalizing k0 with
  | nil => simp [evalTraceFrom, KAlg.coeff]
  | cons c cs ih =>
    simp only [evalTraceFrom, TruncPoly.add_coeff, TruncPoly.kalg_smul_coeff,
      trace_circShift_npow_coeff_N hN k0, ih]
    by_cases hlt : k0 < N
    · have hne : k0 ≠ N := by omega
      have hle1 : k0 ≤ N := by omega
      have hle2 : k0 + 1 ≤ N := by omega
      have hsub : N - k0 = (N - (k0 + 1)) + 1 := by omega
      simp only [hne, hle1, hle2, ↓reduceIte, NRing.mul_zero, CRing.zero_add, hsub, KAlg.coeff]
    · by_cases heq : k0 = N
      · subst heq
        have hnot : ¬ (k0 + 1 ≤ k0) := by omega
        simp only [↓reduceIte, Nat.le_refl, hnot, NRing.add_zero, Nat.sub_self, KAlg.coeff]
      · have hnot1 : ¬ (k0 ≤ N) := by omega
        have hnot2 : ¬ (k0 + 1 ≤ N) := by omega
        simp [heq, hnot1, hnot2, NRing.mul_zero, NRing.add_zero]

theorem evalTraceProd_isConstPoly {m N : Nat} (hN : 1 ≤ N) (c : Fin N)
    (ps : List (NCPoly K m)) (regs : Fin m → Mat (TruncPoly K (N + 1)) N)
    (hg : ∀ r, IsCircGraded (regs r)) (hc : ∀ r, InCircCut c (regs r)) :
    TruncPoly.IsConstPoly (evalTraceProd Mat.trace ps regs) := by
  induction ps with
  | nil => exact TruncPoly.isConstPoly_one
  | cons p rest ih =>
    exact TruncPoly.isConstPoly_mul
      (trace_isConstPoly_of_circCut hN (evalPoly_isCircGraded p regs hg)
        (evalPoly_inCircCut c p regs hg hc))
      ih

theorem evalTracePoly_isConstPoly {m N : Nat} (hN : 1 ≤ N) (c : Fin N)
    (tp : TracePoly K m) (regs : Fin m → Mat (TruncPoly K (N + 1)) N)
    (hg : ∀ r, IsCircGraded (regs r)) (hc : ∀ r, InCircCut c (regs r)) :
    TruncPoly.IsConstPoly (evalTracePoly Mat.trace tp regs) := by
  induction tp with
  | nil => exact TruncPoly.isConstPoly_zero
  | cons term rest ih =>
    rcases term with ⟨k, ps⟩
    exact TruncPoly.isConstPoly_add
      (TruncPoly.isConstPoly_smul k (evalTraceProd_isConstPoly hN c ps regs hg hc))
      ih

theorem execTracePassProg_degN_preserved {m N : Nat} (hN2 : 2 ≤ N)
    (prog : List (TracePassInstr K m)) (cutFn : Nat → Fin N) (k0 : Nat)
    (Rcur : Fin m → Mat (TruncPoly K (N + 1)) N) (Ocur : TruncPoly K (N + 1))
    (hg : ∀ r, IsCircGraded (Rcur r))
    (hstep_cut : ∀ p1 p2, p1 ++ p2 = tracePassWorkProg prog →
      ∀ r, InCircCut (cutFn (k0 + genAccessCount p1))
        (execGenProg p1 (circShift K N) Rcur r)) :
    ((execTracePassProg Mat.trace prog (circShift K N) Rcur Ocur).2).coeff
        ⟨N, Nat.lt_succ_self N⟩ =
      Ocur.coeff ⟨N, Nat.lt_succ_self N⟩ := by
  induction prog generalizing k0 Rcur Ocur with
  | nil => rfl
  | cons ins rest ih =>
    cases ins with
    | shear i p h =>
      simp only [execTracePassProg, execTracePassInstr]
      apply ih k0
      · exact execGenInstr_isCircGraded (GenInstr.shear i p h) hg
      · intro p1 p2 hsp r
        have hsp' : (GenInstr.shear i p h :: p1) ++ p2 =
            tracePassWorkProg (TracePassInstr.shear i p h :: rest) := by
          simp [tracePassWorkProg, hsp]
        simpa [genAccessCount, execGenProg, execGenInstr] using
          hstep_cut (GenInstr.shear i p h :: p1) p2 hsp' r
    | accessWork i lam =>
      simp only [execTracePassProg, execTracePassInstr]
      apply ih (k0 + 1)
      · exact execGenInstr_isCircGraded (GenInstr.access i lam) hg
      · intro p1 p2 hsp r
        have hsp' : (GenInstr.access i lam :: p1) ++ p2 =
            tracePassWorkProg (TracePassInstr.accessWork i lam :: rest) := by
          simp [tracePassWorkProg, hsp]
        have hgot := hstep_cut (GenInstr.access i lam :: p1) p2 hsp' r
        have hacc_eq : k0 + genAccessCount (GenInstr.access i lam :: p1) =
            (k0 + 1) + genAccessCount p1 := by
          simp [genAccessCount]; omega
        rw [hacc_eq] at hgot
        exact hgot
    | accessOut lam =>
      simp only [execTracePassProg, execTracePassInstr]
      rw [ih k0 Rcur (Ocur + KAlg.act lam (Mat.trace (circShift K N))) hg hstep_cut]
      have hz : KAlg.act lam (0 : TruncPoly K (N + 1)) = 0 := KAlg.smul_zero lam
      rw [trace_circShift_zero hN2, hz, NRing.add_zero]
    | outputTrace tp =>
      simp only [execTracePassProg, execTracePassInstr]
      rw [ih k0 Rcur (Ocur + evalTracePoly Mat.trace tp Rcur) hg hstep_cut]
      simp only [TruncPoly.add_coeff]
      have hcur_cut : ∀ r, InCircCut (cutFn k0) (Rcur r) := by
        intro r
        have h0 := hstep_cut [] (tracePassWorkProg rest) rfl r
        simpa [genAccessCount, execGenProg] using h0
      have hconst := evalTracePoly_isConstPoly (by omega) (cutFn k0) tp Rcur hg hcur_cut
      rw [hconst ⟨N, Nat.lt_succ_self N⟩ (by simp; omega), NRing.add_zero]

/-- **THEOREM B (Unconditional Cyclic-Cut Multi-Trace Barrier on `Mat (TruncPoly K (N + 1)) N`).**
    Over ANY commutative unital ring `K`, ANY clean passive multi-trace register program
    with `t := tracePassAccessCount prog` accesses computing `O_scalar ← O_scalar + ∑_k c_k tr(X^k)`
    on `Mat (TruncPoly K (N + 1)) N` satisfies `FiniteDiff.natCastK N * KAlg.coeff f N = 0`
    for EVERY `N ≥ 2` with `t ≤ N`! -/
theorem trace_passive_barrier {m N : Nat} (prog : List (TracePassInstr K m)) (f : List K)
    (hN2 : 2 ≤ N) (hNt : tracePassAccessCount prog ≤ N)
    (hclean : ∀ (R0 : Fin m → Mat (TruncPoly K (N + 1)) N) (O0 : TruncPoly K (N + 1)),
      (execTracePassProg Mat.trace prog (circShift K N) R0 O0).1 = R0 ∧
      (execTracePassProg Mat.trace prog (circShift K N) R0 O0).2 =
        O0 + evalTraceFrom Mat.trace 0 f (circShift K N)) :
    FiniteDiff.natCastK N * KAlg.coeff f N = 0 := by
  let wprog := tracePassWorkProg prog
  have htw : genAccessCount wprog ≤ N :=
    Nat.le_trans (tracePassWorkProg_accessCount_le prog) hNt
  have hN1 : 1 ≤ N := by omega
  have hrest_work : ∀ d, 1 ≤ d → d < N + 1 →
      ∀ R0 : Fin m → Mat (TruncPoly K (N + 1)) N,
        (∀ r, IsCircGraded (R0 r)) → (∀ r, HasScalarConst (R0 r) 0) →
        ∀ r (a b : Fin N) (hdlt : d < N + 1),
          (execGenProg wprog (circShift K N) R0 r a b).coeff ⟨d, hdlt⟩ =
            (R0 r a b).coeff ⟨d, hdlt⟩ := by
    intro _ _ _ R0 _ _ r a b hdlt
    have h1 := (hclean R0 0).1
    rw [execTracePassProg_work] at h1
    have hent := congrFun (congrFun (congrFun h1 r) a) b
    exact congrArg (fun p => p.coeff ⟨_, hdlt⟩) hent
  rcases exists_good_circ hN1 wprog htw (N + 1) (by omega) (Nat.le_refl _) hrest_work with
    ⟨R0, hgood, _⟩
  rcases hgood with ⟨hg0, _, hcut⟩
  have hstep_cut : ∀ p1 p2, p1 ++ p2 = wprog →
      ∀ r, InCircCut (wrapCutCirc (genAccessCount wprog) N htw hN1 (0 + genAccessCount p1))
        (execGenProg p1 (circShift K N) R0 r) := by
    intro p1 p2 hsp r a b d hcross
    simp only [Nat.zero_add] at hcross
    have h0 := hcut p1 p2 hsp r a b d hcross
    rw [Mat.truncPolyMat_lt (N + 1) _ a b d.isLt] at h0
    exact h0
  have hpres := execTracePassProg_degN_preserved hN2 prog
    (wrapCutCirc (genAccessCount wprog) N htw hN1) 0 R0 0 hg0 hstep_cut
  have hout := (hclean R0 0).2
  have hout_N := congrArg (fun p => p.coeff ⟨N, Nat.lt_succ_self N⟩) hout
  rw [hpres] at hout_N
  simp only [TruncPoly.zero_coeff, CRing.zero_add,
    evalTraceFrom_circShift_coeff_N hN1 0 f, Nat.zero_le, ↓reduceIte, Nat.sub_zero] at hout_N
  rw [CRing.mul_comm]
  exact hout_N.symm

/-- Universal Corollary of Theorem B: holds for any multi-trace passive program valid across all
    matrix algebras `Mat S N` over commutative `K`-algebras `S` with standard `Mat.trace`. -/
theorem trace_passive_barrier_universal {m N : Nat} (prog : List (TracePassInstr K m)) (f : List K)
    (hN2 : 2 ≤ N) (hNt : tracePassAccessCount prog ≤ N)
    (hclean : ∀ (S : Type u) [CRing S] [KAlg K S] [KAlg K (Mat S N)]
      (X : Mat S N) (R0 : Fin m → Mat S N) (O0 : S),
      (execTracePassProg Mat.trace prog X R0 O0).1 = R0 ∧
      (execTracePassProg Mat.trace prog X R0 O0).2 = O0 + evalTraceFrom Mat.trace 0 f X) :
    FiniteDiff.natCastK N * KAlg.coeff f N = 0 :=
  trace_passive_barrier prog f hN2 hNt
    (fun R0 O0 => hclean (TruncPoly K (N + 1)) (circShift K N) R0 O0)

end TraceSemantics

-- =========================================================================
-- 7. Non-Vacuity & Sharpness Witnesses for Theorem B
-- =========================================================================

section NonVacuityB

/-- Non-vacuity 1: `tr((ε • P_4)^4)` has nonzero `ε^4` coefficient `4 ≠ 0` over `Int`! -/
theorem nonvac_circShift_trace_nonzero :
    (Mat.trace (NRing.npow (circShift Int 4) 4)).coeff ⟨4, by omega⟩ = (4 : Int) := by
  rw [trace_circShift_npow_coeff_N (by omega) 4]
  rfl

/-- Lift any `PassInstr K m` to a `TracePassInstr K m` by taking `tr` of every passive output. -/
def passToTraceInstr {K : Type u} [CRing K] {m : Nat} : PassInstr K m → TracePassInstr K m
  | PassInstr.shear i p h => TracePassInstr.shear i p h
  | PassInstr.accessWork i lam => TracePassInstr.accessWork i lam
  | PassInstr.accessOut lam => TracePassInstr.accessOut lam
  | PassInstr.output f => TracePassInstr.outputTrace [(1, [f])]

def passToTraceProg {K : Type u} [CRing K] {m : Nat} : List (PassInstr K m) → List (TracePassInstr K m)
  | [] => []
  | ins :: rest => passToTraceInstr ins :: passToTraceProg rest

theorem passToTraceProg_accessCount {K : Type u} [CRing K] {m : Nat}
    (prog : List (PassInstr K m)) :
    tracePassAccessCount (passToTraceProg prog) = passAccessCount prog := by
  induction prog with
  | nil => rfl
  | cons ins rest ih =>
    cases ins <;> simp [passToTraceProg, passToTraceInstr, tracePassAccessCount, passAccessCount, ih]

theorem exec_passToTraceProg {K : Type u} {S A : Type v} [CRing K] [CRing S]
    [KAlg K S] [KAlg K A] {m : Nat}
    (tr : A → S)
    (htr_add : ∀ x y, tr (x + y) = tr x + tr y)
    (htr_smul : ∀ (c : K) (x : A), tr (KAlg.act c x) = KAlg.act c (tr x))
    (prog : List (PassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : A) :
    let stP := execPassProg prog X R0 O0
    let stT := execTracePassProg tr (passToTraceProg prog) X R0 (tr O0)
    stT.1 = stP.1 ∧ stT.2 = tr stP.2 := by
  induction prog generalizing R0 O0 with
  | nil => exact ⟨rfl, rfl⟩
  | cons ins rest ih =>
    cases ins with
    | shear i p h =>
      simp only [passToTraceProg, passToTraceInstr, execPassProg, execPassInstr,
        execTracePassProg, execTracePassInstr]
      exact ih _ O0
    | accessWork i lam =>
      simp only [passToTraceProg, passToTraceInstr, execPassProg, execPassInstr,
        execTracePassProg, execTracePassInstr]
      exact ih _ O0
    | accessOut lam =>
      simp only [passToTraceProg, passToTraceInstr, execPassProg, execPassInstr,
        execTracePassProg, execTracePassInstr]
      have hO : tr O0 + KAlg.act lam (tr X) = tr (O0 + KAlg.act lam X) := by
        rw [htr_add, htr_smul]
      rw [hO]
      exact ih R0 _
    | output f =>
      simp only [passToTraceProg, passToTraceInstr, execPassProg, execPassInstr,
        execTracePassProg, execTracePassInstr, evalTracePoly, evalTraceProd,
        NRing.mul_one, NRing.add_zero]
      have h1 : KAlg.act (1 : K) (tr (NCPoly.evalPoly f R0)) = tr (NCPoly.evalPoly f R0) :=
        KAlg.one_smul _
      rw [h1]
      have hO : tr O0 + tr (NCPoly.evalPoly f R0) = tr (O0 + NCPoly.evalPoly f R0) :=
        (htr_add _ _).symm
      rw [hO]
      exact ih R0 _

/-- Sharp matching upper bound: `traceFdProg K k` uses `k + 1` accesses and cleanly computes
    `O_scalar ← O_scalar + (k! : K) • tr(X^k)` over ANY `Mat K m`! -/
def traceFdProg (K : Type u) [CRing K] (k : Nat) : List (TracePassInstr K 1) :=
  passToTraceProg (FiniteDiff.fdProg K k)

theorem traceFdProg_accessCount (K : Type u) [CRing K] (k : Nat) :
    tracePassAccessCount (traceFdProg K k) = k + 1 := by
  unfold traceFdProg
  rw [passToTraceProg_accessCount, FiniteDiff.fdProg_accessCount]

theorem traceFdProg_correct_mat {K : Type u} [CRing K] (k m : Nat)
    (X : Mat K m) (R0 : Fin 1 → Mat K m) :
    (execTracePassProg Mat.trace (traceFdProg K k) X R0 0).1 = R0 ∧
    (execTracePassProg Mat.trace (traceFdProg K k) X R0 0).2 =
      KAlg.act (FiniteDiff.natCastK (K := K) (FiniteDiff.fact k))
        (Mat.trace (NRing.npow X k)) := by
  have htr0 : Mat.trace (0 : Mat K m) = 0 := Mat.trace_zero
  have htr_smul : ∀ (c : K) (A : Mat K m), Mat.trace (KAlg.act c A) = KAlg.act c (Mat.trace A) :=
    fun c A => Mat.trace_smul c A
  have h := exec_passToTraceProg (K := K) Mat.trace Mat.trace_add htr_smul
    (FiniteDiff.fdProg K k) X R0 0
  dsimp only at h
  rw [htr0] at h
  have hfd := FiniteDiff.fdProg_correct (K := K) (A := Mat K m) k X R0 0
  rw [hfd.1, hfd.2, NRing.zero_add, htr_smul] at h
  exact h

/-- Concrete non-vacuity over `Int`: NO clean multi-trace passive program with `≤ 4` accesses
    can compute `tr(X^4)` (proves `False`, certifying zero vacuous hypotheses!). -/
theorem nonvac_trace_t4_no_trX4 {m : Nat} (prog : List (TracePassInstr Int m))
    (ht : tracePassAccessCount prog ≤ 4)
    (hclean : ∀ (R0 : Fin m → Mat (TruncPoly Int 5) 4) (O0 : TruncPoly Int 5),
      (execTracePassProg Mat.trace prog (circShift Int 4) R0 O0).1 = R0 ∧
      (execTracePassProg Mat.trace prog (circShift Int 4) R0 O0).2 =
        O0 + evalTraceFrom Mat.trace 0 ([0, 0, 0, 0, 1] : List Int) (circShift Int 4)) :
    False := by
  have h0 : FiniteDiff.natCastK (K := Int) 4 * KAlg.coeff ([0, 0, 0, 0, 1] : List Int) 4 = 0 :=
    trace_passive_barrier prog [0, 0, 0, 0, 1] (by omega) ht hclean
  have h1 : FiniteDiff.natCastK (K := Int) 4 * KAlg.coeff ([0, 0, 0, 0, 1] : List Int) 4 = 4 := rfl
  rw [h1] at h0
  omega

end NonVacuityB

end TraceBarrier
end CatalyticN12
