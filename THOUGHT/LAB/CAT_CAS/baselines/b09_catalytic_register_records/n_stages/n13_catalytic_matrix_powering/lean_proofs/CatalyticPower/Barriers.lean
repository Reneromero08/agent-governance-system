-- SPDX-License-Identifier: Apache-2.0
import CatalyticPower.Ring

/-!
# Catalytic Powering Lower Bounds & Pebbling Obstructions
(`CatalyticPower.Barriers`)

Formalizes the sharp algebraic and information-theoretic obstructions behind
the `n^{omega + 1}` catalytic matrix-powering frontier:

1. **Unconditional Information-Theoretic 1-Call Additivity Law (`one_call_additivity_law`):**
   Even allowing ARBITRARY non-algebraic, non-oblivious catalytic RAM operations,
   arbitrary unbounded helper memory `H`, and arbitrary reversible dirty leftovers,
   any 1-call protocol over an additive catalytic oracle `W <- W + B` computing
   `O_final = O_init + phi(B)` (with `phi 0 = 0`) forces `phi` to be an additive
   group homomorphism (`phi (w + B) = phi w + phi B` for all `w, B : R`).
2. **Unconditional 1-Call Squaring Impossibility (`one_call_squaring_impossible`):**
   Holds over EVERY ring `R` containing `w, B` with `w * B + B * w != 0` --
   instantiated concretely on `ModP 7`, `Mat 2 (ModP 2 _)` (characteristic 2!),
   and general `Mat n (ModP p _)` for all `n >= 2, p >= 2`.
3. **Catalytic Pebbling Chain Call Lower Bound (`pebbling_chain_call_lower_bound`):**
   Every height-`h` recursive squaring chain whose transition rule forces `>= b`
   calls per level makes `>= b^h` leaf calls (so `b >= 2` forced by Theorem 4B
   implies `>= 2^h` leaf calls).
4. **Sharp `r = 2` 2-Call Clean Non-Commutative Squaring Impossibility
   (`two_call_clean_nc_squaring_impossible`):**
   Over `Mat n K` (`n >= 2`, ANY `CRing K`, even characteristic 2!), NO clean
   2-call degree-`<= 2` passive non-commutative program can compute `c * A^2`
   with `c != 0` without cross-term leak `W * A + A * W`.
5. **Sharp Matching 3-Call Non-Commutative Squaring Identity
   (`three_call_sym_squaring_identity`):**
   `(W + A)^2 + (W - A)^2 - 2 * W^2 = 2 * A^2` over EVERY non-commutative `NRing R`.

100% pure 7-bit ASCII. ZERO Mathlib.
-/

namespace CatalyticPower

universe u v w

namespace Barriers

-- ---------------------------------------------------------------------------
-- Theorem 4: Unconditional Information-Theoretic 1-Call Additivity Law
-- ---------------------------------------------------------------------------

/-- **THEOREM 4 (Unconditional 1-Call Catalytic Additivity Law):**
    Let `R` be ANY associative ring (commutative or non-commutative), let `H` be
    ANY nonempty type of helper memory (unbounded RAM, indirect arrays, etc.),
    let `Phi1 : Prod R (Prod R H) -> Prod R (Prod R H)` be ANY bijection with right
    inverse `Psi` (pre-oracle state transformation), and let `g : Prod R (Prod R H) -> R`
    be ANY output extraction function (allowing arbitrary dirty leftovers in `W` and `H`).
    If for EVERY initial dirty state `(tau, sigma, h)` and EVERY oracle input `B : R`,
      `g ((Phi1 (tau, sigma, h)).1 + B, (Phi1 (tau, sigma, h)).2.1, (Phi1 (tau, sigma, h)).2.2) = sigma + phi B`,
    with `phi 0 = 0`, then `phi` MUST be additive:
      `forall x B : R, phi (x + B) = phi x + phi B`. -/
theorem one_call_additivity_law {R : Type u} [NRing R] {H : Type w} (h0 : H)
    (Phi1 Psi : Prod R (Prod R H) -> Prod R (Prod R H))
    (hRightInv : forall s, Phi1 (Psi s) = s)
    (g : Prod R (Prod R H) -> R)
    (phi : R -> R)
    (hPhi0 : phi 0 = 0)
    (hCorrect : forall (tau sigma : R) (h : H) (B : R),
      let st := Phi1 (tau, sigma, h)
      g (st.1 + B, st.2.1, st.2.2) = sigma + phi B) :
    forall x B : R, phi (x + B) = phi x + phi B := by
  let F : R -> R := fun u => (Psi (u, (0 : R), h0)).2.1
  let G : R -> R := fun u => g (u, (0 : R), h0)
  have hMain : forall u B : R, G (u + B) = F u + phi B := by
    intro u B
    let orig := Psi (u, (0 : R), h0)
    have h1 := hCorrect orig.1 orig.2.1 orig.2.2 B
    have hinv : Phi1 (orig.1, orig.2.1, orig.2.2) = (u, (0 : R), h0) := hRightInv (u, (0 : R), h0)
    dsimp only at h1
    rw [hinv] at h1
    exact h1
  have hGF : forall u : R, G u = F u := by
    intro u
    have h0' := hMain u 0
    rw [NRing.add_zero, hPhi0, NRing.add_zero] at h0'
    exact h0'
  have hFadd : forall u B : R, F (u + B) = F u + phi B := by
    intro u B
    rw [<- hGF (u + B)]
    exact hMain u B
  have hF0 : forall u : R, F u = F 0 + phi u := by
    intro u
    have h := hFadd 0 u
    rw [NRing.zero_add] at h
    exact h
  intro x B
  have hLHS : F (x + B) = F 0 + phi (x + B) := hF0 (x + B)
  have hRHS : F (x + B) = F 0 + (phi x + phi B) := by
    rw [hFadd x B, hF0 x, NRing.add_assoc]
  apply NRing.add_left_cancel (a := F 0)
  rw [<- hLHS, hRHS]

/-- **THEOREM 4B (Unconditional 1-Call Squaring Impossibility):**
    Over ANY ring `R` possessing elements `w, B : R` with `Ne (w * B + B * w) 0`,
    NO 1-call catalytic RAM protocol (even non-algebraic, non-oblivious, with
    unbounded helper memory and arbitrary reversible dirty leftovers) can
    compute `sigma + B * B`. -/
theorem one_call_squaring_impossible {R : Type u} [NRing R] {H : Type w} (h0 : H)
    (w B : R) (hAnti : Ne (w * B + B * w) 0)
    (Phi1 Psi : Prod R (Prod R H) -> Prod R (Prod R H))
    (hRightInv : forall s, Phi1 (Psi s) = s)
    (g : Prod R (Prod R H) -> R)
    (hCorrect : forall (tau sigma : R) (h : H) (X : R),
      let st := Phi1 (tau, sigma, h)
      g (st.1 + X, st.2.1, st.2.2) = sigma + X * X) :
    False := by
  have hAdd := one_call_additivity_law h0 Phi1 Psi hRightInv g (fun X => X * X)
    (NRing.mul_zero 0) hCorrect
  have hEq := hAdd w B
  rw [NRing.left_distrib, NRing.right_distrib, NRing.right_distrib] at hEq
  have h1 : (w * w + B * w) + (w * B + B * B) = w * w + ((B * w + w * B) + B * B) := by
    rw [NRing.add_assoc, NRing.add_assoc]
  rw [h1] at hEq
  have h2 := NRing.add_left_cancel hEq
  have h3 : (B * w + w * B) + B * B = 0 + B * B := by
    rw [h2, NRing.zero_add]
  have h4 := NRing.add_right_cancel h3
  rw [NRing.add_comm] at h4
  exact hAnti h4

private theorem lt02 : 0 < 2 := by omega
private theorem lt07 : 0 < 7 := by omega

/-- Concrete non-vacuous corollary: 1-call squaring is impossible on `ModP 7`. -/
theorem one_call_squaring_impossible_mod7 {H : Type w} (h0 : H)
    (Phi1 Psi : Prod (ModP 7 lt07) (Prod (ModP 7 lt07) H) ->
                Prod (ModP 7 lt07) (Prod (ModP 7 lt07) H))
    (hRightInv : forall s, Phi1 (Psi s) = s)
    (g : Prod (ModP 7 lt07) (Prod (ModP 7 lt07) H) -> ModP 7 lt07)
    (hCorrect : forall (tau sigma : ModP 7 lt07) (h : H) (X : ModP 7 lt07),
      let st := Phi1 (tau, sigma, h)
      g (st.1 + X, st.2.1, st.2.2) = sigma + X * X) :
    False := by
  have hAnti : Ne ((1 : ModP 7 lt07) * 1 + 1 * 1) 0 := by
    intro hc
    have hv := congrArg ModP.val hc
    change 2 = 0 at hv
    omega
  exact one_call_squaring_impossible h0 1 1 hAnti Phi1 Psi hRightInv g hCorrect

/-- Concrete non-vacuous corollary: 1-call matrix squaring is impossible on `Mat 2 (ModP 2 _)`
    EVEN IN CHARACTERISTIC 2 (`E00 * E01 + E01 * E00 = E01 != 0`)! -/
theorem one_call_squaring_impossible_mat2_mod2 {H : Type w} (h0 : H)
    (Phi1 Psi : Prod (Mat 2 (ModP 2 lt02)) (Prod (Mat 2 (ModP 2 lt02)) H) ->
                Prod (Mat 2 (ModP 2 lt02)) (Prod (Mat 2 (ModP 2 lt02)) H))
    (hRightInv : forall s, Phi1 (Psi s) = s)
    (g : Prod (Mat 2 (ModP 2 lt02)) (Prod (Mat 2 (ModP 2 lt02)) H) -> Mat 2 (ModP 2 lt02))
    (hCorrect : forall (tau sigma : Mat 2 (ModP 2 lt02)) (h : H) (X : Mat 2 (ModP 2 lt02)),
      let st := Phi1 (tau, sigma, h)
      g (st.1 + X, st.2.1, st.2.2) = sigma + X * X) :
    False := by
  have h01 : Ne (1 : ModP 2 lt02) 0 := ModP.one_ne_zero (p := 2) (by omega)
  have hW := Mat.elemUnit_anticomm_nonzero (n := 2) (K := ModP 2 lt02) (Nat.le_refl 2) h01
  exact one_call_squaring_impossible h0
    (Mat.elemUnit (Fin.mk 0 (by omega)) (Fin.mk 0 (by omega)))
    (Mat.elemUnit (Fin.mk 0 (by omega)) (Fin.mk 1 (by omega)))
    hW.1 Phi1 Psi hRightInv g hCorrect

/-- General matrix corollary: 1-call squaring is impossible on `Mat n (ModP p _)`
    for EVERY `n >= 2` and EVERY modulus `p >= 2`! -/
theorem one_call_squaring_impossible_matn {n p : Nat} (hn : 2 <= n) (hp : 1 < p)
    {H : Type w} (h0 : H)
    (Phi1 Psi : Prod (Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp)))
                     (Prod (Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp))) H) ->
                Prod (Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp)))
                     (Prod (Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp))) H))
    (hRightInv : forall s, Phi1 (Psi s) = s)
    (g : Prod (Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp)))
              (Prod (Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp))) H) ->
         Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp)))
    (hCorrect : forall (tau sigma : Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp)))
                       (h : H) (X : Mat n (ModP p (Nat.lt_trans Nat.zero_lt_one hp))),
      let st := Phi1 (tau, sigma, h)
      g (st.1 + X, st.2.1, st.2.2) = sigma + X * X) :
    False := by
  have h01 := ModP.one_ne_zero hp
  have hW := Mat.elemUnit_anticomm_nonzero (n := n)
    (K := ModP p (Nat.lt_trans Nat.zero_lt_one hp)) hn h01
  exact one_call_squaring_impossible h0
    (Mat.elemUnit (Fin.mk 0 (by omega)) (Fin.mk 0 (by omega)))
    (Mat.elemUnit (Fin.mk 0 (by omega)) (Fin.mk 1 (by omega)))
    hW.1 Phi1 Psi hRightInv g hCorrect

-- ---------------------------------------------------------------------------
-- Theorem 4C: Catalytic Pebbling Chain Call Lower Bound
-- ---------------------------------------------------------------------------

/-- **THEOREM 4C (Catalytic Pebbling Chain Call Lower Bound):**
    Any height-`h` recursive powering chain whose call count `C : Nat -> Nat`
    satisfies `C 0 >= 1` and `C (k + 1) >= b * C k` (with `b >= 2` forced by
    Theorem 4B for binary squaring!) obeys `C h >= b ^ h`. -/
theorem pebbling_chain_call_lower_bound (b : Nat) (C : Nat -> Nat)
    (hBase : 1 <= C 0)
    (hStep : forall k, b * C k <= C (k + 1)) :
    forall h : Nat, b ^ h <= C h := by
  intro h
  induction h with
  | zero => exact hBase
  | succ k ih =>
    rw [Nat.pow_succ, Nat.mul_comm (b ^ k) b]
    exact Nat.le_trans (Nat.mul_le_mul_left b ih) (hStep k)

-- ---------------------------------------------------------------------------
-- Theorem 5: Sharp `r = 2` 2-Call Clean Non-Commutative Squaring Impossibility
-- ---------------------------------------------------------------------------

/-- Degree-<=2 passive output accumulated across the 3 segments of a clean 2-call
    single-work-register program:
      segment 0: `W`
      call 1:    `W <- W + alpha * A`
      segment 1: `W + alpha * A`
      call 2:    `W <- (W + alpha * A) + (-alpha) * A = W` (forced by clean restoration!)
      segment 2: `W`. -/
def twoCallCleanQuadOut {K : Type u} {R : Type v} [CRing K] [KAlg K R]
    (alpha c0 c1 c2 d0 d1 d2 e : K) (W A : R) : R :=
  let W1 := W + KAlg.smul alpha A
  KAlg.smul c0 (W * W) + KAlg.smul c1 (W1 * W1) + KAlg.smul c2 (W * W) +
  KAlg.smul d0 W + KAlg.smul d1 W1 + KAlg.smul d2 W + KAlg.smul e 1

/-- **THEOREM 5 (Sharp `r = 2` 2-Call Clean Non-Commutative Squaring Impossibility):**
    Over `Mat n K` for ANY `n >= 2` and ANY `CRing K` (even characteristic 2!),
    if a clean 2-call passive degree-<=2 non-commutative program satisfies
      `twoCallCleanQuadOut alpha c0 c1 c2 d0 d1 d2 e W A = c * A^2`
    for ALL arbitrary dirty `W : Mat n K` and ALL `A : Mat n K`, then `c = 0`!
    (Cross-term `W * A + A * W` leaks whenever `c1 * alpha != 0`.) -/
theorem two_call_clean_nc_squaring_impossible {n : Nat} {K : Type u} [CRing K]
    (hn : 2 <= n)
    (alpha c0 c1 c2 d0 d1 d2 e c : K)
    (hSpec : forall W A : Mat n K,
      twoCallCleanQuadOut (K := K) alpha c0 c1 c2 d0 d1 d2 e W A =
        Mat.smul c (A * A)) :
    c = 0 := by
  let p0 : Fin n := Fin.mk 0 (by omega)
  let p1 : Fin n := Fin.mk 1 (by omega)
  let e00 : Mat n K := Mat.elemUnit p0 p0
  let e01 : Mat n K := Mat.elemUnit p0 p1
  have h10 : Ne p1 p0 := by
    intro hc; have hv : (1 : Nat) = 0 := congrArg Fin.val hc; omega
  have h00_00 : e00 * e00 = e00 := by
    dsimp only [e00]; rw [Mat.elemUnit_mul]; simp only [ite_true]
  have h00_01 : e00 * e01 = e01 := by
    dsimp only [e00, e01]; rw [Mat.elemUnit_mul]; simp only [ite_true]
  have h01_00 : e01 * e00 = 0 := by
    dsimp only [e00, e01]; rw [Mat.elemUnit_mul]; simp only [h10, ite_false]
  have h01_01 : e01 * e01 = 0 := by
    dsimp only [e01]; rw [Mat.elemUnit_mul]; simp only [h10, ite_false]
  have h00_at_01 : e00 p0 p1 = 0 := by
    dsimp only [e00, Mat.elemUnit]; simp only [h10, and_false, ite_false]
  have h01_at_01 : e01 p0 p1 = 1 := by
    dsimp only [e01, Mat.elemUnit]; simp only [and_self, ite_true]
  have h00_at_00 : e00 p0 p0 = 1 := by
    dsimp only [e00, Mat.elemUnit]; simp only [and_self, ite_true]
  have hMatSmulZero : Mat.smul c (0 : Mat n K) = 0 := KAlg.smul_zero c
  -- Step 1: Plug W = 0, A = 0 -> KAlg.smul e 1 = 0
  have hW0A0 := hSpec 0 0
  unfold twoCallCleanQuadOut at hW0A0
  simp only [NRing.zero_mul, KAlg.smul_zero, NRing.add_zero, NRing.zero_add, hMatSmulZero] at hW0A0
  -- Step 2: Plug W = 0, A = e01 -> KAlg.smul d1 (KAlg.smul alpha e01) = 0
  have hW0A01 := hSpec 0 e01
  unfold twoCallCleanQuadOut at hW0A01
  simp only [NRing.zero_mul, KAlg.smul_zero, NRing.zero_add, NRing.add_zero,
             KAlg.smul_mul_left, KAlg.smul_mul_right, h01_01, hW0A0, hMatSmulZero] at hW0A01
  have hd1_alpha : d1 * alpha = 0 := by
    have he := congrFun (congrFun hW0A01 p0) p1
    change d1 * (alpha * e01 p0 p1) = 0 at he
    rw [h01_at_01, NRing.mul_one] at he
    exact he
  -- Step 3: Plug W = e00, A = e01 -> (e00 + alpha * e01)^2 = e00 + alpha * e01
  have hW00A01 := hSpec e00 e01
  unfold twoCallCleanQuadOut at hW00A01
  have hSq : (e00 + Mat.smul alpha e01) * (e00 + Mat.smul alpha e01) =
      e00 + Mat.smul alpha e01 := by
    change (e00 + KAlg.smul alpha e01) * (e00 + KAlg.smul alpha e01) =
           e00 + KAlg.smul alpha e01
    rw [NRing.left_distrib, NRing.right_distrib, NRing.right_distrib,
        h00_00, KAlg.smul_mul_left, KAlg.smul_mul_right, KAlg.smul_mul_left, KAlg.smul_mul_right,
        h01_00, h00_01, h01_01]
    simp only [KAlg.smul_zero, NRing.add_zero]
  change KAlg.smul c0 (e00 * e00) + KAlg.smul c1 ((e00 + Mat.smul alpha e01) * (e00 + Mat.smul alpha e01)) +
         KAlg.smul c2 (e00 * e00) + KAlg.smul d0 e00 + KAlg.smul d1 (e00 + Mat.smul alpha e01) +
         KAlg.smul d2 e00 + KAlg.smul e 1 = Mat.smul c (e01 * e01) at hW00A01
  rw [hSq, h00_00, h01_01, hMatSmulZero, hW0A0, NRing.add_zero,
      KAlg.smul_add c1, KAlg.smul_add d1] at hW00A01
  have hc1_alpha : c1 * alpha = 0 := by
    have he := congrFun (congrFun hW00A01 p0) p1
    change c0 * e00 p0 p1 + (c1 * e00 p0 p1 + c1 * (alpha * e01 p0 p1)) + c2 * e00 p0 p1 +
           d0 * e00 p0 p1 + (d1 * e00 p0 p1 + d1 * (alpha * e01 p0 p1)) + d2 * e00 p0 p1 = 0 at he
    rw [h00_at_01, h01_at_01, NRing.mul_one, hd1_alpha] at he
    simp only [NRing.mul_zero, NRing.zero_add, NRing.add_zero] at he
    exact he
  -- Step 4: Plug W = 0, A = e00 -> c = c1 * alpha * alpha + d1 * alpha = 0
  have hW0A00 := hSpec 0 e00
  unfold twoCallCleanQuadOut at hW0A00
  simp only [NRing.zero_mul, KAlg.smul_zero, NRing.zero_add, NRing.add_zero,
             KAlg.smul_mul_left, KAlg.smul_mul_right, h00_00, hW0A0] at hW0A00
  have hfinal := congrFun (congrFun hW0A00 p0) p0
  change c1 * (alpha * (alpha * e00 p0 p0)) + d1 * (alpha * e00 p0 p0) = c * e00 p0 p0 at hfinal
  rw [h00_at_00, NRing.mul_one, NRing.mul_one, <- NRing.mul_assoc c1 alpha alpha,
      hc1_alpha, NRing.zero_mul, hd1_alpha, NRing.add_zero] at hfinal
  exact hfinal.symm

-- ---------------------------------------------------------------------------
-- Theorem 5B: Sharp Matching 3-Call Non-Commutative Squaring Identity
-- ---------------------------------------------------------------------------

/-- **THEOREM 5B (Sharp 3-Call Non-Commutative Squaring Identity):**
    Over EVERY associative non-commutative ring `NRing R` (NO `mul_comm`!):
      `(W + A)^2 + (W - A)^2 + -(W^2 + W^2) = A^2 + A^2`. -/
theorem three_call_sym_squaring_identity {R : Type v} [NRing R] (W A : R) :
    (W + A) * (W + A) + (W + (-A)) * (W + (-A)) + -(W * W + W * W) = A * A + A * A := by
  have h1 : (W + A) * (W + A) = (W * W + W * A) + (A * W + A * A) := by
    rw [NRing.right_distrib, NRing.left_distrib, NRing.left_distrib]
  have h2 : (W + (-A)) * (W + (-A)) = (W * W + -(W * A)) + (-(A * W) + A * A) := by
    rw [NRing.right_distrib, NRing.left_distrib, NRing.left_distrib,
        NRing.mul_neg, NRing.neg_mul, NRing.neg_mul, NRing.mul_neg, NRing.neg_neg]
  rw [h1, h2]
  have hsum :
      ((W * W + W * A) + (A * W + A * A)) + ((W * W + -(W * A)) + (-(A * W) + A * A)) =
      (W * W + W * W) + (A * A + A * A) := by
    have hWA : (W * W + W * A) + (W * W + -(W * A)) = W * W + W * W := by
      rw [NRing.add_assoc (W * W) (W * A),
          <- NRing.add_assoc (W * A) (W * W) (-(W * A)),
          NRing.add_comm (W * A) (W * W),
          NRing.add_assoc (W * W) (W * A) (-(W * A)),
          NRing.add_neg, NRing.add_zero]
    have hAW : (A * W + A * A) + (-(A * W) + A * A) = A * A + A * A := by
      rw [NRing.add_comm (A * W) (A * A),
          NRing.add_assoc (A * A) (A * W),
          <- NRing.add_assoc (A * W) (-(A * W)) (A * A),
          NRing.add_neg, NRing.zero_add]
    have h4 : forall a b c d : R, (a + b) + (c + d) = (a + c) + (b + d) := by
      intro a b c d
      rw [NRing.add_assoc a b (c + d), <- NRing.add_assoc b c d,
          NRing.add_comm b c, NRing.add_assoc c b d, <- NRing.add_assoc a c (b + d)]
    rw [h4, hWA, hAW]
  rw [hsum, NRing.add_comm (W * W + W * W) (A * A + A * A),
      NRing.add_assoc, NRing.add_neg, NRing.add_zero]

end Barriers

end CatalyticPower
