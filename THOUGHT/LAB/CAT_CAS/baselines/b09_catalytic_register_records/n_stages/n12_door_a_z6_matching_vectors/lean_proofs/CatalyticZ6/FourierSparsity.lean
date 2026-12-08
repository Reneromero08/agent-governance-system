/-
  CatalyticZ6/FourierSparsity.lean
  Zero-Mathlib Lean 4.35.0 formalization of Theorem 5:
    (5a) Exact Z_6 S={1,3,4} Decoding-Polynomial Sparsity Lower Bound (t >= 4):
         Over ANY integral domain K with a primitive 6th root of unity gamma
         (g^2 - g + 1 = 0, 1 != 0, 2 != 0 -- covering F_7, F_13, F_19, Q(zeta_6), C!),
         we derive end-to-end DIRECTLY from evalDeg5(1) != 0 and
         evalDeg5(g) = evalDeg5(g^3) = evalDeg5(g^4) = 0 that:
           - NO two even-degree coefficients among {c0, c2, c4} can both vanish, AND
           - NO two odd-degree coefficients among {c1, c3, c5} can both vanish!
         Hence at least 2 even + 2 odd = 4 coefficients MUST be nonzero!
         Certified non-vacuous via explicit F_7 (gamma = 3) IDom/Prim6Root witness,
         plus concrete F_7 theorem and t = 4 tightness witness D(X) = 1 + X + 3 X^2 + 3 X^3.
    (5b) Abstract Spectral Extraction Lemma (`nonlinear_phase_fourier_collapse`):
         Given already-diagonalized translation equations `eig u (v x) * phiHat a u = 0`
         (a != x) and `exists u, eig u (v x) * phiHat x u != 0` for a single fixed per-index
         function `phi_a` (i.e., `phi_{j,a} = c_j * phi_a`), extracts a pure linear (rank-1)
         matching-vector frequency `u_lin : Idx -> U` of the exact same dimension.
-/

namespace CatalyticZ6

/-- Abstract commutative integral domain (zero divisors excluded: a * b = 0 -> a = 0 \/ b = 0). -/
structure IDom (K : Type) where
  zero : K
  one : K
  add : K -> K -> K
  neg : K -> K
  mul : K -> K -> K
  add_assoc : forall a b c : K, add (add a b) c = add a (add b c)
  add_comm : forall a b : K, add a b = add b a
  zero_add : forall a : K, add zero a = a
  add_left_neg : forall a : K, add (neg a) a = zero
  mul_assoc : forall a b c : K, mul (mul a b) c = mul a (mul b c)
  mul_comm : forall a b : K, mul a b = mul b a
  one_mul : forall a : K, mul one a = a
  left_distrib : forall a b c : K, mul a (add b c) = add (mul a b) (mul a c)
  no_zero_div : forall a b : K, mul a b = zero -> a = zero \/ b = zero

namespace IDom

variable {K : Type} (R : IDom K)

def sub (a b : K) : K := R.add a (R.neg b)

theorem add_zero (a : K) : R.add a R.zero = a := by rw [R.add_comm, R.zero_add]
theorem mul_one (a : K) : R.mul a R.one = a := by rw [R.mul_comm, R.one_mul]
theorem add_right_neg (a : K) : R.add a (R.neg a) = R.zero := by rw [R.add_comm, R.add_left_neg]

theorem right_distrib (a b c : K) : R.mul (R.add a b) c = R.add (R.mul a c) (R.mul b c) := by
  rw [R.mul_comm, R.left_distrib, R.mul_comm c a, R.mul_comm c b]

theorem mul_zero (a : K) : R.mul a R.zero = R.zero := by
  have h : R.add (R.mul a R.zero) (R.mul a R.zero) = R.mul a R.zero := by
    rw [← R.left_distrib, R.zero_add]
  have h2 := congrArg (R.add (R.neg (R.mul a R.zero))) h
  rw [← R.add_assoc, R.add_left_neg, R.zero_add] at h2
  exact h2

theorem zero_mul (a : K) : R.mul R.zero a = R.zero := by rw [R.mul_comm, R.mul_zero]

theorem neg_zero : R.neg R.zero = R.zero := by
  have h := R.add_left_neg R.zero
  rw [R.add_zero] at h
  exact h

theorem eq_of_sub_eq_zero {a b : K} (h : R.sub a b = R.zero) : a = b := by
  unfold sub at h
  have h2 := congrArg (fun z => R.add z b) h
  rw [R.add_assoc, R.add_left_neg, R.add_zero, R.zero_add] at h2
  exact h2

theorem neg_mul (a b : K) : R.mul (R.neg a) b = R.neg (R.mul a b) := by
  have h : R.add (R.mul a b) (R.mul (R.neg a) b) = R.zero := by
    rw [← R.right_distrib, R.add_right_neg, R.zero_mul]
  have h2 := congrArg (R.add (R.neg (R.mul a b))) h
  rw [← R.add_assoc, R.add_left_neg, R.zero_add, R.add_zero] at h2
  exact h2

theorem mul_neg (a b : K) : R.mul a (R.neg b) = R.neg (R.mul a b) := by
  rw [R.mul_comm, R.neg_mul, R.mul_comm]

theorem neg_neg (a : K) : R.neg (R.neg a) = a := by
  have h := R.add_right_neg (R.neg a)
  have h2 := congrArg (R.add a) h
  rw [← R.add_assoc, R.add_right_neg, R.zero_add, R.add_zero] at h2
  exact h2

theorem neg_mul_neg (a b : K) : R.mul (R.neg a) (R.neg b) = R.mul a b := by
  rw [R.neg_mul, R.mul_neg, R.neg_neg]

theorem neg_add (a b : K) : R.neg (R.add a b) = R.add (R.neg a) (R.neg b) := by
  have h : R.add (R.add a b) (R.add (R.neg a) (R.neg b)) = R.zero := by
    rw [R.add_assoc, ← R.add_assoc b, R.add_comm b (R.neg a), R.add_assoc (R.neg a),
        R.add_right_neg, R.add_zero, R.add_right_neg]
  have h2 := congrArg (R.add (R.neg (R.add a b))) h
  rw [← R.add_assoc, R.add_left_neg, R.zero_add, R.add_zero] at h2
  exact h2.symm

theorem add_interchange (a b c d : K) :
    R.add (R.add a b) (R.add c d) = R.add (R.add a c) (R.add b d) := by
  calc
    R.add (R.add a b) (R.add c d)
        = R.add a (R.add b (R.add c d)) := by rw [R.add_assoc]
    _ = R.add a (R.add c (R.add b d)) := by rw [← R.add_assoc b, R.add_comm b c, R.add_assoc c]
    _ = R.add (R.add a c) (R.add b d) := by rw [← R.add_assoc]

theorem mul_ne_zero {a b : K} (ha : a ≠ R.zero) (hb : b ≠ R.zero) : R.mul a b ≠ R.zero := by
  intro hab
  rcases R.no_zero_div a b hab with h | h
  · exact ha h
  · exact hb h

theorem two_mul (a : K) : R.mul (R.add R.one R.one) a = R.add a a := by
  rw [R.right_distrib, R.one_mul]

end IDom

/-- Primitive 6th root of unity structure in an integral domain K:
    g satisfies the 6th cyclotomic polynomial g^2 - g + 1 = 0, with 1 != 0 and 2 != 0. -/
structure Prim6Root {K : Type} (R : IDom K) where
  g : K
  cyclo6 : R.add (R.sub (R.mul g g) g) R.one = R.zero
  one_ne_zero : R.one ≠ R.zero
  two_ne_zero : R.add R.one R.one ≠ R.zero

/-- Derive g^3 = -1 directly from the 6th cyclotomic polynomial g^2 - g + 1 = 0! -/
theorem prim6_g3_eq_neg_one {K : Type} (R : IDom K) (p6 : Prim6Root R) :
    R.mul p6.g (R.mul p6.g p6.g) = R.neg R.one := by
  -- (g + 1) * (g^2 - g + 1) = g^3 + 1 = 0
  have h0 : R.mul (R.add p6.g R.one) (R.add (R.sub (R.mul p6.g p6.g) p6.g) R.one) = R.zero := by
    rw [p6.cyclo6, R.mul_zero]
  have hexp : R.mul (R.add p6.g R.one) (R.add (R.sub (R.mul p6.g p6.g) p6.g) R.one) =
      R.add (R.mul p6.g (R.mul p6.g p6.g)) R.one := by
    unfold IDom.sub
    rw [R.right_distrib, R.one_mul, R.left_distrib, R.left_distrib, R.mul_neg, R.mul_one]
    -- (g*g^2 + -(g*g) + g) + (g^2 + -g + 1) = g^3 + 1
    calc
      R.add (R.add (R.add (R.mul p6.g (R.mul p6.g p6.g)) (R.neg (R.mul p6.g p6.g))) p6.g)
            (R.add (R.add (R.mul p6.g p6.g) (R.neg p6.g)) R.one)
          = R.add (R.mul p6.g (R.mul p6.g p6.g))
                  (R.add (R.add (R.neg (R.mul p6.g p6.g)) p6.g)
                         (R.add (R.add (R.mul p6.g p6.g) (R.neg p6.g)) R.one)) := by
              rw [R.add_assoc (R.mul p6.g (R.mul p6.g p6.g)), R.add_assoc (R.mul p6.g (R.mul p6.g p6.g))]
      _ = R.add (R.mul p6.g (R.mul p6.g p6.g))
                (R.add (R.add (R.add (R.neg (R.mul p6.g p6.g)) p6.g)
                              (R.add (R.mul p6.g p6.g) (R.neg p6.g))) R.one) := by
              rw [← R.add_assoc (R.add (R.neg (R.mul p6.g p6.g)) p6.g)]
      _ = R.add (R.mul p6.g (R.mul p6.g p6.g))
                (R.add (R.add (R.add (R.neg (R.mul p6.g p6.g)) (R.mul p6.g p6.g))
                              (R.add p6.g (R.neg p6.g))) R.one) := by
              rw [R.add_interchange]
      _ = R.add (R.mul p6.g (R.mul p6.g p6.g)) R.one := by
              rw [R.add_left_neg, R.add_right_neg, R.zero_add, R.zero_add]
  rw [hexp] at h0
  have hsub := congrArg (fun z => R.add z (R.neg R.one)) h0
  rw [R.add_assoc, R.add_right_neg, R.add_zero, R.zero_add] at hsub
  exact hsub

theorem prim6_g_ne_zero {K : Type} (R : IDom K) (p6 : Prim6Root R) : p6.g ≠ R.zero := by
  intro hg
  have h3 := prim6_g3_eq_neg_one R p6
  rw [hg, R.zero_mul] at h3
  have h1 := congrArg R.neg h3
  rw [R.neg_zero, R.neg_neg] at h1
  exact p6.one_ne_zero h1.symm

/-- Evaluate D(X) = c0 + c1 X + c2 X^2 + c3 X^3 + c4 X^4 + c5 X^5 at X = x. -/
def evalDeg5 {K : Type} (R : IDom K) (c0 c1 c2 c3 c4 c5 x : K) : K :=
  let x2 := R.mul x x
  let x3 := R.mul x x2
  let x4 := R.mul x x3
  let x5 := R.mul x x4
  R.add (R.add (R.add (R.add (R.add c0 (R.mul c1 x)) (R.mul c2 x2)) (R.mul c3 x3)) (R.mul c4 x4)) (R.mul c5 x5)

/-- Helper: split evalDeg5 into even-degree sum + odd-degree sum. -/
theorem evalDeg5_split {K : Type} (R : IDom K) (c0 c1 c2 c3 c4 c5 x : K) :
    evalDeg5 R c0 c1 c2 c3 c4 c5 x =
    R.add (R.add (R.add c0 (R.mul c2 (R.mul x x)))
                 (R.mul c4 (R.mul x (R.mul x (R.mul x x)))))
          (R.add (R.add (R.mul c1 x) (R.mul c3 (R.mul x (R.mul x x))))
                 (R.mul c5 (R.mul x (R.mul x (R.mul x (R.mul x x)))))) := by
  unfold evalDeg5
  dsimp only
  -- Reassociate 6-term sum into (c0 + c2 x^2 + c4 x^4) + (c1 x + c3 x^3 + c5 x^5)
  let t0 := c0
  let t1 := R.mul c1 x
  let t2 := R.mul c2 (R.mul x x)
  let t3 := R.mul c3 (R.mul x (R.mul x x))
  let t4 := R.mul c4 (R.mul x (R.mul x (R.mul x x)))
  let t5 := R.mul c5 (R.mul x (R.mul x (R.mul x (R.mul x x))))
  change R.add (R.add (R.add (R.add (R.add t0 t1) t2) t3) t4) t5 =
         R.add (R.add (R.add t0 t2) t4) (R.add (R.add t1 t3) t5)
  calc
    R.add (R.add (R.add (R.add (R.add t0 t1) t2) t3) t4) t5
        = R.add (R.add (R.add (R.add t0 t2) t1) t3) (R.add t4 t5) := by
            rw [R.add_assoc (R.add (R.add (R.add t0 t1) t2) t3),
                R.add_assoc t0 t1 t2, R.add_comm t1 t2, ← R.add_assoc t0 t2 t1]
    _ = R.add (R.add (R.add t0 t2) (R.add t1 t3)) (R.add t4 t5) := by
            rw [R.add_assoc (R.add t0 t2) t1 t3]
    _ = R.add (R.add (R.add t0 t2) t4) (R.add (R.add t1 t3) t5) := by
            rw [R.add_interchange]

/-- Evaluate evalDeg5 at -x gives (even part) - (odd part). -/
theorem evalDeg5_neg {K : Type} (R : IDom K) (c0 c1 c2 c3 c4 c5 x : K) :
    evalDeg5 R c0 c1 c2 c3 c4 c5 (R.neg x) =
    R.sub (R.add (R.add c0 (R.mul c2 (R.mul x x)))
                 (R.mul c4 (R.mul x (R.mul x (R.mul x x)))))
          (R.add (R.add (R.mul c1 x) (R.mul c3 (R.mul x (R.mul x x))))
                 (R.mul c5 (R.mul x (R.mul x (R.mul x (R.mul x x)))))) := by
  rw [evalDeg5_split]
  have hx2 : R.mul (R.neg x) (R.neg x) = R.mul x x := R.neg_mul_neg x x
  have hx3 : R.mul (R.neg x) (R.mul (R.neg x) (R.neg x)) = R.neg (R.mul x (R.mul x x)) := by
    rw [hx2, R.neg_mul]
  have hx4 : R.mul (R.neg x) (R.mul (R.neg x) (R.mul (R.neg x) (R.neg x))) =
      R.mul x (R.mul x (R.mul x x)) := by
    rw [hx3, R.neg_mul_neg]
  have hx5 : R.mul (R.neg x) (R.mul (R.neg x) (R.mul (R.neg x) (R.mul (R.neg x) (R.neg x)))) =
      R.neg (R.mul x (R.mul x (R.mul x (R.mul x x)))) := by
    rw [hx4, R.neg_mul]
  rw [hx5, hx4, hx3, hx2, R.mul_neg, R.mul_neg, R.mul_neg]
  unfold IDom.sub
  rw [R.neg_add, R.neg_add]

/-- Theorem 5a (End-to-End Algebraic Sparsity Lower Bound >= 4 over ANY Integral Domain K):
    Directly from `evalDeg5(1) != 0` and `evalDeg5(g) = evalDeg5(g^3) = evalDeg5(g^4) = 0`
    (with g^2 - g + 1 = 0 and char(K) != 2), we derive:
      (1) E := c0 + c2 + c4 != 0 and O := c1 + c3 + c5 != 0 (from D(1) != 0, D(g^3) = D(-1) = 0),
      (2) c0 + c2 g^2 + c4 g^4 = 0 and c1 g + c3 g^3 + c5 g^5 = 0 (from D(g) = 0, D(g^4) = D(-g) = 0),
      (3) Hence NO two of {c0, c2, c4} vanish AND NO two of {c1, c3, c5} vanish!
    Therefore EVERY S={1,3,4}-decoding polynomial over ANY such field/domain has support size >= 4! -/
theorem z6_S134_even_and_odd_sparsity
    {K : Type} (R : IDom K) (p6 : Prim6Root R)
    (c0 c1 c2 c3 c4 c5 : K)
    (h1 : evalDeg5 R c0 c1 c2 c3 c4 c5 R.one ≠ R.zero)
    (hg : evalDeg5 R c0 c1 c2 c3 c4 c5 p6.g = R.zero)
    (hg3 : evalDeg5 R c0 c1 c2 c3 c4 c5 (R.mul p6.g (R.mul p6.g p6.g)) = R.zero)
    (hg4 : evalDeg5 R c0 c1 c2 c3 c4 c5 (R.mul p6.g (R.mul p6.g (R.mul p6.g p6.g))) = R.zero) :
    (¬ (c0 = R.zero /\ c2 = R.zero)) /\
    (¬ (c0 = R.zero /\ c4 = R.zero)) /\
    (¬ (c2 = R.zero /\ c4 = R.zero)) /\
    (¬ (c3 = R.zero /\ c5 = R.zero)) /\
    (¬ (c3 = R.zero /\ c1 = R.zero)) /\
    (¬ (c5 = R.zero /\ c1 = R.zero)) := by
  have hg3_eq : R.mul p6.g (R.mul p6.g p6.g) = R.neg R.one := prim6_g3_eq_neg_one R p6
  have hg4_eq : R.mul p6.g (R.mul p6.g (R.mul p6.g p6.g)) = R.neg p6.g := by
    rw [hg3_eq, R.mul_neg, R.mul_one]
  -- Step 1: E := c0 + c2 + c4 and O := c1 + c3 + c5 satisfy E + O != 0 and E - O = 0 => E != 0, O != 0
  let E := R.add (R.add c0 c2) c4
  let O := R.add (R.add c1 c3) c5
  have hEO_ne : R.add E O ≠ R.zero := by
    rw [evalDeg5_split] at h1
    simpa [E, O, R.mul_one] using h1
  have hEO_eq : E = O := by
    rw [hg3_eq, evalDeg5_neg] at hg3
    have hsub : R.sub E O = R.zero := by simpa [E, O, R.mul_one] using hg3
    exact R.eq_of_sub_eq_zero hsub
  have hE_ne : E ≠ R.zero := by
    intro hE
    rw [hE] at hEO_eq
    rw [hE, ← hEO_eq, R.zero_add] at hEO_ne
    exact hEO_ne rfl
  have hO_ne : O ≠ R.zero := by
    rw [← hEO_eq]
    exact hE_ne
  -- Step 2: From D(g) = P_even + P_odd = 0 and D(g^4) = D(-g) = P_even - P_odd = 0,
  --         deduce 2 * P_even = 0 and 2 * P_odd = 0, hence P_even = 0 and P_odd = 0!
  let g2 := R.mul p6.g p6.g
  let g3 := R.mul p6.g g2
  let g4 := R.mul p6.g g3
  let g5 := R.mul p6.g g4
  let Pe := R.add (R.add c0 (R.mul c2 g2)) (R.mul c4 g4)
  let Po := R.add (R.add (R.mul c1 p6.g) (R.mul c3 g3)) (R.mul c5 g5)
  have hsum_g : R.add Pe Po = R.zero := by
    rw [evalDeg5_split] at hg
    exact hg
  have hdiff_g : R.sub Pe Po = R.zero := by
    rw [hg4_eq, evalDeg5_neg] at hg4
    exact hg4
  have hPe_eq_Po : Pe = Po := R.eq_of_sub_eq_zero hdiff_g
  have hPe_zero : Pe = R.zero := by
    rw [← hPe_eq_Po, ← R.two_mul] at hsum_g
    rcases R.no_zero_div (R.add R.one R.one) Pe hsum_g with h2 | hpe
    · exact False.elim (p6.two_ne_zero h2)
    · exact hpe
  have hPo_zero : Po = R.zero := by
    rw [← hPe_eq_Po]
    exact hPe_zero
  -- Step 3: Powers g, g^2, g^3, g^4, g^5 are all nonzero!
  have hg_ne : p6.g ≠ R.zero := prim6_g_ne_zero R p6
  have hg2_ne : g2 ≠ R.zero := R.mul_ne_zero hg_ne hg_ne
  have hg3_ne : g3 ≠ R.zero := R.mul_ne_zero hg_ne hg2_ne
  have hg4_ne : g4 ≠ R.zero := R.mul_ne_zero hg_ne hg3_ne
  have hg5_ne : g5 ≠ R.zero := R.mul_ne_zero hg_ne hg4_ne
  -- Step 4: Any two even coeffs = 0 contradicts E != 0; any two odd coeffs = 0 contradicts O != 0!
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨hc0, hc2⟩
    have hc4g : R.mul c4 g4 = R.zero := by
      dsimp only [Pe] at hPe_zero
      rw [hc0, hc2, R.zero_mul, R.zero_add, R.zero_add] at hPe_zero
      exact hPe_zero
    rcases R.no_zero_div c4 g4 hc4g with hc4 | h4z
    · apply hE_ne; dsimp only [E]; rw [hc0, hc2, hc4, R.zero_add, R.zero_add]
    · exact hg4_ne h4z
  · rintro ⟨hc0, hc4⟩
    have hc2g : R.mul c2 g2 = R.zero := by
      dsimp only [Pe] at hPe_zero
      rw [hc0, hc4, R.zero_mul, R.zero_add, R.add_zero] at hPe_zero
      exact hPe_zero
    rcases R.no_zero_div c2 g2 hc2g with hc2 | h2z
    · apply hE_ne; dsimp only [E]; rw [hc0, hc2, hc4, R.zero_add, R.zero_add]
    · exact hg2_ne h2z
  · rintro ⟨hc2, hc4⟩
    have hc0 : c0 = R.zero := by
      dsimp only [Pe] at hPe_zero
      rw [hc2, hc4, R.zero_mul, R.zero_mul, R.add_zero, R.add_zero] at hPe_zero
      exact hPe_zero
    apply hE_ne; dsimp only [E]; rw [hc0, hc2, hc4, R.zero_add, R.zero_add]
  · rintro ⟨hc3, hc5⟩
    have hc1g : R.mul c1 p6.g = R.zero := by
      dsimp only [Po] at hPo_zero
      rw [hc3, hc5, R.zero_mul, R.zero_mul, R.add_zero, R.add_zero] at hPo_zero
      exact hPo_zero
    rcases R.no_zero_div c1 p6.g hc1g with hc1 | h1z
    · apply hO_ne; dsimp only [O]; rw [hc1, hc3, hc5, R.zero_add, R.zero_add]
    · exact hg_ne h1z
  · rintro ⟨hc3, hc1⟩
    have hc5g : R.mul c5 g5 = R.zero := by
      dsimp only [Po] at hPo_zero
      rw [hc1, hc3, R.zero_mul, R.zero_mul, R.zero_add, R.zero_add] at hPo_zero
      exact hPo_zero
    rcases R.no_zero_div c5 g5 hc5g with hc5 | h5z
    · apply hO_ne; dsimp only [O]; rw [hc1, hc3, hc5, R.zero_add, R.zero_add]
    · exact hg5_ne h5z
  · rintro ⟨hc5, hc1⟩
    have hc3g : R.mul c3 g3 = R.zero := by
      dsimp only [Po] at hPo_zero
      rw [hc1, hc5, R.zero_mul, R.zero_mul, R.zero_add, R.add_zero] at hPo_zero
      exact hPo_zero
    rcases R.no_zero_div c3 g3 hc3g with hc3 | h3z
    · apply hO_ne; dsimp only [O]; rw [hc1, hc3, hc5, R.zero_add, R.zero_add]
    · exact hg3_ne h3z

/-- Non-vacuity witness: F_7 with gamma = 3 instantiates `IDom (Fin 7)` and `Prim6Root`! -/
def f7IDom : IDom (Fin 7) where
  zero := ⟨0, by decide⟩
  one := ⟨1, by decide⟩
  add a b := ⟨(a.val + b.val) % 7, Nat.mod_lt _ (by decide)⟩
  neg a := ⟨(7 - a.val) % 7, Nat.mod_lt _ (by decide)⟩
  mul a b := ⟨(a.val * b.val) % 7, Nat.mod_lt _ (by decide)⟩
  add_assoc := by decide
  add_comm := by decide
  zero_add := by decide
  add_left_neg := by decide
  mul_assoc := by decide
  mul_comm := by decide
  one_mul := by decide
  left_distrib := by decide
  no_zero_div := by decide

def f7Prim6Root : Prim6Root f7IDom where
  g := ⟨3, by decide⟩
  cyclo6 := by decide
  one_ne_zero := by decide
  two_ne_zero := by decide

/-- Concrete F_7 evaluation helper for tightness witness and exact integer-count theorem. -/
def f7EvalCoeffs (c0 c1 c2 c3 c4 c5 : Fin 7) (s : Fin 6) : Fin 7 :=
  let gpow : Fin 6 -> Nat := fun e =>
    match e.val with | 0 => 1 | 1 => 3 | 2 => 2 | 3 => 6 | 4 => 4 | _ => 5
  let term (c : Fin 7) (d : Nat) : Nat := c.val * gpow ⟨(s.val * d) % 6, Nat.mod_lt _ (by decide)⟩
  ⟨(term c0 0 + term c1 1 + term c2 2 + term c3 3 + term c4 4 + term c5 5) % 7,
   Nat.mod_lt _ (by decide)⟩

/-- Direct concrete F_7 theorem: No 3-term polynomial over F_7 (gamma = 3)
    vanishes on S = {1, 3, 4} while D(1) != 0 (exact support count >= 4). -/
theorem z6_S134_f7_exact_dft_sparsity_ge_4
    (c0 c1 c2 c3 c4 c5 : Fin 7)
    (h0 : f7EvalCoeffs c0 c1 c2 c3 c4 c5 ⟨0, by decide⟩ ≠ ⟨0, by decide⟩)
    (h1 : f7EvalCoeffs c0 c1 c2 c3 c4 c5 ⟨1, by decide⟩ = ⟨0, by decide⟩)
    (h3 : f7EvalCoeffs c0 c1 c2 c3 c4 c5 ⟨3, by decide⟩ = ⟨0, by decide⟩)
    (h4 : f7EvalCoeffs c0 c1 c2 c3 c4 c5 ⟨4, by decide⟩ = ⟨0, by decide⟩) :
    ((if c0.val != 0 then 1 else 0) + (if c1.val != 0 then 1 else 0) +
     (if c2.val != 0 then 1 else 0) + (if c3.val != 0 then 1 else 0) +
     (if c4.val != 0 then 1 else 0) + (if c5.val != 0 then 1 else 0)) >= 4 := by
  have e0 : (c0.val + c1.val + c2.val + c3.val + c4.val + c5.val) % 7 ≠ 0 := by
    intro hc; apply h0; apply Fin.ext; simpa [f7EvalCoeffs] using hc
  have e1 : (c0.val + 3 * c1.val + 2 * c2.val + 6 * c3.val + 4 * c4.val + 5 * c5.val) % 7 = 0 := by
    have := congrArg Fin.val h1; simpa [f7EvalCoeffs, Nat.mul_comm] using this
  have e3 : (c0.val + 6 * c1.val + c2.val + 6 * c3.val + c4.val + 6 * c5.val) % 7 = 0 := by
    have := congrArg Fin.val h3; simpa [f7EvalCoeffs, Nat.mul_comm] using this
  have e4 : (c0.val + 4 * c1.val + 2 * c2.val + c3.val + 4 * c4.val + 2 * c5.val) % 7 = 0 := by
    have := congrArg Fin.val h4; simpa [f7EvalCoeffs, Nat.mul_comm] using this
  have hE_sum : (c0.val + c2.val + c4.val) % 7 ≠ 0 := by omega
  have hO_sum : (c1.val + c3.val + c5.val) % 7 ≠ 0 := by omega
  have hE_rel : (2 * c0.val + 4 * c2.val + c4.val) % 7 = 0 := by omega
  have hO_rel : (6 * c1.val + 5 * c3.val + 3 * c5.val) % 7 = 0 := by omega
  have hE_cnt : (if c0.val != 0 then 1 else 0) + (if c2.val != 0 then 1 else 0) + (if c4.val != 0 then 1 else 0) >= 2 := by
    have hc0 := c0.isLt; have hc2 := c2.isLt; have hc4 := c4.isLt
    split <;> split <;> split <;> simp_all <;> omega
  have hO_cnt : (if c1.val != 0 then 1 else 0) + (if c3.val != 0 then 1 else 0) + (if c5.val != 0 then 1 else 0) >= 2 := by
    have hc1 := c1.isLt; have hc3 := c3.isLt; have hc5 := c5.isLt
    split <;> split <;> split <;> simp_all <;> omega
  omega

/-- Concrete tightness witness: D(X) = 1 + X + 3 X^2 + 3 X^3 over F_7 achieves t = 4 for S = {1, 3, 4}
    (verified directly on both `evalDeg5 f7IDom` and `f7EvalCoeffs`). -/
theorem z6_S134_f7_tight_witness_t4 :
    evalDeg5 f7IDom ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨3, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ f7IDom.one = ⟨1, by decide⟩ /\
    evalDeg5 f7IDom ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨3, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ f7Prim6Root.g = ⟨0, by decide⟩ /\
    evalDeg5 f7IDom ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨3, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ (f7IDom.mul f7Prim6Root.g (f7IDom.mul f7Prim6Root.g f7Prim6Root.g)) = ⟨0, by decide⟩ /\
    evalDeg5 f7IDom ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨3, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ (f7IDom.mul f7Prim6Root.g (f7IDom.mul f7Prim6Root.g (f7IDom.mul f7Prim6Root.g f7Prim6Root.g))) = ⟨0, by decide⟩ := by
  decide

/-- Theorem 5b (Abstract Spectral Extraction Step for Fixed-`phi_a` Model II MV Catalysis):
    Given ALREADY-DIAGONALIZED translation equations in an integral domain K
      (1) For all a != x and all u : U, eig u (v x) * phiHat a u = 0,
      (2) For all x, exists u : U, eig u (v x) * phiHat x u != 0
    (corresponding to a single fixed nonlinear phase/output function `phi_a` per index,
    i.e., `phi_{j,a} = c_j * phi_a`, after applying the Z_m^h DFT),
    extracts a pure linear (rank-1 character) frequency `u_lin : Idx -> U` of the SAME
    dimension h satisfying `eig (u_lin x) (v x) != 0` and `eig (u_lin a) (v x) = 0` (a != x). -/
theorem nonlinear_phase_fourier_collapse
    {Idx U V K : Type} (R : IDom K)
    (eig : U -> V -> K)
    (v : Idx -> V)
    (phiHat : Idx -> U -> K)
    (hoff : forall (a x : Idx), a ≠ x -> forall u : U, R.mul (eig u (v x)) (phiHat a u) = R.zero)
    (hdiag : forall x : Idx, Exists (fun u : U => R.mul (eig u (v x)) (phiHat x u) ≠ R.zero)) :
    Exists (fun u_lin : Idx -> U =>
      (forall x : Idx, eig (u_lin x) (v x) ≠ R.zero) /\
      (forall (a x : Idx), a ≠ x -> eig (u_lin a) (v x) = R.zero)) := by
  refine ⟨fun a => Classical.choose (hdiag a), ?_, ?_⟩
  · intro x hzero
    have hspec := Classical.choose_spec (hdiag x)
    rw [hzero, R.zero_mul] at hspec
    exact hspec rfl
  · intro a x hne
    have hspec := Classical.choose_spec (hdiag a)
    have hphi_nz : phiHat a (Classical.choose (hdiag a)) ≠ R.zero := by
      intro hz
      rw [hz, R.mul_zero] at hspec
      exact hspec rfl
    have hprod := hoff a x hne (Classical.choose (hdiag a))
    rcases R.no_zero_div (eig (Classical.choose (hdiag a)) (v x)) (phiHat a (Classical.choose (hdiag a))) hprod with he | hp
    · exact he
    · exact False.elim (hphi_nz hp)

end CatalyticZ6
