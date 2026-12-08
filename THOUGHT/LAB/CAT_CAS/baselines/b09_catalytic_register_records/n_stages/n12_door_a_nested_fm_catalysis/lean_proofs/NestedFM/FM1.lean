import NestedFM.Algebra

namespace NestedFM

/-- State of a 1-layer FM commutator over Z_m x R. -/
structure FM1State (R : Type) where
  r1 : Nat
  r2 : R
deriving DecidableEq

/-- Modular subtraction (a - b) mod m for Nat. -/
def modSub (m a b : Nat) : Nat :=
  (a + (m - b % m)) % m

theorem modSub_add_cancel {m a b : Nat} (ha : a < m) :
    modSub m ((a + b) % m) b = a := by
  have hm : m > 0 := Nat.lt_of_le_of_lt (Nat.zero_le a) ha
  unfold modSub
  rw [Nat.mod_add_mod]
  have hle : b % m ≤ m := Nat.le_of_lt (Nat.mod_lt b hm)
  have h1 : a + b + (m - b % m) = a + (m * (b / m) + b % m) + (m - b % m) := by
    rw [Nat.div_add_mod b m]
  rw [h1]
  have h2 : a + (m * (b / m) + b % m) + (m - b % m) = a + m * (b / m + 1) := by
    rw [Nat.mul_succ]
    omega
  rw [h2, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha]

/-- 7-step 1-Layer FM Commutator over Z_m x R with generator (g, gInv):
    1. R2 *= gInv^{R1}
    2. R1 += x  (mod m)  [Access #1]
    3. R2 *= g^{R1}
    4. R2 += c
    5. R2 *= gInv^{R1}
    6. R1 -= x  (mod m)  [Access #2]
    7. R2 *= g^{R1}
-/
def fm1Step {R : Type} [CRing R] (m : Nat) (g gInv c : R) (x : Nat) (st : FM1State R) :
    FM1State R × Nat :=
  let r2_1 := rmul st.r2 (rpow gInv st.r1)
  let r1_2 := (st.r1 + x) % m
  let r2_3 := rmul r2_1 (rpow g r1_2)
  let r2_4 := radd r2_3 c
  let r2_5 := rmul r2_4 (rpow gInv r1_2)
  let r1_6 := modSub m r1_2 x
  let r2_7 := rmul r2_5 (rpow g r1_6)
  (⟨r1_6, r2_7⟩, 2)

/-- Theorem 1 (1-Layer FM Commutator Exact Cleanliness):
    For ANY dirty (r1, r2) with r1 < m, ANY x, ANY constant c,
    if g * gInv = 1 and g^m = 1, then fm1Step restores r1 identically,
    updates r2 to r2 + c * gInv^x with ZERO dirty cross-terms, in 2 accesses! -/
theorem fm1_exact_clean {R : Type} [CRing R]
    {m : Nat} {g gInv : R}
    (hinv : rmul g gInv = rone)
    (hord : rpow g m = rone)
    (c : R) (x : Nat) (st : FM1State R) (hr1 : st.r1 < m) :
    fm1Step m g gInv c x st = (⟨st.r1, radd st.r2 (rmul c (rpow gInv x))⟩, 2) := by
  unfold fm1Step
  have hrest : modSub m ((st.r1 + x) % m) x = st.r1 := modSub_add_cancel hr1
  have hordInv : rpow gInv m = rone := rpow_inv_order hinv hord
  have hstep3 :
      rmul (rmul st.r2 (rpow gInv st.r1)) (rpow g ((st.r1 + x) % m)) = rmul st.r2 (rpow g x) := by
    rw [rpow_mod hord, rpow_add, rmul_assoc,
        ← rmul_assoc (rpow gInv st.r1) (rpow g st.r1) (rpow g x),
        rpow_inv_mul' hinv, rone_mul]
  have hstep7 :
      rmul (rmul (radd (rmul st.r2 (rpow g x)) c) (rpow gInv ((st.r1 + x) % m))) (rpow g st.r1) =
        radd st.r2 (rmul c (rpow gInv x)) := by
    rw [rpow_mod hordInv, rpow_add, rmul_assoc,
        rmul_assoc (rpow gInv st.r1) (rpow gInv x) (rpow g st.r1),
        rmul_comm (rpow gInv x) (rpow g st.r1),
        ← rmul_assoc (rpow gInv st.r1) (rpow g st.r1) (rpow gInv x),
        rpow_inv_mul' hinv, rone_mul]
    rw [right_distrib, rmul_assoc, rpow_inv_mul hinv, mul_one]
  simp only [hrest, hstep3, hstep7]

/-- Passive 1-layer FM program: O -= R2; FM1(+c); O += R2; FM1(-c) (4 accesses total). -/
def fm1Passive {R : Type} [CRing R] (m : Nat) (g gInv c : R) (x : Nat)
    (st : FM1State R) (o0 : R) : FM1State R × R × Nat :=
  let o1 := rsub o0 st.r2
  let (st1, a1) := fm1Step m g gInv c x st
  let o2 := radd o1 st1.r2
  let (st2, a2) := fm1Step m g gInv (rneg c) x st1
  (st2, o2, a1 + a2)

/-- Theorem 2 (1-Layer Passive Cleanliness):
    Restores BOTH r1 and r2 identically and computes O_final = O_init + c * gInv^x in 4 accesses. -/
theorem fm1_passive_clean {R : Type} [CRing R]
    {m : Nat} {g gInv : R}
    (hinv : rmul g gInv = rone)
    (hord : rpow g m = rone)
    (c : R) (x : Nat) (st : FM1State R) (hr1 : st.r1 < m) (o0 : R) :
    fm1Passive m g gInv c x st o0 = (st, radd o0 (rmul c (rpow gInv x)), 4) := by
  unfold fm1Passive
  rw [fm1_exact_clean hinv hord c x st hr1]
  dsimp only
  have hr1' : (⟨st.r1, radd st.r2 (rmul c (rpow gInv x))⟩ : FM1State R).r1 < m := hr1
  rw [fm1_exact_clean hinv hord (rneg c) x _ hr1']
  dsimp only
  have hst : (⟨st.r1, radd (radd st.r2 (rmul c (rpow gInv x))) (rmul (rneg c) (rpow gInv x))⟩ : FM1State R) = st := by
    cases st with
    | mk r1 r2 =>
      simp only [FM1State.mk.injEq, true_and]
      rw [neg_mul, radd_assoc, add_right_neg, add_zero]
  have ho : radd (rsub o0 st.r2) (radd st.r2 (rmul c (rpow gInv x))) =
      radd o0 (rmul c (rpow gInv x)) := by
    rw [← radd_assoc, sub_add_cancel]
  simp only [hst, ho]

/-- Signed bit embedding (-1)^b in any CRing: false -> 1, true -> -1. -/
def bitSign {R : Type} [CRing R] (b : Bool) : R :=
  if b then rneg rone else rone

theorem bitSign_mul_self {R : Type} [CRing R] (b : Bool) :
    rmul (bitSign (R := R) b) (bitSign (R := R) b) = rone := by
  cases b
  · simp [bitSign, rone_mul]
  · simp [bitSign, neg_mul, mul_neg, rone_mul, neg_neg]

theorem bitSign_xor {R : Type} [CRing R] (a b : Bool) :
    bitSign (R := R) (xor a b) = rmul (bitSign (R := R) a) (bitSign (R := R) b) := by
  cases a <;> cases b <;> simp [bitSign, mul_one, mul_neg, neg_neg]

/-- Vectorized binary 1-Layer FM on b bits (2 simultaneous block accesses to blk : Fin b -> Bool):
    Updates R2 i <- R2 i + c i * (-1)^{blk i}, restoring R1 identically! -/
def fm1VecBinary {R : Type} [CRing R] {b : Nat}
    (c : Fin b → R) (blk : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → R) :
    (Fin b → Bool) × (Fin b → R) × Nat :=
  let r2_1 := fun i => rmul (r2 i) (bitSign (r1 i))
  let r1_2 := fun i => xor (r1 i) (blk i)
  let r2_3 := fun i => rmul (r2_1 i) (bitSign (r1_2 i))
  let r2_4 := fun i => radd (r2_3 i) (c i)
  let r2_5 := fun i => rmul (r2_4 i) (bitSign (r1_2 i))
  let r1_6 := fun i => xor (r1_2 i) (blk i)
  let r2_7 := fun i => rmul (r2_5 i) (bitSign (r1_6 i))
  (r1_6, r2_7, 2)

/-- Theorem 3 (Vectorized Binary 1-Layer FM Exact Cleanliness):
    In 2 simultaneous block accesses to blk, restores R1 identically and shifts each R2 i
    by c i * (-1)^{blk i} with ZERO dirty cross-terms. -/
theorem fm1_vec_binary_exact {R : Type} [CRing R] {b : Nat}
    (c : Fin b → R) (blk : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → R) :
    fm1VecBinary c blk r1 r2 =
      (r1, fun i => radd (r2 i) (rmul (c i) (bitSign (blk i))), 2) := by
  unfold fm1VecBinary
  have hr1 : (fun i => xor (xor (r1 i) (blk i)) (blk i)) = r1 := by
    funext i
    cases r1 i <;> cases blk i <;> rfl
  have hr2 :
      (fun i =>
        rmul
          (rmul
            (radd (rmul (rmul (r2 i) (bitSign (r1 i))) (bitSign (xor (r1 i) (blk i)))) (c i))
            (bitSign (xor (r1 i) (blk i))))
          (bitSign (xor (xor (r1 i) (blk i)) (blk i)))) =
      (fun i => radd (r2 i) (rmul (c i) (bitSign (blk i)))) := by
    funext i
    have hx : xor (xor (r1 i) (blk i)) (blk i) = r1 i := by
      cases r1 i <;> cases blk i <;> rfl
    rw [hx]
    have hinner : rmul (rmul (r2 i) (bitSign (r1 i))) (bitSign (xor (r1 i) (blk i))) =
        rmul (r2 i) (bitSign (blk i)) := by
      rw [bitSign_xor, rmul_assoc,
          ← rmul_assoc (bitSign (r1 i)) (bitSign (r1 i)) (bitSign (blk i)),
          bitSign_mul_self, rone_mul]
    rw [hinner]
    rw [rmul_assoc, bitSign_xor,
        rmul_comm (bitSign (r1 i)) (bitSign (blk i)),
        rmul_assoc (bitSign (blk i)) (bitSign (r1 i)) (bitSign (r1 i)),
        bitSign_mul_self, mul_one]
    rw [right_distrib, rmul_assoc, bitSign_mul_self, mul_one]
  simp only [hr1, hr2]

/-- Negative Control Theorem A (t = 1 Impossibility):
    No 1-access program with arbitrary bijective work maps U0, U1 on Z_m x W (m >= 2)
    can catalytically restore the work state for all inputs x in Z_m. -/
theorem t1_clean_impossible {W : Type} {m : Nat} (hm : m ≥ 2)
    (U0 U1 : Nat × W → Nat × W)
    (hU1_inj : ∀ a b, U1 a = U1 b → a = b)
    (w0 : W)
    (hclean : ∀ (s : Nat × W) (x : Nat), x < m →
      let u := U0 s
      U1 ((u.1 + x) % m, u.2) = s) : False := by
  have h0 := hclean (0, w0) 0 (by omega)
  have h1 := hclean (0, w0) 1 (by omega)
  have heq : ((U0 (0, w0)).1 + 0) % m = ((U0 (0, w0)).1 + 1) % m := by
    have hpair := hU1_inj _ _ (h0.trans h1.symm)
    exact congrArg Prod.fst hpair
  let k := (U0 (0, w0)).1
  have h1m : 1 % m = 1 := Nat.mod_eq_of_lt (by omega)
  have hlt : k % m < m := Nat.mod_lt k (by omega)
  have heq' : k % m = (k % m + 1) % m := by
    calc
      k % m = (k + 0) % m := by rw [Nat.add_zero]
      _ = (k + 1) % m := heq
      _ = (k % m + 1 % m) % m := Nat.add_mod k 1 m
      _ = (k % m + 1) % m := by rw [h1m]
  by_cases hlast : k % m + 1 < m
  · rw [Nat.mod_eq_of_lt hlast] at heq'; omega
  · have hkm : k % m + 1 = m := by omega
    rw [hkm, Nat.mod_self] at heq'; omega

/-- Negative Control Theorem B (t = 2 Passive Homomorphism Barrier):
    Over any CRing (additive group), if a 2-point passive difference F1(s + A x) + F0(s) = P(x)
    holds for all dirty states s and inputs x (where A is additive), then P(x) - P(0) is an
    EXACT additive group homomorphism: P(x + y) - P(0) = (P(x) - P(0)) + (P(y) - P(0)). -/
theorem t2_passive_homomorphism_barrier {S X O : Type} [CRing O]
    (sadd : S → S → S) (sadd_assoc : ∀ a b c, sadd (sadd a b) c = sadd a (sadd b c))
    (xadd : X → X → X) (xzero : X)
    (A : X → S) (hA_zero : ∀ s, sadd s (A xzero) = s)
    (hA_add : ∀ x y, A (xadd x y) = sadd (A x) (A y))
    (F0 F1 : S → O) (P : X → O)
    (hclean : ∀ s x, radd (F0 s) (F1 (sadd s (A x))) = P x)
    (s0 : S) (x y : X) :
    rsub (P (xadd x y)) (P xzero) =
      radd (rsub (P x) (P xzero)) (rsub (P y) (P xzero)) := by
  have hdiff : ∀ s u, rsub (F1 (sadd s (A u))) (F1 s) = rsub (P u) (P xzero) := by
    intro s u
    have hu := hclean s u
    have h0 := hclean s xzero
    rw [hA_zero] at h0
    have h1 : rsub (radd (F0 s) (F1 (sadd s (A u)))) (radd (F0 s) (F1 s)) = rsub (P u) (P xzero) := by
      rw [hu, h0]
    rw [rsub, neg_add] at h1
    have hcancel : radd (radd (F0 s) (F1 (sadd s (A u)))) (radd (rneg (F0 s)) (rneg (F1 s))) =
        rsub (F1 (sadd s (A u))) (F1 s) := by
      rw [rsub]
      calc
        radd (radd (F0 s) (F1 (sadd s (A u)))) (radd (rneg (F0 s)) (rneg (F1 s)))
            = radd (radd (F0 s) (rneg (F0 s))) (radd (F1 (sadd s (A u))) (rneg (F1 s))) := by
              rw [radd_assoc, ← radd_assoc (F1 (sadd s (A u))) (rneg (F0 s)) (rneg (F1 s)),
                  radd_comm (F1 (sadd s (A u))) (rneg (F0 s)),
                  radd_assoc (rneg (F0 s)), ← radd_assoc]
        _ = radd rzero (radd (F1 (sadd s (A u))) (rneg (F1 s))) := by rw [add_right_neg]
        _ = radd (F1 (sadd s (A u))) (rneg (F1 s)) := rzero_add _
    rw [hcancel] at h1
    exact h1
  have hxy := hdiff s0 (xadd x y)
  have hx := hdiff s0 x
  have hy := hdiff (sadd s0 (A x)) y
  rw [hA_add, ← sadd_assoc] at hxy
  rw [← hxy, ← hx, ← hy]
  rw [rsub, rsub, rsub]
  calc
    radd (F1 (sadd (sadd s0 (A x)) (A y))) (rneg (F1 s0))
        = radd (radd (F1 (sadd s0 (A x))) (rneg (F1 (sadd s0 (A x)))))
               (radd (F1 (sadd (sadd s0 (A x)) (A y))) (rneg (F1 s0))) := by
          rw [add_right_neg, rzero_add]
    _ = radd (radd (F1 (sadd s0 (A x))) (rneg (F1 s0)))
             (radd (F1 (sadd (sadd s0 (A x)) (A y))) (rneg (F1 (sadd s0 (A x))))) := by
          rw [radd_comm (F1 (sadd (sadd s0 (A x)) (A y))) (rneg (F1 s0))]
          rw [radd_assoc, ← radd_assoc (rneg (F1 (sadd s0 (A x)))) (rneg (F1 s0)) _,
              radd_comm (rneg (F1 (sadd s0 (A x)))) (rneg (F1 s0)),
              radd_assoc (rneg (F1 s0)), ← radd_assoc,
              radd_comm (rneg (F1 (sadd s0 (A x)))) (F1 (sadd (sadd s0 (A x)) (A y)))]

end NestedFM
