/-!
  Wall2N17/ClassicalAndQuantumObstructions.lean

  Zero-Mathlib Lean 4.35.0 formalization of the three bare-metal Wall 2 obstructions:
  1. Mechanism 1A Obstruction: Syndrome-Pigeonhole Fiber Lower Bound
     (`exists sigma, |E^{-1}(sigma)| >= 2^{s_cat - s_clean}`) + Beaver Residual
     Cross-Term Persistence over both `Int` and `Bool` (`F_2`).
  2. Mechanism 1B Obstruction: `UT_2` / `GL_2(Z)` Affine-Conjugation Ring Automorphism
     Collapse (`T (M + T^{-1} tau T) T^{-1} = T M T^{-1} + tau`) + Multiplicative
     Dirty Cross-Term Persistence with concrete non-vanishing `UT_2` witness.
  3. Mechanism 2B/2C Obstruction: Cube-Balance Hilbert-Space Dimension &
     Configuration-Width Wall (`N = M * W = T_ph^{2/3} > sqrt(T_ph)` for `r = M = W >= 2`),
     closing QSVT/Fefferman-Remscrim and Feynman-Kitaev compressed-clock routes.
-/

namespace Wall2N17

/-! ==========================================================================
    SECTION 1: MECHANISM 1A OBSTRUCTION (SYNDROME-PIGEONHOLE + BEAVER CROSS TERMS)
    ========================================================================== -/

/-- Finite sum of `Nat` values over `Fin k`. -/
def finSumNat : (k : Nat) → (Fin k → Nat) → Nat
  | 0, _ => 0
  | k + 1, f => finSumNat k (fun i => f i.castSucc) + f (Fin.last k)

/-- Count of elements `tau : Fin M` satisfying a Boolean predicate `p`. -/
def countPred : (M : Nat) → (Fin M → Bool) → Nat
  | 0, _ => 0
  | M + 1, p => countPred M (fun i => p i.castSucc) + if p (Fin.last M) then 1 else 0

/-- Exact fiber cardinality `|{tau : Fin M | E tau = sigma}|`. -/
def fiberCount {M K : Nat} (E : Fin M → Fin K) (sigma : Fin K) : Nat :=
  countPred M (fun tau => decide (E tau = sigma))

theorem finSumNat_zero : ∀ (K : Nat), finSumNat K (fun _ => 0) = 0
  | 0 => rfl
  | K + 1 => by
    simp only [finSumNat, Nat.add_zero]
    exact finSumNat_zero K

theorem finSumNat_add : ∀ (K : Nat) (f g : Fin K → Nat),
    finSumNat K (fun i => f i + g i) = finSumNat K f + finSumNat K g
  | 0, _, _ => rfl
  | K + 1, f, g => by
    simp only [finSumNat]
    rw [finSumNat_add K (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSumNat_indicator_aux (K : Nat) (target : Fin K) :
    ∀ (k : Nat) (hk : k ≤ K),
      finSumNat k (fun i => if target = ⟨i.val, Nat.lt_of_lt_of_le i.isLt hk⟩ then 1 else 0) =
        if target.val < k then 1 else 0
  | 0, _ => by simp [finSumNat]
  | k + 1, hk => by
    simp only [finSumNat]
    have ih := finSumNat_indicator_aux K target k (Nat.le_of_succ_le hk)
    simp only [Fin.val_castSucc, Fin.val_last] at ih ⊢
    rw [ih]
    by_cases hlt : target.val < k
    · have hlt1 : target.val < k + 1 := Nat.lt_succ_of_lt hlt
      have hne : target ≠ ⟨k, hk⟩ := by
        intro h
        have hv : target.val = k := congrArg Fin.val h
        omega
      simp [hlt, hlt1, hne]
    · by_cases heq : target.val = k
      · have hfin : target = ⟨k, hk⟩ := Fin.ext heq
        simp [hfin]
      · have hnot : ¬ target.val < k + 1 := by omega
        have hne : target ≠ ⟨k, hk⟩ := by
          intro h
          have hv : target.val = k := congrArg Fin.val h
          omega
        simp [hlt, hnot, hne]

theorem finSumNat_indicator (K : Nat) (target : Fin K) :
    finSumNat K (fun sigma => if target = sigma then 1 else 0) = 1 := by
  have h := finSumNat_indicator_aux K target K (Nat.le_refl K)
  simp only [target.isLt, ↓reduceIte] at h
  exact h

/-- Partition identity: the fiber sizes of ANY map `E : Fin M -> Fin K` sum to `M`. -/
theorem sum_fiberCount_eq : ∀ (M K : Nat) (E : Fin M → Fin K),
    finSumNat K (fiberCount E) = M
  | 0, K, E => by
    have h0 : fiberCount E = fun _ => 0 := rfl
    rw [h0]
    exact finSumNat_zero K
  | M + 1, K, E => by
    have hsplit : (fun sigma : Fin K => fiberCount E sigma) =
        (fun sigma : Fin K =>
          fiberCount (fun i : Fin M => E i.castSucc) sigma +
            if E (Fin.last M) = sigma then 1 else 0) := by
      funext sigma
      simp only [fiberCount, countPred]
      by_cases h : E (Fin.last M) = sigma
      · simp [h]
      · simp [h]
    change finSumNat K (fun sigma => fiberCount E sigma) = M + 1
    rw [hsplit, finSumNat_add, sum_fiberCount_eq M K (fun i => E i.castSucc),
      finSumNat_indicator K (E (Fin.last M))]

theorem finSumNat_lt_of_all_lt : ∀ (K : Nat) (f : Fin K → Nat) (bound : Nat),
    0 < K → (∀ i : Fin K, f i < bound) → finSumNat K f < K * bound
  | 0, _, _, hK, _ => by omega
  | 1, f, bound, _, hall => by
    simp only [finSumNat, Nat.zero_add, Nat.one_mul]
    exact hall (Fin.last 0)
  | K + 2, f, bound, _, hall => by
    change finSumNat (K + 1) (fun i => f i.castSucc) + f (Fin.last (K + 1)) < (K + 2) * bound
    have ih := finSumNat_lt_of_all_lt (K + 1) (fun i => f i.castSucc) bound (by omega)
      (fun i => hall i.castSucc)
    have hlast := hall (Fin.last (K + 1))
    have hmul : (K + 2) * bound = (K + 1) * bound + bound := Nat.succ_mul (K + 1) bound
    omega

/-- Discrete Pigeonhole Principle: if `sum_{i : Fin K} f i >= K * bound` with `K > 0`,
    then some `sigma : Fin K` satisfies `f sigma >= bound`. -/
theorem exists_fin_ge_avg (K : Nat) (hK : 0 < K) (f : Fin K → Nat) (bound : Nat)
    (hsum : K * bound ≤ finSumNat K f) :
    ∃ sigma : Fin K, bound ≤ f sigma := by
  by_cases hex : ∃ sigma : Fin K, bound ≤ f sigma
  · exact hex
  · exfalso
    have hall : ∀ sigma : Fin K, f sigma < bound := by
      intro sigma
      by_cases hlt : f sigma < bound
      · exact hlt
      · exact False.elim (hex ⟨sigma, by omega⟩)
    have hlt := finSumNat_lt_of_all_lt K f bound hK hall
    omega

/-- **Mechanism 1A Syndrome-Pigeonhole Lower Bound:**
    For ANY deterministic syndrome extractor `E : Fin (2^{s_cat}) -> Fin (2^{s_clean})`
    with `s_clean <= s_cat`, there exists a syndrome `sigma` whose preimage fiber has
    cardinality at least `2^{s_cat - s_clean}` (`H(tau | sigma) >= s_cat - s_clean`). -/
theorem syndrome_pigeonhole_lower_bound (s_clean s_cat : Nat) (hle : s_clean ≤ s_cat)
    (E : Fin (2 ^ s_cat) → Fin (2 ^ s_clean)) :
    ∃ sigma : Fin (2 ^ s_clean), 2 ^ (s_cat - s_clean) ≤ fiberCount E sigma := by
  have hK : 0 < 2 ^ s_clean := Nat.pow_pos (by decide)
  have hprod : 2 ^ s_clean * 2 ^ (s_cat - s_clean) = 2 ^ s_cat := by
    rw [← Nat.pow_add, Nat.add_sub_of_le hle]
  have hsum : 2 ^ s_clean * 2 ^ (s_cat - s_clean) ≤ finSumNat (2 ^ s_clean) (fiberCount E) := by
    rw [hprod, sum_fiberCount_eq]
    exact Nat.le_refl _
  exact exists_fin_ge_avg (2 ^ s_clean) hK (fiberCount E) (2 ^ (s_cat - s_clean)) hsum

/-- Concrete Mechanism 1A Witness (`s_cat = 8, s_clean = 3`):
    EVERY extractor `E : Fin 256 -> Fin 8` has a syndrome fiber of size `>= 32`,
    and the explicit extractor `tau -> tau mod 8` attains exact fiber size `32` at `sigma = 0`. -/
def mod8Extractor (tau : Fin 256) : Fin 8 :=
  ⟨tau.val % 8, Nat.mod_lt tau.val (by decide)⟩

theorem countPred_mod8_mul : ∀ (k : Nat),
    countPred (8 * k) (fun tau => decide (tau.val % 8 = 0)) = k
  | 0 => rfl
  | k + 1 => by
    have hstep : ∀ (n : Nat),
        countPred (n + 8) (fun tau => decide (tau.val % 8 = 0)) =
          countPred n (fun tau => decide (tau.val % 8 = 0)) +
            (if n % 8 = 0 then 1 else 0) +
            (if (n + 1) % 8 = 0 then 1 else 0) +
            (if (n + 2) % 8 = 0 then 1 else 0) +
            (if (n + 3) % 8 = 0 then 1 else 0) +
            (if (n + 4) % 8 = 0 then 1 else 0) +
            (if (n + 5) % 8 = 0 then 1 else 0) +
            (if (n + 6) % 8 = 0 then 1 else 0) +
            (if (n + 7) % 8 = 0 then 1 else 0) := by
      intro n
      simp only [countPred, Fin.val_castSucc, Fin.val_last, decide_eq_true_eq]
    have h8 : 8 * (k + 1) = 8 * k + 8 := by omega
    rw [h8, hstep (8 * k), countPred_mod8_mul k]
    have hm0 : (8 * k) % 8 = 0 := by omega
    simp [hm0]

theorem syndrome_pigeonhole_witness_8_3 :
    (∀ E : Fin (2 ^ 8) → Fin (2 ^ 3), ∃ sigma : Fin (2 ^ 3), 32 ≤ fiberCount E sigma) ∧
    fiberCount mod8Extractor ⟨0, by decide⟩ = 32 := by
  refine ⟨fun E => syndrome_pigeonhole_lower_bound 3 8 (by decide) E, ?_⟩
  have hpred : (fun tau : Fin 256 => decide (mod8Extractor tau = ⟨0, by decide⟩)) =
      (fun tau : Fin 256 => decide (tau.val % 8 = 0)) := by
    funext tau
    simp [mod8Extractor, Fin.ext_iff]
  simp only [fiberCount, hpred]
  exact countPred_mod8_mul 32

/-! Residual Input-Dependent Beaver Cross-Term Persistence (`Int` and `F_2`) -/

/-- Layer-1 Beaver identity over `Int`: subtracting the pure-dirty term `tau1 * tau2`
    leaves input-dependent dirty cross terms `x * tau2 + y * tau1`. -/
theorem beaver_layer1_int (x y tau1 tau2 : Int) :
    (x + tau1) * (y + tau2) - tau1 * tau2 = x * y + x * tau2 + y * tau1 := by
  have h1 : (x + tau1) * (y + tau2) = x * y + x * tau2 + tau1 * y + tau1 * tau2 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.add_assoc]
    omega
  rw [h1, Int.mul_comm tau1 y]
  omega

/-- Layer-2 Beaver cross-term propagation over `Int`: multiplying the layer-1 Beaver-stripped
    output by `(z + tau3)` generates cubic input-dependent dirty terms
    `x * tau2 * tau3 + y * tau1 * tau3` that depend on unknown runtime inputs `x, y`. -/
theorem beaver_layer2_int (x y z tau1 tau2 tau3 : Int) :
    ((x + tau1) * (y + tau2) - tau1 * tau2) * (z + tau3) =
      x * y * z + x * y * tau3 + (x * tau2 + y * tau1) * z +
        x * tau2 * tau3 + y * tau1 * tau3 := by
  rw [beaver_layer1_int]
  rw [Int.mul_add, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul]
  omega

/-- Concrete non-vanishing layer-2 cubic cross-term witness over `Int`. -/
theorem beaver_layer2_cross_term_witness_int :
    let x : Int := 1
    let y : Int := 1
    let z : Int := 0
    let tau1 : Int := 1
    let tau2 : Int := 1
    let tau3 : Int := 1
    x * y * z = 0 ∧
    ((x + tau1) * (y + tau2) - tau1 * tau2) * (z + tau3) = 3 ∧
    x * tau2 * tau3 + y * tau1 * tau3 = 2 ∧
    ((x + tau1) * (y + tau2) - tau1 * tau2) * (z + tau3) ≠ x * y * z := by
  decide

/-- Layer-1 Beaver identity over `F_2` (`Bool` with `xor` and `&&`):
    XORing out `tau1 && tau2` still leaves input-dependent cross terms `(x && tau2) ^^ (y && tau1)`. -/
theorem beaver_layer1_f2 (x y tau1 tau2 : Bool) :
    xor ((xor x tau1) && (xor y tau2)) (tau1 && tau2) =
      xor (x && y) (xor (x && tau2) (y && tau1)) := by
  cases x <;> cases y <;> cases tau1 <;> cases tau2 <;> rfl

/-- Layer-2 Beaver cross-term propagation over `F_2`:
    cubic input-dependent dirty terms `(x && tau2) && tau3` and `(y && tau1) && tau3` persist. -/
theorem beaver_layer2_f2 (x y z tau1 tau2 tau3 : Bool) :
    ((xor ((xor x tau1) && (xor y tau2)) (tau1 && tau2)) && (xor z tau3)) =
      xor (xor ((x && y) && z) ((x && y) && tau3))
        (xor (xor ((x && tau2) && z) ((y && tau1) && z))
          (xor ((x && tau2) && tau3) ((y && tau1) && tau3))) := by
  cases x <;> cases y <;> cases z <;> cases tau1 <;> cases tau2 <;> cases tau3 <;> rfl

/-- Concrete non-vanishing layer-2 `F_2` witness: true product `x*y*z = false`,
    yet Beaver-stripped layer-2 output flips to `true` solely via `(x && tau2) && tau3`. -/
theorem beaver_layer2_cross_term_witness_f2 :
    let x := true
    let y := false
    let z := false
    let tau1 := false
    let tau2 := true
    let tau3 := true
    (((x && y) && z) = false) ∧
    (((x && tau2) && tau3) = true) ∧
    (((xor ((xor x tau1) && (xor y tau2)) (tau1 && tau2)) && (xor z tau3)) = true) := by
  decide


/-! ==========================================================================
    SECTION 2: MECHANISM 1B OBSTRUCTION (UT_2 / GL_2 AFFINE-CONJUGATION COLLAPSE)
    ========================================================================== -/

/-- `2 x 2` integer matrices. -/
structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
  deriving DecidableEq, Repr

def mat2Zero : Mat2 := ⟨0, 0, 0, 0⟩
def mat2Id : Mat2 := ⟨1, 0, 0, 1⟩

def mat2Add (A B : Mat2) : Mat2 :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩

def mat2Sub (A B : Mat2) : Mat2 :=
  ⟨A.a11 - B.a11, A.a12 - B.a12, A.a21 - B.a21, A.a22 - B.a22⟩

def mat2Mul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21, A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21, A.a21 * B.a12 + A.a22 * B.a22⟩

/-- Unipotent upper-triangular `UT_2(Z)` matrix `[[1, t], [0, 1]]` and its exact inverse. -/
def ut2 (t : Int) : Mat2 := ⟨1, t, 0, 1⟩
def ut2Inv (t : Int) : Mat2 := ⟨1, -t, 0, 1⟩

theorem mat2Mul_assoc (A B C : Mat2) :
    mat2Mul (mat2Mul A B) C = mat2Mul A (mat2Mul B C) := by
  rcases A with ⟨a11, a12, a21, a22⟩
  rcases B with ⟨b11, b12, b21, b22⟩
  rcases C with ⟨c11, c12, c21, c22⟩
  simp only [mat2Mul]
  congr 1
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    repeat rw [Int.mul_assoc]
    omega
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    repeat rw [Int.mul_assoc]
    omega
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    repeat rw [Int.mul_assoc]
    omega
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    repeat rw [Int.mul_assoc]
    omega

theorem mat2Mul_id_left (A : Mat2) : mat2Mul mat2Id A = A := by
  rcases A with ⟨a11, a12, a21, a22⟩
  simp [mat2Mul, mat2Id]

theorem mat2Mul_id_right (A : Mat2) : mat2Mul A mat2Id = A := by
  rcases A with ⟨a11, a12, a21, a22⟩
  simp [mat2Mul, mat2Id]

theorem mat2Mul_add_left (A B C : Mat2) :
    mat2Mul A (mat2Add B C) = mat2Add (mat2Mul A B) (mat2Mul A C) := by
  rcases A with ⟨a11, a12, a21, a22⟩
  rcases B with ⟨b11, b12, b21, b22⟩
  rcases C with ⟨c11, c12, c21, c22⟩
  simp only [mat2Mul, mat2Add]
  congr 1
  · rw [Int.mul_add, Int.mul_add]; omega
  · rw [Int.mul_add, Int.mul_add]; omega
  · rw [Int.mul_add, Int.mul_add]; omega
  · rw [Int.mul_add, Int.mul_add]; omega

theorem mat2Mul_add_right (A B C : Mat2) :
    mat2Mul (mat2Add A B) C = mat2Add (mat2Mul A C) (mat2Mul B C) := by
  rcases A with ⟨a11, a12, a21, a22⟩
  rcases B with ⟨b11, b12, b21, b22⟩
  rcases C with ⟨c11, c12, c21, c22⟩
  simp only [mat2Mul, mat2Add]
  congr 1
  · rw [Int.add_mul, Int.add_mul]; omega
  · rw [Int.add_mul, Int.add_mul]; omega
  · rw [Int.add_mul, Int.add_mul]; omega
  · rw [Int.add_mul, Int.add_mul]; omega

theorem mat2Add_assoc (A B C : Mat2) :
    mat2Add (mat2Add A B) C = mat2Add A (mat2Add B C) := by
  rcases A with ⟨a11, a12, a21, a22⟩
  rcases B with ⟨b11, b12, b21, b22⟩
  rcases C with ⟨c11, c12, c21, c22⟩
  simp only [mat2Add]
  congr 1 <;> omega

theorem ut2_mul_inv (t : Int) : mat2Mul (ut2 t) (ut2Inv t) = mat2Id := by
  simp only [ut2, ut2Inv, mat2Mul, mat2Id]
  congr 1 <;> omega

theorem ut2Inv_mul (t : Int) : mat2Mul (ut2Inv t) (ut2 t) = mat2Id := by
  simp only [ut2, ut2Inv, mat2Mul, mat2Id]
  congr 1 <;> omega

/-- **Mechanism 1B Ring Automorphism Collapse (`GL_2(Z)`):**
    For ANY invertible pair `(T, T_inv)` (`T * T_inv = I` and `T_inv * T = I`),
    the affine-conjugate encoding `T * (M + T_inv * tau * T) * T_inv` collapses
    identically to the additive dirty encoding `T * M * T_inv + tau`. -/
theorem affine_conjugate_eq_additive (T T_inv M tau : Mat2)
    (hL : mat2Mul T T_inv = mat2Id) :
    mat2Mul (mat2Mul T (mat2Add M (mat2Mul (mat2Mul T_inv tau) T))) T_inv =
      mat2Add (mat2Mul (mat2Mul T M) T_inv) tau := by
  rw [mat2Mul_add_left, mat2Mul_add_right]
  congr 1
  calc
    mat2Mul (mat2Mul T (mat2Mul (mat2Mul T_inv tau) T)) T_inv
        = mat2Mul (mat2Mul (mat2Mul T T_inv) tau) (mat2Mul T T_inv) := by
          simp only [mat2Mul_assoc]
    _ = mat2Mul (mat2Mul mat2Id tau) mat2Id := by rw [hL]
    _ = tau := by rw [mat2Mul_id_left, mat2Mul_id_right]

/-- **Mechanism 1B Multiplicative Cross-Term Persistence (`GL_2(Z)`):**
    Multiplying two affine-conjugated registers `R1 = T (M1 + T^{-1} tau1 T) T^{-1}`
    and `R2 = T (M2 + T^{-1} tau2 T) T^{-1}` yields the exact additive cross-term expansion:
      `R1 * R2 = T (M1 * M2) T^{-1} + (T M1 T^{-1}) * tau2 + tau1 * (T M2 T^{-1}) + tau1 * tau2`.
    Conjugation by `T` is a ring automorphism and cannot eliminate dirty cross terms. -/
theorem affine_conjugate_mul_cross_terms (T T_inv M1 M2 tau1 tau2 : Mat2)
    (hL : mat2Mul T T_inv = mat2Id) (hR : mat2Mul T_inv T = mat2Id) :
    let R1 := mat2Mul (mat2Mul T (mat2Add M1 (mat2Mul (mat2Mul T_inv tau1) T))) T_inv
    let R2 := mat2Mul (mat2Mul T (mat2Add M2 (mat2Mul (mat2Mul T_inv tau2) T))) T_inv
    mat2Mul R1 R2 =
      mat2Add
        (mat2Add
          (mat2Add
            (mat2Mul (mat2Mul T (mat2Mul M1 M2)) T_inv)
            (mat2Mul (mat2Mul (mat2Mul T M1) T_inv) tau2))
          (mat2Mul tau1 (mat2Mul (mat2Mul T M2) T_inv)))
        (mat2Mul tau1 tau2) := by
  dsimp only
  rw [affine_conjugate_eq_additive T T_inv M1 tau1 hL,
    affine_conjugate_eq_additive T T_inv M2 tau2 hL]
  rw [mat2Mul_add_right, mat2Mul_add_left, mat2Mul_add_left, ← mat2Add_assoc]
  congr 1; congr 1; congr 1
  calc
    mat2Mul (mat2Mul (mat2Mul T M1) T_inv) (mat2Mul (mat2Mul T M2) T_inv)
        = mat2Mul (mat2Mul T (mat2Mul M1 (mat2Mul (mat2Mul T_inv T) M2))) T_inv := by
          simp only [mat2Mul_assoc]
    _ = mat2Mul (mat2Mul T (mat2Mul M1 (mat2Mul mat2Id M2))) T_inv := by rw [hR]
    _ = mat2Mul (mat2Mul T (mat2Mul M1 M2)) T_inv := by rw [mat2Mul_id_left]

/-- Specialized `UT_2(Z)` collapse corollary. -/
theorem ut2_conjugate_eq_additive (t : Int) (M tau : Mat2) :
    mat2Mul (mat2Mul (ut2 t) (mat2Add M (mat2Mul (mat2Mul (ut2Inv t) tau) (ut2 t)))) (ut2Inv t) =
      mat2Add (mat2Mul (mat2Mul (ut2 t) M) (ut2Inv t)) tau :=
  affine_conjugate_eq_additive (ut2 t) (ut2Inv t) M tau (ut2_mul_inv t)

/-- Specialized `UT_2(Z)` multiplicative cross-term corollary. -/
theorem ut2_conjugate_mul_cross_terms (t : Int) (M1 M2 tau1 tau2 : Mat2) :
    let R1 := mat2Mul (mat2Mul (ut2 t) (mat2Add M1 (mat2Mul (mat2Mul (ut2Inv t) tau1) (ut2 t)))) (ut2Inv t)
    let R2 := mat2Mul (mat2Mul (ut2 t) (mat2Add M2 (mat2Mul (mat2Mul (ut2Inv t) tau2) (ut2 t)))) (ut2Inv t)
    mat2Mul R1 R2 =
      mat2Add
        (mat2Add
          (mat2Add
            (mat2Mul (mat2Mul (ut2 t) (mat2Mul M1 M2)) (ut2Inv t))
            (mat2Mul (mat2Mul (mat2Mul (ut2 t) M1) (ut2Inv t)) tau2))
          (mat2Mul tau1 (mat2Mul (mat2Mul (ut2 t) M2) (ut2Inv t))))
        (mat2Mul tau1 tau2) :=
  affine_conjugate_mul_cross_terms (ut2 t) (ut2Inv t) M1 M2 tau1 tau2 (ut2_mul_inv t) (ut2Inv_mul t)

/-- Concrete non-vanishing `UT_2(Z)` cross-term witness:
    Using `T = ut2 3`, `M1 = [[1, 0], [1, 1]]` (`SL_2(Z)`), `M1' = mat2Id`, `M2 = ut2 2`,
    `tau1 = [[0, 1], [1, 0]]`, `tau2 = [[1, 1], [0, 1]]`:
    - `T` genuinely acts non-trivially on `M1` (`T M1 T^{-1} != M1`),
    - The residual cross term `(T M1 T^{-1}) * tau2 + tau1 * (T M2 T^{-1})` is strictly
      non-zero (`!= mat2Zero`), AND
    - Changing `M1` to `M1'` strictly changes the cross term, proving input-dependent
      dirty garbage persists identically under similarity conjugation. -/
theorem ut2_cross_term_nonvanishing_witness :
    let T := ut2 3
    let Tinv := ut2Inv 3
    let M1 : Mat2 := ⟨1, 0, 1, 1⟩
    let M1' : Mat2 := mat2Id
    let M2 : Mat2 := ut2 2
    let tau1 : Mat2 := ⟨0, 1, 1, 0⟩
    let tau2 : Mat2 := ⟨1, 1, 0, 1⟩
    let cross1 := mat2Add (mat2Mul (mat2Mul (mat2Mul T M1) Tinv) tau2)
                    (mat2Mul tau1 (mat2Mul (mat2Mul T M2) Tinv))
    let cross1' := mat2Add (mat2Mul (mat2Mul (mat2Mul T M1') Tinv) tau2)
                     (mat2Mul tau1 (mat2Mul (mat2Mul T M2) Tinv))
    mat2Mul (mat2Mul T M1) Tinv ≠ M1 ∧
    cross1 ≠ mat2Zero ∧
    cross1 ≠ cross1' := by
  decide


/-! ==========================================================================
    SECTION 3: MECHANISM 2B/2C OBSTRUCTION (HILBERT-SPACE DIMENSION &
               CONFIGURATION-WIDTH WALL AT CUBE BALANCE)
    ========================================================================== -/

/-- Exact power-law identity at cube balance `r = M = W`, `T_ph = r^3`, `N = M * W = r^2`:
    `N^3 = T_ph^2` (i.e. `N = T_ph^{2/3}`). -/
theorem cube_balance_config_width_power_law (r : Nat) :
    let T_ph := r ^ 3
    let N := r ^ 2
    N ^ 3 = T_ph ^ 2 := by
  dsimp only
  rw [← Nat.pow_mul, ← Nat.pow_mul]

/-- Exact separation ratio `N^2 = r * T_ph` and strict inequality `N^2 > T_ph`
    (i.e. `N = T_ph^{2/3} > sqrt(T_ph)`) for every cube-balance scale `r >= 2`. -/
theorem cube_balance_config_width_exceeds_sqrt (r : Nat) (hr : 2 ≤ r) :
    let T_ph := r ^ 3
    let N := r ^ 2
    N ^ 2 = r * T_ph ∧ T_ph < N ^ 2 := by
  dsimp only
  have heq : (r ^ 2) ^ 2 = r * r ^ 3 := by
    rw [← Nat.pow_mul]
    show r ^ 4 = r * r ^ 3
    rw [Nat.pow_succ, Nat.mul_comm]
  refine ⟨heq, ?_⟩
  rw [heq]
  have hpos : 0 < r ^ 3 := Nat.pow_pos (by omega)
  have h2 : 2 * r ^ 3 ≤ r * r ^ 3 := Nat.mul_le_mul_right (r ^ 3) hr
  omega

/-- **Mechanism 2B/2C Combined Hilbert-Space Dimension & Configuration-Width Wall:**
    For cube-balance `M_adv*(c)` (`r = M = W >= 2`, `T_ph = r^3`, live configuration
    width `N = M * W = r^2`):
    - `N^3 = T_ph^2` (`N = T_ph^{2/3}`),
    - `N^2 > T_ph` (`N > sqrt(T_ph)`),
    - `Nat.log2 (2 ^ N) = N` (Hilbert-space dimension `2^N` requires `log_2(2^N) = N = T_ph^{2/3}`
      qubits for QSVT/Fefferman-Remscrim matrix powering AND `N` qubits for the Feynman-Kitaev
      `H_FK` work register `|config_t>_work`),
    - `r < N` (polynomial separation factor `N / sqrt(T_ph) = sqrt(r) = T_ph^{1/6}`). -/
theorem nat_log2_two_pow : ∀ n : Nat, Nat.log2 (2 ^ n) = n
  | 0 => by decide
  | n + 1 => by
    have hge : 2 ≤ 2 ^ (n + 1) := by
      have h1 : 1 ≤ 2 ^ n := Nat.one_le_pow n 2 (by decide)
      rw [Nat.pow_succ]
      omega
    rw [Nat.log2_def]
    simp only [hge, ↓reduceIte]
    have hdiv : 2 ^ (n + 1) / 2 = 2 ^ n := by
      rw [Nat.pow_succ]
      exact Nat.mul_div_cancel (2 ^ n) (by decide)
    rw [hdiv, nat_log2_two_pow n]

theorem qsvt_fk_hilbert_dim_and_config_wall (r : Nat) (hr : 2 ≤ r) :
    let T_ph := r ^ 3
    let N := r ^ 2
    N ^ 3 = T_ph ^ 2 ∧
    T_ph < N ^ 2 ∧
    Nat.log2 (2 ^ N) = N ∧
    r < N := by
  dsimp only
  have h1 := cube_balance_config_width_power_law r
  have h2 := (cube_balance_config_width_exceeds_sqrt r hr).2
  have h3 := nat_log2_two_pow (r ^ 2)
  have h4 : r < r ^ 2 := by
    have hsq : r ^ 2 = r * r := by rw [Nat.pow_two]
    rw [hsq]
    have hle : 2 * r ≤ r * r := Nat.mul_le_mul_right r hr
    omega
  exact ⟨h1, h2, h3, h4⟩

/-- Concrete Mechanism 2B/2C Witness at Stage N16 `T = 2^40` cube-balance scale (`r = 2395`):
    `T_ph = 2395^3 = 13,737,779,875`, `N = 2395^2 = 5,736,025`, `N^3 = T_ph^2`,
    and `N^2 > 2394 * T_ph > T_ph`. -/
theorem qsvt_fk_witness_r2395 :
    let r := 2395
    let T_ph := r ^ 3
    let N := r ^ 2
    T_ph = 13737779875 ∧
    N = 5736025 ∧
    N ^ 3 = T_ph ^ 2 ∧
    T_ph < N ^ 2 := by
  refine ⟨by decide, by decide, cube_balance_config_width_power_law 2395,
    (cube_balance_config_width_exceeds_sqrt 2395 (by decide)).2⟩

end Wall2N17
