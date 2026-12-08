import CatalyticSTCONN.ModArith

/-!
  CatalyticSTCONN.MatrixPower
  Formalizes:
    1. Matrix multiplication and powering over Nat, Int, and Zm m.
    2. Walk-Count Upper Bound: for Boolean B : Mat n Nat (n >= 1) and r >= 1,
       (B^r)[i, j] <= n^(r - 1).
    3. Zero-Cancellation Soundness Theorem: for any modulus p > n^(r - 1)
       (and scaled version p > scale * n^(r - 1)), (B^r)[i, j] mod p != 0 <-> (B^r)[i, j] > 0.
    4. Exact Recursive Boolean Powering Equivalence:
       recursiveBoolPow B r h i j = 1 <-> matPowNat B (r^h) i j > 0.
    5. Non-Commutative Matrix Finite Difference Identity over Int and Zm m:
       sum_{k=0}^r (-1)^{r-k} C(r, k) * (W + k * B)^r = r! * B^r!
-/

namespace CatalyticSTCONN

/-- n x n matrix over alpha. -/
abbrev Mat (n : Nat) (α : Type) := Fin n -> Fin n -> α

-- ---------------------------------------------------------------------------
-- 1. Nat Matrix Algebra & Walk-Count Upper Bound
-- ---------------------------------------------------------------------------

/-- Boolean matrix predicate: every entry is 0 or 1. -/
def IsBoolMat {n : Nat} (B : Mat n Nat) : Prop :=
  forall i j : Fin n, B i j <= 1

/-- Identity matrix over Nat. -/
def matIdNat (n : Nat) : Mat n Nat :=
  fun i j => if i = j then 1 else 0

/-- Reflexive lift I + A (Booleanized: 1 on diagonal or where A i j > 0). -/
def iPlusA {n : Nat} (A : Mat n Nat) : Mat n Nat :=
  fun i j => if i = j \/ A i j > 0 then 1 else 0

theorem isBoolMat_iPlusA {n : Nat} (A : Mat n Nat) : IsBoolMat (iPlusA A) := by
  intro i j
  dsimp only [iPlusA]
  split <;> omega

/-- Matrix multiplication over Nat. -/
def matMulNat {n : Nat} (A B : Mat n Nat) : Mat n Nat :=
  fun i j => sumNat n (fun k => if hk : k < n then A i ⟨k, hk⟩ * B ⟨k, hk⟩ j else 0)

/-- Matrix power B^r over Nat (B^0 = I, B^{r+1} = B^r * B). -/
def matPowNat {n : Nat} (B : Mat n Nat) : Nat -> Mat n Nat
  | 0 => matIdNat n
  | r + 1 => matMulNat (matPowNat B r) B

/-- Boolean threshold of a Nat matrix: 1 if entry > 0, else 0. -/
def boolThreshMat {n : Nat} (M : Mat n Nat) : Mat n Nat :=
  fun i j => if M i j > 0 then 1 else 0

theorem isBoolMat_boolThreshMat {n : Nat} (M : Mat n Nat) : IsBoolMat (boolThreshMat M) := by
  intro i j
  dsimp only [boolThreshMat]
  split <;> omega

/-- Recursive height-h r-ary Boolean matrix powering:
    B_0 = B, B_{t+1} = boolThreshMat (B_t ^ r). -/
def recursiveBoolPow {n : Nat} (B : Mat n Nat) (r : Nat) : Nat -> Mat n Nat
  | 0 => B
  | h + 1 => boolThreshMat (matPowNat (recursiveBoolPow B r h) r)

theorem isBoolMat_recursiveBoolPow {n : Nat} {B : Mat n Nat} (hB : IsBoolMat B) (r h : Nat) :
    IsBoolMat (recursiveBoolPow B r h) := by
  cases h with
  | zero => exact hB
  | succ h' => exact isBoolMat_boolThreshMat _

theorem matMulNat_one_left {n : Nat} (B : Mat n Nat) :
    matMulNat (matIdNat n) B = B := by
  funext i j
  dsimp only [matMulNat, matIdNat]
  -- Only k = i.val contributes 1 * B i j
  suffices h : forall m, m <= n ->
      sumNat m (fun k => if hk : k < n then (if i = ⟨k, hk⟩ then 1 else 0) * B ⟨k, hk⟩ j else 0)
      = if i.val < m then B i j else 0 by
    have h0 := h n (Nat.le_refl n)
    simp only [i.isLt, ↓reduceIte] at h0
    exact h0
  intro m hm
  induction m with
  | zero => simp [sumNat]
  | succ m ih =>
    simp only [sumNat, ih (by omega)]
    have hmlt : m < n := by omega
    simp only [hmlt, ↓reduceDIte]
    by_cases him : i.val = m
    · have hfeq : i = ⟨m, hmlt⟩ := Fin.ext him
      simp [hfeq]
    · have hne : i ≠ ⟨m, hmlt⟩ := fun heq => him (congrArg Fin.val heq)
      simp only [hne, ↓reduceIte, Nat.zero_mul, Nat.add_zero]
      by_cases hlt : i.val < m
      · have hlt2 : i.val < m + 1 := by omega
        simp [hlt, hlt2]
      · have hlt2 : ¬ (i.val < m + 1) := by omega
        simp [hlt, hlt2]

theorem matPowNat_one {n : Nat} (B : Mat n Nat) : matPowNat B 1 = B := by
  simp [matPowNat, matMulNat_one_left]

/-- Upper bound lemma: if A i j <= M and B is Boolean, then (A * B) i j <= n * M. -/
theorem matMulNat_le_of_bool {n : Nat} {A B : Mat n Nat} {M : Nat}
    (hA : forall i j, A i j <= M) (hB : IsBoolMat B) :
    forall i j : Fin n, matMulNat A B i j <= n * M := by
  intro i j
  dsimp only [matMulNat]
  have hle : sumNat n (fun k => if hk : k < n then A i ⟨k, hk⟩ * B ⟨k, hk⟩ j else 0)
      <= sumNat n (fun _ => M) := by
    apply sumNat_le
    intro k hk
    simp only [hk, ↓reduceDIte]
    have h1 : A i ⟨k, hk⟩ <= M := hA i ⟨k, hk⟩
    have h2 : B ⟨k, hk⟩ j <= 1 := hB ⟨k, hk⟩ j
    calc A i ⟨k, hk⟩ * B ⟨k, hk⟩ j
        <= M * 1 := Nat.mul_le_mul h1 h2
      _ = M := Nat.mul_one M
  rw [sumNat_const] at hle
  exact hle

/-- WALK-COUNT UPPER BOUND THEOREM:
    For any Boolean matrix B : Mat n Nat and any r >= 1:
    forall i j, (B^r)[i, j] <= n^(r - 1). -/
theorem matPowNat_bool_le {n : Nat} {B : Mat n Nat} (hB : IsBoolMat B)
    (r : Nat) (hr : 1 <= r) :
    forall i j : Fin n, matPowNat B r i j <= n ^ (r - 1) := by
  induction r with
  | zero => omega
  | succ r ih =>
    cases r with
    | zero =>
      intro i j
      rw [matPowNat_one]
      simpa using hB i j
    | succ r' =>
      intro i j
      have hprev := ih (by omega)
      have hmul := matMulNat_le_of_bool hprev hB i j
      change matMulNat (matPowNat B (r' + 1)) B i j <= n ^ (r' + 1)
      have hpow : n * n ^ r' = n ^ (r' + 1) := by
        rw [Nat.pow_succ, Nat.mul_comm]
      rw [← hpow]
      exact hmul

/-- ZERO-CANCELLATION SOUNDNESS THEOREM (Prompt Req. 2):
    For any Boolean matrix B : Mat n Nat, any r >= 1, and any modulus p > n^(r - 1):
    (B^r)[i, j] % p != 0 <-> (B^r)[i, j] > 0! -/
theorem zero_cancellation_soundness {n : Nat} {B : Mat n Nat} (hB : IsBoolMat B)
    (r : Nat) (hr : 1 <= r) (p : Nat) (hp : n ^ (r - 1) < p) :
    forall i j : Fin n, (matPowNat B r i j % p ≠ 0) <-> (matPowNat B r i j > 0) := by
  intro i j
  have hle : matPowNat B r i j <= n ^ (r - 1) := matPowNat_bool_le hB r hr i j
  have hlt : matPowNat B r i j < p := Nat.lt_of_le_of_lt hle hp
  rw [Nat.mod_eq_of_lt hlt]
  omega

/-- SCALED ZERO-CANCELLATION SOUNDNESS THEOREM (for power-of-2 modulus with r!-kept / 2^{v2}-kept!):
    For any Boolean matrix B, r >= 1, scale > 0, and p > scale * n^(r - 1):
    (scale * (B^r)[i, j]) % p != 0 <-> (B^r)[i, j] > 0! -/
theorem scaled_zero_cancellation_soundness {n : Nat} {B : Mat n Nat} (hB : IsBoolMat B)
    (r scale : Nat) (hr : 1 <= r) (hscale : 0 < scale) (p : Nat)
    (hp : scale * n ^ (r - 1) < p) :
    forall i j : Fin n, ((scale * matPowNat B r i j) % p ≠ 0) <-> (matPowNat B r i j > 0) := by
  intro i j
  have hle : matPowNat B r i j <= n ^ (r - 1) := matPowNat_bool_le hB r hr i j
  have hmul : scale * matPowNat B r i j <= scale * n ^ (r - 1) := Nat.mul_le_mul_left scale hle
  have hlt : scale * matPowNat B r i j < p := Nat.lt_of_le_of_lt hmul hp
  rw [Nat.mod_eq_of_lt hlt]
  constructor
  · intro hne
    by_cases hz : matPowNat B r i j = 0
    · rw [hz, Nat.mul_zero] at hne; exact absurd rfl hne
    · omega
  · intro hpos
    exact Nat.ne_of_gt (Nat.mul_pos hscale hpos)

-- ---------------------------------------------------------------------------
-- 2. Exact Boolean Reachability Equivalence of Recursive r-ary Powering
-- ---------------------------------------------------------------------------

theorem matMulNat_pos_iff {n : Nat} (A B : Mat n Nat) (i j : Fin n) :
    matMulNat A B i j > 0 <-> exists k : Fin n, A i k > 0 /\ B k j > 0 := by
  dsimp only [matMulNat]
  rw [sumNat_pos_iff]
  constructor
  · rintro ⟨k, hk, hpos⟩
    simp only [hk, ↓reduceDIte] at hpos
    have ha : A i ⟨k, hk⟩ > 0 := by
      by_cases h0 : A i ⟨k, hk⟩ = 0
      · rw [h0, Nat.zero_mul] at hpos; omega
      · omega
    have hb : B ⟨k, hk⟩ j > 0 := by
      by_cases h0 : B ⟨k, hk⟩ j = 0
      · rw [h0, Nat.mul_zero] at hpos; omega
      · omega
    exact ⟨⟨k, hk⟩, ha, hb⟩
  · rintro ⟨k, ha, hb⟩
    refine ⟨k.val, k.isLt, ?_⟩
    simp only [k.isLt, ↓reduceDIte]
    exact Nat.mul_pos ha hb

theorem matMulNat_support_congr {n : Nat} {A1 A2 B1 B2 : Mat n Nat}
    (hA : forall i j, A1 i j > 0 <-> A2 i j > 0)
    (hB : forall i j, B1 i j > 0 <-> B2 i j > 0) :
    forall i j, matMulNat A1 B1 i j > 0 <-> matMulNat A2 B2 i j > 0 := by
  intro i j
  rw [matMulNat_pos_iff, matMulNat_pos_iff]
  constructor
  · rintro ⟨k, ha, hb⟩; exact ⟨k, (hA i k).mp ha, (hB k j).mp hb⟩
  · rintro ⟨k, ha, hb⟩; exact ⟨k, (hA i k).mpr ha, (hB k j).mpr hb⟩

theorem matPowNat_add_pos_iff {n : Nat} (B : Mat n Nat) (a b : Nat) :
    forall i j, matPowNat B (a + b) i j > 0 <-> matMulNat (matPowNat B a) (matPowNat B b) i j > 0 := by
  induction b with
  | zero =>
    intro i j
    rw [Nat.add_zero]
    rw [matMulNat_pos_iff]
    constructor
    · intro h
      refine ⟨j, h, ?_⟩
      simp [matPowNat, matIdNat]
    · rintro ⟨k, ha, hk⟩
      simp only [matPowNat, matIdNat] at hk
      by_cases heq : k = j
      · subst heq; exact ha
      · simp [heq] at hk
  | succ b ih =>
    intro i j
    have hadd : a + (b + 1) = (a + b) + 1 := by omega
    rw [hadd]
    change matMulNat (matPowNat B (a + b)) B i j > 0 <->
           matMulNat (matPowNat B a) (matMulNat (matPowNat B b) B) i j > 0
    rw [matMulNat_pos_iff, matMulNat_pos_iff]
    constructor
    · rintro ⟨k, hab, hkj⟩
      have h1 := (ih i k).mp hab
      rw [matMulNat_pos_iff] at h1
      rcases h1 with ⟨m, ham, hmk⟩
      refine ⟨m, ham, ?_⟩
      rw [matMulNat_pos_iff]
      exact ⟨k, hmk, hkj⟩
    · rintro ⟨m, ham, hmj⟩
      rw [matMulNat_pos_iff] at hmj
      rcases hmj with ⟨k, hmk, hkj⟩
      refine ⟨k, ?_, hkj⟩
      apply (ih i k).mpr
      rw [matMulNat_pos_iff]
      exact ⟨m, ham, hmk⟩

theorem matPowNat_support_congr {n : Nat} {A B : Mat n Nat}
    (hAB : forall i j, A i j > 0 <-> B i j > 0) (r : Nat) :
    forall i j, matPowNat A r i j > 0 <-> matPowNat B r i j > 0 := by
  induction r with
  | zero => intro i j; rfl
  | succ r ih =>
    intro i j
    exact matMulNat_support_congr ih hAB i j

theorem matPowNat_mul_pos_iff {n : Nat} (B : Mat n Nat) (a b : Nat) :
    forall i j, matPowNat (matPowNat B a) b i j > 0 <-> matPowNat B (a * b) i j > 0 := by
  induction b with
  | zero =>
    intro i j
    simp [matPowNat]
  | succ b ih =>
    intro i j
    have hmul : a * (b + 1) = a * b + a := Nat.mul_succ a b
    rw [hmul]
    calc matPowNat (matPowNat B a) (b + 1) i j > 0
        <-> matMulNat (matPowNat (matPowNat B a) b) (matPowNat B a) i j > 0 := Iff.rfl
      _ <-> matMulNat (matPowNat B (a * b)) (matPowNat B a) i j > 0 :=
            matMulNat_support_congr ih (fun _ _ => Iff.rfl) i j
      _ <-> matPowNat B (a * b + a) i j > 0 := (matPowNat_add_pos_iff B (a * b) a i j).symm

/-- EXACT BOOLEAN MATRIX POWERING EQUIVALENCE THEOREM:
    For any Boolean matrix B, any r : Nat, and any height h : Nat:
    recursiveBoolPow B r h i j = 1 <-> matPowNat B (r^h) i j > 0! -/
theorem recursiveBoolPow_exact {n : Nat} {B : Mat n Nat} (hB : IsBoolMat B) (r h : Nat) :
    forall i j : Fin n, (recursiveBoolPow B r h i j = 1) <-> (matPowNat B (r ^ h) i j > 0) := by
  induction h with
  | zero =>
    intro i j
    simp only [recursiveBoolPow, Nat.pow_zero, matPowNat_one]
    have hle := hB i j
    omega
  | succ h ih =>
    intro i j
    simp only [recursiveBoolPow, boolThreshMat]
    have hsup : forall u v, recursiveBoolPow B r h u v > 0 <-> matPowNat B (r ^ h) u v > 0 := by
      intro u v
      have hle := isBoolMat_recursiveBoolPow hB r h u v
      have heq := ih u v
      omega
    have hpow_sup : matPowNat (recursiveBoolPow B r h) r i j > 0 <->
        matPowNat (matPowNat B (r ^ h)) r i j > 0 :=
      matPowNat_support_congr hsup r i j
    rw [matPowNat_mul_pos_iff] at hpow_sup
    have hpow_exp : r ^ h * r = r ^ (h + 1) := (Nat.pow_succ r h).symm
    rw [hpow_exp] at hpow_sup
    by_cases hpos : matPowNat (recursiveBoolPow B r h) r i j > 0
    · simp only [hpos, ↓reduceIte, true_iff]
      exact hpow_sup.mp hpos
    · simp only [hpos, ↓reduceIte]
      constructor
      · intro h01; omega
      · intro hrhs; exact absurd (hpow_sup.mpr hrhs) hpos

-- ---------------------------------------------------------------------------
-- 3. Non-Commutative Matrix Finite Difference Identity over Int & Zm m
-- ---------------------------------------------------------------------------

/-- Matrix addition over Int. -/
def matAddInt {n : Nat} (A B : Mat n Int) : Mat n Int :=
  fun i j => A i j + B i j

/-- Matrix scalar multiplication over Int. -/
def matSmulInt {n : Nat} (c : Int) (A : Mat n Int) : Mat n Int :=
  fun i j => c * A i j

/-- Matrix identity over Int. -/
def matIdInt (n : Nat) : Mat n Int :=
  fun i j => if i = j then 1 else 0

/-- Matrix multiplication over Int. -/
def matMulInt {n : Nat} (A B : Mat n Int) : Mat n Int :=
  fun i j => sumInt n (fun k => if hk : k < n then A i ⟨k, hk⟩ * B ⟨k, hk⟩ j else 0)

/-- Matrix power over Int. -/
def matPowInt {n : Nat} (A : Mat n Int) : Nat -> Mat n Int
  | 0 => matIdInt n
  | r + 1 => matMulInt (matPowInt A r) A

/-- Matrix zero over Int. -/
def matZeroInt (n : Nat) : Mat n Int := fun _ _ => 0

theorem matMulInt_add_right {n : Nat} (A B C : Mat n Int) (i j : Fin n) :
    matMulInt A (matAddInt B C) i j = matMulInt A B i j + matMulInt A C i j := by
  dsimp only [matMulInt, matAddInt]
  rw [← sumInt_add]
  apply sumInt_congr
  intro k hk
  simp only [hk, ↓reduceDIte, Int.mul_add]

theorem matMulInt_add_left {n : Nat} (A B C : Mat n Int) (i j : Fin n) :
    matMulInt (matAddInt A B) C i j = matMulInt A C i j + matMulInt B C i j := by
  dsimp only [matMulInt, matAddInt]
  rw [← sumInt_add]
  apply sumInt_congr
  intro k hk
  simp only [hk, ↓reduceDIte, Int.add_mul]

theorem matMulInt_smul_right {n : Nat} (A : Mat n Int) (c : Int) (B : Mat n Int) (i j : Fin n) :
    matMulInt A (matSmulInt c B) i j = c * matMulInt A B i j := by
  dsimp only [matMulInt, matSmulInt]
  rw [← sumInt_mul_left]
  apply sumInt_congr
  intro k hk
  simp only [hk, ↓reduceDIte]
  rw [← Int.mul_assoc, Int.mul_comm (A i ⟨k, hk⟩) c, Int.mul_assoc]

theorem matMulInt_smul_left {n : Nat} (c : Int) (A B : Mat n Int) (i j : Fin n) :
    matMulInt (matSmulInt c A) B i j = c * matMulInt A B i j := by
  dsimp only [matMulInt, matSmulInt]
  rw [← sumInt_mul_left]
  apply sumInt_congr
  intro k hk
  simp only [hk, ↓reduceDIte, Int.mul_assoc]

/-- Non-commutative binomial expansion coefficients M_d(W, B) of degree d in B:
    (W + x * B)^r = sum_{d=0}^r x^d * M_d(r, W, B), with M_r(r, W, B) = B^r! -/
def matBinomCoeff {n : Nat} (W B : Mat n Int) : Nat -> Nat -> Mat n Int
  | 0, 0 => matIdInt n
  | 0, _ + 1 => matZeroInt n
  | r + 1, 0 => matMulInt (matBinomCoeff W B r 0) W
  | r + 1, d + 1 => matAddInt (matMulInt (matBinomCoeff W B r (d + 1)) W)
                              (matMulInt (matBinomCoeff W B r d) B)

theorem matBinomCoeff_gt_zero {n : Nat} (W B : Mat n Int) (r d : Nat) (h : r < d) :
    forall i j, matBinomCoeff W B r d i j = 0 := by
  induction r generalizing d with
  | zero =>
    cases d with
    | zero => omega
    | succ d' => intro i j; rfl
  | succ r ih =>
    cases d with
    | zero => omega
    | succ d' =>
      intro i j
      simp only [matBinomCoeff, matAddInt, matMulInt]
      have h1 : sumInt n (fun k => if hk : k < n then matBinomCoeff W B r (d' + 1) i ⟨k, hk⟩ * W ⟨k, hk⟩ j else 0) = 0 := by
        rw [← sumInt_zero n]
        apply sumInt_congr
        intro k hk
        simp only [hk, ↓reduceDIte, ih (d' + 1) (by omega) i ⟨k, hk⟩, Int.zero_mul]
      have h2 : sumInt n (fun k => if hk : k < n then matBinomCoeff W B r d' i ⟨k, hk⟩ * B ⟨k, hk⟩ j else 0) = 0 := by
        rw [← sumInt_zero n]
        apply sumInt_congr
        intro k hk
        simp only [hk, ↓reduceDIte, ih d' (by omega) i ⟨k, hk⟩, Int.zero_mul]
      rw [h1, h2]
      rfl

theorem matBinomCoeff_top {n : Nat} (W B : Mat n Int) (r : Nat) :
    matBinomCoeff W B r r = matPowInt B r := by
  induction r with
  | zero => rfl
  | succ r ih =>
    funext i j
    simp only [matBinomCoeff, matPowInt, matAddInt]
    have hzero : matMulInt (matBinomCoeff W B r (r + 1)) W i j = 0 := by
      dsimp only [matMulInt]
      rw [← sumInt_zero n]
      apply sumInt_congr
      intro k hk
      simp only [hk, ↓reduceDIte, matBinomCoeff_gt_zero W B r (r + 1) (by omega) i ⟨k, hk⟩, Int.zero_mul]
    rw [hzero, Int.zero_add, ih]

/-- Non-commutative polynomial expansion of (W + x * B)^r in powers of scalar x : Int! -/
theorem matPowInt_linear_expansion {n : Nat} (W B : Mat n Int) (r : Nat) (x : Int) :
    forall i j : Fin n,
      matPowInt (matAddInt W (matSmulInt x B)) r i j =
      sumInt (r + 1) (fun d => x ^ d * matBinomCoeff W B r d i j) := by
  induction r with
  | zero =>
    intro i j
    simp [matPowInt, sumInt, matBinomCoeff]
  | succ r ih =>
    intro i j
    change matMulInt (matPowInt (matAddInt W (matSmulInt x B)) r) (matAddInt W (matSmulInt x B)) i j = _
    rw [matMulInt_add_right, matMulInt_smul_right]
    have hmul_sum : forall (M : Mat n Int),
        matMulInt (matPowInt (matAddInt W (matSmulInt x B)) r) M i j =
        sumInt (r + 1) (fun d => x ^ d * matMulInt (matBinomCoeff W B r d) M i j) := by
      intro M
      dsimp only [matMulInt]
      have hsub :
          sumInt n (fun k => if hk : k < n then
            matPowInt (matAddInt W (matSmulInt x B)) r i ⟨k, hk⟩ * M ⟨k, hk⟩ j else 0) =
          sumInt n (fun k => sumInt (r + 1) (fun d =>
            if hk : k < n then x ^ d * (matBinomCoeff W B r d i ⟨k, hk⟩ * M ⟨k, hk⟩ j) else 0)) := by
        apply sumInt_congr
        intro k hk
        simp only [hk, ↓reduceDIte, ih i ⟨k, hk⟩, ← sumInt_mul_right]
        apply sumInt_congr
        intro d _
        rw [Int.mul_assoc]
      rw [hsub, sumInt_comm]
      apply sumInt_congr
      intro d _
      rw [← sumInt_mul_left]
      apply sumInt_congr
      intro k hk
      simp only [hk, ↓reduceDIte]
    rw [hmul_sum W, hmul_sum B, ← sumInt_mul_left]
    -- Re-index second sum and combine with first sum
    have hshift :
        sumInt (r + 1) (fun d => x * (x ^ d * matMulInt (matBinomCoeff W B r d) B i j)) =
        sumInt (r + 1) (fun d => x ^ (d + 1) * matMulInt (matBinomCoeff W B r d) B i j) := by
      apply sumInt_congr
      intro d _
      rw [← Int.mul_assoc, Int.mul_comm x (x ^ d), ← Int.pow_succ]
    rw [hshift]
    have hpull_rhs :
        sumInt (r + 2) (fun d => x ^ d * matBinomCoeff W B (r + 1) d i j) =
        x ^ 0 * matBinomCoeff W B (r + 1) 0 i j +
        sumInt r (fun d => x ^ (d + 1) * matBinomCoeff W B (r + 1) (d + 1) i j) +
        x ^ (r + 1) * matBinomCoeff W B (r + 1) (r + 1) i j := by
      change sumInt (r + 1) (fun d => x ^ d * matBinomCoeff W B (r + 1) d i j) +
          x ^ (r + 1) * matBinomCoeff W B (r + 1) (r + 1) i j = _
      rw [sumInt_succ_head r (fun d => x ^ d * matBinomCoeff W B (r + 1) d i j)]
    have hpull_w :
        sumInt (r + 1) (fun d => x ^ d * matMulInt (matBinomCoeff W B r d) W i j) =
        x ^ 0 * matMulInt (matBinomCoeff W B r 0) W i j +
        sumInt r (fun d => x ^ (d + 1) * matMulInt (matBinomCoeff W B r (d + 1)) W i j) :=
      sumInt_succ_head r (fun d => x ^ d * matMulInt (matBinomCoeff W B r d) W i j)
    have hsplit_b :
        sumInt (r + 1) (fun d => x ^ (d + 1) * matMulInt (matBinomCoeff W B r d) B i j) =
        sumInt r (fun d => x ^ (d + 1) * matMulInt (matBinomCoeff W B r d) B i j) +
        x ^ (r + 1) * matMulInt (matBinomCoeff W B r r) B i j := rfl
    rw [hpull_rhs, hpull_w, hsplit_b]
    have hmid :
        sumInt r (fun d => x ^ (d + 1) * matMulInt (matBinomCoeff W B r (d + 1)) W i j) +
        sumInt r (fun d => x ^ (d + 1) * matMulInt (matBinomCoeff W B r d) B i j) =
        sumInt r (fun d => x ^ (d + 1) * matBinomCoeff W B (r + 1) (d + 1) i j) := by
      rw [← sumInt_add]
      apply sumInt_congr
      intro d _
      simp only [matBinomCoeff, matAddInt, Int.mul_add]
    have htop_term : matBinomCoeff W B (r + 1) (r + 1) i j = matMulInt (matBinomCoeff W B r r) B i j := by
      simp only [matBinomCoeff, matAddInt]
      have hzero : matMulInt (matBinomCoeff W B r (r + 1)) W i j = 0 := by
        dsimp only [matMulInt]
        rw [← sumInt_zero n]
        apply sumInt_congr
        intro k hk
        simp only [hk, ↓reduceDIte, matBinomCoeff_gt_zero W B r (r + 1) (by omega) i ⟨k, hk⟩, Int.zero_mul]
      rw [hzero, Int.zero_add]
    have hzero_term : matBinomCoeff W B (r + 1) 0 i j = matMulInt (matBinomCoeff W B r 0) W i j := rfl
    rw [htop_term, hzero_term]
    omega

/-- MAIN NON-COMMUTATIVE MATRIX FINITE DIFFERENCE IDENTITY OVER INT:
    For ANY n, r : Nat and ANY (possibly non-commuting!) matrices W, B : Mat n Int:
      sum_{k=0}^r (-1)^{r-k} * C(r, k) * (W + k * B)^r = r! * B^r! -/
theorem matrix_finite_diff_int {n : Nat} (W B : Mat n Int) (r : Nat) :
    forall i j : Fin n,
      sumInt (r + 1) (fun k =>
        altSign (r - k) * (choose r k : Int) *
        matPowInt (matAddInt W (matSmulInt (k : Int) B)) r i j) =
      (fact r : Int) * matPowInt B r i j := by
  intro i j
  have hexp :
      sumInt (r + 1) (fun k =>
        altSign (r - k) * (choose r k : Int) *
        matPowInt (matAddInt W (matSmulInt (k : Int) B)) r i j) =
      sumInt (r + 1) (fun k =>
        sumInt (r + 1) (fun d =>
          (altSign (r - k) * (choose r k : Int) * (k : Int) ^ d) * matBinomCoeff W B r d i j)) := by
    apply sumInt_congr
    intro k _
    rw [matPowInt_linear_expansion W B r (k : Int) i j, ← sumInt_mul_left]
    apply sumInt_congr
    intro d _
    rw [← Int.mul_assoc]
  rw [hexp, sumInt_comm]
  have hcollapse :
      sumInt (r + 1) (fun d =>
        sumInt (r + 1) (fun k =>
          (altSign (r - k) * (choose r k : Int) * (k : Int) ^ d) * matBinomCoeff W B r d i j)) =
      sumInt (r + 1) (fun d =>
        (if d = r then (fact r : Int) else 0) * matBinomCoeff W B r d i j) := by
    apply sumInt_congr
    intro d hd
    rw [sumInt_mul_right, scalar_finite_diff_identity r d (by omega)]
  rw [hcollapse]
  change sumInt r (fun d => (if d = r then (fact r : Int) else 0) * matBinomCoeff W B r d i j) +
      (if r = r then (fact r : Int) else 0) * matBinomCoeff W B r r i j = _
  have hlow : sumInt r (fun d => (if d = r then (fact r : Int) else 0) * matBinomCoeff W B r d i j) = 0 := by
    have h1 : sumInt r (fun d => (if d = r then (fact r : Int) else 0) * matBinomCoeff W B r d i j) =
        sumInt r (fun _ => 0) := by
      apply sumInt_congr
      intro d hd
      have hne : d ≠ r := by omega
      simp [hne]
    rw [h1, sumInt_zero]
  rw [hlow, Int.zero_add]
  simp only [↓reduceIte, matBinomCoeff_top]

-- ---------------------------------------------------------------------------
-- 4. Modular Projection (Zm m) of Matrix Finite Difference Identity
-- ---------------------------------------------------------------------------

/-- Matrix addition over Zm m. -/
def matAddZm {n m : Nat} (A B : Mat n (Zm m)) : Mat n (Zm m) :=
  fun i j => zadd (A i j) (B i j)

/-- Matrix scalar multiplication over Zm m. -/
def matSmulZm {n m : Nat} (c : Zm m) (A : Mat n (Zm m)) : Mat n (Zm m) :=
  fun i j => zmul c (A i j)

/-- Matrix identity over Zm m. -/
def matIdZm {m : Nat} (hm : 0 < m) (n : Nat) : Mat n (Zm m) :=
  fun i j => if i = j then zofNat hm 1 else zzero hm

/-- Matrix multiplication over Zm m. -/
def matMulZm {n m : Nat} (hm : 0 < m) (A B : Mat n (Zm m)) : Mat n (Zm m) :=
  fun i j => sumZm hm n (fun k => if hk : k < n then zmul (A i ⟨k, hk⟩) (B ⟨k, hk⟩ j) else zzero hm)

/-- Matrix power over Zm m. -/
def matPowZm {n m : Nat} (hm : 0 < m) (A : Mat n (Zm m)) : Nat -> Mat n (Zm m)
  | 0 => matIdZm hm n
  | r + 1 => matMulZm hm (matPowZm hm A r) A

/-- Lift Zm m matrix to Int matrix via entry values. -/
def matZmToInt {n m : Nat} (A : Mat n (Zm m)) : Mat n Int :=
  fun i j => (A i j).val

/-- Project Int matrix to Zm m matrix. -/
def matIntToZm {n m : Nat} (hm : 0 < m) (A : Mat n Int) : Mat n (Zm m) :=
  fun i j => zofInt hm (A i j)

/-- Project Nat matrix to Zm m matrix. -/
def matNatToZm {n m : Nat} (hm : 0 < m) (A : Mat n Nat) : Mat n (Zm m) :=
  fun i j => zofNat hm (A i j)

theorem matIntToZm_matAddInt {n m : Nat} (hm : 0 < m) (A B : Mat n Int) :
    matIntToZm hm (matAddInt A B) = matAddZm (matIntToZm hm A) (matIntToZm hm B) := by
  funext i j
  exact zofInt_add hm (A i j) (B i j)

theorem matIntToZm_matSmulInt {n m : Nat} (hm : 0 < m) (c : Int) (A : Mat n Int) :
    matIntToZm hm (matSmulInt c A) = matSmulZm (zofInt hm c) (matIntToZm hm A) := by
  funext i j
  exact zofInt_mul hm c (A i j)

theorem matIntToZm_matMulInt {n m : Nat} (hm : 0 < m) (A B : Mat n Int) :
    matIntToZm hm (matMulInt A B) = matMulZm hm (matIntToZm hm A) (matIntToZm hm B) := by
  funext i j
  dsimp only [matIntToZm, matMulInt, matMulZm]
  rw [zofInt_sumInt]
  apply sumZm_congr
  intro k hk
  simp only [hk, ↓reduceDIte, zofInt_mul]

theorem matIntToZm_matPowInt {n m : Nat} (hm : 0 < m) (A : Mat n Int) (r : Nat) :
    matIntToZm hm (matPowInt A r) = matPowZm hm (matIntToZm hm A) r := by
  induction r with
  | zero =>
    funext i j
    dsimp only [matIntToZm, matPowInt, matIdInt, matPowZm, matIdZm]
    by_cases hij : i = j
    · simp only [hij, ↓reduceIte]
      exact zofInt_ofNat hm 1
    · simp only [hij, ↓reduceIte]
      apply Fin.ext
      show ((0 : Int) % (m : Int)).toNat = 0
      simp
  | succ r ih =>
    simp only [matPowInt, matPowZm]
    rw [matIntToZm_matMulInt, ih]

theorem matIntToZm_matZmToInt {n m : Nat} (hm : 0 < m) (A : Mat n (Zm m)) :
    matIntToZm hm (matZmToInt A) = A := by
  funext i j
  dsimp only [matIntToZm, matZmToInt]
  rw [zofInt_ofNat]
  apply Fin.ext
  exact Nat.mod_eq_of_lt (A i j).isLt

theorem matNatToZm_matMulNat {n m : Nat} (hm : 0 < m) (A B : Mat n Nat) :
    matNatToZm hm (matMulNat A B) = matMulZm hm (matNatToZm hm A) (matNatToZm hm B) := by
  funext i j
  dsimp only [matNatToZm, matMulNat, matMulZm]
  suffices h : forall k, zofNat hm (sumNat k (fun idx => if hk : idx < n then A i ⟨idx, hk⟩ * B ⟨idx, hk⟩ j else 0)) =
      sumZm hm k (fun idx => if hk : idx < n then zmul (zofNat hm (A i ⟨idx, hk⟩)) (zofNat hm (B ⟨idx, hk⟩ j)) else zzero hm) from h n
  intro k
  induction k with
  | zero =>
    apply Fin.ext
    show 0 % m = 0
    simp
  | succ k ih =>
    simp only [sumNat, sumZm]
    rw [zofNat_add, ih]
    by_cases hk : k < n
    · simp only [hk, ↓reduceDIte, zofNat_mul]
    · simp only [hk, ↓reduceDIte]
      have h0 : zofNat hm 0 = zzero hm := by apply Fin.ext; show 0 % m = 0; simp
      rw [h0]

theorem matNatToZm_matPowNat {n m : Nat} (hm : 0 < m) (A : Mat n Nat) (r : Nat) :
    matNatToZm hm (matPowNat A r) = matPowZm hm (matNatToZm hm A) r := by
  induction r with
  | zero =>
    funext i j
    dsimp only [matNatToZm, matPowNat, matIdNat, matPowZm, matIdZm]
    by_cases hij : i = j
    · simp [hij]
    · simp only [hij, ↓reduceIte]
      apply Fin.ext
      show 0 % m = 0
      simp
  | succ r ih =>
    simp only [matPowNat, matPowZm]
    rw [matNatToZm_matMulNat, ih]

/-- MODULAR NON-COMMUTATIVE MATRIX FINITE DIFFERENCE IDENTITY OVER Zm m:
    For ANY modulus m > 0, ANY n, r : Nat, and ANY matrices W, B : Mat n (Zm m):
      sum_{k=0}^r (-1)^{r-k} C(r, k) * (W + k * B)^r = r! * B^r (mod m)! -/
theorem matrix_finite_diff_zm {n m : Nat} (hm : 0 < m) (W B : Mat n (Zm m)) (r : Nat) :
    forall i j : Fin n,
      sumZm hm (r + 1) (fun k =>
        zmul (zofInt hm (altSign (r - k) * (choose r k : Int)))
          (matPowZm hm (matAddZm W (matSmulZm (zofNat hm k) B)) r i j)) =
      zmul (zofNat hm (fact r)) (matPowZm hm B r i j) := by
  intro i j
  have hint := matrix_finite_diff_int (matZmToInt W) (matZmToInt B) r i j
  have hproj := congrArg (zofInt hm) hint
  rw [zofInt_sumInt, zofInt_mul, zofInt_ofNat] at hproj
  have hpowB : zofInt hm (matPowInt (matZmToInt B) r i j) = matPowZm hm B r i j := by
    have h := congrFun (congrFun (matIntToZm_matPowInt hm (matZmToInt B) r) i) j
    rw [matIntToZm_matZmToInt] at h
    exact h
  rw [hpowB] at hproj
  rw [← hproj]
  apply sumZm_congr
  intro k _
  have hpowW : zofInt hm (matPowInt (matAddInt (matZmToInt W) (matSmulInt (k : Int) (matZmToInt B))) r i j) =
      matPowZm hm (matAddZm W (matSmulZm (zofNat hm k) B)) r i j := by
    have h := congrFun (congrFun (matIntToZm_matPowInt hm
      (matAddInt (matZmToInt W) (matSmulInt (k : Int) (matZmToInt B))) r) i) j
    rw [matIntToZm_matAddInt, matIntToZm_matSmulInt,
        matIntToZm_matZmToInt, matIntToZm_matZmToInt, zofInt_ofNat] at h
    exact h
  rw [← hpowW, ← zofInt_mul]

end CatalyticSTCONN
