/-
  CatalyticZ6/GroupObs.lean
  Zero-Mathlib Lean 4.35.0 formalization of:
    1. Theorem 1: Universal t = 1 (single-call) impossibility over any finite group/ring.
    2. Elementary bijection invariance of finite sums on Fin M.
    3. Theorem 2: Average-Preservation Obstruction: |G| * P(x) = |G| * P(y) (mod q)
       for arbitrary G_ALL_BIJ passive additive programs.
    4. Corollary: Z_6^h -> F_7 passive additive catalytic programs compute ONLY constant
       functions for ALL h : Nat and ALL t : Nat.
-/

namespace CatalyticZ6

/-- Abstract group structure (no commutativity assumed). -/
structure Grp (G : Type) where
  one : G
  mul : G -> G -> G
  inv : G -> G
  mul_assoc : forall a b c : G, mul (mul a b) c = mul a (mul b c)
  mul_one : forall a : G, mul a one = a
  one_mul : forall a : G, mul one a = a
  mul_left_inv : forall a : G, mul (inv a) a = one

/-- Bijection structure with explicit two-sided inverse. -/
structure Bij (A : Type) where
  toFun : A -> A
  invFun : A -> A
  left_inv : forall x : A, invFun (toFun x) = x
  right_inv : forall y : A, toFun (invFun y) = y

/-- Theorem 1 (Universal t = 1 Single-Call Impossibility):
    If a single-call clean program over ANY group G with arbitrary bijections phi, psi
    satisfies psi (mul (phi r) (shift x)) = r for all r and x, with shift x0 = one,
    then shift x = one for EVERY x. -/
theorem t1_single_call_shift_trivial
    {G X : Type} (gr : Grp G) (phi psi : Bij G)
    (shift : X -> G) (x0 : X) (hx0 : shift x0 = gr.one)
    (hreset : forall (r : G) (x : X), psi.toFun (gr.mul (phi.toFun r) (shift x)) = r) :
    forall x : X, shift x = gr.one := by
  intro x
  have h1 : psi.toFun (gr.mul (phi.toFun gr.one) (shift x)) = gr.one := hreset gr.one x
  have h0 : psi.toFun (gr.mul (phi.toFun gr.one) gr.one) = gr.one := by
    have := hreset gr.one x0
    rw [hx0] at this
    exact this
  have heq : gr.mul (phi.toFun gr.one) (shift x) = gr.mul (phi.toFun gr.one) gr.one := by
    have a1 := congrArg psi.invFun h1
    have a0 := congrArg psi.invFun h0
    rw [psi.left_inv] at a1 a0
    rw [a1, a0]
  have hcancel := congrArg (gr.mul (gr.inv (phi.toFun gr.one))) heq
  rw [← gr.mul_assoc, ← gr.mul_assoc, gr.mul_left_inv, gr.one_mul, gr.one_mul] at hcancel
  exact hcancel

/-- Corollary: In any t = 1 passive program over any group G, the output P(x) is constant. -/
theorem t1_single_call_output_constant
    {G X A : Type} (gr : Grp G) (phi psi : Bij G)
    (shift : X -> G) (x0 : X) (hx0 : shift x0 = gr.one)
    (hreset : forall (r : G) (x : X), psi.toFun (gr.mul (phi.toFun r) (shift x)) = r)
    (comb : G -> G -> A) (P : X -> A)
    (hout : forall (r : G) (x : X), comb r (gr.mul (phi.toFun r) (shift x)) = P x) :
    forall x : X, P x = P x0 := by
  intro x
  have hs : shift x = gr.one := t1_single_call_shift_trivial gr phi psi shift x0 hx0 hreset x
  have h1 := hout gr.one x
  have h0 := hout gr.one x0
  rw [hs] at h1
  rw [hx0] at h0
  rw [← h1, h0]

/-- Finite sum of f : Fin M -> Nat over 0..M-1. -/
def finSum : (M : Nat) -> (Fin M -> Nat) -> Nat
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_const (M c : Nat) : finSum M (fun _ => c) = M * c := by
  induction M with
  | zero => simp [finSum]
  | succ n ih =>
    simp [finSum, ih, Nat.succ_mul]

theorem finSum_add (M : Nat) (f g : Fin M -> Nat) :
    finSum M (fun i => f i + g i) = finSum M f + finSum M g := by
  induction M with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih]
    omega

theorem finSum_congr (M : Nat) (f g : Fin M -> Nat) (h : forall i, f i = g i) :
    finSum M f = finSum M g := by
  induction M with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc), h]

theorem finSum_swap (M t : Nat) (f : Fin M -> Fin t -> Nat) :
    finSum M (fun r => finSum t (fun k => f r k)) =
    finSum t (fun k => finSum M (fun r => f r k)) := by
  induction M with
  | zero =>
    simp [finSum, finSum_const]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun r k => f r.castSucc k)]
    rw [← finSum_add]

theorem finSum_mod (M q : Nat) (f : Fin M -> Nat) :
    finSum M (fun i => f i % q) % q = finSum M f % q := by
  induction M with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [Nat.add_mod, ih (fun i => f i.castSucc), Nat.mod_mod, ← Nat.add_mod]

/-- Order-preserving injection Fin n -> Fin (n + 1) skipping k : Fin (n + 1). -/
def skipIdx {n : Nat} (k : Fin (n + 1)) (i : Fin n) : Fin (n + 1) :=
  if h : i.val < k.val then
    ⟨i.val, Nat.lt_trans h k.isLt⟩
  else
    ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩

theorem skipIdx_ne {n : Nat} (k : Fin (n + 1)) (i : Fin n) : skipIdx k i ≠ k := by
  intro heq
  unfold skipIdx at heq
  split at heq
  · rename_i hlt
    have hv : i.val = k.val := congrArg Fin.val heq
    omega
  · rename_i hge
    have hv : i.val + 1 = k.val := congrArg Fin.val heq
    omega

theorem skipIdx_inj {n : Nat} (k : Fin (n + 1)) {i j : Fin n}
    (h : skipIdx k i = skipIdx k j) : i = j := by
  unfold skipIdx at h
  split at h <;> split at h
  · exact Fin.ext (by simpa using congrArg Fin.val h)
  · have hv : i.val = j.val + 1 := congrArg Fin.val h
    omega
  · have hv : i.val + 1 = j.val := congrArg Fin.val h
    omega
  · have hv : i.val + 1 = j.val + 1 := congrArg Fin.val h
    exact Fin.ext (by omega)

/-- Partial inverse of skipIdx: for y != k, returns i : Fin n with skipIdx k i = y. -/
def unskipIdx {n : Nat} (k y : Fin (n + 1)) (hne : y ≠ k) : Fin n :=
  if h : y.val < k.val then
    ⟨y.val, by have := k.isLt; omega⟩
  else
    ⟨y.val - 1, by
      have hne_v : y.val ≠ k.val := fun hv => hne (Fin.ext hv)
      have := y.isLt
      have := k.isLt
      omega⟩

theorem skipIdx_unskipIdx {n : Nat} (k y : Fin (n + 1)) (hne : y ≠ k) :
    skipIdx k (unskipIdx k y hne) = y := by
  apply Fin.ext
  unfold unskipIdx skipIdx
  have hne_v : y.val ≠ k.val := fun hv => hne (Fin.ext hv)
  by_cases h : y.val < k.val
  · simp [h]
  · simp only [h, ↓reduceDIte]
    have hnot : ¬ (y.val - 1 < k.val) := by omega
    simp only [hnot, ↓reduceDIte]
    omega

theorem unskipIdx_skipIdx {n : Nat} (k : Fin (n + 1)) (i : Fin n) :
    unskipIdx k (skipIdx k i) (skipIdx_ne k i) = i := by
  apply skipIdx_inj k
  exact skipIdx_unskipIdx k (skipIdx k i) (skipIdx_ne k i)

/-- Pulling any element k : Fin (n + 1) out of finSum (n + 1) f. -/
theorem finSum_extract (n : Nat) (f : Fin (n + 1) -> Nat) (k : Fin (n + 1)) :
    finSum (n + 1) f = finSum n (fun i => f (skipIdx k i)) + f k := by
  induction n with
  | zero =>
    have hk : k = ⟨0, Nat.lt_succ_self 0⟩ := Fin.ext (by omega)
    subst hk
    simp [finSum]
  | succ m ih =>
    by_cases hlast : k.val = m + 1
    · have hk : k = ⟨m + 1, Nat.lt_succ_self (m + 1)⟩ := Fin.ext hlast
      subst hk
      rw [finSum]
      congr 1
      apply finSum_congr
      intro i
      congr 1
      apply Fin.ext
      have hlt : i.val < m + 1 := i.isLt
      simp [skipIdx, hlt, Fin.castSucc]
    · have hlt : k.val < m + 1 := by omega
      let k' : Fin (m + 1) := ⟨k.val, hlt⟩
      have hstep : finSum (m + 1) (fun i => f i.castSucc) =
          finSum m (fun i => f (skipIdx k' i).castSucc) + f k'.castSucc :=
        ih (fun i => f i.castSucc) k'
      have hkeq : k'.castSucc = k := Fin.ext rfl
      rw [hkeq] at hstep
      have h_lhs : finSum (m + 1 + 1) f =
          finSum (m + 1) (fun i => f i.castSucc) + f ⟨m + 1, Nat.lt_succ_self (m + 1)⟩ := rfl
      have h_rhs : finSum (m + 1) (fun i => f (skipIdx k i)) =
          finSum m (fun i => f (skipIdx k i.castSucc)) + f (skipIdx k ⟨m, Nat.lt_succ_self m⟩) := rfl
      rw [h_lhs, h_rhs, hstep]
      have hlast_skip : skipIdx k ⟨m, Nat.lt_succ_self m⟩ = ⟨m + 1, Nat.lt_succ_self (m + 1)⟩ := by
        unfold skipIdx
        have hnot : ¬ (m < k.val) := by omega
        simp [hnot]
      have hsub : finSum m (fun i => f (skipIdx k' i).castSucc) =
          finSum m (fun i => f (skipIdx k i.castSucc)) := by
        apply finSum_congr
        intro i
        congr 1
        apply Fin.ext
        by_cases hi : i.val < k.val
        · simp [skipIdx, k', hi, Fin.castSucc]
        · simp [skipIdx, k', hi, Fin.castSucc]
      rw [hsub, hlast_skip]
      omega

/-- Bijection invariance of finite sums on Fin M (zero Mathlib!). -/
theorem finSum_bij (M : Nat) (phi : Bij (Fin M)) (f : Fin M -> Nat) :
    finSum M (fun i => f (phi.toFun i)) = finSum M f := by
  induction M with
  | zero => rfl
  | succ n ih =>
    let last : Fin (n + 1) := ⟨n, Nat.lt_succ_self n⟩
    let k : Fin (n + 1) := phi.toFun last
    have hne_to : forall i : Fin n, phi.toFun i.castSucc ≠ k := by
      intro i heq
      have := congrArg phi.invFun heq
      rw [phi.left_inv, phi.left_inv] at this
      have hv : i.val = n := congrArg Fin.val this
      omega
    have hne_inv : forall j : Fin n, phi.invFun (skipIdx k j) ≠ last := by
      intro j heq
      have := congrArg phi.toFun heq
      rw [phi.right_inv] at this
      exact skipIdx_ne k j this
    let toF : Fin n -> Fin n := fun i => unskipIdx k (phi.toFun i.castSucc) (hne_to i)
    let invF : Fin n -> Fin n := fun j =>
      ⟨(phi.invFun (skipIdx k j)).val, by
        have hlt := (phi.invFun (skipIdx k j)).isLt
        have hne : (phi.invFun (skipIdx k j)).val ≠ n := fun hv => hne_inv j (Fin.ext hv)
        omega⟩
    let phi' : Bij (Fin n) := {
      toFun := toF
      invFun := invF
      left_inv := by
        intro i
        apply Fin.ext
        dsimp [toF, invF]
        rw [skipIdx_unskipIdx, phi.left_inv]
        rfl
      right_inv := by
        intro j
        apply skipIdx_inj k
        dsimp [toF, invF]
        rw [skipIdx_unskipIdx]
        exact phi.right_inv (skipIdx k j)
    }
    have hih := ih phi' (fun j => f (skipIdx k j))
    have hmatch : finSum n (fun i => f (phi.toFun i.castSucc)) =
        finSum n (fun i => f (skipIdx k (phi'.toFun i))) := by
      apply finSum_congr
      intro i
      dsimp [phi', toF]
      rw [skipIdx_unskipIdx]
    rw [finSum_extract n f k]
    simp only [finSum]
    rw [hmatch, hih]

/-- Theorem 2 (Average-Preservation Obstruction):
    In ANY reversible passive additive catalytic program over work space Fin M
    with passive output O in Z_q (arbitrary G_ALL_BIJ bijections phi k x and
    arbitrary output maps F k : Fin M -> Nat),
      (M * P x) % q = (M * P y) % q  for all x, y. -/
theorem average_preservation_mod
    {X : Type} (M q t : Nat)
    (F : Fin t -> Fin M -> Nat)
    (phi : Fin t -> X -> Bij (Fin M))
    (P : X -> Nat)
    (hprog : forall (x : X) (r : Fin M),
      finSum t (fun k => F k ((phi k x).toFun r)) % q = P x % q) :
    forall x y : X, (M * P x) % q = (M * P y) % q := by
  have hsum : forall x : X,
      (M * P x) % q = finSum t (fun k => finSum M (fun r => F k r)) % q := by
    intro x
    have h1 : finSum M (fun _ => P x % q) % q = (M * (P x % q)) % q := by
      rw [finSum_const]
    have h2 : (M * (P x % q)) % q = (M * P x) % q := by
      rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
    have h3 : finSum M (fun _ => P x % q) =
        finSum M (fun r => finSum t (fun k => F k ((phi k x).toFun r)) % q) := by
      apply finSum_congr
      intro r
      exact (hprog x r).symm
    rw [← h2, ← h1, h3, finSum_mod, finSum_swap]
    congr 1
    apply finSum_congr
    intro k
    exact finSum_bij M (phi k x) (F k)
  intro x y
  rw [hsum x, hsum y]

theorem six_pow_mod_7 (h : Nat) : 6 ^ h % 7 = 1 \/ 6 ^ h % 7 = 6 := by
  induction h with
  | zero => left; decide
  | succ n ih =>
    rw [Nat.pow_succ, Nat.mul_mod]
    rcases ih with h1 | h6
    · right; rw [h1]
    · left; rw [h6]

/-- Corollary 2 (Z_6^h -> F_7 Passive Additive Impossibility):
    For ALL h : Nat and ALL t : Nat, ANY reversible passive additive catalytic program
    over Z_6^h (M = 6^h) with output in F_7 (even in G_ALL_BIJ and even with nonlinear
    Matching Vector input encodings!) can ONLY compute constant functions mod 7. -/
theorem z6_pow_to_f7_constant
    {X : Type} (h t : Nat)
    (F : Fin t -> Fin (6 ^ h) -> Nat)
    (phi : Fin t -> X -> Bij (Fin (6 ^ h)))
    (P : X -> Nat)
    (hprog : forall (x : X) (r : Fin (6 ^ h)),
      finSum t (fun k => F k ((phi k x).toFun r)) % 7 = P x % 7) :
    forall x y : X, P x % 7 = P y % 7 := by
  intro x y
  have havg := average_preservation_mod (6 ^ h) 7 t F phi P hprog x y
  rw [Nat.mul_mod, Nat.mul_mod (6 ^ h) (P y)] at havg
  rcases six_pow_mod_7 h with h1 | h6
  · rw [h1] at havg
    omega
  · rw [h6] at havg
    omega

end CatalyticZ6
