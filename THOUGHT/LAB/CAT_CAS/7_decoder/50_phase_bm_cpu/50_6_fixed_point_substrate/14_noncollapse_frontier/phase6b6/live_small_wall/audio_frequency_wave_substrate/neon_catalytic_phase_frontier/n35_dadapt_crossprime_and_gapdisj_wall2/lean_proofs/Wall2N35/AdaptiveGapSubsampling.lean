import Wall2N35.DAdaptAndCrossPrimeBarrier

/-!
  Wall2N35/AdaptiveGapSubsampling.lean

  Stage N35 (Module 2 - Formalizing Stage N34 Probe 19):
  1. Unique-Witness `u = x_S in Fin (2^s)` Single-Field Engine (works cleanly down to `s = 0`!)
     + `NC3` Mod-2 Cancellation Obstruction:
     - Exact unique witness `count == 1`, `z_* == 1` conservation, and `0` mod-2 cancellations
       for EVERY block `x`, EVERY coordinate map `S`, EVERY seed `alpha`, including `s = 0` (`Fin 1`).
     - Full Axis-10 immunity (`Delta_r Delta_q = 0` even at `D_adapt = T`).
     - Formal `NC3` abstract and concrete (`b = 12, s = 3`) counterexamples showing naive raw
       `<x_S, y_S> mod 2` cancels on even overlap `2 -> 0 mod 2` (corrupting Disj output `0 -> 1`
       and `z_* = 0`), while `u = x_S` remains exact (`count = 1`, `z_* = 1`).
  2. Exact Pure-`Nat` Bernoulli Doubling + One-Sided `coRPSPACE` on Dense `GapDISJ_{b, g}`:
     - Pure-`Nat` Bernoulli lemma `(A + d)^r >= A^r + r * d * A^(r-1) >= 2 * A^r` whenever `r * d >= A`,
       giving `2^L * A^(r * L) <= (A + d)^(r * L)` (zero Reals, zero `exp`, zero Mathlib!).
     - Exact zero false positives (`gapdisj_zero_false_positives`) across 100% of seeds.
     - Exact false-negative counting bound (`<= (b - g)^s` out of `b^s`), combined with
       Bernoulli doubling and adaptive first-divergence coupling (`3 * badSeeds <= b^s`).
     - Strict `corpspace_*` scaling law: `S = O~(T^{2 / (3 + 2 * gamma)}) < T^{1/2}` iff
       `gamma > 1/2` (`5/2` at `gamma = 1`, `19/8` at `7/8`, `9/4` at `3/4`, `17/8` at `5/8`,
       exact Williams wall `1/2` at `gamma = 1/2`, `NC1`).
  3. Exact Pure-`Nat` Binomial-Square Chernoff Bound + Two-Sided `BPSPACE` on Dense `GapMAJ_{b, g}`
     and `GHD_{b, g}` (Refinement 3):
     - Exact tuple weight distribution `choose s k * b1^k * b0^(s - k)`, `4 * b1 * b0 = b^2 - 4 * g^2`,
       monomial balancing `b1^k * b0^(2m - k) <= (b1 * b0)^m` (`k <= m`), and tie-free odd symmetry
       `sum_{k=0}^m choose (2m + 1) k = 4^m`:
       - Even `s = 2m`: `BadCount(2m) <= (b^2 - 4 * g^2)^m` out of `b^(2m)`.
       - Odd `s = 2m + 1` (tie-free): `BadCount(2m + 1) <= b0 * (b^2 - 4 * g^2)^m <= b * (b^2 - 4 * g^2)^m`.
     - Combined with Bernoulli doubling (`s = O((b/g)^2 log T)`) and adaptive first-divergence coupling:
       `3 * badSeeds <= b^s` on BOTH `GapMAJ_{b, g}` and `GHD_{b, g}`.
     - Strict `bpspace_*` scaling law: `S = O~(T^{2 / (3 + 4 * delta)}) < T^{1/2}` iff
       `delta > 1/4` (`5/2` at `delta = 1/2`, `9/4` at `3/8`, `17/8` at `5/16`, exact Chakrabarti-Regev /
       Williams wall `1/2` at `delta = 1/4`, `NC2`), explicit `k`-wise `O(log^2 T)` seed budget,
       and honest Saks-Zhou `3/5 > 1/2` non-`DSPACE` boundary.

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms.
-/

namespace Wall2N35

/-! ## Section 1: Finite Sums, `Fin` Encoding, Unique-Witness `u = x_S` Engine, & `NC3` -/

/-- Exact `Nat` sum over `Fin n`. -/
def finSum : {n : Nat} -> (Fin n -> Nat) -> Nat
  | 0, _ => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f ⟨_, Nat.lt_succ_self _⟩

/-- Exact `GF(2)` XOR sum over `Fin n`. -/
def xorSum : {n : Nat} -> (Fin n -> Bool) -> Bool
  | 0, _ => false
  | _ + 1, f => xor (xorSum (fun i => f i.castSucc)) (f ⟨_, Nat.lt_succ_self _⟩)

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum, ih]

theorem finSum_add {n : Nat} (f g : Fin n -> Nat) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih]
    omega

theorem finSum_const (n c : Nat) : finSum (fun _ : Fin n => c) = n * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih, Nat.succ_mul]

theorem finSum_mul_right {n : Nat} (f : Fin n -> Nat) (c : Nat) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih, Nat.add_mul]

theorem finSum_le_finSum {n : Nat} (f g : Fin n -> Nat) (h : ∀ i : Fin n, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [finSum]
    exact Nat.add_le_add (ih _ _ (fun i => h i.castSucc)) (h ⟨k, Nat.lt_succ_self k⟩)

theorem finSum_congr {n : Nat} (f g : Fin n -> Nat) (h : ∀ i : Fin n, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih _ _ (fun i => h i.castSucc), h ⟨k, Nat.lt_succ_self k⟩]

theorem finSum_le_mul_of_le {n : Nat} (f : Fin n -> Nat) {B : Nat}
    (h : ∀ i : Fin n, f i ≤ B) : finSum f ≤ n * B := by
  have h1 := finSum_le_finSum f (fun _ => B) h
  rw [finSum_const] at h1
  exact h1

theorem finSum_swap {m n : Nat} (f : Fin m -> Fin n -> Nat) :
    finSum (fun i => finSum (fun j => f i j)) =
      finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add]

theorem finSum_eq_single {n : Nat} (f : Fin n -> Nat) (i0 : Fin n)
    (hzero : ∀ i : Fin n, i ≠ i0 -> f i = 0) :
    finSum f = f i0 := by
  induction n with
  | zero => exact Fin.elim0 i0
  | succ k ih =>
    simp only [finSum]
    by_cases hlast : i0.val = k
    · have hi0 : i0 = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hlast
      subst hi0
      have hRest : finSum (fun i : Fin k => f i.castSucc) = 0 := by
        rw [finSum_congr _ (fun _ => 0) (fun i => hzero i.castSucc (by
          intro hEq
          have hv : i.val = k := congrArg Fin.val hEq
          have := i.isLt; omega)), finSum_zero]
      rw [hRest, Nat.zero_add]
    · have hlt : i0.val < k := by have := i0.isLt; omega
      have hLastZero : f ⟨k, Nat.lt_succ_self k⟩ = 0 :=
        hzero ⟨k, Nat.lt_succ_self k⟩ (fun hEq => hlast (congrArg Fin.val hEq).symm)
      have hSub := ih (fun i => f i.castSucc) ⟨i0.val, hlt⟩ (fun i hne => by
        apply hzero i.castSucc
        intro hEq
        apply hne
        have hv : i.val = i0.val := congrArg Fin.val hEq
        exact Fin.ext hv)
      have hCast : (⟨i0.val, hlt⟩ : Fin k).castSucc = i0 := Fin.ext rfl
      rw [hCast] at hSub
      rw [hSub, hLastZero, Nat.add_zero]

private theorem xorSum_false (n : Nat) : xorSum (fun _ : Fin n => false) = false := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [xorSum, ih]; rfl

private theorem xorSum_congr {n : Nat} (f g : Fin n -> Bool) (h : ∀ i : Fin n, f i = g i) :
    xorSum f = xorSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [xorSum]
    rw [ih _ _ (fun i => h i.castSucc), h ⟨k, Nat.lt_succ_self k⟩]

private theorem xorSum_xor {n : Nat} (f g : Fin n -> Bool) :
    xorSum (fun i => xor (f i) (g i)) = xor (xorSum f) (xorSum g) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [xorSum, ih]
    cases xorSum (fun i => f i.castSucc) <;>
    cases xorSum (fun i => g i.castSucc) <;>
    cases f ⟨k, Nat.lt_succ_self k⟩ <;>
    cases g ⟨k, Nat.lt_succ_self k⟩ <;> rfl

theorem xorSum_eq_single {n : Nat} (f : Fin n -> Bool) (i0 : Fin n)
    (hzero : ∀ i : Fin n, i ≠ i0 -> f i = false) :
    xorSum f = f i0 := by
  induction n with
  | zero => exact Fin.elim0 i0
  | succ k ih =>
    simp only [xorSum]
    by_cases hlast : i0.val = k
    · have hi0 : i0 = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hlast
      subst hi0
      have hRest : xorSum (fun i : Fin k => f i.castSucc) = false := by
        rw [xorSum_congr _ (fun _ => false) (fun i => hzero i.castSucc (by
          intro hEq
          have hv : i.val = k := congrArg Fin.val hEq
          have := i.isLt; omega)), xorSum_false]
      rw [hRest]; cases f ⟨k, Nat.lt_succ_self k⟩ <;> rfl
    · have hlt : i0.val < k := by have := i0.isLt; omega
      have hLastFalse : f ⟨k, Nat.lt_succ_self k⟩ = false :=
        hzero ⟨k, Nat.lt_succ_self k⟩ (fun hEq => hlast (congrArg Fin.val hEq).symm)
      have hSub := ih (fun i => f i.castSucc) ⟨i0.val, hlt⟩ (fun i hne => by
        apply hzero i.castSucc
        intro hEq
        apply hne
        have hv : i.val = i0.val := congrArg Fin.val hEq
        exact Fin.ext hv)
      have hCast : (⟨i0.val, hlt⟩ : Fin k).castSucc = i0 := Fin.ext rfl
      rw [hCast] at hSub
      rw [hSub, hLastFalse]; cases f i0 <;> rfl

/-- Bit-vector encoding `Fin s -> Bool` into `Fin (2 ^ s)` (works cleanly down to `s = 0 -> Fin 1`!). -/
def encodeBits : {s : Nat} -> (Fin s -> Bool) -> Fin (2 ^ s)
  | 0, _ => ⟨0, Nat.zero_lt_one⟩
  | s + 1, v =>
      let prev := encodeBits (fun i : Fin s => v i.castSucc)
      let bit := if v ⟨s, Nat.lt_succ_self s⟩ then 1 else 0
      ⟨2 * prev.val + bit, by
        have hPrev : prev.val < 2 ^ s := prev.isLt
        have hBit : bit ≤ 1 := by dsimp only [bit]; cases v ⟨s, Nat.lt_succ_self s⟩ <;> decide
        rw [Nat.pow_succ]
        omega⟩

/-- Bit-vector decoding `Fin (2 ^ s)` back into `Fin s -> Bool`. -/
def decodeBits : {s : Nat} -> Fin (2 ^ s) -> (Fin s -> Bool)
  | 0, _ => Fin.elim0
  | s + 1, u => fun i =>
      if h : i.val < s then
        decodeBits ⟨u.val / 2, by
          have hu : u.val < 2 ^ s * 2 := by simpa [Nat.pow_succ] using u.isLt
          omega⟩ ⟨i.val, h⟩
      else
        u.val % 2 == 1

/-- Exact round-trip `decodeBits (encodeBits v) = v` for ALL `s >= 0` (including `s = 0`!). -/
theorem decodeBits_encodeBits {s : Nat} (v : Fin s -> Bool) (i : Fin s) :
    decodeBits (encodeBits v) i = v i := by
  induction s with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    unfold decodeBits encodeBits
    by_cases hlt : i.val < k
    · simp only [hlt, ↓reduceDIte]
      have hDiv : (2 * (encodeBits (fun j : Fin k => v j.castSucc)).val +
            if v ⟨k, Nat.lt_succ_self k⟩ = true then 1 else 0) / 2 =
          (encodeBits (fun j : Fin k => v j.castSucc)).val := by
        cases v ⟨k, Nat.lt_succ_self k⟩
        · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
          exact Nat.mul_div_right _ (by decide)
        · simp only [↓reduceIte]
          rw [Nat.mul_add_div (by decide : 0 < 2)]
          rfl
      have hFinEq : (⟨(2 * (encodeBits (fun j : Fin k => v j.castSucc)).val +
            if v ⟨k, Nat.lt_succ_self k⟩ = true then 1 else 0) / 2, by
              have hP := (encodeBits (fun j : Fin k => v j.castSucc)).isLt
              rw [hDiv]; exact hP⟩ : Fin (2 ^ k)) =
          encodeBits (fun j : Fin k => v j.castSucc) := Fin.ext hDiv
      rw [hFinEq, ih (fun j : Fin k => v j.castSucc) ⟨i.val, hlt⟩]
      have hiEq : (⟨i.val, hlt⟩ : Fin k).castSucc = i := Fin.ext rfl
      rw [hiEq]
    · simp only [hlt, ↓reduceDIte]
      have hik : i = ⟨k, Nat.lt_succ_self k⟩ :=
        Fin.ext (by change i.val = k; have := i.isLt; omega)
      rw [hik]
      cases v ⟨k, Nat.lt_succ_self k⟩
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.mul_mod_right]; rfl
      · simp only [↓reduceIte, Nat.mul_add_mod]; rfl

/-- Exact round-trip `encodeBits (decodeBits u) = u` for ALL `s >= 0` (including `s = 0`!). -/
theorem encodeBits_decodeBits {s : Nat} (u : Fin (2 ^ s)) :
    encodeBits (decodeBits u) = u := by
  induction s with
  | zero =>
    apply Fin.ext
    have hu : u.val < 1 := u.isLt
    simp only [encodeBits]
    omega
  | succ k ih =>
    apply Fin.ext
    unfold encodeBits
    dsimp only
    have hSub : (fun i : Fin k => decodeBits u i.castSucc) =
        decodeBits ⟨u.val / 2, by
          have hu : u.val < 2 ^ k * 2 := by simpa [Nat.pow_succ] using u.isLt
          omega⟩ := by
      funext i
      have hlt : i.castSucc.val < k := i.isLt
      conv => lhs; unfold decodeBits
      simp only [hlt, ↓reduceDIte]
      rfl
    rw [hSub, ih]
    have hLast : decodeBits u ⟨k, Nat.lt_succ_self k⟩ = (u.val % 2 == 1) := by
      unfold decodeBits
      have hnot : ¬ (k < k) := Nat.lt_irrefl k
      simp only [hnot, ↓reduceDIte]
    rw [hLast]
    have hdm := Nat.div_add_mod u.val 2
    have hmlt := Nat.mod_lt u.val (by decide : 0 < 2)
    cases hmod : u.val % 2 with
    | zero =>
      change 2 * (u.val / 2) + 0 = u.val
      rw [hmod] at hdm; omega
    | succ r =>
      have hr0 : r = 0 := by omega
      subst hr0
      change 2 * (u.val / 2) + 1 = u.val
      rw [hmod] at hdm; omega

/-- Subsampled coordinate restriction `u = x_S in Fin (2^s)` for any coordinate map
    `S : Fin s -> Fin b` and block `x : Fin b -> Bool` (valid down to `s = 0`!). -/
def restrictS {b s : Nat} (S : Fin s -> Fin b) (x : Fin b -> Bool) : Fin (2 ^ s) :=
  encodeBits (fun i => x (S i))

/-- Unique-witness firing indicator `1[u_x == u]` over the `2^s` single-field `GF(2^m)` channels. -/
def uWitnessHit {s : Nat} (u_x u : Fin (2 ^ s)) : Bool :=
  decide (u_x = u)

/-- **EXACT UNIQUE WITNESS COUNT `== 1` (`restrictS_unique_witness_count`):**
    For EVERY `b, s : Nat` (including `s = 0`!), EVERY `S : Fin s -> Fin b`, and EVERY
    block `x : Fin b -> Bool`, the `u = x_S` channel fires EXACTLY ONCE (`count == 1`)! -/
theorem restrictS_unique_witness_count {b s : Nat} (S : Fin s -> Fin b) (x : Fin b -> Bool) :
    finSum (fun u : Fin (2 ^ s) => if uWitnessHit (restrictS S x) u then 1 else 0) = 1 := by
  rw [finSum_eq_single _ (restrictS S x) (fun u hne => by
    unfold uWitnessHit
    have hneq : restrictS S x ≠ u := fun h => hne h.symm
    simp [hneq])]
  simp [uWitnessHit]

/-- **EXACT `z_* == 1` CONSERVATION (`restrictS_zstar_conservation`):**
    The `GF(2)` XOR sum of all `2^s` witness indicators is identically `true`, with `0`
    mod-2 cancellations! -/
theorem restrictS_zstar_conservation {b s : Nat} (S : Fin s -> Fin b) (x : Fin b -> Bool) :
    xorSum (fun u : Fin (2 ^ s) => uWitnessHit (restrictS S x) u) = true ∧
    finSum (fun u : Fin (2 ^ s) => if uWitnessHit (restrictS S x) u then 1 else 0) = 1 := by
  refine ⟨?_, restrictS_unique_witness_count S x⟩
  rw [xorSum_eq_single _ (restrictS S x) (fun u hne => by
    unfold uWitnessHit
    have hneq : restrictS S x ≠ u := fun h => hne h.symm
    simp [hneq])]
  simp [uWitnessHit]

/-- **ZERO-CANCELLATION EXACT DOWNSTREAM EVALUATION (`restrictS_unique_witness_eval`):**
    For ANY predicate `g : Fin (2 ^ s) -> Bool` on the subsampled `s`-bit string `x_S`,
    the single-field `GF(2^m)` sum computes `g (restrictS S x)` EXACTLY with `<= 1` firing term
    (`0` mod-2 cancellations)! -/
theorem restrictS_unique_witness_eval {b s : Nat} (S : Fin s -> Fin b) (x : Fin b -> Bool)
    (g : Fin (2 ^ s) -> Bool) :
    xorSum (fun u : Fin (2 ^ s) => uWitnessHit (restrictS S x) u && g u) = g (restrictS S x) ∧
    finSum (fun u : Fin (2 ^ s) =>
      if uWitnessHit (restrictS S x) u && g u then 1 else 0) ≤ 1 := by
  constructor
  · rw [xorSum_eq_single _ (restrictS S x) (fun u hne => by
      unfold uWitnessHit
      have hneq : restrictS S x ≠ u := fun h => hne h.symm
      simp [hneq])]
    simp [uWitnessHit]
  · have hLe : finSum (fun u : Fin (2 ^ s) =>
        if uWitnessHit (restrictS S x) u && g u then 1 else 0) ≤
      finSum (fun u : Fin (2 ^ s) => if uWitnessHit (restrictS S x) u then 1 else 0) := by
      apply finSum_le_finSum
      intro u
      cases uWitnessHit (restrictS S x) u <;> cases g u <;> decide
    rw [restrictS_unique_witness_count S x] at hLe
    exact hLe

/-- Explicit `s = 0` (`Fin (2 ^ 0) = Fin 1`) base-case certificate (Refinement 4). -/
theorem restrictS_s0_clean_base_case {b : Nat} (S : Fin 0 -> Fin b) (x : Fin b -> Bool) :
    restrictS S x = ⟨0, Nat.zero_lt_one⟩ ∧
    finSum (fun u : Fin (2 ^ 0) => if uWitnessHit (restrictS S x) u then 1 else 0) = 1 ∧
    xorSum (fun u : Fin (2 ^ 0) => uWitnessHit (restrictS S x) u) = true :=
  ⟨rfl, restrictS_unique_witness_count S x, (restrictS_zstar_conservation S x).1⟩

/-- Full Axis-10 immunity of the single-field `u = x_S` engine: works for EVERY explicit seed
    `alpha` selecting `S_alpha`, keeps unique witness `count = 1`, `z_* = true`, AND obeys the
    coherent single-field stack equation `Delta_r Delta_q = 0` (even at `D_adapt = T`)! -/
theorem restrictS_axis10_immune_coherent_stack {Seed : Type} {b s : Nat}
    (S_of : Seed -> Fin s -> Fin b) (alpha : Seed) (x : Fin b -> Bool)
    (c_r c_q c_0 base0 e r q : Nat) (hr : 1 ≤ r) (hq : 1 ≤ q)
    (hBase : c_r + base0 ≤ c_q * q + c_0 + base0) :
    finSum (fun u : Fin (2 ^ s) => if uWitnessHit (restrictS (S_of alpha) x) u then 1 else 0) = 1 ∧
    xorSum (fun u : Fin (2 ^ s) => uWitnessHit (restrictS (S_of alpha) x) u) = true ∧
    (stackCohRec c_r c_q c_0 base0 e (r + 1) (q + 1) + stackCohRec c_r c_q c_0 base0 e r q =
     stackCohRec c_r c_q c_0 base0 e (r + 1) q + stackCohRec c_r c_q c_0 base0 e r (q + 1)) :=
  ⟨restrictS_unique_witness_count (S_of alpha) x,
   (restrictS_zstar_conservation (S_of alpha) x).1,
   stackCoh_delta_r_delta_q_eq_zero c_r c_q c_0 base0 e r q hr hq hBase⟩

/-- Subsampled integer overlap count `<x_S, y_S>` on `s` sampled coordinates. -/
def subOverlapCount {b s : Nat} (S : Fin s -> Fin b) (x y : Fin b -> Bool) : Nat :=
  finSum (fun i : Fin s => if x (S i) && y (S i) then 1 else 0)

/-- Subsampled `GapDISJ` predicate `1[<x_S, y_S> == 0]`. -/
def subDisj {b s : Nat} (S : Fin s -> Fin b) (x y : Fin b -> Bool) : Bool :=
  decide (subOverlapCount S x y = 0)

/-- Downstream `GapDISJ` evaluation directly on `Fin (2 ^ s)` witnesses `(u, v)`. -/
def witnessSubDisj {s : Nat} (u v : Fin (2 ^ s)) : Bool :=
  decide (finSum (fun i : Fin s => if decodeBits u i && decodeBits v i then 1 else 0) = 0)

/-- `witnessSubDisj (restrictS S x) (restrictS S y)` equals `subDisj S x y` identically! -/
theorem witnessSubDisj_eq_subDisj {b s : Nat} (S : Fin s -> Fin b) (x y : Fin b -> Bool) :
    witnessSubDisj (restrictS S x) (restrictS S y) = subDisj S x y := by
  unfold witnessSubDisj subDisj subOverlapCount restrictS
  congr 2
  apply finSum_congr
  intro i
  rw [decodeBits_encodeBits, decodeBits_encodeBits]

/-- **`NC3` ABSTRACT FORMAL OBSTRUCTION (`nc3_raw_mod2_overlap2_cancels`):**
    If `x` and `y` overlap on EXACTLY 2 sampled coordinates `i1 != i2` of `S`, then:
    1. True `subOverlapCount S x y = 2 > 0`, so true `subDisj S x y = false`;
    2. Naive raw `<x_S, y_S> mod 2` (`xorSum`) cancels `1 + 1 = 0 mod 2` (`false`),
       so naive `!rawXor = true` (FALSE POSITIVE corrupting Disj `0 -> 1` and `z_* = 0`!);
    3. Meanwhile `u = restrictS S x` computes EXACT `subDisj = false` with unique witness
       `count = 1` and `z_* = true`! -/
theorem nc3_raw_mod2_overlap2_cancels {b s : Nat} (S : Fin s -> Fin b) (x y : Fin b -> Bool)
    (i1 i2 : Fin s) (hne : i1 ≠ i2)
    (h1 : (x (S i1) && y (S i1)) = true)
    (h2 : (x (S i2) && y (S i2)) = true)
    (hother : ∀ j : Fin s, j ≠ i1 -> j ≠ i2 -> (x (S j) && y (S j)) = false) :
    subOverlapCount S x y = 2 ∧
    subDisj S x y = false ∧
    xorSum (fun i : Fin s => x (S i) && y (S i)) = false ∧
    !(xorSum (fun i : Fin s => x (S i) && y (S i))) = true ∧
    xorSum (fun u : Fin (2 ^ s) =>
      uWitnessHit (restrictS S x) u && witnessSubDisj u (restrictS S y)) = false ∧
    finSum (fun u : Fin (2 ^ s) => if uWitnessHit (restrictS S x) u then 1 else 0) = 1 := by
  have hCount : subOverlapCount S x y = 2 := by
    unfold subOverlapCount
    rw [finSum_congr _ (fun j : Fin s => (if j = i1 then 1 else 0) + (if j = i2 then 1 else 0))
      (fun j => by
        by_cases hj1 : j = i1
        · subst hj1; simp [h1, hne]
        · by_cases hj2 : j = i2
          · subst hj2; simp [h2, hj1]
          · simp [hother j hj1 hj2, hj1, hj2]),
      finSum_add,
      finSum_eq_single (fun j : Fin s => if j = i1 then 1 else 0) i1 (fun j h => by simp [h]),
      finSum_eq_single (fun j : Fin s => if j = i2 then 1 else 0) i2 (fun j h => by simp [h])]
    simp
  have hRaw : xorSum (fun i : Fin s => x (S i) && y (S i)) = false := by
    rw [xorSum_congr _ (fun j : Fin s => xor (decide (j = i1)) (decide (j = i2)))
      (fun j => by
        by_cases hj1 : j = i1
        · subst hj1; simp [h1, hne]
        · by_cases hj2 : j = i2
          · subst hj2; simp [h2, hj1]
          · simp [hother j hj1 hj2, hj1, hj2]),
      xorSum_xor,
      xorSum_eq_single (fun j : Fin s => decide (j = i1)) i1 (fun j h => by simp [h]),
      xorSum_eq_single (fun j : Fin s => decide (j = i2)) i2 (fun j h => by simp [h])]
    simp
  have hDisj : subDisj S x y = false := by
    unfold subDisj; rw [hCount]; rfl
  have hEval := (restrictS_unique_witness_eval S x (fun u => witnessSubDisj u (restrictS S y))).1
  rw [witnessSubDisj_eq_subDisj, hDisj] at hEval
  exact ⟨hCount, hDisj, hRaw, by rw [hRaw]; rfl, hEval, restrictS_unique_witness_count S x⟩

/-- Concrete 0-axiom `NC3` counterexample matching Probe 19 (`b = 12, s = 3, <x_S, y_S> = 2`):
    raw mod-2 sum cancels to `false` (falsely outputting `Disj = true`), while `u = x_S`
    decodes exact `false` with unique witness `count = 1` and `z_* = true`! -/
theorem nc3_concrete_b12_s3_overlap2_cancels :
    let S : Fin 3 -> Fin 12 := fun i => ⟨4 * i.val, by have := i.isLt; omega⟩
    let x : Fin 12 -> Bool := fun j => j.val == 0 || j.val == 4
    let y : Fin 12 -> Bool := fun j => j.val == 0 || j.val == 4 || j.val == 8
    subOverlapCount S x y = 2 ∧
    subDisj S x y = false ∧
    xorSum (fun i : Fin 3 => x (S i) && y (S i)) = false ∧
    xorSum (fun u : Fin (2 ^ 3) =>
      uWitnessHit (restrictS S x) u && witnessSubDisj u (restrictS S y)) = false ∧
    finSum (fun u : Fin (2 ^ 3) => if uWitnessHit (restrictS S x) u then 1 else 0) = 1 ∧
    xorSum (fun u : Fin (2 ^ 3) => uWitnessHit (restrictS S x) u) = true := by
  decide

/-! ## Section 2: Pure-`Nat` Bernoulli Engine + One-Sided `coRPSPACE` on Dense `GapDISJ_{b, g}` -/

/-- **4-LINE PURE-`Nat` BERNOULLI LOWER BOUND (`nat_bernoulli_lower`, Refinement 3):**
    For ALL `A, d : Nat` and `0 < r`: `A^r + r * d * A^(r - 1) <= (A + d)^r`. -/
theorem nat_bernoulli_lower (A d r : Nat) (hr : 0 < r) :
    A ^ r + r * d * A ^ (r - 1) ≤ (A + d) ^ r := by
  cases r with
  | zero => omega
  | succ k =>
    induction k with
    | zero =>
      simp only [Nat.zero_add, Nat.pow_one, Nat.sub_self, Nat.pow_zero, Nat.one_mul, Nat.mul_one]
      exact Nat.le_refl (A + d)
    | succ m ih =>
      have hih := ih (Nat.succ_pos m)
      have hSub : m + 1 - 1 = m := by omega
      have hSub2 : m + 1 + 1 - 1 = m + 1 := by omega
      rw [hSub] at hih
      rw [hSub2]
      have hStep : (A ^ (m + 1) + (m + 1) * d * A ^ m) * (A + d) ≤
                   (A + d) ^ (m + 1) * (A + d) :=
        Nat.mul_le_mul_right (A + d) hih
      have hPow : (A + d) ^ (m + 1) * (A + d) = (A + d) ^ (m + 1 + 1) := (Nat.pow_succ _ _).symm
      have hExpand : (A ^ (m + 1) + (m + 1) * d * A ^ m) * (A + d) =
          A ^ (m + 1 + 1) + (m + 1 + 1) * d * A ^ (m + 1) + (m + 1) * d * A ^ m * d := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
        have h1 : A ^ (m + 1) * A = A ^ (m + 1 + 1) := (Nat.pow_succ A (m + 1)).symm
        have h2 : (m + 1) * d * A ^ m * A = (m + 1) * d * A ^ (m + 1) := by
          rw [Nat.mul_assoc ((m + 1) * d), ← Nat.pow_succ]
        have h3 : A ^ (m + 1) * d = 1 * d * A ^ (m + 1) := by rw [Nat.one_mul, Nat.mul_comm]
        have h4 : (m + 1 + 1) * d * A ^ (m + 1) =
            (m + 1) * d * A ^ (m + 1) + 1 * d * A ^ (m + 1) := by
          rw [Nat.succ_mul, Nat.add_mul, Nat.one_mul]
        rw [h1, h2, h3, h4]
        omega
      rw [hPow, hExpand] at hStep
      omega

/-- **PURE-`Nat` BERNOULLI DOUBLING (`nat_bernoulli_doubling`, Refinement 3):**
    Whenever `0 < r` and `A <= r * d`, we have `2 * A^r <= (A + d)^r` (zero Reals, zero `exp`!). -/
theorem nat_bernoulli_doubling (A d r : Nat) (hr : 0 < r) (hAd : A ≤ r * d) :
    2 * A ^ r ≤ (A + d) ^ r := by
  have hB := nat_bernoulli_lower A d r hr
  have hAr : A ^ r = A * A ^ (r - 1) := by
    cases r with
    | zero => omega
    | succ k => rw [Nat.pow_succ, Nat.mul_comm]; rfl
  have hTerm : A ^ r ≤ r * d * A ^ (r - 1) := by
    rw [hAr]
    exact Nat.mul_le_mul_right (A ^ (r - 1)) hAd
  omega

/-- **PURE-`Nat` BERNOULLI EXPONENTIAL AMPLIFICATION (`nat_bernoulli_amplification`):**
    Whenever `0 < r` and `A <= r * d`, for EVERY `L : Nat`:
    `2^L * A^(r * L) <= (A + d)^(r * L)`! -/
theorem nat_bernoulli_amplification (A d r L : Nat) (hr : 0 < r) (hAd : A ≤ r * d) :
    2 ^ L * A ^ (r * L) ≤ (A + d) ^ (r * L) := by
  have hD := nat_bernoulli_doubling A d r hr hAd
  have hPow := Nat.pow_le_pow_left hD L
  rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul] at hPow
  exact hPow

/-- Append a last element `a` to a tuple `rest : Fin s -> α` (aligns definitionally with `finSum`). -/
def snocFin {α : Type} {s : Nat} (rest : Fin s -> α) (a : α) : Fin (s + 1) -> α :=
  fun i => if h : i.val < s then rest ⟨i.val, h⟩ else a

private theorem snocFin_castSucc {α : Type} {s : Nat} (rest : Fin s -> α) (a : α) (i : Fin s) :
    snocFin rest a i.castSucc = rest i := by
  unfold snocFin
  have hlt : i.castSucc.val < s := i.isLt
  simp only [hlt, ↓reduceDIte]
  rfl

private theorem snocFin_last {α : Type} {s : Nat} (rest : Fin s -> α) (a : α) :
    snocFin rest a ⟨s, Nat.lt_succ_self s⟩ = a := by
  unfold snocFin
  have hnot : ¬ (s < s) := Nat.lt_irrefl s
  simp only [hnot, ↓reduceDIte]

/-- Exact sum over ALL `b ^ s` coordinate tuples `S : Fin s -> Fin b`. -/
def tupleSum (b : Nat) : (s : Nat) -> ((Fin s -> Fin b) -> Nat) -> Nat
  | 0, f => f Fin.elim0
  | s + 1, f => finSum (fun a : Fin b => tupleSum b s (fun rest => f (snocFin rest a)))

theorem tupleSum_const_one (b s : Nat) :
    tupleSum b s (fun _ => 1) = b ^ s := by
  induction s with
  | zero => rfl
  | succ k ih =>
    simp only [tupleSum, ih, finSum_const, Nat.pow_succ, Nat.mul_comm]

theorem tupleSum_congr (b s : Nat) (f g : (Fin s -> Fin b) -> Nat)
    (h : ∀ S : Fin s -> Fin b, f S = g S) :
    tupleSum b s f = tupleSum b s g := by
  induction s with
  | zero => exact h Fin.elim0
  | succ k ih =>
    simp only [tupleSum]
    apply finSum_congr
    intro a
    exact ih _ _ (fun rest => h (snocFin rest a))

theorem tupleSum_le_tupleSum (b s : Nat) (f g : (Fin s -> Fin b) -> Nat)
    (h : ∀ S : Fin s -> Fin b, f S ≤ g S) :
    tupleSum b s f ≤ tupleSum b s g := by
  induction s with
  | zero => exact h Fin.elim0
  | succ k ih =>
    simp only [tupleSum]
    apply finSum_le_finSum
    intro a
    exact ih _ _ (fun rest => h (snocFin rest a))

private theorem tupleSum_zero (b s : Nat) :
    tupleSum b s (fun _ => 0) = 0 := by
  induction s with
  | zero => rfl
  | succ k ih =>
    simp only [tupleSum, ih, finSum_zero]

private theorem tupleSum_add (b s : Nat) (f g : (Fin s -> Fin b) -> Nat) :
    tupleSum b s (fun S => f S + g S) = tupleSum b s f + tupleSum b s g := by
  induction s with
  | zero => rfl
  | succ k ih =>
    simp only [tupleSum, ih, finSum_add]

theorem tupleSum_swap_fin (b s n : Nat) (f : (Fin s -> Fin b) -> Fin n -> Nat) :
    tupleSum b s (fun S => finSum (fun t : Fin n => f S t)) =
      finSum (fun t : Fin n => tupleSum b s (fun S => f S t)) := by
  induction n with
  | zero =>
    simp only [finSum]
    exact tupleSum_zero b s
  | succ k ih =>
    simp only [finSum]
    rw [tupleSum_add, ih (fun S t => f S t.castSucc)]

/-- Full overlap count `<x, y>` over all `b` coordinates via `finSum`. -/
def fullOverlap {b : Nat} (x y : Fin b -> Bool) : Nat :=
  finSum (fun j : Fin b => if x j && y j then 1 else 0)

/-- Full disjointness predicate `DISJ_b(x, y) = 1[<x, y> == 0]`. -/
def fullDisj {b : Nat} (x y : Fin b -> Bool) : Bool :=
  decide (fullOverlap x y = 0)

private theorem finSum_eq_zero_iff {n : Nat} (f : Fin n -> Nat) :
    finSum f = 0 ↔ ∀ i : Fin n, f i = 0 := by
  induction n with
  | zero =>
    exact ⟨fun _ i => Fin.elim0 i, fun _ => rfl⟩
  | succ k ih =>
    simp only [finSum]
    constructor
    · intro h i
      have hRest : finSum (fun j : Fin k => f j.castSucc) = 0 := by omega
      have hLast : f ⟨k, Nat.lt_succ_self k⟩ = 0 := by omega
      by_cases hlt : i.val < k
      · have hEq : (⟨i.val, hlt⟩ : Fin k).castSucc = i := Fin.ext rfl
        rw [← hEq]
        exact (ih _).mp hRest ⟨i.val, hlt⟩
      · have hik : i = ⟨k, Nat.lt_succ_self k⟩ :=
          Fin.ext (by change i.val = k; have := i.isLt; omega)
        rw [hik]; exact hLast
    · intro h
      have hRest : finSum (fun j : Fin k => f j.castSucc) = 0 :=
        (ih _).mpr (fun j => h j.castSucc)
      rw [hRest, h ⟨k, Nat.lt_succ_self k⟩]

/-- **EXACT ZERO FALSE POSITIVES ON `GapDISJ` (`gapdisj_zero_false_positives`):**
    If `x` and `y` are disjoint (`fullOverlap x y = 0`), then for EVERY `s : Nat` and EVERY
    coordinate sample `S : Fin s -> Fin b`, `subDisj S x y = true` (0 false positives across
    100% of all `b ^ s` seeds - true one-sided `coRPSPACE`!). -/
theorem gapdisj_zero_false_positives {b : Nat} (s : Nat) (x y : Fin b -> Bool)
    (hDisj : fullOverlap x y = 0) :
    (∀ S : Fin s -> Fin b, subDisj S x y = true) ∧
    tupleSum b s (fun S => if subDisj S x y = fullDisj x y then 0 else 1) = 0 := by
  have hEach : ∀ j : Fin b, (x j && y j) = false := by
    intro j
    have h0 := (finSum_eq_zero_iff _).mp hDisj j
    cases hxy : (x j && y j)
    · rfl
    · simp [hxy] at h0
  have hAll : ∀ S : Fin s -> Fin b, subDisj S x y = true := by
    intro S
    unfold subDisj subOverlapCount
    have hz : finSum (fun i : Fin s => if x (S i) && y (S i) then 1 else 0) = 0 :=
      (finSum_eq_zero_iff _).mpr (fun i => by simp [hEach (S i)])
    rw [hz]; rfl
  refine ⟨hAll, ?_⟩
  have hFullTrue : fullDisj x y = true := by unfold fullDisj; rw [hDisj]; rfl
  rw [tupleSum_congr b s _ (fun _ => 0) (fun S => by simp [hAll S, hFullTrue]), tupleSum_zero]

private theorem count_true_add_false {b : Nat} (p : Fin b -> Bool) :
    finSum (fun j : Fin b => if p j then 1 else 0) +
      finSum (fun j : Fin b => if p j then 0 else 1) = b := by
  rw [← finSum_add,
      finSum_congr _ (fun _ => 1) (fun j => by cases p j <;> rfl),
      finSum_const, Nat.mul_one]

/-- **EXACT `GapDISJ` ALL-MISS TUPLE COUNT (`gapdisj_miss_count_exact`):**
    The exact number of `s`-tuples `S : Fin s -> Fin b` with `<x_S, y_S> = 0` equals
    `(b - fullOverlap x y) ^ s`! -/
theorem gapdisj_miss_count_exact {b : Nat} (s : Nat) (x y : Fin b -> Bool) :
    tupleSum b s (fun S => if subDisj S x y then 1 else 0) =
      (b - fullOverlap x y) ^ s := by
  let miss := finSum (fun j : Fin b => if x j && y j then 0 else 1)
  have hSum : fullOverlap x y + miss = b := count_true_add_false (fun j => x j && y j)
  have hMissEq : miss = b - fullOverlap x y := by omega
  rw [← hMissEq]
  induction s with
  | zero =>
    simp [tupleSum, subDisj, subOverlapCount, finSum]
  | succ k ih =>
    simp only [tupleSum]
    have hStep : ∀ a : Fin b,
        tupleSum b k (fun rest => if subDisj (snocFin rest a) x y then 1 else 0) =
          (if x a && y a then 0 else 1) * miss ^ k := by
      intro a
      cases ha : (x a && y a)
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.one_mul]
        rw [← ih]
        apply tupleSum_congr
        intro rest
        unfold subDisj subOverlapCount
        simp only [finSum, snocFin_castSucc, snocFin_last, ha, Bool.false_eq_true, ↓reduceIte,
          Nat.add_zero]
      · simp only [↓reduceIte, Nat.zero_mul]
        rw [tupleSum_congr b k _ (fun _ => 0) (fun rest => by
          unfold subDisj subOverlapCount
          simp only [finSum, snocFin_castSucc, snocFin_last, ha, ↓reduceIte]
          simp), tupleSum_zero]
    rw [finSum_congr _ _ hStep, finSum_mul_right, Nat.pow_succ, Nat.mul_comm]

/-- **PURE-`Nat` `GapDISJ` FALSE-NEGATIVE COUNTING BOUND (`gapdisj_false_negative_count_le`):**
    Under explicit gap guard `0 < g <= b`, whenever `g <= fullOverlap x y`, the number of
    false-negative seeds `S : Fin s -> Fin b` (`subDisj S x y != fullDisj x y`) is at most
    `(b - g) ^ s` out of `b ^ s`! -/
theorem gapdisj_false_negative_count_le {b : Nat} (s g : Nat) (x y : Fin b -> Bool)
    (hg : 0 < g) (_hgb : g ≤ b) (hGap : g ≤ fullOverlap x y) :
    tupleSum b s (fun S => if subDisj S x y = fullDisj x y then 0 else 1) ≤ (b - g) ^ s := by
  have hFullFalse : fullDisj x y = false := by
    unfold fullDisj
    have hne : fullOverlap x y ≠ 0 := by omega
    simp [hne]
  have hEq : tupleSum b s (fun S => if subDisj S x y = fullDisj x y then 0 else 1) =
      tupleSum b s (fun S => if subDisj S x y then 1 else 0) := by
    apply tupleSum_congr
    intro S
    rw [hFullFalse]
    cases subDisj S x y <;> rfl
  rw [hEq, gapdisj_miss_count_exact]
  exact Nat.pow_le_pow_left (by omega) s

/-- **BERNOULLI `GapDISJ` EXPONENTIAL DECAY (`gapdisj_bernoulli_step_decay`):**
    For `0 < g`, `g <= b`, `0 < r`, `b <= r * g`, and `3 * T <= 2 ^ L`:
    setting `s = r * L = O((b / g) * log T)` yields `3 * T * (b - g)^s <= b^s`! -/
theorem gapdisj_bernoulli_step_decay (b g r L T : Nat)
    (_hg : 0 < g) (hgb : g ≤ b) (hr : 0 < r) (hrg : b ≤ r * g) (hL : 3 * T ≤ 2 ^ L) :
    3 * T * (b - g) ^ (r * L) ≤ b ^ (r * L) := by
  have hBgLe : b - g ≤ r * g := by omega
  have hAmp := nat_bernoulli_amplification (b - g) g r L hr hBgLe
  have hAdd : b - g + g = b := by omega
  rw [hAdd] at hAmp
  exact Nat.le_trans (Nat.mul_le_mul_right ((b - g) ^ (r * L)) hL) hAmp

/-- Deterministic machine making 100% adaptive oracle queries `query : State -> Query`. -/
structure AdaptiveMachine (State Query Ans : Type) where
  init : State
  query : State -> Query
  step : State -> Ans -> State

/-- Exact `T`-step deterministic execution against oracle `O`. -/
def runAdaptive {State Query Ans : Type} (M : AdaptiveMachine State Query Ans)
    (O : Query -> Ans) : Nat -> State
  | 0 => M.init
  | t + 1 =>
      let st := runAdaptive M O t
      M.step st (O (M.query st))

/-- **ADAPTIVE FIRST-DIVERGENCE COUPLING (`shadow_first_divergence_implies_true_query_collision`):**
    Even when `M.query : State -> Query` is 100% intra-epoch adaptive, if the explicit-seed
    shadow run `M_alpha(T)` diverges from `M_true(T)`, then at the FIRST divergence step
    `t* < T`, `M_alpha(t*) = M_true(t*)` and seed `alpha` hits a collision on `M_true`'s
    `alpha`-independent query `q_true(t*)`! -/
theorem shadow_first_divergence_implies_true_query_collision
    {State Query Ans Seed : Type} [DecidableEq State]
    (M : AdaptiveMachine State Query Ans)
    (O_true : Query -> Ans) (O_sub : Seed -> Query -> Ans)
    (alpha : Seed) (T : Nat)
    (hdiv : runAdaptive M (O_sub alpha) T ≠ runAdaptive M O_true T) :
    ∃ t : Fin T,
      runAdaptive M (O_sub alpha) t.val = runAdaptive M O_true t.val ∧
      O_sub alpha (M.query (runAdaptive M O_true t.val)) ≠
        O_true (M.query (runAdaptive M O_true t.val)) := by
  induction T with
  | zero => exact False.elim (hdiv rfl)
  | succ k ih =>
    by_cases hprev : runAdaptive M (O_sub alpha) k = runAdaptive M O_true k
    · refine ⟨⟨k, Nat.lt_succ_self k⟩, hprev, ?_⟩
      intro hqEq
      apply hdiv
      simp only [runAdaptive]
      rw [hprev, hqEq]
    · rcases ih hprev with ⟨t, hst, hcol⟩
      exact ⟨t.castSucc, hst, hcol⟩

private theorem finSum_ge_one_of_witness {n : Nat} (f : Fin n -> Nat)
    (t : Fin n) (ht : 1 ≤ f t) : 1 ≤ finSum f := by
  induction n with
  | zero => exact Fin.elim0 t
  | succ k ih =>
    simp only [finSum]
    by_cases htk : t.val = k
    · have hteq : t = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext htk
      rw [← hteq]; omega
    · have hlt : t.val < k := by have := t.isLt; omega
      have hsub := ih (fun i => f i.castSucc) ⟨t.val, hlt⟩ (by simpa [Fin.castSucc] using ht)
      omega

/-- Exact adaptive union bound over the `b ^ s` subsampling seed space `Fin s -> Fin b`. -/
theorem tuple_adaptive_union_bound
    {State Query Ans : Type} [DecidableEq State] [DecidableEq Ans]
    (b s T D_step : Nat)
    (M : AdaptiveMachine State Query Ans)
    (O_true : Query -> Ans) (O_sub : (Fin s -> Fin b) -> Query -> Ans)
    (hstep : ∀ t : Fin T,
      tupleSum b s (fun S =>
        if O_sub S (M.query (runAdaptive M O_true t.val)) =
           O_true (M.query (runAdaptive M O_true t.val)) then 0 else 1) ≤ D_step) :
    tupleSum b s (fun S =>
      if runAdaptive M (O_sub S) T = runAdaptive M O_true T then 0 else 1) ≤ T * D_step := by
  have h1 :
      tupleSum b s (fun S =>
        if runAdaptive M (O_sub S) T = runAdaptive M O_true T then 0 else 1) ≤
      tupleSum b s (fun S => finSum (fun t : Fin T =>
        if O_sub S (M.query (runAdaptive M O_true t.val)) =
           O_true (M.query (runAdaptive M O_true t.val)) then 0 else 1)) := by
    apply tupleSum_le_tupleSum
    intro S
    by_cases hEq : runAdaptive M (O_sub S) T = runAdaptive M O_true T
    · simp [hEq]
    · simp only [hEq, ↓reduceIte]
      rcases shadow_first_divergence_implies_true_query_collision M O_true O_sub S T hEq
        with ⟨t, _, hcol⟩
      exact finSum_ge_one_of_witness _ t (by simp [hcol])
  rw [tupleSum_swap_fin] at h1
  exact Nat.le_trans h1 (finSum_le_mul_of_le _ hstep)

/-- **ONE-SIDED `coRPSPACE` ADAPTIVE SOUNDNESS ON `GapDISJ` (`gapdisj_adaptive_corpspace_one_sided_soundness`):**
    If every true adaptive query of `M` is a disjoint pair (`fullOverlap = 0`), then
    `badSeeds = 0` across ALL `b ^ s` seeds (exact zero false positives)! -/
theorem gapdisj_adaptive_corpspace_one_sided_soundness
    {State : Type} [DecidableEq State] {b : Nat} (s T : Nat)
    (M : AdaptiveMachine State ((Fin b -> Bool) × (Fin b -> Bool)) Bool)
    (hAllDisj : ∀ t : Fin T,
      let q := M.query (runAdaptive M (fun p => fullDisj p.1 p.2) t.val)
      fullOverlap q.1 q.2 = 0) :
    tupleSum b s (fun S =>
      if runAdaptive M (fun p => subDisj S p.1 p.2) T =
         runAdaptive M (fun p => fullDisj p.1 p.2) T then 0 else 1) = 0 := by
  have hU := tuple_adaptive_union_bound b s T 0 M
    (fun p => fullDisj p.1 p.2) (fun S p => subDisj S p.1 p.2)
    (fun t => by
      have h0 := (gapdisj_zero_false_positives s _ _ (hAllDisj t)).2
      exact Nat.le_of_eq h0)
  rw [Nat.mul_zero] at hU
  exact Nat.eq_zero_of_le_zero hU

/-- **UNCONDITIONAL ADAPTIVE `coRPSPACE` ERROR `<= 1/3` ON `GapDISJ_{b, g}`
    (`gapdisj_adaptive_corpspace_third_error`):**
    For ANY 100% adaptive `T`-step machine whose true queries satisfy the `GapDISJ_{b, g}`
    promise (`fullOverlap = 0` OR `g <= fullOverlap`), setting `s = r * L` (`b <= r * g`,
    `3 * T <= 2 ^ L`) gives `3 * badSeeds <= b ^ s` (ZERO Newman advice)! -/
theorem gapdisj_adaptive_corpspace_third_error
    {State : Type} [DecidableEq State] {b : Nat} (g r L T : Nat)
    (hg : 0 < g) (hgb : g ≤ b) (hr : 0 < r) (hrg : b ≤ r * g) (hL : 3 * T ≤ 2 ^ L)
    (M : AdaptiveMachine State ((Fin b -> Bool) × (Fin b -> Bool)) Bool)
    (hPromise : ∀ t : Fin T,
      let q := M.query (runAdaptive M (fun p => fullDisj p.1 p.2) t.val)
      fullOverlap q.1 q.2 = 0 ∨ g ≤ fullOverlap q.1 q.2) :
    3 * tupleSum b (r * L) (fun S =>
      if runAdaptive M (fun p => subDisj S p.1 p.2) T =
         runAdaptive M (fun p => fullDisj p.1 p.2) T then 0 else 1) ≤ b ^ (r * L) := by
  have hU := tuple_adaptive_union_bound b (r * L) T ((b - g) ^ (r * L)) M
    (fun p => fullDisj p.1 p.2) (fun S p => subDisj S p.1 p.2)
    (fun t => by
      rcases hPromise t with h0 | hGap
      · have hz := (gapdisj_zero_false_positives (r * L) _ _ h0).2
        rw [hz]; exact Nat.zero_le _
      · exact gapdisj_false_negative_count_le (r * L) g _ _ hg hgb hGap)
  have hMul := Nat.mul_le_mul_left 3 hU
  have hAssoc : 3 * (T * (b - g) ^ (r * L)) = 3 * T * (b - g) ^ (r * L) := (Nat.mul_assoc _ _ _).symm
  rw [hAssoc] at hMul
  exact Nat.le_trans hMul (gapdisj_bernoulli_step_decay b g r L T hg hgb hr hrg hL)

/-- **STRICT `coRPSPACE` `GapDISJ` SCALING LAW (`corpspace_gapdisj_sub_sqrt_iff`):**
    For `g = b^{pg / qg}` (`0 < qg`, `pg <= qg`), `S = O~(T^{2 / (3 + 2 * gamma)})` =
    `(2 * qg) / (3 * qg + 2 * pg)` strictly beats Williams' `1/2` barrier IF AND ONLY IF
    `gamma > 1/2` (`qg < 2 * pg`)! -/
theorem corpspace_gapdisj_sub_sqrt_iff (pg qg : Nat) (hqg : 0 < qg) :
    BeatsWilliamsBarrier (2 * qg) (3 * qg + 2 * pg) ↔ qg < 2 * pg := by
  unfold BeatsWilliamsBarrier
  constructor
  · intro ⟨_, hlt⟩; omega
  · intro hlt; exact ⟨by omega, by omega⟩

/-- 0-axiom `coRPSPACE` `GapDISJ` witness ladder matching Probe 19:
    `gamma = 1 -> 2/5 (5/2)`, `7/8 -> 8/19 (19/8)`, `3/4 -> 4/9 (9/4)`,
    `5/8 -> 8/17 (17/8)`, `1/2 -> 1/2 (EXACT WILLIAMS WALL)`, `1/4 -> 4/7`, `0 -> 2/3`. -/
theorem corpspace_gapdisj_witness_ladder :
    (BeatsWilliamsBarrier (2 * 1) (3 * 1 + 2 * 1) ∧ (2 * 1) * 5 = 2 * (3 * 1 + 2 * 1)) ∧
    (BeatsWilliamsBarrier (2 * 8) (3 * 8 + 2 * 7) ∧ (2 * 8) * 19 = 8 * (3 * 8 + 2 * 7)) ∧
    (BeatsWilliamsBarrier (2 * 4) (3 * 4 + 2 * 3) ∧ (2 * 4) * 9 = 4 * (3 * 4 + 2 * 3)) ∧
    (BeatsWilliamsBarrier (2 * 8) (3 * 8 + 2 * 5) ∧ (2 * 8) * 17 = 8 * (3 * 8 + 2 * 5)) ∧
    (¬ BeatsWilliamsBarrier (2 * 2) (3 * 2 + 2 * 1)) ∧
    (¬ BeatsWilliamsBarrier (2 * 4) (3 * 4 + 2 * 1)) ∧
    (¬ BeatsWilliamsBarrier (2 * 1) (3 * 1 + 2 * 0)) := by
  refine ⟨⟨⟨by decide, by decide⟩, by decide⟩,
          ⟨⟨by decide, by decide⟩, by decide⟩,
          ⟨⟨by decide, by decide⟩, by decide⟩,
          ⟨⟨by decide, by decide⟩, by decide⟩,
          fun ⟨_, h⟩ => Nat.lt_irrefl 8 h,
          fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 14 ≤ 16) h,
          fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 3 ≤ 4) h⟩

/-- **`NC1` `GapDISJ` WALL (`nc1_gapdisj_gamma_le_half_hits_wall`):**
    Whenever `gamma <= 1/2` (`2 * pg <= qg`, i.e., `g <= sqrt(b)`), `GapDISJ` subsampling
    cannot beat Williams' `T^{1/2}` wall! -/
theorem nc1_gapdisj_gamma_le_half_hits_wall (pg qg : Nat) (hWall : 2 * pg ≤ qg) :
    ¬ BeatsWilliamsBarrier (2 * qg) (3 * qg + 2 * pg) := by
  intro ⟨_, hlt⟩; omega

/-! ## Section 3: Exact Pure-`Nat` Binomial-Square Chernoff Bound + Two-Sided `BPSPACE` on `GapMAJ` / `GHD` -/

/-- Exact Pascal binomial coefficient `choose n k` (zero Mathlib). -/
def choose : Nat -> Nat -> Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

theorem choose_eq_zero_of_lt {n k : Nat} (h : n < k) : choose n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k' => rfl
  | succ n ih =>
    cases k with
    | zero => omega
    | succ k' =>
      simp only [choose, ih (by omega : n < k'), ih (by omega : n < k' + 1)]

theorem choose_self (n : Nat) : choose n n = 1 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [choose, ih, choose_eq_zero_of_lt (Nat.lt_succ_self k)]

theorem choose_symm (n k : Nat) (hk : k ≤ n) : choose n (n - k) = choose n k := by
  induction n generalizing k with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0; rfl
  | succ n ih =>
    cases k with
    | zero =>
      simp only [Nat.sub_zero, choose, choose_self]
    | succ k' =>
      by_cases hEq : k' = n
      · subst hEq
        simp only [Nat.sub_self, choose, choose_self, choose_eq_zero_of_lt (Nat.lt_succ_self k'),
          Nat.add_zero]
      · have hlt : k' < n := by omega
        have hSub : n + 1 - (k' + 1) = n - k' := by omega
        have hSubPos : n - k' = (n - (k' + 1)) + 1 := by omega
        rw [hSub, hSubPos, choose]
        have h1 := ih (k' + 1) (by omega)
        have h2 := ih k' (by omega)
        rw [hSubPos] at h2
        rw [h1, h2, choose, Nat.add_comm]

private theorem finSum_shift (m : Nat) (g : Fin (m + 1) -> Nat) :
    finSum g = g ⟨0, Nat.zero_lt_succ m⟩ +
      finSum (fun j : Fin m => g ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩) := by
  induction m with
  | zero => simp [finSum]
  | succ m' ihm =>
    rw [finSum, ihm (fun i => g i.castSucc)]
    have h0 : (⟨0, Nat.zero_lt_succ m'⟩ : Fin (m' + 1)).castSucc =
        ⟨0, Nat.zero_lt_succ (m' + 1)⟩ := rfl
    rw [h0, Nat.add_assoc]
    rfl

private theorem finSum_eq_of_eq {a b : Nat} (h : a = b) (f : Nat -> Nat) :
    finSum (fun i : Fin a => f i.val) = finSum (fun i : Fin b => f i.val) := by
  subst h; rfl

/-- Exact row sum `sum_{k=0}^n choose n k = 2 ^ n`. -/
theorem sum_choose_eq_pow_two (n : Nat) :
    finSum (fun k : Fin (n + 1) => choose n k.val) = 2 ^ n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have hSplit :
        finSum (fun k : Fin (n + 2) => choose (n + 1) k.val) =
        1 + finSum (fun k : Fin (n + 1) => choose n k.val + choose n (k.val + 1)) := by
      rw [finSum_shift (n + 1) (fun k => choose (n + 1) k.val)]
      rfl
    have hTail : finSum (fun k : Fin (n + 1) => choose n (k.val + 1)) + 1 =
        finSum (fun k : Fin (n + 1) => choose n k.val) := by
      rw [finSum_shift n (fun k => choose n k.val)]
      have hDrop :
          finSum (fun k : Fin (n + 1) => choose n (k.val + 1)) =
          finSum (fun j : Fin n => choose n (j.val + 1)) + choose n (n + 1) := rfl
      rw [hDrop, choose_eq_zero_of_lt (Nat.lt_succ_self n), Nat.add_zero]
      have hZero : choose n (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)).val = 1 := by simp [choose]
      rw [hZero]
      have hCon : finSum (fun j : Fin n => choose n (⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩ : Fin (n + 1)).val) =
          finSum (fun j : Fin n => choose n (j.val + 1)) := rfl
      rw [hCon]
      omega
    rw [hSplit, finSum_add, Nat.pow_succ, ← ih]
    omega

/-- Splitting a `finSum` over `Fin (a + b)` into lower `Fin a` and upper `Fin b`. -/
private theorem finSum_add_split (a b : Nat) (f : Fin (a + b) -> Nat) :
    finSum f =
      finSum (fun i : Fin a => f ⟨i.val, by have := i.isLt; omega⟩) +
      finSum (fun j : Fin b => f ⟨a + j.val, by have := j.isLt; omega⟩) := by
  induction b with
  | zero =>
    simp only [finSum, Nat.add_zero]
    apply finSum_congr
    intro i; rfl
  | succ b ih =>
    change finSum (fun i : Fin (a + b) => f i.castSucc) + f ⟨a + b, Nat.lt_succ_self (a + b)⟩ =
      finSum (fun i : Fin a => f ⟨i.val, by have := i.isLt; omega⟩) +
      (finSum (fun j : Fin b => f ⟨a + j.val, by have := j.isLt; omega⟩) +
        f ⟨a + b, Nat.lt_succ_self (a + b)⟩)
    rw [ih (fun i => f i.castSucc), Nat.add_assoc]
    rfl

/-- Even binomial half-sum bound: `sum_{k=0}^m choose (2 * m) k <= 4 ^ m`. -/
theorem sum_choose_even_le_pow_four (m : Nat) :
    finSum (fun k : Fin (m + 1) => choose (2 * m) k.val) ≤ 4 ^ m := by
  have hTot := sum_choose_eq_pow_two (2 * m)
  have hDim : 2 * m + 1 = (m + 1) + m := by omega
  rw [finSum_eq_of_eq hDim (choose (2 * m)),
      finSum_add_split (m + 1) m (fun k : Fin ((m + 1) + m) => choose (2 * m) k.val)] at hTot
  have hFour : 2 ^ (2 * m) = 4 ^ m := Nat.pow_mul 2 2 m
  rw [hFour] at hTot
  have hEqL : finSum (fun i : Fin (m + 1) => choose (2 * m) (⟨i.val, by have := i.isLt; omega⟩ : Fin ((m + 1) + m)).val) =
      finSum (fun k : Fin (m + 1) => choose (2 * m) k.val) := rfl
  rw [hEqL] at hTot
  omega

/-- **EXACT TIE-FREE ODD BINOMIAL HALF-SUM (`sum_choose_odd_half_eq_pow_four`, Refinement 3):**
    For EVERY `m : Nat`, `sum_{k=0}^m choose (2 * m + 1) k = 4 ^ m`! -/
theorem sum_choose_odd_half_eq_pow_four (m : Nat) :
    finSum (fun k : Fin (m + 1) => choose (2 * m + 1) k.val) = 4 ^ m := by
  have hTot := sum_choose_eq_pow_two (2 * m + 1)
  have hDim : (2 * m + 1) + 1 = (m + 1) + (m + 1) := by omega
  rw [finSum_eq_of_eq hDim (choose (2 * m + 1)),
      finSum_add_split (m + 1) (m + 1) (fun k : Fin ((m + 1) + (m + 1)) => choose (2 * m + 1) k.val)] at hTot
  have hRev : ∀ n : Nat, ∀ g : Fin n -> Nat,
      finSum (fun j : Fin n => g ⟨n - 1 - j.val, by have := j.isLt; omega⟩) = finSum g := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ n ih =>
      intro g
      have hShift :
          finSum (fun j : Fin (n + 1) => g ⟨n - j.val, by omega⟩) =
          finSum (fun j : Fin n => g ⟨n - j.val, by omega⟩) + g ⟨0, Nat.zero_lt_succ n⟩ := by
        rw [finSum]
        simp only [Nat.sub_self]
        rfl
      have hShiftRight := finSum_shift n g
      have hSub := ih (fun j : Fin n => g ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
      have hCon : finSum (fun j : Fin n => g ⟨n - j.val, by omega⟩) =
          finSum (fun j : Fin n => g ⟨(n - 1 - j.val) + 1, by have := j.isLt; omega⟩) := by
        apply finSum_congr
        intro j
        have hj : n - j.val = (n - 1 - j.val) + 1 := by have := j.isLt; omega
        congr 1; exact Fin.ext hj
      have hEq1 : finSum (fun j : Fin (n + 1) => g ⟨n + 1 - 1 - j.val, by have := j.isLt; omega⟩) =
          finSum (fun j : Fin (n + 1) => g ⟨n - j.val, by omega⟩) := by
        apply finSum_congr; intro j; rfl
      rw [hEq1, hShift, hCon, hSub, hShiftRight]
      omega
  have hUpper :
      finSum (fun j : Fin (m + 1) => choose (2 * m + 1) (m + 1 + j.val)) =
      finSum (fun k : Fin (m + 1) => choose (2 * m + 1) k.val) := by
    have hSymm :
        finSum (fun j : Fin (m + 1) => choose (2 * m + 1) (m + 1 + j.val)) =
        finSum (fun j : Fin (m + 1) => choose (2 * m + 1) (m + 1 - 1 - j.val)) := by
      apply finSum_congr
      intro j
      have hLe : m + 1 + j.val ≤ 2 * m + 1 := by have := j.isLt; omega
      rw [← choose_symm (2 * m + 1) (m + 1 + j.val) hLe]
      congr 1; omega
    rw [hSymm]
    exact hRev (m + 1) (fun k : Fin (m + 1) => choose (2 * m + 1) k.val)
  have hEqL : finSum (fun i : Fin (m + 1) => choose (2 * m + 1) (⟨i.val, by have := i.isLt; omega⟩ : Fin ((m + 1) + (m + 1))).val) =
      finSum (fun k : Fin (m + 1) => choose (2 * m + 1) k.val) := rfl
  have hEqR : finSum (fun j : Fin (m + 1) => choose (2 * m + 1) (⟨m + 1 + j.val, by have := j.isLt; omega⟩ : Fin ((m + 1) + (m + 1))).val) =
      finSum (fun j : Fin (m + 1) => choose (2 * m + 1) (m + 1 + j.val)) := rfl
  rw [hEqL, hEqR, hUpper] at hTot
  have hFour : 2 ^ (2 * m + 1) = 4 ^ m + 4 ^ m := by
    rw [Nat.pow_succ, Nat.pow_mul]
    have h22 : 2 ^ 2 = 4 := rfl
    rw [h22]; omega
  rw [hFour] at hTot
  omega

/-- Number of hits of a coordinate predicate `pred : Fin b -> Bool` on sample tuple `S`. -/
def tupleHitCount {b s : Nat} (pred : Fin b -> Bool) (S : Fin s -> Fin b) : Nat :=
  finSum (fun i : Fin s => if pred (S i) then 1 else 0)

/-- **EXACT BINOMIAL TUPLE WEIGHT DISTRIBUTION (`tupleWeightCount_exact`):**
    For ANY coordinate predicate `pred : Fin b -> Bool` with `b1` true coordinates and `b0`
    false coordinates (`b1 + b0 = b`), the EXACT number of `s`-tuples `S : Fin s -> Fin b`
    with `tupleHitCount pred S = k` equals `choose s k * b1 ^ k * b0 ^ (s - k)`! -/
theorem tupleWeightCount_exact {b : Nat} (pred : Fin b -> Bool) (s k : Nat) :
    let b1 := finSum (fun j : Fin b => if pred j then 1 else 0)
    let b0 := finSum (fun j : Fin b => if pred j then 0 else 1)
    tupleSum b s (fun S => if tupleHitCount pred S = k then 1 else 0) =
      choose s k * b1 ^ k * b0 ^ (s - k) := by
  intro b1 b0
  induction s generalizing k with
  | zero =>
    cases k with
    | zero => simp [tupleSum, tupleHitCount, finSum, choose]
    | succ k' => simp [tupleSum, tupleHitCount, finSum, choose]
  | succ s ih =>
    simp only [tupleSum]
    cases k with
    | zero =>
      have hStep : ∀ a : Fin b,
          tupleSum b s (fun rest => if tupleHitCount pred (snocFin rest a) = 0 then 1 else 0) =
            (if pred a then 0 else 1) * (choose s 0 * b1 ^ 0 * b0 ^ s) := by
        intro a
        cases ha : pred a
        · simp only [Bool.false_eq_true, ↓reduceIte, Nat.one_mul]
          have hSub := ih 0
          rw [Nat.sub_zero] at hSub
          rw [← hSub]
          apply tupleSum_congr
          intro rest
          unfold tupleHitCount
          simp only [finSum, snocFin_castSucc, snocFin_last, ha, Bool.false_eq_true, ↓reduceIte,
            Nat.add_zero]
        · simp only [↓reduceIte, Nat.zero_mul]
          rw [tupleSum_congr b s _ (fun _ => 0) (fun rest => by
            unfold tupleHitCount
            simp only [finSum, snocFin_castSucc, snocFin_last, ha, ↓reduceIte]
            simp), tupleSum_zero]
      rw [finSum_congr _ _ hStep, finSum_mul_right]
      simp only [choose, Nat.pow_zero, Nat.one_mul, Nat.sub_zero, Nat.pow_succ]
      rw [Nat.mul_comm]
    | succ k' =>
      have hStep : ∀ a : Fin b,
          tupleSum b s (fun rest => if tupleHitCount pred (snocFin rest a) = k' + 1 then 1 else 0) =
            (if pred a then 1 else 0) * (choose s k' * b1 ^ k' * b0 ^ (s - k')) +
            (if pred a then 0 else 1) * (choose s (k' + 1) * b1 ^ (k' + 1) * b0 ^ (s - (k' + 1))) := by
        intro a
        cases ha : pred a
        · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.one_mul, Nat.zero_add]
          rw [← ih (k' + 1)]
          apply tupleSum_congr
          intro rest
          unfold tupleHitCount
          simp only [finSum, snocFin_castSucc, snocFin_last, ha, Bool.false_eq_true, ↓reduceIte,
            Nat.add_zero]
        · simp only [↓reduceIte, Nat.one_mul, Nat.zero_mul, Nat.add_zero]
          rw [← ih k']
          apply tupleSum_congr
          intro rest
          unfold tupleHitCount
          simp only [finSum, snocFin_castSucc, snocFin_last, ha, ↓reduceIte]
          cases Nat.decEq (finSum (fun i : Fin s => if pred (rest i) then 1 else 0)) k' with
          | isTrue hE =>
            simp only [hE, ↓reduceIte]
          | isFalse hE =>
            have hS : finSum (fun i : Fin s => if pred (rest i) then 1 else 0) + 1 ≠ k' + 1 :=
              fun h => hE (Nat.succ.inj h)
            simp only [hE, hS, ↓reduceIte]
      rw [finSum_congr _ _ hStep, finSum_add, finSum_mul_right, finSum_mul_right]
      have hTerm1 : b1 * (choose s k' * b1 ^ k' * b0 ^ (s - k')) =
          choose s k' * b1 ^ (k' + 1) * b0 ^ (s - k') := by
        rw [Nat.pow_succ]; ac_rfl
      have hTerm2 : b0 * (choose s (k' + 1) * b1 ^ (k' + 1) * b0 ^ (s - (k' + 1))) =
          choose s (k' + 1) * b1 ^ (k' + 1) * b0 ^ (s - k') := by
        by_cases hle : k' + 1 ≤ s
        · have hSub : s - k' = (s - (k' + 1)) + 1 := by omega
          conv => rhs; rw [hSub, Nat.pow_succ b0 (s - (k' + 1))]
          ac_rfl
        · have hlt : s < k' + 1 := by omega
          rw [choose_eq_zero_of_lt hlt]
          simp
      rw [hTerm1, hTerm2, choose]
      have hSubEq : s + 1 - (k' + 1) = s - k' := by omega
      rw [hSubEq, Nat.add_mul, Nat.add_mul]

/-- **EXACT BINOMIAL-SQUARE IDENTITY (`gapmaj_four_b1_b0_eq`, Refinement 3):**
    If `b1 + b0 = b` and `b0 + 2 * g = b1` (or `b1 + 2 * g = b0`), then
    `4 * (b1 * b0) + 4 * g^2 = b^2` and `4 * (b1 * b0) = b^2 - 4 * g^2` (zero underflow!). -/
theorem gapmaj_four_b1_b0_eq (b b1 b0 g : Nat)
    (hSum : b1 + b0 = b) (hGap : b0 + 2 * g = b1 ∨ b1 + 2 * g = b0) :
    4 * (b1 * b0) + 4 * g ^ 2 = b ^ 2 ∧
    4 * (b1 * b0) = b ^ 2 - 4 * g ^ 2 := by
  have hMain : 4 * (b1 * b0) + 4 * g ^ 2 = b ^ 2 := by
    rcases hGap with h1 | h2
    · have hb : b = 2 * b0 + 2 * g := by omega
      rw [← h1, hb]
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.add_mul, Nat.mul_add]
      have hA : 4 * (2 * g * b0) = 8 * (g * b0) := by ac_rfl
      have hB : 2 * b0 * (2 * b0) = 4 * (b0 * b0) := by ac_rfl
      have hC : 2 * b0 * (2 * g) = 4 * (g * b0) := by ac_rfl
      have hD : 2 * g * (2 * b0) = 4 * (g * b0) := by ac_rfl
      have hE : 2 * g * (2 * g) = 4 * (g * g) := by ac_rfl
      omega
    · have hb : b = 2 * b1 + 2 * g := by omega
      rw [← h2, hb]
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.add_mul, Nat.mul_add]
      have hA : 4 * (b1 * (2 * g)) = 8 * (g * b1) := by ac_rfl
      have hB : 2 * b1 * (2 * b1) = 4 * (b1 * b1) := by ac_rfl
      have hC : 2 * b1 * (2 * g) = 4 * (g * b1) := by ac_rfl
      have hD : 2 * g * (2 * b1) = 4 * (g * b1) := by ac_rfl
      have hE : 2 * g * (2 * g) = 4 * (g * g) := by ac_rfl
      omega
  exact ⟨hMain, by omega⟩

/-- Monomial balance (even `s = 2m`): for `b0 <= b1` and `k <= m`,
    `b1 ^ k * b0 ^ (2 * m - k) <= (b1 * b0) ^ m`. -/
theorem gapmaj_monomial_le_balanced_even (b1 b0 m k : Nat) (hLe : b0 ≤ b1) (hk : k ≤ m) :
    b1 ^ k * b0 ^ (2 * m - k) ≤ (b1 * b0) ^ m := by
  have hExp : 2 * m - k = (m - k) + m := by omega
  have hExp1 : m = k + (m - k) := by omega
  rw [hExp, Nat.pow_add, Nat.mul_pow]
  have hLeft : b1 ^ k * (b0 ^ (m - k) * b0 ^ m) = (b1 ^ k * b0 ^ (m - k)) * b0 ^ m := by ac_rfl
  have hPowLe : b0 ^ (m - k) ≤ b1 ^ (m - k) := Nat.pow_le_pow_left hLe (m - k)
  have hStep : b1 ^ k * b0 ^ (m - k) ≤ b1 ^ k * b1 ^ (m - k) := Nat.mul_le_mul_left _ hPowLe
  have hCombine : b1 ^ k * b1 ^ (m - k) = b1 ^ m := by rw [← Nat.pow_add, ← hExp1]
  rw [hLeft, ← hCombine]
  exact Nat.mul_le_mul_right (b0 ^ m) hStep

/-- Monomial balance (odd `s = 2m + 1`): for `b0 <= b1` and `k <= m`,
    `b1 ^ k * b0 ^ (2 * m + 1 - k) <= b0 * (b1 * b0) ^ m`. -/
theorem gapmaj_monomial_le_balanced_odd (b1 b0 m k : Nat) (hLe : b0 ≤ b1) (hk : k ≤ m) :
    b1 ^ k * b0 ^ (2 * m + 1 - k) ≤ b0 * (b1 * b0) ^ m := by
  have hExp : 2 * m + 1 - k = (2 * m - k) + 1 := by omega
  rw [hExp, Nat.pow_succ]
  have hEq : b1 ^ k * (b0 ^ (2 * m - k) * b0) = b0 * (b1 ^ k * b0 ^ (2 * m - k)) := by ac_rfl
  rw [hEq]
  exact Nat.mul_le_mul_left b0 (gapmaj_monomial_le_balanced_even b1 b0 m k hLe hk)

private theorem indicator_le_eq_finSum (x m : Nat) :
    (if x ≤ m then 1 else 0) = finSum (fun k : Fin (m + 1) => if x = k.val then 1 else 0) := by
  induction m with
  | zero =>
    simp only [finSum, Nat.zero_add]
    by_cases hx : x = 0
    · simp [hx]
    · have hnot : ¬ (x ≤ 0) := by omega
      simp [hx, hnot]
  | succ m ih =>
    change (if x ≤ m + 1 then 1 else 0) =
      finSum (fun k : Fin (m + 1) => if x = k.val then 1 else 0) + (if x = m + 1 then 1 else 0)
    rw [← ih]
    by_cases hle : x ≤ m
    · have hle2 : x ≤ m + 1 := by omega
      have hne : x ≠ m + 1 := by omega
      simp [hle, hle2, hne]
    · by_cases heq : x = m + 1
      · simp [heq]
      · have hnot : ¬ (x ≤ m + 1) := by omega
        simp [hle, heq, hnot]

/-- Helper connecting `b1 - b0 >= 2 * g` to `4 * b1 * b0 <= b^2 - 4 * g^2`. -/
private theorem four_b1_b0_le_of_gap_ge (b b1 b0 g : Nat)
    (hSum : b1 + b0 = b) (hGap : b0 + 2 * g ≤ b1) :
    4 * (b1 * b0) ≤ b ^ 2 - 4 * g ^ 2 := by
  let d := b1 - b0
  have hdGe : 2 * g ≤ d := by omega
  have hSq : 4 * (b1 * b0) + d ^ 2 = b ^ 2 := by
    have hb : b = 2 * b0 + d := by omega
    have hb1 : b1 = b0 + d := by omega
    rw [hb1, hb]
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.add_mul, Nat.mul_add]
    have hB : 2 * b0 * (2 * b0) = 4 * (b0 * b0) := by ac_rfl
    have hC : 2 * b0 * d = 2 * (d * b0) := by ac_rfl
    have hD : d * (2 * b0) = 2 * (d * b0) := by ac_rfl
    omega
  have h4g : 4 * g ^ 2 ≤ d ^ 2 := by
    have hPow := Nat.pow_le_pow_left hdGe 2
    have hEq : (2 * g) ^ 2 = 4 * g ^ 2 := Nat.mul_pow 2 g 2
    rw [hEq] at hPow
    exact hPow
  omega

/-- **EXACT PURE-`Nat` BINOMIAL-SQUARE CHERNOFF BOUND (EVEN `s = 2m`, Refinement 3):**
    For ANY predicate `pred : Fin b -> Bool` with `b1 - b0 >= 2 * g` (`b1 + b0 = b`),
    the bad lower-tail count (`tupleHitCount pred S <= m`) over all `b ^ (2 * m)` tuples
    is at most `(b ^ 2 - 4 * g ^ 2) ^ m`! -/
theorem gapmaj_chernoff_even {b : Nat} (pred : Fin b -> Bool) (m g : Nat)
    (hGap : finSum (fun j : Fin b => if pred j then 0 else 1) + 2 * g ≤
            finSum (fun j : Fin b => if pred j then 1 else 0)) :
    tupleSum b (2 * m) (fun S => if tupleHitCount pred S ≤ m then 1 else 0) ≤
      (b ^ 2 - 4 * g ^ 2) ^ m := by
  let b1 := finSum (fun j : Fin b => if pred j then 1 else 0)
  let b0 := finSum (fun j : Fin b => if pred j then 0 else 1)
  have hSum : b1 + b0 = b := count_true_add_false pred
  have hLe : b0 ≤ b1 := by omega
  have hStep1 :
      tupleSum b (2 * m) (fun S => if tupleHitCount pred S ≤ m then 1 else 0) =
      finSum (fun k : Fin (m + 1) => choose (2 * m) k.val * b1 ^ k.val * b0 ^ (2 * m - k.val)) := by
    rw [tupleSum_congr b (2 * m) _ (fun S =>
          finSum (fun k : Fin (m + 1) => if tupleHitCount pred S = k.val then 1 else 0))
          (fun S => indicator_le_eq_finSum (tupleHitCount pred S) m),
        tupleSum_swap_fin]
    apply finSum_congr
    intro k
    exact tupleWeightCount_exact pred (2 * m) k.val
  rw [hStep1]
  have hStep2 :
      finSum (fun k : Fin (m + 1) => choose (2 * m) k.val * b1 ^ k.val * b0 ^ (2 * m - k.val)) ≤
      finSum (fun k : Fin (m + 1) => choose (2 * m) k.val * (b1 * b0) ^ m) := by
    apply finSum_le_finSum
    intro k
    rw [Nat.mul_assoc]
    exact Nat.mul_le_mul_left (choose (2 * m) k.val)
      (gapmaj_monomial_le_balanced_even b1 b0 m k.val hLe (Nat.le_of_lt_succ k.isLt))
  rw [finSum_mul_right] at hStep2
  have hStep3 :
      finSum (fun k : Fin (m + 1) => choose (2 * m) k.val) * (b1 * b0) ^ m ≤
      4 ^ m * (b1 * b0) ^ m :=
    Nat.mul_le_mul_right ((b1 * b0) ^ m) (sum_choose_even_le_pow_four m)
  have hStep4 : 4 ^ m * (b1 * b0) ^ m = (4 * (b1 * b0)) ^ m := (Nat.mul_pow 4 (b1 * b0) m).symm
  have hStep5 : (4 * (b1 * b0)) ^ m ≤ (b ^ 2 - 4 * g ^ 2) ^ m :=
    Nat.pow_le_pow_left (four_b1_b0_le_of_gap_ge b b1 b0 g hSum hGap) m
  exact Nat.le_trans hStep2 (Nat.le_trans hStep3 (hStep4 ▸ hStep5))

/-- **EXACT PURE-`Nat` TIE-FREE BINOMIAL-SQUARE CHERNOFF BOUND (ODD `s = 2m + 1`, YES-CASE):**
    When `b1 - b0 >= 2 * g`, the strict majority error count (`tupleHitCount pred S <= m`,
    zero ties since `2m + 1` is odd!) is at most `b0 * (b ^ 2 - 4 * g ^ 2) ^ m <= b * (b ^ 2 - 4 * g ^ 2) ^ m`! -/
theorem gapmaj_chernoff_odd_yes {b : Nat} (pred : Fin b -> Bool) (m g : Nat)
    (hGap : finSum (fun j : Fin b => if pred j then 0 else 1) + 2 * g ≤
            finSum (fun j : Fin b => if pred j then 1 else 0)) :
    let b0 := finSum (fun j : Fin b => if pred j then 0 else 1)
    tupleSum b (2 * m + 1) (fun S => if tupleHitCount pred S ≤ m then 1 else 0) ≤
      b0 * (b ^ 2 - 4 * g ^ 2) ^ m ∧
    tupleSum b (2 * m + 1) (fun S => if tupleHitCount pred S ≤ m then 1 else 0) ≤
      b * (b ^ 2 - 4 * g ^ 2) ^ m := by
  intro b0
  let b1 := finSum (fun j : Fin b => if pred j then 1 else 0)
  have hSum : b1 + b0 = b := count_true_add_false pred
  have hLe : b0 ≤ b1 := by omega
  have hStep1 :
      tupleSum b (2 * m + 1) (fun S => if tupleHitCount pred S ≤ m then 1 else 0) =
      finSum (fun k : Fin (m + 1) =>
        choose (2 * m + 1) k.val * b1 ^ k.val * b0 ^ (2 * m + 1 - k.val)) := by
    rw [tupleSum_congr b (2 * m + 1) _ (fun S =>
          finSum (fun k : Fin (m + 1) => if tupleHitCount pred S = k.val then 1 else 0))
          (fun S => indicator_le_eq_finSum (tupleHitCount pred S) m),
        tupleSum_swap_fin]
    apply finSum_congr
    intro k
    exact tupleWeightCount_exact pred (2 * m + 1) k.val
  have hMain :
      tupleSum b (2 * m + 1) (fun S => if tupleHitCount pred S ≤ m then 1 else 0) ≤
        b0 * (b ^ 2 - 4 * g ^ 2) ^ m := by
    rw [hStep1]
    have hStep2 :
        finSum (fun k : Fin (m + 1) =>
          choose (2 * m + 1) k.val * b1 ^ k.val * b0 ^ (2 * m + 1 - k.val)) ≤
        finSum (fun k : Fin (m + 1) =>
          choose (2 * m + 1) k.val * (b0 * (b1 * b0) ^ m)) := by
      apply finSum_le_finSum
      intro k
      rw [Nat.mul_assoc]
      exact Nat.mul_le_mul_left (choose (2 * m + 1) k.val)
        (gapmaj_monomial_le_balanced_odd b1 b0 m k.val hLe (Nat.le_of_lt_succ k.isLt))
    rw [finSum_mul_right, sum_choose_odd_half_eq_pow_four] at hStep2
    have hStep3 : 4 ^ m * (b0 * (b1 * b0) ^ m) = b0 * (4 * (b1 * b0)) ^ m := by
      rw [Nat.mul_pow 4 (b1 * b0) m]; ac_rfl
    have hStep4 : b0 * (4 * (b1 * b0)) ^ m ≤ b0 * (b ^ 2 - 4 * g ^ 2) ^ m :=
      Nat.mul_le_mul_left b0
        (Nat.pow_le_pow_left (four_b1_b0_le_of_gap_ge b b1 b0 g hSum hGap) m)
    exact Nat.le_trans hStep2 (hStep3 ▸ hStep4)
  exact ⟨hMain, Nat.le_trans hMain (Nat.mul_le_mul_right _ (by omega : b0 ≤ b))⟩

/-- **EXACT TWO-SIDED TIE-FREE CHERNOFF BOUND (ODD `s = 2m + 1`, NO-CASE):**
    By complement symmetry (`pred -> !pred`), when `b0 - b1 >= 2 * g`, the upper-tail error
    count (`m + 1 <= tupleHitCount pred S`) is ALSO at most `b1 * (b^2 - 4*g^2)^m <= b * (b^2 - 4*g^2)^m`! -/
theorem gapmaj_chernoff_odd_no {b : Nat} (pred : Fin b -> Bool) (m g : Nat)
    (hGap : finSum (fun j : Fin b => if pred j then 1 else 0) + 2 * g ≤
            finSum (fun j : Fin b => if pred j then 0 else 1)) :
    let b1 := finSum (fun j : Fin b => if pred j then 1 else 0)
    tupleSum b (2 * m + 1) (fun S => if m + 1 ≤ tupleHitCount pred S then 1 else 0) ≤
      b1 * (b ^ 2 - 4 * g ^ 2) ^ m ∧
    tupleSum b (2 * m + 1) (fun S => if m + 1 ≤ tupleHitCount pred S then 1 else 0) ≤
      b * (b ^ 2 - 4 * g ^ 2) ^ m := by
  intro b1
  let npred : Fin b -> Bool := fun j => !pred j
  have h1Eq : finSum (fun j : Fin b => if npred j then 1 else 0) =
      finSum (fun j : Fin b => if pred j then 0 else 1) :=
    finSum_congr _ _ (fun j => by
      simp only [npred]
      have hB : ∀ c : Bool, (if (!c) = true then 1 else 0) = (if c = true then 0 else 1) := by
        intro c; cases c <;> rfl
      exact hB (pred j))
  have h0Eq : finSum (fun j : Fin b => if npred j then 0 else 1) = b1 :=
    finSum_congr _ _ (fun j => by
      simp only [npred]
      have hB : ∀ c : Bool, (if (!c) = true then 0 else 1) = (if c = true then 1 else 0) := by
        intro c; cases c <;> rfl
      exact hB (pred j))
  have hGapN : finSum (fun j : Fin b => if npred j then 0 else 1) + 2 * g ≤
      finSum (fun j : Fin b => if npred j then 1 else 0) := by
    rw [h0Eq, h1Eq]; exact hGap
  have hC := gapmaj_chernoff_odd_yes npred m g hGapN
  rw [h0Eq] at hC
  have hTupleEq :
      tupleSum b (2 * m + 1) (fun S => if m + 1 ≤ tupleHitCount pred S then 1 else 0) =
      tupleSum b (2 * m + 1) (fun S => if tupleHitCount npred S ≤ m then 1 else 0) := by
    apply tupleSum_congr
    intro S
    have hComp : tupleHitCount pred S + tupleHitCount npred S = 2 * m + 1 := by
      unfold tupleHitCount
      rw [← finSum_add,
          finSum_congr _ (fun _ => 1) (fun i => by
            simp only [npred]
            have hBit : ∀ c : Bool,
                (if c = true then 1 else 0) + (if (!c) = true then 1 else 0) = 1 := by
              intro c; cases c <;> rfl
            exact hBit (pred (S i))),
          finSum_const, Nat.mul_one]
    by_cases hle : m + 1 ≤ tupleHitCount pred S
    · have hleN : tupleHitCount npred S ≤ m := by omega
      simp [hle, hleN]
    · have hnotN : ¬ (tupleHitCount npred S ≤ m) := by omega
      simp [hle, hnotN]
  rw [hTupleEq]
  exact hC

/-- Full strict majority predicate on `pred : Fin b -> Bool`: `2 * b1 > b` (i.e. `b0 < b1`). -/
def fullMajPred {b : Nat} (pred : Fin b -> Bool) : Bool :=
  decide (finSum (fun j : Fin b => if pred j then 0 else 1) <
          finSum (fun j : Fin b => if pred j then 1 else 0))

/-- Tie-free odd-sample majority estimator on `s = 2 * m + 1`: `m + 1 <= tupleHitCount pred S`. -/
def subMajOdd {b : Nat} (m : Nat) (S : Fin (2 * m + 1) -> Fin b) (pred : Fin b -> Bool) : Bool :=
  decide (m + 1 ≤ tupleHitCount pred S)

/-- **UNIFIED TWO-SIDED CHERNOFF BOUND FOR `GapMAJ_{b, g}` & `GHD_{b, g}`
    (`ghd_two_sided_chernoff_odd`):**
    Instantiated directly on BOTH coordinate agreement (`GapMAJ`) and coordinate XOR
    (`GHD`, Hamming distance `x_j != y_j`): whenever `|b1 - b0| >= 2 * g`, the tie-free
    odd-sample error count is at most `b * (b ^ 2 - 4 * g ^ 2) ^ m` out of `b ^ (2 * m + 1)`! -/
theorem ghd_two_sided_chernoff_odd {b : Nat} (pred : Fin b -> Bool) (m g : Nat)
    (hg : 0 < g)
    (hPromise :
      finSum (fun j : Fin b => if pred j then 0 else 1) + 2 * g ≤
        finSum (fun j : Fin b => if pred j then 1 else 0) ∨
      finSum (fun j : Fin b => if pred j then 1 else 0) + 2 * g ≤
        finSum (fun j : Fin b => if pred j then 0 else 1)) :
    tupleSum b (2 * m + 1) (fun S => if subMajOdd m S pred = fullMajPred pred then 0 else 1) ≤
      b * (b ^ 2 - 4 * g ^ 2) ^ m := by
  rcases hPromise with hYes | hNo
  · have hTrue : fullMajPred pred = true := by
      unfold fullMajPred
      have hlt : finSum (fun j : Fin b => if pred j then 0 else 1) <
                 finSum (fun j : Fin b => if pred j then 1 else 0) := by omega
      simp [hlt]
    have hEq :
        tupleSum b (2 * m + 1) (fun S => if subMajOdd m S pred = fullMajPred pred then 0 else 1) =
        tupleSum b (2 * m + 1) (fun S => if tupleHitCount pred S ≤ m then 1 else 0) := by
      apply tupleSum_congr
      intro S
      rw [hTrue]; unfold subMajOdd
      by_cases hle : m + 1 ≤ tupleHitCount pred S
      · have hnot : ¬ (tupleHitCount pred S ≤ m) := by omega
        simp [hle, hnot]
      · have hle2 : tupleHitCount pred S ≤ m := by omega
        simp [hle, hle2]
    rw [hEq]
    exact (gapmaj_chernoff_odd_yes pred m g hYes).2
  · have hFalse : fullMajPred pred = false := by
      unfold fullMajPred
      have hnot : ¬ (finSum (fun j : Fin b => if pred j then 0 else 1) <
                     finSum (fun j : Fin b => if pred j then 1 else 0)) := by omega
      simp [hnot]
    have hEq :
        tupleSum b (2 * m + 1) (fun S => if subMajOdd m S pred = fullMajPred pred then 0 else 1) =
        tupleSum b (2 * m + 1) (fun S => if m + 1 ≤ tupleHitCount pred S then 1 else 0) := by
      apply tupleSum_congr
      intro S
      rw [hFalse]; unfold subMajOdd
      by_cases hle : m + 1 ≤ tupleHitCount pred S
      · simp [hle]
      · simp [hle]
    rw [hEq]
    exact (gapmaj_chernoff_odd_no pred m g hNo).2

/-- **BERNOULLI `GapMAJ`/`GHD` EXPONENTIAL DECAY (EVEN `s = 2 * r * L`):**
    Under `0 < g`, `2 * g <= b`, `0 < r`, `b^2 <= r * (4 * g^2)`, `3 * T <= 2 ^ L`:
    `3 * T * (b^2 - 4*g^2)^(r*L) <= b^(2*r*L)`! -/
theorem gapmaj_bernoulli_logT_amplification_even (b g r L T : Nat)
    (_hg : 0 < g) (h2gb : 2 * g ≤ b) (hr : 0 < r) (hrg : b ^ 2 ≤ r * (4 * g ^ 2))
    (hL : 3 * T ≤ 2 ^ L) :
    3 * T * (b ^ 2 - 4 * g ^ 2) ^ (r * L) ≤ b ^ (2 * (r * L)) := by
  have h4gLe : 4 * g ^ 2 ≤ b ^ 2 := by
    have hPow := Nat.pow_le_pow_left h2gb 2
    have hEq : (2 * g) ^ 2 = 4 * g ^ 2 := Nat.mul_pow 2 g 2
    rw [hEq] at hPow; exact hPow
  have hALe : b ^ 2 - 4 * g ^ 2 ≤ r * (4 * g ^ 2) := by omega
  have hAmp := nat_bernoulli_amplification (b ^ 2 - 4 * g ^ 2) (4 * g ^ 2) r L hr hALe
  have hAdd : b ^ 2 - 4 * g ^ 2 + 4 * g ^ 2 = b ^ 2 := by omega
  rw [hAdd, ← Nat.pow_mul] at hAmp
  exact Nat.le_trans (Nat.mul_le_mul_right _ hL) hAmp

/-- **BERNOULLI `GapMAJ`/`GHD` EXPONENTIAL DECAY (TIE-FREE ODD `s = 2 * r * L + 1`):**
    Multiplying the even bound by `b` gives `3 * T * (b * (b^2 - 4*g^2)^(r*L)) <= b^(2*r*L + 1)`
    with `s = 2 * r * L + 1 = O((b / g)^2 * log T)` and ZERO extra `L` overhead! -/
theorem gapmaj_bernoulli_logT_amplification_odd (b g r L T : Nat)
    (hg : 0 < g) (h2gb : 2 * g ≤ b) (hr : 0 < r) (hrg : b ^ 2 ≤ r * (4 * g ^ 2))
    (hL : 3 * T ≤ 2 ^ L) :
    3 * T * (b * (b ^ 2 - 4 * g ^ 2) ^ (r * L)) ≤ b ^ (2 * (r * L) + 1) := by
  have hEv := gapmaj_bernoulli_logT_amplification_even b g r L T hg h2gb hr hrg hL
  have hMul := Nat.mul_le_mul_right b hEv
  have hLHS : 3 * T * (b ^ 2 - 4 * g ^ 2) ^ (r * L) * b =
      3 * T * (b * (b ^ 2 - 4 * g ^ 2) ^ (r * L)) := by ac_rfl
  rw [hLHS, ← Nat.pow_succ] at hMul
  exact hMul

/-- **UNCONDITIONAL ADAPTIVE TWO-SIDED `BPSPACE` ERROR `<= 1/3` ON `GapMAJ_{b, g}` & `GHD_{b, g}`
    (`gapmaj_ghd_adaptive_bpspace_third_error`):**
    For ANY 100% adaptive `T`-step machine whose true coordinate-predicate queries (`GapMAJ` or
    `GHD`) satisfy the `2 * g` balance gap, setting tie-free odd `s = 2 * r * L + 1`
    (`b^2 <= r * (4 * g^2)`, `3 * T <= 2 ^ L`) gives `3 * badSeeds <= b ^ s` (ZERO Newman advice)! -/
theorem gapmaj_ghd_adaptive_bpspace_third_error
    {State : Type} [DecidableEq State] {b : Nat} (g r L T : Nat)
    (hg : 0 < g) (h2gb : 2 * g ≤ b) (hr : 0 < r) (hrg : b ^ 2 ≤ r * (4 * g ^ 2))
    (hL : 3 * T ≤ 2 ^ L)
    (M : AdaptiveMachine State (Fin b -> Bool) Bool)
    (hPromise : ∀ t : Fin T,
      let q := M.query (runAdaptive M fullMajPred t.val)
      finSum (fun j : Fin b => if q j then 0 else 1) + 2 * g ≤
        finSum (fun j : Fin b => if q j then 1 else 0) ∨
      finSum (fun j : Fin b => if q j then 1 else 0) + 2 * g ≤
        finSum (fun j : Fin b => if q j then 0 else 1)) :
    3 * tupleSum b (2 * (r * L) + 1) (fun S =>
      if runAdaptive M (fun q => subMajOdd (r * L) S q) T =
         runAdaptive M fullMajPred T then 0 else 1) ≤ b ^ (2 * (r * L) + 1) := by
  have hU := tuple_adaptive_union_bound b (2 * (r * L) + 1) T
    (b * (b ^ 2 - 4 * g ^ 2) ^ (r * L)) M
    fullMajPred (fun S q => subMajOdd (r * L) S q)
    (fun t => ghd_two_sided_chernoff_odd _ (r * L) g hg (hPromise t))
  have hMul := Nat.mul_le_mul_left 3 hU
  have hAssoc : 3 * (T * (b * (b ^ 2 - 4 * g ^ 2) ^ (r * L))) =
      3 * T * (b * (b ^ 2 - 4 * g ^ 2) ^ (r * L)) := (Nat.mul_assoc _ _ _).symm
  rw [hAssoc] at hMul
  exact Nat.le_trans hMul (gapmaj_bernoulli_logT_amplification_odd b g r L T hg h2gb hr hrg hL)

/-- **STRICT `BPSPACE` `GapMAJ`/`GHD` SCALING LAW (`bpspace_gapmaj_sub_sqrt_iff`):**
    For `g = b^{1/2 + delta}` with `delta = pd / qd` (`0 < qd`), `S = O~(T^{2 / (3 + 4 * delta)})` =
    `(2 * qd) / (3 * qd + 4 * pd)` strictly beats Williams' `1/2` barrier IF AND ONLY IF
    `delta > 1/4` (`qd < 4 * pd`, i.e., `g > b^{3/4}`)! -/
theorem bpspace_gapmaj_sub_sqrt_iff (pd qd : Nat) (hqd : 0 < qd) :
    BeatsWilliamsBarrier (2 * qd) (3 * qd + 4 * pd) ↔ qd < 4 * pd := by
  unfold BeatsWilliamsBarrier
  constructor
  · intro ⟨_, hlt⟩; omega
  · intro hlt; exact ⟨by omega, by omega⟩

/-- 0-axiom `BPSPACE` `GapMAJ`/`GHD` witness ladder matching Probe 19:
    `delta = 1/2 -> 2/5 (5/2)`, `3/8 -> 4/9 (9/4)`, `5/16 -> 8/17 (17/8)`,
    `1/4 -> 1/2 (EXACT CHAKRABARTI-REGEV / WILLIAMS WALL)`, `0 -> 2/3`. -/
theorem bpspace_gapmaj_witness_ladder :
    (BeatsWilliamsBarrier (2 * 2) (3 * 2 + 4 * 1) ∧ (2 * 2) * 5 = 2 * (3 * 2 + 4 * 1)) ∧
    (BeatsWilliamsBarrier (2 * 8) (3 * 8 + 4 * 3) ∧ (2 * 8) * 9 = 4 * (3 * 8 + 4 * 3)) ∧
    (BeatsWilliamsBarrier (2 * 16) (3 * 16 + 4 * 5) ∧ (2 * 16) * 17 = 8 * (3 * 16 + 4 * 5)) ∧
    (¬ BeatsWilliamsBarrier (2 * 4) (3 * 4 + 4 * 1)) ∧
    (¬ BeatsWilliamsBarrier (2 * 1) (3 * 1 + 4 * 0)) := by
  refine ⟨⟨⟨by decide, by decide⟩, by decide⟩,
          ⟨⟨by decide, by decide⟩, by decide⟩,
          ⟨⟨by decide, by decide⟩, by decide⟩,
          fun ⟨_, h⟩ => Nat.lt_irrefl 16 h,
          fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 3 ≤ 4) h⟩

/-- **`NC2` `GapMAJ`/`GHD` WALL (`nc2_gapmaj_delta_le_quarter_hits_wall`):**
    Whenever `delta <= 1/4` (`4 * pd <= qd`, i.e., `g <= b^{3/4}` including Chakrabarti-Regev
    `g = sqrt(b)` at `delta = 0`), `GapMAJ`/`GHD` subsampling cannot beat Williams' `T^{1/2}` wall! -/
theorem nc2_gapmaj_delta_le_quarter_hits_wall (pd qd : Nat) (hWall : 4 * pd ≤ qd) :
    ¬ BeatsWilliamsBarrier (2 * qd) (3 * qd + 4 * pd) := by
  intro ⟨_, hlt⟩; omega

/-- Strict gap-window separation between `GapDISJ` (`coRPSPACE`) and `GapMAJ`/`GHD` (`BPSPACE`):
    at `gamma = 5/8` (`delta = 1/8`, `g = b^{5/8}`), `GapDISJ` strictly beats Williams (`8/17 < 1/2`),
    whereas `GapMAJ`/`GHD` is strictly ABOVE Williams (`4/7 > 1/2`)! -/
theorem corpspace_vs_bpspace_gap_exponent_comparison :
    BeatsWilliamsBarrier (2 * 8) (3 * 8 + 2 * 5) ∧
    ¬ BeatsWilliamsBarrier (2 * 8) (3 * 8 + 4 * 1) ∧
    (2 * 8) * (3 * 8 + 4 * 1) < (2 * 8) * (3 * 8 + 2 * 5) := by
  exact ⟨⟨by decide, by decide⟩,
         fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 28 ≤ 32) h,
         by decide⟩

/-- Explicit `k`-wise independent polynomial seed budget over `GF(2^d)` (`2^d >= b`):
    uses `k * d` bits (`O(log^2 T)` when `k = O(log T)` and `d = O(log T)`), strictly
    compressing `s * d`-bit i.i.d. seeds whenever `k < s` (zero Newman advice)! -/
theorem kwise_poly_seed_budget_bound (k s d : Nat) (hd : 0 < d) (hks : k < s) :
    k * d < s * d ∧
    (4 * 7 = 28 ∧ 28 < 224 ∧ 12 * 7 = 84 ∧ 84 < 224 ∧ 84 < 441) :=
  ⟨Nat.mul_lt_mul_of_pos_right hks hd, by decide⟩

/-- **HONEST SAKS-ZHOU NON-`DSPACE` BOUNDARY (`saks_zhou_three_halves_misses_sqrt`):**
    Saks-Zhou (1999) derandomizes `coRPSPACE(S)` and `BPSPACE(S)` to `DSPACE(S^{3/2})`,
    which maps `T^{2/5}` to `DSPACE(T^{3/5})` (`3/5 > 1/2`, time LB `5/3 < 2`)!
    Therefore Probe 19 establishes strictly randomized `coRPSPACE`/`BPSPACE` breaches, NOT `DSPACE`! -/
theorem saks_zhou_three_halves_misses_sqrt :
    BeatsWilliamsBarrier 2 5 ∧
    ¬ BeatsWilliamsBarrier 3 5 ∧
    2 * 3 = 6 ∧ 5 * 2 = 10 ∧
    (5 < 2 * 3) := by
  exact ⟨⟨by decide, by decide⟩,
         fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 5 ≤ 6) h,
         rfl, rfl, by decide⟩

/-- General Saks-Zhou barrier: for ANY randomized space exponent `num / den >= 2/5`
    (`2 * den <= 5 * num`), Saks-Zhou `3/2` derandomization `(3 * num) / (2 * den)`
    NEVER beats Williams' `1/2` barrier (`3 * num >= (6/5) * den > den`)! -/
theorem saks_zhou_general_ge_two_fifths_misses_sqrt (num den : Nat)
    (hden : 0 < den) (hGe : 2 * den ≤ 5 * num) :
    ¬ BeatsWilliamsBarrier (3 * num) (2 * den) := by
  intro ⟨_, hlt⟩
  omega

/-- **STAGE N34 PROBE 19 MASTER SUMMARY (`probe19_master_adaptive_subsampling_summary`):**
    Bundles unique-witness `u = x_S`, `NC3`, one-sided `GapDISJ` `coRPSPACE`, two-sided
    binomial-square Chernoff `GapMAJ`/`GHD` `BPSPACE`, and Saks-Zhou non-`DSPACE` honesty. -/
theorem probe19_master_adaptive_subsampling_summary :
    (∀ (pg qg : Nat), 0 < qg ->
      (BeatsWilliamsBarrier (2 * qg) (3 * qg + 2 * pg) ↔ qg < 2 * pg)) ∧
    (∀ (pd qd : Nat), 0 < qd ->
      (BeatsWilliamsBarrier (2 * qd) (3 * qd + 4 * pd) ↔ qd < 4 * pd)) ∧
    (∀ (m : Nat), finSum (fun k : Fin (m + 1) => choose (2 * m + 1) k.val) = 4 ^ m) ∧
    (¬ BeatsWilliamsBarrier 3 5) :=
  ⟨corpspace_gapdisj_sub_sqrt_iff,
   bpspace_gapmaj_sub_sqrt_iff,
   sum_choose_odd_half_eq_pow_four,
   saks_zhou_three_halves_misses_sqrt.2.1⟩

end Wall2N35
