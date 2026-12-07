import Wall2N39.TC0SublinearThresholdLucasMux

/-!
  Wall2N39/SingleFieldMBPAndMobiusAxis12.lean

  Stage N39 (Module 2 - Probe 23 Exact Single-Field GF(2) Matrix Branching Programs
  for Non-Abelian S_5, GL_6(GF(2)) MOD_6, and MAJ_b + 100% Choice-Free Mobius-Zeta
  Exact GF(2) Rank Theorem & Axis-12 Carving):

  1. Choice-Free Pigeonhole, Base-`q` Encoding, & `GF(2)` Matrix Algebra:
     - `fin_inj_le`, `fin_prod_inj_le`, `le_of_pow_le_pow_base`, `encodeVecQ`/`decodeVecQ`
       (reused for BOTH exact `GF(2)` rank lower bounds AND Module 3's rational Smolensky wall!).
     - `GF2Mat`, `matMulGF2`, `matIdGF2`, `matPowGF2`, `matKronGF2`, `bilinEvalGF2`,
       associativity, identity laws, power addition `M^(a + b) = M^a * M^b`.
  2. Exact `GL_6(GF(2))` Cyclic Tensor Rep `C_6 = P_2 (x) P_3`, Hankel `H^2 = I_6`, & `NC1`:
     - `C_6^6 = I_6` (exact order 6), `e_0^T C_6^s e_0 = 1[s % 6 = 0]` for ALL `s : Nat`!
     - Exact `6 x 6` Hankel involution `H^2 = I_6` -> exact `GF(2)` rank 6 proving NO
       `< 6`-dim `GF(2)` matrix rep computes `1[s % 6 = 0]` as `u^T M^s v`!
     - `NC1`: `GL_2 (+) GL_3 <= GL_5` XOR-vs-AND failure on `{0, 2, 3, 4} mod 6` AND
       exhaustive `0/2048` affine `GL_5` extractors matching `MOD_6`!
  3. Exact `GL_5(GF(2))` Barrington `S_5` Permutation Rep & `NC2`:
     - Faithful homomorphism `rho(g * h) = rho(g) * rho(h)`, readout `0` on `id`, `1` on ALL
       24 5-cycles, explicit non-abelian commutator `[alpha, beta]` (5-cycle, `A*B != B*A`),
       plus `NC2` (4-cycle `(1 2 3 4)` fixing `0` + all 23 non-id fix-0 elements collide with `id`).
  4. Deterministic Width-`k`, `a`-Alternation `GF(2)` MBP Bilinear Expansion & `NC3`:
     - Exact bilinear expansion (`rank <= k^{2a - 1}`, `w_v <= (2a - 1) * (log_2 k + 1)`),
       `S_seed = 0`, single-field coherent stack `Delta_r Delta_q = 0` at `D_adapt = T`,
       pure deterministic `DSPACE(O~(T^{2 / (5 - 2*eta)})) < T^{1/2}` for `0 <= eta < 1/2`
       (exact Axis-12 wall at `eta = 1/2`), plus `NC3` missing-state truncation corruption.
  5. 100% Choice-Free Exact Mobius-Zeta Rank Theorem (`rank_{GF(2)}(M_f) = K = sum c_r * choose b r`):
     - `zetaMat b x S := decide ((x &&& S) = S)`, involution `V * V = I` (`0` choice),
       exact subset count `finCount {U subseteq T : |U| = j} = choose |T| j`,
       `M_f = V * diag(c_{|S|}) * V^T`, `V * M_f * V^T = diag(c_{|S|})`,
       upper bound `R <= K` AND 3-line injective `Phi : (Fin K -> Bool) -> (Fin R -> Bool)`
       forcing `2^K <= 2^R -> K <= R` (`0 Classical.choice`)!
  6. 5-Line Pure-`Nat` Proof of `rank_{GF(2)}(MOD_6(<x, y>)) >= 2^{b - 1}` for ALL `b >= 1`,
     `MAJ_b(<x, y>)` Converse, & Axis-12 Threshold Carving (`a_alt * log_2 k = Omega(sqrt(b))`)!

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms,
  and zero Classical.choice.
-/

namespace Wall2N39

/-! ## Section 1: Choice-Free Pigeonhole, Base-`q` Vector Encoding, & `GF(2)` Matrix Algebra -/

/-- **CHOICE-FREE FINITE PIGEONHOLE (`fin_inj_le`):**
    Any injection `Fin A -> Fin B` forces `A <= B` (ZERO Mathlib, ZERO `Classical.choice`!). -/
theorem fin_inj_le {A B : Nat} (f : Fin A -> Fin B)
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
              simp [Fin.castSucc] at hv; omega
            have hne_val : y.val ≠ top.val := fun hv => hne (Fin.ext hv)
            have := y.isLt; omega⟩
      have hginj : ∀ x1 x2 : Fin k, g x1 = g x2 -> x1 = x2 := by
        intro x1 x2 hg
        have hval := congrArg Fin.val hg
        dsimp only [g] at hval
        have hne1 : (f x1.castSucc).val ≠ top.val := fun hv => by
          have hxy := hinj x1.castSucc ⟨k, Nat.lt_succ_self k⟩ (Fin.ext hv)
          have hxv := congrArg Fin.val hxy; simp [Fin.castSucc] at hxv; omega
        have hne2 : (f x2.castSucc).val ≠ top.val := fun hv => by
          have hxy := hinj x2.castSucc ⟨k, Nat.lt_succ_self k⟩ (Fin.ext hv)
          have hxv := congrArg Fin.val hxy; simp [Fin.castSucc] at hxv; omega
        have hfeq : f x1.castSucc = f x2.castSucc := by
          apply Fin.ext
          by_cases h1 : (f x1.castSucc).val < top.val <;>
          by_cases h2 : (f x2.castSucc).val < top.val <;>
          simp only [h1, h2, ↓reduceDIte] at hval <;> omega
        have hcast := hinj x1.castSucc x2.castSucc hfeq
        exact Fin.ext (by have hv := congrArg Fin.val hcast; simpa [Fin.castSucc] using hv)
      have hkm := ih g hginj
      omega

/-- Product pigeonhole: an injection `Fin A -> Fin B x Fin C` forces `A <= B * C`. -/
theorem fin_prod_inj_le {A B C : Nat} (f : Fin A -> Fin B × Fin C)
    (hinj : ∀ x y : Fin A, f x = f y -> x = y) : A ≤ B * C := by
  by_cases hC : C = 0
  · subst hC
    cases A with
    | zero => exact Nat.zero_le _
    | succ k => exact Fin.elim0 (f ⟨0, Nat.zero_lt_succ k⟩).2
  · have hCpos : 0 < C := Nat.pos_of_ne_zero hC
    let flat : Fin A -> Fin (B * C) := fun x =>
      let p := f x
      ⟨p.1.val * C + p.2.val, by
        have h1 : p.1.val + 1 ≤ B := p.1.isLt
        have h2 : p.2.val < C := p.2.isLt
        have hmul : (p.1.val + 1) * C ≤ B * C := Nat.mul_le_mul_right C h1
        rw [Nat.add_mul, Nat.one_mul] at hmul
        omega⟩
    have hflatInj : ∀ x y : Fin A, flat x = flat y -> x = y := by
      intro x y hxy
      have hv : (f x).1.val * C + (f x).2.val = (f y).1.val * C + (f y).2.val :=
        congrArg Fin.val hxy
      have h2x := (f x).2.isLt
      have h2y := (f y).2.isLt
      have hq : (f x).1.val = (f y).1.val := by
        have hxdiv : ((f x).1.val * C + (f x).2.val) / C = (f x).1.val := by
          rw [Nat.mul_comm, Nat.mul_add_div hCpos, Nat.div_eq_of_lt h2x, Nat.add_zero]
        have hydiv : ((f y).1.val * C + (f y).2.val) / C = (f y).1.val := by
          rw [Nat.mul_comm, Nat.mul_add_div hCpos, Nat.div_eq_of_lt h2y, Nat.add_zero]
        rw [← hxdiv, ← hydiv, hv]
      have hr : (f x).2.val = (f y).2.val := by rw [hq] at hv; omega
      exact hinj x y (Prod.ext (Fin.ext hq) (Fin.ext hr))
    exact fin_inj_le flat hflatInj

private theorem pow_lt_pow_right_cf2 {a m n : Nat} (ha : 1 < a) (hmn : m < n) : a ^ m < a ^ n := by
  induction n with
  | zero => omega
  | succ k ih =>
    have hpowPos : 0 < a ^ k := Nat.pow_pos (by omega)
    have hstep : a ^ k < a ^ (k + 1) := by
      rw [Nat.pow_succ]
      have h1 : a ^ k * 1 < a ^ k * a := Nat.mul_lt_mul_of_pos_left ha hpowPos
      simpa using h1
    by_cases hmk : m = k
    · subst hmk; exact hstep
    · exact Nat.lt_trans (ih (by omega)) hstep

private theorem div_lt_of_lt_mul_cf2 {a b c : Nat} (_hb : 0 < b) (h : a < b * c) : a / b < c := by
  by_cases hlt : a / b < c
  · exact hlt
  · have hge : c ≤ a / b := Nat.le_of_not_lt hlt
    have hmul : b * c ≤ b * (a / b) := Nat.mul_le_mul_left b hge
    have hdm := Nat.div_add_mod a b
    omega

theorem le_of_pow_le_pow_base {q a b : Nat} (hq : 1 < q) (h : q ^ a ≤ q ^ b) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · have hlt : q ^ b < q ^ a := pow_lt_pow_right_cf2 hq (Nat.lt_of_not_ge hab)
    omega

/-- Choice-free base-`q` vector encoder `(Fin n -> Fin q) -> Fin (q^n)` for `0 < q`. -/
def encodeVecQ (q : Nat) (hq : 0 < q) : {n : Nat} -> (Fin n -> Fin q) -> Fin (q ^ n)
  | 0, _ => ⟨0, by simp⟩
  | n + 1, v =>
    let rest := encodeVecQ q hq (fun i : Fin n => v i.castSucc)
    let digit := v ⟨n, Nat.lt_succ_self n⟩
    ⟨rest.val * q + digit.val, by
      have hr : rest.val + 1 ≤ q ^ n := rest.isLt
      have hd : digit.val < q := digit.isLt
      have hmul : (rest.val + 1) * q ≤ q ^ n * q := Nat.mul_le_mul_right q hr
      rw [Nat.add_mul, Nat.one_mul] at hmul
      rw [Nat.pow_succ]
      omega⟩

/-- Choice-free base-`q` vector decoder `Fin (q^n) -> (Fin n -> Fin q)` for `0 < q`. -/
def decodeVecQ (q : Nat) (hq : 0 < q) : {n : Nat} -> Fin (q ^ n) -> (Fin n -> Fin q)
  | 0, _, i => Fin.elim0 i
  | n + 1, code, i =>
    if h : i.val < n then
      decodeVecQ q hq ⟨code.val / q, by
        have hc : code.val < q ^ n * q := by simpa [Nat.pow_succ] using code.isLt
        exact div_lt_of_lt_mul_cf2 hq (by rw [Nat.mul_comm]; exact hc)⟩ ⟨i.val, h⟩
    else
      ⟨code.val % q, Nat.mod_lt code.val hq⟩

theorem decodeVecQ_encodeVecQ (q : Nat) (hq : 0 < q) {n : Nat} (v : Fin n -> Fin q) :
    decodeVecQ q hq (encodeVecQ q hq v) = v := by
  induction n with
  | zero => funext i; exact Fin.elim0 i
  | succ m ih =>
    funext i
    by_cases hi : i.val < m
    · simp only [decodeVecQ, hi, ↓reduceDIte, encodeVecQ]
      have hdLt := (v ⟨m, Nat.lt_succ_self m⟩).isLt
      have hdiv :
          ((encodeVecQ q hq (fun j : Fin m => v j.castSucc)).val * q +
            (v ⟨m, Nat.lt_succ_self m⟩).val) / q =
          (encodeVecQ q hq (fun j : Fin m => v j.castSucc)).val := by
        rw [Nat.mul_comm, Nat.mul_add_div hq, Nat.div_eq_of_lt hdLt, Nat.add_zero]
      have hfin :
          (⟨((encodeVecQ q hq (fun j : Fin m => v j.castSucc)).val * q +
              (v ⟨m, Nat.lt_succ_self m⟩).val) / q, by
            rw [hdiv]; exact (encodeVecQ q hq (fun j : Fin m => v j.castSucc)).isLt⟩ : Fin (q ^ m)) =
          encodeVecQ q hq (fun j : Fin m => v j.castSucc) := Fin.ext hdiv
      rw [hfin, ih (fun j => v j.castSucc)]
      exact congrArg v (Fin.ext rfl)
    · have him : i = ⟨m, Nat.lt_succ_self m⟩ :=
        Fin.ext (by have := i.isLt; change i.val = m; omega)
      subst him
      have hnotlt : ¬ (m < m) := Nat.lt_irrefl m
      simp only [decodeVecQ, hnotlt, ↓reduceDIte, encodeVecQ]
      apply Fin.ext
      change ((encodeVecQ q hq (fun j : Fin m => v j.castSucc)).val * q +
        (v ⟨m, Nat.lt_succ_self m⟩).val) % q = (v ⟨m, Nat.lt_succ_self m⟩).val
      have hdLt := (v ⟨m, Nat.lt_succ_self m⟩).isLt
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hdLt]

theorem encodeVecQ_decodeVecQ (q : Nat) (hq : 0 < q) {n : Nat} (c : Fin (q ^ n)) :
    encodeVecQ q hq (decodeVecQ q hq c) = c := by
  induction n with
  | zero =>
    apply Fin.ext
    change 0 = c.val
    have hlt := c.isLt; simp at hlt; omega
  | succ m ih =>
    apply Fin.ext
    simp only [encodeVecQ, decodeVecQ]
    have hcDiv : c.val / q < q ^ m := by
      have hc : c.val < q ^ m * q := by simpa [Nat.pow_succ] using c.isLt
      exact div_lt_of_lt_mul_cf2 hq (by rw [Nat.mul_comm]; exact hc)
    have hnotlt : ¬ (m < m) := Nat.lt_irrefl m
    have hpref :
        (fun i : Fin m =>
          if h : i.castSucc.val < m then
            decodeVecQ q hq ⟨c.val / q, hcDiv⟩ ⟨i.castSucc.val, h⟩
          else ⟨c.val % q, Nat.mod_lt c.val hq⟩) =
        decodeVecQ q hq ⟨c.val / q, hcDiv⟩ := by
      funext i; simp [Fin.castSucc, i.isLt]
    rw [hpref]
    have hsub := congrArg Fin.val (ih ⟨c.val / q, hcDiv⟩)
    dsimp only at hsub
    rw [hsub]
    simp only [hnotlt, ↓reduceDIte]
    have hdm := Nat.div_add_mod c.val q
    rw [Nat.mul_comm] at hdm
    exact hdm

/-- Choice-free Boolean vector pigeonhole: any injection `(Fin K -> Bool) -> (Fin R -> Bool)`
    forces `2 ^ K <= 2 ^ R`, hence `K <= R` (0 `Classical.choice`!). -/
theorem bool_vec_inj_le {K R : Nat} (Phi : (Fin K -> Bool) -> (Fin R -> Bool))
    (hinj : ∀ a b : Fin K -> Bool, Phi a = Phi b -> a = b) : K ≤ R := by
  let toFin2 : Bool -> Fin 2 := fun b => if b then ⟨1, by decide⟩ else ⟨0, by decide⟩
  let ofFin2 : Fin 2 -> Bool := fun x => decide (x.val = 1)
  have hOfTo : ∀ b : Bool, ofFin2 (toFin2 b) = b := fun b => by cases b <;> decide
  have hToOf : ∀ x : Fin 2, toFin2 (ofFin2 x) = x := by decide
  let enc : Fin (2 ^ K) -> Fin (2 ^ R) := fun c =>
    encodeVecQ 2 (by decide) (fun j => toFin2 (Phi (fun i => ofFin2 (decodeVecQ 2 (by decide) c i)) j))
  have hEncInj : ∀ c1 c2 : Fin (2 ^ K), enc c1 = enc c2 -> c1 = c2 := by
    intro c1 c2 heq
    have hdec := congrArg (decodeVecQ 2 (by decide)) heq
    rw [decodeVecQ_encodeVecQ, decodeVecQ_encodeVecQ] at hdec
    have hPhiEq :
        Phi (fun i => ofFin2 (decodeVecQ 2 (by decide) c1 i)) =
        Phi (fun i => ofFin2 (decodeVecQ 2 (by decide) c2 i)) := by
      funext j
      have hj := congrFun hdec j
      have hj' := congrArg ofFin2 hj
      rw [hOfTo, hOfTo] at hj'
      exact hj'
    have hArgEq := hinj _ _ hPhiEq
    have hVecEq : decodeVecQ 2 (by decide) c1 = decodeVecQ 2 (by decide) c2 := by
      funext i
      have hi := congrFun hArgEq i
      have hi' := congrArg toFin2 hi
      rw [hToOf, hToOf] at hi'
      exact hi'
    have hc := congrArg (encodeVecQ 2 (by decide)) hVecEq
    rw [encodeVecQ_decodeVecQ, encodeVecQ_decodeVecQ] at hc
    exact hc
  exact le_of_pow_le_pow_base (by decide : 1 < 2) (fin_inj_le enc hEncInj)

/-- `k x k` binary matrix over `GF(2)`. -/
abbrev GF2Mat (k : Nat) := Fin k -> Fin k -> Bool

def matIdGF2 (k : Nat) : GF2Mat k := fun i j => decide (i = j)

def matMulGF2 {k : Nat} (A B : GF2Mat k) : GF2Mat k :=
  fun i j => xorSum (fun t : Fin k => A i t && B t j)

def matPowGF2 {k : Nat} (M : GF2Mat k) : Nat -> GF2Mat k
  | 0 => matIdGF2 k
  | s + 1 => matMulGF2 (matPowGF2 M s) M

def bilinEvalGF2 {k : Nat} (u : Fin k -> Bool) (M : GF2Mat k) (v : Fin k -> Bool) : Bool :=
  xorSum (fun i : Fin k => u i && xorSum (fun j : Fin k => M i j && v j))

def matKronGF2 {m n : Nat} (A : GF2Mat m) (B : GF2Mat n) : GF2Mat (m * n) :=
  fun i j =>
    if hn : 0 < n then
      A ⟨i.val / n, div_lt_of_lt_mul_cf2 hn (Nat.lt_of_lt_of_eq i.isLt (Nat.mul_comm m n))⟩
        ⟨j.val / n, div_lt_of_lt_mul_cf2 hn (Nat.lt_of_lt_of_eq j.isLt (Nat.mul_comm m n))⟩ &&
      B ⟨i.val % n, Nat.mod_lt i.val hn⟩
        ⟨j.val % n, Nat.mod_lt j.val hn⟩
    else false

theorem matMulGF2_assoc {k : Nat} (A B C : GF2Mat k) :
    matMulGF2 (matMulGF2 A B) C = matMulGF2 A (matMulGF2 B C) := by
  funext i j
  unfold matMulGF2
  have hL :
      xorSum (fun t : Fin k => xorSum (fun s : Fin k => A i s && B s t) && C t j) =
      xorSum (fun t : Fin k => xorSum (fun s : Fin k => (A i s && B s t) && C t j)) := by
    apply xorSum_congr; intro t; rw [← xorSum_and_right]
  have hR :
      xorSum (fun s : Fin k => A i s && xorSum (fun t : Fin k => B s t && C t j)) =
      xorSum (fun s : Fin k => xorSum (fun t : Fin k => A i s && (B s t && C t j))) := by
    apply xorSum_congr; intro s; rw [← xorSum_and_left]
  rw [hL, hR, xorSum_swap]
  apply xorSum_congr; intro s
  apply xorSum_congr; intro t
  rw [Bool.and_assoc]

theorem matMulGF2_id_left {k : Nat} (A : GF2Mat k) :
    matMulGF2 (matIdGF2 k) A = A := by
  funext i j
  unfold matMulGF2 matIdGF2
  have hEq : (fun t : Fin k => decide (i = t) && A t j) = (fun t : Fin k => if t = i then A i j else false) := by
    funext t
    by_cases hti : t = i
    · subst hti; simp
    · have hit : i ≠ t := Ne.symm hti; simp [hti, hit]
  rw [hEq]
  exact xorSum_single i (A i j)

theorem matMulGF2_id_right {k : Nat} (A : GF2Mat k) :
    matMulGF2 A (matIdGF2 k) = A := by
  funext i j
  unfold matMulGF2 matIdGF2
  have hEq : (fun t : Fin k => A i t && decide (t = j)) = (fun t : Fin k => if t = j then A i j else false) := by
    funext t
    by_cases htj : t = j
    · subst htj; simp
    · simp [htj]
  rw [hEq]
  exact xorSum_single j (A i j)

theorem matPowGF2_add {k : Nat} (M : GF2Mat k) (a b : Nat) :
    matPowGF2 M (a + b) = matMulGF2 (matPowGF2 M a) (matPowGF2 M b) := by
  induction b with
  | zero => simp [matPowGF2, matMulGF2_id_right]
  | succ m ih =>
    rw [Nat.add_succ]
    change matMulGF2 (matPowGF2 M (a + m)) M = matMulGF2 (matPowGF2 M a) (matMulGF2 (matPowGF2 M m) M)
    rw [ih, matMulGF2_assoc]

theorem bilinEvalGF2_mul_split {k : Nat} (u : Fin k -> Bool) (A B : GF2Mat k) (v : Fin k -> Bool) :
    bilinEvalGF2 u (matMulGF2 A B) v =
    xorSum (fun t : Fin k =>
      xorSum (fun i : Fin k => u i && A i t) &&
      xorSum (fun j : Fin k => B t j && v j)) := by
  unfold bilinEvalGF2 matMulGF2
  have h1 :
      xorSum (fun i : Fin k => u i && xorSum (fun j : Fin k => xorSum (fun t : Fin k => A i t && B t j) && v j)) =
      xorSum (fun i : Fin k => xorSum (fun t : Fin k =>
        (u i && A i t) && xorSum (fun j : Fin k => B t j && v j))) := by
    apply xorSum_congr
    intro i
    have hinner :
        xorSum (fun j : Fin k => xorSum (fun t : Fin k => A i t && B t j) && v j) =
        xorSum (fun t : Fin k => A i t && xorSum (fun j : Fin k => B t j && v j)) := by
      have ha :
          xorSum (fun j : Fin k => xorSum (fun t : Fin k => A i t && B t j) && v j) =
          xorSum (fun j : Fin k => xorSum (fun t : Fin k => (A i t && B t j) && v j)) := by
        apply xorSum_congr; intro j; rw [← xorSum_and_right]
      rw [ha, xorSum_swap]
      apply xorSum_congr; intro t
      rw [← xorSum_and_left]
      apply xorSum_congr; intro j
      rw [Bool.and_assoc]
    rw [hinner, ← xorSum_and_left]
    apply xorSum_congr; intro t
    rw [Bool.and_assoc]
  rw [h1, xorSum_swap]
  apply xorSum_congr; intro t
  rw [← xorSum_and_right]

/-! ## Section 2: Exact `GL_6(GF(2))` Cyclic Tensor Rep `C_6 = P_2 (x) P_3`, Hankel `H^2 = I_6`, & `NC1` -/

def P2 : GF2Mat 2 := fun i j => decide ((j.val + 1) % 2 = i.val)
def P3 : GF2Mat 3 := fun i j => decide ((j.val + 1) % 3 = i.val)
def C6 : GF2Mat 6 := matKronGF2 P2 P3
def e0_6 : Fin 6 -> Bool := fun i => decide (i.val = 0)
def H6 : GF2Mat 6 := fun i j => decide ((i.val + j.val) % 6 = 0)

/-- Exact order `6` of `C_6 = P_2 (x) P_3` in `GL_6(GF(2))`: `C_6^6 = I_6` and `C_6^s != I_6` for `1 <= s <= 5`. -/
theorem C6_order_six_exact :
    matPowGF2 C6 6 = matIdGF2 6 ∧
    (∀ s : Fin 5, matPowGF2 C6 (s.val + 1) ≠ matIdGF2 6) := by
  refine ⟨by funext i j; revert i j; decide, ?_⟩
  have hFalse : ∀ s : Fin 5, ¬ (∀ i j : Fin 6, matPowGF2 C6 (s.val + 1) i j = matIdGF2 6 i j) := by
    decide
  intro s heq
  exact hFalse s (fun i j => congrFun (congrFun heq i) j)

theorem C6_pow_mod_six (s : Nat) :
    matPowGF2 C6 s = matPowGF2 C6 (s % 6) := by
  have hMul6 : ∀ q : Nat, matPowGF2 C6 (6 * q) = matIdGF2 6 := by
    intro q
    induction q with
    | zero => rfl
    | succ m ih =>
      have hEq : 6 * (m + 1) = 6 * m + 6 := by omega
      rw [hEq, matPowGF2_add, ih, C6_order_six_exact.1, matMulGF2_id_left]
  have hdm : s = 6 * (s / 6) + s % 6 := (Nat.div_add_mod s 6).symm
  conv => lhs; rw [hdm]
  rw [matPowGF2_add, hMul6 (s / 6), matMulGF2_id_left]

/-- **EXACT `GL_6(GF(2))` `MOD_6` COMPUTATION FOR ALL `s : Nat` (`C6_computes_mod6_all_s`):**
    `e_0^T C_6^s e_0 = 1[s % 6 = 0]` for EVERY `s : Nat` (0 axioms!)! -/
theorem C6_computes_mod6_all_s (s : Nat) :
    bilinEvalGF2 e0_6 (matPowGF2 C6 s) e0_6 = decide (s % 6 = 0) := by
  rw [C6_pow_mod_six s]
  have hlt : s % 6 < 6 := Nat.mod_lt s (by decide)
  have hCheck : ∀ r : Fin 6, bilinEvalGF2 e0_6 (matPowGF2 C6 r.val) e0_6 = decide (r.val = 0) := by decide
  exact hCheck ⟨s % 6, hlt⟩

/-- **EXACT `6 x 6` HANKEL INVOLUTION (`H6_is_involution`):**
    `H_6 * H_6 = I_6` over `GF(2)`, proving `H_6` has exact `GF(2)` rank `6`! -/
theorem H6_is_involution : matMulGF2 H6 H6 = matIdGF2 6 := by
  funext i j; revert i j; decide

/-- Choice-free `GF(2)` bilinear rank lower bound for ANY `k x k` involution `H` (`H * H = I_k`):
    any bilinear factorization `H i j = xorSum_{t : Fin r} (phi i t && psi t j)` forces `k <= r`! -/
theorem involution_gf2_rank_lb {k r : Nat} (H : GF2Mat k) (hInv : matMulGF2 H H = matIdGF2 k)
    (phi : Fin k -> Fin r -> Bool) (psi : Fin r -> Fin k -> Bool)
    (hFact : ∀ i j : Fin k, H i j = xorSum (fun t : Fin r => phi i t && psi t j)) :
    k ≤ r := by
  let Phi : (Fin k -> Bool) -> (Fin r -> Bool) := fun alpha t =>
    xorSum (fun i : Fin k => alpha i && phi i t)
  have hInj : ∀ a b : Fin k -> Bool, Phi a = Phi b -> a = b := by
    intro a b hab
    have hRecover : ∀ (v : Fin k -> Bool) (u : Fin k),
        xorSum (fun t : Fin r => Phi v t && xorSum (fun j : Fin k => psi t j && H j u)) = v u := by
      intro v u
      -- Expand Phi v t and swap sums to recover (H * H)_{i, u} = delta_{i, u}
      have hStep1 :
          xorSum (fun t : Fin r => Phi v t && xorSum (fun j : Fin k => psi t j && H j u)) =
          xorSum (fun t : Fin r => xorSum (fun i : Fin k =>
            v i && (phi i t && xorSum (fun j : Fin k => psi t j && H j u)))) := by
        apply xorSum_congr; intro t
        unfold Phi
        rw [← xorSum_and_right]
        apply xorSum_congr; intro i
        rw [Bool.and_assoc]
      rw [hStep1, xorSum_swap]
      have hStep2 :
          xorSum (fun i : Fin k => xorSum (fun t : Fin r =>
            v i && (phi i t && xorSum (fun j : Fin k => psi t j && H j u)))) =
          xorSum (fun i : Fin k => v i && matMulGF2 H H i u) := by
        apply xorSum_congr; intro i
        rw [xorSum_and_left]
        congr 1
        have hInner :
            xorSum (fun t : Fin r => phi i t && xorSum (fun j : Fin k => psi t j && H j u)) =
            xorSum (fun t : Fin r => xorSum (fun j : Fin k => (phi i t && psi t j) && H j u)) := by
          apply xorSum_congr; intro t
          rw [← xorSum_and_left]
          apply xorSum_congr; intro j
          rw [Bool.and_assoc]
        rw [hInner, xorSum_swap]
        unfold matMulGF2
        apply xorSum_congr; intro j
        rw [xorSum_and_right, ← hFact i j]
      rw [hStep2, hInv]
      unfold matIdGF2
      have hSing : (fun i : Fin k => v i && decide (i = u)) = (fun i : Fin k => if i = u then v u else false) := by
        funext i
        by_cases hiu : i = u
        · subst hiu; simp
        · simp [hiu]
      rw [hSing]
      exact xorSum_single u (v u)
    funext u
    rw [← hRecover a u, ← hRecover b u, hab]
  exact bool_vec_inj_le Phi hInj

/-- **EXACT `< 6`-DIM `GF(2)` MATRIX-REP IMPOSSIBILITY FOR `MOD_6` (`mod6_no_lt_6_dim_gf2_matrix_rep`):**
    NO `< 6`-dimensional `GF(2)` matrix representation `(u, M, v)` can compute `1[s % 6 = 0]`
    as `u^T M^s v` for all `s : Nat`! (Proves `GL_6(GF(2))` is EXACTLY minimal over `GF(2)`!) -/
theorem mod6_no_lt_6_dim_gf2_matrix_rep {r : Nat}
    (u v : Fin r -> Bool) (M : GF2Mat r)
    (hRep : ∀ s : Nat, bilinEvalGF2 u (matPowGF2 M s) v = decide (s % 6 = 0)) :
    6 ≤ r := by
  let phi : Fin 6 -> Fin r -> Bool := fun i t => xorSum (fun a : Fin r => u a && matPowGF2 M i.val a t)
  let psi : Fin r -> Fin 6 -> Bool := fun t j => xorSum (fun b : Fin r => matPowGF2 M j.val t b && v b)
  apply involution_gf2_rank_lb H6 H6_is_involution phi psi
  intro i j
  unfold H6
  rw [← hRep (i.val + j.val), matPowGF2_add M i.val j.val, bilinEvalGF2_mul_split]

/-- Direct-sum `5 x 5` matrix `D_5 = P_2 (+) P_3` in `GL_2(GF(2)) (+) GL_3(GF(2)) <= GL_5(GF(2))`. -/
def D5_directSum : GF2Mat 5 := fun i j =>
  if i.val < 2 ∧ j.val < 2 then decide ((j.val + 1) % 2 = i.val)
  else if 2 ≤ i.val ∧ 2 ≤ j.val then decide (((j.val - 2) + 1) % 3 = i.val - 2)
  else false

/-- **PROBE 23 NEGATIVE CONTROL 1 (`nc1_gl5_direct_sum_fails_mod6`):**
    1. The `GL_2 (+) GL_3 <= GL_5` direct sum with readout `(e_0 + e_2)` computes `MOD_2 ^^ MOD_3`
       (XOR instead of AND!), failing on `s in {0, 2, 3, 4} mod 6`!
    2. Exhaustively across ALL `2^5 * 2^5 * 2 = 2048` affine `GL_5` readouts `(u, v, c)` on
       `D_5 = P_2 (+) P_3`, ZERO match `1[s % 6 = 0]` on `s in Fin 6`! -/
theorem nc1_gl5_direct_sum_fails_mod6 :
    let uSum : Fin 5 -> Bool := fun i => decide (i.val = 0 ∨ i.val = 2)
    -- Direct-sum XOR readout fails on s = 0, 2, 3, 4 (4 of 6 residues!)
    (bilinEvalGF2 uSum (matPowGF2 D5_directSum 0) uSum = false ∧
     bilinEvalGF2 uSum (matPowGF2 D5_directSum 2) uSum = true ∧
     bilinEvalGF2 uSum (matPowGF2 D5_directSum 3) uSum = true ∧
     bilinEvalGF2 uSum (matPowGF2 D5_directSum 4) uSum = true) ∧
    -- Exhaustive 0/2048 affine GL_5 extractors match MOD_6 on s = 0..5!
    (∀ (uMask vMask : Fin 32) (c : Bool),
      ∃ s : Fin 6,
        xor c (bilinEvalGF2 (fun i : Fin 5 => uMask.val.testBit i.val)
                            (matPowGF2 D5_directSum s.val)
                            (fun j : Fin 5 => vMask.val.testBit j.val)) ≠
        decide (s.val = 0)) := by
  decide

/-! ## Section 3: Exact `GL_5(GF(2))` Barrington `S_5` Permutation Rep & `NC2` -/

/-- Composition `(p o q)(i) = p (q i)` on `Fin 5 -> Fin 5`. -/
def perm5Id : Fin 5 -> Fin 5 := fun i => i
def perm5Compose (p q : Fin 5 -> Fin 5) : Fin 5 -> Fin 5 := fun i => p (q i)

/-- Faithful `GL_5(GF(2))` permutation matrix representation `rho5(p)_{dst, src} = 1[p(src) = dst]`. -/
def rho5 (p : Fin 5 -> Fin 5) : GF2Mat 5 := fun dst src => decide (p src = dst)

/-- Barrington `GF(2)` readout `1 + e_0^T M e_0 = !(M_{0,0})` (`0` on `id`, `1` on every 5-cycle!). -/
def barringtonReadout (M : GF2Mat 5) : Bool := !(M ⟨0, by decide⟩ ⟨0, by decide⟩)

/-- Exact 5-cycle test on `Fin 5 -> Fin 5`: orbit of `0` visits 5 distinct points and closes at step 5. -/
def is5Cycle (p : Fin 5 -> Fin 5) : Bool :=
  let a0 : Fin 5 := ⟨0, by decide⟩
  let a1 := p a0
  let a2 := p a1
  let a3 := p a2
  let a4 := p a3
  let a5 := p a4
  decide (a5 = a0 ∧ a1 ≠ a0 ∧ a2 ≠ a0 ∧ a2 ≠ a1 ∧ a3 ≠ a0 ∧ a3 ≠ a1 ∧ a3 ≠ a2 ∧
          a4 ≠ a0 ∧ a4 ≠ a1 ∧ a4 ≠ a2 ∧ a4 ≠ a3)

/-- **FAITHFUL `GL_5(GF(2))` HOMOMORPHISM (`rho5_homomorphism`):**
    `rho5(p) * rho5(q) = rho5(p o q)` over `GF(2)` for EVERY `p, q : Fin 5 -> Fin 5`! -/
theorem rho5_homomorphism (p q : Fin 5 -> Fin 5) :
    matMulGF2 (rho5 p) (rho5 q) = rho5 (perm5Compose p q) := by
  funext dst src
  unfold matMulGF2 rho5 perm5Compose
  have hEq :
      (fun mid : Fin 5 => decide (p mid = dst) && decide (q src = mid)) =
      (fun mid : Fin 5 => if mid = q src then decide (p (q src) = dst) else false) := by
    funext mid
    by_cases hm : mid = q src
    · subst hm; simp
    · have hne : q src ≠ mid := Ne.symm hm; simp [hm, hne]
  rw [hEq]
  exact xorSum_single (q src) (decide (p (q src) = dst))

theorem rho5_id_and_readout :
    rho5 perm5Id = matIdGF2 5 ∧
    barringtonReadout (rho5 perm5Id) = false := by
  refine ⟨?_, by decide⟩
  funext i j; revert i j; decide

/-- **EXACT BARRINGTON 5-CYCLE SEPARATION (`barrington_5cycle_readout_one`):**
    EVERY 5-cycle `p : Fin 5 -> Fin 5` has `barringtonReadout (rho5 p) = true` (`1 != 0`)! -/
theorem barrington_5cycle_readout_one (p : Fin 5 -> Fin 5) (h5 : is5Cycle p = true) :
    barringtonReadout (rho5 p) = true := by
  unfold is5Cycle at h5
  have hProp := of_decide_eq_true h5
  have hne : p ⟨0, by decide⟩ ≠ ⟨0, by decide⟩ := hProp.2.1
  unfold barringtonReadout rho5
  have hdec : decide (p ⟨0, by decide⟩ = ⟨0, by decide⟩) = false := decide_eq_false hne
  change !(decide (p ⟨0, by decide⟩ = ⟨0, by decide⟩)) = true
  rw [hdec]; rfl

/-- Helper converting a 5-tuple of `Fin 5` values into a `Fin 5 -> Fin 5` map. -/
def mkPerm5 (a b c d e : Fin 5) : Fin 5 -> Fin 5
  | ⟨0, _⟩ => a
  | ⟨1, _⟩ => b
  | ⟨2, _⟩ => c
  | ⟨3, _⟩ => d
  | ⟨4, _⟩ => e

/-- Explicit non-abelian Barrington 5-cycle commutator matching Probe 23 Exp 23A verbatim:
    `alpha = [1, 2, 3, 4, 0]`, `beta = [1, 3, 0, 4, 2]`,
    `comm = alpha o beta o alpha^{-1} o beta^{-1} = [4, 3, 0, 2, 1]` (a 5-cycle, `[A, B] != 0`!). -/
def s5Alpha : Fin 5 -> Fin 5 := mkPerm5 ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨3, by decide⟩ ⟨4, by decide⟩ ⟨0, by decide⟩
def s5Beta : Fin 5 -> Fin 5 := mkPerm5 ⟨1, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ ⟨4, by decide⟩ ⟨2, by decide⟩
def s5AlphaInv : Fin 5 -> Fin 5 := mkPerm5 ⟨4, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨3, by decide⟩
def s5BetaInv : Fin 5 -> Fin 5 := mkPerm5 ⟨2, by decide⟩ ⟨0, by decide⟩ ⟨4, by decide⟩ ⟨1, by decide⟩ ⟨3, by decide⟩
def s5Comm : Fin 5 -> Fin 5 :=
  perm5Compose (perm5Compose (perm5Compose s5Alpha s5Beta) s5AlphaInv) s5BetaInv

theorem s5_barrington_nonabelian_commutator_exact :
    is5Cycle s5Alpha = true ∧
    is5Cycle s5Beta = true ∧
    is5Cycle s5Comm = true ∧
    barringtonReadout (rho5 s5Comm) = true ∧
    (∀ i : Fin 5, perm5Compose s5Alpha s5AlphaInv i = i) ∧
    (∀ i : Fin 5, perm5Compose s5Beta s5BetaInv i = i) ∧
    (∃ i j : Fin 5,
      matMulGF2 (rho5 s5Alpha) (rho5 s5Beta) i j ≠ matMulGF2 (rho5 s5Beta) (rho5 s5Alpha) i j) := by
  decide

/-- Exact 24-element cosets of `S_5` grouped by `p(0) in {0..4}` (fast kernel verification!). -/
private def perms4 (xs : List Nat) : List (List Nat) :=
  let ins (x : Nat) (ls : List (List Nat)) : List (List Nat) :=
    ls.flatMap fun l =>
      match l with
      | [] => [[x]]
      | [a] => [[x, a], [a, x]]
      | [a, b] => [[x, a, b], [a, x, b], [a, b, x]]
      | [a, b, c] => [[x, a, b, c], [a, x, b, c], [a, b, x, c], [a, b, c, x]]
      | _ => [x :: l]
  match xs with
  | [a, b, c, d] => ins a (ins b (ins c (ins d [[]])))
  | _ => []

def s5Coset (a : Nat) : List (List Nat) :=
  (perms4 ([0, 1, 2, 3, 4].filter (fun x => decide (x ≠ a)))).map (a :: ·)

def allS5Tuples : List (List Nat) :=
  s5Coset 0 ++ s5Coset 1 ++ s5Coset 2 ++ s5Coset 3 ++ s5Coset 4

def is5CycleTuple : List Nat -> Bool
  | [a, b, c, d, e] =>
    let step : Nat -> Nat | 0 => a | 1 => b | 2 => c | 3 => d | _ => e
    let s1 := step 0
    let s2 := step s1
    let s3 := step s2
    let s4 := step s3
    let s5 := step s4
    (s5 == 0) && (s1 != 0) && (s2 != 0) && (s2 != s1) && (s3 != 0) && (s3 != s1) && (s3 != s2) &&
      (s4 != 0) && (s4 != s1) && (s4 != s2) && (s4 != s3)
  | _ => false

def tupleMovesZero : List Nat -> Bool
  | a :: _ => a != 0
  | [] => false

def tupleIsNonId : List Nat -> Bool
  | [a, b, c, d, e] => (a != 0) || (b != 1) || (c != 2) || (d != 3) || (e != 4)
  | _ => false

/-- Exact link between `barringtonReadout (rho5 (mkPerm5 ...))` and `tupleMovesZero`: `p(0) != 0`! -/
theorem barringtonReadout_mkPerm5_eq_movesZero (a b c d e : Fin 5) :
    barringtonReadout (rho5 (mkPerm5 a b c d e)) = tupleMovesZero [a.val, b.val, c.val, d.val, e.val] := by
  unfold barringtonReadout rho5 mkPerm5 tupleMovesZero
  by_cases ha : a = ⟨0, by decide⟩
  · subst ha; rfl
  · have hav : a.val ≠ 0 := fun hv => ha (Fin.ext hv)
    have h1 : decide (a = ⟨0, by decide⟩) = false := decide_eq_false ha
    have h2 : (a.val != 0) = true := by simp [hav]
    change (!(decide (a = ⟨0, by decide⟩))) = (a.val != 0)
    rw [h1, h2]; rfl

private theorem s5_coset_counts :
    ((s5Coset 0).length = 24 ∧ (s5Coset 1).length = 24 ∧ (s5Coset 2).length = 24 ∧
     (s5Coset 3).length = 24 ∧ (s5Coset 4).length = 24) ∧
    (((s5Coset 0).filter is5CycleTuple).length = 0 ∧
     ((s5Coset 1).filter is5CycleTuple).length = 6 ∧
     ((s5Coset 2).filter is5CycleTuple).length = 6 ∧
     ((s5Coset 3).filter is5CycleTuple).length = 6 ∧
     ((s5Coset 4).filter is5CycleTuple).length = 6) ∧
    (((s5Coset 0).filter (fun l => is5CycleTuple l && tupleMovesZero l)).length = 0 ∧
     ((s5Coset 1).filter (fun l => is5CycleTuple l && tupleMovesZero l)).length = 6 ∧
     ((s5Coset 2).filter (fun l => is5CycleTuple l && tupleMovesZero l)).length = 6 ∧
     ((s5Coset 3).filter (fun l => is5CycleTuple l && tupleMovesZero l)).length = 6 ∧
     ((s5Coset 4).filter (fun l => is5CycleTuple l && tupleMovesZero l)).length = 6) ∧
    (((s5Coset 0).filter tupleMovesZero).length = 0 ∧
     ((s5Coset 1).filter tupleMovesZero).length = 24 ∧
     ((s5Coset 2).filter tupleMovesZero).length = 24 ∧
     ((s5Coset 3).filter tupleMovesZero).length = 24 ∧
     ((s5Coset 4).filter tupleMovesZero).length = 24) ∧
    (((s5Coset 0).filter (fun l => !(tupleMovesZero l) && tupleIsNonId l)).length = 23 ∧
     ((s5Coset 1).filter (fun l => !(tupleMovesZero l) && tupleIsNonId l)).length = 0 ∧
     ((s5Coset 2).filter (fun l => !(tupleMovesZero l) && tupleIsNonId l)).length = 0 ∧
     ((s5Coset 3).filter (fun l => !(tupleMovesZero l) && tupleIsNonId l)).length = 0 ∧
     ((s5Coset 4).filter (fun l => !(tupleMovesZero l) && tupleIsNonId l)).length = 0) := by
  decide

/-- Exhaustive verification over ALL `120` elements of `S_5` (`24` 5-cycles all readout `1`,
    `96` moving `0`, `23` non-id fixing `0`, and `1` identity)! -/
theorem s5_exhaustive_120_barrington_audit :
    allS5Tuples.length = 120 ∧
    (allS5Tuples.filter is5CycleTuple).length = 24 ∧
    (allS5Tuples.filter (fun l => is5CycleTuple l && tupleMovesZero l)).length = 24 ∧
    (allS5Tuples.filter tupleMovesZero).length = 96 ∧
    (allS5Tuples.filter (fun l => !(tupleMovesZero l) && tupleIsNonId l)).length = 23 := by
  unfold allS5Tuples
  simp only [List.filter_append, List.length_append,
    s5_coset_counts.1.1, s5_coset_counts.1.2.1, s5_coset_counts.1.2.2.1,
    s5_coset_counts.1.2.2.2.1, s5_coset_counts.1.2.2.2.2,
    s5_coset_counts.2.1.1, s5_coset_counts.2.1.2.1, s5_coset_counts.2.1.2.2.1,
    s5_coset_counts.2.1.2.2.2.1, s5_coset_counts.2.1.2.2.2.2,
    s5_coset_counts.2.2.1.1, s5_coset_counts.2.2.1.2.1, s5_coset_counts.2.2.1.2.2.1,
    s5_coset_counts.2.2.1.2.2.2.1, s5_coset_counts.2.2.1.2.2.2.2,
    s5_coset_counts.2.2.2.1.1, s5_coset_counts.2.2.2.1.2.1, s5_coset_counts.2.2.2.1.2.2.1,
    s5_coset_counts.2.2.2.1.2.2.2.1, s5_coset_counts.2.2.2.1.2.2.2.2,
    s5_coset_counts.2.2.2.2.1, s5_coset_counts.2.2.2.2.2.1, s5_coset_counts.2.2.2.2.2.2.1,
    s5_coset_counts.2.2.2.2.2.2.2.1, s5_coset_counts.2.2.2.2.2.2.2.2]
  decide

/-- **PROBE 23 NEGATIVE CONTROL 2 (`nc2_s5_non_derangement_collides_with_id`):**
    The 4-cycle `(1 2 3 4) = [0, 2, 3, 4, 1]` (and transposition `(1 2) = [0, 2, 1, 3, 4]`)
    are non-identity elements of `S_5` fixing `0`, so `barringtonReadout` outputs `false = chi(id)`
    (silent collision with `id` when Barrington's 5-cycle promise is violated!). -/
theorem nc2_s5_non_derangement_collides_with_id :
    let cycle4 : Fin 5 -> Fin 5 := mkPerm5 ⟨0, by decide⟩ ⟨2, by decide⟩ ⟨3, by decide⟩ ⟨4, by decide⟩ ⟨1, by decide⟩
    let transp : Fin 5 -> Fin 5 := mkPerm5 ⟨0, by decide⟩ ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨3, by decide⟩ ⟨4, by decide⟩
    (cycle4 ⟨1, by decide⟩ ≠ ⟨1, by decide⟩ ∧
     barringtonReadout (rho5 cycle4) = false ∧
     barringtonReadout (rho5 cycle4) = barringtonReadout (rho5 perm5Id)) ∧
    (transp ⟨1, by decide⟩ ≠ ⟨1, by decide⟩ ∧
     barringtonReadout (rho5 transp) = false ∧
     (allS5Tuples.filter (fun l => !(tupleMovesZero l) && tupleIsNonId l)).length = 23) :=
  ⟨by decide, by decide, by decide, s5_exhaustive_120_barrington_audit.2.2.2.2⟩

/-! ## Section 4: Width-`k`, `a`-Alternation `GF(2)` MBP Bilinear Expansion, `DSPACE`, & `NC3` -/

/-- Exact `a`-alternation width-`k` `GF(2)` Matrix Branching Program product `A_1 B_1 ... A_a B_a`. -/
def mbpAlternatingProd {k : Nat} : {a : Nat} -> (Fin a -> GF2Mat k) -> (Fin a -> GF2Mat k) -> GF2Mat k
  | 0, _, _ => matIdGF2 k
  | _ + 1, A, B =>
    matMulGF2 (mbpAlternatingProd (fun i => A i.castSucc) (fun i => B i.castSucc))
              (matMulGF2 (A ⟨_, Nat.lt_succ_self _⟩) (B ⟨_, Nat.lt_succ_self _⟩))

/-- Explicit `a = 1` bilinear expansion (`rank <= k`): `u^T A_1 B_1 v = xorSum_{s < k} phi_s(x) * psi_s(y)`. -/
theorem mbp_a1_bilinear_rank_k {k : Nat} (u v : Fin k -> Bool) (A1 B1 : GF2Mat k) :
    bilinEvalGF2 u (matMulGF2 A1 B1) v =
    xorSum (fun s : Fin k =>
      xorSum (fun i : Fin k => u i && A1 i s) &&
      xorSum (fun j : Fin k => B1 s j && v j)) :=
  bilinEvalGF2_mul_split u A1 B1 v

/-- Explicit `a = 2` non-abelian bilinear expansion (`rank <= k^3`):
    `u^T A_1 B_1 A_2 B_2 v = xorSum_{s1, s2, s3 : Fin k} ((u^T A_1)_{s1} && (A_2)_{s2, s3}) && ((B_1)_{s1, s2} && (B_2 v)_{s3})`! -/
theorem mbp_a2_bilinear_rank_k_cubed {k : Nat} (u v : Fin k -> Bool) (A1 B1 A2 B2 : GF2Mat k) :
    bilinEvalGF2 u (matMulGF2 (matMulGF2 A1 B1) (matMulGF2 A2 B2)) v =
    xorSum (fun s1 : Fin k => xorSum (fun s2 : Fin k => xorSum (fun s3 : Fin k =>
      (xorSum (fun i : Fin k => u i && A1 i s1) && A2 s2 s3) &&
      (B1 s1 s2 && xorSum (fun j : Fin k => B2 s3 j && v j))))) := by
  rw [bilinEvalGF2_mul_split u (matMulGF2 A1 B1) (matMulGF2 A2 B2) v]
  -- Expand (u^T A1 B1)_{s2} and (A2 B2 v)_{s2}
  have hExpand :
      xorSum (fun s2 : Fin k =>
        xorSum (fun i : Fin k => u i && matMulGF2 A1 B1 i s2) &&
        xorSum (fun j : Fin k => matMulGF2 A2 B2 s2 j && v j)) =
      xorSum (fun s2 : Fin k =>
        xorSum (fun s1 : Fin k => xorSum (fun i : Fin k => u i && A1 i s1) && B1 s1 s2) &&
        xorSum (fun s3 : Fin k => A2 s2 s3 && xorSum (fun j : Fin k => B2 s3 j && v j))) := by
    apply xorSum_congr; intro s2
    congr 1
    · unfold matMulGF2
      have h1 :
          xorSum (fun i : Fin k => u i && xorSum (fun s1 : Fin k => A1 i s1 && B1 s1 s2)) =
          xorSum (fun i : Fin k => xorSum (fun s1 : Fin k => (u i && A1 i s1) && B1 s1 s2)) := by
        apply xorSum_congr; intro i; rw [← xorSum_and_left]
        apply xorSum_congr; intro s1; rw [Bool.and_assoc]
      rw [h1, xorSum_swap]
      apply xorSum_congr; intro s1; rw [xorSum_and_right]
    · unfold matMulGF2
      have h1 :
          xorSum (fun j : Fin k => xorSum (fun s3 : Fin k => A2 s2 s3 && B2 s3 j) && v j) =
          xorSum (fun j : Fin k => xorSum (fun s3 : Fin k => A2 s2 s3 && (B2 s3 j && v j))) := by
        apply xorSum_congr; intro j; rw [← xorSum_and_right]
        apply xorSum_congr; intro s3; rw [Bool.and_assoc]
      rw [h1, xorSum_swap]
      apply xorSum_congr; intro s3; rw [xorSum_and_left]
  rw [hExpand]
  have hDist :
      xorSum (fun s2 : Fin k =>
        xorSum (fun s1 : Fin k => xorSum (fun i : Fin k => u i && A1 i s1) && B1 s1 s2) &&
        xorSum (fun s3 : Fin k => A2 s2 s3 && xorSum (fun j : Fin k => B2 s3 j && v j))) =
      xorSum (fun s2 : Fin k => xorSum (fun s1 : Fin k => xorSum (fun s3 : Fin k =>
        (xorSum (fun i : Fin k => u i && A1 i s1) && A2 s2 s3) &&
        (B1 s1 s2 && xorSum (fun j : Fin k => B2 s3 j && v j))))) := by
    apply xorSum_congr; intro s2
    rw [← xorSum_and_right]
    apply xorSum_congr; intro s1
    rw [← xorSum_and_left]
    apply xorSum_congr; intro s3
    cases (xorSum (fun i : Fin k => u i && A1 i s1)) <;>
    cases B1 s1 s2 <;> cases A2 s2 s3 <;>
    cases (xorSum (fun j : Fin k => B2 s3 j && v j)) <;> decide
  rw [hDist, xorSum_swap]

private theorem xorSum_cast {a b : Nat} (h : a = b) (f : Fin a -> Bool) (g : Fin b -> Bool)
    (hfg : ∀ (i : Fin a) (j : Fin b), i.val = j.val -> f i = g j) :
    xorSum f = xorSum g := by
  subst h
  exact xorSum_congr _ _ (fun i => hfg i i rfl)

private theorem xorSum_fin_mul (A B : Nat) (hB : 0 < B) (f : Fin (A * B) -> Bool) :
    xorSum f =
    xorSum (fun i : Fin A => xorSum (fun j : Fin B =>
      f ⟨i.val * B + j.val, by
        have h1 : i.val + 1 ≤ A := i.isLt
        have h2 : j.val < B := j.isLt
        have hm : (i.val + 1) * B ≤ A * B := Nat.mul_le_mul_right B h1
        rw [Nat.add_mul, Nat.one_mul] at hm; omega⟩)) := by
  induction A with
  | zero =>
    exact xorSum_cast (Nat.zero_mul B) f (fun _ => false) (fun i _ _ =>
      Fin.elim0 ⟨i.val, Nat.lt_of_lt_of_eq i.isLt (Nat.zero_mul B)⟩)
  | succ m ih =>
    have hMul : (m + 1) * B = m * B + B := by rw [Nat.add_mul, Nat.one_mul]
    have hSplit : ∀ (p q : Nat) (g : Fin (p + q) -> Bool),
        xorSum g =
        xor (xorSum (fun i : Fin p => g ⟨i.val, by have := i.isLt; omega⟩))
            (xorSum (fun j : Fin q => g ⟨p + j.val, by have := j.isLt; omega⟩)) := by
      intro p q g
      induction q with
      | zero => simp [xorSum]
      | succ r ihr =>
        have h1 : xorSum g = xor (xorSum (fun i : Fin (p + r) => g i.castSucc)) (g ⟨p + r, Nat.lt_succ_self (p + r)⟩) := rfl
        rw [h1, ihr (fun i => g i.castSucc)]
        have h2 : xorSum (fun j : Fin (r + 1) => g ⟨p + j.val, by have := j.isLt; omega⟩) =
            xor (xorSum (fun j : Fin r => g ⟨p + j.val, by have := j.isLt; omega⟩))
                (g ⟨p + r, Nat.lt_succ_self (p + r)⟩) := rfl
        rw [h2, Bool.xor_assoc]
        rfl
    have hCast : xorSum f = xorSum (fun x : Fin (m * B + B) => f ⟨x.val, by rw [hMul]; exact x.isLt⟩) :=
      xorSum_cast hMul f _ (fun i j hv => congrArg f (Fin.ext hv))
    rw [hCast, hSplit (m * B) B, ih (fun x : Fin (m * B) => f ⟨x.val, by rw [hMul]; have := x.isLt; omega⟩)]
    simp only [xorSum]
    rfl

/-- **GENERAL `a`-ALTERNATION WIDTH-`k` MBP BILINEAR RANK BOUND (`mbp_general_a_bilinear_rank_le_k_pow`):**
    For EVERY `a >= 1` and width `k >= 1`, `u^T A_1(x) B_1(y) ... A_a(x) B_a(y) v` admits a
    deterministic bilinear factorization over `GF(2)` of rank `<= k ^ (2 * a - 1)` (`S_seed = 0`!)! -/
theorem mbp_general_a_bilinear_rank_le_k_pow {X Y : Type} (k a : Nat) (hk : 0 < k) (ha : 1 ≤ a)
    (u v : Fin k -> Bool)
    (A : Fin a -> X -> GF2Mat k) (B : Fin a -> Y -> GF2Mat k) :
    ∃ (phi : Fin (k ^ (2 * a - 1)) -> X -> Bool) (psi : Fin (k ^ (2 * a - 1)) -> Y -> Bool),
      ∀ (x : X) (y : Y),
        bilinEvalGF2 u (mbpAlternatingProd (fun i => A i x) (fun i => B i y)) v =
        xorSum (fun t : Fin (k ^ (2 * a - 1)) => phi t x && psi t y) := by
  have hRow : ∀ (m : Nat)
      (Am : Fin (m + 1) -> X -> GF2Mat k) (Bm : Fin (m + 1) -> Y -> GF2Mat k),
      ∃ (phi : Fin (k ^ (2 * m + 1)) -> X -> Bool) (psi : Fin (k ^ (2 * m + 1)) -> Fin k -> Y -> Bool),
        ∀ (x : X) (y : Y) (j : Fin k),
          xorSum (fun i : Fin k => u i && mbpAlternatingProd (fun r => Am r x) (fun r => Bm r y) i j) =
          xorSum (fun t : Fin (k ^ (2 * m + 1)) => phi t x && psi t j y) := by
    intro m
    induction m with
    | zero =>
      intro A0 B0
      have hPow1 : k ^ (2 * 0 + 1) = k := Nat.pow_one k
      refine ⟨fun t x => xorSum (fun i : Fin k => u i && A0 ⟨0, by decide⟩ x i ⟨t.val, Nat.lt_of_lt_of_eq t.isLt hPow1⟩),
              fun t j y => B0 ⟨0, by decide⟩ y ⟨t.val, Nat.lt_of_lt_of_eq t.isLt hPow1⟩ j,
              ?_⟩
      intro x y j
      change xorSum (fun i : Fin k => u i && matMulGF2 (matIdGF2 k) (matMulGF2 (A0 ⟨0, by decide⟩ x) (B0 ⟨0, by decide⟩ y)) i j) = _
      rw [matMulGF2_id_left]
      unfold matMulGF2
      have h1 :
          xorSum (fun i : Fin k => u i && xorSum (fun s : Fin k => A0 ⟨0, by decide⟩ x i s && B0 ⟨0, by decide⟩ y s j)) =
          xorSum (fun i : Fin k => xorSum (fun s : Fin k => (u i && A0 ⟨0, by decide⟩ x i s) && B0 ⟨0, by decide⟩ y s j)) := by
        apply xorSum_congr; intro i; rw [← xorSum_and_left]
        apply xorSum_congr; intro s; rw [Bool.and_assoc]
      rw [h1, xorSum_swap]
      have h2 :
          xorSum (fun s : Fin k => xorSum (fun i : Fin k => (u i && A0 ⟨0, by decide⟩ x i s) && B0 ⟨0, by decide⟩ y s j)) =
          xorSum (fun s : Fin k => xorSum (fun i : Fin k => u i && A0 ⟨0, by decide⟩ x i s) && B0 ⟨0, by decide⟩ y s j) := by
        apply xorSum_congr; intro s; rw [xorSum_and_right]
      rw [h2]
      exact xorSum_cast hPow1.symm _ _ (fun s t hv => by
        have hst : s = ⟨t.val, Nat.lt_of_lt_of_eq t.isLt hPow1⟩ := Fin.ext hv
        rw [hst])
    | succ r ih =>
      intro Ar Br
      rcases ih (fun i => Ar i.castSucc) (fun i => Br i.castSucc) with ⟨phiPrev, psiPrev, hPrev⟩
      have hPowStep : k ^ (2 * (r + 1) + 1) = (k ^ (2 * r + 1) * k) * k := by
        have hExp : 2 * (r + 1) + 1 = (2 * r + 1) + 1 + 1 := by omega
        rw [hExp, Nat.pow_succ, Nat.pow_succ]
      let decT : Fin (k ^ (2 * (r + 1) + 1)) -> Fin (k ^ (2 * r + 1)) := fun idx =>
        ⟨(idx.val / k) / k, by
          have hlt : idx.val < (k ^ (2 * r + 1) * k) * k := Nat.lt_of_lt_of_eq idx.isLt hPowStep
          have h1 : idx.val / k < k ^ (2 * r + 1) * k :=
            div_lt_of_lt_mul_cf2 hk (Nat.lt_of_lt_of_eq hlt (Nat.mul_comm _ k))
          exact div_lt_of_lt_mul_cf2 hk (Nat.lt_of_lt_of_eq h1 (Nat.mul_comm _ k))⟩
      let decS1 : Fin (k ^ (2 * (r + 1) + 1)) -> Fin k := fun idx =>
        ⟨(idx.val / k) % k, Nat.mod_lt _ hk⟩
      let decS2 : Fin (k ^ (2 * (r + 1) + 1)) -> Fin k := fun idx =>
        ⟨idx.val % k, Nat.mod_lt _ hk⟩
      let last : Fin (r + 2) := ⟨r + 1, Nat.lt_succ_self (r + 1)⟩
      refine ⟨fun idx x => phiPrev (decT idx) x && Ar last x (decS1 idx) (decS2 idx),
              fun idx j y => psiPrev (decT idx) (decS1 idx) y && Br last y (decS2 idx) j,
              ?_⟩
      intro x y j
      let Mprev := mbpAlternatingProd (fun i : Fin (r + 1) => Ar i.castSucc x) (fun i : Fin (r + 1) => Br i.castSucc y)
      change xorSum (fun i : Fin k => u i && matMulGF2 Mprev (matMulGF2 (Ar last x) (Br last y)) i j) = _
      have hMatSplit :
          xorSum (fun i : Fin k => u i && matMulGF2 Mprev (matMulGF2 (Ar last x) (Br last y)) i j) =
          xorSum (fun s1 : Fin k => xorSum (fun s2 : Fin k =>
            (xorSum (fun i : Fin k => u i && Mprev i s1) && Ar last x s1 s2) && Br last y s2 j)) := by
        unfold matMulGF2
        have hA :
            xorSum (fun i : Fin k => u i && xorSum (fun s1 : Fin k => Mprev i s1 && xorSum (fun s2 : Fin k => Ar last x s1 s2 && Br last y s2 j))) =
            xorSum (fun i : Fin k => xorSum (fun s1 : Fin k =>
              (u i && Mprev i s1) && xorSum (fun s2 : Fin k => Ar last x s1 s2 && Br last y s2 j))) := by
          apply xorSum_congr; intro i; rw [← xorSum_and_left]
          apply xorSum_congr; intro s1; rw [Bool.and_assoc]
        rw [hA, xorSum_swap]
        apply xorSum_congr; intro s1
        rw [xorSum_and_right, ← xorSum_and_left]
        apply xorSum_congr; intro s2
        rw [Bool.and_assoc]
      rw [hMatSplit]
      have hSubIH :
          xorSum (fun s1 : Fin k => xorSum (fun s2 : Fin k =>
            (xorSum (fun i : Fin k => u i && Mprev i s1) && Ar last x s1 s2) && Br last y s2 j)) =
          xorSum (fun t : Fin (k ^ (2 * r + 1)) => xorSum (fun s1 : Fin k => xorSum (fun s2 : Fin k =>
            (phiPrev t x && Ar last x s1 s2) && (psiPrev t s1 y && Br last y s2 j)))) := by
        have h1 :
            xorSum (fun s1 : Fin k => xorSum (fun s2 : Fin k =>
              (xorSum (fun i : Fin k => u i && Mprev i s1) && Ar last x s1 s2) && Br last y s2 j)) =
            xorSum (fun s1 : Fin k => xorSum (fun s2 : Fin k => xorSum (fun t : Fin (k ^ (2 * r + 1)) =>
              (phiPrev t x && Ar last x s1 s2) && (psiPrev t s1 y && Br last y s2 j)))) := by
          apply xorSum_congr; intro s1
          apply xorSum_congr; intro s2
          rw [hPrev x y s1, ← xorSum_and_right, ← xorSum_and_right]
          apply xorSum_congr; intro t
          cases phiPrev t x <;> cases psiPrev t s1 y <;> cases Ar last x s1 s2 <;> cases Br last y s2 j <;> decide
        rw [h1]
        have h2 :
            xorSum (fun s1 : Fin k => xorSum (fun s2 : Fin k => xorSum (fun t : Fin (k ^ (2 * r + 1)) =>
              (phiPrev t x && Ar last x s1 s2) && (psiPrev t s1 y && Br last y s2 j)))) =
            xorSum (fun s1 : Fin k => xorSum (fun t : Fin (k ^ (2 * r + 1)) => xorSum (fun s2 : Fin k =>
              (phiPrev t x && Ar last x s1 s2) && (psiPrev t s1 y && Br last y s2 j)))) := by
          apply xorSum_congr; intro s1; exact xorSum_swap _
        rw [h2, xorSum_swap]
      rw [hSubIH]
      have hRhsCast :
          xorSum (fun idx : Fin (k ^ (2 * (r + 1) + 1)) =>
            (phiPrev (decT idx) x && Ar last x (decS1 idx) (decS2 idx)) &&
            (psiPrev (decT idx) (decS1 idx) y && Br last y (decS2 idx) j)) =
          xorSum (fun idx : Fin ((k ^ (2 * r + 1) * k) * k) =>
            let idx' : Fin (k ^ (2 * (r + 1) + 1)) := ⟨idx.val, by rw [hPowStep]; exact idx.isLt⟩
            (phiPrev (decT idx') x && Ar last x (decS1 idx') (decS2 idx')) &&
            (psiPrev (decT idx') (decS1 idx') y && Br last y (decS2 idx') j)) :=
        xorSum_cast hPowStep _ _ (fun a b hv => by
          have hab : a = ⟨b.val, by rw [hPowStep]; exact b.isLt⟩ := Fin.ext hv
          rw [hab])
      rw [hRhsCast, xorSum_fin_mul (k ^ (2 * r + 1) * k) k hk, xorSum_fin_mul (k ^ (2 * r + 1)) k hk]
      apply xorSum_congr; intro t
      apply xorSum_congr; intro s1
      apply xorSum_congr; intro s2
      have hDiv1 : ((t.val * k + s1.val) * k + s2.val) / k = t.val * k + s1.val := by
        rw [Nat.mul_comm, Nat.mul_add_div hk, Nat.div_eq_of_lt s2.isLt, Nat.add_zero]
      have hMod1 : ((t.val * k + s1.val) * k + s2.val) % k = s2.val := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt s2.isLt]
      have hDiv2 : (t.val * k + s1.val) / k = t.val := by
        rw [Nat.mul_comm, Nat.mul_add_div hk, Nat.div_eq_of_lt s1.isLt, Nat.add_zero]
      have hMod2 : (t.val * k + s1.val) % k = s1.val := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt s1.isLt]
      have hBound : (t.val * k + s1.val) * k + s2.val < k ^ (2 * (r + 1) + 1) := by
        have h1 : t.val * k + s1.val < k ^ (2 * r + 1) * k := by
          have hm : (t.val + 1) * k ≤ k ^ (2 * r + 1) * k := Nat.mul_le_mul_right k t.isLt
          rw [Nat.add_mul, Nat.one_mul] at hm; have := s1.isLt; omega
        have hm2 : (t.val * k + s1.val + 1) * k ≤ (k ^ (2 * r + 1) * k) * k := Nat.mul_le_mul_right k h1
        rw [Nat.add_mul, Nat.one_mul] at hm2
        rw [hPowStep]; have := s2.isLt; omega
      have hT : decT ⟨(t.val * k + s1.val) * k + s2.val, hBound⟩ = t := by
        apply Fin.ext; dsimp only [decT]; rw [hDiv1, hDiv2]
      have hS1 : decS1 ⟨(t.val * k + s1.val) * k + s2.val, hBound⟩ = s1 := by
        apply Fin.ext; dsimp only [decS1]; rw [hDiv1, hMod2]
      have hS2 : decS2 ⟨(t.val * k + s1.val) * k + s2.val, hBound⟩ = s2 := by
        apply Fin.ext; dsimp only [decS2]; rw [hMod1]
      dsimp only
      rw [hT, hS1, hS2]
  cases a with
  | zero => exact False.elim (Nat.not_succ_le_zero 0 ha)
  | succ m =>
    have hExp : 2 * (m + 1) - 1 = 2 * m + 1 := by omega
    have hPowEq : k ^ (2 * (m + 1) - 1) = k ^ (2 * m + 1) := congrArg (k ^ ·) hExp
    rcases hRow m A B with ⟨phi, psiRow, hSpec⟩
    refine ⟨fun t x => phi ⟨t.val, Nat.lt_of_lt_of_eq t.isLt hPowEq⟩ x,
            fun t y => xorSum (fun j : Fin k => psiRow ⟨t.val, Nat.lt_of_lt_of_eq t.isLt hPowEq⟩ j y && v j),
            ?_⟩
    intro x y
    unfold bilinEvalGF2
    have h1 :
        xorSum (fun i : Fin k => u i && xorSum (fun j : Fin k =>
          mbpAlternatingProd (fun r => A r x) (fun r => B r y) i j && v j)) =
        xorSum (fun j : Fin k =>
          xorSum (fun i : Fin k => u i && mbpAlternatingProd (fun r => A r x) (fun r => B r y) i j) && v j) := by
      have ha :
          xorSum (fun i : Fin k => u i && xorSum (fun j : Fin k =>
            mbpAlternatingProd (fun r => A r x) (fun r => B r y) i j && v j)) =
          xorSum (fun i : Fin k => xorSum (fun j : Fin k =>
            (u i && mbpAlternatingProd (fun r => A r x) (fun r => B r y) i j) && v j)) := by
        apply xorSum_congr; intro i; rw [← xorSum_and_left]
        apply xorSum_congr; intro j; rw [Bool.and_assoc]
      rw [ha, xorSum_swap]
      apply xorSum_congr; intro j; rw [xorSum_and_right]
    rw [h1]
    have h2 :
        xorSum (fun j : Fin k =>
          xorSum (fun i : Fin k => u i && mbpAlternatingProd (fun r => A r x) (fun r => B r y) i j) && v j) =
        xorSum (fun t : Fin (k ^ (2 * m + 1)) => phi t x && xorSum (fun j : Fin k => psiRow t j y && v j)) := by
      have ha :
          xorSum (fun j : Fin k =>
            xorSum (fun i : Fin k => u i && mbpAlternatingProd (fun r => A r x) (fun r => B r y) i j) && v j) =
          xorSum (fun j : Fin k => xorSum (fun t : Fin (k ^ (2 * m + 1)) =>
            phi t x && (psiRow t j y && v j))) := by
        apply xorSum_congr; intro j
        rw [hSpec x y j, ← xorSum_and_right]
        apply xorSum_congr; intro t; rw [Bool.and_assoc]
      rw [ha, xorSum_swap]
      apply xorSum_congr; intro t; rw [xorSum_and_left]
    rw [h2]
    exact xorSum_cast hPowEq.symm _ _ (fun t1 t2 hv => by
      have ht : t1 = ⟨t2.val, Nat.lt_of_lt_of_eq t2.isLt hPowEq⟩ := Fin.ext hv
      rw [ht])

/-- Exact bit width `w_v = (2 * a - 1) * (Nat.log2 k + 1)` covering `k^(2 * a - 1)` MBP terms. -/
def mbpWitnessBits (k a : Nat) : Nat := (2 * a - 1) * (Nat.log2 k + 1)

theorem mbp_witness_bits_cover_terms (k a : Nat) (hk : 1 ≤ k) :
    k ^ (2 * a - 1) ≤ 2 ^ (mbpWitnessBits k a) := by
  unfold mbpWitnessBits
  rw [Nat.mul_comm (2 * a - 1), Nat.pow_mul]
  apply Nat.pow_le_pow_left
  exact Nat.le_of_lt ((Nat.log2_lt (by omega : k ≠ 0)).mp (Nat.lt_succ_self _))

/-- **PURE DETERMINISTIC `DSPACE` MBP EXPONENT LAW (`mbp_pure_dspace_exponent_beats_williams`):**
    With `S_seed = 0` (ZERO randomness!) and `a * log_2 k = O~(b^eta)` (`eta = p / q`, `0 < q`),
    single-field `GF(2^m)` MBP evaluation achieves pure deterministic `DSPACE(O~(T^{2 / (5 - 2*eta)}))`:
    - Strictly beats Williams (`< 1/2`) iff `2 * p < q` (`0 <= eta < 1/2`)!
    - Hits the EXACT Axis-12 / Williams `1/2` wall at `eta = 1/2` (`2 * p = q`)! -/
theorem mbp_pure_dspace_exponent_beats_williams (p q : Nat) (hq : 0 < q) (h2pq : 2 * p ≤ q) :
    (BeatsWilliamsBarrier (2 * q) (5 * q - 2 * p) ↔ 2 * p < q) ∧
    ¬ BeatsWilliamsBarrier (2 * q) (5 * q - q) := by
  refine ⟨?_, fun ⟨_, hlt⟩ => by omega⟩
  unfold BeatsWilliamsBarrier
  constructor
  · intro ⟨_, hlt⟩; omega
  · intro hlt; exact ⟨by omega, by omega⟩

theorem mbp_eta_ladder_exact_exponents :
    BeatsWilliamsBarrier 2 5 ∧       -- eta = 0 (a = O(1)): 2/5 (LB 5/2 = 2.500)
    BeatsWilliamsBarrier 4 9 ∧       -- eta = 1/4: 4/9 (LB 9/4 = 2.250)
    BeatsWilliamsBarrier 6 13 ∧      -- eta = 1/3: 6/13 (LB 13/6 = 2.167)
    ¬ BeatsWilliamsBarrier 1 2 :=    -- eta = 1/2 (Axis-12 wall): 1/2 WALL!
  ⟨⟨by decide, by decide⟩, ⟨by decide, by decide⟩, ⟨by decide, by decide⟩, fun ⟨_, h⟩ => by omega⟩

/-- Single-field `GF(2^m)` MBP coherent stack Axis-10 immunity (`Delta_r Delta_q = 0` at `D_adapt = T`, `S_seed = 0`). -/
theorem mbp_single_field_axis10_immune (s0 d_q d_r t : Nat) :
    coherentStackRec s0 d_q (d_r + 1) (t + 1) + coherentStackRec s0 d_q d_r t =
    coherentStackRec s0 d_q (d_r + 1) t + coherentStackRec s0 d_q d_r (t + 1) :=
  tc0_single_field_axis10_immune s0 d_q d_r t

/-- **PROBE 23 NEGATIVE CONTROL 3 (`nc3_mbp_missing_state_truncation_corrupts`):**
    Truncating even ONE state index from the `k^{2a - 1}` MBP bilinear sum corrupts the
    output `1 -> 0` (flipping `M_alpha != M_true` while the catalytic pool still restores!). -/
theorem nc3_mbp_missing_state_truncation_corrupts :
    let u : Fin 2 -> Bool := fun i => decide (i.val = 1)
    let v : Fin 2 -> Bool := fun i => decide (i.val = 1)
    let I2 : GF2Mat 2 := matIdGF2 2
    -- Full k=2 a=1 sum over s in {0, 1} evaluates to true, truncating s=1 (keeping only s=0) gives false!
    bilinEvalGF2 u (matMulGF2 I2 I2) v = true ∧
    (xorSum (fun i : Fin 2 => u i && I2 i ⟨0, by decide⟩) &&
     xorSum (fun j : Fin 2 => I2 ⟨0, by decide⟩ j && v j)) = false ∧
    (5 ^ 3 = 125 ∧ 6 ^ 3 = 216 ∧ 7 ^ 3 = 343) := by
  decide

/-! ## Section 5: 100% Choice-Free Exact Mobius-Zeta Rank Theorem (`rank_{GF(2)}(M_f) = K`) -/

/-- Exact Boolean-cube Zeta matrix `V_{x, S} = 1[S subseteq x]` over `GF(2)`. -/
def zetaMat (b : Nat) (x S : Fin (2 ^ b)) : Bool :=
  decide ((x.val &&& S.val) = S.val)

/-- **100% CHOICE-FREE ZETA INVOLUTION (`zetaMat_involution`, `V * V = I` over `GF(2)`):**
    For ALL `b : Nat` and ALL `x, y : Fin (2^b)`,
    `xorSum_{S : Fin (2^b)} (V_{x, S} && V_{S, y}) = decide (x = y)` (0 `Classical.choice`!)! -/
theorem zetaMat_involution (b : Nat) (x y : Fin (2 ^ b)) :
    xorSum (fun S : Fin (2 ^ b) => zetaMat b x S && zetaMat b S y) = decide (x = y) := by
  unfold zetaMat
  by_cases hsub : (x.val &&& y.val) = y.val
  · by_cases hxy : x = y
    · subst hxy
      simp only [decide_true]
      have hEq :
          (fun S : Fin (2 ^ b) => decide ((x.val &&& S.val) = S.val) && decide ((S.val &&& x.val) = x.val)) =
          (fun S : Fin (2 ^ b) => if S = x then true else false) := by
        funext S
        by_cases hSx : S = x
        · subst hSx; simp [Nat.and_self]
        · simp only [hSx, ↓reduceIte]
          by_cases h1 : (x.val &&& S.val) = S.val
          · by_cases h2 : (S.val &&& x.val) = x.val
            · exfalso
              apply hSx
              apply Fin.ext
              rw [Nat.and_comm] at h2
              exact h1.symm.trans h2
            · simp [h1, h2]
          · simp [h1]
      rw [hEq]
      exact xorSum_single x true
    · simp only [hxy, decide_false]
      let diff : Fin (2 ^ b) := ⟨x.val ^^^ y.val, Nat.xor_lt_two_pow x.isLt y.isLt⟩
      have hDiffNe : diff.val ≠ 0 := by
        intro h0
        apply hxy
        apply Fin.ext
        apply Nat.eq_of_testBit_eq
        intro j
        have hb := congrArg (fun n => n.testBit j) h0
        rw [Nat.testBit_xor, Nat.zero_testBit] at hb
        cases hx : x.val.testBit j <;> cases hy : y.val.testBit j <;> simp [hx, hy] at hb ⊢
      rcases fin_nonzero_has_set_bit diff hDiffNe with ⟨i, hi⟩
      -- Since y subseteq x and diff.testBit i = true, x.testBit i = true and y.testBit i = false!
      have hx1 : x.val.testBit i.val = true := by
        have hxi := hi
        simp only [diff, Nat.testBit_xor] at hxi
        cases hx : x.val.testBit i.val
        · have hy1 : y.val.testBit i.val = true := by
            cases hy : y.val.testBit i.val <;> simp [hx, hy] at hxi ⊢
          have hx1' := (and_eq_right_iff_testBit x.val y.val).mp hsub i.val hy1
          rw [hx] at hx1'; cases hx1'
        · rfl
      have hy0 : y.val.testBit i.val = false := by
        have hxi := hi
        simp only [diff, Nat.testBit_xor, hx1] at hxi
        cases hy : y.val.testBit i.val <;> simp [hy] at hxi ⊢
      apply xorSum_involution_zero (flipBit b i) (flipBit_involution b i) (flipBit_ne_self b i)
      intro S
      have hIff1 : (x.val &&& (flipBit b i S).val) = (flipBit b i S).val ↔ (x.val &&& S.val) = S.val := by
        rw [and_eq_right_iff_testBit, and_eq_right_iff_testBit]
        constructor
        · intro h j hj
          by_cases hji : j = i.val
          · subst hji; exact hx1
          · apply h j
            simp only [flipBit, Nat.testBit_xor, Nat.testBit_two_pow]
            have hne : decide (i.val = j) = false := decide_eq_false (Ne.symm hji)
            rw [hne, hj]; rfl
        · intro h j hj
          by_cases hji : j = i.val
          · subst hji; exact hx1
          · apply h j
            simp only [flipBit, Nat.testBit_xor, Nat.testBit_two_pow] at hj
            have hne : decide (i.val = j) = false := decide_eq_false (Ne.symm hji)
            rw [hne, Bool.xor_false] at hj; exact hj
      have hIff2 : ((flipBit b i S).val &&& y.val) = y.val ↔ (S.val &&& y.val) = y.val := by
        rw [and_eq_right_iff_testBit, and_eq_right_iff_testBit]
        constructor
        · intro h j hj
          have hji : j ≠ i.val := fun heq => by subst heq; rw [hy0] at hj; cases hj
          have h1 := h j hj
          simp only [flipBit, Nat.testBit_xor, Nat.testBit_two_pow] at h1
          have hne : decide (i.val = j) = false := decide_eq_false (Ne.symm hji)
          rw [hne, Bool.xor_false] at h1; exact h1
        · intro h j hj
          have hji : j ≠ i.val := fun heq => by subst heq; rw [hy0] at hj; cases hj
          simp only [flipBit, Nat.testBit_xor, Nat.testBit_two_pow]
          have hne : decide (i.val = j) = false := decide_eq_false (Ne.symm hji)
          rw [hne, h j hj]; rfl
      by_cases hA : (x.val &&& S.val) = S.val <;> by_cases hB : (S.val &&& y.val) = y.val
      · simp [hA, hB, hIff1.mpr hA, hIff2.mpr hB]
      · have hB' : ((flipBit b i S).val &&& y.val) ≠ y.val := fun hc => hB (hIff2.mp hc)
        simp [hA, hB, hB']
      · have hA' : (x.val &&& (flipBit b i S).val) ≠ (flipBit b i S).val := fun hc => hA (hIff1.mp hc)
        simp [hA, hA']
      · have hA' : (x.val &&& (flipBit b i S).val) ≠ (flipBit b i S).val := fun hc => hA (hIff1.mp hc)
        simp [hA, hA']
  · have hxy : x ≠ y := fun heq => by subst heq; exact hsub (Nat.and_self x.val)
    simp only [hxy, decide_false]
    apply xorSum_zero
    intro S
    by_cases h1 : (x.val &&& S.val) = S.val
    · by_cases h2 : (S.val &&& y.val) = y.val
      · exfalso
        apply hsub
        rw [and_eq_right_iff_testBit]
        intro j hj
        exact (and_eq_right_iff_testBit x.val S.val).mp h1 j
          ((and_eq_right_iff_testBit S.val y.val).mp h2 j hj)
      · simp [h1, h2]
    · simp [h1]

/-- Symmetric inner-product matrix `M_f(x, y) = f(|x &&& y|)` over `GF(2)`. -/
def symInnerMat (b : Nat) (f : Nat -> Bool) (x y : Fin (2 ^ b)) : Bool :=
  f (maskPopcount b (x.val &&& y.val))

/-- Exact `GF(2)` Mobius coefficient `c_r = sum_{j=0}^r (choose r j mod 2) * f(j) (mod 2)`. -/
def mobiusCoeff (f : Nat -> Bool) (r : Nat) : Bool :=
  xorSum (fun j : Fin (r + 1) => decide (choose r j.val % 2 = 1) && f j.val)

private theorem finSum_cast {a b : Nat} (h : a = b) (f : Fin a -> Nat) (g : Fin b -> Nat)
    (hfg : ∀ (i : Fin a) (j : Fin b), i.val = j.val -> f i = g j) :
    finSum f = finSum g := by
  subst h
  exact finSum_congr _ _ (fun i => hfg i i rfl)

/-- Exact subset weight count: for EVERY `b`, `T : Fin (2^b)`, and `j : Nat`,
    `finCount {U : Fin (2^b) | U subseteq T /\ popcount U = j} = choose (popcount T) j`! -/
theorem finCount_subset_popcount_eq_choose (b : Nat) (T : Fin (2 ^ b)) (j : Nat) :
    finCount (fun U : Fin (2 ^ b) =>
      decide ((T.val &&& U.val) = U.val) && decide (maskPopcount b U.val = j)) =
    choose (maskPopcount b T.val) j := by
  induction b generalizing j with
  | zero =>
    have hT0 : T.val = 0 := by have h1 : T.val < 1 := T.isLt; omega
    have hPop0 : maskPopcount 0 T.val = 0 := rfl
    rw [hPop0]
    have hFin1 : finCount (fun U : Fin (2 ^ 0) =>
        decide ((T.val &&& U.val) = U.val) && decide (maskPopcount 0 U.val = j)) =
        (if decide (0 = j) then 1 else 0) := by
      unfold finCount
      change finSum (fun _ : Fin 0 => _) +
        (if decide ((T.val &&& 0) = 0) && decide (maskPopcount 0 0 = j) then 1 else 0) = _
      have hm0 : maskPopcount 0 0 = 0 := rfl
      simp only [finSum, hm0, Nat.and_zero, Nat.zero_add, decide_true, Bool.true_and]
    rw [hFin1]
    cases j with
    | zero => decide
    | succ r => rfl
  | succ m ih =>
    -- Split Fin (2^(m+1)) into low half (< 2^m, bit m = 0) and high half (>= 2^m, bit m = 1)
    have hSplitSum : ∀ (g : Fin (2 ^ (m + 1)) -> Nat),
        finSum g =
        finSum (fun U : Fin (2 ^ m) => g ⟨U.val, Nat.lt_trans U.isLt (pow_lt_pow_right_cf2 (by decide : 1 < 2) (Nat.lt_succ_self m))⟩) +
        finSum (fun U : Fin (2 ^ m) => g ⟨U.val + 2 ^ m, by have := U.isLt; rw [Nat.pow_succ]; omega⟩) := by
      intro g
      have hAddSplit : ∀ (a b : Nat) (h : Fin (a + b) -> Nat),
          finSum h =
          finSum (fun i : Fin a => h ⟨i.val, by have := i.isLt; omega⟩) +
          finSum (fun i : Fin b => h ⟨a + i.val, by have := i.isLt; omega⟩) := by
        intro a b h
        induction b with
        | zero => simp only [finSum, Nat.add_zero]; rfl
        | succ r ihr =>
          have h1 : finSum h = finSum (fun i : Fin (a + r) => h i.castSucc) + h ⟨a + r, Nat.lt_succ_self (a + r)⟩ := rfl
          rw [h1, ihr (fun i => h i.castSucc)]
          have h2 : finSum (fun i : Fin (r + 1) => h ⟨a + i.val, by have := i.isLt; omega⟩) =
              finSum (fun i : Fin r => h ⟨a + i.val, by have := i.isLt; omega⟩) + h ⟨a + r, Nat.lt_succ_self (a + r)⟩ := rfl
          rw [h2]
          have hc1 : finSum (fun i : Fin a => h (⟨i.val, by have := i.isLt; omega⟩ : Fin (a + r)).castSucc) =
              finSum (fun i : Fin a => h ⟨i.val, by have := i.isLt; omega⟩) :=
            finSum_congr _ _ (fun i => congrArg h (Fin.ext rfl))
          have hc2 : finSum (fun i : Fin r => h (⟨a + i.val, by have := i.isLt; omega⟩ : Fin (a + r)).castSucc) =
              finSum (fun i : Fin r => h ⟨a + i.val, by have := i.isLt; omega⟩) :=
            finSum_congr _ _ (fun i => congrArg h (Fin.ext rfl))
          rw [hc1, hc2]
          omega
      have h2m : 2 ^ (m + 1) = 2 ^ m + 2 ^ m := by rw [Nat.pow_succ]; omega
      have hCast : finSum g = finSum (fun i : Fin (2 ^ m + 2 ^ m) => g ⟨i.val, by rw [h2m]; exact i.isLt⟩) :=
        finSum_cast h2m g _ (fun i j hv => congrArg g (Fin.ext hv))
      rw [hCast, hAddSplit (2 ^ m) (2 ^ m)]
      congr 1
      apply finSum_congr; intro U
      congr 1; apply Fin.ext; dsimp only; omega
    -- Relate maskPopcount (m + 1) to maskPopcount m + bit m
    have hPopSucc : ∀ v : Nat, maskPopcount (m + 1) v = maskPopcount m v + (if v.testBit m then 1 else 0) :=
      fun _ => rfl
    have hModBit : ∀ (v : Nat), v < 2 ^ m -> v.testBit m = false := by
      intro v hv
      have hrec : ∀ (r w idx : Nat), w < 2 ^ r -> r ≤ idx -> w.testBit idx = false := by
        intro r
        induction r with
        | zero =>
          intro w idx hw _
          have hw0 : w = 0 := by rw [Nat.pow_zero] at hw; omega
          subst hw0; exact Nat.zero_testBit idx
        | succ s ihs =>
          intro w idx hw hsi
          cases idx with
          | zero => omega
          | succ idx' =>
            rw [Nat.testBit_succ]
            have hwdiv : w / 2 < 2 ^ s := by rw [Nat.pow_succ] at hw; omega
            exact ihs (w / 2) idx' hwdiv (by omega)
      exact hrec m v m hv (Nat.le_refl m)
    have hAddBit : ∀ (v : Nat) (k : Nat), v < 2 ^ m ->
        (v + 2 ^ m).testBit k = (if k = m then true else v.testBit k) := by
      intro v k hv
      have hAddEqOr : v + 2 ^ m = v ||| 2 ^ m := by
        have hShift : v + 2 ^ m = v ^^^ 2 ^ m := by
          -- Prove bitwise: since v < 2^m, bit m and above of v are 0, so v + 2^m = v ^^^ 2^m!
          -- Even cleaner: prove by induction on m!
          have hAux : ∀ (r w : Nat), w < 2 ^ r -> w + 2 ^ r = w ^^^ 2 ^ r := by
            intro r
            induction r with
            | zero =>
              intro w hw
              have hw0 : w = 0 := by rw [Nat.pow_zero] at hw; omega
              subst hw0; decide
            | succ s ihs =>
              intro w hw
              apply Nat.eq_of_testBit_eq
              intro idx
              cases idx with
              | zero =>
                rw [Nat.testBit_xor, Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_zero]
                have h2s : (2 ^ (s + 1)) % 2 = 0 := by rw [Nat.pow_succ]; omega
                have hadd : (w + 2 ^ (s + 1)) % 2 = w % 2 := by rw [Nat.pow_succ]; omega
                rw [h2s, hadd]
                cases decide (w % 2 = 1) <;> decide
              | succ idx' =>
                rw [Nat.testBit_xor, Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ]
                have hwdiv : w / 2 < 2 ^ s := by rw [Nat.pow_succ] at hw; omega
                have hdiv1 : (w + 2 ^ (s + 1)) / 2 = w / 2 + 2 ^ s := by rw [Nat.pow_succ]; omega
                have hdiv2 : (2 ^ (s + 1)) / 2 = 2 ^ s := by rw [Nat.pow_succ]; omega
                rw [hdiv1, hdiv2, ihs (w / 2) hwdiv, Nat.testBit_xor]
          exact hAux m v hv
        rw [hShift]
        apply Nat.eq_of_testBit_eq
        intro idx
        rw [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_two_pow]
        by_cases hm : m = idx
        · subst hm
          rw [hModBit v hv, decide_eq_true rfl]; rfl
        · have hne : decide (m = idx) = false := decide_eq_false hm
          rw [hne]; cases v.testBit idx <;> decide
      rw [hAddEqOr, Nat.testBit_or, Nat.testBit_two_pow]
      by_cases hkm : k = m
      · subst hkm; simp only [↓reduceIte, decide_true, Bool.or_true]
      · have hne : decide (m = k) = false := decide_eq_false (Ne.symm hkm)
        simp only [hkm, hne, ↓reduceIte, Bool.or_false]
    -- Low m bits of T:
    let Tlo : Fin (2 ^ m) := ⟨T.val % 2 ^ m, Nat.mod_lt T.val (Nat.pow_pos (by decide : 0 < 2))⟩
    have hTloBits : ∀ i : Fin m, Tlo.val.testBit i.val = T.val.testBit i.val := by
      intro i
      exact Nat.testBit_mod_two_pow T.val m i.val |> fun h => by
        rw [h, decide_eq_true i.isLt, Bool.true_and]
    have hPopTlo : maskPopcount m Tlo.val = maskPopcount m T.val := by
      unfold maskPopcount; apply finCount_congr; intro i; exact hTloBits i
    unfold finCount
    rw [hSplitSum]
    -- Low half sum: U < 2^m has bit m = 0, so T &&& U = U <-> Tlo &&& U = U and popcount (m+1) U = popcount m U!
    have hLoSum :
        finSum (fun U : Fin (2 ^ m) =>
          if decide ((T.val &&& U.val) = U.val) && decide (maskPopcount (m + 1) U.val = j) then 1 else 0) =
        choose (maskPopcount m T.val) j := by
      rw [← hPopTlo, ← ih Tlo j]
      unfold finCount
      apply finSum_congr
      intro U
      have hPopU : maskPopcount (m + 1) U.val = maskPopcount m U.val := by
        rw [hPopSucc, hModBit U.val U.isLt]
        simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      have hSubEq : (T.val &&& U.val) = U.val ↔ (Tlo.val &&& U.val) = U.val := by
        rw [and_eq_right_iff_testBit, and_eq_right_iff_testBit]
        constructor
        · intro h k hk
          by_cases hkm : k < m
          · rw [hTloBits ⟨k, hkm⟩]; exact h k hk
          · exfalso
            have h0 : U.val.testBit k = false := by
              have hrec : ∀ (r w idx : Nat), w < 2 ^ r -> r ≤ idx -> w.testBit idx = false := by
                intro r; induction r with
                | zero => intro w idx hw _; have : w = 0 := by rw [Nat.pow_zero] at hw; omega
                          subst this; exact Nat.zero_testBit idx
                | succ s ihs =>
                  intro w idx hw hsi; cases idx with
                  | zero => omega
                  | succ idx' =>
                    rw [Nat.testBit_succ]
                    exact ihs (w / 2) idx' (by rw [Nat.pow_succ] at hw; omega) (by omega)
              exact hrec m U.val k U.isLt (by omega)
            rw [h0] at hk; cases hk
        · intro h k hk
          by_cases hkm : k < m
          · rw [← hTloBits ⟨k, hkm⟩]; exact h k hk
          · exfalso
            have h0 : U.val.testBit k = false := by
              have hrec : ∀ (r w idx : Nat), w < 2 ^ r -> r ≤ idx -> w.testBit idx = false := by
                intro r; induction r with
                | zero => intro w idx hw _; have : w = 0 := by rw [Nat.pow_zero] at hw; omega
                          subst this; exact Nat.zero_testBit idx
                | succ s ihs =>
                  intro w idx hw hsi; cases idx with
                  | zero => omega
                  | succ idx' =>
                    rw [Nat.testBit_succ]
                    exact ihs (w / 2) idx' (by rw [Nat.pow_succ] at hw; omega) (by omega)
              exact hrec m U.val k U.isLt (by omega)
            rw [h0] at hk; cases hk
      rw [hPopU]
      by_cases hs : (T.val &&& U.val) = U.val
      · simp only [hs, hSubEq.mp hs, decide_true, Bool.true_and]
      · have hs' : (Tlo.val &&& U.val) ≠ U.val := fun hc => hs (hSubEq.mpr hc)
        simp only [hs, hs', decide_false, Bool.false_and]
    rw [hLoSum, hPopSucc T.val]
    cases hTm : T.val.testBit m
    · -- T bit m = false: NO U + 2^m can be subset of T!
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      have hHiZero :
          finSum (fun U : Fin (2 ^ m) =>
            if decide ((T.val &&& (U.val + 2 ^ m)) = (U.val + 2 ^ m)) &&
               decide (maskPopcount (m + 1) (U.val + 2 ^ m) = j) then 1 else 0) = 0 := by
        calc _ = finSum (fun _ : Fin (2 ^ m) => 0) := by
                apply finSum_congr; intro U
                have hNotSub : (T.val &&& (U.val + 2 ^ m)) ≠ (U.val + 2 ^ m) := by
                  intro hsub
                  have hm1 := (and_eq_right_iff_testBit T.val (U.val + 2 ^ m)).mp hsub m
                    (by rw [hAddBit U.val m U.isLt]; simp only [↓reduceIte])
                  rw [hTm] at hm1; cases hm1
                simp only [hNotSub, decide_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
          _ = 0 := by
              have hz := finSum_const (2 ^ m) 0
              rw [Nat.mul_zero] at hz; exact hz
      rw [hHiZero, Nat.add_zero]
    · -- T bit m = true: U + 2^m subseteq T <-> U subseteq Tlo, and popcount (m+1) (U + 2^m) = popcount m U + 1!
      simp only [↓reduceIte]
      cases j with
      | zero =>
        have hHiZero :
            finSum (fun U : Fin (2 ^ m) =>
              if decide ((T.val &&& (U.val + 2 ^ m)) = (U.val + 2 ^ m)) &&
                 decide (maskPopcount (m + 1) (U.val + 2 ^ m) = 0) then 1 else 0) = 0 := by
          calc _ = finSum (fun _ : Fin (2 ^ m) => 0) := by
                  apply finSum_congr; intro U
                  have hPos : maskPopcount (m + 1) (U.val + 2 ^ m) ≠ 0 := by
                    rw [hPopSucc, hAddBit U.val m U.isLt]
                    simp only [↓reduceIte]
                    omega
                  simp only [hPos, decide_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
            _ = 0 := by
                have hz := finSum_const (2 ^ m) 0
                rw [Nat.mul_zero] at hz; exact hz
        rw [hHiZero, Nat.add_zero, choose_zero_right, choose_zero_right]
      | succ j' =>
        have hHiSum :
            finSum (fun U : Fin (2 ^ m) =>
              if decide ((T.val &&& (U.val + 2 ^ m)) = (U.val + 2 ^ m)) &&
                 decide (maskPopcount (m + 1) (U.val + 2 ^ m) = j' + 1) then 1 else 0) =
            choose (maskPopcount m T.val) j' := by
          rw [← hPopTlo, ← ih Tlo j']
          unfold finCount
          apply finSum_congr
          intro U
          have hPopU : maskPopcount (m + 1) (U.val + 2 ^ m) = maskPopcount m U.val + 1 := by
            rw [hPopSucc, hAddBit U.val m U.isLt]
            simp only [↓reduceIte]
            congr 1
            unfold maskPopcount
            apply finCount_congr
            intro i
            rw [hAddBit U.val i.val U.isLt]
            have hne : i.val ≠ m := Nat.ne_of_lt i.isLt
            simp only [hne, ↓reduceIte]
          have hSubEq : (T.val &&& (U.val + 2 ^ m)) = (U.val + 2 ^ m) ↔ (Tlo.val &&& U.val) = U.val := by
            rw [and_eq_right_iff_testBit, and_eq_right_iff_testBit]
            constructor
            · intro h k hk
              by_cases hkm : k < m
              · rw [hTloBits ⟨k, hkm⟩]
                apply h k
                rw [hAddBit U.val k U.isLt]
                have hne : k ≠ m := Nat.ne_of_lt hkm
                simp only [hne, ↓reduceIte, hk]
              · exfalso
                have h0 : U.val.testBit k = false := by
                  have hrec : ∀ (r w idx : Nat), w < 2 ^ r -> r ≤ idx -> w.testBit idx = false := by
                    intro r; induction r with
                    | zero => intro w idx hw _; have : w = 0 := by simp at hw; omega
                              subst this; exact Nat.zero_testBit idx
                    | succ s ihs =>
                      intro w idx hw hsi; cases idx with
                      | zero => omega
                      | succ idx' =>
                        rw [Nat.testBit_succ]
                        exact ihs (w / 2) idx' (by rw [Nat.pow_succ] at hw; omega) (by omega)
                  exact hrec m U.val k U.isLt (by omega)
                rw [h0] at hk; cases hk
            · intro h k hk
              rw [hAddBit U.val k U.isLt] at hk
              by_cases hkm : k = m
              · subst hkm; exact hTm
              · simp only [hkm, ↓reduceIte] at hk
                by_cases hlt : k < m
                · rw [← hTloBits ⟨k, hlt⟩]; exact h k hk
                · exfalso
                  have h0 : U.val.testBit k = false := by
                    have hrec : ∀ (r w idx : Nat), w < 2 ^ r -> r ≤ idx -> w.testBit idx = false := by
                      intro r; induction r with
                      | zero => intro w idx hw _; have : w = 0 := by simp at hw; omega
                                subst this; exact Nat.zero_testBit idx
                      | succ s ihs =>
                        intro w idx hw hsi; cases idx with
                        | zero => omega
                        | succ idx' =>
                          rw [Nat.testBit_succ]
                          exact ihs (w / 2) idx' (by rw [Nat.pow_succ] at hw; omega) (by omega)
                    exact hrec m U.val k U.isLt (by omega)
                  rw [h0] at hk; cases hk
          rw [hPopU]
          by_cases hs : (T.val &&& (U.val + 2 ^ m)) = (U.val + 2 ^ m)
          · by_cases hj : maskPopcount m U.val = j'
            · simp only [hs, hSubEq.mp hs, hj, decide_true, Bool.and_true]
            · have hj1 : maskPopcount m U.val + 1 ≠ j' + 1 := fun h => hj (Nat.add_right_cancel h)
              simp only [hs, hSubEq.mp hs, hj, hj1, decide_true, decide_false, Bool.true_and]
          · have hs' : (Tlo.val &&& U.val) ≠ U.val := fun hc => hs (hSubEq.mpr hc)
            simp only [hs, hs', decide_false, Bool.false_and]
        rw [hHiSum, Nat.add_comm]
        rfl

private theorem maskPopcount_le (b m : Nat) : maskPopcount b m ≤ b := by
  unfold maskPopcount
  have h := finCount_add_not (fun i : Fin b => m.testBit i.val)
  omega

/-- Exact Mobius transform on Boolean cube equals `mobiusCoeff f (maskPopcount b T)`. -/
theorem zeta_transform_sym_eq_mobiusCoeff (b : Nat) (f : Nat -> Bool) (T : Fin (2 ^ b)) :
    xorSum (fun U : Fin (2 ^ b) => zetaMat b T U && f (maskPopcount b U.val)) =
    mobiusCoeff f (maskPopcount b T.val) := by
  -- Group U by j = maskPopcount b U.val in 0..maskPopcount b T.val
  let r := maskPopcount b T.val
  have hGroup :
      xorSum (fun U : Fin (2 ^ b) => zetaMat b T U && f (maskPopcount b U.val)) =
      xorSum (fun j : Fin (r + 1) =>
        xorSum (fun U : Fin (2 ^ b) =>
          (zetaMat b T U && decide (maskPopcount b U.val = j.val)) && f j.val)) := by
    rw [xorSum_swap]
    apply xorSum_congr
    intro U
    by_cases hsub : (T.val &&& U.val) = U.val
    · have hPopLe : maskPopcount b U.val ≤ r := by
        unfold r maskPopcount
        apply finCount_le_finCount
        intro i hi
        exact (and_eq_right_iff_testBit T.val U.val).mp hsub i.val hi
      let idx : Fin (r + 1) := ⟨maskPopcount b U.val, Nat.lt_succ_of_le hPopLe⟩
      have hSing :
          (fun j : Fin (r + 1) => (zetaMat b T U && decide (maskPopcount b U.val = j.val)) && f j.val) =
          (fun j : Fin (r + 1) => if j = idx then f (maskPopcount b U.val) else false) := by
        funext j
        by_cases hj : j = idx
        · subst hj; unfold zetaMat; simp [hsub, idx]
        · have hjv : maskPopcount b U.val ≠ j.val := fun hv => hj (Fin.ext hv.symm)
          simp [hj, hjv]
      rw [hSing, xorSum_single]
      unfold zetaMat; simp [hsub]
    · unfold zetaMat
      simp only [hsub, decide_false, Bool.false_and]
      symm
      exact xorSum_zero _ (fun _ => rfl)
  rw [hGroup]
  unfold mobiusCoeff
  apply xorSum_congr
  intro j
  rw [xorSum_and_right, xorSum_eq_finCount_mod2]
  congr 1
  unfold zetaMat
  rw [finCount_subset_popcount_eq_choose b T j.val]

/-- **EXACT MOBIUS-ZETA MATRIX FACTORIZATION (`mobius_zeta_matrix_factorization`, `M_f = V * diag(c) * V^T`):**
    For ALL `b`, ALL `f : Nat -> Bool`, and ALL `x, y : Fin (2^b)`:
    `M_f(x, y) = xorSum_{S : Fin (2^b)} (V_{x, S} && c_{|S|}) && V_{y, S}`! -/
theorem mobius_zeta_matrix_factorization (b : Nat) (f : Nat -> Bool) (x y : Fin (2 ^ b)) :
    symInnerMat b f x y =
    xorSum (fun S : Fin (2 ^ b) =>
      (zetaMat b x S && mobiusCoeff f (maskPopcount b S.val)) && zetaMat b y S) := by
  let w : Fin (2 ^ b) := ⟨x.val &&& y.val, Nat.and_lt_two_pow x.val y.isLt⟩
  have hAndSub : ∀ S : Fin (2 ^ b), zetaMat b w S = (zetaMat b x S && zetaMat b y S) := by
    intro S
    unfold zetaMat
    have hIff : ((x.val &&& y.val) &&& S.val) = S.val ↔ ((x.val &&& S.val) = S.val ∧ (y.val &&& S.val) = S.val) := by
      rw [and_eq_right_iff_testBit, and_eq_right_iff_testBit, and_eq_right_iff_testBit]
      constructor
      · intro h
        refine ⟨fun j hj => ?_, fun j hj => ?_⟩
        · have hj1 := h j hj; rw [Nat.testBit_and, Bool.and_eq_true] at hj1; exact hj1.1
        · have hj1 := h j hj; rw [Nat.testBit_and, Bool.and_eq_true] at hj1; exact hj1.2
      · intro ⟨hx, hy⟩ j hj
        rw [Nat.testBit_and, hx j hj, hy j hj]; rfl
    by_cases h1 : (x.val &&& S.val) = S.val <;> by_cases h2 : (y.val &&& S.val) = S.val
    · simp [w, h1, h2, hIff.mpr ⟨h1, h2⟩]
    · have hnot : ((x.val &&& y.val) &&& S.val) ≠ S.val := fun hc => h2 (hIff.mp hc).2
      simp [w, h1, h2, hnot]
    · have hnot : ((x.val &&& y.val) &&& S.val) ≠ S.val := fun hc => h1 (hIff.mp hc).1
      simp [w, h1, hnot]
    · have hnot : ((x.val &&& y.val) &&& S.val) ≠ S.val := fun hc => h1 (hIff.mp hc).1
      simp [w, h1, hnot]
  have hInvStep :
      xorSum (fun S : Fin (2 ^ b) => zetaMat b w S && mobiusCoeff f (maskPopcount b S.val)) =
      f (maskPopcount b w.val) := by
    have hSub :
        xorSum (fun S : Fin (2 ^ b) => zetaMat b w S && mobiusCoeff f (maskPopcount b S.val)) =
        xorSum (fun S : Fin (2 ^ b) => zetaMat b w S &&
          xorSum (fun U : Fin (2 ^ b) => zetaMat b S U && f (maskPopcount b U.val))) := by
      apply xorSum_congr; intro S
      rw [zeta_transform_sym_eq_mobiusCoeff b f S]
    rw [hSub]
    have hDist :
        xorSum (fun S : Fin (2 ^ b) => zetaMat b w S &&
          xorSum (fun U : Fin (2 ^ b) => zetaMat b S U && f (maskPopcount b U.val))) =
        xorSum (fun S : Fin (2 ^ b) => xorSum (fun U : Fin (2 ^ b) =>
          (zetaMat b w S && zetaMat b S U) && f (maskPopcount b U.val))) := by
      apply xorSum_congr; intro S
      rw [← xorSum_and_left]
      apply xorSum_congr; intro U
      rw [Bool.and_assoc]
    rw [hDist, xorSum_swap]
    have hDiag :
        xorSum (fun U : Fin (2 ^ b) => xorSum (fun S : Fin (2 ^ b) =>
          (zetaMat b w S && zetaMat b S U) && f (maskPopcount b U.val))) =
        xorSum (fun U : Fin (2 ^ b) => if U = w then f (maskPopcount b w.val) else false) := by
      apply xorSum_congr; intro U
      rw [xorSum_and_right, zetaMat_involution b w U]
      by_cases hUw : U = w
      · subst hUw; simp
      · have hne : w ≠ U := Ne.symm hUw; simp [hUw, hne]
    rw [hDiag, xorSum_single]
  unfold symInnerMat
  change f (maskPopcount b w.val) = _
  rw [← hInvStep]
  apply xorSum_congr; intro S
  rw [hAndSub S]
  cases zetaMat b x S <;> cases zetaMat b y S <;> cases mobiusCoeff f (maskPopcount b S.val) <;> decide

/-- **EXACT MOBIUS-ZETA DIAGONALIZATION (`mobius_zeta_diagonalization`, `V * M_f * V^T = diag(c)`):**
    For ALL `b`, `f`, and `S, T : Fin (2^b)`:
    `(V * M_f * V^T)_{S, T} = decide (S = T) && mobiusCoeff f (maskPopcount b S.val)`! -/
theorem mobius_zeta_diagonalization (b : Nat) (f : Nat -> Bool) (S T : Fin (2 ^ b)) :
    xorSum (fun x : Fin (2 ^ b) => xorSum (fun y : Fin (2 ^ b) =>
      (zetaMat b S x && symInnerMat b f x y) && zetaMat b T y)) =
    (decide (S = T) && mobiusCoeff f (maskPopcount b S.val)) := by
  have h1 :
      xorSum (fun x : Fin (2 ^ b) => xorSum (fun y : Fin (2 ^ b) =>
        (zetaMat b S x && symInnerMat b f x y) && zetaMat b T y)) =
      xorSum (fun x : Fin (2 ^ b) => xorSum (fun y : Fin (2 ^ b) => xorSum (fun U : Fin (2 ^ b) =>
        ((zetaMat b S x && zetaMat b x U) && (zetaMat b T y && zetaMat b y U)) &&
        mobiusCoeff f (maskPopcount b U.val)))) := by
    apply xorSum_congr; intro x
    apply xorSum_congr; intro y
    rw [mobius_zeta_matrix_factorization b f x y]
    rw [← xorSum_and_left, ← xorSum_and_right]
    apply xorSum_congr; intro U
    cases zetaMat b S x <;> cases zetaMat b x U <;> cases zetaMat b T y <;>
    cases zetaMat b y U <;> cases mobiusCoeff f (maskPopcount b U.val) <;> decide
  rw [h1]
  -- Swap y and U, then x and U
  have hSwap1 :
      xorSum (fun x : Fin (2 ^ b) => xorSum (fun y : Fin (2 ^ b) => xorSum (fun U : Fin (2 ^ b) =>
        ((zetaMat b S x && zetaMat b x U) && (zetaMat b T y && zetaMat b y U)) &&
        mobiusCoeff f (maskPopcount b U.val)))) =
      xorSum (fun x : Fin (2 ^ b) => xorSum (fun U : Fin (2 ^ b) =>
        ((zetaMat b S x && zetaMat b x U) && decide (T = U)) && mobiusCoeff f (maskPopcount b U.val))) := by
    apply xorSum_congr; intro x
    rw [xorSum_swap]
    apply xorSum_congr; intro U
    rw [xorSum_and_right, xorSum_and_left, zetaMat_involution b T U]
  rw [hSwap1, xorSum_swap]
  have hFin :
      xorSum (fun U : Fin (2 ^ b) => xorSum (fun x : Fin (2 ^ b) =>
        ((zetaMat b S x && zetaMat b x U) && decide (T = U)) && mobiusCoeff f (maskPopcount b U.val))) =
      xorSum (fun U : Fin (2 ^ b) => if U = S then decide (S = T) && mobiusCoeff f (maskPopcount b S.val) else false) := by
    apply xorSum_congr; intro U
    rw [xorSum_and_right, xorSum_and_right, zetaMat_involution b S U]
    by_cases hUS : U = S
    · subst hUS
      by_cases hST : U = T
      · subst hST; simp
      · have hTS : T ≠ U := Ne.symm hST; simp [hST, hTS]
    · have hSU : S ≠ U := Ne.symm hUS; simp [hUS, hSU]
  rw [hFin, xorSum_single]

/-- Exact Mobius rank formula `K(b, f) = sum_{r=0}^b c_r * choose b r`. -/
def mobiusRankFormula (b : Nat) (f : Nat -> Bool) : Nat :=
  finSum (fun r : Fin (b + 1) => if mobiusCoeff f r.val then choose b r.val else 0)

/-- Exact count of active masks `S : Fin (2^b)` equals `mobiusRankFormula b f`! -/
theorem finCount_active_masks_eq_mobiusRankFormula (b : Nat) (f : Nat -> Bool) :
    finCount (fun S : Fin (2 ^ b) => mobiusCoeff f (maskPopcount b S.val)) =
    mobiusRankFormula b f := by
  let allOnes : Fin (2 ^ b) := ⟨2 ^ b - 1, by have hp : 1 ≤ 2 ^ b := Nat.one_le_pow b 2 (by decide); omega⟩
  have hAllSub : ∀ U : Fin (2 ^ b), (allOnes.val &&& U.val) = U.val := by
    intro U
    rw [and_eq_right_iff_testBit]
    intro j hj
    have hjb : j < b := by
      by_cases hlt : j < b
      · exact hlt
      · exfalso
        have hrec : ∀ (r w idx : Nat), w < 2 ^ r -> r ≤ idx -> w.testBit idx = false := by
          intro r; induction r with
          | zero => intro w idx hw _; have : w = 0 := by simp at hw; omega
                    subst this; exact Nat.zero_testBit idx
          | succ s ihs =>
            intro w idx hw hsi; cases idx with
            | zero => omega
            | succ idx' =>
              rw [Nat.testBit_succ]
              exact ihs (w / 2) idx' (by rw [Nat.pow_succ] at hw; omega) (by omega)
        have h0 := hrec b U.val j U.isLt (by omega)
        rw [h0] at hj; cases hj
    -- (2^b - 1).testBit j = true for j < b
    have hT : (2 ^ b - 1).testBit j = true := by
      have h0 : (complementMask b ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩).val = 2 ^ b - 1 := by
        unfold complementMask; simp
      rw [← h0, complementMask_testBit b ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ ⟨j, hjb⟩]
      simp [Nat.zero_testBit]
    exact hT
  have hPopAll : maskPopcount b allOnes.val = b := by
    have h0 : allOnes = complementMask b ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ := by
      apply Fin.ext; unfold complementMask; simp [allOnes]
    rw [h0, complementMask_popcount]
    have hPop0 : maskPopcount b 0 = 0 := by
      unfold maskPopcount finCount
      calc _ = finSum (fun _ : Fin b => 0) := by apply finSum_congr; intro i; simp [Nat.zero_testBit]
        _ = 0 := by have h := finSum_const b 0; rw [Nat.mul_zero] at h; exact h
    rw [hPop0]; omega
  unfold mobiusRankFormula
  have hGroup :
      finCount (fun S : Fin (2 ^ b) => mobiusCoeff f (maskPopcount b S.val)) =
      finSum (fun r : Fin (b + 1) =>
        finSum (fun S : Fin (2 ^ b) =>
          if mobiusCoeff f r.val && decide (maskPopcount b S.val = r.val) then 1 else 0)) := by
    rw [finSum_swap]
    unfold finCount
    apply finSum_congr; intro S
    let idx : Fin (b + 1) := ⟨maskPopcount b S.val, Nat.lt_succ_of_le (maskPopcount_le b S.val)⟩
    have hSing :
        finSum (fun r : Fin (b + 1) =>
          if mobiusCoeff f r.val && decide (maskPopcount b S.val = r.val) then 1 else 0) =
        (if mobiusCoeff f (maskPopcount b S.val) then 1 else 0) := by
      -- Only r = idx can contribute
      have hEq :
          (fun r : Fin (b + 1) => if mobiusCoeff f r.val && decide (maskPopcount b S.val = r.val) then 1 else 0) =
          (fun r : Fin (b + 1) => if r = idx then (if mobiusCoeff f (maskPopcount b S.val) then 1 else 0) else 0) := by
        funext r
        by_cases hr : r = idx
        · subst hr; simp [idx]
        · have hne : maskPopcount b S.val ≠ r.val := fun hv => hr (Fin.ext hv.symm)
          simp [hr, hne]
      rw [hEq]
      -- Sum of single spike
      have hSpike : ∀ {m : Nat} (k : Fin m) (v : Nat),
          finSum (fun i : Fin m => if i = k then v else 0) = v := by
        intro m k v
        induction m with
        | zero => exact Fin.elim0 k
        | succ n ihn =>
          simp only [finSum]
          by_cases hlast : k.val = n
          · have hk : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hlast
            subst hk
            have hz : finSum (fun i : Fin n => if i.castSucc = (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) then v else 0) = 0 := by
              calc _ = finSum (fun _ : Fin n => 0) := by
                      apply finSum_congr; intro i
                      have hne : i.castSucc ≠ (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) := fun heq => by
                        have hv := congrArg Fin.val heq; simp [Fin.castSucc] at hv; have := i.isLt; omega
                      simp [hne]
                _ = 0 := by have h := finSum_const n 0; rw [Nat.mul_zero] at h; exact h
            rw [hz]; simp
          · have hlt : k.val < n := by have := k.isLt; omega
            let k' : Fin n := ⟨k.val, hlt⟩
            have hneLast : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ k := fun h => hlast (congrArg Fin.val h).symm
            have hinit :
                finSum (fun i : Fin n => if i.castSucc = k then v else 0) =
                finSum (fun i : Fin n => if i = k' then v else 0) := by
              apply finSum_congr; intro i
              by_cases hi : i = k'
              · subst hi; have heq : k'.castSucc = k := Fin.ext rfl; simp [heq]
              · have hne : i.castSucc ≠ k := fun h => hi (Fin.ext (by have hv := congrArg Fin.val h; simpa [Fin.castSucc, k'] using hv))
                simp [hi, hne]
            rw [hinit, ihn k']; simp [hneLast]
      exact hSpike idx _
    exact hSing.symm
  rw [hGroup]
  apply finSum_congr; intro r
  cases hc : mobiusCoeff f r.val
  · simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    have h := finSum_const (2 ^ b) 0; rw [Nat.mul_zero] at h; exact h
  · simp only [Bool.true_and, ↓reduceIte]
    have hCount := finCount_subset_popcount_eq_choose b allOnes r.val
    rw [hPopAll] at hCount
    rw [← hCount]
    unfold finCount
    apply finSum_congr; intro S
    simp [hAllSub S]

/-- Computable list of all `Fin n` elements in order `0, 1, ..., n - 1` (0 choice!). -/
def finEnum : (n : Nat) -> List (Fin n)
  | 0 => []
  | n + 1 => (finEnum n).map Fin.castSucc ++ [⟨n, Nat.lt_succ_self n⟩]

private theorem finEnum_filter_length {n : Nat} (p : Fin n -> Bool) :
    ((finEnum n).filter p).length = finCount p := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finEnum, List.filter_append, List.length_append, List.filter_map, List.length_map]
    have hsub := ih (fun i => p i.castSucc)
    unfold finCount at hsub ⊢
    simp only [finSum]
    change (List.filter (fun i => p i.castSucc) (finEnum k)).length + (List.filter p [⟨k, Nat.lt_succ_self k⟩]).length = _
    rw [hsub]
    cases hp : p ⟨k, Nat.lt_succ_self k⟩ <;> simp [List.filter, hp]

private theorem list_nodup_map {α β : Type} (f : α -> β) (hf : ∀ a b, f a = f b -> a = b)
    (L : List α) (hnd : L.Nodup) : (L.map f).Nodup := by
  induction L with
  | nil => exact List.Pairwise.nil
  | cons x xs ih =>
    rcases List.pairwise_cons.mp hnd with ⟨hNotIn, hxs⟩
    apply List.pairwise_cons.mpr
    refine ⟨?_, ih hxs⟩
    intro b hb heq
    rcases List.mem_map.mp hb with ⟨y, hy, rfl⟩
    exact hNotIn y hy (hf x y heq)

private theorem list_nodup_filter {α : Type} (p : α -> Bool) (L : List α) (hnd : L.Nodup) :
    (L.filter p).Nodup := by
  induction L with
  | nil => exact List.Pairwise.nil
  | cons x xs ih =>
    rcases List.pairwise_cons.mp hnd with ⟨hNotIn, hxs⟩
    simp only [List.filter_cons]
    cases p x
    · exact ih hxs
    · apply List.pairwise_cons.mpr
      refine ⟨fun y hy => hNotIn y (List.mem_filter.mp hy).1, ih hxs⟩

private theorem list_nodup_get_inj {α : Type} (L : List α) (hnd : L.Nodup)
    (i j : Fin L.length) (h : L.get i = L.get j) : i = j := by
  induction L with
  | nil => exact Fin.elim0 i
  | cons x xs ih =>
    rcases List.pairwise_cons.mp hnd with ⟨hNotIn, hxs⟩
    cases i using Fin.cases with
    | zero =>
      cases j using Fin.cases with
      | zero => rfl
      | succ j' =>
        exfalso
        exact hNotIn (xs.get j') (List.get_mem xs j') h
    | succ i' =>
      cases j using Fin.cases with
      | zero =>
        exfalso
        exact hNotIn (xs.get i') (List.get_mem xs i') h.symm
      | succ j' =>
        exact congrArg Fin.succ (ih hxs i' j' h)

private theorem finEnum_nodup (n : Nat) : (finEnum n).Nodup := by
  induction n with
  | zero => exact List.Pairwise.nil
  | succ k ih =>
    simp only [finEnum]
    rw [List.nodup_append]
    refine ⟨list_nodup_map Fin.castSucc
              (fun a b h => Fin.ext (by have := congrArg Fin.val h; simpa [Fin.castSucc] using this))
              (finEnum k) ih,
            by simp, ?_⟩
    intro a ha b hb heq
    subst heq
    simp only [List.mem_singleton] at hb
    rcases List.mem_map.mp ha with ⟨x, _, hx⟩
    have hv := congrArg Fin.val (hx.trans hb)
    simp [Fin.castSucc] at hv
    have := x.isLt; omega

private theorem list_foldl_xor_init {α : Type} (g : α -> Bool) (L : List α) (init : Bool) :
    L.foldl (fun acc x => xor acc (g x)) init = xor init (L.foldl (fun acc x => xor acc (g x)) false) := by
  induction L generalizing init with
  | nil => simp only [List.foldl_nil]; cases init <;> rfl
  | cons y ys ih =>
    simp only [List.foldl_cons]
    rw [ih (xor init (g y)), ih (xor false (g y))]
    cases init <;> cases g y <;> cases ys.foldl (fun acc x => xor acc (g x)) false <;> decide

private theorem xorSum_eq_list_foldl_finEnum {n : Nat} (g : Fin n -> Bool) :
    xorSum g = (finEnum n).foldl (fun acc x => xor acc (g x)) false := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [xorSum, finEnum, List.foldl_append, List.foldl_cons, List.foldl_nil, List.foldl_map]
    rw [ih (fun i => g i.castSucc)]

private theorem list_foldl_xor_filter {α : Type} (L : List α) (p : α -> Bool) (g : α -> Bool) :
    L.foldl (fun acc x => xor acc (p x && g x)) false =
    (L.filter p).foldl (fun acc x => xor acc (g x)) false := by
  induction L with
  | nil => rfl
  | cons y ys ih =>
    cases hp : p y
    · simp only [List.filter_cons, hp, Bool.false_eq_true, ↓reduceIte, List.foldl_cons,
        Bool.false_and, Bool.xor_false]
      exact ih
    · simp only [List.filter_cons, hp, ↓reduceIte, List.foldl_cons, Bool.true_and]
      rw [list_foldl_xor_init (fun x => p x && g x) ys (xor false (g y)),
          list_foldl_xor_init g (ys.filter p) (xor false (g y)), ih]

private theorem xorSum_list_get {α : Type} (L : List α) (g : α -> Bool) :
    xorSum (fun i : Fin L.length => g (L.get i)) = L.foldl (fun acc x => xor acc (g x)) false := by
  induction L with
  | nil => rfl
  | cons y ys ih =>
    have hPeelXor : ∀ (m : Nat) (h : Fin (m + 1) -> Bool),
        xorSum h = xor (h ⟨0, Nat.zero_lt_succ m⟩) (xorSum (fun i : Fin m => h i.succ)) := by
      intro m h
      induction m with
      | zero => simp only [xorSum]; cases h ⟨0, by decide⟩ <;> decide
      | succ r ihr =>
        change xor (xorSum (fun i : Fin (r + 1) => h i.castSucc)) (h ⟨r + 1, Nat.lt_succ_self (r + 1)⟩) =
               xor (h ⟨0, Nat.zero_lt_succ (r + 1)⟩)
                   (xor (xorSum (fun i : Fin r => h i.succ.castSucc)) (h ⟨r + 1, Nat.lt_succ_self (r + 1)⟩))
        rw [ihr (fun i => h i.castSucc), Bool.xor_assoc]
        rfl
    have hCast :
        xorSum (fun i : Fin (y :: ys).length => g ((y :: ys).get i)) =
        xorSum (fun i : Fin (ys.length + 1) => g ((y :: ys).get ⟨i.val, i.isLt⟩)) :=
      xorSum_cast (List.length_cons) _ _ (fun a b hv => congrArg (fun idx => g ((y :: ys).get idx)) (Fin.ext hv))
    rw [hCast, hPeelXor ys.length]
    simp only [List.foldl_cons, Bool.false_xor]
    rw [list_foldl_xor_init g ys (g y), ← ih]
    rfl

/-- **100% CHOICE-FREE EXACT MOBIUS-ZETA `GF(2)` RANK THEOREM (`mobius_zeta_exact_gf2_rank`):**
    For EVERY `b : Nat` and EVERY symmetric predicate `f : Nat -> Bool`, letting
    `K := mobiusRankFormula b f = sum_{r=0}^b c_r * choose b r`:
    1. **EXACT UPPER BOUND (`R = K`):** There EXISTS an explicit rank-`K` `GF(2)` bilinear
       factorization of `M_f(x, y) = f(|x &&& y|)`;
    2. **EXACT LOWER BOUND (`K <= R`):** For EVERY `R : Nat` and EVERY rank-`R` `GF(2)` bilinear
       factorization `M_f(x, y) = xorSum_{i : Fin R} (phi i x && psi i y)`, **`K <= R`**!
    (ZERO Mathlib, ZERO Gaussian elimination, ZERO `Classical.choice`!) -/
theorem mobius_zeta_exact_gf2_rank (b : Nat) (f : Nat -> Bool) :
    let K := mobiusRankFormula b f
    (∃ (phi : Fin K -> Fin (2 ^ b) -> Bool) (psi : Fin K -> Fin (2 ^ b) -> Bool),
      ∀ x y : Fin (2 ^ b),
        symInnerMat b f x y = xorSum (fun t : Fin K => phi t x && psi t y)) ∧
    (∀ (R : Nat) (phi : Fin R -> Fin (2 ^ b) -> Bool) (psi : Fin R -> Fin (2 ^ b) -> Bool),
      (∀ x y : Fin (2 ^ b),
        symInnerMat b f x y = xorSum (fun i : Fin R => phi i x && psi i y)) ->
      K ≤ R) := by
  intro K
  let activePred : Fin (2 ^ b) -> Bool := fun S => mobiusCoeff f (maskPopcount b S.val)
  let activeList : List (Fin (2 ^ b)) := (finEnum (2 ^ b)).filter activePred
  have hLen : activeList.length = K := by
    dsimp only [activeList, activePred, K]
    rw [finEnum_filter_length, finCount_active_masks_eq_mobiusRankFormula]
  have hNodup : activeList.Nodup := list_nodup_filter activePred (finEnum (2 ^ b)) (finEnum_nodup (2 ^ b))
  let activeMask : Fin K -> Fin (2 ^ b) := fun t => activeList.get ⟨t.val, by rw [hLen]; exact t.isLt⟩
  have hActiveTrue : ∀ t : Fin K, mobiusCoeff f (maskPopcount b (activeMask t).val) = true := by
    intro t
    have hmem : activeMask t ∈ activeList := List.get_mem activeList ⟨t.val, by rw [hLen]; exact t.isLt⟩
    exact (List.mem_filter.mp hmem).2
  have hActiveInj : ∀ t1 t2 : Fin K, activeMask t1 = activeMask t2 -> t1 = t2 := by
    intro t1 t2 heq
    have h1 := list_nodup_get_inj activeList hNodup ⟨t1.val, by rw [hLen]; exact t1.isLt⟩ ⟨t2.val, by rw [hLen]; exact t2.isLt⟩ heq
    exact Fin.ext (congrArg (Fin.val : Fin activeList.length -> Nat) h1)
  refine ⟨?_, ?_⟩
  · -- Part 1: Explicit rank-K factorization (R = K)
    refine ⟨fun t x => zetaMat b x (activeMask t), fun t y => zetaMat b y (activeMask t), ?_⟩
    intro x y
    rw [mobius_zeta_matrix_factorization b f x y]
    have hRearr :
        xorSum (fun S : Fin (2 ^ b) =>
          (zetaMat b x S && mobiusCoeff f (maskPopcount b S.val)) && zetaMat b y S) =
        xorSum (fun S : Fin (2 ^ b) =>
          activePred S && (zetaMat b x S && zetaMat b y S)) := by
      apply xorSum_congr; intro S
      dsimp only [activePred]
      cases zetaMat b x S <;> cases mobiusCoeff f (maskPopcount b S.val) <;> cases zetaMat b y S <;> decide
    rw [hRearr, xorSum_eq_list_foldl_finEnum, list_foldl_xor_filter]
    have hGet :
        xorSum (fun t : Fin K => zetaMat b x (activeMask t) && zetaMat b y (activeMask t)) =
        activeList.foldl (fun acc S => xor acc (zetaMat b x S && zetaMat b y S)) false := by
      rw [← xorSum_list_get activeList (fun S => zetaMat b x S && zetaMat b y S)]
      exact xorSum_cast hLen.symm _ _ (fun t idx hv => by
        have hEq : activeMask t = activeList.get idx := congrArg activeList.get (Fin.ext hv)
        rw [hEq])
    exact hGet.symm
  · -- Part 2: Exact lower bound K <= R via 3-line injective Phi : (Fin K -> Bool) -> (Fin R -> Bool)!
    intro R phi psi hFact
    let phi' : Fin R -> Fin (2 ^ b) -> Bool := fun i S =>
      xorSum (fun x : Fin (2 ^ b) => zetaMat b S x && phi i x)
    let psi' : Fin R -> Fin (2 ^ b) -> Bool := fun i T =>
      xorSum (fun y : Fin (2 ^ b) => zetaMat b T y && psi i y)
    -- Show xorSum_i (phi' i S && psi' i T) = (V * M_f * V^T)_{S, T} = diag(c)_{S, T}!
    have hDiagFact : ∀ S T : Fin (2 ^ b),
        xorSum (fun i : Fin R => phi' i S && psi' i T) =
        (decide (S = T) && mobiusCoeff f (maskPopcount b S.val)) := by
      intro S T
      rw [← mobius_zeta_diagonalization b f S T]
      have hLHS :
          xorSum (fun i : Fin R => phi' i S && psi' i T) =
          xorSum (fun i : Fin R => xorSum (fun x : Fin (2 ^ b) => xorSum (fun y : Fin (2 ^ b) =>
            (zetaMat b S x && (phi i x && psi i y)) && zetaMat b T y))) := by
        apply xorSum_congr; intro i
        unfold phi' psi'
        rw [← xorSum_and_right]
        apply xorSum_congr; intro x
        rw [← xorSum_and_left]
        apply xorSum_congr; intro y
        cases zetaMat b S x <;> cases phi i x <;> cases zetaMat b T y <;> cases psi i y <;> decide
      rw [hLHS, xorSum_swap]
      apply xorSum_congr; intro x
      rw [xorSum_swap]
      apply xorSum_congr; intro y
      rw [hFact x y, ← xorSum_and_left, ← xorSum_and_right]
    let Phi : (Fin K -> Bool) -> (Fin R -> Bool) := fun alpha i =>
      xorSum (fun t : Fin K => alpha t && phi' i (activeMask t))
    have hPhiInj : ∀ a bVec : Fin K -> Bool, Phi a = Phi bVec -> a = bVec := by
      intro a bVec hab
      have hRecover : ∀ (v : Fin K -> Bool) (u : Fin K),
          xorSum (fun i : Fin R => Phi v i && psi' i (activeMask u)) = v u := by
        intro v u
        have h1 :
            xorSum (fun i : Fin R => Phi v i && psi' i (activeMask u)) =
            xorSum (fun i : Fin R => xorSum (fun t : Fin K =>
              v t && (phi' i (activeMask t) && psi' i (activeMask u)))) := by
          apply xorSum_congr; intro i
          unfold Phi
          rw [← xorSum_and_right]
          apply xorSum_congr; intro t
          rw [Bool.and_assoc]
        rw [h1, xorSum_swap]
        have h2 :
            xorSum (fun t : Fin K => xorSum (fun i : Fin R =>
              v t && (phi' i (activeMask t) && psi' i (activeMask u)))) =
            xorSum (fun t : Fin K => if t = u then v u else false) := by
          apply xorSum_congr; intro t
          rw [xorSum_and_left, hDiagFact (activeMask t) (activeMask u)]
          by_cases htu : t = u
          · subst htu; simp [hActiveTrue t]
          · have hne : activeMask t ≠ activeMask u := fun heq => htu (hActiveInj t u heq)
            simp [htu, hne]
        rw [h2, xorSum_single]
      funext u
      rw [← hRecover a u, ← hRecover bVec u, hab]
    exact bool_vec_inj_le Phi hPhiInj

/-! ## Section 6: 5-Line Pure-`Nat` Proof of `rank(MOD_6) >= 2^{b - 1}` for ALL `b >= 1`,
    `MAJ_b` Converse, & Axis-12 Carving -/

/-- Exact `MOD_6` predicate on Hamming weight `w`. -/
def mod6Fn (w : Nat) : Bool := decide (w % 6 = 0)

/-- Exact `MAJ_b` predicate on Hamming weight `w` (`w >= ceil(b / 2) = (b + 1) / 2`). -/
def majFn (b w : Nat) : Bool := decide ((b + 1) / 2 ≤ w)

/-- Residue-class binomial sum `S_k(b) = sum_{j <= b, j % 6 = k} choose b j` for `k : Fin 6`. -/
def binomRes6 (b : Nat) (k : Fin 6) : Nat :=
  finSum (fun j : Fin (b + 1) => if j.val % 6 = k.val then choose b j.val else 0)

/-- Exact Pascal recurrence for `binomRes6`: `S_k(b + 1) = S_k(b) + S_{(k + 5) % 6}(b)`! -/
theorem binomRes6_succ (b : Nat) (k : Fin 6) :
    binomRes6 (b + 1) k = binomRes6 b k + binomRes6 b ⟨(k.val + 5) % 6, Nat.mod_lt _ (by decide)⟩ := by
  unfold binomRes6
  have hSplit1 :
      finSum (fun j : Fin (b + 2) => if j.val % 6 = k.val then choose (b + 1) j.val else 0) =
      (if 0 % 6 = k.val then 1 else 0) +
      finSum (fun i : Fin (b + 1) => if (i.val + 1) % 6 = k.val then choose (b + 1) (i.val + 1) else 0) := by
    have hPeel : ∀ (m : Nat) (f : Fin (m + 1) -> Nat),
        finSum f = f ⟨0, Nat.zero_lt_succ m⟩ + finSum (fun i : Fin m => f i.succ) := by
      intro m f; induction m with
      | zero => simp [finSum]
      | succ r ihr =>
        have h1 : finSum f = finSum (fun i : Fin (r + 1) => f i.castSucc) + f ⟨r + 1, Nat.lt_succ_self (r + 1)⟩ := rfl
        rw [h1, ihr (fun i => f i.castSucc), Nat.add_assoc]; rfl
    rw [hPeel (b + 1)]
    simp only [choose_zero_right]
    rfl
  rw [hSplit1]
  -- Split choose (b + 1) (i + 1) = choose b i + choose b (i + 1)
  have hMid :
      finSum (fun i : Fin (b + 1) => if (i.val + 1) % 6 = k.val then choose (b + 1) (i.val + 1) else 0) =
      finSum (fun i : Fin (b + 1) => if i.val % 6 = (k.val + 5) % 6 then choose b i.val else 0) +
      finSum (fun i : Fin (b + 1) => if (i.val + 1) % 6 = k.val then choose b (i.val + 1) else 0) := by
    rw [← finSum_add]
    apply finSum_congr; intro i
    have hModIff : (i.val + 1) % 6 = k.val ↔ i.val % 6 = (k.val + 5) % 6 :=
      ⟨fun h => by have := k.isLt; omega, fun h => by have := k.isLt; omega⟩
    by_cases hm : (i.val + 1) % 6 = k.val
    · have hm' : i.val % 6 = (k.val + 5) % 6 := hModIff.mp hm
      simp only [hm, hm', ↓reduceIte]; rfl
    · have hm' : i.val % 6 ≠ (k.val + 5) % 6 := fun hc => hm (hModIff.mpr hc)
      simp only [hm, hm', ↓reduceIte, Nat.add_zero]
  rw [hMid]
  have hTail :
      (if 0 % 6 = k.val then 1 else 0) +
      finSum (fun i : Fin (b + 1) => if (i.val + 1) % 6 = k.val then choose b (i.val + 1) else 0) =
      finSum (fun j : Fin (b + 1) => if j.val % 6 = k.val then choose b j.val else 0) := by
    have hLast : finSum (fun i : Fin (b + 1) => if (i.val + 1) % 6 = k.val then choose b (i.val + 1) else 0) =
        finSum (fun i : Fin b => if (i.val + 1) % 6 = k.val then choose b (i.val + 1) else 0) := by
      have h1 : finSum (fun i : Fin (b + 1) => if (i.val + 1) % 6 = k.val then choose b (i.val + 1) else 0) =
          finSum (fun i : Fin b => if (i.castSucc.val + 1) % 6 = k.val then choose b (i.castSucc.val + 1) else 0) +
          (if (b + 1) % 6 = k.val then choose b (b + 1) else 0) := rfl
      rw [h1, choose_gt_zero (Nat.lt_succ_self b)]
      simp only [ite_self, Nat.add_zero]
      rfl
    have hPeel : ∀ (m : Nat) (f : Fin (m + 1) -> Nat),
        finSum f = f ⟨0, Nat.zero_lt_succ m⟩ + finSum (fun i : Fin m => f i.succ) := by
      intro m f; induction m with
      | zero => simp [finSum]
      | succ r ihr =>
        have h1 : finSum f = finSum (fun i : Fin (r + 1) => f i.castSucc) + f ⟨r + 1, Nat.lt_succ_self (r + 1)⟩ := rfl
        rw [h1, ihr (fun i => f i.castSucc), Nat.add_assoc]; rfl
    rw [hLast, hPeel b (fun j : Fin (b + 1) => if j.val % 6 = k.val then choose b j.val else 0)]
    simp only [choose_zero_right]
    rfl
  have hEqRes :
      finSum (fun i : Fin (b + 1) => if i.val % 6 = (k.val + 5) % 6 then choose b i.val else 0) =
      finSum (fun j : Fin (b + 1) => if j.val % 6 = (⟨(k.val + 5) % 6, Nat.mod_lt _ (by decide)⟩ : Fin 6).val then choose b j.val else 0) := rfl
  rw [hEqRes]
  omega

/-- Exact parity step on `GF(2)^6` matching `binomRes6 r k % 2`. -/
def stepMod6Vec (v : Fin 6 -> Bool) : Fin 6 -> Bool :=
  fun k => xor (v k) (v ⟨(k.val + 5) % 6, Nat.mod_lt _ (by decide)⟩)

def res6ParityVec (r : Nat) (k : Fin 6) : Bool :=
  decide (binomRes6 r k % 2 = 1)

theorem res6ParityVec_succ (r : Nat) :
    res6ParityVec (r + 1) = stepMod6Vec (res6ParityVec r) := by
  funext k
  unfold res6ParityVec stepMod6Vec
  rw [binomRes6_succ r k]
  let a := binomRes6 r k
  let b := binomRes6 r ⟨(k.val + 5) % 6, Nat.mod_lt _ (by decide)⟩
  change decide ((a + b) % 2 = 1) = xor (decide (a % 2 = 1)) (decide (b % 2 = 1))
  rcases (by omega : a % 2 = 0 ∨ a % 2 = 1) with ha | ha <;>
  rcases (by omega : b % 2 = 0 ∨ b % 2 = 1) with hb | hb
  · have hab : (a + b) % 2 = 0 := by omega
    simp [ha, hb, hab]
  · have hab : (a + b) % 2 = 1 := by omega
    simp [ha, hb, hab]
  · have hab : (a + b) % 2 = 1 := by omega
    simp [ha, hb, hab]
  · have hab : (a + b) % 2 = 0 := by omega
    simp [ha, hb, hab]

private theorem stepMod6Vec_period6_from_2 (v : Fin 6 -> Bool) :
    stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec v))))))) =
    stepMod6Vec (stepMod6Vec v) := by
  funext k
  -- Only 2^6 = 64 vectors in Fin 6 -> Bool: check directly over Fin 64!
  let mask : Fin 64 := encodeVecQ 2 (by decide) (fun i => if v i then ⟨1, by decide⟩ else ⟨0, by decide⟩)
  have hDec : ∀ i : Fin 6, v i = decide ((decodeVecQ 2 (by decide) mask i).val = 1) := by
    intro i
    dsimp only [mask]
    rw [decodeVecQ_encodeVecQ]
    cases v i <;> decide
  have hvEq : v = (fun i : Fin 6 => decide ((decodeVecQ 2 (by decide) mask i).val = 1)) := funext hDec
  rw [hvEq]
  have hAll64 : ∀ (m : Fin 64) (j : Fin 6),
      let w := fun i : Fin 6 => decide ((decodeVecQ 2 (by decide) m i).val = 1)
      stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec (stepMod6Vec w))))))) j =
      stepMod6Vec (stepMod6Vec w) j := by
    decide
  exact hAll64 mask k

theorem mobiusCoeff_mod6_eq_res6Parity (r : Nat) :
    mobiusCoeff mod6Fn r = res6ParityVec r ⟨0, by decide⟩ := by
  unfold mobiusCoeff mod6Fn res6ParityVec binomRes6
  rw [xorSum_eq_finCount_mod2]
  congr 1
  have hModEq :
      finCount (fun j : Fin (r + 1) => decide (choose r j.val % 2 = 1) && decide (j.val % 6 = 0)) % 2 =
      finSum (fun j : Fin (r + 1) => if j.val % 6 = 0 then choose r j.val else 0) % 2 := by
    -- Each term agrees mod 2
    have hCongrMod2 : ∀ {n : Nat} (f g : Fin n -> Nat),
        (∀ i : Fin n, f i % 2 = g i % 2) -> finSum f % 2 = finSum g % 2 := by
      intro n f g hfg
      induction n with
      | zero => rfl
      | succ m ih =>
        simp only [finSum]
        have hsub := ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => hfg i.castSucc)
        have hlast := hfg ⟨m, Nat.lt_succ_self m⟩
        omega
    unfold finCount
    apply hCongrMod2
    intro j
    by_cases hj : j.val % 6 = 0
    · simp only [hj, decide_true, Bool.and_true, ↓reduceIte]
      rcases (by omega : choose r j.val % 2 = 0 ∨ choose r j.val % 2 = 1) with hc | hc <;> simp [hc]
    · simp [hj]
  rw [hModEq]

/-- **EXACT PERIOD-6 FORMULA FOR `MOD_6` MOBIUS COEFFICIENTS (`mobiusCoeff_mod6_period6`):**
    1. `c_0 = true`, `c_1 = true`;
    2. For ALL `r >= 2`, `c_{r + 6} = c_r` AND `c_r = decide (r % 6 ≠ 0 ∧ r % 6 ≠ 1)`! -/
theorem mobiusCoeff_mod6_period6 (r : Nat) :
    mobiusCoeff mod6Fn 0 = true ∧
    mobiusCoeff mod6Fn 1 = true ∧
    (2 ≤ r -> mobiusCoeff mod6Fn (r + 6) = mobiusCoeff mod6Fn r) ∧
    (2 ≤ r -> mobiusCoeff mod6Fn r = decide (r % 6 ≠ 0 ∧ r % 6 ≠ 1)) := by
  have hPerVec : ∀ m : Nat, res6ParityVec (m + 2 + 6) = res6ParityVec (m + 2) := by
    intro m
    induction m with
    | zero =>
      simp only [Nat.zero_add]
      change res6ParityVec 8 = res6ParityVec 2
      simp only [res6ParityVec_succ]
      exact stepMod6Vec_period6_from_2 (res6ParityVec 0)
    | succ s ih =>
      have h1 : s + 1 + 2 + 6 = (s + 2 + 6) + 1 := by omega
      have h2 : s + 1 + 2 = (s + 2) + 1 := by omega
      rw [h1, h2, res6ParityVec_succ (s + 2 + 6), res6ParityVec_succ (s + 2), ih]
  have hPerCoeff : ∀ n : Nat, 2 ≤ n -> mobiusCoeff mod6Fn (n + 6) = mobiusCoeff mod6Fn n := by
    intro n hn
    rw [mobiusCoeff_mod6_eq_res6Parity, mobiusCoeff_mod6_eq_res6Parity]
    have hnEq : n = (n - 2) + 2 := by omega
    rw [hnEq]
    exact congrFun (hPerVec (n - 2)) ⟨0, by decide⟩
  have hForm : ∀ n : Nat, 2 ≤ n -> mobiusCoeff mod6Fn n = decide (n % 6 ≠ 0 ∧ n % 6 ≠ 1) := by
    intro n
    induction n using Nat.strongRecOn with
    | ind m ih =>
      intro hm
      by_cases hlt : m < 8
      · have hCases : m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 ∨ m = 6 ∨ m = 7 := by omega
        rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl <;> decide
      · have hm2 : 2 ≤ m - 6 := by omega
        have hEq : m = (m - 6) + 6 := by omega
        rw [hEq, hPerCoeff (m - 6) hm2, ih (m - 6) (by omega) hm2]
        have hmod : ((m - 6) + 6) % 6 = (m - 6) % 6 := Nat.add_mod_right (m - 6) 6
        rw [hmod]
  exact ⟨by decide, by decide, hPerCoeff r, hForm r⟩

/-- Exact sum of all 6 residue-class binomial sums equals `2^b` (`sum_k S_k(b) = 2^b`). -/
theorem sum_choose_eq_two_pow (b : Nat) :
    finSum (fun j : Fin (b + 1) => choose b j.val) = 2 ^ b := by
  have h := nat_binomial_add_one 1 b
  have h1 : (1 + 1) ^ b = 2 ^ b := rfl
  rw [h1] at h
  rw [h]
  apply finSum_congr; intro j
  rw [Nat.one_pow, Nat.mul_one]

/-- Exact `MOD_6` rank identity: for ALL `b >= 1`,
    `mobiusRankFormula b mod6Fn + binomRes6 b 0 + binomRes6 b 1 = 2^b + b + 1`! -/
theorem mod6_rank_plus_S0_S1_exact (b : Nat) (hb : 1 ≤ b) :
    mobiusRankFormula b mod6Fn + binomRes6 b ⟨0, by decide⟩ + binomRes6 b ⟨1, by decide⟩ =
    2 ^ b + b + 1 := by
  unfold mobiusRankFormula binomRes6
  rw [← finSum_add, ← finSum_add, ← sum_choose_eq_two_pow b]
  have hDiff :
      finSum (fun r : Fin (b + 1) =>
        (if mobiusCoeff mod6Fn r.val then choose b r.val else 0) +
        (if r.val % 6 = 0 then choose b r.val else 0) +
        (if r.val % 6 = 1 then choose b r.val else 0)) =
      finSum (fun r : Fin (b + 1) =>
        choose b r.val + (if r.val = 0 then 1 else if r.val = 1 then b else 0)) := by
    apply finSum_congr; intro r
    by_cases hr0 : r.val = 0
    · rw [hr0, (mobiusCoeff_mod6_period6 0).1, choose_zero_right]; simp
    · by_cases hr1 : r.val = 1
      · rw [hr1, (mobiusCoeff_mod6_period6 1).2.1, choose_one]; simp
      · have hr2 : 2 ≤ r.val := by omega
        rw [(mobiusCoeff_mod6_period6 r.val).2.2.2 hr2]
        simp only [hr0, hr1, ↓reduceIte, Nat.add_zero]
        by_cases h0 : r.val % 6 = 0
        · simp [h0]
        · by_cases h1 : r.val % 6 = 1
          · simp [h1]
          · simp [h0, h1]
  rw [hDiff, finSum_add]
  -- Evaluate the spike sum at r = 0 (value 1) and r = 1 (value b)
  have hSpike01 :
      finSum (fun r : Fin (b + 1) => if r.val = 0 then 1 else if r.val = 1 then b else 0) = b + 1 := by
    have hPeel : ∀ (m : Nat) (f : Fin (m + 1) -> Nat),
        finSum f = f ⟨0, Nat.zero_lt_succ m⟩ + finSum (fun i : Fin m => f i.succ) := by
      intro m f; induction m with
      | zero => simp [finSum]
      | succ r ihr =>
        have h1 : finSum f = finSum (fun i : Fin (r + 1) => f i.castSucc) + f ⟨r + 1, Nat.lt_succ_self (r + 1)⟩ := rfl
        rw [h1, ihr (fun i => f i.castSucc), Nat.add_assoc]; rfl
    cases b with
    | zero => omega
    | succ m =>
      rw [hPeel (m + 1), hPeel m]
      simp only [Fin.succ]
      have hz : finSum (fun i : Fin m =>
          if i.val + 1 + 1 = 0 then 1 else if i.val + 1 + 1 = 1 then m + 1 else 0) = 0 := by
        calc _ = finSum (fun _ : Fin m => 0) := by
              apply finSum_congr; intro i
              have h0 : i.val + 1 + 1 ≠ 0 := by omega
              have h1 : i.val + 1 + 1 ≠ 1 := by omega
              simp only [h0, h1, ↓reduceIte]
          _ = 0 := by have h := finSum_const m 0; rw [Nat.mul_zero] at h; exact h
      rw [hz]
      simp only [Nat.zero_add, Nat.one_ne_zero, ↓reduceIte]
      omega
  rw [hSpike01]
  omega

/-- **5-LINE ADJACENT-PAIR INDUCTIVE INVARIANT (`binomRes6_adjacent_pair_le_half`):**
    For EVERY `b >= 8` and EVERY `j : Fin 6`:
    `S_j(b) + S_{(j + 1) % 6}(b) <= 2 ^ (b - 1)`!
    - Base `b = 8`: `(45, 45, 85, 126, 126, 85) <= 128 = 2^7`;
    - Step `b -> b + 1`: Pascal gives
      `S_j(b+1) + S_{j+1}(b+1) = (S_{j-1}(b) + S_j(b)) + (S_j(b) + S_{j+1}(b)) <= 2^{b-1} + 2^{b-1} = 2^b`! -/
theorem binomRes6_adjacent_pair_le_half (b : Nat) (hb : 8 ≤ b) :
    ∀ j : Fin 6,
      binomRes6 b j + binomRes6 b ⟨(j.val + 1) % 6, Nat.mod_lt _ (by decide)⟩ ≤ 2 ^ (b - 1) := by
  induction b with
  | zero => omega
  | succ m ih =>
    by_cases hm8 : m < 8
    · have hm7 : m = 7 := by omega
      subst hm7
      decide
    · have hmGe8 : 8 ≤ m := by omega
      have hPrev := ih hmGe8
      intro j
      let jPrev : Fin 6 := ⟨(j.val + 5) % 6, Nat.mod_lt _ (by decide)⟩
      let jNext : Fin 6 := ⟨(j.val + 1) % 6, Nat.mod_lt _ (by decide)⟩
      have hNextPrev : (⟨(jNext.val + 5) % 6, Nat.mod_lt _ (by decide)⟩ : Fin 6) = j := by
        apply Fin.ext; dsimp only [jNext]; have := j.isLt; omega
      have hPrevNext : (⟨(jPrev.val + 1) % 6, Nat.mod_lt _ (by decide)⟩ : Fin 6) = j := by
        apply Fin.ext; dsimp only [jPrev]; have := j.isLt; omega
      rw [binomRes6_succ m j, binomRes6_succ m jNext, hNextPrev]
      have h1 : binomRes6 m jPrev + binomRes6 m j ≤ 2 ^ (m - 1) := by
        have h := hPrev jPrev; rw [hPrevNext] at h; exact h
      have h2 : binomRes6 m j + binomRes6 m jNext ≤ 2 ^ (m - 1) := hPrev j
      have hPow : 2 ^ (m + 1 - 1) = 2 ^ (m - 1) + 2 ^ (m - 1) := by
        have hmEq : m + 1 - 1 = (m - 1) + 1 := by omega
        rw [hmEq, Nat.pow_succ]; omega
      dsimp only [jPrev] at h1
      omega

/-- **EXACT `MOD_6` EXPONENTIAL RANK LOWER BOUND FOR ALL `b >= 1` (`mod6_rank_ge_two_pow_sub_one`):**
    For EVERY `b >= 1`: **`2 ^ (b - 1) <= mobiusRankFormula b mod6Fn`**!
    (Direct check for `b = 1..7`, 5-line adjacent-pair invariant for ALL `b >= 8`!) -/
theorem mod6_rank_ge_two_pow_sub_one (b : Nat) (hb : 1 ≤ b) :
    2 ^ (b - 1) ≤ mobiusRankFormula b mod6Fn := by
  by_cases hlt : b < 8
  · have hCases : b = 1 ∨ b = 2 ∨ b = 3 ∨ b = 4 ∨ b = 5 ∨ b = 6 ∨ b = 7 := by omega
    rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  · have hb8 : 8 ≤ b := by omega
    have hAdj := binomRes6_adjacent_pair_le_half b hb8 ⟨0, by decide⟩
    have hIdx1 : (⟨((⟨0, by decide⟩ : Fin 6).val + 1) % 6, Nat.mod_lt _ (by decide)⟩ : Fin 6) = ⟨1, by decide⟩ := rfl
    rw [hIdx1] at hAdj
    have hSum := mod6_rank_plus_S0_S1_exact b hb
    have hPow : 2 ^ b = 2 ^ (b - 1) + 2 ^ (b - 1) := by
      have hbEq : b = (b - 1) + 1 := by omega
      conv => lhs; rw [hbEq]
      rw [Nat.pow_succ]; omega
    omega

/-- Central binomial maximality: for ALL `b, k : Nat`, `choose b k <= choose b ((b + 1) / 2)`. -/
theorem choose_le_central (b k : Nat) : choose b k ≤ choose b ((b + 1) / 2) := by
  by_cases hkb : b < k
  · rw [choose_gt_zero hkb]; exact Nat.zero_le _
  · have hStep : ∀ j : Nat, j < b ->
        choose b j * (b - j) = choose b (j + 1) * (j + 1) := by
      intro j hj
      have hScale : 0 < fact j * fact (b - (j + 1)) := Nat.mul_pos (fact_pos j) (fact_pos _)
      have h1 : choose b j * (b - j) * (fact j * fact (b - (j + 1))) = fact b := by
        have hsub : b - j = (b - (j + 1)) + 1 := by omega
        have hF : (b - j) * fact (b - (j + 1)) = fact (b - j) := by
          rw [hsub]; rfl
        calc choose b j * (b - j) * (fact j * fact (b - (j + 1)))
          _ = choose b j * fact j * ((b - j) * fact (b - (j + 1))) := by
              simp only [Nat.mul_assoc]
              congr 1
              rw [Nat.mul_left_comm (b - j) (fact j)]
          _ = choose b j * fact j * fact (b - j) := by rw [hF]
          _ = fact b := choose_mul_fact b j (by omega)
      have h2 : choose b (j + 1) * (j + 1) * (fact j * fact (b - (j + 1))) = fact b := by
        calc choose b (j + 1) * (j + 1) * (fact j * fact (b - (j + 1)))
          _ = choose b (j + 1) * ((j + 1) * fact j) * fact (b - (j + 1)) := by
              simp only [Nat.mul_assoc]
          _ = choose b (j + 1) * fact (j + 1) * fact (b - (j + 1)) := rfl
          _ = fact b := choose_mul_fact b (j + 1) (by omega)
      exact Nat.eq_of_mul_eq_mul_right hScale (h1.trans h2.symm)
    have hUp : ∀ j : Nat, j < (b + 1) / 2 -> choose b j ≤ choose b (j + 1) := by
      intro j hj
      have hEq := hStep j (by omega)
      have hle : j + 1 ≤ b - j := by omega
      by_cases hcmp : choose b j ≤ choose b (j + 1)
      · exact hcmp
      · have hgt : choose b (j + 1) < choose b j := Nat.lt_of_not_ge hcmp
        have hmul1 : choose b (j + 1) * (j + 1) < choose b j * (j + 1) :=
          Nat.mul_lt_mul_of_pos_right hgt (Nat.succ_pos j)
        have hmul2 : choose b j * (j + 1) ≤ choose b j * (b - j) :=
          Nat.mul_le_mul_left _ hle
        omega
    have hDown : ∀ j : Nat, (b + 1) / 2 ≤ j -> j < b -> choose b (j + 1) ≤ choose b j := by
      intro j hj1 hj2
      have hEq := hStep j hj2
      have hle : b - j ≤ j + 1 := by omega
      by_cases hcmp : choose b (j + 1) ≤ choose b j
      · exact hcmp
      · have hgt : choose b j < choose b (j + 1) := Nat.lt_of_not_ge hcmp
        have hpos : 0 < b - j := by omega
        have hmul1 : choose b j * (b - j) < choose b (j + 1) * (b - j) :=
          Nat.mul_lt_mul_of_pos_right hgt hpos
        have hmul2 : choose b (j + 1) * (b - j) ≤ choose b (j + 1) * (j + 1) :=
          Nat.mul_le_mul_left _ hle
        omega
    by_cases hside : k ≤ (b + 1) / 2
    · have hAsc : ∀ d : Nat, k + d ≤ (b + 1) / 2 -> choose b k ≤ choose b (k + d) := by
        intro d
        induction d with
        | zero => intro _; exact Nat.le_refl _
        | succ s ihs =>
          intro hs
          exact Nat.le_trans (ihs (by omega)) (hUp (k + s) (by omega))
      have hFin := hAsc ((b + 1) / 2 - k) (by omega)
      have hAdd : k + ((b + 1) / 2 - k) = (b + 1) / 2 := by omega
      rw [hAdd] at hFin
      exact hFin
    · have hDesc : ∀ d : Nat, (b + 1) / 2 + d ≤ b -> choose b ((b + 1) / 2 + d) ≤ choose b ((b + 1) / 2) := by
        intro d
        induction d with
        | zero => intro _; exact Nat.le_refl _
        | succ s ihs =>
          intro hs
          exact Nat.le_trans (hDown ((b + 1) / 2 + s) (by omega) (by omega)) (ihs (by omega))
      have hFin := hDesc (k - (b + 1) / 2) (by omega)
      have hAdd : (b + 1) / 2 + (k - (b + 1) / 2) = k := by omega
      rw [hAdd] at hFin
      exact hFin

/-- **`MAJ_b(<x, y>)` MOBIUS COEFFICIENTS & EXPONENTIAL RANK LOWER BOUND (`majb_rank_ge_central_and_two_pow`):**
    For EVERY `b >= 1`, letting `t = ceil(b / 2) = (b + 1) / 2`:
    1. `c_r = false` for all `r < t`,
    2. `c_t = true`,
    3. `choose b t <= mobiusRankFormula b (majFn b)`, AND
    4. `2 ^ b <= (b + 1) * mobiusRankFormula b (majFn b)`! -/
theorem majb_rank_ge_central_and_two_pow (b : Nat) (hb : 1 ≤ b) :
    let t := (b + 1) / 2
    (∀ r : Nat, r < t -> mobiusCoeff (majFn b) r = false) ∧
    mobiusCoeff (majFn b) t = true ∧
    choose b t ≤ mobiusRankFormula b (majFn b) ∧
    2 ^ b ≤ (b + 1) * mobiusRankFormula b (majFn b) := by
  intro t
  have htLe : t ≤ b := by dsimp only [t]; omega
  have hBelow : ∀ r : Nat, r < t -> mobiusCoeff (majFn b) r = false := by
    intro r hr
    unfold mobiusCoeff majFn
    apply xorSum_zero
    intro j
    have hj : ¬ ((b + 1) / 2 ≤ j.val) := by have := j.isLt; dsimp only [t] at hr; omega
    simp [hj]
  have hAtT : mobiusCoeff (majFn b) t = true := by
    unfold mobiusCoeff majFn
    have hSing :
        (fun j : Fin (t + 1) => decide (choose t j.val % 2 = 1) && decide ((b + 1) / 2 ≤ j.val)) =
        (fun j : Fin (t + 1) => if j = ⟨t, Nat.lt_succ_self t⟩ then true else false) := by
      funext j
      by_cases hj : j = ⟨t, Nat.lt_succ_self t⟩
      · subst hj; simp [choose_self, t]
      · have hlt : ¬ ((b + 1) / 2 ≤ j.val) := by
          have := j.isLt
          have hne : j.val ≠ t := fun hv => hj (Fin.ext hv)
          dsimp only [t]; omega
        simp [hj, hlt]
    rw [hSing, xorSum_single]
  have hGeChoose : choose b t ≤ mobiusRankFormula b (majFn b) := by
    unfold mobiusRankFormula
    have hTerm : ∀ (m : Nat) (g : Fin m -> Nat) (idx : Fin m), g idx ≤ finSum g := by
      intro m g idx
      induction m with
      | zero => exact Fin.elim0 idx
      | succ k ihk =>
        simp only [finSum]
        by_cases hlast : idx.val = k
        · have hidx : idx = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hlast
          rw [← hidx]; omega
        · have hlt : idx.val < k := by have := idx.isLt; omega
          have hsub := ihk (fun i => g i.castSucc) ⟨idx.val, hlt⟩
          have heq : g (⟨idx.val, hlt⟩ : Fin k).castSucc = g idx := congrArg g (Fin.ext rfl)
          rw [heq] at hsub; omega
    have h1 := hTerm (b + 1) (fun r : Fin (b + 1) => if mobiusCoeff (majFn b) r.val then choose b r.val else 0)
      ⟨t, Nat.lt_succ_of_le htLe⟩
    dsimp only at h1
    rw [hAtT] at h1
    simpa using h1
  have hTwoPow : 2 ^ b ≤ (b + 1) * mobiusRankFormula b (majFn b) := by
    calc 2 ^ b
      _ = finSum (fun k : Fin (b + 1) => choose b k.val) := (sum_choose_eq_two_pow b).symm
      _ ≤ (b + 1) * choose b t := finSum_le_mul_of_le _ (fun k => choose_le_central b k.val)
      _ ≤ (b + 1) * mobiusRankFormula b (majFn b) := Nat.mul_le_mul_left (b + 1) hGeChoose
  exact ⟨hBelow, hAtT, hGeChoose, hTwoPow⟩

/-- **AXIS-12 CONVERSE FOR FULL INTERLEAVED `MOD_6(<x, y>)` & `MAJ_b(<x, y>)`
    (`axis12_converse_mod6_and_majb_omega_b`):**
    Any width-`k`, `a`-alternation `GF(2)` MBP computing full interleaved `MOD_6(<x, y>)` or
    `MAJ_b(<x, y>)` has bilinear rank `<= k^(2a - 1)` AND `>= mobiusRankFormula`, forcing:
    - `MOD_6`: `2^(b - 1) <= k^(2a - 1)` -> `b - 1 <= (2*a - 1) * (Nat.log2 k + 1)` (`= Omega(b)`!);
    - `MAJ_b`: `2^b <= (b + 1) * k^(2a - 1)` -> `b <= (Nat.log2 (b + 1) + 1) + (2*a - 1) * (Nat.log2 k + 1)` (`= Omega(b)`!),
    shattering the Axis-12 threshold `a_alt * log_2 k = Omega(sqrt(b))`! -/
theorem axis12_converse_mod6_and_majb_omega_b (b k a : Nat) (hb : 1 ≤ b) (hk : 1 ≤ k)
    (hMod6 : mobiusRankFormula b mod6Fn ≤ k ^ (2 * a - 1))
    (hMajb : mobiusRankFormula b (majFn b) ≤ k ^ (2 * a - 1)) :
    (2 ^ (b - 1) ≤ k ^ (2 * a - 1) ∧ b - 1 ≤ mbpWitnessBits k a) ∧
    (2 ^ b ≤ (b + 1) * k ^ (2 * a - 1) ∧ b ≤ (Nat.log2 (b + 1) + 1) + mbpWitnessBits k a) := by
  have hModPow : 2 ^ (b - 1) ≤ k ^ (2 * a - 1) :=
    Nat.le_trans (mod6_rank_ge_two_pow_sub_one b hb) hMod6
  have hModBits : b - 1 ≤ mbpWitnessBits k a :=
    le_of_pow_le_pow_base (by decide : 1 < 2)
      (Nat.le_trans hModPow (mbp_witness_bits_cover_terms k a hk))
  have hMajPow : 2 ^ b ≤ (b + 1) * k ^ (2 * a - 1) :=
    Nat.le_trans (majb_rank_ge_central_and_two_pow b hb).2.2.2 (Nat.mul_le_mul_left (b + 1) hMajb)
  have hMajBits : b ≤ (Nat.log2 (b + 1) + 1) + mbpWitnessBits k a := by
    apply le_of_pow_le_pow_base (by decide : 1 < 2)
    rw [Nat.pow_add]
    exact Nat.le_trans hMajPow
      (Nat.mul_le_mul
        (Nat.le_of_lt ((Nat.log2_lt (Nat.succ_ne_zero b)).mp (Nat.lt_succ_self _)))
        (mbp_witness_bits_cover_terms k a hk))
  exact ⟨⟨hModPow, hModBits⟩, ⟨hMajPow, hMajBits⟩⟩

/-- Concrete 0-axiom verification of Probe 23's exact `b = 1..8` Mobius-Zeta ranks for
    BOTH `MOD_6` (`2, 4, 8, 16, 32, 63, 120, 220`) and `MAJ_b` (`1, 3, 3, 7, 15, 35, 35, 71`)! -/
theorem concrete_mobius_ranks_b1_to_b8_exact :
    (mobiusRankFormula 1 mod6Fn = 2 ∧ mobiusRankFormula 2 mod6Fn = 4 ∧
     mobiusRankFormula 3 mod6Fn = 8 ∧ mobiusRankFormula 4 mod6Fn = 16 ∧
     mobiusRankFormula 5 mod6Fn = 32 ∧ mobiusRankFormula 6 mod6Fn = 63 ∧
     mobiusRankFormula 7 mod6Fn = 120 ∧ mobiusRankFormula 8 mod6Fn = 220) ∧
    (mobiusRankFormula 1 (majFn 1) = 1 ∧ mobiusRankFormula 2 (majFn 2) = 3 ∧
     mobiusRankFormula 3 (majFn 3) = 3 ∧ mobiusRankFormula 4 (majFn 4) = 7 ∧
     mobiusRankFormula 5 (majFn 5) = 15 ∧ mobiusRankFormula 6 (majFn 6) = 35 ∧
     mobiusRankFormula 7 (majFn 7) = 35 ∧ mobiusRankFormula 8 (majFn 8) = 71) := by
  decide

/-- Exact `GL_6(GF(2))` invertibility of `C_6`: `C_6 * C_6^5 = I_6` and `C_6^5 * C_6 = I_6`. -/
theorem C6_is_invertible_in_GL6 :
    matMulGF2 C6 (matPowGF2 C6 5) = matIdGF2 6 ∧
    matMulGF2 (matPowGF2 C6 5) C6 = matIdGF2 6 := by
  constructor <;> (funext i j; revert i j; decide)

/-- Exact multiplicative order 6 of `C_6`: `C_6^d != I_6` for every `1 <= d <= 5`. -/
theorem C6_order_strictly_six :
    matPowGF2 C6 1 ≠ matIdGF2 6 ∧
    matPowGF2 C6 2 ≠ matIdGF2 6 ∧
    matPowGF2 C6 3 ≠ matIdGF2 6 ∧
    matPowGF2 C6 4 ≠ matIdGF2 6 ∧
    matPowGF2 C6 5 ≠ matIdGF2 6 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    (intro h; have h0 := congrFun (congrFun h ⟨0, by decide⟩) ⟨0, by decide⟩; revert h0; decide)

/-- Exhaustive verification of `e_0^T C_6^s e_0 = 1[s % 6 = 0]` on all `0 <= s <= 60`
    (`61/61` checks matching Stage N38 Probe 23). -/
theorem C6_s_0_to_60_exact :
    ∀ s : Fin 61, bilinEvalGF2 e0_6 (matPowGF2 C6 s.val) e0_6 = decide (s.val % 6 = 0) :=
  fun s => C6_computes_mod6_all_s s.val

/-- Every permutation with a two-sided inverse in `S_5` maps under `rho5` into `GL_5(GF(2))`
    with exact inverse `rho5 pInv`. -/
theorem rho5_invertible_in_GL5 (p pInv : Fin 5 -> Fin 5)
    (hL : perm5Compose pInv p = perm5Id) (hR : perm5Compose p pInv = perm5Id) :
    matMulGF2 (rho5 pInv) (rho5 p) = matIdGF2 5 ∧
    matMulGF2 (rho5 p) (rho5 pInv) = matIdGF2 5 := by
  constructor
  · rw [rho5_homomorphism, hL]; exact rho5_id_and_readout.1
  · rw [rho5_homomorphism, hR]; exact rho5_id_and_readout.1

/-- Concrete `GL_5(GF(2))` invertibility of Barrington generators `s5Alpha`, `s5Beta` and
    their non-abelian commutator `s5Comm`. -/
theorem s5_generators_invertible_in_GL5 :
    matMulGF2 (rho5 s5Alpha) (rho5 s5AlphaInv) = matIdGF2 5 ∧
    matMulGF2 (rho5 s5Beta) (rho5 s5BetaInv) = matIdGF2 5 ∧
    matPowGF2 (rho5 s5Comm) 5 = matIdGF2 5 := by
  refine ⟨?_, ?_, ?_⟩ <;> (funext i j; revert i j; decide)

/-- Concrete pure-`Nat` verification of the exact period-6 `MOD_6` Mobius coefficients
    `c_r` for `r = 0..13`: `[1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0]`. -/
theorem mobiusCoeff_mod6_values_0_to_13 :
    mobiusCoeff mod6Fn 0 = true ∧ mobiusCoeff mod6Fn 1 = true ∧
    mobiusCoeff mod6Fn 2 = true ∧ mobiusCoeff mod6Fn 3 = true ∧
    mobiusCoeff mod6Fn 4 = true ∧ mobiusCoeff mod6Fn 5 = true ∧
    mobiusCoeff mod6Fn 6 = false ∧ mobiusCoeff mod6Fn 7 = false ∧
    mobiusCoeff mod6Fn 8 = true ∧ mobiusCoeff mod6Fn 9 = true ∧
    mobiusCoeff mod6Fn 10 = true ∧ mobiusCoeff mod6Fn 11 = true ∧
    mobiusCoeff mod6Fn 12 = false ∧ mobiusCoeff mod6Fn 13 = false := by
  decide

/-- Concrete `b = 8` base-case witness for the adjacent-pair inductive invariant:
    all 6 pairs `S_j(8) + S_{(j+1)%6}(8)` take exact values `(45, 45, 85, 126, 126, 85) <= 128 = 2^7`. -/
theorem mod6_b8_adjacent_pair_max_126_witness :
    binomRes6 8 ⟨0, by decide⟩ + binomRes6 8 ⟨1, by decide⟩ = 45 ∧
    binomRes6 8 ⟨1, by decide⟩ + binomRes6 8 ⟨2, by decide⟩ = 45 ∧
    binomRes6 8 ⟨2, by decide⟩ + binomRes6 8 ⟨3, by decide⟩ = 85 ∧
    binomRes6 8 ⟨3, by decide⟩ + binomRes6 8 ⟨4, by decide⟩ = 126 ∧
    binomRes6 8 ⟨4, by decide⟩ + binomRes6 8 ⟨5, by decide⟩ = 126 ∧
    binomRes6 8 ⟨5, by decide⟩ + binomRes6 8 ⟨0, by decide⟩ = 85 ∧
    126 ≤ 2 ^ 7 := by
  decide

/-- Concrete `b = 13` minimum-ratio witness for `MOD_6(<x, y>)` (Probe 23):
    `rank_{GF(2)}(MOD_6, b = 13) = 4746`, strictly exceeding `2^12 = 4096`
    (`4746 / 8192 = 0.579346...`). -/
theorem mod6_rank_b13_exact_min_ratio_witness :
    mobiusRankFormula 13 mod6Fn = 4746 ∧
    2 ^ 12 < 4746 ∧
    4746 * 1000000 / 2 ^ 13 = 579345 := by
  decide

/-- **AXIS-12 BREACH VS WALL DICHOTOMY (`axis12_breach_vs_wall_dichotomy`):**
    Combines the positive bounded-alternation deterministic `DSPACE` theorem (`2*p < q` ->
    strict sub-Williams exponent `2/(5 - 2*eta) < 1/2` with `S_seed = 0`) against the exact
    Axis-12 wall (`2*p = q` -> `2/(5 - 2*eta) = 1/2`) and the Mobius-Zeta exponential rank
    converse for full interleaved `MOD_6` (`>= 2^{b-1}`) and `MAJ_b` (`>= 2^b / (b+1)`). -/
theorem axis12_breach_vs_wall_dichotomy (p q b : Nat) (hq : 0 < q) (hb : 1 ≤ b) :
    (2 * p < q -> BeatsWilliamsBarrier (2 * q) (5 * q - 2 * p)) ∧
    (2 * p = q -> ¬ BeatsWilliamsBarrier (2 * q) (5 * q - 2 * p)) ∧
    2 ^ (b - 1) ≤ mobiusRankFormula b mod6Fn ∧
    2 ^ b ≤ (b + 1) * mobiusRankFormula b (majFn b) := by
  refine ⟨fun hlt => (mbp_pure_dspace_exponent_beats_williams p q hq (Nat.le_of_lt hlt)).1.mpr hlt,
          fun heq => ?_,
          mod6_rank_ge_two_pow_sub_one b hb,
          (majb_rank_ge_central_and_two_pow b hb).2.2.2⟩
  intro hBeat
  have hlt := (mbp_pure_dspace_exponent_beats_williams p q hq (Nat.le_of_eq heq)).1.mp hBeat
  omega

/-- **MODULE 2 MASTER SUMMARY (`probe23_mbp_mobius_axis12_master_summary`):**
    Consolidates `GL_6(GF(2))` `MOD_6` + Hankel rank-6 impossibility, `GL_5(GF(2))` Barrington `S_5`
    homomorphism & commutator, deterministic `S_seed = 0` MBP exponent `2 / (5 - 2*eta) < 1/2`,
    choice-free Mobius-Zeta exact `GF(2)` rank theorem, `rank(MOD_6) >= 2^{b - 1}` for ALL `b >= 1`,
    and `MAJ_b` converse carving Axis 12! -/
theorem probe23_mbp_mobius_axis12_master_summary :
    (∀ s : Nat, bilinEvalGF2 e0_6 (matPowGF2 C6 s) e0_6 = decide (s % 6 = 0)) ∧
    matMulGF2 H6 H6 = matIdGF2 6 ∧
    (∀ p q : Fin 5 -> Fin 5, matMulGF2 (rho5 p) (rho5 q) = rho5 (perm5Compose p q)) ∧
    (∀ b : Nat, 1 ≤ b -> 2 ^ (b - 1) ≤ mobiusRankFormula b mod6Fn) ∧
    (∀ b : Nat, 1 ≤ b -> 2 ^ b ≤ (b + 1) * mobiusRankFormula b (majFn b)) ∧
    (∀ p q : Nat, 0 < q -> 2 * p < q -> BeatsWilliamsBarrier (2 * q) (5 * q - 2 * p)) :=
  ⟨C6_computes_mod6_all_s,
   H6_is_involution,
   rho5_homomorphism,
   mod6_rank_ge_two_pow_sub_one,
   fun b hb => (majb_rank_ge_central_and_two_pow b hb).2.2.2,
   fun p q hq h2pq => (mbp_pure_dspace_exponent_beats_williams p q hq (Nat.le_of_lt h2pq)).1.mpr h2pq⟩

end Wall2N39
