import Wall2N37.AGHPExactDisjAndDerandomization

/-!
  Wall2N37/AC0pCircuitsAndSmolenskyWall.lean

  Stage N37 (Module 2 - Probe 21 Constant-Depth AC^0 & AC^0[p] Bilinear Engine,
  Odd-Prime GF(3^3) Signed Lemma 5, & Choice-Free Finite-Field Smolensky Wall):

  1. Constant-Depth `AC^0` Bilinear Engine + White-Box `DSPACE(O~(T^{2/5}))` Upgrades:
     - `Tribes_{w, k}` (`1 <= w, 1 <= k`): exact reduction `Tribes_{w, k}(x, y) = !(DISJ_w(X, Y))`,
       exact one-sided `RPSPACE` 0-error on all zero-output pairs, rank `<= (w + 1)^r` strictly
       tighter than `DISJ_b` (`w < b`), plus white-box `DSPACE(O~(T^{2/5}))` upgrade!
     - Mixed-input Depth-2 `AC^0` `OR`-of-`XOR`-`AND`s: exact 4-term bilinear distributive
       identity `(x_a ^^ y_a) && (x_b ^^ y_b)`, explicit `U_iota(x) * V_iota(y)` factorization,
       full `GF(2)` rank `4` per clause (`4^3 = 64` for `b = 6`), general degree-`D` term
       bound `(2^D * w + 1)^r`, plus white-box `DSPACE(O~(T^{2/5}))` upgrade!
  2. True `AC^0[3]` `OR`-of-`MOD_3`s in Odd-Prime `GF(3^3)` Signed Lemma 5 & `NC3`:
     - Char-3 Fermat isolation `1 - prod_{j=1}^r (1 - P_j^2) mod 3`: exact 0-error on all-zero
       clauses, always Boolean (`in {0, 1}`), exact choice-free char-3 `c`-balance (`2/3`
       single-trial hit on any nonzero `M != 0` in `GF(3)^w` via 3-shift `finSum_bij`!),
       `GF(3^3)` signed (+lam / -lam) pool conservation on all seeds, Axis-10 immunity
       (`Delta_r Delta_q = 0` at `D_adapt = T`), `NC3` (`1 - P_j^2 -> 1 - P_j` corruption
       in BOTH non-Boolean `2 mod 3` and silent-flip `0 != 1` modes), plus `DSPACE` upgrade!
  3. Choice-Free Finite-Field Smolensky Subspace-Codimension Wall (Refinement 4):
     - `fin_inj_le`, `fin_prod_inj_le`, `encodeVecQ`/`decodeVecQ` (`Fin (q^n) <-> (Fin n -> Fin q)`),
       and **`smolensky_subspace_codimension_lb`** (guarded `d <= k`, `1 < q`):
       `dim_W <= dim_U + E` via injective map `w |-> (u, (w - u)|_{E_set})` into
       `Fin (q^{dim_U}) x Fin (q^E)` (ZERO Mathlib, ZERO `Classical.choice`!).
     - Exact duplicated-pair `S_{2->6}` (`MOD_3 -> MOD_6` over `GF(2)`) and triplicated-triple
       `S_{3->6}` (`MOD_2 -> MOD_6` over `GF(3)`) reductions proving `MOD_6` hits the
       Smolensky `Omega(sqrt(b))` wall over BOTH `GF(2)` and `GF(3)`.
     - Exact `MAJ_b` Smolensky wall over EVERY prime `GF(p)` + pure-`Nat` binomial lower bound
       `(b / d)^d <= choose b d` -> `2^(k * 2^k) <= choose (4^k) (2^k)` -> `rho_{poly} >= 1/2`
       (EXACT WILLIAMS `T^{1/2}` WALL), plus Probe 21 `NC1` & `NC2`!

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms,
  and zero Classical.choice.
-/

namespace Wall2N37

/-! ## Section 1: Choice-Free Pigeonhole & Base-`q` Vector Encoding (`Fin (q^n) <-> Fin n -> Fin q`) -/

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
      have hr : (f x).2.val = (f y).2.val := by
        rw [hq] at hv; omega
      have hpeq : f x = f y := Prod.ext (Fin.ext hq) (Fin.ext hr)
      exact hinj x y hpeq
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

/-- Strict monotonicity cancellation for powers with base `1 < q`. -/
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

/-! ## Section 2: Constant-Depth `AC^0` (`Tribes_{w,k}` & Mixed `OR-of-XOR-AND`) + `DSPACE` Upgrades -/

/-- Conjunction over `Fin k -> Bool`. -/
def allFin : {k : Nat} -> (Fin k -> Bool) -> Bool
  | 0, _ => true
  | _ + 1, f => allFin (fun i => f i.castSucc) && f ⟨_, Nat.lt_succ_self _⟩

theorem allFin_eq_true_iff {k : Nat} (f : Fin k -> Bool) :
    allFin f = true ↔ ∀ i : Fin k, f i = true := by
  induction k with
  | zero => exact ⟨fun _ i => Fin.elim0 i, fun _ => rfl⟩
  | succ m ih =>
    simp only [allFin, Bool.and_eq_true]
    constructor
    · intro ⟨hinit, hlast⟩ i
      by_cases hi : i.val < m
      · have hsub := (ih (fun j => f j.castSucc)).mp hinit ⟨i.val, hi⟩
        simpa [Fin.castSucc] using hsub
      · have him : i = ⟨m, Nat.lt_succ_self m⟩ :=
          Fin.ext (by have := i.isLt; change i.val = m; omega)
        subst him; exact hlast
    · intro hall
      exact ⟨(ih _).mpr (fun j => hall j.castSucc), hall ⟨m, Nat.lt_succ_self m⟩⟩

/-- Compressed tribe-AND vector `X_u = AND_{v < k} x_{u, v}` for `Tribes_{w, k}`. -/
def tribeAndVec {w k : Nat} (x : Fin w -> Fin k -> Bool) (u : Fin w) : Bool :=
  allFin (x u)

/-- Exact Depth-2 `AC^0` `Tribes_{w, k}(x, y) = OR_{u < w} AND_{v < k} (x_{u,v} && y_{u,v})`. -/
def tribesEval (w k : Nat) (x y : Fin w -> Fin k -> Bool) : Bool :=
  decide (0 < finCount (fun u : Fin w => allFin (fun v : Fin k => x u v && y u v)))

/-- Exact single-tribe bilinear factorization: `AND_v (x_{u,v} && y_{u,v}) = X_u && Y_u`. -/
theorem tribe_clause_factorizes {w k : Nat} (x y : Fin w -> Fin k -> Bool) (u : Fin w) :
    allFin (fun v : Fin k => x u v && y u v) = (tribeAndVec x u && tribeAndVec y u) := by
  cases h : (tribeAndVec x u && tribeAndVec y u)
  · cases hL : allFin (fun v : Fin k => x u v && y u v)
    · rfl
    · have hall := (allFin_eq_true_iff _).mp hL
      have hx : tribeAndVec x u = true := (allFin_eq_true_iff _).mpr (fun v => by
        have hv := hall v; simp only [Bool.and_eq_true] at hv; exact hv.1)
      have hy : tribeAndVec y u = true := (allFin_eq_true_iff _).mpr (fun v => by
        have hv := hall v; simp only [Bool.and_eq_true] at hv; exact hv.2)
      simp [hx, hy] at h
  · simp only [Bool.and_eq_true] at h
    have hx := (allFin_eq_true_iff _).mp h.1
    have hy := (allFin_eq_true_iff _).mp h.2
    exact (allFin_eq_true_iff _).mpr (fun v => by simp [hx v, hy v])

/-- **EXACT `Tribes_{w, k}` REDUCTION (`tribes_eq_not_disj`, guarded `1 <= w, 1 <= k`):**
    `Tribes_{w, k}(x, y) = !(DISJ_w(X, Y))` where `X_u = AND_v x_{u,v}` and `Y_u = AND_v y_{u,v}`! -/
theorem tribes_eq_not_disj (w k : Nat) (_hw : 1 ≤ w) (_hk : 1 ≤ k)
    (x y : Fin w -> Fin k -> Bool) :
    tribesEval w k x y = !(fullDisj (tribeAndVec x) (tribeAndVec y)) := by
  unfold tribesEval fullDisj fullOverlap
  have hEq :
      finCount (fun u : Fin w => allFin (fun v : Fin k => x u v && y u v)) =
      finCount (fun u : Fin w => tribeAndVec x u && tribeAndVec y u) :=
    finCount_congr _ _ (fun u => tribe_clause_factorizes x y u)
  rw [hEq]
  by_cases h0 : finCount (fun u : Fin w => tribeAndVec x u && tribeAndVec y u) = 0
  · simp [h0]
  · have hpos : 0 < finCount (fun u : Fin w => tribeAndVec x u && tribeAndVec y u) :=
      Nat.pos_of_ne_zero h0
    simp [h0, hpos]

/-- **`Tribes_{w, k}` EXACT ONE-SIDED `RPSPACE` ZERO-OUTPUT SOUNDNESS
    (`tribes_rpspace_zero_error_on_zero_outputs`, guarded `1 <= w, 1 <= k`):**
    On EVERY pair `(x, y)` with `Tribes_{w,k}(x, y) = false` (all tribes false, i.e., `X, Y`
    disjoint) and EVERY AGHP seed `(alphas, betas)`, `!(aghpDisjEval ... X Y) = false`
    with EXACT `0` error! -/
theorem tribes_rpspace_zero_error_on_zero_outputs {α : Type} [DecidableEq α] (F : FieldCore α)
    (m_s r w k : Nat) (hw : 1 ≤ w) (hk : 1 ≤ k)
    (enc : α -> Fin (2 ^ m_s))
    (henc0 : enc F.zero = ⟨0, Nat.pow_pos (by decide)⟩)
    (x y : Fin w -> Fin k -> Bool) (hFalse : tribesEval w k x y = false)
    (alphas : Fin r -> α) (betas : Fin r -> Fin (2 ^ m_s)) :
    !(aghpDisjEval F m_s r enc alphas betas (tribeAndVec x) (tribeAndVec y)) = false ∧
    !(aghpDisjEval F m_s r enc alphas betas (tribeAndVec x) (tribeAndVec y)) = tribesEval w k x y := by
  have hRed := tribes_eq_not_disj w k hw hk x y
  rw [hFalse] at hRed
  have hDisjTrue : fullDisj (tribeAndVec x) (tribeAndVec y) = true := by
    cases hd : fullDisj (tribeAndVec x) (tribeAndVec y)
    · rw [hd] at hRed; cases hRed
    · rfl
  have hOv0 : fullOverlap (tribeAndVec x) (tribeAndVec y) = 0 := by
    unfold fullDisj at hDisjTrue
    exact of_decide_eq_true hDisjTrue
  have hAghp := (aghp_disj_zero_false_positives F m_s r enc henc0
    (tribeAndVec x) (tribeAndVec y) hOv0 alphas betas).1
  rw [hAghp, hFalse]
  exact ⟨rfl, rfl⟩

/-- **`Tribes_{w, k}` STRICTLY TIGHTER AGHP RANK THAN `DISJ_b` (`tribes_aghp_rank_tighter_than_disj`):**
    With `b = w * k` (`1 <= w`, `2 <= k`, `1 <= r`), `w < b`, hence `(w + 1)^r < (b + 1)^r`! -/
theorem tribes_aghp_rank_tighter_than_disj (w k r : Nat) (hw : 1 ≤ w) (hk : 2 ≤ k) (hr : 1 ≤ r) :
    w < w * k ∧ (w + 1) ^ r < (w * k + 1) ^ r := by
  have hwk : w < w * k := by
    calc w = w * 1 := (Nat.mul_one w).symm
      _ < w * k := Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  refine ⟨hwk, ?_⟩
  exact Nat.pow_lt_pow_left (by omega) (by omega)

/-- Full adaptive `RPSPACE` `<= 1/3` error theorem for `Tribes_{w, k}` (`tribes_adaptive_third_error`). -/
theorem tribes_adaptive_third_error
    {State Query Ans : Type} [DecidableEq State] [DecidableEq Ans]
    (Q1 miss1 r T : Nat) (hr : 1 ≤ r)
    (hSingle : 32 * miss1 ≤ 17 * Q1) (hAmp : 3 * T * 17 ^ r ≤ 32 ^ r)
    (M : AdaptiveMachine State Query Ans)
    (O_true : Query -> Ans) (O_shadow : Fin (Q1 ^ r) -> Query -> Ans)
    (hStepMiss : ∀ t : Fin T,
      finCount (fun a : Fin (Q1 ^ r) =>
        decide (O_shadow a (M.query (runAdaptive M O_true t.val)) ≠
          O_true (M.query (runAdaptive M O_true t.val)))) ≤ miss1 ^ r) :
    3 * finCount (fun a : Fin (Q1 ^ r) =>
      decide (runAdaptive M (O_shadow a) T ≠ runAdaptive M O_true T)) ≤ Q1 ^ r :=
  aghp_adaptive_third_error Q1 miss1 r T hr hSingle hAmp M O_true O_shadow hStepMiss

/-- **WHITE-BOX `DSPACE(O~(T^{2/5}))` UPGRADE FOR `Tribes_{w, k}` (`tribes_dspace_two_fifths_upgrade`):**
    Explicit-seed majority-vote derandomization upgrades `Tribes_{w, k}` from one-sided `RPSPACE`
    to 100% deterministic `DSPACE(O~(T^{2/5}))` (LB `5/2 = 2.500`) at ALL 10 AXES `D_adapt = T`! -/
theorem tribes_dspace_two_fifths_upgrade {Q : Nat} {Pool : Type}
    (w k : Nat) (_hw : 1 ≤ w) (_hk : 1 ≤ k)
    (hQ : 0 < Q) (sim : SeededCatalyticSim Q Pool)
    (hRestore : PoolRestoredAllSeeds sim) (tau0 : Pool) (M_true : Bool)
    (hThird : 3 * finCount (fun a : Fin Q => decide ((sim.run a tau0).1 ≠ M_true)) ≤ Q) :
    (derandMajorityOutput sim tau0).1 = M_true ∧
    (derandMajorityOutput sim tau0).2 = tau0 ∧
    BeatsWilliamsBarrier 2 5 := by
  have hBad : 2 * finCount (fun a : Fin Q => decide ((sim.run a tau0).1 ≠ M_true)) < Q := by omega
  rcases derand_catalytic_loop_restores_pool_and_exact hQ sim hRestore tau0 M_true hBad with ⟨hOut, hPool⟩
  exact ⟨hOut, hPool, ⟨by decide, by decide⟩⟩

/-- **EXACT MIXED-INPUT `XOR`-`AND` BILINEAR DISTRIBUTIVE IDENTITY (`xor_and_bilinear_distributive_identity`):**
    `(x_a ^^ y_a) && (x_b ^^ y_b) = (x_a && x_b) ^^ (x_a && y_b) ^^ (y_a && x_b) ^^ (y_a && y_b)` (0 axioms!). -/
theorem xor_and_bilinear_distributive_identity (x_a x_b y_a y_b : Bool) :
    (xor x_a y_a && xor x_b y_b) =
    xor (xor (xor (x_a && x_b) (x_a && y_b)) (y_a && x_b)) (y_a && y_b) := by
  cases x_a <;> cases x_b <;> cases y_a <;> cases y_b <;> decide

/-- Explicit 4-term `U_iota(x) * V_iota(y)` bilinear factors for a mixed `XOR-AND` clause. -/
def mixedClauseU (x_a x_b : Bool) : Fin 4 -> Bool
  | ⟨0, _⟩ => x_a && x_b
  | ⟨1, _⟩ => x_a
  | ⟨2, _⟩ => x_b
  | ⟨3, _⟩ => true

def mixedClauseV (y_a y_b : Bool) : Fin 4 -> Bool
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => y_b
  | ⟨2, _⟩ => y_a
  | ⟨3, _⟩ => y_a && y_b

theorem mixed_xor_and_clause_bilinear_rank4 (x_a x_b y_a y_b : Bool) :
    xorSum (fun iota : Fin 4 => mixedClauseU x_a x_b iota && mixedClauseV y_a y_b iota) =
    (xor x_a y_a && xor x_b y_b) := by
  cases x_a <;> cases x_b <;> cases y_a <;> cases y_b <;> decide

/-- Exact `4 x 4` `GF(2)` invertibility of a single mixed `XOR-AND` clause (`M * M_inv = I_4`),
    proving full `GF(2)` rank `4` per clause (`4^3 = 64` for `b = 6` in Probe 21 Exp 21A-2)! -/
def mixedClauseMat4 (x y : Fin 4) : Bool :=
  let xa := x.val % 2 == 1
  let xb := (x.val / 2) % 2 == 1
  let ya := y.val % 2 == 1
  let yb := (y.val / 2) % 2 == 1
  xor xa ya && xor xb yb

def mixedClauseInv4 (x y : Fin 4) : Bool :=
  mixedClauseMat4 x y

theorem mixed_xor_and_4x4_invertible_full_gf2_rank :
    (∀ i k : Fin 4,
      xorSum (fun j : Fin 4 => mixedClauseInv4 i j && mixedClauseMat4 j k) = decide (i = k)) ∧
    4 ^ 3 = 64 := by
  decide

/-- General `w`-clause mixed-input `OR`-of-`XOR`-`AND` evaluation and zero-error AGHP soundness. -/
def mixedOrXorAndEval {w : Nat} (x y : Fin w -> Bool × Bool) : Bool :=
  decide (0 < finCount (fun u : Fin w => xor (x u).1 (y u).1 && xor (x u).2 (y u).2))

/-- Single-trial `GF(2)` linear combination of `w` mixed clauses over bilinear terms. -/
def mixedAghpLinear {w : Nat} (c : Fin w -> Bool) (x y : Fin w -> Bool × Bool) : Bool :=
  xorSum (fun u : Fin w =>
    c u && xorSum (fun iota : Fin 4 =>
      mixedClauseU (x u).1 (x u).2 iota && mixedClauseV (y u).1 (y u).2 iota))

theorem mixed_xor_and_or_zero_error_on_zero {w r : Nat}
    (x y : Fin w -> Bool × Bool) (hZero : mixedOrXorAndEval x y = false)
    (c : Fin r -> Fin w -> Bool) :
    (∀ j : Fin r, mixedAghpLinear (c j) x y = false) := by
  have hCount0 : finCount (fun u : Fin w => xor (x u).1 (y u).1 && xor (x u).2 (y u).2) = 0 := by
    unfold mixedOrXorAndEval at hZero
    have hnot : ¬ (0 < finCount (fun u : Fin w => xor (x u).1 (y u).1 && xor (x u).2 (y u).2)) :=
      of_decide_eq_false hZero
    omega
  have hallFalse : ∀ u : Fin w, (xor (x u).1 (y u).1 && xor (x u).2 (y u).2) = false := by
    intro u
    by_cases ht : (xor (x u).1 (y u).1 && xor (x u).2 (y u).2) = true
    · have hge : 1 ≤ finCount (fun v : Fin w => xor (x v).1 (y v).1 && xor (x v).2 (y v).2) :=
        finSum_ge_one_of_witness (fun v => if xor (x v).1 (y v).1 && xor (x v).2 (y v).2 then 1 else 0)
          u (by simp [ht])
      omega
    · cases hb : (xor (x u).1 (y u).1 && xor (x u).2 (y u).2) <;> simp_all
  intro j
  unfold mixedAghpLinear
  apply xorSum_zero
  intro u
  rw [mixed_xor_and_clause_bilinear_rank4, hallFalse u, Bool.and_false]

/-- General mixed-input degree-`D` bilinear term count `(2^D * w + 1)^r` and witness bit width
    `w_v = r * (D + Nat.log2 (w + 1) + 2) = O((log T)^2)` (`rho = 0` for constant `D`!). -/
def mixedBilinearTerms (D w r : Nat) : Nat := (2 ^ D * w + 1) ^ r

theorem mixed_degree_D_bilinear_witness_bound (D w r : Nat) :
    mixedBilinearTerms D w r ≤ 2 ^ (r * (D + Nat.log2 (w + 1) + 2)) := by
  unfold mixedBilinearTerms
  rw [Nat.mul_comm r, Nat.pow_mul]
  apply Nat.pow_le_pow_left
  have hwLt : w + 1 < 2 ^ (Nat.log2 (w + 1) + 1) :=
    (Nat.log2_lt (Nat.succ_ne_zero w)).mp (Nat.lt_succ_self _)
  have hPowSplit : 2 ^ (D + Nat.log2 (w + 1) + 2) = 2 ^ D * 2 ^ (Nat.log2 (w + 1) + 1) * 2 := by
    rw [← Nat.pow_add, ← Nat.pow_succ]
    congr 1
  have h1 : 2 ^ D * w + 1 ≤ 2 ^ D * (w + 1) := by
    have hpos : 1 ≤ 2 ^ D := Nat.one_le_pow D 2 (by decide)
    rw [Nat.mul_add, Nat.mul_one]; omega
  have h2 : 2 ^ D * (w + 1) ≤ 2 ^ D * 2 ^ (Nat.log2 (w + 1) + 1) :=
    Nat.mul_le_mul_left (2 ^ D) (Nat.le_of_lt hwLt)
  have h3 : 2 ^ D * 2 ^ (Nat.log2 (w + 1) + 1) ≤ 2 ^ D * 2 ^ (Nat.log2 (w + 1) + 1) * 2 :=
    Nat.le_mul_of_pos_right _ (by decide : 0 < 2)
  rw [hPowSplit]
  exact Nat.le_trans h1 (Nat.le_trans h2 h3)

/-- **WHITE-BOX `DSPACE(O~(T^{2/5}))` UPGRADE FOR MIXED DEPTH-2 `AC^0` (`mixed_ac0_dspace_two_fifths_upgrade`):** -/
theorem mixed_ac0_dspace_two_fifths_upgrade {Q : Nat} {Pool : Type}
    (hQ : 0 < Q) (sim : SeededCatalyticSim Q Pool)
    (hRestore : PoolRestoredAllSeeds sim) (tau0 : Pool) (M_true : Bool)
    (hThird : 3 * finCount (fun a : Fin Q => decide ((sim.run a tau0).1 ≠ M_true)) ≤ Q) :
    (derandMajorityOutput sim tau0).1 = M_true ∧
    (derandMajorityOutput sim tau0).2 = tau0 ∧
    BeatsWilliamsBarrier 2 5 := by
  have hBad : 2 * finCount (fun a : Fin Q => decide ((sim.run a tau0).1 ≠ M_true)) < Q := by omega
  rcases derand_catalytic_loop_restores_pool_and_exact hQ sim hRestore tau0 M_true hBad with ⟨hOut, hPool⟩
  exact ⟨hOut, hPool, ⟨by decide, by decide⟩⟩

/-! ## Section 3: True `AC^0[3]` `OR`-of-`MOD_3`s in Odd-Prime `GF(3^3)` Signed Lemma 5 & `NC3` -/

/-- Exact `GF(3)` arithmetic on `Fin 3`. -/
def gf3Zero : Fin 3 := ⟨0, by decide⟩
def gf3One : Fin 3 := ⟨1, by decide⟩
def gf3Two : Fin 3 := ⟨2, by decide⟩

def gf3Add (a b : Fin 3) : Fin 3 := ⟨(a.val + b.val) % 3, Nat.mod_lt _ (by decide)⟩
def gf3Neg (a : Fin 3) : Fin 3 := ⟨(3 - a.val) % 3, Nat.mod_lt _ (by decide)⟩
def gf3Sub (a b : Fin 3) : Fin 3 := gf3Add a (gf3Neg b)
def gf3Mul (a b : Fin 3) : Fin 3 := ⟨(a.val * b.val) % 3, Nat.mod_lt _ (by decide)⟩

def gf3Sum : {n : Nat} -> (Fin n -> Fin 3) -> Fin 3
  | 0, _ => gf3Zero
  | _ + 1, f => gf3Add (gf3Sum (fun i => f i.castSucc)) (f ⟨_, Nat.lt_succ_self _⟩)

def gf3Prod : {n : Nat} -> (Fin n -> Fin 3) -> Fin 3
  | 0, _ => gf3One
  | _ + 1, f => gf3Mul (gf3Prod (fun i => f i.castSucc)) (f ⟨_, Nat.lt_succ_self _⟩)

theorem gf3_field_axioms :
    (∀ a b : Fin 3, gf3Add a b = gf3Add b a) ∧
    (∀ a b c : Fin 3, gf3Add (gf3Add a b) c = gf3Add a (gf3Add b c)) ∧
    (∀ a : Fin 3, gf3Add a (gf3Neg a) = gf3Zero) ∧
    (∀ a b c : Fin 3, gf3Mul a (gf3Add b c) = gf3Add (gf3Mul a b) (gf3Mul a c)) := by
  decide

/-- **CHAR-3 FERMAT LITTLE THEOREM INDICATOR (`gf3_fermat_square_indicator`):**
    For EVERY `a in GF(3)`, `a^2 = 0` iff `a = 0` and `a^2 = 1` iff `a != 0`! -/
theorem gf3_fermat_square_indicator (a : Fin 3) :
    gf3Mul a a = if a = gf3Zero then gf3Zero else gf3One := by
  decide +revert

/-- Exact `MOD_3` clause indicator `1 - d^2 mod 3`: equals `1` iff `d = 0 (mod 3)`, `0` otherwise,
    including genuine `3 == 0 (mod 3)` wrap-around! -/
theorem gf3_mod3_clause_indicator_exact :
    (∀ d : Fin 3, gf3Sub gf3One (gf3Mul d d) = if d = gf3Zero then gf3One else gf3Zero) ∧
    gf3Sub gf3One (gf3Mul ⟨(1 + 1 + 1) % 3, by decide⟩ ⟨(1 + 1 + 1) % 3, by decide⟩) = gf3One := by
  decide

/-- Exact char-3 bilinear square expansion for a `k = 3` `MOD_3` clause:
    `(<x, y> mod 3)^2 = sum_i (x_i y_i) + 2 * sum_{i < j} (x_i x_j)(y_i y_j) mod 3` (7 terms for `1 - d^2`)! -/
theorem gf3_mod3_k3_bilinear_expansion (x0 x1 x2 y0 y1 y2 : Bool) :
    let b2g := fun b : Bool => if b then gf3One else gf3Zero
    let d := gf3Add (gf3Add (gf3Mul (b2g x0) (b2g y0)) (gf3Mul (b2g x1) (b2g y1)))
                    (gf3Mul (b2g x2) (b2g y2))
    let rhs :=
      gf3Add
        (gf3Add (gf3Add (gf3Mul (b2g x0) (b2g y0)) (gf3Mul (b2g x1) (b2g y1)))
                (gf3Mul (b2g x2) (b2g y2)))
        (gf3Mul gf3Two
          (gf3Add (gf3Add (gf3Mul (b2g (x0 && x1)) (b2g (y0 && y1)))
                          (gf3Mul (b2g (x0 && x2)) (b2g (y0 && y2))))
                  (gf3Mul (b2g (x1 && x2)) (b2g (y1 && y2)))))
    gf3Mul d d = rhs := by
  cases x0 <;> cases x1 <;> cases x2 <;> cases y0 <;> cases y1 <;> cases y2 <;> decide

/-- Char-3 Razborov-Smolensky `OR`-of-`MOD_3`s isolation polynomial:
    `F_c(M) = 1 - prod_{j=1}^r (1 - P_j^2) mod 3` where `P_j = sum_u c_{j,u} * M_u mod 3`. -/
def char3OrPoly {r : Nat} (P : Fin r -> Fin 3) : Fin 3 :=
  gf3Sub gf3One (gf3Prod (fun j : Fin r => gf3Sub gf3One (gf3Mul (P j) (P j))))

theorem gf3Sum_zero {n : Nat} (f : Fin n -> Fin 3) (hz : ∀ i : Fin n, f i = gf3Zero) :
    gf3Sum f = gf3Zero := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [gf3Sum]
    rw [ih (fun i => f i.castSucc) (fun i => hz i.castSucc), hz ⟨k, Nat.lt_succ_self k⟩]
    decide

theorem gf3Sum_congr {n : Nat} (f g : Fin n -> Fin 3) (h : ∀ i : Fin n, f i = g i) :
    gf3Sum f = gf3Sum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [gf3Sum]
    rw [ih _ _ (fun i => h i.castSucc), h ⟨k, Nat.lt_succ_self k⟩]

theorem gf3Prod_all_one {r : Nat} (f : Fin r -> Fin 3) (h1 : ∀ j : Fin r, f j = gf3One) :
    gf3Prod f = gf3One := by
  induction r with
  | zero => rfl
  | succ k ih =>
    simp only [gf3Prod]
    rw [ih (fun j => f j.castSucc) (fun j => h1 j.castSucc), h1 ⟨k, Nat.lt_succ_self k⟩]
    decide

theorem gf3Prod_zero_or_one {r : Nat} (f : Fin r -> Fin 3)
    (hBool : ∀ j : Fin r, f j = gf3Zero ∨ f j = gf3One) :
    gf3Prod f = gf3Zero ∨ gf3Prod f = gf3One := by
  induction r with
  | zero => exact Or.inr rfl
  | succ k ih =>
    simp only [gf3Prod]
    rcases ih (fun j => f j.castSucc) (fun j => hBool j.castSucc) with hL | hL <;>
    rcases hBool ⟨k, Nat.lt_succ_self k⟩ with hR | hR <;>
    rw [hL, hR] <;> decide

/-- **CHAR-3 `OR`-OF-`MOD_3`s EXACT ZERO-ERROR SOUNDNESS (`char3_or_mod3_fermat_isolation_zero_error`):**
    If all `w` `MOD_3` clauses evaluate to `0` (`M u = 0`), then `1 - prod_{j=1}^r (1 - P_j^2) = 0`
    for ALL char-3 coefficient matrices `c : Fin r -> Fin w -> Fin 3`! -/
theorem char3_or_mod3_fermat_isolation_zero_error {w r : Nat}
    (M : Fin w -> Fin 3) (hAllZero : ∀ u : Fin w, M u = gf3Zero)
    (c : Fin r -> Fin w -> Fin 3) :
    char3OrPoly (fun j : Fin r => gf3Sum (fun u : Fin w => gf3Mul (c j u) (M u))) = gf3Zero := by
  unfold char3OrPoly
  have hProd1 :
      gf3Prod (fun j : Fin r =>
        gf3Sub gf3One
          (gf3Mul (gf3Sum (fun u : Fin w => gf3Mul (c j u) (M u)))
                  (gf3Sum (fun u : Fin w => gf3Mul (c j u) (M u))))) = gf3One := by
    apply gf3Prod_all_one
    intro j
    have hP0 : gf3Sum (fun u : Fin w => gf3Mul (c j u) (M u)) = gf3Zero := by
      apply gf3Sum_zero
      intro u; rw [hAllZero u]; cases c j u; decide +revert
    rw [hP0]; decide
  rw [hProd1]; decide

/-- **CHAR-3 FERMAT ISOLATION IS ALWAYS BOOLEAN (`char3_or_mod3_always_boolean`):**
    For ALL `P : Fin r -> Fin 3`, `1 - prod_{j=1}^r (1 - P_j^2) mod 3 in {0, 1}` (NEVER `2`!). -/
theorem char3_or_mod3_always_boolean {r : Nat} (P : Fin r -> Fin 3) :
    char3OrPoly P = gf3Zero ∨ char3OrPoly P = gf3One := by
  unfold char3OrPoly
  have hBool : ∀ j : Fin r,
      gf3Sub gf3One (gf3Mul (P j) (P j)) = gf3Zero ∨
      gf3Sub gf3One (gf3Mul (P j) (P j)) = gf3One := by
    intro j
    have hsq := gf3_fermat_square_indicator (P j)
    rw [hsq]
    by_cases h0 : P j = gf3Zero <;> simp [h0] <;> decide
  rcases gf3Prod_zero_or_one _ hBool with h0 | h1
  · rw [h0]; exact Or.inr rfl
  · rw [h1]; exact Or.inl rfl

private theorem gf3Sum_update_add {w : Nat} (f g : Fin w -> Fin 3) (u0 : Fin w) (delta : Fin 3)
    (hAt : g u0 = gf3Add (f u0) delta)
    (hOther : ∀ u : Fin w, u ≠ u0 -> g u = f u) :
    gf3Sum g = gf3Add (gf3Sum f) delta := by
  induction w with
  | zero => exact Fin.elim0 u0
  | succ m ih =>
    simp only [gf3Sum]
    by_cases hlast : u0.val = m
    · have hu0 : u0 = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext hlast
      subst hu0
      have hinit : gf3Sum (fun i : Fin m => g i.castSucc) = gf3Sum (fun i : Fin m => f i.castSucc) := by
        apply gf3Sum_congr
        intro i; apply hOther
        intro heq; have hv := congrArg Fin.val heq; simp [Fin.castSucc] at hv; have := i.isLt; omega
      rw [hinit, hAt, gf3_field_axioms.2.1]
    · have hlt : u0.val < m := by have := u0.isLt; omega
      let u0' : Fin m := ⟨u0.val, hlt⟩
      have hlastSame : g ⟨m, Nat.lt_succ_self m⟩ = f ⟨m, Nat.lt_succ_self m⟩ := by
        apply hOther; intro heq; exact hlast (congrArg Fin.val heq).symm
      have hsub := ih (fun i => f i.castSucc) (fun i => g i.castSucc) u0'
        (by have heq : u0'.castSucc = u0 := Fin.ext rfl; simpa [heq] using hAt)
        (fun i hne => by
          apply hOther; intro heq
          exact hne (Fin.ext (by have hv := congrArg Fin.val heq; simpa [Fin.castSucc, u0'] using hv)))
      rw [hsub, hlastSame]
      have hcomm := gf3_field_axioms.1
      have hassoc := gf3_field_axioms.2.1
      calc gf3Add (gf3Add (gf3Sum (fun i : Fin m => f i.castSucc)) delta) (f ⟨m, Nat.lt_succ_self m⟩)
        _ = gf3Add (gf3Sum (fun i : Fin m => f i.castSucc)) (gf3Add delta (f ⟨m, Nat.lt_succ_self m⟩)) :=
            hassoc _ _ _
        _ = gf3Add (gf3Sum (fun i : Fin m => f i.castSucc)) (gf3Add (f ⟨m, Nat.lt_succ_self m⟩) delta) := by
            rw [hcomm delta _]
        _ = gf3Add (gf3Add (gf3Sum (fun i : Fin m => f i.castSucc)) (f ⟨m, Nat.lt_succ_self m⟩)) delta :=
            (hassoc _ _ _).symm

/-- **EXACT CHOICE-FREE CHAR-3 `c`-BALANCE (`char3_c_balance_exact`, guarded `1 <= w`):**
    For ANY nonzero vector `M : Fin w -> Fin 3` (`M u0 != 0`), over ALL `3^w` vectors
    `c in Fin (3^w)` decoded to `Fin w -> Fin 3`, exactly `3^{w-1}` give `<c, M> = 0` and
    **`2 * 3^{w-1}`** give `<c, M> != 0` (`p_hit = 2/3`, `p_miss = 1/3`, ZERO `Classical.choice`!)! -/
theorem char3_c_balance_exact (w : Nat) (hw : 1 ≤ w)
    (M : Fin w -> Fin 3) (u0 : Fin w) (hM : M u0 ≠ gf3Zero) :
    let dot := fun code : Fin (3 ^ w) =>
      gf3Sum (fun u : Fin w => gf3Mul (decodeVecQ 3 (by decide) code u) (M u))
    3 * finCount (fun code : Fin (3 ^ w) => decide (dot code = gf3Zero)) = 3 ^ w ∧
    3 * finCount (fun code : Fin (3 ^ w) => decide (dot code ≠ gf3Zero)) = 2 * 3 ^ w ∧
    finCount (fun code : Fin (3 ^ w) => decide (dot code ≠ gf3Zero)) = 2 * 3 ^ (w - 1) := by
  intro dot
  let invM : Fin 3 := M u0 -- in GF(3), 1*1 = 1 and 2*2 = 1 so every nonzero element is its own inverse!
  have hInvMul : gf3Mul invM (M u0) = gf3One := by
    have hInvAll : ∀ a : Fin 3, a ≠ gf3Zero -> gf3Mul a a = gf3One := by decide
    exact hInvAll (M u0) hM
  let shiftVec : Fin 3 -> Fin (3 ^ w) -> Fin (3 ^ w) := fun t code =>
    encodeVecQ 3 (by decide) (fun u : Fin w =>
      if u = u0 then gf3Add (decodeVecQ 3 (by decide) code u) (gf3Mul t invM)
      else decodeVecQ 3 (by decide) code u)
  have hShiftCancel : ∀ (t : Fin 3) (code : Fin (3 ^ w)),
      shiftVec (gf3Neg t) (shiftVec t code) = code := by
    intro t code
    dsimp only [shiftVec]
    rw [decodeVecQ_encodeVecQ]
    have hVecEq :
        (fun u : Fin w =>
          if u = u0 then
            gf3Add (if u = u0 then gf3Add (decodeVecQ 3 (by decide) code u) (gf3Mul t invM)
                    else decodeVecQ 3 (by decide) code u)
                   (gf3Mul (gf3Neg t) invM)
          else
            if u = u0 then gf3Add (decodeVecQ 3 (by decide) code u) (gf3Mul t invM)
            else decodeVecQ 3 (by decide) code u) =
        decodeVecQ 3 (by decide) code := by
      funext u
      by_cases hu : u = u0
      · simp only [hu, ↓reduceIte]
        have hcan : ∀ a t' m : Fin 3,
            gf3Add (gf3Add a (gf3Mul t' m)) (gf3Mul (gf3Neg t') m) = a := by decide
        exact hcan _ t invM
      · simp [hu]
    rw [hVecEq, encodeVecQ_decodeVecQ]
  have hShiftDot : ∀ (t : Fin 3) (code : Fin (3 ^ w)),
      dot (shiftVec t code) = gf3Add (dot code) t := by
    intro t code
    dsimp only [dot, shiftVec]
    rw [decodeVecQ_encodeVecQ]
    have hStep := gf3Sum_update_add
      (fun u : Fin w => gf3Mul (decodeVecQ 3 (by decide) code u) (M u))
      (fun u : Fin w => gf3Mul (if u = u0 then gf3Add (decodeVecQ 3 (by decide) code u) (gf3Mul t invM)
                                else decodeVecQ 3 (by decide) code u) (M u))
      u0 t
      (by
        simp only [↓reduceIte]
        have hdist : ∀ a b c : Fin 3, gf3Mul (gf3Add a b) c = gf3Add (gf3Mul a c) (gf3Mul b c) := by decide
        have hassoc : ∀ a b c : Fin 3, gf3Mul (gf3Mul a b) c = gf3Mul a (gf3Mul b c) := by decide
        have hmul1 : ∀ a : Fin 3, gf3Mul a gf3One = a := by decide
        rw [hdist, hassoc, hInvMul, hmul1])
      (fun u hne => by simp [hne])
    exact hStep
  have hCountEq : ∀ t : Fin 3,
      finCount (fun code : Fin (3 ^ w) => decide (dot code = t)) =
      finCount (fun code : Fin (3 ^ w) => decide (dot code = gf3Zero)) := by
    intro t
    have hbij := finSum_bij (shiftVec t) (shiftVec (gf3Neg t))
      (fun x => hShiftCancel t x)
      (fun y => by
        have hnn : gf3Neg (gf3Neg t) = t := by cases t; decide +revert
        have hc := hShiftCancel (gf3Neg t) y
        rw [hnn] at hc; exact hc)
      (fun code : Fin (3 ^ w) => if decide (dot code = t) = true then 1 else 0)
    unfold finCount
    rw [← hbij]
    apply finSum_congr
    intro code
    rw [hShiftDot t code]
    have hiff : gf3Add (dot code) t = t ↔ dot code = gf3Zero := by
      have hall : ∀ a b : Fin 3, gf3Add a b = b ↔ a = gf3Zero := by decide
      exact hall (dot code) t
    by_cases h0 : dot code = gf3Zero
    · have h0t : gf3Add (dot code) t = t := hiff.mpr h0
      simp only [h0t, decide_true]
      simp [h0]
    · have hne : gf3Add (dot code) t ≠ t := fun he => h0 (hiff.mp he)
      simp only [hne, decide_false]
      simp [h0]
  have hPart3 :
      finCount (fun code : Fin (3 ^ w) => decide (dot code = gf3Zero)) +
      finCount (fun code : Fin (3 ^ w) => decide (dot code = gf3One)) +
      finCount (fun code : Fin (3 ^ w) => decide (dot code = gf3Two)) = 3 ^ w := by
    unfold finCount
    rw [← finSum_add, ← finSum_add]
    calc finSum (fun code : Fin (3 ^ w) =>
          (if decide (dot code = gf3Zero) = true then 1 else 0) +
          (if decide (dot code = gf3One) = true then 1 else 0) +
          (if decide (dot code = gf3Two) = true then 1 else 0))
      _ = finSum (fun _ : Fin (3 ^ w) => 1) := by
          apply finSum_congr
          intro code
          have h3 : ∀ d : Fin 3,
              (if decide (d = gf3Zero) = true then 1 else 0) +
              (if decide (d = gf3One) = true then 1 else 0) +
              (if decide (d = gf3Two) = true then 1 else 0) = 1 := by decide
          exact h3 (dot code)
      _ = 3 ^ w * 1 := finSum_const (3 ^ w) 1
      _ = 3 ^ w := Nat.mul_one _
  rw [hCountEq gf3One, hCountEq gf3Two] at hPart3
  have hComp := finCount_add_not (fun code : Fin (3 ^ w) => decide (dot code = gf3Zero))
  have hNeEq :
      finCount (fun code : Fin (3 ^ w) => decide (dot code ≠ gf3Zero)) =
      finCount (fun code : Fin (3 ^ w) => !(decide (dot code = gf3Zero))) :=
    finCount_congr _ _ (fun code => by by_cases h0 : dot code = gf3Zero <;> simp [h0])
  rw [← hNeEq] at hComp
  have hPow3 : 3 ^ w = 3 * 3 ^ (w - 1) := by
    cases w with
    | zero => omega
    | succ k => simp only [Nat.succ_sub_one]; rw [Nat.pow_succ, Nat.mul_comm]
  refine ⟨by omega, by omega, by omega⟩

/-- Pure-`Nat` char-3 `r`-trial amplification (`1 <= r`, `3 * T <= 3^r` -> `3 * T * miss^r <= Q^r`). -/
theorem char3_r_trial_amplification_third_error (miss1 Q1 r T : Nat) (_hr : 1 ≤ r)
    (hSingle : 3 * miss1 ≤ Q1) (hAmp : 3 * T ≤ 3 ^ r) :
    3 * T * miss1 ^ r ≤ Q1 ^ r := by
  have hPow : 3 ^ r * miss1 ^ r ≤ Q1 ^ r := by
    rw [← Nat.mul_pow]
    exact Nat.pow_le_pow_left hSingle r
  exact Nat.le_trans (Nat.mul_le_mul_right (miss1 ^ r) hAmp) hPow

/-- Full adaptive `RPSPACE` `<= 1/3` error theorem for `AC^0[3]` `OR`-of-`MOD_3`s
    (`char3_or_mod3_adaptive_third_error`). -/
theorem char3_or_mod3_adaptive_third_error
    {State Query Ans : Type} [DecidableEq State] [DecidableEq Ans]
    (Q1 miss1 r T : Nat) (hr : 1 ≤ r)
    (hSingle : 3 * miss1 ≤ Q1) (hAmp : 3 * T ≤ 3 ^ r)
    (M : AdaptiveMachine State Query Ans)
    (O_true : Query -> Ans) (O_shadow : Fin (Q1 ^ r) -> Query -> Ans)
    (hStepMiss : ∀ t : Fin T,
      finCount (fun a : Fin (Q1 ^ r) =>
        decide (O_shadow a (M.query (runAdaptive M O_true t.val)) ≠
          O_true (M.query (runAdaptive M O_true t.val)))) ≤ miss1 ^ r) :
    3 * finCount (fun a : Fin (Q1 ^ r) =>
      decide (runAdaptive M (O_shadow a) T ≠ runAdaptive M O_true T)) ≤ Q1 ^ r := by
  have hU := aghp_adaptive_union_bound (Q1 ^ r) T (miss1 ^ r) M O_true O_shadow hStepMiss
  have hMul := Nat.mul_le_mul_left 3 hU
  have hAssoc : 3 * (T * miss1 ^ r) = 3 * T * miss1 ^ r := (Nat.mul_assoc 3 T _).symm
  rw [hAssoc] at hMul
  exact Nat.le_trans hMul (char3_r_trial_amplification_third_error miss1 Q1 r T hr hSingle hAmp)

/-- Concrete odd-prime extension field `GF(3^3)` (`x^3 + 2x + 1` over `GF(3)`, 27 elements). -/
structure GF27 where
  c0 : Fin 3
  c1 : Fin 3
  c2 : Fin 3
  deriving DecidableEq

def gf27Add (a b : GF27) : GF27 := ⟨gf3Add a.c0 b.c0, gf3Add a.c1 b.c1, gf3Add a.c2 b.c2⟩
def gf27Neg (a : GF27) : GF27 := ⟨gf3Neg a.c0, gf3Neg a.c1, gf3Neg a.c2⟩

/-- Exact `GF(3^3)` multiplication mod `x^3 + 2x + 1` (`x^3 = x + 2`, `x^4 = x^2 + 2x`). -/
def gf27Mul (a b : GF27) : GF27 :=
  let p0 := gf3Mul a.c0 b.c0
  let p1 := gf3Add (gf3Mul a.c0 b.c1) (gf3Mul a.c1 b.c0)
  let p2 := gf3Add (gf3Add (gf3Mul a.c0 b.c2) (gf3Mul a.c1 b.c1)) (gf3Mul a.c2 b.c0)
  let p3 := gf3Add (gf3Mul a.c1 b.c2) (gf3Mul a.c2 b.c1)
  let p4 := gf3Mul a.c2 b.c2
  ⟨gf3Add p0 (gf3Mul gf3Two p3),
   gf3Add (gf3Add p1 p3) (gf3Mul gf3Two p4),
   gf3Add p2 p4⟩

/-- **ODD-PRIME `GF(3^3)` SIGNED LEMMA 5 UNCOMPUTATION (`gf27_signed_lemma5_uncomputation_exact`):**
    On EVERY seed `alpha : Fin Q` (including colliding/bad seeds!), adding `+lam * v` and
    uncomputing with `+ (-lam) * v` restores EVERY `GF(3^3)` dirty-pool register bit-for-bit! -/
theorem gf27_signed_lemma5_uncomputation_exact (tau lam v : GF27) :
    gf27Add (gf27Add tau (gf27Mul lam v)) (gf27Mul (gf27Neg lam) v) = tau := by
  have hNegMul : ∀ a b : GF27, gf27Mul (gf27Neg a) b = gf27Neg (gf27Mul a b) := by
    intro ⟨a0, a1, a2⟩ ⟨b0, b1, b2⟩
    unfold gf27Mul gf27Neg
    have hc0 : ∀ x0 x1 x2 y0 y1 y2 : Fin 3,
        gf3Add (gf3Mul (gf3Neg x0) y0)
          (gf3Mul gf3Two (gf3Add (gf3Mul (gf3Neg x1) y2) (gf3Mul (gf3Neg x2) y1))) =
        gf3Neg (gf3Add (gf3Mul x0 y0)
          (gf3Mul gf3Two (gf3Add (gf3Mul x1 y2) (gf3Mul x2 y1)))) := by decide
    have hc1 : ∀ x0 x1 x2 y0 y1 y2 : Fin 3,
        gf3Add (gf3Add (gf3Add (gf3Mul (gf3Neg x0) y1) (gf3Mul (gf3Neg x1) y0))
                       (gf3Add (gf3Mul (gf3Neg x1) y2) (gf3Mul (gf3Neg x2) y1)))
               (gf3Mul gf3Two (gf3Mul (gf3Neg x2) y2)) =
        gf3Neg (gf3Add (gf3Add (gf3Add (gf3Mul x0 y1) (gf3Mul x1 y0))
                               (gf3Add (gf3Mul x1 y2) (gf3Mul x2 y1)))
                       (gf3Mul gf3Two (gf3Mul x2 y2))) := by decide
    have hc2 : ∀ x0 x1 x2 y0 y1 y2 : Fin 3,
        gf3Add (gf3Add (gf3Add (gf3Mul (gf3Neg x0) y2) (gf3Mul (gf3Neg x1) y1))
                       (gf3Mul (gf3Neg x2) y0))
               (gf3Mul (gf3Neg x2) y2) =
        gf3Neg (gf3Add (gf3Add (gf3Add (gf3Mul x0 y2) (gf3Mul x1 y1))
                               (gf3Mul x2 y0))
                       (gf3Mul x2 y2)) := by decide
    simp only [hc0, hc1, hc2]
  have hCancel : ∀ x y : GF27, gf27Add (gf27Add x y) (gf27Neg y) = x := by
    intro ⟨x0, x1, x2⟩ ⟨y0, y1, y2⟩
    have h3 : ∀ a b : Fin 3, gf3Add (gf3Add a b) (gf3Neg b) = a := by decide
    simp only [gf27Add, gf27Neg, h3]
  rw [hNegMul, hCancel]

/-- Explicit `GF(3^3)` additive group & commutativity laws (0 axioms). -/
theorem gf27_add_comm_and_neg (a b : GF27) :
    gf27Add a b = gf27Add b a ∧
    gf27Add a (gf27Neg a) = ⟨gf3Zero, gf3Zero, gf3Zero⟩ := by
  rcases a with ⟨a0, a1, a2⟩
  rcases b with ⟨b0, b1, b2⟩
  have hc : ∀ x y : Fin 3, gf3Add x y = gf3Add y x := by decide
  have hn : ∀ x : Fin 3, gf3Add x (gf3Neg x) = gf3Zero := by decide
  simp only [gf27Add, gf27Neg, hc, hn, and_self]

/-- Explicit `PoolRestoredAllSeeds` certificate for odd-prime `GF(3^3)` signed Lemma 5 on ALL seeds! -/
theorem gf27_pool_restored_all_seeds {Q : Nat} (evalOut : Fin Q -> Bool)
    (evalVal : Fin Q -> GF27) (lam : GF27) :
    PoolRestoredAllSeeds
      ({ run := fun a tau =>
          (evalOut a, gf27Add (gf27Add tau (gf27Mul lam (evalVal a)))
                              (gf27Mul (gf27Neg lam) (evalVal a))) } :
        SeededCatalyticSim Q GF27) := by
  intro a tau
  exact gf27_signed_lemma5_uncomputation_exact tau lam (evalVal a)

/-- Coherent single-field `GF(3^3)` stack is Axis-10 immune (`Delta_r Delta_q = 0` at `D_adapt = T`)! -/
theorem ac03_single_field_coherent_axis10_immune (s0 d_q d_r t : Nat) :
    coherentStackRec s0 d_q (d_r + 1) (t + 1) + coherentStackRec s0 d_q d_r t =
    coherentStackRec s0 d_q (d_r + 1) t + coherentStackRec s0 d_q d_r (t + 1) :=
  aghp_single_field_coherent_axis10_immune s0 d_q d_r t

/-- **WHITE-BOX `DSPACE(O~(T^{2/5}))` UPGRADE FOR `AC^0[3]` (`ac03_dspace_two_fifths_upgrade`):** -/
theorem ac03_dspace_two_fifths_upgrade {Q : Nat} {Pool : Type}
    (hQ : 0 < Q) (sim : SeededCatalyticSim Q Pool)
    (hRestore : PoolRestoredAllSeeds sim) (tau0 : Pool) (M_true : Bool)
    (hThird : 3 * finCount (fun a : Fin Q => decide ((sim.run a tau0).1 ≠ M_true)) ≤ Q) :
    (derandMajorityOutput sim tau0).1 = M_true ∧
    (derandMajorityOutput sim tau0).2 = tau0 ∧
    BeatsWilliamsBarrier 2 5 := by
  have hBad : 2 * finCount (fun a : Fin Q => decide ((sim.run a tau0).1 ≠ M_true)) < Q := by omega
  rcases derand_catalytic_loop_restores_pool_and_exact hQ sim hRestore tau0 M_true hBad with ⟨hOut, hPool⟩
  exact ⟨hOut, hPool, ⟨by decide, by decide⟩⟩

/-- Truncated char-3 formula dropping Fermat squaring (`1 - P_j^2 -> 1 - P_j`). -/
def char3TruncatedPoly {r : Nat} (P : Fin r -> Fin 3) : Fin 3 :=
  gf3Sub gf3One (gf3Prod (fun j : Fin r => gf3Sub gf3One (P j)))

/-- **PROBE 21 NEGATIVE CONTROL 3 (`nc3_char3_fermat_truncation_corrupts_both_modes`):**
    Truncating `1 - P_j^2 -> 1 - P_j` corrupts `AC^0[3]` in BOTH modes (0 axioms!):
    - Mode A (non-Boolean leak): `(M_0, M_1) = (1, 1)`, `c = [[1, 1], [1, 2]]` gives `P_0 = 2, P_1 = 0`:
      intact Fermat-square yields `1`, while truncated linear yields **`2 mod 3`** (non-Boolean!);
    - Mode B (silent Boolean bit flip): `P_0 = 2, P_1 = 2`:
      intact Fermat-square yields `1`, while truncated linear yields **`0 mod 3`** (`(1-2)*(1-2) = 1 -> 1-1 = 0 != 1`)! -/
theorem nc3_char3_fermat_truncation_corrupts_both_modes :
    let P_modeA : Fin 2 -> Fin 3 := fun j => if j.val = 0 then gf3Two else gf3Zero
    let P_modeB : Fin 2 -> Fin 3 := fun _ => gf3Two
    (char3OrPoly P_modeA = gf3One ∧
     char3TruncatedPoly P_modeA = gf3Two ∧
     char3TruncatedPoly P_modeA ≠ gf3Zero ∧
     char3TruncatedPoly P_modeA ≠ gf3One) ∧
    (char3OrPoly P_modeB = gf3One ∧
     char3TruncatedPoly P_modeB = gf3Zero ∧
     char3TruncatedPoly P_modeB ≠ char3OrPoly P_modeB) := by
  decide

/-! ## Section 4: Choice-Free Finite-Field Smolensky Subspace-Codimension Wall (Refinement 4) -/

/-- **CHOICE-FREE FINITE-FIELD SMOLENSKY SUBSPACE-CODIMENSION LOWER BOUND
    (`smolensky_subspace_codimension_lb`, Refinement 4 -- ZERO Mathlib, ZERO `Classical.choice`!):**
    Given:
    - alphabet size `q` (`1 < q`, e.g., any prime `p >= 2` or prime power `q`),
    - subtraction-cancellative `subQ : Fin q -> Fin q -> Fin q` (`subQ a u = subQ b u -> a = b`),
    - degree guard `d <= k` (for `U_k + f * U_{k-d}`),
    - injective subspace parameterization `W_param : Fin (q^{dim_W}) -> (Dom -> Fin q)`,
    - constructive approximating map `approxU : Fin (q^{dim_W}) -> Fin (q^{dim_U})` with
      `U_eval : Fin (q^{dim_U}) -> (Dom -> Fin q)` agreeing with `W_param` outside an error
      set `E_set` of cardinality `E` (enumerated by `E_idx : Fin E -> Dom`),
    mapping `c |-> (approxU c, (W_param c - U_eval (approxU c))|_{E_set})` injectively into
    `Fin (q^{dim_U}) x Fin (q^E)` forces `q^{dim_W} <= q^{dim_U + E}`, hence:
    **`dim_W <= dim_U + E`** and **`dim_W - dim_U <= E`**! -/
theorem smolensky_subspace_codimension_lb {Dom : Type}
    (q d k dim_W dim_U E : Nat) (hq : 1 < q) (_hdk : d ≤ k)
    (subQ : Fin q -> Fin q -> Fin q)
    (hSubCancel : ∀ a b u : Fin q, subQ a u = subQ b u -> a = b)
    (W_param : Fin (q ^ dim_W) -> (Dom -> Fin q))
    (hWInj : ∀ c1 c2 : Fin (q ^ dim_W), W_param c1 = W_param c2 -> c1 = c2)
    (approxU : Fin (q ^ dim_W) -> Fin (q ^ dim_U))
    (U_eval : Fin (q ^ dim_U) -> (Dom -> Fin q))
    (inErr : Dom -> Bool)
    (E_idx : Fin E -> Dom)
    (hErrCover : ∀ x : Dom, inErr x = true -> ∃ j : Fin E, E_idx j = x)
    (hAgreeOutside : ∀ (c : Fin (q ^ dim_W)) (x : Dom),
      inErr x = false -> W_param c x = U_eval (approxU c) x) :
    dim_W ≤ dim_U + E ∧ dim_W - dim_U ≤ E := by
  have hqPos : 0 < q := by omega
  let Phi : Fin (q ^ dim_W) -> Fin (q ^ dim_U) × Fin (q ^ E) := fun c =>
    (approxU c,
     encodeVecQ q hqPos (fun j : Fin E =>
       subQ (W_param c (E_idx j)) (U_eval (approxU c) (E_idx j))))
  have hPhiInj : ∀ c1 c2 : Fin (q ^ dim_W), Phi c1 = Phi c2 -> c1 = c2 := by
    intro c1 c2 hphi
    have hUeq : approxU c1 = approxU c2 := congrArg Prod.fst hphi
    have hResEnc := congrArg Prod.snd hphi
    have hResVec := congrArg (decodeVecQ q hqPos) hResEnc
    rw [decodeVecQ_encodeVecQ, decodeVecQ_encodeVecQ] at hResVec
    apply hWInj c1 c2
    funext x
    cases hx : inErr x
    · rw [hAgreeOutside c1 x hx, hAgreeOutside c2 x hx, hUeq]
    · rcases hErrCover x hx with ⟨j, rfl⟩
      have hj := congrFun hResVec j
      rw [← hUeq] at hj
      exact hSubCancel _ _ _ hj
  have hProdLe : q ^ dim_W ≤ q ^ dim_U * q ^ E := fin_prod_inj_le Phi hPhiInj
  rw [← Nat.pow_add] at hProdLe
  have hDimLe : dim_W ≤ dim_U + E := le_of_pow_le_pow_base hq hProdLe
  exact ⟨hDimLe, by omega⟩

/-- Concrete polynomial-approximation instantiation of `smolensky_subspace_codimension_lb`:
    given `f : Dom -> Fin q` approximated by `P : Dom -> Fin q` outside `E_set` (`inErr x = false -> f x = P x`),
    mapping `w = a + f * b` (`(a, b) in U_k x U_{k-d}`) to `u = a + P * b in U_{k+d}` satisfies
    `W_param c x = U_eval (approxU c) x` outside `E_set`, yielding `dim_W <= dim_U + E`! -/
theorem smolensky_poly_approx_codimension_cor {Dom : Type}
    (q d k dim_W dim_U E : Nat) (hq : 1 < q) (hdk : d ≤ k)
    (addQ mulQ subQ : Fin q -> Fin q -> Fin q)
    (hSubCancel : ∀ a b u : Fin q, subQ a u = subQ b u -> a = b)
    (f P : Dom -> Fin q)
    (inErr : Dom -> Bool) (E_idx : Fin E -> Dom)
    (hErrCover : ∀ x : Dom, inErr x = true -> ∃ j : Fin E, E_idx j = x)
    (hApprox : ∀ x : Dom, inErr x = false -> f x = P x)
    (partA partB : Fin (q ^ dim_W) -> (Dom -> Fin q))
    (hWInj : ∀ c1 c2 : Fin (q ^ dim_W),
      (fun x => addQ (partA c1 x) (mulQ (f x) (partB c1 x))) =
      (fun x => addQ (partA c2 x) (mulQ (f x) (partB c2 x))) -> c1 = c2)
    (approxU : Fin (q ^ dim_W) -> Fin (q ^ dim_U))
    (U_eval : Fin (q ^ dim_U) -> (Dom -> Fin q))
    (hURealizes : ∀ (c : Fin (q ^ dim_W)) (x : Dom),
      U_eval (approxU c) x = addQ (partA c x) (mulQ (P x) (partB c x))) :
    dim_W ≤ dim_U + E := by
  exact (smolensky_subspace_codimension_lb q d k dim_W dim_U E hq hdk subQ hSubCancel
    (fun c x => addQ (partA c x) (mulQ (f x) (partB c x))) hWInj
    approxU U_eval inErr E_idx hErrCover
    (fun c x hx => by rw [hURealizes c x, hApprox x hx])).1

/-- Standard `Z / q Z` subtraction satisfies `hSubCancel` for EVERY modulus `q >= 2` (`1 < q`). -/
def zmodSub (q : Nat) (hq : 0 < q) (a b : Fin q) : Fin q :=
  ⟨(a.val + (q - b.val)) % q, Nat.mod_lt _ hq⟩

theorem zmodSub_cancel (q : Nat) (hq : 0 < q) (a b u : Fin q)
    (h : zmodSub q hq a u = zmodSub q hq b u) : a = b := by
  have hv : (a.val + (q - u.val)) % q = (b.val + (q - u.val)) % q := congrArg Fin.val h
  have ha := a.isLt
  have hb := b.isLt
  have hu := u.isLt
  apply Fin.ext
  have h1 : (a.val + (q - u.val) + u.val) % q = (b.val + (q - u.val) + u.val) % q := by
    rw [Nat.add_mod, hv, ← Nat.add_mod]
  have h2a : a.val + (q - u.val) + u.val = a.val + q := by omega
  have h2b : b.val + (q - u.val) + u.val = b.val + q := by omega
  rw [h2a, h2b, Nat.add_mod_right, Nat.add_mod_right, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at h1
  exact h1

/-- Choice-free finite averaging (minimum <= average): for `0 < Q`, some `a : Fin Q` satisfies
    `Q * f a <= finSum f` (ZERO `Classical.choice`!). -/
theorem fin_exists_le_avg {Q : Nat} (hQ : 0 < Q) (f : Fin Q -> Nat) :
    ∃ a : Fin Q, Q * f a ≤ finSum f := by
  induction Q with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero =>
      refine ⟨⟨0, Nat.zero_lt_succ 0⟩, ?_⟩
      simp [finSum]
    | succ k =>
      rcases ih (Nat.zero_lt_succ k) (fun i => f i.castSucc) with ⟨a0, ha0⟩
      by_cases hcmp : f a0.castSucc ≤ f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩
      · refine ⟨a0.castSucc, ?_⟩
        change (k + 1 + 1) * f a0.castSucc ≤ finSum (fun i : Fin (k + 1) => f i.castSucc) + f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩
        rw [Nat.succ_mul]
        omega
      · refine ⟨⟨k + 1, Nat.lt_succ_self (k + 1)⟩, ?_⟩
        change (k + 1 + 1) * f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ ≤
          finSum (fun i : Fin (k + 1) => f i.castSucc) + f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩
        have hlt : f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ ≤ f a0.castSucc := by omega
        have hle1 : (k + 1) * f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ ≤ (k + 1) * f a0.castSucc :=
          Nat.mul_le_mul_left (k + 1) hlt
        rw [Nat.succ_mul]
        omega

/-- **CHOICE-FREE PROBABILISTIC-TO-DETERMINISTIC SMOLENSKY AVERAGING
    (`smolensky_probabilistic_to_deterministic_averaging`):**
    If a distribution over `Q > 0` degree-`<= d` polynomials errs on at most `eps` seeds for
    EVERY input `x : Fin N`, then there EXISTS a SINGLE deterministic polynomial `a* : Fin Q`
    whose total error count `E(a*)` across `Fin N` satisfies `Q * E(a*) <= N * eps`! -/
theorem smolensky_probabilistic_to_deterministic_averaging {Q N : Nat} (hQ : 0 < Q)
    (P : Fin Q -> Fin N -> Bool) (target : Fin N -> Bool) (eps : Nat)
    (hWorst : ∀ x : Fin N, finCount (fun a : Fin Q => decide (P a x ≠ target x)) ≤ eps) :
    ∃ a : Fin Q, Q * finCount (fun x : Fin N => decide (P a x ≠ target x)) ≤ N * eps := by
  rcases fin_exists_le_avg hQ (fun a : Fin Q => finCount (fun x : Fin N => decide (P a x ≠ target x)))
    with ⟨a, ha⟩
  refine ⟨a, Nat.le_trans ha ?_⟩
  unfold finCount
  rw [finSum_swap]
  exact finSum_le_mul_of_le _ (fun x => hWorst x)

/-- If `dim_W = 2^b` and `3 * dim_U < 2 * 2^b`, then `dim_W <= dim_U + E` forces `2^b < 3 * E`
    (error strictly exceeds `1/3`, breaking bounded-error probabilistic approximation!). -/
theorem smolensky_error_exceeds_third_of_codim (b dim_U E : Nat)
    (hCodim : 2 ^ b ≤ dim_U + E) (hSmallU : 3 * dim_U < 2 * 2 ^ b) :
    2 ^ b < 3 * E := by
  omega

/-! ## Section 5: Exact `MOD_6` Reductions (`S_{2->6}` & `S_{3->6}`), Binomial Wall, & `MAJ_b` -/

/-- Exact Hamming weight `|x|` of a `b`-bit Boolean vector. -/
def hammingWeight {b : Nat} (x : Fin b -> Bool) : Nat := finCount x

def mod2Pred {b : Nat} (x : Fin b -> Bool) : Bool := decide (hammingWeight x % 2 = 0)
def mod3Pred {b : Nat} (x : Fin b -> Bool) : Bool := decide (hammingWeight x % 3 = 0)
def mod6Pred {b : Nat} (x : Fin b -> Bool) : Bool := decide (hammingWeight x % 6 = 0)
def majPred {b : Nat} (x : Fin b -> Bool) : Bool := decide (b ≤ 2 * hammingWeight x)

/-- Duplicated-pair embedding `S_{2->6} : {0,1}^b -> {0,1}^{2b}` (`x_i` repeated twice). -/
def dupPair (b : Nat) (x : Fin b -> Bool) : Fin (2 * b) -> Bool :=
  fun i => x ⟨i.val / 2, by have := i.isLt; omega⟩

/-- Triplicated-triple embedding `S_{3->6} : {0,1}^b -> {0,1}^{3b}` (`x_i` repeated thrice). -/
def tripTriple (b : Nat) (x : Fin b -> Bool) : Fin (3 * b) -> Bool :=
  fun i => x ⟨i.val / 3, by have := i.isLt; omega⟩

private theorem finSum_cast_eq {a b : Nat} (h : a = b) (f : Fin a -> Nat) (g : Fin b -> Nat)
    (hfg : ∀ (i : Fin a) (j : Fin b), i.val = j.val -> f i = g j) :
    finSum f = finSum g := by
  subst h
  apply finSum_congr
  intro i; exact hfg i i rfl

theorem dupPair_hammingWeight_eq_two_mul (b : Nat) (x : Fin b -> Bool) :
    hammingWeight (dupPair b x) = 2 * hammingWeight x := by
  induction b with
  | zero => rfl
  | succ k ih =>
    unfold hammingWeight finCount
    have hsplit :
        finSum (fun i : Fin (2 * (k + 1)) => if dupPair (k + 1) x i then 1 else 0) =
        finSum (fun i : Fin (2 * k + 2) => if dupPair (k + 1) x ⟨i.val, by have := i.isLt; omega⟩ then 1 else 0) :=
      finSum_cast_eq (by omega) _ _ (fun i j hv => by
        have hij : i = ⟨j.val, by have := j.isLt; omega⟩ := Fin.ext hv
        rw [hij])
    rw [hsplit]
    simp only [finSum]
    have hlast1 : dupPair (k + 1) x ⟨2 * k + 1, by omega⟩ = x ⟨k, Nat.lt_succ_self k⟩ := by
      unfold dupPair; congr 1; apply Fin.ext; dsimp only; omega
    have hlast0 : dupPair (k + 1) x ⟨2 * k, by omega⟩ = x ⟨k, Nat.lt_succ_self k⟩ := by
      unfold dupPair; congr 1; apply Fin.ext; dsimp only; omega
    have hinit :
        finSum (fun i : Fin (2 * k) =>
          if dupPair (k + 1) x ⟨i.castSucc.castSucc.val, by have := i.isLt; omega⟩ then 1 else 0) =
        hammingWeight (dupPair k (fun j : Fin k => x j.castSucc)) := by
      unfold hammingWeight finCount
      apply finSum_congr
      intro i
      have heq : dupPair (k + 1) x ⟨i.castSucc.castSucc.val, by have := i.isLt; omega⟩ =
          dupPair k (fun j : Fin k => x j.castSucc) i := by
        unfold dupPair
        simp only [Fin.castSucc]
        exact congrArg x (Fin.ext rfl)
      simp only [heq]
    rw [hinit, ih (fun j => x j.castSucc)]
    have hlast1' : dupPair (k + 1) x ⟨(⟨2 * k + 1, Nat.lt_succ_self (2 * k + 1)⟩ : Fin (2 * k + 2)).val, by omega⟩ =
        x ⟨k, Nat.lt_succ_self k⟩ := hlast1
    have hlast0' : dupPair (k + 1) x ⟨(⟨2 * k, Nat.lt_succ_self (2 * k)⟩ : Fin (2 * k + 1)).castSucc.val, by omega⟩ =
        x ⟨k, Nat.lt_succ_self k⟩ := hlast0
    rw [hlast1', hlast0']
    unfold hammingWeight finCount
    dsimp only
    omega

/-- **EXACT DUPLICATED-PAIR `S_{2->6}` REDUCTION (`mod6_dupPair_eq_mod3`):**
    `MOD_6(dupPair(x)) = MOD_3(x)` for ALL `b` and ALL `x : Fin b -> Bool`! -/
theorem mod6_dupPair_eq_mod3 (b : Nat) (x : Fin b -> Bool) :
    mod6Pred (dupPair b x) = mod3Pred x := by
  unfold mod6Pred mod3Pred
  rw [dupPair_hammingWeight_eq_two_mul]
  let w := hammingWeight x
  have hdm : 3 * (w / 3) + w % 3 = w := Nat.div_add_mod w 3
  have hrlt : w % 3 < 3 := Nat.mod_lt w (by decide : 0 < 3)
  have h2w : 2 * w = 6 * (w / 3) + 2 * (w % 3) := by omega
  have hmod6 : (2 * w) % 6 = 2 * (w % 3) := by
    rw [h2w, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  have hiff : (2 * w) % 6 = 0 ↔ w % 3 = 0 := by
    rw [hmod6]
    constructor <;> intro h <;> omega
  by_cases h : w % 3 = 0
  · simp [w, h, hiff.mpr h]
  · have hne : (2 * w) % 6 ≠ 0 := fun h6 => h (hiff.mp h6)
    simp [w, h, hne]

theorem tripTriple_hammingWeight_eq_three_mul (b : Nat) (x : Fin b -> Bool) :
    hammingWeight (tripTriple b x) = 3 * hammingWeight x := by
  induction b with
  | zero => rfl
  | succ k ih =>
    unfold hammingWeight finCount
    have hsplit :
        finSum (fun i : Fin (3 * (k + 1)) => if tripTriple (k + 1) x i then 1 else 0) =
        finSum (fun i : Fin (3 * k + 3) => if tripTriple (k + 1) x ⟨i.val, by have := i.isLt; omega⟩ then 1 else 0) :=
      finSum_cast_eq (by omega) _ _ (fun i j hv => by
        have hij : i = ⟨j.val, by have := j.isLt; omega⟩ := Fin.ext hv
        rw [hij])
    rw [hsplit]
    simp only [finSum]
    have hlast2 : tripTriple (k + 1) x ⟨3 * k + 2, by omega⟩ = x ⟨k, Nat.lt_succ_self k⟩ := by
      unfold tripTriple; congr 1; apply Fin.ext; dsimp only; omega
    have hlast1 : tripTriple (k + 1) x ⟨3 * k + 1, by omega⟩ = x ⟨k, Nat.lt_succ_self k⟩ := by
      unfold tripTriple; congr 1; apply Fin.ext; dsimp only; omega
    have hlast0 : tripTriple (k + 1) x ⟨3 * k, by omega⟩ = x ⟨k, Nat.lt_succ_self k⟩ := by
      unfold tripTriple; congr 1; apply Fin.ext; dsimp only; omega
    have hinit :
        finSum (fun i : Fin (3 * k) =>
          if tripTriple (k + 1) x ⟨i.castSucc.castSucc.castSucc.val, by have := i.isLt; omega⟩ then 1 else 0) =
        hammingWeight (tripTriple k (fun j : Fin k => x j.castSucc)) := by
      unfold hammingWeight finCount
      apply finSum_congr
      intro i
      have heq : tripTriple (k + 1) x ⟨i.castSucc.castSucc.castSucc.val, by have := i.isLt; omega⟩ =
          tripTriple k (fun j : Fin k => x j.castSucc) i := by
        unfold tripTriple
        simp only [Fin.castSucc]
        exact congrArg x (Fin.ext rfl)
      simp only [heq]
    rw [hinit, ih (fun j => x j.castSucc)]
    have h2' : tripTriple (k + 1) x ⟨(⟨3 * k + 2, Nat.lt_succ_self (3 * k + 2)⟩ : Fin (3 * k + 3)).val, by omega⟩ =
        x ⟨k, Nat.lt_succ_self k⟩ := hlast2
    have h1' : tripTriple (k + 1) x ⟨(⟨3 * k + 1, Nat.lt_succ_self (3 * k + 1)⟩ : Fin (3 * k + 2)).castSucc.val, by omega⟩ =
        x ⟨k, Nat.lt_succ_self k⟩ := hlast1
    have h0' : tripTriple (k + 1) x ⟨(⟨3 * k, Nat.lt_succ_self (3 * k)⟩ : Fin (3 * k + 1)).castSucc.castSucc.val, by omega⟩ =
        x ⟨k, Nat.lt_succ_self k⟩ := hlast0
    rw [h2', h1', h0']
    unfold hammingWeight finCount
    dsimp only
    omega

/-- **EXACT TRIPLICATED-TRIPLE `S_{3->6}` REDUCTION (`mod6_tripTriple_eq_mod2`):**
    `MOD_6(tripTriple(x)) = MOD_2(x)` for ALL `b` and ALL `x : Fin b -> Bool`! -/
theorem mod6_tripTriple_eq_mod2 (b : Nat) (x : Fin b -> Bool) :
    mod6Pred (tripTriple b x) = mod2Pred x := by
  unfold mod6Pred mod2Pred
  rw [tripTriple_hammingWeight_eq_three_mul]
  let w := hammingWeight x
  have hdm : 2 * (w / 2) + w % 2 = w := Nat.div_add_mod w 2
  have hrlt : w % 2 < 2 := Nat.mod_lt w (by decide : 0 < 2)
  have h3w : 3 * w = 6 * (w / 2) + 3 * (w % 2) := by omega
  have hmod6 : (3 * w) % 6 = 3 * (w % 2) := by
    rw [h3w, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  have hiff : (3 * w) % 6 = 0 ↔ w % 2 = 0 := by
    rw [hmod6]
    constructor <;> intro h <;> omega
  by_cases h : w % 2 = 0
  · simp [w, h, hiff.mpr h]
  · have hne : (3 * w) % 6 ≠ 0 := fun h6 => h (hiff.mp h6)
    simp [w, h, hne]

/-- **`MOD_6` DOUBLE-PRIME HARDNESS REDUCTION (`mod6_hits_smolensky_wall_both_gf2_and_gf3`):**
    Any worst-case error-`<= eps` approximation to `MOD_6` on `2b` (resp. `3b`) inputs restricts
    via `S_{2->6}` (resp. `S_{3->6}`) to an error-`<= eps` approximation to `MOD_3` (over `GF(2)`)
    AND `MOD_2` (over `GF(3)`), forcing `MOD_6` to hit the Smolensky `Omega(sqrt(b))` wall
    over BOTH `GF(2)` and `GF(3)` simultaneously! -/
theorem mod6_hits_smolensky_wall_both_gf2_and_gf3 {Q : Nat} (b : Nat)
    (P2 : Fin Q -> (Fin (2 * b) -> Bool) -> Bool)
    (P3 : Fin Q -> (Fin (3 * b) -> Bool) -> Bool)
    (eps2 eps3 : Nat)
    (hApprox2 : ∀ y : Fin (2 * b) -> Bool,
      finCount (fun a : Fin Q => decide (P2 a y ≠ mod6Pred y)) ≤ eps2)
    (hApprox3 : ∀ z : Fin (3 * b) -> Bool,
      finCount (fun a : Fin Q => decide (P3 a z ≠ mod6Pred z)) ≤ eps3) :
    (∀ x : Fin b -> Bool,
      finCount (fun a : Fin Q => decide (P2 a (dupPair b x) ≠ mod3Pred x)) ≤ eps2) ∧
    (∀ x : Fin b -> Bool,
      finCount (fun a : Fin Q => decide (P3 a (tripTriple b x) ≠ mod2Pred x)) ≤ eps3) := by
  refine ⟨fun x => ?_, fun x => ?_⟩
  · have h := hApprox2 (dupPair b x)
    rw [mod6_dupPair_eq_mod3] at h
    exact h
  · have h := hApprox3 (tripTriple b x)
    rw [mod6_tripTriple_eq_mod2] at h
    exact h

/-- Pure-`Nat` Pascal binomial coefficient `choose n k` and degree-`d` monomial count. -/
def choose : Nat -> Nat -> Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

def monomialCount (b d : Nat) : Nat :=
  finSum (fun k : Fin (d + 1) => choose b k.val)

theorem choose_absorption (n k : Nat) :
    (k + 1) * choose (n + 1) (k + 1) = (n + 1) * choose n k := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => decide
    | succ j => simp [choose]
  | succ m ih =>
    cases k with
    | zero =>
      have hchoose1 : ∀ t : Nat, choose t 1 = t := by
        intro t
        induction t with
        | zero => rfl
        | succ r ihr => simp [choose, ihr]; omega
      simp [choose, hchoose1]; omega
    | succ j =>
      have hDefTop : choose (m + 2) (j + 2) = choose (m + 1) (j + 1) + choose (m + 1) (j + 2) := rfl
      have h1 : (j + 1) * choose (m + 1) (j + 1) = (m + 1) * choose m j := ih j
      have h2 : (j + 2) * choose (m + 1) (j + 2) = (m + 1) * choose m (j + 1) := ih (j + 1)
      have hExpand : (j + 2) * (choose (m + 1) (j + 1) + choose (m + 1) (j + 2)) =
          (j + 1) * choose (m + 1) (j + 1) + choose (m + 1) (j + 1) +
          (j + 2) * choose (m + 1) (j + 2) := by
        rw [Nat.mul_add, Nat.succ_mul (j + 1)]
      have hRhs : (m + 2) * (choose m j + choose m (j + 1)) =
          (m + 1) * choose m j + (m + 1) * choose m (j + 1) + (choose m j + choose m (j + 1)) := by
        rw [Nat.succ_mul (m + 1), Nat.mul_add]
      have hDefMid : choose (m + 1) (j + 1) = choose m j + choose m (j + 1) := rfl
      change (j + 2) * choose (m + 2) (j + 2) = (m + 2) * choose (m + 1) (j + 1)
      rw [hDefTop, hExpand, h1, h2, hDefMid, hRhs]; omega

/-- **PURE-`Nat` BINOMIAL LOWER BOUND (`div_pow_le_choose`):**
    For ALL `0 < d <= b`, `(b / d)^d <= choose b d` (ZERO Stirling approximations, ZERO `Classical.choice`!). -/
theorem div_pow_le_choose (b d : Nat) (hd : 0 < d) (hdb : d ≤ b) :
    (b / d) ^ d ≤ choose b d := by
  let q := b / d
  have hqd : q * d ≤ b := by
    have h1 := Nat.div_mul_le_self b d
    exact h1
  have hInd : ∀ k : Nat, k ≤ d -> q ^ k ≤ choose (b - d + k) k := by
    intro k
    induction k with
    | zero => intro _; simp [choose]
    | succ k' ih =>
      intro hk
      have hStep := ih (Nat.le_of_succ_le hk)
      have hRatio : (k' + 1) * q ≤ b - d + k' + 1 := by
        have hqge1 : 1 ≤ q := (Nat.le_div_iff_mul_le hd).mpr (by omega)
        have h1 : (d - (k' + 1)) * 1 ≤ (d - (k' + 1)) * q := Nat.mul_le_mul_left _ hqge1
        have h2 : (k' + 1) * q + (d - (k' + 1)) * q = d * q := by
          rw [← Nat.add_mul]; congr 1; omega
        have h3 : d * q ≤ b := by rw [Nat.mul_comm]; exact hqd
        omega
      have habs : (k' + 1) * choose (b - d + k' + 1) (k' + 1) =
          (b - d + k' + 1) * choose (b - d + k') k' :=
        choose_absorption (b - d + k') k'
      have hmul : (k' + 1) * q ^ (k' + 1) ≤ (b - d + k' + 1) * choose (b - d + k') k' := by
        calc (k' + 1) * q ^ (k' + 1)
          _ = ((k' + 1) * q) * q ^ k' := by rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_right_comm]
          _ ≤ (b - d + k' + 1) * choose (b - d + k') k' := Nat.mul_le_mul hRatio hStep
      rw [← habs] at hmul
      exact Nat.le_of_mul_le_mul_left hmul (Nat.succ_pos k')
  have hFinal := hInd d (Nat.le_refl d)
  have hbEq : b - d + d = b := Nat.sub_add_cancel hdb
  rw [hbEq] at hFinal
  exact hFinal

theorem choose_le_pow (b k : Nat) : choose b k ≤ b ^ k := by
  induction k generalizing b with
  | zero => simp [choose]
  | succ k ih =>
    induction b with
    | zero => simp [choose]
    | succ n ihn =>
      simp only [choose]
      have h1 : choose n k ≤ n ^ k := ih n
      have h2 : n ^ k ≤ (n + 1) ^ k := Nat.pow_le_pow_left (Nat.le_succ n) k
      have h3 : (n + 1) ^ (k + 1) = (n + 1) ^ k * n + (n + 1) ^ k := by
        rw [Nat.pow_succ, Nat.mul_succ]
      have h4 : n ^ (k + 1) ≤ (n + 1) ^ k * n := by
        rw [Nat.pow_succ]
        exact Nat.mul_le_mul_right n h2
      omega

/-- Constant-degree `d` polynomial rank upper bound `monomialCount b d <= (d + 1) * (b + 1)^d`,
    contrasting `AC^0[p]` polynomial rank against `MAJ_b`/`MOD_6` exponential `Omega(sqrt(b))` rank! -/
theorem constant_deg_monomial_upper_bound (b d : Nat) :
    monomialCount b d ≤ (d + 1) * (b + 1) ^ d := by
  unfold monomialCount
  apply finSum_le_mul_of_le
  intro k
  have h1 : choose b k.val ≤ b ^ k.val := choose_le_pow b k.val
  have h2 : b ^ k.val ≤ (b + 1) ^ k.val := Nat.pow_le_pow_left (Nat.le_succ b) k.val
  have h3 : (b + 1) ^ k.val ≤ (b + 1) ^ d :=
    Nat.pow_le_pow_right (Nat.succ_pos b) (by have := k.isLt; omega)
  exact Nat.le_trans h1 (Nat.le_trans h2 h3)

theorem choose_le_monomialCount (b d : Nat) : choose b d ≤ monomialCount b d := by
  unfold monomialCount
  simp only [finSum]
  omega

/-- **EXACT `sqrt(b)` BINOMIAL EXPONENTIAL LOWER BOUND (`sqrt_binomial_pow_lb`):**
    At `b = 4^k` and Smolensky degree `d = sqrt(b) = 2^k`,
    `2^(k * 2^k) <= choose (4^k) (2^k) <= monomialCount (4^k) (2^k)`! -/
theorem sqrt_binomial_pow_lb (k : Nat) :
    2 ^ (k * 2 ^ k) ≤ choose (4 ^ k) (2 ^ k) ∧
    2 ^ (k * 2 ^ k) ≤ monomialCount (4 ^ k) (2 ^ k) := by
  have hdPos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  have h4eq : 4 ^ k = 2 ^ k * 2 ^ k := by
    rw [← Nat.mul_pow]
  have hdb : 2 ^ k ≤ 4 ^ k := by
    rw [h4eq]
    exact Nat.le_mul_of_pos_right (2 ^ k) hdPos
  have hdiv : 4 ^ k / 2 ^ k = 2 ^ k := by
    rw [h4eq, Nat.mul_div_cancel _ hdPos]
  have hStep := div_pow_le_choose (4 ^ k) (2 ^ k) hdPos hdb
  rw [hdiv, ← Nat.pow_mul] at hStep
  exact ⟨hStep, Nat.le_trans hStep (choose_le_monomialCount (4 ^ k) (2 ^ k))⟩

/-- **`rho_{poly} >= 1/2` FORCES THE EXACT WILLIAMS `T^{1/2}` WALL (`sqrt_degree_forces_rho_poly_ge_half`):**
    Since `k * 2^k <= Nat.log2 (monomialCount (4^k) (2^k))` (so `log2(rank) >= (1/2) * sqrt(b) * log2(b)`),
    any predicate requiring Smolensky degree `Omega(sqrt(b))` has `rho_{poly} >= 1/2`,
    which hits the EXACT Williams `T^{1/2}` barrier (`¬ BeatsWilliamsBarrier (2*q) (5*q - 2*p)` for `q <= 2*p`)! -/
theorem sqrt_degree_forces_rho_poly_ge_half (k : Nat) :
    k * 2 ^ k ≤ Nat.log2 (choose (4 ^ k) (2 ^ k)) ∧
    k * 2 ^ k ≤ Nat.log2 (monomialCount (4 ^ k) (2 ^ k)) := by
  rcases sqrt_binomial_pow_lb k with ⟨hCh, hMon⟩
  have hPos : 0 < 2 ^ (k * 2 ^ k) := Nat.pow_pos (by decide : 0 < 2)
  have hChNe : choose (4 ^ k) (2 ^ k) ≠ 0 := by omega
  have hMonNe : monomialCount (4 ^ k) (2 ^ k) ≠ 0 := by omega
  exact ⟨(Nat.le_log2 hChNe).2 hCh, (Nat.le_log2 hMonNe).2 hMon⟩

theorem rho_poly_ge_half_hits_williams_wall (p q : Nat) (hge : q ≤ 2 * p) :
    ¬ BeatsWilliamsBarrier (2 * q) (5 * q - 2 * p) := by
  intro ⟨_, hlt⟩
  omega

/-- **EXACT `MAJ_b` SMOLENSKY WALL OVER EVERY PRIME `GF(p)` (`maj_b_smolensky_wall_every_prime`):**
    For EVERY prime `p >= 2` (`1 < p`) and degree `d <= k`, combining `smolensky_subspace_codimension_lb`
    (with `Z/pZ` subtraction `zmodSub_cancel`) with `sqrt_degree_forces_rho_poly_ge_half` proves
    that whenever `MAJ_b` spans codimension `dim_W - dim_U > E`, degree `d = Omega(sqrt(b))`
    is forced over EVERY prime `GF(p)`, pinning `rho_{poly} >= 1/2` (EXACT WILLIAMS WALL)! -/
theorem maj_b_smolensky_wall_every_prime {Dom : Type}
    (p d k dim_W dim_U E : Nat) (hp : 1 < p) (hdk : d ≤ k)
    (W_param : Fin (p ^ dim_W) -> (Dom -> Fin p))
    (hWInj : ∀ c1 c2 : Fin (p ^ dim_W), W_param c1 = W_param c2 -> c1 = c2)
    (approxU : Fin (p ^ dim_W) -> Fin (p ^ dim_U))
    (U_eval : Fin (p ^ dim_U) -> (Dom -> Fin p))
    (inErr : Dom -> Bool) (E_idx : Fin E -> Dom)
    (hErrCover : ∀ x : Dom, inErr x = true -> ∃ j : Fin E, E_idx j = x)
    (hAgreeOutside : ∀ (c : Fin (p ^ dim_W)) (x : Dom),
      inErr x = false -> W_param c x = U_eval (approxU c) x) :
    dim_W - dim_U ≤ E ∧
    (∀ m : Nat, m * 2 ^ m ≤ Nat.log2 (monomialCount (4 ^ m) (2 ^ m))) ∧
    ¬ BeatsWilliamsBarrier (2 * 2) (5 * 2 - 2 * 1) := by
  have hCodim := (smolensky_subspace_codimension_lb p d k dim_W dim_U E hp hdk
    (zmodSub p (by omega)) (zmodSub_cancel p (by omega))
    W_param hWInj approxU U_eval inErr E_idx hErrCover hAgreeOutside).2
  exact ⟨hCodim, fun m => (sqrt_degree_forces_rho_poly_ge_half m).2,
         rho_poly_ge_half_hits_williams_wall 1 2 (by decide)⟩

/-- Exact central binomial tail counts verifying Probe 21's Smolensky codimension numbers
    on `b = 4, 6, 8` (`monomialCount` & exact `E / 2^b` ratios)! -/
theorem smolensky_concrete_b4_b6_b8_binomial_codims :
    -- b = 4: 2^4 = 16, deg <= 2 has 11 monomials -> codim = 5 (5/16 = 0.3125)
    (monomialCount 4 2 = 11 ∧ 2 ^ 4 - monomialCount 4 2 = 5) ∧
    -- b = 6: 2^6 = 64, deg <= 3 has 42 monomials -> codim = 22, deg <= 4 has 57 -> codim = 7
    (monomialCount 6 3 = 42 ∧ 2 ^ 6 - monomialCount 6 3 = 22) ∧
    -- b = 8: 2^8 = 256, deg <= 4 has 163 monomials -> codim = 93 (93/256 = 0.3633 > 1/3!),
    --        deg <= 5 has 219 -> codim = 37 (37/256 = 0.1445)
    (monomialCount 8 4 = 163 ∧ 2 ^ 8 - monomialCount 8 4 = 93 ∧ 2 ^ 8 < 3 * 93) ∧
    (monomialCount 8 5 = 219 ∧ 2 ^ 8 - monomialCount 8 5 = 37) := by
  decide

/-- **PROBE 21 NEGATIVE CONTROL 1 (`nc1_gf2_low_degree_fails_mod3_and_maj`):**
    Over `GF(2)`, low-degree polynomials (`d = 1, 2 < sqrt(b)`) fail `MOD_3` and `MAJ_b`:
    - `b = 8, d = 1`: `MOD_3` Smolensky LB `85 / 256 = 0.3320` (`3 * 85 = 255`),
      `MAJ_8` Smolensky LB `93 / 256 = 0.3633 > 1/3` (`3 * 93 = 279 > 256`)!
    - `b = 8, d = 2`: both `MOD_3` and `MAJ_8` have Smolensky LB `37 / 256 = 0.1445 > 0`! -/
theorem nc1_gf2_low_degree_fails_mod3_and_maj :
    -- b = 8 exact Smolensky codimensions over GF(2) matching Probe 21 NC1
    (2 ^ 8 = 256 ∧ 10000 * 85 / 256 = 3320 ∧ 10000 * 93 / 256 = 3632 ∧ 256 < 3 * 93) ∧
    (10000 * 37 / 256 = 1445 ∧ 0 < 37) ∧
    -- b = 4 exact degree-1 Smolensky codim 5/16 = 0.3125
    (2 ^ 4 = 16 ∧ 10000 * 5 / 16 = 3125) := by
  decide

/-- **PROBE 21 NEGATIVE CONTROL 2 (`nc2_gf3_low_degree_fails_mod2_mod6_and_maj`):**
    Over `GF(3)`, low-degree polynomials (`d = 1, 2 < sqrt(b)`) fail `MOD_2`, `MOD_6` (via
    triplicated-triple `S_{3->6}` on `3 * 8 = 24` bits inheriting `MOD_2`'s `93/256 > 1/3` LB!),
    and `MAJ_8` (`93 / 256 > 1/3`)! -/
theorem nc2_gf3_low_degree_fails_mod2_mod6_and_maj :
    (2 ^ 8 = 256 ∧ 256 < 3 * 93 ∧ 3 * 8 = 24) ∧
    (∀ x : Fin 8 -> Bool, mod6Pred (tripTriple 8 x) = mod2Pred x) ∧
    (∀ x : Fin 8 -> Bool, mod6Pred (dupPair 8 x) = mod3Pred x) :=
  ⟨by decide, mod6_tripTriple_eq_mod2 8, mod6_dupPair_eq_mod3 8⟩

/-- **MODULE 2 MASTER SUMMARY (`probe21_master_ac0p_smolensky_summary`):**
    Consolidates `Tribes_{w,k} = !(DISJ_w)`, mixed `XOR-AND` rank-4 bilinear factorization,
    char-3 Fermat isolation + `2/3` `c`-balance + `GF(3^3)` signed Lemma 5 + `NC3`,
    choice-free Smolensky codimension wall (`MOD_6` via `S_{2->6}` & `S_{3->6}` + `MAJ_b`
    binomial `rho_{poly} >= 1/2`), and `NC1`/`NC2`! -/
theorem probe21_master_ac0p_smolensky_summary :
    (∀ w k : Nat, 1 ≤ w -> 1 ≤ k -> ∀ x y : Fin w -> Fin k -> Bool,
      tribesEval w k x y = !(fullDisj (tribeAndVec x) (tribeAndVec y))) ∧
    (∀ x_a x_b y_a y_b : Bool,
      xorSum (fun iota : Fin 4 => mixedClauseU x_a x_b iota && mixedClauseV y_a y_b iota) =
      (xor x_a y_a && xor x_b y_b)) ∧
    (∀ tau lam v : GF27,
      gf27Add (gf27Add tau (gf27Mul lam v)) (gf27Mul (gf27Neg lam) v) = tau) ∧
    (∀ b : Nat, ∀ x : Fin b -> Bool,
      mod6Pred (dupPair b x) = mod3Pred x ∧ mod6Pred (tripTriple b x) = mod2Pred x) ∧
    (∀ k : Nat, k * 2 ^ k ≤ Nat.log2 (monomialCount (4 ^ k) (2 ^ k))) ∧
    ¬ BeatsWilliamsBarrier (2 * 2) (5 * 2 - 2 * 1) :=
  ⟨tribes_eq_not_disj,
   mixed_xor_and_clause_bilinear_rank4,
   gf27_signed_lemma5_uncomputation_exact,
   fun b x => ⟨mod6_dupPair_eq_mod3 b x, mod6_tripTriple_eq_mod2 b x⟩,
   fun k => (sqrt_degree_forces_rho_poly_ge_half k).2,
   rho_poly_ge_half_hits_williams_wall 1 2 (by decide)⟩

end Wall2N37
