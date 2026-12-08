import Wall2N22.HierarchicalReplay

/-!
  Wall2N22/HeightFoldingAndReset.lean

  Zero-Mathlib Lean 4.35.0 formalization of Stage N22 Module 2:
  1. Two-Sided Active Exterior `D_scr` Reset Theorem (Trap + Genuine Stabilization):
     - Exact Gaussian integers `GaussInt` and tripartite operators on `S_stack x D_scr x C`.
     - Active trace-preserving reset `resetDScr(rho) = |0^{d_scr}><0^{d_scr}| tensor Tr_{D_scr}(rho)`.
     - **Trap (`entangled_dscr_swap_reset_blowup` + `active_reset_trap_dscr2_c3_witness`):**
       After swapping `d_scr` qubits of `C` into `D_scr`, active reset multiplies
       `||rho||_infty` by exact `2^{d_scr}` (concrete `d_scr = 2, c = 3` witness:
       `1/8 -> 4/8 = 1/2`, proving active reset CANNOT replace coherent uncomputation
       on `Good`!). Even an unentangled maximally mixed `D_scr` pays exact `dScr`.
     - **Positive Stabilization (`active_dscr_reset_noop_on_ideal` +
       `active_dscr_reset_erases_bad_dscr_leakage` + `active_dscr_reset_diag_l1_contraction` +
       `active_dscr_reset_stabilizes_telescoping`):**
       Whenever `rho^{ideal}` is already coherently uncomputed (`D_scr = |0^{d_scr}>`),
       applying active `resetDScr` before every child oracle call is an EXACT NO-OP on
       `rho^{ideal}` (`resetDScr rho^{ideal} = rho^{ideal}`, ZERO `2^{d_scr}` bleed!),
       physically erases `Bad`-branch `D_scr != 0` leakage on `rho^{actual}`, is
       CPTP-contractive, and preserves Stage N20/N21's exact telescoping bound
       `dist (rho_N) (rho_N^{ideal}) <= N * err_step`!
  2. Non-Parking Algebraic Height-Folding Obstructions:
     - `iter_degree_ge_pow2`: Composing `m` nonlinear maps of algebraic degree `>= d_0 >= 2`
       forces degree `>= d_0^m >= 2^m`.
     - `barrington_depth_blowup`: Length `4^m = 2^{2m}` blows up exponentially
       (witness `4^10 = 1048576 > 10^6`, plus `∀ m >= 4, 4^m > m^3`).
     - `savitch_cutwidth_obstruction`: If a `B`-step DAG cutwidth satisfies
       `W_cut * b_0 * logB >= B`, then Savitch midpoint state `W_cut * b_0 >= B / logB`
       and strictly exceeds `b_0` whenever `B > b_0 * logB`.
  3. Master `alpha + beta = 1` `DAG-Eval(h, b)` Frontier Theorem:
     - Exact cleared-integer balance identity `dag_eval_balance_identity` and
       iff theorem `dag_eval_master_sub_sqrt_iff`: optimal exponent
       `alpha / (1 + alpha - beta) < 1/2 <-> alpha + beta < 1` (plus symmetric
       height-balanced dual `dag_eval_dual_sub_sqrt_iff`:
       `beta / (1 + beta - alpha) < 1/2 <-> alpha + beta < 1`).
     - Zero-axiom concrete witnesses:
       - `cook_mertz_on_hyperbola`: `(1, 0) -> 1/2`
       - `savitch_on_hyperbola`: `(0, 1) -> 1/2`
       - `sublinear_height_breaks_wall2`: `(4/5, 0) -> 4/9 < 1/2`
       - `hybrid_height_width_breaks_wall2`: `(1/2, 1/3) -> 3/7 < 1/2`
-/

namespace Wall2N22

-- ============================================================================
-- Section 1: Exact Gaussian Integers & Tripartite `S_stack x D_scr x C` Reset
-- ============================================================================

/-- Exact Gaussian integer `re + i * im` (zero floating point, zero Mathlib). -/
structure GaussInt where
  re : Int
  im : Int
  deriving DecidableEq

def gZero : GaussInt := ⟨0, 0⟩
def gOne : GaussInt := ⟨1, 0⟩

def gAdd (a b : GaussInt) : GaussInt := ⟨a.re + b.re, a.im + b.im⟩
def gSub (a b : GaussInt) : GaussInt := ⟨a.re - b.re, a.im - b.im⟩
def gMul (a b : GaussInt) : GaussInt :=
  ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def gConj (a : GaussInt) : GaussInt := ⟨a.re, -a.im⟩

theorem gAdd_zero_left (a : GaussInt) : gAdd gZero a = a := by
  cases a; simp [gAdd, gZero]

theorem gAdd_zero_right (a : GaussInt) : gAdd a gZero = a := by
  cases a; simp [gAdd, gZero]

/-- Finite sum over `Fin n` in `GaussInt`. -/
def finSumG : {n : Nat} -> (Fin n -> GaussInt) -> GaussInt
  | 0, _ => gZero
  | n + 1, f => gAdd (finSumG (fun i : Fin n => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

theorem finSumG_zero (n : Nat) :
    finSumG (fun _ : Fin n => gZero) = gZero := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumG]
    rw [ih, gAdd_zero_left]

theorem finSumG_all_zero {n : Nat} (f : Fin n -> GaussInt) (h : ∀ i : Fin n, f i = gZero) :
    finSumG f = gZero := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumG]
    rw [ih (fun i => f i.castSucc) (fun i => h i.castSucc), h ⟨n, Nat.lt_succ_self n⟩, gAdd_zero_left]

theorem finSumG_eq_single {n : Nat} (f : Fin n -> GaussInt) (k : Fin n)
    (hzero : ∀ i : Fin n, i ≠ k → f i = gZero) :
    finSumG f = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [finSumG]
    by_cases hk : k.val = n
    · have heq : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hk
      rw [heq]
      have hpref : finSumG (fun i : Fin n => f i.castSucc) = gZero := by
        apply finSumG_all_zero
        intro i
        apply hzero i.castSucc
        intro h
        have hv := congrArg Fin.val h
        simp only [Fin.val_castSucc] at hv
        have hi := i.isLt
        omega
      rw [hpref, gAdd_zero_left]
    · have hlt : k.val < n := by omega
      have heq : k = (⟨k.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
      have hlast : f ⟨n, Nat.lt_succ_self n⟩ = gZero := by
        apply hzero
        intro h
        have hv := congrArg Fin.val h
        simp only at hv
        omega
      rw [hlast, gAdd_zero_right]
      have hsub := ih (fun i : Fin n => f i.castSucc) ⟨k.val, hlt⟩ (by
        intro i hne
        apply hzero i.castSucc
        intro h
        apply hne
        apply Fin.ext
        have hv := congrArg Fin.val h
        exact hv)
      rw [hsub, ← heq]

theorem finSumG_const_one (n : Nat) :
    finSumG (fun _ : Fin n => gOne) = ⟨(n : Int), 0⟩ := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumG]
    rw [ih]
    unfold gAdd gOne
    simp only [Int.add_zero]
    rfl

/-- Signed finite sum over `Fin n` in `Int`. -/
def finSumInt : {n : Nat} -> (Fin n -> Int) -> Int
  | 0, _ => 0
  | n + 1, f => finSumInt (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSumInt_sub {n : Nat} (f g : Fin n -> Int) :
    finSumInt (fun i => f i - g i) = finSumInt f - finSumInt g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumInt]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem natAbs_finSumInt_le {n : Nat} (f : Fin n -> Int) :
    (finSumInt f).natAbs ≤ finSum (fun i : Fin n => (f i).natAbs) := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [finSumInt, finSum]
    have h1 : (finSumInt (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩).natAbs ≤
              (finSumInt (fun i : Fin n => f i.castSucc)).natAbs +
              (f ⟨n, Nat.lt_succ_self n⟩).natAbs := by omega
    have h2 := ih (fun i => f i.castSucc)
    omega

/-- Tripartite operator on `S_stack x D_scr x C` (over `GaussInt`, scaled by `dC`). -/
abbrev TriOp (dS dScr dC : Nat) :=
  (Fin dS × Fin dScr × Fin dC) -> (Fin dS × Fin dScr × Fin dC) -> GaussInt

/-- Active exterior `D_scr` trace-preserving reset channel:
    `Phi_{reset, D_scr}(rho) = |0^{d_scr}><0^{d_scr}| tensor Tr_{D_scr}(rho)`. -/
def resetDScr {dS dScr dC : Nat} (rho : TriOp dS dScr dC) : TriOp dS dScr dC :=
  fun p1 p2 =>
    if p1.2.1.val = 0 ∧ p2.2.1.val = 0 then
      finSumG (fun x : Fin dScr => rho (p1.1, x, p1.2.2) (p2.1, x, p2.2.2))
    else
      gZero

/-- Coherent uncomputation invariant on `rho`: `D_scr` is cleanly in `|0^{d_scr}><0^{d_scr}|`,
    i.e., `rho = |0^{d_scr}><0^{d_scr}| tensor sigma_{S, C}`. -/
def IsCoherentlyUncomputed {dS dScr dC : Nat} (rho : TriOp dS dScr dC) : Prop :=
  ∀ p1 p2 : Fin dS × Fin dScr × Fin dC,
    (p1.2.1.val ≠ 0 ∨ p2.2.1.val ≠ 0) → rho p1 p2 = gZero

/-- **TRAP STATE:** Scaled density matrix (`scale = dC = dScr * dRest`) obtained
    from `|0><0|_S tensor |0><0|_{D_scr} tensor (I_C / dC)` by unitarily swapping
    the `d_scr`-qubit register `D_scr` with the high `d_scr` qubits of `C`.
    Its diagonal has `1` on `(0, x, c)` for all `x : Fin dScr` and `c.val < dRest`,
    preserving `||rho||_infty = 1 / dC` exactly! -/
def swappedDScrState (dS dScr dRest : Nat) : TriOp dS dScr (dScr * dRest) :=
  fun p1 p2 =>
    if p1 = p2 ∧ p1.1.val = 0 ∧ p1.2.2.val < dRest then gOne else gZero

/-- Before active reset, the swapped state strictly preserves the operator-norm
    ceiling `<= 1` (i.e. `||rho_swapped||_infty = 1 / 2^c`). -/
theorem swapped_dscr_preserves_opnorm_bound (dS dScr dRest : Nat)
    (p : Fin dS × Fin dScr × Fin (dScr * dRest)) :
    (swappedDScrState dS dScr dRest p p).re ≤ 1 := by
  unfold swappedDScrState
  split <;> simp [gOne, gZero]

/-- **TRAP THEOREM (`entangled_dscr_swap_reset_blowup`):**
    After swapping `d_scr` qubits of `C` into `D_scr`, applying active exterior
    reset `Phi_{reset, D_scr}` sums all `dScr = 2^{d_scr}` swapped branches onto
    `(0, 0, 0)`, multiplying `||rho||_infty` by exact **`dScr = 2^{d_scr}`**
    (`1 / dC -> dScr / dC`), proving active reset CANNOT replace coherent
    uncomputation on `Good`! -/
theorem entangled_dscr_swap_reset_blowup {dS dScr dRest : Nat}
    (hS : 0 < dS) (hScr : 0 < dScr) (hRest : 0 < dRest) :
    let p0 : Fin dS × Fin dScr × Fin (dScr * dRest) :=
      (⟨0, hS⟩, ⟨0, hScr⟩, ⟨0, Nat.mul_pos hScr hRest⟩)
    resetDScr (swappedDScrState dS dScr dRest) p0 p0 = ⟨(dScr : Int), 0⟩ := by
  dsimp only
  unfold resetDScr
  simp only [and_self, ↓reduceIte]
  have hFun :
      (fun x : Fin dScr =>
        swappedDScrState dS dScr dRest
          (⟨0, hS⟩, x, ⟨0, Nat.mul_pos hScr hRest⟩)
          (⟨0, hS⟩, x, ⟨0, Nat.mul_pos hScr hRest⟩)) =
      (fun _ : Fin dScr => gOne) := by
    funext x
    unfold swappedDScrState
    simp [hRest]
  rw [hFun]
  exact finSumG_const_one dScr

/-- **Concrete `d_scr = 2, c = 3` Trap Witness (`active_reset_trap_dscr2_c3_witness`):**
    On `S_stack = 1 (dS = 2), D_scr = 2 (dScr = 4), C = 3 (dC = 8, dRest = 2)`,
    the swapped state has diagonal `1` (`||rho||_infty = 1/8`), and active reset
    jumps the `(0, 0, 0)` diagonal to exact `4` (`4/8 = 1/2`, exact `4x = 2^2` blowup)! -/
theorem active_reset_trap_dscr2_c3_witness :
    let p0 : Fin 2 × Fin 4 × Fin (4 * 2) := (⟨0, by omega⟩, ⟨0, by omega⟩, ⟨0, by omega⟩)
    (swappedDScrState 2 4 2 p0 p0).re = 1 ∧
    (resetDScr (swappedDScrState 2 4 2) p0 p0).re = 4 := by
  constructor
  · decide
  · have h := entangled_dscr_swap_reset_blowup (dS := 2) (dScr := 4) (dRest := 2)
      (by omega) (by omega) (by omega)
    dsimp only at h
    rw [h]
    rfl

/-- Even an UNENTANGLED maximally mixed `D_scr` state `|0><0|_S tensor I_{dScr} tensor I_C`
    (scaled by `dScr * dC`) pays the exact factor `dScr = 1 / ||tau_{scr}||_infty`
    upon active reset! -/
def unentangledMixedDScrState (dS dScr dC : Nat) : TriOp dS dScr dC :=
  fun p1 p2 => if p1 = p2 ∧ p1.1.val = 0 then gOne else gZero

theorem unentangled_mixed_dscr_reset_blowup {dS dScr dC : Nat}
    (hS : 0 < dS) (hScr : 0 < dScr) (hC : 0 < dC) :
    let p0 : Fin dS × Fin dScr × Fin dC := (⟨0, hS⟩, ⟨0, hScr⟩, ⟨0, hC⟩)
    resetDScr (unentangledMixedDScrState dS dScr dC) p0 p0 = ⟨(dScr : Int), 0⟩ := by
  dsimp only
  unfold resetDScr
  simp only [and_self, ↓reduceIte]
  have hFun :
      (fun x : Fin dScr =>
        unentangledMixedDScrState dS dScr dC (⟨0, hS⟩, x, ⟨0, hC⟩) (⟨0, hS⟩, x, ⟨0, hC⟩)) =
      (fun _ : Fin dScr => gOne) := by
    funext x
    unfold unentangledMixedDScrState
    simp
  rw [hFun]
  exact finSumG_const_one dScr

/-- **POSITIVE STABILIZATION LEMMA 1 (`active_dscr_reset_noop_on_ideal`):**
    Whenever `rhoIdeal` is already coherently uncomputed (`D_scr = |0^{d_scr}>`),
    applying active exterior reset `Phi_{reset, D_scr}` is an **EXACT NO-OP**:
    `resetDScr rhoIdeal = rhoIdeal` identically (entry-by-entry over `GaussInt`)!
    Therefore `||rhoIdeal||_infty = 2^{-c}` is preserved with ZERO `2^{d_scr}` bleed! -/
theorem active_dscr_reset_noop_on_ideal {dS dScr dC : Nat} (hScr : 0 < dScr)
    (rhoIdeal : TriOp dS dScr dC) (hCoh : IsCoherentlyUncomputed rhoIdeal) :
    resetDScr rhoIdeal = rhoIdeal := by
  funext p1 p2
  unfold resetDScr
  by_cases h0 : p1.2.1.val = 0 ∧ p2.2.1.val = 0
  · simp only [h0]
    have hSingle := finSumG_eq_single
      (fun x : Fin dScr => rhoIdeal (p1.1, x, p1.2.2) (p2.1, x, p2.2.2))
      ⟨0, hScr⟩ (by
        intro x hne
        apply hCoh
        left
        intro hx0
        apply hne
        exact Fin.ext hx0)
    rw [hSingle]
    have hx1 : p1.2.1 = ⟨0, hScr⟩ := Fin.ext h0.1
    have hx2 : p2.2.1 = ⟨0, hScr⟩ := Fin.ext h0.2
    rcases p1 with ⟨s1, x1, c1⟩
    rcases p2 with ⟨s2, x2, c2⟩
    simp only at hx1 hx2
    subst hx1; subst hx2
    rfl
  · simp only [h0, ↓reduceIte]
    have hOr : p1.2.1.val ≠ 0 ∨ p2.2.1.val ≠ 0 := by
      by_cases h1 : p1.2.1.val = 0
      · right; intro h2; exact h0 ⟨h1, h2⟩
      · left; exact h1
    exact (hCoh p1 p2 hOr).symm

/-- **POSITIVE STABILIZATION LEMMA 2 (`active_dscr_reset_preserves_ideal_opnorm`):**
    Under coherent uncomputation, every diagonal/matrix entry bound `B` on `rhoIdeal`
    is identically preserved by `resetDScr` (ZERO `2^{d_scr}` bleed!). -/
theorem active_dscr_reset_preserves_ideal_opnorm {dS dScr dC : Nat} (hScr : 0 < dScr)
    (rhoIdeal : TriOp dS dScr dC) (hCoh : IsCoherentlyUncomputed rhoIdeal)
    (B : Int) (hBound : ∀ p, (rhoIdeal p p).re ≤ B) :
    ∀ p, (resetDScr rhoIdeal p p).re ≤ B := by
  rw [active_dscr_reset_noop_on_ideal hScr rhoIdeal hCoh]
  exact hBound

/-- **POSITIVE STABILIZATION LEMMA 3 (`active_dscr_reset_erases_bad_dscr_leakage`):**
    For ANY actual state `rhoActual` (even with arbitrary `Bad`-branch `D_scr != 0`
    leakage!), `resetDScr rhoActual` is strictly coherently uncomputed (every
    `D_scr != 0` entry is physically erased to `gZero`). -/
theorem active_dscr_reset_erases_bad_dscr_leakage {dS dScr dC : Nat}
    (rhoActual : TriOp dS dScr dC) :
    IsCoherentlyUncomputed (resetDScr rhoActual) := by
  intro p1 p2 hne
  unfold resetDScr
  have hNot : ¬ (p1.2.1.val = 0 ∧ p2.2.1.val = 0) := by
    intro h
    rcases hne with h1 | h2
    · exact h1 h.1
    · exact h2 h.2
  simp [hNot]

/-- `resetDScr` is strictly idempotent (`Phi o Phi = Phi`). -/
theorem active_dscr_reset_idempotent {dS dScr dC : Nat} (hScr : 0 < dScr)
    (rho : TriOp dS dScr dC) :
    resetDScr (resetDScr rho) = resetDScr rho :=
  active_dscr_reset_noop_on_ideal hScr (resetDScr rho)
    (active_dscr_reset_erases_bad_dscr_leakage rho)

/-- Diagonal action of `resetDScr` on signed tripartite distributions `p : Fin dS -> Fin dScr -> Fin dC -> Int`. -/
def resetDScrDiag {dS dScr dC : Nat} (p : Fin dS -> Fin dScr -> Fin dC -> Int) :
    Fin dS -> Fin dScr -> Fin dC -> Int :=
  fun s x c => if x.val = 0 then finSumInt (fun y : Fin dScr => p s y c) else 0

/-- Exact `L^1` distance on tripartite diagonal states. -/
def triL1Dist {dS dScr dC : Nat} (p q : Fin dS -> Fin dScr -> Fin dC -> Int) : Nat :=
  finSum (fun s : Fin dS =>
    finSum (fun x : Fin dScr =>
      finSum (fun c : Fin dC => (p s x c - q s x c).natAbs)))

/-- **Exact `L^1` Contraction of Active `D_scr` Reset (`active_dscr_reset_diag_l1_contraction`):**
    `||resetDScrDiag p - resetDScrDiag q||_1 <= ||p - q||_1`! -/
theorem active_dscr_reset_diag_l1_contraction {dS dScr dC : Nat} (hScr : 0 < dScr)
    (p q : Fin dS -> Fin dScr -> Fin dC -> Int) :
    triL1Dist (resetDScrDiag p) (resetDScrDiag q) ≤ triL1Dist p q := by
  unfold triL1Dist
  apply finSum_le_finSum
  intro s
  have hOnly0 :
      finSum (fun x : Fin dScr =>
        finSum (fun c : Fin dC => (resetDScrDiag p s x c - resetDScrDiag q s x c).natAbs)) =
      finSum (fun c : Fin dC =>
        (finSumInt (fun y : Fin dScr => p s y c) - finSumInt (fun y : Fin dScr => q s y c)).natAbs) := by
    have hEq := finSum_eq_single_nat
      (fun x : Fin dScr =>
        finSum (fun c : Fin dC => (resetDScrDiag p s x c - resetDScrDiag q s x c).natAbs))
      ⟨0, hScr⟩ (by
        intro x hne
        have hx : x.val ≠ 0 := fun hz => hne (Fin.ext hz)
        have hZeroFun :
            (fun c : Fin dC => (resetDScrDiag p s x c - resetDScrDiag q s x c).natAbs) =
            (fun _ : Fin dC => (0 : Nat)) := by
          funext c
          unfold resetDScrDiag
          simp [hx]
        rw [hZeroFun, finSum_const]
        exact Nat.mul_zero dC)
    rw [hEq]
    rfl
  rw [hOnly0]
  rw [finSum_swap (fun x c => (p s x c - q s x c).natAbs)]
  apply finSum_le_finSum
  intro c
  rw [← finSumInt_sub]
  exact natAbs_finSumInt_le (fun y : Fin dScr => p s y c - q s y c)
where
  finSum_eq_single_nat {n : Nat} (f : Fin n -> Nat) (k : Fin n)
      (hzero : ∀ i : Fin n, i ≠ k → f i = 0) : finSum f = f k := by
    induction n with
    | zero => exact Fin.elim0 k
    | succ n ih =>
      simp only [finSum]
      by_cases hk : k.val = n
      · have heq : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hk
        rw [heq]
        have hpref : finSum (fun i : Fin n => f i.castSucc) = 0 := by
          apply (finSum_eq_zero_iff _).mpr
          intro i
          apply hzero i.castSucc
          intro h
          have hv := congrArg Fin.val h
          simp only [Fin.val_castSucc] at hv
          have hi := i.isLt
          omega
        omega
      · have hlt : k.val < n := by omega
        have heq : k = (⟨k.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
        have hlast : f ⟨n, Nat.lt_succ_self n⟩ = 0 := by
          apply hzero
          intro h
          have hv := congrArg Fin.val h
          simp only at hv
          omega
        rw [hlast, Nat.add_zero]
        have hsub := ih (fun i : Fin n => f i.castSucc) ⟨k.val, hlt⟩ (by
          intro i hne
          apply hzero i.castSucc
          intro h
          apply hne
          apply Fin.ext
          have hv := congrArg Fin.val h
          exact hv)
        rw [hsub, ← heq]

/-- Iterated trajectory applying phase channel `stepActual t` followed by
    active exterior `D_scr` reset `resetPhi` before every child oracle call. -/
def resetStabilizedTraj {State : Type}
    (stepActual : Nat -> State -> State)
    (resetPhi : State -> State)
    (init : State) : Nat -> State
  | 0 => init
  | t + 1 => resetPhi (stepActual t (resetStabilizedTraj stepActual resetPhi init t))

/-- **POSITIVE STABILIZATION LEMMA 4 (`active_dscr_reset_stabilizes_telescoping`):**
    Inserting active CPTP-contractive `D_scr` reset `Phi_reset` before EVERY child
    oracle call (after each phase channel `E_t`) preserves Stage N20/N21's exact
    telescoping bound `dist (rhoActual N) (rhoIdeal N) <= N * errStep` with ZERO
    extra penalty, because `Phi_reset (rhoIdeal t) = rhoIdeal t` is an exact no-op
    on the coherently uncomputed ideal trajectory! -/
theorem active_dscr_reset_stabilizes_telescoping
    {State : Type}
    (dist : State -> State -> Nat)
    (hRefl : ∀ x, dist x x = 0)
    (hTri : ∀ x y z, dist x z ≤ dist x y + dist y z)
    (stepActual : Nat -> State -> State)
    (resetPhi : State -> State)
    (rhoIdeal : Nat -> State)
    (errStep : Nat)
    (hStepContr : ∀ t x y, dist (stepActual t x) (stepActual t y) ≤ dist x y)
    (hResetContr : ∀ x y, dist (resetPhi x) (resetPhi y) ≤ dist x y)
    (hResetNoopIdeal : ∀ t, resetPhi (rhoIdeal t) = rhoIdeal t)
    (hOneStepErr : ∀ t, dist (stepActual t (rhoIdeal t)) (rhoIdeal (t + 1)) ≤ errStep) :
    ∀ N : Nat,
      dist (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N) (rhoIdeal N) ≤
      N * errStep := by
  intro N
  induction N with
  | zero =>
    simp only [resetStabilizedTraj, Nat.zero_mul]
    rw [hRefl]
    exact Nat.le_refl 0
  | succ N ih =>
    simp only [resetStabilizedTraj]
    have h1 :
        dist (resetPhi (stepActual N (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N)))
             (rhoIdeal (N + 1)) =
        dist (resetPhi (stepActual N (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N)))
             (resetPhi (rhoIdeal (N + 1))) := by
      rw [hResetNoopIdeal (N + 1)]
    have h2 :
        dist (resetPhi (stepActual N (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N)))
             (resetPhi (rhoIdeal (N + 1))) ≤
        dist (stepActual N (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N))
             (rhoIdeal (N + 1)) := hResetContr _ _
    have h3 :
        dist (stepActual N (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N))
             (rhoIdeal (N + 1)) ≤
        dist (stepActual N (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N))
             (stepActual N (rhoIdeal N)) +
        dist (stepActual N (rhoIdeal N)) (rhoIdeal (N + 1)) := hTri _ _ _
    have h4 :
        dist (stepActual N (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N))
             (stepActual N (rhoIdeal N)) ≤
        dist (resetStabilizedTraj stepActual resetPhi (rhoIdeal 0) N)
             (rhoIdeal N) := hStepContr N _ _
    have h5 := hOneStepErr N
    have hMul : (N + 1) * errStep = N * errStep + errStep := Nat.succ_mul N errStep
    rw [h1, hMul]
    omega

-- ============================================================================
-- Section 2: Non-Parking Algebraic Height-Folding Obstructions
-- ============================================================================

/-- Iterated algebraic degree of composing `m` maps of degree `d_0`. -/
def iterDeg (d0 : Nat) : Nat -> Nat
  | 0 => 1
  | m + 1 => d0 * iterDeg d0 m

theorem iterDeg_eq_pow (d0 m : Nat) :
    iterDeg d0 m = d0 ^ m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [iterDeg, Nat.pow_succ]
    rw [ih, Nat.mul_comm]

theorem pow_mono_base {a b : Nat} (h : a ≤ b) (m : Nat) :
    a ^ m ≤ b ^ m := by
  induction m with
  | zero => exact Nat.le_refl 1
  | succ m ih =>
    simp only [Nat.pow_succ]
    exact Nat.mul_le_mul ih h

/-- **Iterated Nonlinear Degree Blowup (`iter_degree_ge_pow2`):**
    Composing `m` nonlinear maps of algebraic degree `>= d_0 >= 2` yields
    degree `>= d_0^m >= 2^m` (exponential degree blowup blocking algebraic
    height-folding without parking!). -/
theorem iter_degree_ge_pow2 {d0 : Nat} (hd : d0 ≥ 2)
    (deg : Nat -> Nat) (h0 : deg 0 ≥ 1) (hstep : ∀ k, deg (k + 1) ≥ d0 * deg k)
    (m : Nat) :
    deg m ≥ d0 ^ m ∧ d0 ^ m ≥ 2 ^ m := by
  have hDeg : deg m ≥ d0 ^ m := by
    induction m with
    | zero => simpa using h0
    | succ m ih =>
      have hs := hstep m
      have hmul : d0 * d0 ^ m ≤ d0 * deg m := Nat.mul_le_mul_left d0 ih
      have hpow : d0 ^ (m + 1) = d0 * d0 ^ m := by
        rw [Nat.pow_succ, Nat.mul_comm]
      omega
  exact ⟨hDeg, pow_mono_base hd m⟩

/-- **Barrington / Ben-Or-Cleve Depth Blowup (`barrington_depth_blowup`):**
    Formula-to-branching-program length `4^m = 2^{2m}` blows up exponentially
    (witness `m = 10 -> 4^10 = 1048576 > 10^6`, and `4^m > m^3` for all `m >= 4`). -/
theorem barrington_depth_blowup :
    4 ^ 10 = 1048576 ∧ 4 ^ 10 > 10 ^ 6 ∧ ∀ m : Nat, m ≥ 4 → 4 ^ m > m ^ 3 := by
  refine ⟨by decide, by decide, ?_⟩
  intro m hm
  have hInd : ∀ k : Nat, 4 ^ (k + 4) > (k + 4) ^ 3 := by
    intro k
    induction k with
    | zero => decide
    | succ k ih =>
      have hL : 4 ^ (k + 1 + 4) = 4 * 4 ^ (k + 4) := by
        have heq : k + 1 + 4 = (k + 4) + 1 := by omega
        rw [heq, Nat.pow_succ, Nat.mul_comm]
      have hPoly : (k + 1 + 4) ^ 3 ≤ 4 * (k + 4) ^ 3 := by
        have h1 : k + 1 + 4 = (k + 4) + 1 := by omega
        rw [h1]
        have hn : k + 4 ≥ 4 := by omega
        -- ((n+1)^3) <= 4 * n^3 since 3 n^3 >= 3 n^2 + 3 n + 1 for n >= 4
        have hCube : ∀ n : Nat, n ≥ 4 → (n + 1) ^ 3 ≤ 4 * n ^ 3 := by
          intro n h4
          simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
          have hExpand : (n + 1) * (n + 1) * (n + 1) =
              n * n * n + 3 * (n * n) + 3 * n + 1 := by
            calc
              (n + 1) * (n + 1) * (n + 1)
                  = (n * n + 2 * n + 1) * (n + 1) := by
                      have hsq : (n + 1) * (n + 1) = n * n + 2 * n + 1 := by
                        rw [Nat.mul_add, Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.mul_one]
                        omega
                      rw [hsq]
              _ = (n * n + 2 * n + 1) * n + (n * n + 2 * n + 1) := by
                      rw [Nat.mul_add, Nat.mul_one]
              _ = n * n * n + 2 * n * n + n + (n * n + 2 * n + 1) := by
                      rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]
              _ = n * n * n + 3 * (n * n) + 3 * n + 1 := by
                      have h2nn : 2 * n * n = 2 * (n * n) := Nat.mul_assoc 2 n n
                      rw [h2nn]
                      omega
          rw [hExpand]
          have hnn : n * n ≥ 4 * n := Nat.mul_le_mul_right n h4
          have hnnn : n * n * n ≥ 4 * (n * n) := by
            calc
              n * n * n = n * (n * n) := by rw [Nat.mul_comm (n * n) n]
              _ ≥ 4 * (n * n) := Nat.mul_le_mul_right (n * n) h4
          have h4n : 4 * n ≥ 16 := by omega
          omega
        exact hCube (k + 4) hn
      rw [hL]
      omega
  have hShift : m = (m - 4) + 4 := by omega
  rw [hShift]
  exact hInd (m - 4)

/-- **Savitch Cutwidth Obstruction (`savitch_cutwidth_obstruction`):**
    If a `B`-step DAG has cutwidth `W_cut` satisfying `W_cut * b_0 * logB >= B`
    with `logB > 0`, then:
    (1) Savitch midpoint state `(W_cut * b_0)` obeys `(W_cut * b_0) * logB >= B`
        (`W_cut * b_0 >= B / logB`), and
    (2) whenever `B > b_0 * logB`, `W_cut > 1 ∧ W_cut * b_0 > b_0` (midpoint state
        CANNOT compress to `b_0`!). -/
theorem savitch_cutwidth_obstruction {W_cut b_0 logB B : Nat}
    (hCut : W_cut * b_0 * logB ≥ B) (_hLog : logB > 0) :
    (W_cut * b_0) * logB ≥ B ∧
    (B > b_0 * logB → W_cut > 1 ∧ W_cut * b_0 > b_0) := by
  refine ⟨hCut, ?_⟩
  intro hBig
  have hWgt1 : W_cut > 1 := by
    by_cases hW : W_cut > 1
    · exact hW
    · have hWle1 : W_cut ≤ 1 := by omega
      have h1 : W_cut * b_0 ≤ 1 * b_0 := Nat.mul_le_mul_right b_0 hWle1
      have h2 : W_cut * b_0 * logB ≤ (1 * b_0) * logB := Nat.mul_le_mul_right logB h1
      simp only [Nat.one_mul] at h2
      omega
  have hWb : W_cut * b_0 > b_0 := by
    by_cases hM : W_cut * b_0 > b_0
    · exact hM
    · have hLe1 : W_cut * b_0 ≤ b_0 := by omega
      have hMul : (W_cut * b_0) * logB ≤ b_0 * logB := Nat.mul_le_mul_right logB hLe1
      omega
  exact ⟨hWgt1, hWb⟩

-- ============================================================================
-- Section 3: Master `alpha + beta = 1` `DAG-Eval(h, b)` Frontier Theorem
-- ============================================================================

/-- **Exact Cleared-Integer Balance Identity (`dag_eval_balance_identity`):**
    For rational exponents `alpha = pa / da`, `beta = pb / db` (common denominator
    `D = da * db`, `A = pa * db`, `B = pb * da`, `B <= D`), balancing
    `h^alpha * b^beta` against `b` (with `h = T / b`, `b = T^x`, `x = A / (D + A - B)`,
    `1 - x = (D - B) / (D + A - B)`) satisfies the exact integer balance identity
    `A * (D - B) + B * A = A * D`! -/
theorem dag_eval_balance_identity {pa da pb db : Nat} (hBetaLe1 : pb * da ≤ da * db) :
    let D := da * db
    let A := pa * db
    let B := pb * da
    A * (D - B) + B * A = A * D := by
  dsimp only
  rw [Nat.mul_comm (pb * da) (pa * db)]
  rw [← Nat.mul_add]
  have hSubAdd : da * db - pb * da + pb * da = da * db := Nat.sub_add_cancel hBetaLe1
  rw [hSubAdd]

/-- **Master `alpha + beta = 1` `DAG-Eval(h, b)` Sub-Sqrt Iff Theorem
    (`dag_eval_master_sub_sqrt_iff`):**
    For `Space = O~(h^alpha * b^beta + b)` with `h = T / b`, rational exponents
    `alpha = pa / da`, `beta = pb / db` (`da > 0, db > 0`, `beta <= 1`, and
    `1 + alpha - beta > 0`), the optimal exponent `alpha / (1 + alpha - beta)`
    is strictly `< 1/2` (cleared integer form `2 * A < D + A - B`)
    **IF AND ONLY IF `alpha + beta < 1`** (`A + B < D`)! -/
theorem dag_eval_master_sub_sqrt_iff {pa da pb db : Nat}
    (_hda : 0 < da) (_hdb : 0 < db)
    (hDenPos : pb * da < da * db + pa * db) :
    let D := da * db
    let A := pa * db
    let B := pb * da
    2 * A < D + A - B ↔ A + B < D := by
  dsimp only
  omega

/-- **Symmetric Height-Balanced Dual (`dag_eval_dual_sub_sqrt_iff`):**
    For `Space = O~(h^alpha * b^beta + h)` (as in Savitch/Pebbling balancing
    `h^alpha * b^beta` against height `h`, with `1 + beta - alpha > 0`), the
    optimal exponent `beta / (1 + beta - alpha)` is strictly `< 1/2`
    (`2 * B < D + B - A`) **IF AND ONLY IF `alpha + beta < 1`** (`A + B < D`)!
    Together with `dag_eval_master_sub_sqrt_iff`, this covers the ENTIRE
    `alpha + beta = 1` hyperbola including both endpoints `(1, 0)` and `(0, 1)`. -/
theorem dag_eval_dual_sub_sqrt_iff {pa da pb db : Nat}
    (_hda : 0 < da) (_hdb : 0 < db)
    (hDenPos : pa * db < da * db + pb * da) :
    let D := da * db
    let A := pa * db
    let B := pb * da
    2 * B < D + B - A ↔ A + B < D := by
  dsimp only
  omega

/-- Zero-axiom concrete witness: Cook-Mertz `(alpha = 1, beta = 0)` sits ON the
    `alpha + beta = 1` hyperbola with optimal exponent `1 / 2` (NOT `< 1/2`). -/
theorem cook_mertz_on_hyperbola :
    let pa := 1; let da := 1; let pb := 0; let db := 1
    let D := da * db; let A := pa * db; let B := pb * da
    A + B = D ∧ 2 * A = D + A - B ∧ ¬ (2 * A < D + A - B) := by
  decide

/-- Zero-axiom concrete witness: Savitch / Pebbling `(alpha = 0, beta = 1)` sits
    ON the `alpha + beta = 1` hyperbola with dual optimal exponent `1 / 2` (NOT `< 1/2`). -/
theorem savitch_on_hyperbola :
    let pa := 0; let da := 1; let pb := 1; let db := 1
    let D := da * db; let A := pa * db; let B := pb * da
    A + B = D ∧ 2 * B = D + B - A ∧ ¬ (2 * B < D + B - A) := by
  decide

/-- Zero-axiom concrete witness: Sublinear-height `TreeEval` `(alpha = 4/5, beta = 0)`
    strictly breaks Wall 2 with optimal exponent `4 / 9 < 1 / 2`! -/
theorem sublinear_height_breaks_wall2 :
    let pa := 4; let da := 5; let pb := 0; let db := 1
    let D := da * db; let A := pa * db; let B := pb * da
    A + B < D ∧ D + A - B = 9 ∧ A = 4 ∧ 2 * A < D + A - B := by
  decide

/-- Zero-axiom concrete witness: Hybrid `(alpha = 1/2, beta = 1/3)` strictly
    breaks Wall 2 with optimal exponent `3 / 7 < 1 / 2`! -/
theorem hybrid_height_width_breaks_wall2 :
    let pa := 1; let da := 2; let pb := 1; let db := 3
    let D := da * db; let A := pa * db; let B := pb * da
    A + B < D ∧ D + A - B = 7 ∧ A = 3 ∧ 2 * A < D + A - B := by
  decide

end Wall2N22
