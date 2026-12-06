/-!
  Wall2N23/CompactDagAndBQSpace.lean

  Stage N23 (Module 1):
    1. Compact m-Node DAG-Eval vs TreeEval(h, b) Branching-Program Addressing Wall
       (XOR TreeEval sensitivity, surjective oracle-address lower bound, finite
        pigeonhole, and compact DAG log-addressing separation).
    2. Diagonal Collapse D^m, HPR (Feb 2026) AM-GM Free-Space Conservation,
       and GKR Layer-Collapse Space Invariance.
    3. Native Non-Catalytic BQSPACE: Exact Int Finite Linear Algebra,
       Nilpotent Neumann Series Inverse, Exact Finite Cauchy-Schwarz in Int,
       L_2 Operator Norm & Condition Number Bound kappa_2(I - M) <= 2 m,
       vs 2-Input Nonlinear Cutwidth Hilbert-Dimension Wall (N_state >= 2^{W_cut * b}),
       Span-Program Depth Unrolling, Grover/QAE Zero Space Reduction, and
       Concrete 4x4 Shift-Chain vs W_cut = 2, b = 2 Nonlinear Cut Witnesses.

  Zero Mathlib, zero sorry/admit/native_decide/custom axioms.
-/

namespace Wall2N23

/-! ## Section 1: Elementary Arithmetic & Finite Pigeonhole Primitives -/

/-- Strict monotonicity of base-2 exponentiation. -/
theorem two_pow_lt_two_pow {a b : Nat} (h : a < b) : 2 ^ a < 2 ^ b :=
  Nat.pow_lt_pow_right (by omega) h

/-- Order reflection for base-2 exponentiation: `2 ^ a <= 2 ^ b -> a <= b`. -/
theorem le_of_two_pow_le {a b : Nat} (h : 2 ^ a ≤ 2 ^ b) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · exfalso
    have hlt : b < a := Nat.lt_of_not_ge hle
    have hpow : 2 ^ b < 2 ^ a := two_pow_lt_two_pow hlt
    omega

/-- Monotonicity of `Nat.log2`: `2 ^ h <= n -> h <= Nat.log2 n`. -/
theorem le_log2_of_two_pow_le {h n : Nat} (hle : 2 ^ h ≤ n) : h ≤ Nat.log2 n := by
  have hpos : n ≠ 0 := by
    have h1 : 1 ≤ 2 ^ h := Nat.one_le_pow h 2 (by omega)
    omega
  exact (Nat.le_log2 hpos).2 hle

/-- Exact identity `Nat.log2 (2 ^ h) = h`. -/
theorem log2_two_pow (h : Nat) : Nat.log2 (2 ^ h) = h := by
  have h1 : h ≤ Nat.log2 (2 ^ h) := le_log2_of_two_pow_le (Nat.le_refl _)
  have h2 : Nat.log2 (2 ^ h) ≤ h := by
    have hpos : 2 ^ h ≠ 0 := Nat.ne_of_gt (Nat.pow_pos (by omega))
    have hle : 2 ^ (Nat.log2 (2 ^ h)) ≤ 2 ^ h := Nat.log2_self_le hpos
    exact le_of_two_pow_le hle
  omega

/-- Strict inequality `Nat.log2 m < m` for every positive `m >= 1`. -/
theorem log2_lt_self {m : Nat} (hm : 1 ≤ m) : Nat.log2 m < m := by
  have hpos : m ≠ 0 := by omega
  have hpow : 2 ^ (Nat.log2 m) ≤ m := Nat.log2_self_le hpos
  have hlin : ∀ t : Nat, t < 2 ^ t := by
    intro t
    induction t with
    | zero => decide
    | succ k ih =>
      rw [Nat.pow_succ]
      omega
  have hlt : Nat.log2 m < 2 ^ (Nat.log2 m) := hlin (Nat.log2 m)
  omega

/-- Constructive finite pigeonhole (injective form): any injection `Fin b -> Fin a`
    forces `b <= a`. Zero Mathlib, zero axioms. -/
theorem fin_inj_card_le : ∀ {b a : Nat} (f : Fin b → Fin a),
    (∀ x y : Fin b, f x = f y → x = y) → b ≤ a := by
  intro b a
  induction a generalizing b with
  | zero =>
    intro f _
    cases b with
    | zero => exact Nat.le_refl 0
    | succ b' => exact Fin.elim0 (f ⟨0, Nat.zero_lt_succ b'⟩)
  | succ a' ih =>
    intro f hinj
    cases b with
    | zero => exact Nat.zero_le _
    | succ b' =>
      let lastIn : Fin (b' + 1) := ⟨b', Nat.lt_succ_self b'⟩
      let lastVal : Fin (a' + 1) := f lastIn
      let g : Fin b' → Fin a' := fun i =>
        let fi := f ⟨i.val, Nat.lt_trans i.isLt (Nat.lt_succ_self b')⟩
        if hEq : fi.val = a' then
          ⟨lastVal.val, by
            have hne : lastVal.val ≠ a' := by
              intro hL
              have hEqFin : f ⟨i.val, Nat.lt_trans i.isLt (Nat.lt_succ_self b')⟩ = f lastIn := by
                apply Fin.ext
                omega
              have hIdx := hinj _ _ hEqFin
              have hVal := congrArg Fin.val hIdx
              simp [lastIn] at hVal
              omega
            omega⟩
        else
          ⟨fi.val, by omega⟩
      have hginj : ∀ x y : Fin b', g x = g y → x = y := by
        intro x y hxy
        have hval := congrArg Fin.val hxy
        simp only [g] at hval
        split at hval <;> split at hval
        · rename_i hx hy
          have hfeq : f ⟨x.val, Nat.lt_trans x.isLt (Nat.lt_succ_self b')⟩ =
                      f ⟨y.val, Nat.lt_trans y.isLt (Nat.lt_succ_self b')⟩ := by
            apply Fin.ext
            omega
          have hIdx := hinj _ _ hfeq
          have hv := congrArg Fin.val hIdx
          exact Fin.ext (by simpa using hv)
        · rename_i hx hy
          have hfeq : f lastIn = f ⟨y.val, Nat.lt_trans y.isLt (Nat.lt_succ_self b')⟩ := by
            apply Fin.ext
            simpa [lastVal] using hval
          have hIdx := hinj _ _ hfeq
          have hv := congrArg Fin.val hIdx
          simp [lastIn] at hv
          omega
        · rename_i hx hy
          have hfeq : f ⟨x.val, Nat.lt_trans x.isLt (Nat.lt_succ_self b')⟩ = f lastIn := by
            apply Fin.ext
            simpa [lastVal] using hval
          have hIdx := hinj _ _ hfeq
          have hv := congrArg Fin.val hIdx
          simp [lastIn] at hv
          omega
        · rename_i hx hy
          have hfeq : f ⟨x.val, Nat.lt_trans x.isLt (Nat.lt_succ_self b')⟩ =
                      f ⟨y.val, Nat.lt_trans y.isLt (Nat.lt_succ_self b')⟩ := by
            apply Fin.ext
            simpa using hval
          have hIdx := hinj _ _ hfeq
          have hv := congrArg Fin.val hIdx
          exact Fin.ext (by simpa using hv)
      have hle : b' ≤ a' := ih g hginj
      omega

/-- Constructive search for a preimage of `y : Fin b` under `g : Fin a -> Fin b`. -/
def findPreimageAux {a b : Nat} (g : Fin a → Fin b) (y : Fin b) :
    (k : Nat) → k ≤ a → Option (Fin a)
  | 0, _ => none
  | k + 1, hk =>
    let idx : Fin a := ⟨k, hk⟩
    if g idx = y then some idx
    else findPreimageAux g y k (Nat.le_of_lt hk)

private theorem findPreimageAux_spec {a b : Nat} (g : Fin a → Fin b) (y : Fin b) :
    ∀ (k : Nat) (hk : k ≤ a) (x : Fin a),
      findPreimageAux g y k hk = some x → g x = y := by
  intro k
  induction k with
  | zero =>
    intro hk x h
    simp [findPreimageAux] at h
  | succ k ih =>
    intro hk x h
    simp only [findPreimageAux] at h
    split at h
    · rename_i heq
      injection h with hx
      subst hx
      exact heq
    · exact ih (Nat.le_of_lt hk) x h

private theorem findPreimageAux_complete {a b : Nat} (g : Fin a → Fin b) (y : Fin b) :
    ∀ (k : Nat) (hk : k ≤ a) (x : Fin a),
      x.val < k → g x = y → ∃ z : Fin a, findPreimageAux g y k hk = some z := by
  intro k
  induction k with
  | zero =>
    intro _ x hx _
    omega
  | succ k ih =>
    intro hk x hx hgx
    simp only [findPreimageAux]
    split
    · exact ⟨⟨k, hk⟩, rfl⟩
    · rename_i hne
      have hlt : x.val < k := by
        by_cases heq : x.val = k
        · exfalso
          have hfx : x = ⟨k, hk⟩ := Fin.ext heq
          rw [← hfx] at hne
          exact hne hgx
        · omega
      exact ih (Nat.le_of_lt hk) x hlt hgx

/-- Constructive finite surjection cardinality lower bound: any surjection
    `g : Fin a -> Fin b` forces `b <= a`. Zero Mathlib, zero axioms. -/
theorem fin_surj_card_le {a b : Nat} (g : Fin a → Fin b)
    (hsurj : ∀ y : Fin b, ∃ x : Fin a, g x = y) : b ≤ a := by
  have hTotal : ∀ y : Fin b, ∃ z : Fin a, findPreimageAux g y a (Nat.le_refl a) = some z := by
    intro y
    rcases hsurj y with ⟨x, hgx⟩
    exact findPreimageAux_complete g y a (Nat.le_refl a) x x.isLt hgx
  cases a with
  | zero =>
    cases b with
    | zero => exact Nat.le_refl 0
    | succ b' =>
      rcases hsurj ⟨0, Nat.zero_lt_succ b'⟩ with ⟨x, _⟩
      exact Fin.elim0 x
  | succ a' =>
    let fallback : Fin (a' + 1) := ⟨0, Nat.zero_lt_succ a'⟩
    let inv : Fin b → Fin (a' + 1) := fun y =>
      match findPreimageAux g y (a' + 1) (Nat.le_refl (a' + 1)) with
      | some z => z
      | none => fallback
    have hRightInv : ∀ y : Fin b, g (inv y) = y := by
      intro y
      rcases hTotal y with ⟨z, hz⟩
      simp only [inv, hz]
      exact findPreimageAux_spec g y (a' + 1) (Nat.le_refl (a' + 1)) z hz
    have hInj : ∀ y1 y2 : Fin b, inv y1 = inv y2 → y1 = y2 := by
      intro y1 y2 heq
      have h1 := hRightInv y1
      have h2 := hRightInv y2
      rw [heq] at h1
      rw [← h1, h2]
    exact fin_inj_card_le inv hInj

/-! ## Section 2: Compact m-Node DAG-Eval vs TreeEval(h, b) Addressing Wall -/

/-- Height-`h` full binary XOR tree over `2 ^ h` Boolean leaves. -/
def xorTree : {h : Nat} → (Fin (2 ^ h) → Bool) → Bool
  | 0, f => f ⟨0, by decide⟩
  | h + 1, f =>
    let left : Fin (2 ^ h) → Bool := fun i =>
      f ⟨i.val, by
        have hlt : i.val < 2 ^ h := i.isLt
        rw [Nat.pow_succ]
        omega⟩
    let right : Fin (2 ^ h) → Bool := fun i =>
      f ⟨2 ^ h + i.val, by
        have hlt : i.val < 2 ^ h := i.isLt
        rw [Nat.pow_succ]
        omega⟩
    xor (xorTree left) (xorTree right)

/-- All-zero leaf assignment on `2 ^ h` leaves. -/
def zeroInput (h : Nat) : Fin (2 ^ h) → Bool := fun _ => false

/-- Flip a single leaf coordinate `i`. -/
def flipAt {n : Nat} (i : Fin n) (f : Fin n → Bool) : Fin n → Bool :=
  fun j => if j = i then !(f j) else f j

private theorem xor_not_left (a b : Bool) : xor (!a) b = !(xor a b) := by
  cases a <;> cases b <;> rfl

private theorem xor_not_right (a b : Bool) : xor a (!b) = !(xor a b) := by
  cases a <;> cases b <;> rfl

/-- `xorTree` evaluates to `false` on the all-zero leaf vector. -/
theorem xorTree_zeroInput (h : Nat) : xorTree (zeroInput h) = false := by
  induction h with
  | zero => rfl
  | succ h ih =>
    change xor (xorTree (zeroInput h)) (xorTree (zeroInput h)) = false
    rw [ih]
    rfl

/-- Flipping any single leaf `i` of `xorTree` strictly complements the output. -/
theorem xorTree_flipAt : ∀ {h : Nat} (i : Fin (2 ^ h)) (f : Fin (2 ^ h) → Bool),
    xorTree (flipAt i f) = !(xorTree f) := by
  intro h
  induction h with
  | zero =>
    intro i f
    have hi : i = ⟨0, by decide⟩ := Fin.ext (by
      have hlt : i.val < 2 ^ 0 := i.isLt
      change i.val < 1 at hlt
      omega)
    subst hi
    simp [xorTree, flipAt]
  | succ h ih =>
    intro i f
    simp only [xorTree]
    by_cases hSide : i.val < 2 ^ h
    · let iL : Fin (2 ^ h) := ⟨i.val, hSide⟩
      have hLeft :
          (fun j : Fin (2 ^ h) =>
            flipAt i f ⟨j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩) =
          flipAt iL (fun j : Fin (2 ^ h) =>
            f ⟨j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩) := by
        funext j
        simp only [flipAt]
        by_cases hj : j = iL
        · subst hj
          have hEq : (⟨iL.val, by have := iL.isLt; rw [Nat.pow_succ]; omega⟩ : Fin (2 ^ (h + 1))) = i :=
            Fin.ext rfl
          simp [hEq]
        · have hNe : (⟨j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩ : Fin (2 ^ (h + 1))) ≠ i := by
            intro hEq
            apply hj
            have hv := congrArg Fin.val hEq
            exact Fin.ext hv
          simp [hj, hNe]
      have hRight :
          (fun j : Fin (2 ^ h) =>
            flipAt i f ⟨2 ^ h + j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩) =
          (fun j : Fin (2 ^ h) =>
            f ⟨2 ^ h + j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩) := by
        funext j
        simp only [flipAt]
        have hNe : (⟨2 ^ h + j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩ : Fin (2 ^ (h + 1))) ≠ i := by
          intro hEq
          have hv := congrArg Fin.val hEq
          simp at hv
          omega
        simp [hNe]
      rw [hLeft, hRight, ih iL, xor_not_left]
    · let iR : Fin (2 ^ h) := ⟨i.val - 2 ^ h, by
        have hlt : i.val < 2 ^ h * 2 := Nat.lt_of_lt_of_eq i.isLt (Nat.pow_succ 2 h)
        omega⟩
      have hLeft :
          (fun j : Fin (2 ^ h) =>
            flipAt i f ⟨j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩) =
          (fun j : Fin (2 ^ h) =>
            f ⟨j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩) := by
        funext j
        simp only [flipAt]
        have hNe : (⟨j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩ : Fin (2 ^ (h + 1))) ≠ i := by
          intro hEq
          have hv := congrArg Fin.val hEq
          have hjlt : j.val < 2 ^ h := j.isLt
          simp at hv
          omega
        simp [hNe]
      have hRight :
          (fun j : Fin (2 ^ h) =>
            flipAt i f ⟨2 ^ h + j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩) =
          flipAt iR (fun j : Fin (2 ^ h) =>
            f ⟨2 ^ h + j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩) := by
        funext j
        simp only [flipAt]
        by_cases hj : j = iR
        · subst hj
          have hEq : (⟨2 ^ h + iR.val, by have := iR.isLt; rw [Nat.pow_succ]; omega⟩ : Fin (2 ^ (h + 1))) = i := by
            apply Fin.ext
            simp [iR]
            omega
          simp [hEq]
        · have hNe : (⟨2 ^ h + j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩ : Fin (2 ^ (h + 1))) ≠ i := by
            intro hEq
            apply hj
            apply Fin.ext
            have hv := congrArg Fin.val hEq
            simp [iR] at hv ⊢
            omega
          simp [hj, hNe]
      rw [hLeft, hRight, ih iR, xor_not_right]

/-- Full block sensitivity of `TreeEval(h, 1)` XOR tree on the all-zero leaf vector:
    flipping any leaf `i : Fin (2 ^ h)` strictly flips the root output. -/
theorem treeeval_xor_flip_sensitive {h : Nat} (i : Fin (2 ^ h)) :
    xorTree (flipAt i (zeroInput h)) ≠ xorTree (zeroInput h) := by
  rw [xorTree_flipAt, xorTree_zeroInput]
  decide

/-- Boolean `!=` formulation of `treeeval_xor_flip_sensitive`. -/
theorem treeeval_xor_flip_sensitive_bool {h : Nat} (i : Fin (2 ^ h)) :
    (xorTree (flipAt i (zeroInput h)) != xorTree (zeroInput h)) = true := by
  rw [xorTree_flipAt, xorTree_zeroInput]
  rfl

/-- Deterministic branching-program / oracle-address query model over `Q` states
    addressing `2 ^ h` leaves via `addr : Fin Q -> Fin (2 ^ h)`. -/
structure BPModel (Q h : Nat) where
  start : Fin Q
  addr : Fin Q → Fin (2 ^ h)
  step : Fin Q → Bool → Fin Q
  out : Fin Q → Bool
  steps : Nat

/-- `k`-step deterministic execution of a `BPModel`. -/
def BPModel.run {Q h : Nat} (bp : BPModel Q h) (f : Fin (2 ^ h) → Bool) :
    Nat → Fin Q → Fin Q
  | 0, q => q
  | k + 1, q => bp.run f k (bp.step q (f (bp.addr q)))

/-- Output bit of a `BPModel` on leaf assignment `f`. -/
def BPModel.eval {Q h : Nat} (bp : BPModel Q h) (f : Fin (2 ^ h) → Bool) : Bool :=
  bp.out (bp.run f bp.steps bp.start)

/-- If leaf `i` is never addressed by any state of `bp`, then flipping leaf `i`
    leaves the entire execution trajectory invariant. -/
theorem bp_run_invariant_of_unaddressed {Q h : Nat} (bp : BPModel Q h)
    (i : Fin (2 ^ h)) (hUnaddr : ∀ q : Fin Q, bp.addr q ≠ i)
    (f : Fin (2 ^ h) → Bool) :
    ∀ (k : Nat) (q : Fin Q), bp.run (flipAt i f) k q = bp.run f k q := by
  intro k
  induction k with
  | zero =>
    intro q
    rfl
  | succ k ih =>
    intro q
    simp only [BPModel.run, flipAt]
    have hne : bp.addr q ≠ i := hUnaddr q
    simp [hne, ih]

/-- Any deterministic BP deciding `xorTree` must address every one of the `2 ^ h` leaves
    (i.e. `bp.addr` is surjective). -/
theorem treeeval_bp_addr_surjective {Q h : Nat} (bp : BPModel Q h)
    (hDecides : ∀ f : Fin (2 ^ h) → Bool, bp.eval f = xorTree f) :
    ∀ i : Fin (2 ^ h), ∃ q : Fin Q, bp.addr q = i := by
  intro i
  by_cases hEx : ∃ q : Fin Q, bp.addr q = i
  · exact hEx
  · exfalso
    have hUnaddr : ∀ q : Fin Q, bp.addr q ≠ i := by
      intro q hEq
      exact hEx ⟨q, hEq⟩
    have hSame : bp.eval (flipAt i (zeroInput h)) = bp.eval (zeroInput h) := by
      simp only [BPModel.eval]
      rw [bp_run_invariant_of_unaddressed bp i hUnaddr (zeroInput h) bp.steps bp.start]
    rw [hDecides (flipAt i (zeroInput h)), hDecides (zeroInput h)] at hSame
    exact treeeval_xor_flip_sensitive i hSame

/-- Ironclad Branching-Program / Oracle-Address Space Lower Bound for `TreeEval(h, 1)`:
    any deterministic BP deciding the height-`h` XOR tree satisfies `2 ^ h <= Q`
    and hence `S = log_2 Q >= h` even at `b = 1`! -/
theorem treeeval_bp_space_ge_h {Q h : Nat} (bp : BPModel Q h)
    (hDecides : ∀ f : Fin (2 ^ h) → Bool, bp.eval f = xorTree f) :
    2 ^ h ≤ Q ∧ h ≤ Nat.log2 Q := by
  have hSurj := treeeval_bp_addr_surjective bp hDecides
  have hCard : 2 ^ h ≤ Q := fin_surj_card_le bp.addr hSurj
  exact ⟨hCard, le_log2_of_two_pow_le hCard⟩

/-- Addressing Separation between Compact `m`-Node `DAG-Eval` and Unrolled `TreeEval`:
    addressing `m` DAG vertices needs `Nat.log2 m` bits, whereas addressing `2 ^ m`
    unrolled tree leaves needs `Nat.log2 (2 ^ m) = m` bits, strictly separating
    `Nat.log2 m < m` for all `m >= 1`. -/
theorem compact_dag_address_separation {m : Nat} (hm : 1 ≤ m) :
    Nat.log2 m < Nat.log2 (2 ^ m) ∧ Nat.log2 (2 ^ m) = m := by
  rw [log2_two_pow m]
  exact ⟨log2_lt_self hm, rfl⟩

/-! ## Section 3: Diagonal Collapse D^m, HPR (Feb 2026) & GKR Layer-Collapse Invariances -/

/-- Recursive degree composition across `m` layers of degree `D`. -/
def composeLayerDeg (D : Nat) : Nat → Nat
  | 0 => 1
  | m + 1 => D * composeLayerDeg D m

/-- Composing `m` layers of degree `D` along a single diagonal line yields exact
    degree `D ^ m`, and at least `2 ^ m` whenever `D >= 2`. -/
theorem diagonal_collapse_degree_pow (D m : Nat) :
    composeLayerDeg D m = D ^ m ∧ (2 ≤ D → 2 ^ m ≤ composeLayerDeg D m) := by
  have hEq : composeLayerDeg D m = D ^ m := by
    induction m with
    | zero => rfl
    | succ k ih =>
      simp only [composeLayerDeg, ih, Nat.pow_succ, Nat.mul_comm]
  refine ⟨hEq, ?_⟩
  intro hD
  rw [hEq]
  exact Nat.pow_le_pow_left hD m

/-- Exact Field-Bit Conservation under Diagonal Collapse:
    if a field of `s` bits avoids polynomial aliasing (`2 ^ s >= D ^ m`) and each
    layer has degree `D >= 2 ^ k`, then `s >= m * k` (conserving Cook-Mertz's
    `m * log D` stack bits with `alpha = 1`). -/
theorem diagonal_collapse_field_bits_ge_mk {D m k s : Nat}
    (hD : 2 ^ k ≤ D) (hField : D ^ m ≤ 2 ^ s) : m * k ≤ s := by
  have h1 : (2 ^ k) ^ m ≤ D ^ m := Nat.pow_le_pow_left hD m
  have h2 : 2 ^ (k * m) ≤ 2 ^ s := by
    rw [Nat.pow_mul]
    exact Nat.le_trans h1 hField
  have h3 : k * m ≤ s := le_of_two_pow_le h2
  rw [Nat.mul_comm] at h3
  exact h3

/-- Elementary `Nat` AM-GM inequality: `4 * (h * b) <= (h + b) ^ 2`. -/
theorem four_mul_le_add_sq (h b : Nat) : 4 * (h * b) ≤ (h + b) ^ 2 := by
  by_cases hle : h ≤ b
  · have hEq : b = h + (b - h) := by omega
    rw [hEq]
    have hExpand : (h + (h + (b - h))) ^ 2 =
        4 * (h * (h + (b - h))) + (b - h) * (b - h) := by
      simp only [Nat.pow_two]
      have : (h + (h + (b - h))) * (h + (h + (b - h))) =
             4 * (h * (h + (b - h))) + (b - h) * (b - h) := by
        generalize b - h = d
        simp only [Nat.mul_add, Nat.add_mul]
        have hcomm : d * h = h * d := Nat.mul_comm d h
        omega
      exact this
    omega
  · have hEq : h = b + (h - b) := by omega
    rw [hEq]
    have hExpand : (b + (h - b) + b) ^ 2 =
        4 * ((b + (h - b)) * b) + (h - b) * (h - b) := by
      simp only [Nat.pow_two]
      generalize h - b = d
      simp only [Nat.mul_add, Nat.add_mul]
      have hcomm : d * b = b * d := Nat.mul_comm d b
      omega
    omega

/-- HPR (Feb 2026) Free-Space Conservation on Williams's Reduction:
    whenever `h * b >= T`, the HPR free-space term `S_free >= h + b` satisfies
    `S_free ^ 2 >= (h + b) ^ 2 >= 4 * T` (i.e., `S_free >= 2 * sqrt(T)`), so
    HPR's `O(h + b)` free space cannot beat `Omega(sqrt(T))`! -/
theorem hpr_williams_free_space_ge_2sqrt {h b T S_free : Nat}
    (hArea : T ≤ h * b) (hFree : h + b ≤ S_free) :
    4 * T ≤ (h + b) ^ 2 ∧ 4 * T ≤ S_free ^ 2 := by
  have hAMGM : 4 * (h * b) ≤ (h + b) ^ 2 := four_mul_le_add_sq h b
  have h1 : 4 * T ≤ (h + b) ^ 2 := Nat.le_trans (Nat.mul_le_mul_left 4 hArea) hAMGM
  have h2 : (h + b) ^ 2 ≤ S_free ^ 2 := Nat.pow_le_pow_left hFree 2
  exact ⟨h1, Nat.le_trans h1 h2⟩

/-- GKR Layer-Collapse Space Invariance:
    collapsing `k` degree-2 layers into one super-layer yields gate degree `2 ^ k`;
    any field of `s` bits with `2 ^ s >= 2 ^ k` forces `s >= k`, so across `m'`
    super-layers with `m' * k = D`, total stack-times-field bits satisfy
    `m' * s >= D` (exact conservation of depth `D`). -/
theorem gkr_layer_collapse_space_invariance {D m' k s : Nat}
    (hDepth : m' * k = D) (hField : 2 ^ k ≤ 2 ^ s) :
    k ≤ s ∧ D ≤ m' * s := by
  have hks : k ≤ s := le_of_two_pow_le hField
  have hMul : m' * k ≤ m' * s := Nat.mul_le_mul_left m' hks
  rw [hDepth] at hMul
  exact ⟨hks, hMul⟩

/-! ## Section 4: Exact `Int` Finite Linear Algebra & Nilpotent L_2 Condition Number -/

/-- Exact finite sum over `Fin n` in `Int`. -/
def finSumInt : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSumInt (fun i : Fin n => f i.castSucc) + f (Fin.last n)

/-- Exact `Int` vector of dimension `n`. -/
abbrev IVec (n : Nat) := Fin n → Int

/-- Exact `Int` square matrix of dimension `n x n`. -/
abbrev IMat (n : Nat) := Fin n → Fin n → Int

/-- Zero vector. -/
def vecZero {n : Nat} : IVec n := fun _ => 0

/-- Vector addition. -/
def vecAdd {n : Nat} (u v : IVec n) : IVec n := fun i => u i + v i

/-- Vector subtraction. -/
def vecSub {n : Nat} (u v : IVec n) : IVec n := fun i => u i - v i

/-- Squared `L_2` norm of an `Int` vector: `||v||_2^2 = sum_i v_i^2`. -/
def vecNormSq {n : Nat} (v : IVec n) : Int := finSumInt (fun i => v i * v i)

/-- Finite sum of vectors `v : Fin m -> IVec n`. -/
def vecFinSum {m n : Nat} (v : Fin m → IVec n) : IVec n :=
  fun i => finSumInt (fun k => v k i)

/-- Zero matrix. -/
def matZero {n : Nat} : IMat n := fun _ _ => 0

/-- Identity matrix. -/
def matId {n : Nat} : IMat n := fun i j => if i = j then 1 else 0

/-- Matrix addition. -/
def matAdd {n : Nat} (A B : IMat n) : IMat n := fun i j => A i j + B i j

/-- Matrix subtraction. -/
def matSub {n : Nat} (A B : IMat n) : IMat n := fun i j => A i j - B i j

/-- Matrix-vector product. -/
def matVec {n : Nat} (A : IMat n) (v : IVec n) : IVec n :=
  fun i => finSumInt (fun j => A i j * v j)

/-- Matrix-matrix product. -/
def matMul {n : Nat} (A B : IMat n) : IMat n :=
  fun i j => finSumInt (fun k => A i k * B k j)

/-- Matrix power `M ^ k`. -/
def matPow {n : Nat} (M : IMat n) : Nat → IMat n
  | 0 => matId
  | k + 1 => matMul (matPow M k) M

/-- Finite Neumann series partial sum `sum_{k < m} M ^ k`. -/
def matSumPowers {n : Nat} (M : IMat n) : Nat → IMat n
  | 0 => matZero
  | m + 1 => matAdd (matSumPowers M m) (matPow M m)

theorem finSumInt_zero (n : Nat) : finSumInt (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSumInt, ih]
    omega

theorem finSumInt_add {n : Nat} (f g : Fin n → Int) :
    finSumInt (fun i => f i + g i) = finSumInt f + finSumInt g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSumInt]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSumInt_sub {n : Nat} (f g : Fin n → Int) :
    finSumInt (fun i => f i - g i) = finSumInt f - finSumInt g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSumInt]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSumInt_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSumInt (fun i => c * f i) = c * finSumInt f := by
  induction n with
  | zero =>
    simp [finSumInt]
  | succ k ih =>
    simp only [finSumInt]
    rw [ih (fun i => f i.castSucc), Int.mul_add]

theorem finSumInt_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSumInt (fun i => f i * c) = finSumInt f * c := by
  induction n with
  | zero =>
    simp [finSumInt]
  | succ k ih =>
    simp only [finSumInt]
    rw [ih (fun i => f i.castSucc), Int.add_mul]

theorem finSumInt_const (n : Nat) (c : Int) :
    finSumInt (fun _ : Fin n => c) = (n : Int) * c := by
  induction n with
  | zero =>
    simp [finSumInt]
  | succ k ih =>
    simp only [finSumInt, ih]
    rw [Int.natCast_succ, Int.add_mul, Int.one_mul]

theorem finSumInt_nonneg {n : Nat} (f : Fin n → Int) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ finSumInt f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSumInt]
    have h1 : 0 ≤ finSumInt (fun i : Fin k => f i.castSucc) :=
      ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 : 0 ≤ f (Fin.last k) := hf (Fin.last k)
    omega

theorem finSumInt_le_finSumInt {n : Nat} (f g : Fin n → Int) (hfg : ∀ i, f i ≤ g i) :
    finSumInt f ≤ finSumInt g := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSumInt]
    have h1 := ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => hfg i.castSucc)
    have h2 := hfg (Fin.last k)
    omega

theorem finSumInt_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSumInt (fun i => finSumInt (fun j => f i j)) =
    finSumInt (fun j => finSumInt (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSumInt]
    symm
    exact finSumInt_zero n
  | succ k ih =>
    simp only [finSumInt]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← finSumInt_add]

private theorem finSumInt_single {n : Nat} (j : Fin n) (f : Fin n → Int) :
    finSumInt (fun i => if i = j then f i else 0) = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    simp only [finSumInt]
    by_cases hlast : j = Fin.last k
    · subst hlast
      have hZero : finSumInt (fun i : Fin k =>
          if i.castSucc = Fin.last k then f i.castSucc else 0) = 0 := by
        have hEq : (fun i : Fin k =>
            if i.castSucc = Fin.last k then f i.castSucc else 0) = (fun _ => 0) := by
          funext i
          have hne : i.castSucc ≠ Fin.last k := by
            intro h
            have hv := congrArg Fin.val h
            simp at hv
            omega
          simp [hne]
        rw [hEq]
        exact finSumInt_zero k
      simp [hZero]
    · have hjlt : j.val < k := by
        have hjle : j.val < k + 1 := j.isLt
        by_cases heq : j.val = k
        · exfalso
          exact hlast (Fin.ext heq)
        · omega
      let j' : Fin k := ⟨j.val, hjlt⟩
      have hjEq : j'.castSucc = j := Fin.ext rfl
      have hNeLast : Fin.last k ≠ j := fun h => hlast h.symm
      have hSub : (fun i : Fin k => if i.castSucc = j then f i.castSucc else 0) =
                  (fun i : Fin k => if i = j' then f i.castSucc else 0) := by
        funext i
        by_cases hi : i = j'
        · subst hi
          simp [hjEq]
        · have hne : i.castSucc ≠ j := by
            intro h
            apply hi
            have hv := congrArg Fin.val h
            exact Fin.ext hv
          simp [hi, hne]
      rw [hSub, ih j' (fun i => f i.castSucc)]
      simp [hNeLast, hjEq]

private theorem finSumInt_single_right {n : Nat} (i : Fin n) (f : Fin n → Int) :
    finSumInt (fun j => if i = j then f j else 0) = f i := by
  have hEq : (fun j : Fin n => if i = j then f j else 0) =
             (fun j : Fin n => if j = i then f j else 0) := by
    funext j
    by_cases h : j = i
    · subst h; simp
    · have h' : i ≠ j := fun heq => h heq.symm
      simp [h, h']
  rw [hEq]
  exact finSumInt_single i f

theorem matMul_matId_left {n : Nat} (A : IMat n) : matMul matId A = A := by
  funext i j
  simp only [matMul, matId]
  have hEq : (fun k : Fin n => (if i = k then (1 : Int) else 0) * A k j) =
             (fun k : Fin n => if i = k then A k j else 0) := by
    funext k
    split <;> simp
  rw [hEq]
  exact finSumInt_single_right i (fun k => A k j)

theorem matMul_matId_right {n : Nat} (A : IMat n) : matMul A matId = A := by
  funext i j
  simp only [matMul, matId]
  have hEq : (fun k : Fin n => A i k * (if k = j then (1 : Int) else 0)) =
             (fun k : Fin n => if k = j then A i k else 0) := by
    funext k
    split <;> simp
  rw [hEq]
  exact finSumInt_single j (fun k => A i k)

theorem matMul_assoc {n : Nat} (A B C : IMat n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  have hL : finSumInt (fun k => finSumInt (fun r => A i r * B r k) * C k j) =
            finSumInt (fun k => finSumInt (fun r => A i r * B r k * C k j)) := by
    congr 1
    funext k
    rw [← finSumInt_mul_right]
  have hR : finSumInt (fun r => A i r * finSumInt (fun k => B r k * C k j)) =
            finSumInt (fun r => finSumInt (fun k => A i r * (B r k * C k j))) := by
    congr 1
    funext r
    rw [← finSumInt_mul_left]
  rw [hL, hR, finSumInt_swap]
  congr 1
  funext r
  congr 1
  funext k
  exact Int.mul_assoc (A i r) (B r k) (C k j)

theorem matMul_add_left {n : Nat} (A B C : IMat n) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matAdd]
  have hEq : (fun k : Fin n => (A i k + B i k) * C k j) =
             (fun k : Fin n => A i k * C k j + B i k * C k j) := by
    funext k; exact Int.add_mul (A i k) (B i k) (C k j)
  rw [hEq, finSumInt_add]

theorem matMul_add_right {n : Nat} (A B C : IMat n) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matAdd]
  have hEq : (fun k : Fin n => A i k * (B k j + C k j)) =
             (fun k : Fin n => A i k * B k j + A i k * C k j) := by
    funext k; exact Int.mul_add (A i k) (B k j) (C k j)
  rw [hEq, finSumInt_add]

theorem matMul_sub_left {n : Nat} (A B C : IMat n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matSub]
  have hEq : (fun k : Fin n => (A i k - B i k) * C k j) =
             (fun k : Fin n => A i k * C k j - B i k * C k j) := by
    funext k; exact Int.sub_mul (A i k) (B i k) (C k j)
  rw [hEq, finSumInt_sub]

theorem matMul_sub_right {n : Nat} (A B C : IMat n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matSub]
  have hEq : (fun k : Fin n => A i k * (B k j - C k j)) =
             (fun k : Fin n => A i k * B k j - A i k * C k j) := by
    funext k; exact Int.mul_sub (A i k) (B k j) (C k j)
  rw [hEq, finSumInt_sub]

theorem matPow_comm_mul {n : Nat} (M : IMat n) (k : Nat) :
    matMul M (matPow M k) = matMul (matPow M k) M := by
  induction k with
  | zero =>
    simp only [matPow, matMul_matId_left, matMul_matId_right]
  | succ k ih =>
    simp only [matPow]
    rw [← matMul_assoc, ih, matMul_assoc]

theorem matMul_zero_right {n : Nat} (A : IMat n) : matMul A matZero = matZero := by
  funext i j
  simp only [matMul, matZero, Int.mul_zero]
  exact finSumInt_zero n

theorem matMul_zero_left {n : Nat} (A : IMat n) : matMul matZero A = matZero := by
  funext i j
  simp only [matMul, matZero, Int.zero_mul]
  exact finSumInt_zero n

/-- Exact telescoping identity for `(I - M) * (sum_{k < m} M ^ k) = I - M ^ m`. -/
theorem matMul_sub_id_neumann_right {n : Nat} (M : IMat n) (m : Nat) :
    matMul (matSub matId M) (matSumPowers M m) = matSub matId (matPow M m) := by
  induction m with
  | zero =>
    simp only [matSumPowers, matPow, matMul_zero_right]
    funext i j
    simp [matSub, matZero]
  | succ k ih =>
    simp only [matSumPowers]
    rw [matMul_add_right, ih, matMul_sub_left, matMul_matId_left, matPow_comm_mul]
    funext i j
    simp only [matAdd, matSub, matPow]
    omega

/-- Exact left telescoping identity for `(sum_{k < m} M ^ k) * (I - M) = I - M ^ m`. -/
theorem matMul_sub_id_neumann_left {n : Nat} (M : IMat n) (m : Nat) :
    matMul (matSumPowers M m) (matSub matId M) = matSub matId (matPow M m) := by
  induction m with
  | zero =>
    simp only [matSumPowers, matPow, matMul_zero_left]
    funext i j
    simp [matSub, matZero]
  | succ k ih =>
    simp only [matSumPowers]
    rw [matMul_add_left, ih, matMul_sub_right, matMul_matId_right]
    funext i j
    simp only [matAdd, matSub, matPow]
    omega

/-- Exact Nilpotent Neumann Series Inverse:
    if `M ^ m = 0`, then `sum_{k < m} M ^ k` is the exact two-sided matrix inverse
    of `I - M`. -/
theorem nilpotent_neumann_inverse {n : Nat} (M : IMat n) (m : Nat)
    (hNil : matPow M m = matZero) :
    matMul (matSub matId M) (matSumPowers M m) = matId ∧
    matMul (matSumPowers M m) (matSub matId M) = matId := by
  have hSubZero : matSub matId (@matZero n) = matId := by
    funext i j
    simp [matSub, matZero]
  constructor
  · rw [matMul_sub_id_neumann_right, hNil, hSubZero]
  · rw [matMul_sub_id_neumann_left, hNil, hSubZero]

theorem matVec_matId {n : Nat} (v : IVec n) : matVec matId v = v := by
  funext i
  simp only [matVec, matId]
  have hEq : (fun j : Fin n => (if i = j then (1 : Int) else 0) * v j) =
             (fun j : Fin n => if i = j then v j else 0) := by
    funext j; split <;> simp
  rw [hEq]
  exact finSumInt_single_right i v

theorem matVec_matMul {n : Nat} (A B : IMat n) (v : IVec n) :
    matVec (matMul A B) v = matVec A (matVec B v) := by
  funext i
  simp only [matVec, matMul]
  have hL : finSumInt (fun j => finSumInt (fun k => A i k * B k j) * v j) =
            finSumInt (fun j => finSumInt (fun k => A i k * B k j * v j)) := by
    congr 1; funext j; rw [← finSumInt_mul_right]
  have hR : finSumInt (fun k => A i k * finSumInt (fun j => B k j * v j)) =
            finSumInt (fun k => finSumInt (fun j => A i k * (B k j * v j))) := by
    congr 1; funext k; rw [← finSumInt_mul_left]
  rw [hL, hR, finSumInt_swap]
  congr 1; funext k; congr 1; funext j
  exact Int.mul_assoc (A i k) (B k j) (v j)

theorem matVec_matSub {n : Nat} (A B : IMat n) (v : IVec n) :
    matVec (matSub A B) v = vecSub (matVec A v) (matVec B v) := by
  funext i
  simp only [matVec, matSub, vecSub]
  have hEq : (fun j : Fin n => (A i j - B i j) * v j) =
             (fun j : Fin n => A i j * v j - B i j * v j) := by
    funext j; exact Int.sub_mul (A i j) (B i j) (v j)
  rw [hEq, finSumInt_sub]

theorem matVec_matAdd {n : Nat} (A B : IMat n) (v : IVec n) :
    matVec (matAdd A B) v = vecAdd (matVec A v) (matVec B v) := by
  funext i
  simp only [matVec, matAdd, vecAdd]
  have hEq : (fun j : Fin n => (A i j + B i j) * v j) =
             (fun j : Fin n => A i j * v j + B i j * v j) := by
    funext j; exact Int.add_mul (A i j) (B i j) (v j)
  rw [hEq, finSumInt_add]

theorem matVec_sumPowers {n : Nat} (M : IMat n) (m : Nat) (v : IVec n) :
    matVec (matSumPowers M m) v = vecFinSum (fun k : Fin m => matVec (matPow M k.val) v) := by
  induction m with
  | zero =>
    funext i
    simp only [matSumPowers, matVec, matZero, Int.zero_mul, vecFinSum, finSumInt]
    exact finSumInt_zero n
  | succ k ih =>
    funext i
    simp only [matSumPowers, matVec_matAdd, vecAdd, vecFinSum, finSumInt]
    have hPrev := congrFun ih i
    simp only [vecFinSum] at hPrev
    rw [hPrev]
    rfl

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hneg : 0 ≤ -x := by omega
    have hEq : x * x = (-x) * (-x) := by
      rw [Int.neg_mul_neg]
    rw [hEq]
    exact Int.mul_nonneg hneg hneg

/-- Non-negativity of `vecNormSq`. -/
theorem vecNormSq_nonneg {n : Nat} (v : IVec n) : 0 ≤ vecNormSq v :=
  finSumInt_nonneg (fun i => v i * v i) (fun i => int_sq_nonneg (v i))

/-- Exact Finite Cauchy-Schwarz Inequality in `Int`:
    `(sum_{k < m} a_k)^2 <= m * sum_{k < m} a_k^2`. -/
theorem finSumInt_cauchy_schwarz {m : Nat} (a : Fin m → Int) :
    finSumInt a * finSumInt a ≤ (m : Int) * finSumInt (fun k => a k * a k) := by
  induction m with
  | zero =>
    simp [finSumInt]
  | succ k ih =>
    simp only [finSumInt]
    let S : Int := finSumInt (fun j : Fin k => a j.castSucc)
    let Q : Int := finSumInt (fun j : Fin k => a j.castSucc * a j.castSucc)
    let x : Int := a (Fin.last k)
    have hIH : S * S ≤ (k : Int) * Q := ih (fun j => a j.castSucc)
    have hDiffNonneg : 0 ≤ finSumInt (fun j : Fin k => (a j.castSucc - x) * (a j.castSucc - x)) :=
      finSumInt_nonneg _ (fun j => int_sq_nonneg _)
    have hExpand :
        finSumInt (fun j : Fin k => (a j.castSucc - x) * (a j.castSucc - x)) =
        Q - 2 * x * S + (k : Int) * (x * x) := by
      have hTerm : (fun j : Fin k => (a j.castSucc - x) * (a j.castSucc - x)) =
                   (fun j : Fin k => (a j.castSucc * a j.castSucc - 2 * x * a j.castSucc) + x * x) := by
        funext j
        have h1 : (a j.castSucc - x) * (a j.castSucc - x) =
                  a j.castSucc * a j.castSucc - a j.castSucc * x - x * a j.castSucc + x * x := by
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
          omega
        have h2 : a j.castSucc * x + x * a j.castSucc = 2 * x * a j.castSucc := by
          rw [Int.mul_comm (a j.castSucc) x]
          have : (2 : Int) * x * a j.castSucc = (x + x) * a j.castSucc := by
            congr 1; omega
          rw [this, Int.add_mul]
        omega
      rw [hTerm, finSumInt_add, finSumInt_sub, finSumInt_mul_left, finSumInt_const]
    have hNonneg2 : 0 ≤ Q - 2 * x * S + (k : Int) * (x * x) := by
      rw [← hExpand]
      exact hDiffNonneg
    have hLHS : (S + x) * (S + x) = S * S + 2 * x * S + x * x := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm S x]
      have h2 : (2 : Int) * x * S = x * S + x * S := by
        have : (2 : Int) * x = x + x := by omega
        rw [this, Int.add_mul]
      omega
    have hRHS : ((k + 1 : Nat) : Int) * (Q + x * x) =
        (k : Int) * Q + Q + (k : Int) * (x * x) + x * x := by
      rw [Int.natCast_succ, Int.add_mul, Int.one_mul, Int.mul_add]
      omega
    change (S + x) * (S + x) ≤ ((k + 1 : Nat) : Int) * (Q + x * x)
    rw [hLHS, hRHS]
    omega

/-- Exact Vector Cauchy-Schwarz in `Int`:
    `||sum_{k < m} v_k||_2^2 <= m * sum_{k < m} ||v_k||_2^2`. -/
theorem finSum_cauchy_schwarz_vec {m n : Nat} (v : Fin m → IVec n) :
    vecNormSq (vecFinSum v) ≤ (m : Int) * finSumInt (fun k => vecNormSq (v k)) := by
  simp only [vecNormSq, vecFinSum]
  have hCoord : ∀ i : Fin n,
      finSumInt (fun k => v k i) * finSumInt (fun k => v k i) ≤
      (m : Int) * finSumInt (fun k => v k i * v k i) :=
    fun i => finSumInt_cauchy_schwarz (fun k => v k i)
  have hSum := finSumInt_le_finSumInt
    (fun i => finSumInt (fun k => v k i) * finSumInt (fun k => v k i))
    (fun i => (m : Int) * finSumInt (fun k => v k i * v k i))
    hCoord
  rw [finSumInt_mul_left, finSumInt_swap] at hSum
  exact hSum

/-- Contractive (partial-isometry) matrices remain contractive under all powers `M ^ k`. -/
theorem matPow_contractive {n : Nat} (M : IMat n)
    (hCon : ∀ v : IVec n, vecNormSq (matVec M v) ≤ vecNormSq v) :
    ∀ (k : Nat) (v : IVec n), vecNormSq (matVec (matPow M k) v) ≤ vecNormSq v := by
  intro k
  induction k with
  | zero =>
    intro v
    simp only [matPow, matVec_matId]
    exact Int.le_refl _
  | succ k ih =>
    intro v
    simp only [matPow, matVec_matMul]
    exact Int.le_trans (ih (matVec M v)) (hCon v)

/-- Exact Nilpotent Inverse `L_2` Norm Bound:
    if `M ^ m = 0` and `M` is `L_2`-contractive (`||M v||_2^2 <= ||v||_2^2`),
    then `||(I - M)^{-1} v||_2^2 <= m^2 * ||v||_2^2` (i.e., `||(I - M)^{-1}||_2 <= m`). -/
theorem nilpotent_inverse_l2_norm_le_m {n : Nat} (M : IMat n) (m : Nat)
    (_hNil : matPow M m = matZero)
    (hCon : ∀ v : IVec n, vecNormSq (matVec M v) ≤ vecNormSq v)
    (v : IVec n) :
    vecNormSq (matVec (matSumPowers M m) v) ≤ (m : Int) * (m : Int) * vecNormSq v := by
  rw [matVec_sumPowers]
  have hCS := finSum_cauchy_schwarz_vec (fun k : Fin m => matVec (matPow M k.val) v)
  have hTerm : finSumInt (fun k : Fin m => vecNormSq (matVec (matPow M k.val) v)) ≤
               finSumInt (fun _ : Fin m => vecNormSq v) :=
    finSumInt_le_finSumInt _ _ (fun k => matPow_contractive M hCon k.val v)
  rw [finSumInt_const] at hTerm
  have hmNonneg : (0 : Int) ≤ (m : Int) := Int.natCast_nonneg m
  have hMul : (m : Int) * finSumInt (fun k : Fin m => vecNormSq (matVec (matPow M k.val) v)) ≤
              (m : Int) * ((m : Int) * vecNormSq v) :=
    Int.mul_le_mul_of_nonneg_left hTerm hmNonneg
  rw [← Int.mul_assoc] at hMul
  exact Int.le_trans hCS hMul

/-- Exact `L_2` Forward Operator Norm Bound `||I - M||_2 <= 2`:
    for any contractive `M`, `||(I - M) v||_2^2 <= 4 * ||v||_2^2`. -/
theorem nilpotent_I_minus_M_l2_le_2 {n : Nat} (M : IMat n)
    (hCon : ∀ v : IVec n, vecNormSq (matVec M v) ≤ vecNormSq v)
    (v : IVec n) :
    vecNormSq (matVec (matSub matId M) v) ≤ 4 * vecNormSq v := by
  rw [matVec_matSub, matVec_matId]
  simp only [vecNormSq, vecSub]
  have hPt : ∀ i : Fin n,
      (v i - matVec M v i) * (v i - matVec M v i) ≤
      2 * (v i * v i) + 2 * (matVec M v i * matVec M v i) := by
    intro i
    let a := v i
    let b := matVec M v i
    have hSq : 0 ≤ (a + b) * (a + b) := int_sq_nonneg (a + b)
    have h1 : (a - b) * (a - b) = a * a - a * b - b * a + b * b := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
    have h2 : (a + b) * (a + b) = a * a + a * b + b * a + b * b := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    change (a - b) * (a - b) ≤ 2 * (a * a) + 2 * (b * b)
    omega
  have hSum := finSumInt_le_finSumInt _ _ hPt
  rw [finSumInt_add, finSumInt_mul_left, finSumInt_mul_left] at hSum
  have hConV : finSumInt (fun i => matVec M v i * matVec M v i) ≤
               finSumInt (fun i => v i * v i) := hCon v
  omega

/-- Combined Exact `L_2` Condition Number Bound `kappa_2(I - M) <= 2 m`:
    for any contractive nilpotent `M` (`M ^ m = 0`), the squared condition-number
    product satisfies `||(I - M) v||_2^2 * ||(I - M)^{-1} w||_2^2 <= (2 m)^2 * ||v||_2^2 * ||w||_2^2`. -/
theorem nilpotent_kappa_l2_le_2m {n : Nat} (M : IMat n) (m : Nat)
    (hNil : matPow M m = matZero)
    (hCon : ∀ v : IVec n, vecNormSq (matVec M v) ≤ vecNormSq v)
    (v w : IVec n) :
    vecNormSq (matVec (matSub matId M) v) * vecNormSq (matVec (matSumPowers M m) w) ≤
    4 * ((m : Int) * (m : Int)) * (vecNormSq v * vecNormSq w) := by
  have h1 := nilpotent_I_minus_M_l2_le_2 M hCon v
  have h2 := nilpotent_inverse_l2_norm_le_m M m hNil hCon w
  have hn1 : 0 ≤ vecNormSq (matVec (matSub matId M) v) := vecNormSq_nonneg _
  have hn2 : 0 ≤ vecNormSq (matVec (matSumPowers M m) w) := vecNormSq_nonneg _
  have hnv : 0 ≤ 4 * vecNormSq v := Int.mul_nonneg (by omega) (vecNormSq_nonneg v)
  have hA : vecNormSq (matVec (matSub matId M) v) * vecNormSq (matVec (matSumPowers M m) w) ≤
            (4 * vecNormSq v) * vecNormSq (matVec (matSumPowers M m) w) :=
    Int.mul_le_mul_of_nonneg_right h1 hn2
  have hB : (4 * vecNormSq v) * vecNormSq (matVec (matSumPowers M m) w) ≤
            (4 * vecNormSq v) * ((m : Int) * (m : Int) * vecNormSq w) :=
    Int.mul_le_mul_of_nonneg_left h2 hnv
  have hRearrange :
      (4 * vecNormSq v) * ((m : Int) * (m : Int) * vecNormSq w) =
      4 * ((m : Int) * (m : Int)) * (vecNormSq v * vecNormSq w) := by
    let mm := (m : Int) * (m : Int)
    let nv := vecNormSq v
    let nw := vecNormSq w
    calc (4 * nv) * (mm * nw)
      _ = 4 * (nv * (mm * nw)) := Int.mul_assoc 4 nv (mm * nw)
      _ = 4 * ((nv * mm) * nw) := by rw [Int.mul_assoc nv mm nw]
      _ = 4 * ((mm * nv) * nw) := by rw [Int.mul_comm nv mm]
      _ = 4 * (mm * (nv * nw)) := by rw [Int.mul_assoc mm nv nw]
      _ = (4 * mm) * (nv * nw) := (Int.mul_assoc 4 mm (nv * nw)).symm
  exact Int.le_trans hA (hRearrange ▸ hB)

/-! ## Section 5: 2-Input Nonlinear Cutwidth Wall, Span Programs, Grover/QAE & Concrete Witnesses -/

/-- Radix-`B` decomposition injecting `Fin (B ^ w)` into `Fin w -> Fin B`. -/
def radixDecomp (B : Nat) (hB : 0 < B) : (w : Nat) → Fin (B ^ w) → (Fin w → Fin B)
  | 0, _, i => Fin.elim0 i
  | w + 1, x, i =>
    if hLast : i.val = w then
      ⟨x.val % B, Nat.mod_lt x.val hB⟩
    else
      radixDecomp B hB w
        ⟨x.val / B, by
          have hlt : x.val < B ^ w * B := Nat.lt_of_lt_of_eq x.isLt (Nat.pow_succ B w)
          rw [Nat.mul_comm] at hlt
          exact Nat.div_lt_of_lt_mul hlt⟩
        ⟨i.val, by have := i.isLt; omega⟩

/-- `radixDecomp` is injective on `Fin (B ^ w)`. -/
theorem radixDecomp_injective (B : Nat) (hB : 0 < B) :
    ∀ (w : Nat) (x y : Fin (B ^ w)),
      radixDecomp B hB w x = radixDecomp B hB w y → x = y := by
  intro w
  induction w with
  | zero =>
    intro x y _
    apply Fin.ext
    have hx : x.val < 1 := x.isLt
    have hy : y.val < 1 := y.isLt
    omega
  | succ w ih =>
    intro x y hEq
    have hModEq : x.val % B = y.val % B := by
      have hAtLast := congrFun hEq ⟨w, Nat.lt_succ_self w⟩
      simp only [radixDecomp, dite_true] at hAtLast
      exact congrArg Fin.val hAtLast
    have hDivFun :
        radixDecomp B hB w ⟨x.val / B, by
          have hlt : x.val < B ^ w * B := Nat.lt_of_lt_of_eq x.isLt (Nat.pow_succ B w)
          rw [Nat.mul_comm] at hlt; exact Nat.div_lt_of_lt_mul hlt⟩ =
        radixDecomp B hB w ⟨y.val / B, by
          have hlt : y.val < B ^ w * B := Nat.lt_of_lt_of_eq y.isLt (Nat.pow_succ B w)
          rw [Nat.mul_comm] at hlt; exact Nat.div_lt_of_lt_mul hlt⟩ := by
      funext j
      have hAtJ := congrFun hEq ⟨j.val, Nat.lt_trans j.isLt (Nat.lt_succ_self w)⟩
      have hNe : j.val ≠ w := Nat.ne_of_lt j.isLt
      simp only [radixDecomp, hNe, dite_false] at hAtJ
      exact hAtJ
    have hDivFin := ih _ _ hDivFun
    have hDivEq : x.val / B = y.val / B := by
      simpa using congrArg Fin.val hDivFin
    apply Fin.ext
    have hx := Nat.div_add_mod x.val B
    have hy := Nat.div_add_mod y.val B
    rw [← hx, ← hy, hDivEq, hModEq]

/-- 2-Input Nonlinear Cutwidth Hilbert-Dimension Wall:
    any injective linearization map on a cut of `W_cut` live `b`-bit edges separating
    all `(2 ^ b) ^ W_cut` cut configurations forces Hilbert dimension
    `N_state >= 2 ^ (W_cut * b)` and quantum register space `S_quant = log_2 N_state >= W_cut * b`. -/
theorem nonlinear_cutwidth_injective_dim_ge {W_cut b N_state : Nat}
    (enc : (Fin W_cut → Fin (2 ^ b)) → Fin N_state)
    (hInj : ∀ c1 c2, enc c1 = enc c2 → c1 = c2) :
    2 ^ (W_cut * b) ≤ N_state ∧ W_cut * b ≤ Nat.log2 N_state := by
  have hBpos : 0 < 2 ^ b := Nat.pow_pos (by omega)
  let comp : Fin ((2 ^ b) ^ W_cut) → Fin N_state :=
    fun x => enc (radixDecomp (2 ^ b) hBpos W_cut x)
  have hCompInj : ∀ x y, comp x = comp y → x = y := by
    intro x y hxy
    exact radixDecomp_injective (2 ^ b) hBpos W_cut x y (hInj _ _ hxy)
  have hCard : (2 ^ b) ^ W_cut ≤ N_state := fin_inj_card_le comp hCompInj
  have hPow : 2 ^ (W_cut * b) = (2 ^ b) ^ W_cut := by
    rw [Nat.mul_comm, Nat.pow_mul]
  rw [← hPow] at hCard
  exact ⟨hCard, le_log2_of_two_pow_le hCard⟩

/-- Span-Program Depth Unrolling Wall:
    if depth-`h` composition multiplies witness size to `S_SP >= 2 ^ h`, then
    the required qubit register size `log_2 S_SP >= h` (conserving `alpha = 1`). -/
theorem span_program_depth_unrolling_wall {h S_SP : Nat} (hSP : 2 ^ h ≤ S_SP) :
    h ≤ Nat.log2 S_SP :=
  le_log2_of_two_pow_le hSP

/-- Grover / Quantum Amplitude Estimation Zero Space Reduction:
    quadratic query speedup `Q_grover = 2 ^ (S / 2)` (`Q_grover ^ 2 <= 2 ^ S`)
    operates over the same `S`-qubit Hilbert space `N = 2 ^ S` (`log_2 N = S`),
    yielding zero qubit space reduction (`S_out = S`). -/
theorem grover_qae_zero_space_reduction (S : Nat) :
    (2 ^ (S / 2)) ^ 2 ≤ 2 ^ S ∧ Nat.log2 (2 ^ S) = S := by
  constructor
  · rw [← Nat.pow_mul]
    exact Nat.pow_le_pow_right (by omega) (by omega)
  · exact log2_two_pow S

/-- Exact `4 x 4` lower-shift matrix representing a 4-layer unary/linear chain. -/
def shiftChain4 : IMat 4 :=
  fun i j => if j.val + 1 = i.val then 1 else 0

/-- Concrete Witness 1 (Linear/Nilpotent Side):
    `shiftChain4` is strictly nilpotent (`M ^ 4 = 0`), `L_2`-contractive, has exact
    Neumann inverse `sum_{k < 4} M ^ k`, and satisfies `kappa_2(I - M) <= 8`
    (squared bound `<= 64`). -/
theorem shift_chain_4_nilpotent :
    matPow shiftChain4 4 = matZero ∧
    (∀ v : IVec 4, vecNormSq (matVec shiftChain4 v) ≤ vecNormSq v) ∧
    matMul (matSub matId shiftChain4) (matSumPowers shiftChain4 4) = matId ∧
    (∀ v w : IVec 4,
      vecNormSq (matVec (matSub matId shiftChain4) v) *
      vecNormSq (matVec (matSumPowers shiftChain4 4) w) ≤
      64 * (vecNormSq v * vecNormSq w)) := by
  have hNil : matPow shiftChain4 4 = matZero := by
    funext i j
    exact (by decide : ∀ a b : Fin 4, matPow shiftChain4 4 a b = matZero a b) i j
  have hCon : ∀ v : IVec 4, vecNormSq (matVec shiftChain4 v) ≤ vecNormSq v := by
    intro v
    have hLHS : vecNormSq (matVec shiftChain4 v) =
        v 0 * v 0 + v 1 * v 1 + v 2 * v 2 := by
      simp only [vecNormSq, matVec, shiftChain4, finSumInt, Fin.castSucc, Fin.last]
      simp [Int.mul_zero, Int.zero_mul, Int.one_mul, Int.add_zero, Int.zero_add]
    have hRHS : vecNormSq v =
        v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3 := by
      simp only [vecNormSq, finSumInt, Fin.castSucc, Fin.last, Fin.castAdd]
      simp [Int.zero_add]
    have hSq3 : 0 ≤ v 3 * v 3 := int_sq_nonneg (v 3)
    omega
  have hInv := (nilpotent_neumann_inverse shiftChain4 4 hNil).1
  have hKappa : ∀ v w : IVec 4,
      vecNormSq (matVec (matSub matId shiftChain4) v) *
      vecNormSq (matVec (matSumPowers shiftChain4 4) w) ≤
      64 * (vecNormSq v * vecNormSq w) := by
    intro v w
    simpa using nilpotent_kappa_l2_le_2m shiftChain4 4 hNil hCon v w
  exact ⟨hNil, hCon, hInv, hKappa⟩

/-- Concrete Witness 2 (2-Input Nonlinear Cutwidth Side):
    at `W_cut = 2, b = 2`, any injective linearization map over the 16 cut
    configurations requires Hilbert dimension `N_state >= 16` (`>= 4` qubits). -/
theorem nonlinear_cut_w2_b2_dim_16 {N_state : Nat}
    (enc : (Fin 2 → Fin (2 ^ 2)) → Fin N_state)
    (hInj : ∀ c1 c2, enc c1 = enc c2 → c1 = c2) :
    16 ≤ N_state ∧ 4 ≤ Nat.log2 N_state := by
  have h := nonlinear_cutwidth_injective_dim_ge (W_cut := 2) (b := 2) enc hInj
  simpa using h

end Wall2N23
