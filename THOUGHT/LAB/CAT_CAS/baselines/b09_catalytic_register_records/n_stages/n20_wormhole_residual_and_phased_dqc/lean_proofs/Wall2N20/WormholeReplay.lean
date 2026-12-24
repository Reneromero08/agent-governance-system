/-!
  Wall2N20/WormholeReplay.lean

  Zero-Mathlib Lean 4.35.0 formalization of Stage N20 Part 1:
  Wormhole Anchor+Residual `beta = 1` Factored Replay (Theorems 1A, 1B, 1C),
  implementing every sharpening and guardrail from strategist audit #167:

  1. Theorem 1A (Windowed Active-Cell Locality + Time-Cap Visit Cut at
     `beta = 1, alpha = 1, c_max >= 2`):
     - Offset-averaging existence (`exists_good_offset_single_tape`,
       `exists_good_offset_k_tapes`) + time-cap segment splitting
       (`splitTimeCap_all_le_b`, `splitTimeCap_cuts_bound`) + cleared integer
       visit-count bound `b * R <= b + (k + 1) * T` (`time_cap_visit_count_bound`).
     - Canonical strictly-sorted sparse active-cell list `(pos, oldVal, newVal)`
       with NO duplicate positions (`strictlySortedFrom_nodup_pos`,
       `strictlySortedFrom_eq_of_mem_iff`), `P^{(1)}` rejecting both untouched
       listed cells AND accessed unlisted cells (plus Guard 1/2), exact iff
       uniqueness (`sparse_visit_iff_true_trace`) + char-2 sum extraction
       (`char2_sparse_sum_unique_witness`).
     - Non-vacuous negative control (`sparse_dummy_entry_causes_mod2_cancellation`):
       omitting the "all listed cells touched" check admits a forged dummy entry
       alongside `L_true` causing `1 + 1 = 0` mod-2 cancellation.

  2. Theorem 1B (Wormhole Anchor `U_e` + Transport `R_t` + Sparse Residual `delta_t`
     at `beta = 1, alpha = 1, c_max >= 2`, ALL `b` Cells Read & Written):
     - Exact decode `wormholeDecode U R r delta = wxor (R r U) delta` and exact
       lex-min canonicality `(wt(delta), r)` (`wormhole_canon_encode_unique`,
       `wormhole_canon_encode_exists`).
     - Full `P^{(1)} + P^{(sec)}` canonical replay iff uniqueness
       (`wormhole_replay_iff_true_trace`) + char-2 sum extraction
       (`char2_wormhole_sum_unique_witness`).
     - General collision lemma (`wormhole_collision_of_close_transports`) +
       concrete non-vacuous negative control (`wormhole_noncanonical_collision_cancels`):
       when `wt(R_a(U_e) XOR R_b(U_e)) <= 2 u` and canonical tie-breaking is
       dropped, a single true block admits two distinct sparse encodings causing
       `1 + 1 = 0` mod-2 cancellation, whereas lex-min canonicality restores
       exact uniqueness.

  3. Theorem 1C (Exact Incompressibility Wall) & Exponents:
     - Elementary finite non-surjectivity (`fin_not_surjective_of_lt`),
       exact cardinality bounds (`codec_missing_blocks`,
       `multiblock_incompressibility`), and explicit decoder non-surjectivity
       (`multiblock_decoder_not_surjective`, `incompressibility_residual_lower_bound`).
     - Single-level factored balance `b = (R * w_v)^{2/3}` (`wormhole_balance_identity`),
       cleared iff `2 / (5 - 2*rho) < 1/2 <-> 2 * rho < d` (`wormhole_sub_sqrt_iff`),
       and 0-axiom witnesses (`rho = 0 -> 2/5`, `rho = 1/3 -> 6/13 < 1/2`,
       boundary `rho = 1/2 -> 1/2`, incompressible `rho = 1 -> 2/3 > 1/2`).
-/

namespace Wall2N20

-- ============================================================================
-- Section 1: Finite Helpers, Bit-Vector Algebra & Characteristic-2 Sums
-- ============================================================================

/-- Boolean universal quantifier over `Fin n`. -/
def allFin : {n : Nat} -> (Fin n -> Bool) -> Bool
  | 0, _ => true
  | n + 1, p => allFin (fun i : Fin n => p i.castSucc) && p ⟨n, Nat.lt_succ_self n⟩

theorem allFin_eq_true_iff {n : Nat} (p : Fin n -> Bool) :
    allFin p = true ↔ ∀ i : Fin n, p i = true := by
  induction n with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ n ih =>
    simp only [allFin, Bool.and_eq_true]
    rw [ih (fun i : Fin n => p i.castSucc)]
    constructor
    · rintro ⟨hpref, hlast⟩ i
      by_cases hi : i.val = n
      · have heq : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hi
        rw [heq]; exact hlast
      · have hlt : i.val < n := by omega
        have heq : i = (⟨i.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
        rw [heq]; exact hpref ⟨i.val, hlt⟩
    · intro hall
      exact ⟨fun i => hall i.castSucc, hall ⟨n, Nat.lt_succ_self n⟩⟩

/-- Finite sum over `Fin n`. -/
def finSum : {n : Nat} -> (Fin n -> Nat) -> Nat
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_const (n c : Nat) : finSum (fun _ : Fin n => c) = n * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih => simp only [finSum, ih, Nat.succ_mul]

theorem finSum_le_finSum {n : Nat} {f g : Fin n -> Nat} (h : ∀ i : Fin n, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨n, Nat.lt_succ_self n⟩
    omega

theorem finSum_mul_left {n : Nat} (c : Nat) (f : Fin n -> Nat) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Nat.mul_add]

/-- Every nonempty finite function `f : Fin n -> Nat` attains its minimum. -/
theorem exists_min_fin {n : Nat} (hn : 0 < n) (f : Fin n -> Nat) :
    ∃ i : Fin n, ∀ j : Fin n, f i ≤ f j := by
  induction n with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero =>
      refine ⟨⟨0, Nat.lt_succ_self 0⟩, fun j => ?_⟩
      have hj : j = ⟨0, Nat.lt_succ_self 0⟩ := Fin.ext (by omega)
      rw [hj]
      exact Nat.le_refl _
    | succ m' =>
      obtain ⟨i0, hi0⟩ := ih (Nat.succ_pos m') (fun j : Fin (m' + 1) => f j.castSucc)
      let last : Fin (m' + 2) := ⟨m' + 1, Nat.lt_succ_self (m' + 1)⟩
      by_cases hle : f i0.castSucc ≤ f last
      · refine ⟨i0.castSucc, fun j => ?_⟩
        by_cases hj : j.val = m' + 1
        · have heq : j = last := Fin.ext hj
          rw [heq]; exact hle
        · have hlt : j.val < m' + 1 := by omega
          have heq : j = (⟨j.val, hlt⟩ : Fin (m' + 1)).castSucc := Fin.ext rfl
          rw [heq]; exact hi0 ⟨j.val, hlt⟩
      · refine ⟨last, fun j => ?_⟩
        by_cases hj : j.val = m' + 1
        · have heq : j = last := Fin.ext hj
          rw [heq]; exact Nat.le_refl _
        · have hlt : j.val < m' + 1 := by omega
          have heq : j = (⟨j.val, hlt⟩ : Fin (m' + 1)).castSucc := Fin.ext rfl
          rw [heq]
          have hsub := hi0 ⟨j.val, hlt⟩
          omega

/-- Finite averaging / pigeonhole: if `0 < n` and `finSum f <= B`, then some `i`
    satisfies `n * f i <= B`. -/
theorem exists_le_avg_fin {n : Nat} (hn : 0 < n) (f : Fin n -> Nat) (B : Nat)
    (hsum : finSum f ≤ B) :
    ∃ i : Fin n, n * f i ≤ B := by
  obtain ⟨i, hi⟩ := exists_min_fin hn f
  refine ⟨i, ?_⟩
  calc
    n * f i = finSum (fun _ : Fin n => f i) := (finSum_const n (f i)).symm
    _ ≤ finSum f := finSum_le_finSum hi
    _ ≤ B := hsum

/-- Exact `w`-bit word in characteristic 2 (`GF(2)^w`). -/
abbrev Word (w : Nat) : Type := Fin w -> Bool

/-- Zero word in `GF(2)^w`. -/
def wzero (w : Nat) : Word w := fun _ => false

/-- Bitwise XOR in `GF(2)^w`. -/
def wxor {w : Nat} (a b : Word w) : Word w := fun i => xor (a i) (b i)

theorem wxor_assoc {w : Nat} (a b c : Word w) :
    wxor (wxor a b) c = wxor a (wxor b c) := by
  funext i
  simp only [wxor]
  cases a i <;> cases b i <;> cases c i <;> rfl

theorem wxor_comm {w : Nat} (a b : Word w) :
    wxor a b = wxor b a := by
  funext i
  simp only [wxor]
  cases a i <;> cases b i <;> rfl

theorem wxor_self {w : Nat} (a : Word w) :
    wxor a a = wzero w := by
  funext i
  simp only [wxor, wzero]
  cases a i <;> rfl

theorem wxor_zero_left {w : Nat} (a : Word w) :
    wxor (wzero w) a = a := by
  funext i
  simp only [wxor, wzero]
  cases a i <;> rfl

theorem wxor_zero_right {w : Nat} (a : Word w) :
    wxor a (wzero w) = a := by
  funext i
  simp only [wxor, wzero]
  cases a i <;> rfl

theorem wxor_cancel_left {w : Nat} (a x y : Word w) (h : wxor a x = wxor a y) : x = y := by
  calc
    x = wxor (wzero w) x := (wxor_zero_left x).symm
    _ = wxor (wxor a a) x := by rw [wxor_self]
    _ = wxor a (wxor a x) := wxor_assoc a a x
    _ = wxor a (wxor a y) := by rw [h]
    _ = wxor (wxor a a) y := (wxor_assoc a a y).symm
    _ = wxor (wzero w) y := by rw [wxor_self]
    _ = y := wxor_zero_left y

/-- Hamming weight of a `b`-bit word. -/
def hammingWt {b : Nat} (x : Word b) : Nat :=
  finSum (fun i : Fin b => if x i then 1 else 0)

theorem hammingWt_zero (b : Nat) : hammingWt (wzero b) = 0 := by
  unfold hammingWt wzero
  have h : finSum (fun _ : Fin b => (0 : Nat)) = b * 0 := finSum_const b 0
  simpa using h

theorem hammingWt_le_len {b : Nat} (x : Word b) : hammingWt x ≤ b := by
  unfold hammingWt
  calc
    finSum (fun i : Fin b => if x i then 1 else 0)
        ≤ finSum (fun _ : Fin b => (1 : Nat)) := by
          apply finSum_le_finSum
          intro i; cases x i <;> decide
    _ = b * 1 := finSum_const b 1
    _ = b := Nat.mul_one b

/-- Point update on a `Fin b -> α` vector. -/
def updateFin {b : Nat} {α : Type} (f : Fin b -> α) (idx : Fin b) (v : α) : Fin b -> α :=
  fun i => if i = idx then v else f i

/-- Characteristic-2 XOR sum of `outWord c` over all `c` in `cands` where `acc c = true`. -/
def xorSum {α : Type} {w : Nat} (acc : α -> Bool) (outWord : α -> Word w) : List α -> Word w
  | [] => wzero w
  | c :: cs =>
    if acc c then wxor (outWord c) (xorSum acc outWord cs) else xorSum acc outWord cs

theorem xorSum_all_false {α : Type} {w : Nat} (acc : α -> Bool) (outWord : α -> Word w)
    (cands : List α) (h : ∀ c ∈ cands, acc c = false) :
    xorSum acc outWord cands = wzero w := by
  induction cands with
  | nil => rfl
  | cons c cs ih =>
    simp only [xorSum]
    have hc : acc c = false := h c (List.Mem.head _)
    rw [hc]
    exact ih (fun x hx => h x (List.Mem.tail _ hx))

/-- **Characteristic-2 Sum Unique-Witness Extraction:**
    If `cands` has no duplicates (`Nodup`), contains `target`, and `acc c = true ↔ c = target`,
    then summing `outWord c` in `GF(2)^w` over all `c ∈ cands` with `acc c = true`
    yields EXACTLY `outWord target`. -/
theorem char2_sum_unique_witness {α : Type} {w : Nat}
    (acc : α -> Bool) (outWord : α -> Word w)
    (cands : List α) (target : α)
    (hNodup : cands.Nodup)
    (hMem : target ∈ cands)
    (hUnique : ∀ c, acc c = true ↔ c = target) :
    xorSum acc outWord cands = outWord target := by
  induction cands with
  | nil => cases hMem
  | cons c cs ih =>
    have hPair := List.nodup_cons.mp hNodup
    simp only [xorSum]
    by_cases hct : c = target
    · subst hct
      have ha : acc c = true := (hUnique c).mpr rfl
      simp only [ha, ite_true]
      have hRestFalse : ∀ x ∈ cs, acc x = false := by
        intro x hx
        cases hax : acc x with
        | false => rfl
        | true =>
          have hxc : x = c := (hUnique x).mp hax
          subst hxc
          exact False.elim (hPair.1 hx)
      rw [xorSum_all_false acc outWord cs hRestFalse, wxor_zero_right]
    · have ha : acc c = false := by
        cases hax : acc c with
        | false => rfl
        | true => exact False.elim (hct ((hUnique c).mp hax))
      simp only [ha, Bool.false_eq_true, ite_false]
      have hInTail : target ∈ cs := by
        cases hMem with
        | head => exact False.elim (hct rfl)
        | tail _ h => exact h
      exact ih hPair.2 hInTail

/-- **Characteristic-2 Duplicate Cancellation Lemma:**
    If two distinct accepted candidates `c1, c2` yield the same output word `outW`,
    their char-2 sum cancels to `wzero w` (`1 + 1 = 0`). -/
theorem xorSum_two_equal_cancels {α : Type} {w : Nat}
    (acc : α -> Bool) (outWord : α -> Word w) (c1 c2 : α)
    (h1 : acc c1 = true) (h2 : acc c2 = true) (heq : outWord c1 = outWord c2) :
    xorSum acc outWord [c1, c2] = wzero w := by
  simp only [xorSum, h1, h2, ite_true, wxor_zero_right, heq, wxor_self]

-- ============================================================================
-- Section 2: Theorem 1A — Time-Cap Visit Cut & Windowed Active-Cell Locality
-- ============================================================================

/-- **Single-Tape Offset Averaging (`exists_good_offset_single_tape`):**
    If summing boundary crossings over all `b` offsets `a ∈ Fin b` totals `<= T`,
    then there exists an offset `a : Fin b` with `b * crossings a <= T`. -/
theorem exists_good_offset_single_tape {b T : Nat} (hb : 0 < b)
    (crossings : Fin b -> Nat) (hsum : finSum crossings ≤ T) :
    ∃ a : Fin b, b * crossings a ≤ T :=
  exists_le_avg_fin hb crossings T hsum

/-- **Multi-Tape Offset Averaging (`exists_good_offset_k_tapes`):**
    For `k` tapes whose per-tape crossing counts each sum to `<= T` over `b` offsets,
    there exists a tuple of offsets `offs : Fin k -> Fin b` whose total crossing
    count satisfies `b * totalCrossings <= k * T`. -/
theorem exists_good_offset_k_tapes {k b T : Nat} (hb : 0 < b)
    (crossings : Fin k -> Fin b -> Nat)
    (hsum : ∀ j : Fin k, finSum (crossings j) ≤ T) :
    ∃ offs : Fin k -> Fin b, b * finSum (fun j : Fin k => crossings j (offs j)) ≤ k * T := by
  induction k with
  | zero =>
    refine ⟨fun j => Fin.elim0 j, ?_⟩
    simp [finSum]
  | succ k ih =>
    obtain ⟨offsPrev, hPrev⟩ :=
      ih (fun j : Fin k => crossings j.castSucc) (fun j => hsum j.castSucc)
    obtain ⟨aLast, hLast⟩ :=
      exists_good_offset_single_tape hb (crossings ⟨k, Nat.lt_succ_self k⟩)
        (hsum ⟨k, Nat.lt_succ_self k⟩)
    let offs : Fin (k + 1) -> Fin b := fun j =>
      if h : j.val < k then offsPrev ⟨j.val, h⟩ else aLast
    refine ⟨offs, ?_⟩
    have hEqPrev :
        (fun j : Fin k => crossings j.castSucc (offs j.castSucc)) =
        (fun j : Fin k => crossings j.castSucc (offsPrev j)) := by
      funext j
      dsimp only [offs]
      simp [j.isLt]
    have hEqLast : offs ⟨k, Nat.lt_succ_self k⟩ = aLast := by
      dsimp only [offs]
      simp
    simp only [finSum, hEqPrev, hEqLast]
    rw [Nat.mul_add, Nat.succ_mul]
    omega

/-- **Theorem 1A Time-Cap Visit Count Bound (`time_cap_visit_count_bound`):**
    Combining `C` boundary crossings (`b * C <= k * T`) with `D` time-cap cuts
    of duration `b` (`b * D <= T`), the total visit count `R = 1 + C + D` obeys
    the cleared integer bound `b * R <= b + (k + 1) * T` (i.e., `R <= 1 + (k + 1) T / b`). -/
theorem time_cap_visit_count_bound (b k T C D R : Nat)
    (hC : b * C ≤ k * T) (hD : b * D ≤ T) (hR : R = 1 + C + D) :
    b * R ≤ b + (k + 1) * T := by
  subst hR
  have h1 : b * (1 + C + D) = b + b * C + b * D := by
    rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]
  have h2 : (k + 1) * T = k * T + T := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Split a duration `len` into time-capped visits each of duration `<= b`
    (assuming `0 < b`). Returns the list of visit durations. -/
def splitTimeCap (b : Nat) (hb : 0 < b) : Nat -> List Nat
  | len =>
    if hle : len ≤ b then
      [len]
    else
      have hlt : len - b < len := by omega
      b :: splitTimeCap b hb (len - b)
termination_by len => len

/-- Every time-capped visit produced by `splitTimeCap` has duration `<= b`. -/
theorem splitTimeCap_all_le_b (b : Nat) (hb : 0 < b) (len : Nat) :
    ∀ d ∈ splitTimeCap b hb len, d ≤ b := by
  by_cases hle : len ≤ b
  · rw [splitTimeCap]
    simp only [hle, dite_true]
    intro d hd
    cases hd with
    | head => exact hle
    | tail _ hnil => cases hnil
  · rw [splitTimeCap]
    simp only [hle, dite_false]
    have _hlt : len - b < len := by omega
    intro d hd
    cases hd with
    | head => exact Nat.le_refl b
    | tail _ htail => exact splitTimeCap_all_le_b b hb (len - b) d htail
termination_by len

/-- Sum of durations in `splitTimeCap` equals `len`. -/
def listSum : List Nat -> Nat
  | [] => 0
  | x :: xs => x + listSum xs

theorem splitTimeCap_sum (b : Nat) (hb : 0 < b) (len : Nat) :
    listSum (splitTimeCap b hb len) = len := by
  by_cases hle : len ≤ b
  · rw [splitTimeCap]
    simp [hle, listSum]
  · rw [splitTimeCap]
    simp only [hle, dite_false, listSum]
    have _hlt : len - b < len := by omega
    have hih := splitTimeCap_sum b hb (len - b)
    omega
termination_by len

/-- Number of extra time-cap cuts `(splitTimeCap b hb len).length - 1` satisfies
    `b * extraCuts <= len`, guaranteeing at most `T / b` extra cuts across all segments. -/
theorem splitTimeCap_cuts_bound (b : Nat) (hb : 0 < b) (len : Nat) :
    b * ((splitTimeCap b hb len).length - 1) ≤ len := by
  by_cases hle : len ≤ b
  · rw [splitTimeCap]
    simp [hle]
  · rw [splitTimeCap]
    simp only [hle, dite_false, List.length_cons]
    have _hlt : len - b < len := by omega
    have hne : 1 ≤ (splitTimeCap b hb (len - b)).length := by
      rw [splitTimeCap]
      dsimp only
      split <;> simp
    have hih := splitTimeCap_cuts_bound b hb (len - b)
    have hlen : (splitTimeCap b hb (len - b)).length =
        1 + ((splitTimeCap b hb (len - b)).length - 1) := by omega
    have hmul : b * (splitTimeCap b hb (len - b)).length =
        b + b * ((splitTimeCap b hb (len - b)).length - 1) := by
      conv => lhs; rw [hlen]
      rw [Nat.mul_add, Nat.mul_one]
    simp only [Nat.add_sub_cancel]
    omega
termination_by len

/-- Sparse active-cell entry `(pos, oldVal, newVal)` for Theorem 1A. -/
structure SparseCell where
  pos : Nat
  oldVal : Bool
  newVal : Bool
  deriving DecidableEq

/-- Strictly increasing position invariant on `[lo, hi)` (forbids duplicates & out-of-range). -/
def strictlySortedFrom (lo hi : Nat) : List SparseCell -> Bool
  | [] => true
  | c :: rest =>
    decide (lo ≤ c.pos) && decide (c.pos < hi) && strictlySortedFrom (c.pos + 1) hi rest

/-- Canonical sparse list predicate on a `b`-cell block. -/
def isCanonSparse (b : Nat) (L : List SparseCell) : Bool :=
  strictlySortedFrom 0 b L

theorem strictlySortedFrom_mem_bounds {lo hi : Nat} {L : List SparseCell}
    (hs : strictlySortedFrom lo hi L = true) {c : SparseCell} (hm : c ∈ L) :
    lo ≤ c.pos ∧ c.pos < hi := by
  induction L generalizing lo with
  | nil => cases hm
  | cons x xs ih =>
    simp only [strictlySortedFrom, Bool.and_eq_true, decide_eq_true_eq] at hs
    cases hm with
    | head => exact hs.1
    | tail _ htail =>
      have hb := ih hs.2 htail
      omega

/-- Strictly sorted sparse lists have NO duplicate cell positions. -/
theorem strictlySortedFrom_nodup_pos {lo hi : Nat} {L : List SparseCell}
    (hs : strictlySortedFrom lo hi L = true) {c1 c2 : SparseCell}
    (h1 : c1 ∈ L) (h2 : c2 ∈ L) (hpos : c1.pos = c2.pos) : c1 = c2 := by
  induction L generalizing lo with
  | nil => cases h1
  | cons x xs ih =>
    simp only [strictlySortedFrom, Bool.and_eq_true, decide_eq_true_eq] at hs
    cases h1 with
    | head =>
      cases h2 with
      | head => rfl
      | tail _ h2t =>
        have hb := strictlySortedFrom_mem_bounds hs.2 h2t
        omega
    | tail _ h1t =>
      cases h2 with
      | head =>
        have hb := strictlySortedFrom_mem_bounds hs.2 h1t
        omega
      | tail _ h2t =>
        exact ih hs.2 h1t h2t

/-- Two strictly sorted sparse lists with the exact same membership set are identical. -/
theorem strictlySortedFrom_eq_of_mem_iff {lo hi : Nat} {L1 L2 : List SparseCell}
    (hs1 : strictlySortedFrom lo hi L1 = true)
    (hs2 : strictlySortedFrom lo hi L2 = true)
    (hiff : ∀ c, c ∈ L1 ↔ c ∈ L2) :
    L1 = L2 := by
  induction L1 generalizing lo L2 with
  | nil =>
    cases L2 with
    | nil => rfl
    | cons y ys =>
      have hy : y ∈ ([] : List SparseCell) := (hiff y).mpr (List.Mem.head _)
      cases hy
  | cons x xs ih =>
    cases L2 with
    | nil =>
      have hx : x ∈ ([] : List SparseCell) := (hiff x).mp (List.Mem.head _)
      cases hx
    | cons y ys =>
      simp only [strictlySortedFrom, Bool.and_eq_true, decide_eq_true_eq] at hs1 hs2
      have hxy : x = y := by
        have hx2 : x ∈ y :: ys := (hiff x).mp (List.Mem.head _)
        have hy1 : y ∈ x :: xs := (hiff y).mpr (List.Mem.head _)
        cases hx2 with
        | head => rfl
        | tail _ hxt =>
          cases hy1 with
          | head => rfl
          | tail _ hyt =>
            have b1 := strictlySortedFrom_mem_bounds hs2.2 hxt
            have b2 := strictlySortedFrom_mem_bounds hs1.2 hyt
            omega
      subst hxy
      congr 1
      apply ih hs1.2 hs2.2
      intro c
      constructor
      · intro hc
        have hb := strictlySortedFrom_mem_bounds hs1.2 hc
        have hc2 : c ∈ x :: ys := (hiff c).mp (List.Mem.tail _ hc)
        cases hc2 with
        | head => omega
        | tail _ hct => exact hct
      · intro hc
        have hb := strictlySortedFrom_mem_bounds hs2.2 hc
        have hc1 : c ∈ x :: xs := (hiff c).mpr (List.Mem.tail _ hc)
        cases hc1 with
        | head => omega
        | tail _ hct => exact hct

/-- Lookup `(oldVal, newVal)` by cell position `p` in a sparse list. -/
def lookupSparse : List SparseCell -> Nat -> Option (Bool × Bool)
  | [], _ => none
  | c :: rest, p => if c.pos == p then some (c.oldVal, c.newVal) else lookupSparse rest p

theorem lookupSparse_some_of_mem {lo hi : Nat} {L : List SparseCell}
    (hs : strictlySortedFrom lo hi L = true) {c : SparseCell} (hm : c ∈ L) :
    lookupSparse L c.pos = some (c.oldVal, c.newVal) := by
  induction L generalizing lo with
  | nil => cases hm
  | cons x xs ih =>
    simp only [strictlySortedFrom, Bool.and_eq_true, decide_eq_true_eq] at hs
    simp only [lookupSparse]
    cases hm with
    | head => simp
    | tail _ htail =>
      have hb := strictlySortedFrom_mem_bounds hs.2 htail
      have hne : (x.pos == c.pos) = false := by
        cases h : (x.pos == c.pos) with
        | false => rfl
        | true =>
          have heq : x.pos = c.pos := beq_iff_eq.mp h
          omega
      rw [hne]
      exact ih hs.2 htail

theorem mem_of_lookupSparse_some {L : List SparseCell} {p : Nat} {o n : Bool}
    (hl : lookupSparse L p = some (o, n)) :
    SparseCell.mk p o n ∈ L := by
  induction L with
  | nil => simp [lookupSparse] at hl
  | cons x xs ih =>
    simp only [lookupSparse] at hl
    cases h : (x.pos == p) with
    | true =>
      rw [h] at hl
      have hp : x.pos = p := beq_iff_eq.mp h
      injection hl with hpair
      have ho : x.oldVal = o := congrArg Prod.fst hpair
      have hn : x.newVal = n := congrArg Prod.snd hpair
      have hx : x = SparseCell.mk p o n := by
        cases x; simp only at hp ho hn; subst hp; subst ho; subst hn; rfl
      rw [← hx]
      exact List.Mem.head _
    | false =>
      rw [h] at hl
      exact List.Mem.tail _ (ih hl)

/-- `P^{(sec)}` check: every listed cell's `oldVal` matches the starting block `B`. -/
def sparseMatchesBlock {b : Nat} (B : Word b) : List SparseCell -> Bool
  | [] => true
  | c :: rest =>
    if hlt : c.pos < b then
      (B ⟨c.pos, hlt⟩ == c.oldVal) && sparseMatchesBlock B rest
    else
      false

theorem sparseMatchesBlock_iff {b : Nat} (B : Word b) (L : List SparseCell) :
    sparseMatchesBlock B L = true ↔
      ∀ c ∈ L, ∃ hlt : c.pos < b, B ⟨c.pos, hlt⟩ = c.oldVal := by
  induction L with
  | nil =>
    constructor
    · intro _ c hc; cases hc
    · intro _; rfl
  | cons x xs ih =>
    simp only [sparseMatchesBlock]
    split
    · rename_i hlt
      simp only [Bool.and_eq_true, beq_iff_eq]
      rw [ih]
      constructor
      · rintro ⟨hx, hxs⟩ c hc
        cases hc with
        | head => exact ⟨hlt, hx⟩
        | tail _ hct => exact hxs c hct
      · intro hall
        obtain ⟨_, hx⟩ := hall x (List.Mem.head _)
        exact ⟨hx, fun c hc => hall c (List.Mem.tail _ hc)⟩
    · rename_i hge
      constructor
      · intro hf; cases hf
      · intro hall
        obtain ⟨hlt, _⟩ := hall x (List.Mem.head _)
        exact False.elim (hge hlt)

/-- Deterministic local visit transition inside a `b`-cell block. -/
structure LocalBlockMachine (b numCtrl : Nat) where
  step : Nat -> Fin numCtrl -> Bool -> (Fin numCtrl × Bool × Fin b)

/-- Reference true visit execution on block `B` for `len` steps starting at `(z0, pos0)`.
    Returns `(z_end, pos_end, B_end, touched)`. -/
def runTrueBlockVisit {b numCtrl : Nat} (M : LocalBlockMachine b numCtrl) :
    Nat -> Fin numCtrl -> Fin b -> Word b -> (Fin b -> Bool) ->
    (Fin numCtrl × Fin b × Word b × (Fin b -> Bool))
  | 0, z, pos, B, touched => (z, pos, B, touched)
  | t + 1, z, pos, B, touched =>
    let (z1, pos1, B1, touched1) := runTrueBlockVisit M t z pos B touched
    let readBit := B1 pos1
    let (z2, writeBit, pos2) := M.step t z1 readBit
    let B2 := updateFin B1 pos1 writeBit
    let touched2 := updateFin touched1 pos1 true
    (z2, pos2, B2, touched2)

/-- Extract the canonical strictly-sorted sparse active-cell list from `[lo..b-1]`. -/
def extractSparseAux {b : Nat} (B_init B_end : Word b) (touched : Fin b -> Bool) :
    (k : Nat) -> k ≤ b -> List SparseCell
  | 0, _ => []
  | k + 1, hk =>
    let idx : Fin b := ⟨b - (k + 1), by omega⟩
    let rest := extractSparseAux B_init B_end touched k (by omega)
    if touched idx then
      ⟨idx.val, B_init idx, B_end idx⟩ :: rest
    else
      rest

def extractTrueSparse {b : Nat} (B_init B_end : Word b) (touched : Fin b -> Bool) :
    List SparseCell :=
  extractSparseAux B_init B_end touched b (Nat.le_refl b)

theorem extractSparseAux_sorted {b : Nat} (B_init B_end : Word b) (touched : Fin b -> Bool) :
    ∀ (k : Nat) (hk : k ≤ b),
      strictlySortedFrom (b - k) b (extractSparseAux B_init B_end touched k hk) = true
  | 0, _ => rfl
  | k + 1, hk => by
    simp only [extractSparseAux]
    have hsub : b - (k + 1) + 1 = b - k := by omega
    have hrest := extractSparseAux_sorted B_init B_end touched k (by omega)
    cases h : touched ⟨b - (k + 1), by omega⟩ with
    | false =>
      -- Monotonicity of lower bound in `strictlySortedFrom`
      clear h
      have hmono : ∀ (lo1 lo2 hi : Nat) (L : List SparseCell),
          lo1 ≤ lo2 → strictlySortedFrom lo2 hi L = true → strictlySortedFrom lo1 hi L = true := by
        intro lo1 lo2 hi L hle hs
        cases L with
        | nil => rfl
        | cons x xs =>
          simp only [strictlySortedFrom, Bool.and_eq_true, decide_eq_true_eq] at hs ⊢
          exact ⟨⟨by omega, hs.1.2⟩, hs.2⟩
      exact hmono (b - (k + 1)) (b - k) b _ (by omega) hrest
    | true =>
      simp only [ite_true, strictlySortedFrom, Bool.and_eq_true, decide_eq_true_eq]
      refine ⟨⟨Nat.le_refl _, by omega⟩, ?_⟩
      rw [hsub]
      exact hrest

theorem extractSparseAux_mem_iff {b : Nat} (B_init B_end : Word b) (touched : Fin b -> Bool) :
    ∀ (k : Nat) (hk : k ≤ b) (c : SparseCell),
      c ∈ extractSparseAux B_init B_end touched k hk ↔
        ∃ hlt : c.pos < b,
          b - k ≤ c.pos ∧
          touched ⟨c.pos, hlt⟩ = true ∧
          c.oldVal = B_init ⟨c.pos, hlt⟩ ∧
          c.newVal = B_end ⟨c.pos, hlt⟩
  | 0, _, c => by
    simp only [extractSparseAux, List.not_mem_nil, false_iff, not_exists]
    intro hlt ⟨hge, _⟩
    omega
  | k + 1, hk, c => by
    simp only [extractSparseAux]
    have hih := extractSparseAux_mem_iff B_init B_end touched k (by omega) c
    cases ht : touched ⟨b - (k + 1), by omega⟩ with
    | false =>
      simp only [Bool.false_eq_true, ite_false]
      rw [hih]
      constructor
      · rintro ⟨hlt, hge, htc, ho, hn⟩
        exact ⟨hlt, by omega, htc, ho, hn⟩
      · rintro ⟨hlt, hge, htc, ho, hn⟩
        have hne : c.pos ≠ b - (k + 1) := by
          intro heq
          have hfin : (⟨c.pos, hlt⟩ : Fin b) = ⟨b - (k + 1), by omega⟩ := Fin.ext heq
          rw [hfin] at htc
          rw [ht] at htc
          cases htc
        exact ⟨hlt, by omega, htc, ho, hn⟩
    | true =>
      simp only [ite_true, List.mem_cons]
      rw [hih]
      constructor
      · intro h
        cases h with
        | inl heq =>
          subst heq
          refine ⟨by simp; omega, Nat.le_refl _, ht, rfl, rfl⟩
        | inr htail =>
          rcases htail with ⟨hlt, hge, htc, ho, hn⟩
          exact ⟨hlt, by omega, htc, ho, hn⟩
      · rintro ⟨hlt, hge, htc, ho, hn⟩
        by_cases heq : c.pos = b - (k + 1)
        · left
          have hfin : (⟨c.pos, hlt⟩ : Fin b) = ⟨b - (k + 1), by omega⟩ := Fin.ext heq
          cases c
          simp only at heq ho hn hfin
          subst heq
          rw [ho, hn]
        · right
          exact ⟨hlt, by omega, htc, ho, hn⟩

theorem extractTrueSparse_canon {b : Nat} (B_init B_end : Word b) (touched : Fin b -> Bool) :
    isCanonSparse b (extractTrueSparse B_init B_end touched) = true := by
  unfold isCanonSparse extractTrueSparse
  have h := extractSparseAux_sorted B_init B_end touched b (Nat.le_refl b)
  simpa using h

theorem extractTrueSparse_mem_iff {b : Nat} (B_init B_end : Word b) (touched : Fin b -> Bool)
    (c : SparseCell) :
    c ∈ extractTrueSparse B_init B_end touched ↔
      ∃ hlt : c.pos < b,
        touched ⟨c.pos, hlt⟩ = true ∧
        c.oldVal = B_init ⟨c.pos, hlt⟩ ∧
        c.newVal = B_end ⟨c.pos, hlt⟩ := by
  unfold extractTrueSparse
  rw [extractSparseAux_mem_iff B_init B_end touched b (Nat.le_refl b) c]
  constructor
  · rintro ⟨hlt, _, htc, ho, hn⟩; exact ⟨hlt, htc, ho, hn⟩
  · rintro ⟨hlt, htc, ho, hn⟩; exact ⟨hlt, by omega, htc, ho, hn⟩

/-- Candidate simulation using ONLY the sparse list `L` (`P^{(1)}` simulator):
    tracks `(ok, z, pos, cacheVal, touched)` across `t` steps, rejecting immediately if
    ANY accessed cell `pos` is absent from `L`. -/
def runSparseSim {b numCtrl : Nat} (M : LocalBlockMachine b numCtrl) (L : List SparseCell) :
    Nat -> Fin numCtrl -> Fin b -> (Fin b -> Bool) -> (Fin b -> Bool) ->
    (Bool × Fin numCtrl × Fin b × (Fin b -> Bool) × (Fin b -> Bool))
  | 0, z, pos, cache, touched => (true, z, pos, cache, touched)
  | t + 1, z, pos, cache, touched =>
    let (ok1, z1, pos1, cache1, touched1) := runSparseSim M L t z pos cache touched
    if !ok1 then
      (false, z1, pos1, cache1, touched1)
    else
      match lookupSparse L pos1.val with
      | none => (false, z1, pos1, cache1, touched1)
      | some (oldV, _) =>
        let readBit := if touched1 pos1 then cache1 pos1 else oldV
        let (z2, writeBit, pos2) := M.step t z1 readBit
        let cache2 := updateFin cache1 pos1 writeBit
        let touched2 := updateFin touched1 pos1 true
        (true, z2, pos2, cache2, touched2)

/-- Check that every cell listed in `L` was touched AND ends with `newVal`. -/
def checkAllListedTouchedAndFinal {b : Nat} (cache : Fin b -> Bool) (touched : Fin b -> Bool) :
    List SparseCell -> Bool
  | [] => true
  | c :: rest =>
    if hlt : c.pos < b then
      touched ⟨c.pos, hlt⟩ && (cache ⟨c.pos, hlt⟩ == c.newVal) &&
        checkAllListedTouchedAndFinal cache touched rest
    else
      false

theorem checkAllListedTouchedAndFinal_iff {b : Nat} (cache touched : Fin b -> Bool)
    (L : List SparseCell) :
    checkAllListedTouchedAndFinal cache touched L = true ↔
      ∀ c ∈ L, ∃ hlt : c.pos < b,
        touched ⟨c.pos, hlt⟩ = true ∧ cache ⟨c.pos, hlt⟩ = c.newVal := by
  induction L with
  | nil =>
    constructor
    · intro _ c hc; cases hc
    · intro _; rfl
  | cons x xs ih =>
    simp only [checkAllListedTouchedAndFinal]
    split
    · rename_i hlt
      simp only [Bool.and_eq_true, beq_iff_eq]
      rw [ih]
      constructor
      · rintro ⟨⟨ht, hv⟩, hrest⟩ c hc
        cases hc with
        | head => exact ⟨hlt, ht, hv⟩
        | tail _ hct => exact hrest c hct
      · intro hall
        obtain ⟨_, ht, hv⟩ := hall x (List.Mem.head _)
        exact ⟨⟨ht, hv⟩, fun c hc => hall c (List.Mem.tail _ hc)⟩
    · rename_i hge
      constructor
      · intro hf; cases hf
      · intro hall
        obtain ⟨hlt, _⟩ := hall x (List.Mem.head _)
        exact False.elim (hge hlt)

/-- Guard 1 + Guard 2 range check for control index `zRaw` and start cell `posRaw`. -/
def inRangeGuards (numCtrl b zRaw posRaw : Nat) : Bool :=
  decide (zRaw < numCtrl) && decide (posRaw < b)

/-- Full Theorem 1A visit predicate `P^{(1)} ∧ P^{(sec)} ∧ Guards 1/2`. -/
def sparseVisitAccepted {b numCtrl : Nat} (M : LocalBlockMachine b numCtrl)
    (len : Nat) (z0 : Fin numCtrl) (pos0 : Fin b) (B_true : Word b)
    (L : List SparseCell) : Bool :=
  if !inRangeGuards numCtrl b z0.val pos0.val then
    false
  else if !isCanonSparse b L then
    false
  else if !sparseMatchesBlock B_true L then
    false
  else
    let (ok, _, _, cache, touched) :=
      runSparseSim M L len z0 pos0 (fun _ => false) (fun _ => false)
    ok && checkAllListedTouchedAndFinal cache touched L

/-- Key lockstep lemma: whenever `L` matches `B_true` (`P^{(sec)}`) and `runSparseSim`
    succeeds (`ok = true`), the sparse simulation matches `runTrueBlockVisit` bit-for-bit
    on control, head position, touched set, and every touched cell's value. -/
private theorem runSparseSim_lockstep {b numCtrl : Nat} (M : LocalBlockMachine b numCtrl)
    (L : List SparseCell) (z0 : Fin numCtrl) (pos0 : Fin b) (B_true : Word b)
    (hMatch : sparseMatchesBlock B_true L = true) :
    ∀ t : Nat,
      let (ok, zS, posS, cacheS, touchS) :=
        runSparseSim M L t z0 pos0 (fun _ => false) (fun _ => false)
      let (zT, posT, BT, touchT) :=
        runTrueBlockVisit M t z0 pos0 B_true (fun _ => false)
      ok = true →
        zS = zT ∧ posS = posT ∧ touchS = touchT ∧
        (∀ p : Fin b, touchT p = true → cacheS p = BT p) ∧
        (∀ p : Fin b, touchT p = false → BT p = B_true p) ∧
        (∀ p : Fin b, touchT p = true → (lookupSparse L p.val).isSome = true) := by
  intro t
  induction t with
  | zero =>
    intro _
    refine ⟨rfl, rfl, rfl, ?_, ?_, ?_⟩
    · intro p hp; cases hp
    · intro _ _; rfl
    · intro p hp; cases hp
  | succ t ih =>
    simp only [runSparseSim, runTrueBlockVisit]
    cases hprev : runSparseSim M L t z0 pos0 (fun _ => false) (fun _ => false) with
    | mk ok1 rest1 =>
      rcases rest1 with ⟨z1, pos1, cache1, touch1⟩
      cases htrue : runTrueBlockVisit M t z0 pos0 B_true (fun _ => false) with
      | mk zT1 restT1 =>
        rcases restT1 with ⟨posT1, BT1, touchT1⟩
        rw [hprev, htrue] at ih
        simp only at ih
        cases ok1 with
        | false =>
          intro hok; cases hok
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ite_false]
          cases hlook : lookupSparse L pos1.val with
          | none =>
            intro hok; cases hok
          | some pair =>
            rcases pair with ⟨oldV, newV⟩
            intro _
            obtain ⟨hz, hpos, htouch, hcache, huntouch, hlisted⟩ := ih rfl
            subst hz; subst hpos; subst htouch
            have hmem : SparseCell.mk pos1.val oldV newV ∈ L := mem_of_lookupSparse_some hlook
            have hMatchAll := (sparseMatchesBlock_iff B_true L).mp hMatch
            obtain ⟨hlt, hBinit⟩ := hMatchAll _ hmem
            have hfinEq : (⟨pos1.val, hlt⟩ : Fin b) = pos1 := Fin.ext rfl
            rw [hfinEq] at hBinit
            have hread : (if touch1 pos1 then cache1 pos1 else oldV) = BT1 pos1 := by
              cases ht1 : touch1 pos1 with
              | true => simp [hcache pos1 ht1]
              | false => simp [huntouch pos1 ht1, hBinit]
            dsimp only
            rw [hread]
            refine ⟨rfl, rfl, rfl, ?_, ?_, ?_⟩
            · intro p hp
              by_cases hpe : p = pos1
              · subst hpe; simp [updateFin]
              · simp only [updateFin, hpe, ite_false] at hp ⊢
                exact hcache p hp
            · intro p hp
              by_cases hpe : p = pos1
              · subst hpe; simp [updateFin] at hp
              · simp only [updateFin, hpe, ite_false] at hp ⊢
                exact huntouch p hp
            · intro p hp
              by_cases hpe : p = pos1
              · subst hpe; rw [hlook]; rfl
              · simp only [updateFin, hpe, ite_false] at hp
                exact hlisted p hp

/-- Converse lockstep lemma: on `L_true = extractTrueSparse B_true B_end touched_end`,
    `runSparseSim` ALWAYS succeeds and tracks `runTrueBlockVisit` at every step `t <= len`. -/
private theorem runSparseSim_on_true_sparse {b numCtrl : Nat} (M : LocalBlockMachine b numCtrl)
    (len : Nat) (z0 : Fin numCtrl) (pos0 : Fin b) (B_true : Word b)
    (zE : Fin numCtrl) (posE : Fin b) (B_end : Word b) (touch_end : Fin b -> Bool)
    (hEnd : runTrueBlockVisit M len z0 pos0 B_true (fun _ => false) = (zE, posE, B_end, touch_end)) :
    ∀ t : Nat, t ≤ len →
      let (ok, zS, posS, cacheS, touchS) :=
        runSparseSim M (extractTrueSparse B_true B_end touch_end) t z0 pos0
          (fun _ => false) (fun _ => false)
      let (zT, posT, BT, touchT) :=
        runTrueBlockVisit M t z0 pos0 B_true (fun _ => false)
      ok = true ∧ zS = zT ∧ posS = posT ∧ touchS = touchT ∧
      (∀ p : Fin b, touchT p = true → cacheS p = BT p) ∧
      (∀ p : Fin b, touchT p = false → BT p = B_true p) := by
  have hTouchMono : ∀ (t1 t2 : Nat), t1 ≤ t2 → ∀ p : Fin b,
      (runTrueBlockVisit M t1 z0 pos0 B_true (fun _ => false)).2.2.2 p = true →
      (runTrueBlockVisit M t2 z0 pos0 B_true (fun _ => false)).2.2.2 p = true := by
    intro t1 t2 hle
    induction t2 with
    | zero =>
      have h0 : t1 = 0 := by omega
      subst h0; intro p hp; exact hp
    | succ t2 ih =>
      by_cases heq : t1 = t2 + 1
      · subst heq; intro p hp; exact hp
      · intro p hp
        have hprev := ih (by omega) p hp
        simp only [runTrueBlockVisit]
        by_cases hpe : p = (runTrueBlockVisit M t2 z0 pos0 B_true (fun _ => false)).2.1
        · simp [updateFin, hpe]
        · simp [updateFin, hpe, hprev]
  intro t htlen
  induction t with
  | zero =>
    refine ⟨rfl, rfl, rfl, rfl, ?_, ?_⟩
    · intro p hp; cases hp
    · intro _ _; rfl
  | succ t ih =>
    simp only [runSparseSim, runTrueBlockVisit]
    cases hprevS : runSparseSim M (extractTrueSparse B_true B_end touch_end) t z0 pos0
        (fun _ => false) (fun _ => false) with
    | mk ok1 restS1 =>
      rcases restS1 with ⟨z1, pos1, cache1, touch1⟩
      cases hprevT : runTrueBlockVisit M t z0 pos0 B_true (fun _ => false) with
      | mk zT1 restT1 =>
        rcases restT1 with ⟨posT1, BT1, touchT1⟩
        have hPrev := ih (by omega)
        rw [hprevS, hprevT] at hPrev
        rcases hPrev with ⟨hok1, hz1, hpos1, htouch1, hcache1, huntouch1⟩
        subst hok1; subst hz1; subst hpos1; subst htouch1
        have hTouchedNext :
            (runTrueBlockVisit M (t + 1) z0 pos0 B_true (fun _ => false)).2.2.2 pos1 = true := by
          simp [runTrueBlockVisit, hprevT, updateFin]
        have hTouchedEnd : touch_end pos1 = true := by
          have hm := hTouchMono (t + 1) len htlen pos1 hTouchedNext
          rw [hEnd] at hm
          exact hm
        have hMemTrue : SparseCell.mk pos1.val (B_true pos1) (B_end pos1) ∈
            extractTrueSparse B_true B_end touch_end :=
          (extractTrueSparse_mem_iff B_true B_end touch_end _).mpr
            ⟨pos1.isLt, hTouchedEnd, rfl, rfl⟩
        have hLook : lookupSparse (extractTrueSparse B_true B_end touch_end) pos1.val =
            some (B_true pos1, B_end pos1) :=
          lookupSparse_some_of_mem (extractTrueSparse_canon B_true B_end touch_end) hMemTrue
        dsimp only
        simp only [Bool.not_true, Bool.false_eq_true, ite_false, hLook]
        have hread : (if touch1 pos1 then cache1 pos1 else B_true pos1) = BT1 pos1 := by
          cases ht1 : touch1 pos1 with
          | true => simp [hcache1 pos1 ht1]
          | false => simp [huntouch1 pos1 ht1]
        rw [hread]
        refine ⟨trivial, rfl, rfl, trivial, ?_, ?_⟩
        · intro p hp
          by_cases hpe : p = pos1
          · subst hpe; simp [updateFin]
          · simp only [updateFin, hpe, ite_false] at hp ⊢
            exact hcache1 p hp
        · intro p hp
          by_cases hpe : p = pos1
          · subst hpe; simp [updateFin] at hp
          · simp only [updateFin, hpe, ite_false] at hp ⊢
            exact huntouch1 p hp

/-- **Theorem 1A Exact Uniqueness (`sparse_visit_iff_true_trace`):**
    Under strictly-sorted canonical sparse lists + `P^{(sec)}` + `P^{(1)}` (rejecting
    both untouched listed cells and accessed unlisted cells) + Guards 1/2,
    a candidate sparse active-cell list `L` is accepted IF AND ONLY IF `L = L_true`! -/
theorem sparse_visit_iff_true_trace {b numCtrl : Nat} (M : LocalBlockMachine b numCtrl)
    (len : Nat) (z0 : Fin numCtrl) (pos0 : Fin b) (B_true : Word b)
    (L : List SparseCell) :
    let (_, _, B_end, touch_end) :=
      runTrueBlockVisit M len z0 pos0 B_true (fun _ => false)
    sparseVisitAccepted M len z0 pos0 B_true L = true ↔
      L = extractTrueSparse B_true B_end touch_end := by
  cases hEnd : runTrueBlockVisit M len z0 pos0 B_true (fun _ => false) with
  | mk zE restE =>
    rcases restE with ⟨posE, B_end, touch_end⟩
    have hGuard : inRangeGuards numCtrl b z0.val pos0.val = true := by
      simp [inRangeGuards, z0.isLt, pos0.isLt]
    constructor
    · -- Forward: accepted -> L = extractTrueSparse
      intro hAcc
      unfold sparseVisitAccepted at hAcc
      rw [hGuard] at hAcc
      simp only [Bool.not_true, Bool.false_eq_true, ite_false] at hAcc
      cases hCanon : isCanonSparse b L with
      | false => rw [hCanon] at hAcc; simp at hAcc
      | true =>
        rw [hCanon] at hAcc
        simp only [Bool.not_true, Bool.false_eq_true, ite_false] at hAcc
        cases hMatch : sparseMatchesBlock B_true L with
        | false => rw [hMatch] at hAcc; simp at hAcc
        | true =>
          rw [hMatch] at hAcc
          simp only [Bool.not_true, Bool.false_eq_true, ite_false] at hAcc
          cases hSim : runSparseSim M L len z0 pos0 (fun _ => false) (fun _ => false) with
          | mk ok restS =>
            rcases restS with ⟨zS, posS, cacheS, touchS⟩
            rw [hSim] at hAcc
            simp only [Bool.and_eq_true] at hAcc
            rcases hAcc with ⟨hok, hListed⟩
            have hLock := runSparseSim_lockstep M L z0 pos0 B_true hMatch len
            rw [hSim, hEnd] at hLock
            obtain ⟨_, _, hTouchEq, hCacheEq, _, hAllTouchedInL⟩ := hLock hok
            rw [hTouchEq] at hListed
            apply strictlySortedFrom_eq_of_mem_iff hCanon (extractTrueSparse_canon B_true B_end touch_end)
            intro c
            rw [extractTrueSparse_mem_iff]
            constructor
            · intro hcL
              obtain ⟨hlt, hOld⟩ := (sparseMatchesBlock_iff B_true L).mp hMatch c hcL
              obtain ⟨_, hTc, hNew⟩ := (checkAllListedTouchedAndFinal_iff cacheS touch_end L).mp hListed c hcL
              have hCacheB := hCacheEq ⟨c.pos, hlt⟩ hTc
              exact ⟨hlt, hTc, hOld.symm, hNew.symm.trans hCacheB⟩
            · rintro ⟨hlt, hTc, hOld, hNew⟩
              have hSome := hAllTouchedInL ⟨c.pos, hlt⟩ hTc
              cases hLook : lookupSparse L c.pos with
              | none => rw [hLook] at hSome; cases hSome
              | some pair =>
                rcases pair with ⟨o', n'⟩
                have hMem' : SparseCell.mk c.pos o' n' ∈ L := mem_of_lookupSparse_some hLook
                obtain ⟨_, hOld'⟩ := (sparseMatchesBlock_iff B_true L).mp hMatch _ hMem'
                obtain ⟨_, _, hNew'⟩ := (checkAllListedTouchedAndFinal_iff cacheS touch_end L).mp hListed _ hMem'
                have hCacheB := hCacheEq ⟨c.pos, hlt⟩ hTc
                have hcEq : c = SparseCell.mk c.pos o' n' := by
                  cases c with
                  | mk cPos cOld cNew =>
                    simp only at hOld hNew hOld' hNew' hCacheB
                    have hoEq : cOld = o' := hOld.trans hOld'
                    have hnEq : cNew = n' := hNew.trans (hCacheB.symm.trans hNew')
                    rw [hoEq, hnEq]
                rw [hcEq]
                exact hMem'
    · -- Backward: L = extractTrueSparse -> accepted
      intro hEq
      subst hEq
      unfold sparseVisitAccepted
      rw [hGuard]
      have hCanon := extractTrueSparse_canon B_true B_end touch_end
      have hMatch : sparseMatchesBlock B_true (extractTrueSparse B_true B_end touch_end) = true := by
        rw [sparseMatchesBlock_iff]
        intro c hc
        obtain ⟨hlt, _, hOld, _⟩ := (extractTrueSparse_mem_iff B_true B_end touch_end c).mp hc
        exact ⟨hlt, hOld.symm⟩
      rw [hCanon, hMatch]
      simp only [Bool.not_true, Bool.false_eq_true, ite_false]
      have hStep := runSparseSim_on_true_sparse M len z0 pos0 B_true zE posE B_end touch_end hEnd
        len (Nat.le_refl len)
      cases hSim : runSparseSim M (extractTrueSparse B_true B_end touch_end) len z0 pos0
          (fun _ => false) (fun _ => false) with
      | mk ok restS =>
        rcases restS with ⟨zS, posS, cacheS, touchS⟩
        rw [hSim, hEnd] at hStep
        obtain ⟨hok, _, _, hTouchEq, hCacheEq, _⟩ := hStep
        subst hok
        rw [hTouchEq]
        simp only [Bool.true_and]
        rw [checkAllListedTouchedAndFinal_iff]
        intro c hc
        obtain ⟨hlt, hTc, _, hNew⟩ := (extractTrueSparse_mem_iff B_true B_end touch_end c).mp hc
        exact ⟨hlt, hTc, (hCacheEq ⟨c.pos, hlt⟩ hTc).trans hNew.symm⟩

/-- **Theorem 1A Characteristic-2 Sum Extraction (`char2_sparse_sum_unique_witness`):**
    Summing `outWord L` in `GF(2)^w` over any nodup candidate list containing `L_true`
    extracts `outWord L_true` identically. -/
theorem char2_sparse_sum_unique_witness {b numCtrl w : Nat} (M : LocalBlockMachine b numCtrl)
    (len : Nat) (z0 : Fin numCtrl) (pos0 : Fin b) (B_true : Word b)
    (outWord : List SparseCell -> Word w) (cands : List (List SparseCell))
    (hNodup : cands.Nodup) :
    let (_, _, B_end, touch_end) :=
      runTrueBlockVisit M len z0 pos0 B_true (fun _ => false)
    let L_true := extractTrueSparse B_true B_end touch_end
    L_true ∈ cands →
      xorSum (sparseVisitAccepted M len z0 pos0 B_true) outWord cands = outWord L_true := by
  cases hEnd : runTrueBlockVisit M len z0 pos0 B_true (fun _ => false) with
  | mk zE restE =>
    rcases restE with ⟨posE, B_end, touch_end⟩
    intro hMem
    apply char2_sum_unique_witness _ _ _ _ hNodup hMem
    intro L
    have hiff := sparse_visit_iff_true_trace M len z0 pos0 B_true L
    rw [hEnd] at hiff
    exact hiff

/-- Broken Theorem 1A verifier that OMITS the "all listed cells touched" check
    (checks ONLY final values of touched cells, allowing untouched dummy entries!). -/
def checkTouchedOnlyFinal {b : Nat} (cache : Fin b -> Bool) (touched : Fin b -> Bool) :
    List SparseCell -> Bool
  | [] => true
  | c :: rest =>
    if hlt : c.pos < b then
      (if touched ⟨c.pos, hlt⟩ then (cache ⟨c.pos, hlt⟩ == c.newVal) else (c.oldVal == c.newVal)) &&
        checkTouchedOnlyFinal cache touched rest
    else
      false

def brokenSparseVisitAccepted {b numCtrl : Nat} (M : LocalBlockMachine b numCtrl)
    (len : Nat) (z0 : Fin numCtrl) (pos0 : Fin b) (B_true : Word b)
    (L : List SparseCell) : Bool :=
  if !inRangeGuards numCtrl b z0.val pos0.val then
    false
  else if !isCanonSparse b L then
    false
  else if !sparseMatchesBlock B_true L then
    false
  else
    let (ok, _, _, cache, touched) :=
      runSparseSim M L len z0 pos0 (fun _ => false) (fun _ => false)
    ok && checkTouchedOnlyFinal cache touched L

/-- Concrete 1-step visit on a 2-cell block touching ONLY cell 0 (flipping `false -> true`)
    and leaving cell 1 untouched. -/
def dummyCtrlMachine : LocalBlockMachine 2 1 where
  step := fun _ z bit => (z, !bit, ⟨0, by decide⟩)

/-- **Theorem 1A Non-Vacuous Negative Control (`sparse_dummy_entry_causes_mod2_cancellation`):**
    Omitting the "all listed cells touched" check admits BOTH `L_true = [(0, false, true)]`
    AND a forged dummy list `L_forged = [(0, false, true), (1, false, false)]` (`L_true ≠ L_forged`),
    causing `1 + 1 = 0` mod-2 cancellation (`xorSum = wzero 1`)!
    In contrast, `sparseVisitAccepted` accepts `L_true` and strictly rejects `L_forged`. -/
theorem sparse_dummy_entry_causes_mod2_cancellation :
    let z0 : Fin 1 := ⟨0, by decide⟩
    let pos0 : Fin 2 := ⟨0, by decide⟩
    let B0 : Word 2 := wzero 2
    let L_true : List SparseCell := [⟨0, false, true⟩]
    let L_forged : List SparseCell := [⟨0, false, true⟩, ⟨1, false, false⟩]
    let outOne : List SparseCell -> Word 1 := fun _ => fun _ => true
    L_true ≠ L_forged ∧
    brokenSparseVisitAccepted dummyCtrlMachine 1 z0 pos0 B0 L_true = true ∧
    brokenSparseVisitAccepted dummyCtrlMachine 1 z0 pos0 B0 L_forged = true ∧
    xorSum (brokenSparseVisitAccepted dummyCtrlMachine 1 z0 pos0 B0) outOne [L_true, L_forged] =
      wzero 1 ∧
    sparseVisitAccepted dummyCtrlMachine 1 z0 pos0 B0 L_true = true ∧
    sparseVisitAccepted dummyCtrlMachine 1 z0 pos0 B0 L_forged = false ∧
    xorSum (sparseVisitAccepted dummyCtrlMachine 1 z0 pos0 B0) outOne [L_true, L_forged] =
      (fun _ => true) := by
  refine ⟨by decide, by decide, by decide, ?_, by decide, by decide, ?_⟩
  · funext i
    have hi : i = ⟨0, by decide⟩ := Fin.ext (by omega)
    rw [hi]; decide
  · funext i
    have hi : i = ⟨0, by decide⟩ := Fin.ext (by omega)
    rw [hi]; decide

-- ============================================================================
-- Section 3: Theorem 1B — Wormhole Anchor `U_e` + Transport `R_t` + Residual `delta_t`
-- ============================================================================

/-- Wormhole block decoder: `decode(U_e, r, delta) = R_r(U_e) XOR delta`. -/
def wormholeDecode {b M : Nat} (U : Word b) (R : Fin M -> Word b -> Word b)
    (r : Fin M) (delta : Word b) : Word b :=
  wxor (R r U) delta

/-- Strict lexicographic order on `(weight, transportIndex)`. -/
def lexLt (w1 r1 w2 r2 : Nat) : Bool :=
  decide (w1 < w2) || (decide (w1 = w2) && decide (r1 < r2))

theorem lexLt_iff (w1 r1 w2 r2 : Nat) :
    lexLt w1 r1 w2 r2 = true ↔ w1 < w2 ∨ (w1 = w2 ∧ r1 < r2) := by
  simp [lexLt]

/-- Exact lex-min canonicality predicate for Wormhole pair `(r, delta)`:
    `wt(delta) <= u` AND no transport index `r' : Fin M` achieves a strictly smaller
    `(wt(R_{r'}(U) XOR decode(U, r, delta)), r')`! -/
def isCanonWormhole {b M : Nat} (U : Word b) (R : Fin M -> Word b -> Word b)
    (u : Nat) (r : Fin M) (delta : Word b) : Bool :=
  let B := wormholeDecode U R r delta
  decide (hammingWt delta ≤ u) &&
    allFin (fun r' : Fin M =>
      !lexLt (hammingWt (wxor (R r' U) B)) r'.val (hammingWt delta) r.val)

/-- **Theorem 1B Lex-Min Canonical Uniqueness (`wormhole_canon_encode_unique`):**
    For any anchor `U_e`, transport family `R`, and weight bound `u`, if two pairs
    `(r1, d1)` and `(r2, d2)` are both lex-min canonical and decode to the same
    block `B`, then `r1 = r2 ∧ d1 = d2`. -/
theorem wormhole_canon_encode_unique {b M : Nat} (U : Word b)
    (R : Fin M -> Word b -> Word b) (u : Nat)
    (r1 r2 : Fin M) (d1 d2 : Word b)
    (h1 : isCanonWormhole U R u r1 d1 = true)
    (h2 : isCanonWormhole U R u r2 d2 = true)
    (hdec : wormholeDecode U R r1 d1 = wormholeDecode U R r2 d2) :
    r1 = r2 ∧ d1 = d2 := by
  unfold isCanonWormhole at h1 h2
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h1 h2
  have hall1 := (allFin_eq_true_iff _).mp h1.2 r2
  have hall2 := (allFin_eq_true_iff _).mp h2.2 r1
  have hd2Eq : wxor (R r2 U) (wormholeDecode U R r1 d1) = d2 := by
    rw [hdec]
    unfold wormholeDecode
    rw [← wxor_assoc, wxor_self, wxor_zero_left]
  have hd1Eq : wxor (R r1 U) (wormholeDecode U R r2 d2) = d1 := by
    rw [← hdec]
    unfold wormholeDecode
    rw [← wxor_assoc, wxor_self, wxor_zero_left]
  rw [hd2Eq] at hall1
  rw [hd1Eq] at hall2
  have hnot1 : ¬ (hammingWt d2 < hammingWt d1 ∨ (hammingWt d2 = hammingWt d1 ∧ r2.val < r1.val)) := by
    intro hlt
    have hl := (lexLt_iff _ _ _ _).mpr hlt
    rw [hl] at hall1
    cases hall1
  have hnot2 : ¬ (hammingWt d1 < hammingWt d2 ∨ (hammingWt d1 = hammingWt d2 ∧ r1.val < r2.val)) := by
    intro hlt
    have hl := (lexLt_iff _ _ _ _).mpr hlt
    rw [hl] at hall2
    cases hall2
  have hrEq : r1 = r2 := Fin.ext (by omega)
  subst hrEq
  have hdEq : d1 = d2 := wxor_cancel_left (R r1 U) d1 d2 hdec
  exact ⟨rfl, hdEq⟩

/-- **Theorem 1B Lex-Min Canonical Existence (`wormhole_canon_encode_exists`):**
    Every `u`-representable block `B` admits a lex-min canonical Wormhole encoding
    `(r*, delta*)` with `wormholeDecode U R r* delta* = B` and
    `isCanonWormhole U R u r* delta* = true`. -/
theorem wormhole_canon_encode_exists {b M : Nat} (U : Word b)
    (R : Fin M -> Word b -> Word b) (u : Nat) (B : Word b)
    (hRep : ∃ r : Fin M, hammingWt (wxor (R r U) B) ≤ u) :
    ∃ r : Fin M, ∃ d : Word b,
      wormholeDecode U R r d = B ∧ isCanonWormhole U R u r d = true := by
  obtain ⟨r0, hr0⟩ := hRep
  have hM : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le _) r0.isLt
  -- Rank function preserving strict lex order on `(wt, r)`: `wt * M + r.val`!
  let rank : Fin M -> Nat := fun r => hammingWt (wxor (R r U) B) * M + r.val
  obtain ⟨rStar, hrStar⟩ := exists_min_fin hM rank
  let dStar : Word b := wxor (R rStar U) B
  have hDec : wormholeDecode U R rStar dStar = B := by
    unfold wormholeDecode
    dsimp only [dStar]
    rw [← wxor_assoc, wxor_self, wxor_zero_left]
  have hWtLe : hammingWt dStar ≤ u := by
    have hle := hrStar r0
    dsimp only [rank, dStar] at hle ⊢
    by_cases hgt : hammingWt (wxor (R rStar U) B) ≤ hammingWt (wxor (R r0 U) B)
    · omega
    · have h1 : hammingWt (wxor (R r0 U) B) + 1 ≤ hammingWt (wxor (R rStar U) B) := by omega
      have hmul : (hammingWt (wxor (R r0 U) B) + 1) * M ≤ hammingWt (wxor (R rStar U) B) * M :=
        Nat.mul_le_mul_right M h1
      rw [Nat.add_mul, Nat.one_mul] at hmul
      have hr0lt := r0.isLt
      omega
  refine ⟨rStar, dStar, hDec, ?_⟩
  unfold isCanonWormhole
  rw [hDec]
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨hWtLe, (allFin_eq_true_iff _).mpr ?_⟩
  intro r'
  cases hlt : lexLt (hammingWt (wxor (R r' U) B)) r'.val (hammingWt dStar) rStar.val with
  | false => rfl
  | true =>
    have hlex := (lexLt_iff _ _ _ _).mp hlt
    have hle := hrStar r'
    dsimp only [rank, dStar] at hle hlex
    cases hlex with
    | inl hwtLt =>
      have h1 : hammingWt (wxor (R r' U) B) + 1 ≤ hammingWt (wxor (R rStar U) B) := by omega
      have hmul : (hammingWt (wxor (R r' U) B) + 1) * M ≤ hammingWt (wxor (R rStar U) B) * M :=
        Nat.mul_le_mul_right M h1
      rw [Nat.add_mul, Nat.one_mul] at hmul
      have hr'lt := r'.isLt
      omega
    | inr heqLt =>
      rcases heqLt with ⟨hweq, hrlt⟩
      rw [hweq] at hle
      omega

/-- Wormhole candidate transcript for a full `b`-cell visit (ALL `b` cells read & written!):
    carries input encoding `(rIn, dIn)` and output encoding `(rOut, dOut)`. -/
structure WormholeVisitCand (b M : Nat) where
  rIn : Fin M
  dIn : Word b
  rOut : Fin M
  dOut : Word b

theorem WormholeVisitCand.ext {b M : Nat} {c1 c2 : WormholeVisitCand b M}
    (h1 : c1.rIn = c2.rIn) (h2 : c1.dIn = c2.dIn)
    (h3 : c1.rOut = c2.rOut) (h4 : c1.dOut = c2.dOut) : c1 = c2 := by
  cases c1; cases c2
  simp only at h1 h2 h3 h4
  subst h1; subst h2; subst h3; subst h4; rfl

/-- Exact equality check on `Word b`. -/
def wordEq {b : Nat} (x y : Word b) : Bool :=
  allFin (fun i : Fin b => x i == y i)

theorem wordEq_eq_true_iff {b : Nat} (x y : Word b) :
    wordEq x y = true ↔ x = y := by
  unfold wordEq
  rw [allFin_eq_true_iff]
  constructor
  · intro hall
    funext i
    exact beq_iff_eq.mp (hall i)
  · intro heq i
    subst heq
    simp

/-- Full Theorem 1B visit predicate `P^{(1)} ∧ P^{(sec)} ∧ Guards 1/2` for a full-block
    transition `localVisit : Fin numCtrl -> Word b -> Fin numCtrl × Word b`
    (reading & writing ALL `b` cells!). -/
def wormholeVisitAccepted {b M numCtrl : Nat}
    (U : Word b) (R : Fin M -> Word b -> Word b) (u : Nat)
    (localVisit : Fin numCtrl -> Word b -> Fin numCtrl × Word b)
    (zIn : Fin numCtrl) (B_true : Word b)
    (cand : WormholeVisitCand b M) : Bool :=
  let B_in := wormholeDecode U R cand.rIn cand.dIn
  let B_out := wormholeDecode U R cand.rOut cand.dOut
  let (_, B_sim_out) := localVisit zIn B_in
  -- Guard 2 (`zIn < numCtrl`) + P^{(1)} canonicality + transition + P^{(sec)} block match
  decide (zIn.val < numCtrl) &&
    isCanonWormhole U R u cand.rIn cand.dIn &&
    isCanonWormhole U R u cand.rOut cand.dOut &&
    wordEq B_out B_sim_out &&
    wordEq B_in B_true

/-- **Theorem 1B Full Replay Exact Uniqueness (`wormhole_replay_iff_true_trace`):**
    When both `B_true` and `B_true_out = (localVisit zIn B_true).2` have canonical
    Wormhole encodings `trueCand`, a candidate `cand` passes `P^{(1)} + P^{(sec)}`
    IF AND ONLY IF `cand = trueCand`! -/
theorem wormhole_replay_iff_true_trace {b M numCtrl : Nat}
    (U : Word b) (R : Fin M -> Word b -> Word b) (u : Nat)
    (localVisit : Fin numCtrl -> Word b -> Fin numCtrl × Word b)
    (zIn : Fin numCtrl) (B_true : Word b)
    (trueCand : WormholeVisitCand b M)
    (hInCanon : isCanonWormhole U R u trueCand.rIn trueCand.dIn = true)
    (hInDec : wormholeDecode U R trueCand.rIn trueCand.dIn = B_true)
    (hOutCanon : isCanonWormhole U R u trueCand.rOut trueCand.dOut = true)
    (hOutDec : wormholeDecode U R trueCand.rOut trueCand.dOut = (localVisit zIn B_true).2)
    (cand : WormholeVisitCand b M) :
    wormholeVisitAccepted U R u localVisit zIn B_true cand = true ↔ cand = trueCand := by
  constructor
  · intro hAcc
    unfold wormholeVisitAccepted at hAcc
    simp only [Bool.and_eq_true, decide_eq_true_eq, wordEq_eq_true_iff] at hAcc
    rcases hAcc with ⟨⟨⟨⟨_, hcIn⟩, hcOut⟩, hBout⟩, hBin⟩
    have hInEq : cand.rIn = trueCand.rIn ∧ cand.dIn = trueCand.dIn :=
      wormhole_canon_encode_unique U R u cand.rIn trueCand.rIn cand.dIn trueCand.dIn
        hcIn hInCanon (hBin.trans hInDec.symm)
    rw [hBin] at hBout
    have hOutEq : cand.rOut = trueCand.rOut ∧ cand.dOut = trueCand.dOut :=
      wormhole_canon_encode_unique U R u cand.rOut trueCand.rOut cand.dOut trueCand.dOut
        hcOut hOutCanon (hBout.trans hOutDec.symm)
    exact WormholeVisitCand.ext hInEq.1 hInEq.2 hOutEq.1 hOutEq.2
  · intro heq
    subst heq
    unfold wormholeVisitAccepted
    simp only [Bool.and_eq_true, decide_eq_true_eq, wordEq_eq_true_iff]
    refine ⟨⟨⟨⟨zIn.isLt, hInCanon⟩, hOutCanon⟩, ?_⟩, hInDec⟩
    rw [hInDec]
    exact hOutDec

/-- **Theorem 1B Characteristic-2 Sum Extraction (`char2_wormhole_sum_unique_witness`):**
    Summing `outWord cand` in `GF(2)^w` over any nodup candidate list containing `trueCand`
    extracts `outWord trueCand` identically. -/
theorem char2_wormhole_sum_unique_witness {b M numCtrl w : Nat}
    (U : Word b) (R : Fin M -> Word b -> Word b) (u : Nat)
    (localVisit : Fin numCtrl -> Word b -> Fin numCtrl × Word b)
    (zIn : Fin numCtrl) (B_true : Word b)
    (trueCand : WormholeVisitCand b M)
    (hInCanon : isCanonWormhole U R u trueCand.rIn trueCand.dIn = true)
    (hInDec : wormholeDecode U R trueCand.rIn trueCand.dIn = B_true)
    (hOutCanon : isCanonWormhole U R u trueCand.rOut trueCand.dOut = true)
    (hOutDec : wormholeDecode U R trueCand.rOut trueCand.dOut = (localVisit zIn B_true).2)
    (outWord : WormholeVisitCand b M -> Word w)
    (cands : List (WormholeVisitCand b M))
    (hNodup : cands.Nodup) (hMem : trueCand ∈ cands) :
    xorSum (wormholeVisitAccepted U R u localVisit zIn B_true) outWord cands =
      outWord trueCand :=
  char2_sum_unique_witness _ _ _ _ hNodup hMem
    (wormhole_replay_iff_true_trace U R u localVisit zIn B_true trueCand
      hInCanon hInDec hOutCanon hOutDec)

/-- Helper: split a `b`-bit difference mask `diff` into two disjoint halves `hA, hB`
    with `wxor hA hB = diff` and `hammingWt hA <= (hammingWt diff + 1) / 2`,
    `hammingWt hB <= hammingWt diff / 2`. -/
private def splitDiffMask : {b : Nat} -> Word b -> Word b × Word b
  | 0, _ => (wzero 0, wzero 0)
  | b + 1, diff =>
    let tailDiff : Word b := fun i => diff i.castSucc
    let (tA, tB) := splitDiffMask tailDiff
    let lastBit := diff ⟨b, Nat.lt_succ_self b⟩
    let takeA := hammingWt tA ≤ hammingWt tB
    let extA : Word (b + 1) := fun i =>
      if h : i.val < b then tA ⟨i.val, h⟩ else (lastBit && takeA)
    let extB : Word (b + 1) := fun i =>
      if h : i.val < b then tB ⟨i.val, h⟩ else (lastBit && !takeA)
    (extA, extB)

private theorem splitDiffMask_spec :
    ∀ {b : Nat} (diff : Word b),
      let (hA, hB) := splitDiffMask diff
      wxor hA hB = diff ∧
      hammingWt hA + hammingWt hB = hammingWt diff ∧
      hammingWt hA ≤ hammingWt hB + 1 ∧
      hammingWt hB ≤ hammingWt hA + 1
  | 0, diff => by
    refine ⟨?_, rfl, by omega, by omega⟩
    funext i; exact Fin.elim0 i
  | b + 1, diff => by
    let tailDiff : Word b := fun i => diff i.castSucc
    have ih := splitDiffMask_spec tailDiff
    simp only [splitDiffMask]
    cases hsp : splitDiffMask tailDiff with
    | mk tA tB =>
      rw [hsp] at ih
      rcases ih with ⟨hxor, hsum, hAB, hBA⟩
      have hWtA : hammingWt (fun i : Fin (b + 1) =>
          if h : i.val < b then tA ⟨i.val, h⟩
          else (diff ⟨b, Nat.lt_succ_self b⟩ && decide (hammingWt tA ≤ hammingWt tB))) =
          hammingWt tA + (if (diff ⟨b, Nat.lt_succ_self b⟩ &&
            decide (hammingWt tA ≤ hammingWt tB)) then 1 else 0) := by
        unfold hammingWt
        simp only [finSum]
        congr 1
        · congr 1; funext i; simp [i.isLt]
        · simp
      have hWtB : hammingWt (fun i : Fin (b + 1) =>
          if h : i.val < b then tB ⟨i.val, h⟩
          else (diff ⟨b, Nat.lt_succ_self b⟩ && !decide (hammingWt tA ≤ hammingWt tB))) =
          hammingWt tB + (if (diff ⟨b, Nat.lt_succ_self b⟩ &&
            !decide (hammingWt tA ≤ hammingWt tB)) then 1 else 0) := by
        unfold hammingWt
        simp only [finSum]
        congr 1
        · congr 1; funext i; simp [i.isLt]
        · simp
      have hWtD : hammingWt diff =
          hammingWt tailDiff + (if diff ⟨b, Nat.lt_succ_self b⟩ then 1 else 0) := by
        unfold hammingWt; rfl
      refine ⟨?_, ?_, ?_, ?_⟩
      · funext i
        simp only [wxor]
        by_cases hi : i.val < b
        · simp only [hi, dite_true]
          have h := congrFun hxor ⟨i.val, hi⟩
          simpa [wxor, tailDiff] using h
        · have hilt := i.isLt
          have heq : i = ⟨b, Nat.lt_succ_self b⟩ := Fin.ext (by simp only; omega)
          subst heq
          simp only [Nat.lt_irrefl, dite_false]
          cases diff ⟨b, Nat.lt_succ_self b⟩ <;> cases decide (hammingWt tA ≤ hammingWt tB) <;> rfl
      · dsimp only
        rw [hWtA, hWtB, hWtD]
        cases diff ⟨b, Nat.lt_succ_self b⟩ <;> cases decide (hammingWt tA ≤ hammingWt tB) <;> simp <;> omega
      · dsimp only
        rw [hWtA, hWtB]
        by_cases hle : hammingWt tA ≤ hammingWt tB
        · cases diff ⟨b, Nat.lt_succ_self b⟩ <;> simp [hle] <;> omega
        · cases diff ⟨b, Nat.lt_succ_self b⟩ <;> simp [hle] <;> omega
      · dsimp only
        rw [hWtA, hWtB]
        by_cases hle : hammingWt tA ≤ hammingWt tB
        · cases diff ⟨b, Nat.lt_succ_self b⟩ <;> simp [hle] <;> omega
        · cases diff ⟨b, Nat.lt_succ_self b⟩ <;> simp [hle] <;> omega

/-- **Theorem 1B General Collision Lemma (`wormhole_collision_of_close_transports`):**
    Whenever two distinct transport images satisfy `wt(R_a(U) XOR R_b(U)) <= 2 * u`,
    there exists a block `B` admitting TWO distinct `<= u`-weight Wormhole encodings
    `(a, d_a)` and `(b, d_b)`! -/
theorem wormhole_collision_of_close_transports {b M : Nat}
    (U : Word b) (R : Fin M -> Word b -> Word b) (u : Nat)
    (a c : Fin M) (hne : a ≠ c)
    (hclose : hammingWt (wxor (R a U) (R c U)) ≤ 2 * u) :
    ∃ B : Word b, ∃ da dc : Word b,
      a ≠ c ∧
      wormholeDecode U R a da = B ∧
      wormholeDecode U R c dc = B ∧
      hammingWt da ≤ u ∧
      hammingWt dc ≤ u := by
  let diff := wxor (R a U) (R c U)
  have hsp := splitDiffMask_spec diff
  cases heq : splitDiffMask diff with
  | mk da dc =>
    rw [heq] at hsp
    rcases hsp with ⟨hxor, hsum, hAB, hBA⟩
    dsimp only [diff] at hxor hsum
    let B := wxor (R a U) da
    refine ⟨B, da, dc, hne, rfl, ?_, by omega, by omega⟩
    unfold wormholeDecode
    dsimp only [B]
    -- R c U XOR dc = R a U XOR diff XOR dc = R a U XOR da
    calc
      wxor (R c U) dc
          = wxor (wxor (R a U) (wxor (R a U) (R c U))) dc := by
            rw [← wxor_assoc, wxor_self, wxor_zero_left]
      _ = wxor (wxor (R a U) (wxor da dc)) dc := by rw [← hxor]
      _ = wxor (R a U) (wxor (wxor da dc) dc) := wxor_assoc _ _ _
      _ = wxor (R a U) (wxor da (wxor dc dc)) := by rw [wxor_assoc da dc dc]
      _ = wxor (R a U) (wxor da (wzero b)) := by rw [wxor_self]
      _ = wxor (R a U) da := by rw [wxor_zero_right]

/-- Concrete 4-bit Wormhole negative control setup (`M = 2, u = 1`):
    `R 0 U = 0000`, `R 1 U = 1100` (`wt = 2 <= 2 * 1`), true block `B = 1000`. -/
def negWormholeR (r : Fin 2) (_U : Word 4) : Word 4 :=
  if r.val == 0 then
    fun _ => false
  else
    fun i => decide (i.val < 2)

def negWormholeB : Word 4 := fun i => i.val == 0
def negWormholeD0 : Word 4 := fun i => i.val == 0
def negWormholeD1 : Word 4 := fun i => i.val == 1

/-- Non-canonical Wormhole acceptance predicate (drops lex-min tie-breaking, checks ONLY
    `wt(delta) <= u` and `decode(U, r, delta) = B`). -/
def nonCanonWormholeAcc (U : Word 4) (R : Fin 2 -> Word 4 -> Word 4) (u : Nat)
    (B : Word 4) (cand : Fin 2 × Word 4) : Bool :=
  decide (hammingWt cand.2 ≤ u) && wordEq (wormholeDecode U R cand.1 cand.2) B

/-- Canonical Wormhole acceptance predicate (enforces `isCanonWormhole`). -/
def canonWormholeAcc (U : Word 4) (R : Fin 2 -> Word 4 -> Word 4) (u : Nat)
    (B : Word 4) (cand : Fin 2 × Word 4) : Bool :=
  isCanonWormhole U R u cand.1 cand.2 && wordEq (wormholeDecode U R cand.1 cand.2) B

/-- **Theorem 1B Non-Vacuous Negative Control (`wormhole_noncanonical_collision_cancels`):**
    When `wt(R_0(U) XOR R_1(U)) = 2 <= 2 * 1` and canonical tie-breaking is dropped,
    the single true block `B = 1000` admits TWO distinct weight-1 encodings
    `(0, 1000) ≠ (1, 0100)` causing `1 + 1 = 0` mod-2 cancellation (`xorSum = wzero 1`).
    Enforcing lex-min canonicality `isCanonWormhole` accepts ONLY `(0, 1000)` and
    restores the exact nonzero output word! -/
theorem wormhole_noncanonical_collision_cancels :
    let U := wzero 4
    let c0 : Fin 2 × Word 4 := (⟨0, by decide⟩, negWormholeD0)
    let c1 : Fin 2 × Word 4 := (⟨1, by decide⟩, negWormholeD1)
    let outOne : (Fin 2 × Word 4) -> Word 1 := fun _ => fun _ => true
    c0.1 ≠ c1.1 ∧
    hammingWt (wxor (negWormholeR ⟨0, by decide⟩ U) (negWormholeR ⟨1, by decide⟩ U)) = 2 ∧
    nonCanonWormholeAcc U negWormholeR 1 negWormholeB c0 = true ∧
    nonCanonWormholeAcc U negWormholeR 1 negWormholeB c1 = true ∧
    xorSum (nonCanonWormholeAcc U negWormholeR 1 negWormholeB) outOne [c0, c1] = wzero 1 ∧
    canonWormholeAcc U negWormholeR 1 negWormholeB c0 = true ∧
    canonWormholeAcc U negWormholeR 1 negWormholeB c1 = false ∧
    xorSum (canonWormholeAcc U negWormholeR 1 negWormholeB) outOne [c0, c1] = (fun _ => true) := by
  refine ⟨by decide, by decide, by decide, by decide, ?_, by decide, by decide, ?_⟩
  · funext i
    have hi : i = ⟨0, by decide⟩ := Fin.ext (by omega)
    rw [hi]; decide
  · funext i
    have hi : i = ⟨0, by decide⟩ := Fin.ext (by omega)
    rw [hi]; decide

-- ============================================================================
-- Section 4: Theorem 1C (Exact Incompressibility Wall) & Exponents
-- ============================================================================

/-- **Elementary Finite Non-Surjectivity / Pigeonhole (`fin_not_surjective_of_lt`):**
    No function `f : Fin m -> Fin n` with `m < n` can be surjective: there ALWAYS
    exists an uncovered target `y : Fin n`. -/
theorem fin_not_surjective_of_lt :
    ∀ {m n : Nat}, m < n → ∀ (f : Fin m -> Fin n), ∃ y : Fin n, ∀ x : Fin m, f x ≠ y
  | 0, n, hlt, _ =>
    ⟨⟨0, hlt⟩, fun x => Fin.elim0 x⟩
  | m + 1, n, hlt, f => by
    have hn1 : 0 < n - 1 := by omega
    let yLast : Fin n := f ⟨m, Nat.lt_succ_self m⟩
    -- Compress `Fin n \ {yLast}` into `Fin (n - 1)`
    let shrink : Fin n -> Fin (n - 1) := fun z =>
      if h1 : z.val < yLast.val then
        ⟨z.val, by omega⟩
      else if h2 : yLast.val < z.val then
        ⟨z.val - 1, by omega⟩
      else
        ⟨0, hn1⟩
    let g : Fin m -> Fin (n - 1) := fun x => shrink (f x.castSucc)
    obtain ⟨y', hy'⟩ := fin_not_surjective_of_lt (m := m) (n := n - 1) (by omega) g
    -- Lift `y' : Fin (n - 1)` back to `Fin n \ {yLast}`
    let y : Fin n :=
      if h : y'.val < yLast.val then
        ⟨y'.val, by omega⟩
      else
        ⟨y'.val + 1, by omega⟩
    refine ⟨y, fun x => ?_⟩
    by_cases hxm : x.val = m
    · have hxEq : x = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext hxm
      rw [hxEq]
      intro hEq
      have hval := congrArg Fin.val hEq
      dsimp only [y] at hval
      split at hval
      · simp only at hval; omega
      · simp only at hval; omega
    · have hxl : x.val < m := by omega
      have hxEq : x = (⟨x.val, hxl⟩ : Fin m).castSucc := Fin.ext rfl
      rw [hxEq]
      intro hEq
      have hsh : shrink (f (⟨x.val, hxl⟩ : Fin m).castSucc) = y' := by
        rw [hEq]
        apply Fin.ext
        dsimp only [shrink, y]
        split
        · simp
        · rename_i hge'
          have hnot : ¬ (y'.val + 1 < yLast.val) := by omega
          have hgt' : yLast.val < y'.val + 1 := by omega
          simp [hnot, hgt']
      exact hy' ⟨x.val, hxl⟩ hsh

/-- Strict monotonicity of `2^k`. -/
private theorem pow2_lt_pow2 {a b : Nat} (h : a < b) : 2 ^ a < 2 ^ b := by
  have h1 : a + 1 ≤ b := h
  have hpow : 2 ^ (a + 1) ≤ 2 ^ b := Nat.pow_le_pow_right (by decide) h1
  have hpos : 0 < 2 ^ a := Nat.pow_pos (by decide)
  rw [Nat.pow_succ] at hpow
  omega

/-- **Theorem 1C Single-Block Cardinality Gap (`codec_missing_blocks`):**
    If `A + w < b`, then `2^{A + w} < 2^b`. -/
theorem codec_missing_blocks (A w b : Nat) (h : A + w < b) :
    2 ^ (A + w) < 2 ^ b :=
  pow2_lt_pow2 h

/-- **Theorem 1C Multi-Block Incompressibility Cardinality Gap (`multiblock_incompressibility`):**
    If `A + M * w < M * b`, then `2^{A + M * w} < 2^{M * b}`. -/
theorem multiblock_incompressibility (A M w b : Nat) (h : A + M * w < M * b) :
    2 ^ (A + M * w) < 2 ^ (M * b) :=
  pow2_lt_pow2 h

/-- **Theorem 1C Multi-Block Decoder Non-Surjectivity (`multiblock_decoder_not_surjective`):**
    Any decoder `Dec : Fin (2^{A + M * w}) -> Fin (2^{M * b})` with `A + M * w < M * b`
    strictly misses at least one `M`-block tape configuration (worst-case unstructured
    `beta = 1` cannot be compressed below `R * w = Omega(T)`). -/
theorem multiblock_decoder_not_surjective (A M w b : Nat) (h : A + M * w < M * b)
    (Dec : Fin (2 ^ (A + M * w)) -> Fin (2 ^ (M * b))) :
    ∃ tape : Fin (2 ^ (M * b)), ∀ code : Fin (2 ^ (A + M * w)), Dec code ≠ tape :=
  fin_not_surjective_of_lt (multiblock_incompressibility A M w b h) Dec

/-- **Theorem 1C Residual Lower Bound (`incompressibility_residual_lower_bound`):**
    For a lossless worst-case codec (`A + M * w >= M * b`) with anchor size `A <= cA * b`,
    the total residual budget satisfies `M * w + cA * b >= M * b`, i.e., for `M = R = T / b`
    and `cA = O(1)`, `R * w >= T - O(b) = Omega(T)`. -/
theorem incompressibility_residual_lower_bound (A M w b cA : Nat)
    (hLossless : M * b ≤ A + M * w) (hAnchor : A ≤ cA * b) :
    M * b ≤ M * w + cA * b := by
  omega

-- ============================================================================
-- Section 5: Exponents for Theorems 1A & 1B (`2 / (5 - 2*rho) < 1/2 <-> rho < 1/2`)
-- ============================================================================

/-- **Single-Level Factored Balance Identity (`wormhole_balance_identity`):**
    For `rho = p / d` (`p <= d`, `0 < d`), setting block exponent `x = 2*d / (5*d - 2*p)`
    balances `b = (R * w_v)^{2/3}`, i.e. in cleared integer numerators over `D = 5*d - 2*p`:
    `3 * (2 * d) = 2 * (D - 2 * d + 2 * p)` (where `R = T^{1 - x}` and `w_v = T^{rho * x}`,
    Wait: in cleared common denominator `d * (5*d - 2*p)`:
    `3 * (2 * d * d) = 2 * (d * (5 * d - 2 * p) - 2 * d * d + 2 * d * p)`). -/
theorem wormhole_balance_identity (p d : Nat) (hpd : p ≤ d) :
    3 * (2 * d * d) = 2 * (d * (5 * d - 2 * p) - 2 * d * d + 2 * d * p) := by
  have h2 : d * (5 * d - 2 * p) = 5 * (d * d) - 2 * (d * p) := by
    rw [Nat.mul_sub_left_distrib]
    have ha : d * (5 * d) = 5 * (d * d) := by
      rw [Nat.mul_left_comm]
    have hb : d * (2 * p) = 2 * (d * p) := by
      rw [Nat.mul_left_comm]
    rw [ha, hb]
  have hdp : d * p ≤ d * d := Nat.mul_le_mul_left d hpd
  rw [h2, Nat.mul_assoc 2 d d, Nat.mul_assoc 2 d p]
  omega

/-- **Exact Sub-Sqrt Threshold (`wormhole_sub_sqrt_iff`):**
    For `rho = p / d` (`0 < d`, `p <= d`), the cleared integer exponent inequality
    `2 / (5 - 2*rho) < 1/2` (i.e., `2 * (2 * d) < 5 * d - 2 * p`) holds
    IF AND ONLY IF `2 * p < d` (`rho < 1/2`)! -/
theorem wormhole_sub_sqrt_iff (p d : Nat) (hpd : p ≤ d) :
    2 * (2 * d) < 5 * d - 2 * p ↔ 2 * p < d := by
  omega

/-- **Zero-Axiom Concrete Witness 1 (`rho = 0 -> 2/5 < 1/2`):** -/
theorem wormhole_witness_rho_0 :
    let p := 0
    let d := 1
    2 * p < d ∧ 2 * (2 * d) < 5 * d - 2 * p ∧ 5 * (2 * d) = 2 * (5 * d - 2 * p) := by
  decide

/-- **Zero-Axiom Concrete Witness 2 (`rho = 1/3 -> 6/13 < 1/2`):** -/
theorem wormhole_witness_rho_1_3 :
    let p := 1
    let d := 3
    2 * p < d ∧ 2 * (2 * d) < 5 * d - 2 * p ∧ 2 * d = 6 ∧ 5 * d - 2 * p = 13 := by
  decide

/-- **Zero-Axiom Exact Boundary Witness (`rho = 1/2 -> 1/2`):** -/
theorem wormhole_boundary_rho_1_2 :
    let p := 1
    let d := 2
    2 * p = d ∧ 2 * (2 * d) = 5 * d - 2 * p := by
  decide

/-- **Zero-Axiom Incompressible Wall Witness (`rho = 1 -> 2/3 > 1/2`):** -/
theorem wormhole_incompressible_rho_1 :
    let p := 1
    let d := 1
    d < 2 * p ∧ 5 * d - 2 * p < 2 * (2 * d) ∧ 2 * d = 2 ∧ 5 * d - 2 * p = 3 := by
  decide

end Wall2N20
