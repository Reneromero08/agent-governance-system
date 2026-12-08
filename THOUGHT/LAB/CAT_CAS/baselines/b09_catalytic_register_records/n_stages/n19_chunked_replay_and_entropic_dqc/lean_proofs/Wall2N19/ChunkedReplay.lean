/-!
  Wall2N19/ChunkedReplay.lean

  Zero-Mathlib Lean 4.35.0 formalization of Stage N19 Breakthrough 1:
  Oblivious `(E, H_hot)`-Chunk-Revisit-Free Multi-Tape Replay (`c_max = 1`).

  Scope (honest, per strategist audit #157):
  Applies to oblivious `(E, H_hot)`-chunk-revisit-free `k`-tape TMs where
  every cold block is visited in at most `c_max = 1` chunk per epoch, while up to
  `H_hot` hot blocks (`Hot(e)`, which may change across epochs) are carried across
  chunk boundaries in `C_{e, s}`. Does NOT claim Pippenger-Fischer preserves `c_max = 1`.

  Theorems proved:
  1. Exact existence & uniqueness of chunk round transcript (`chunked_replay_iff_true_trace`)
     using strictly `<= 2`-argument predicates `P_hot(H_{e, s-1})`,
     `P_cold1(H_{e, s-1}, A_{e, i}^{(1)})`, `P_coldSec(H_{e, s-1}, A_{e, h, j})`
     with Guard 1 (terminal padding) & Guard 2 (out-of-range rejection), plus
     characteristic-2 sum uniqueness (`char2_chunk_sum_unique_witness`).
  2. Epoch-level `c_max = 1` equivalence: under `ColdRevisitFree`, every cold block
     visited in chunk `s` still holds its epoch-start value `A_e` at chunk entry, so
     chunked replay matches full multi-chunk execution (`epoch_cold_revisit_free_matches_full_trace`).
  3. Depth-1 linear XOR slice assembly of `C_{e, 0}` in characteristic 2:
     `tgt ^= q_tmp; Add(A, lam, q_tmp); tgt ^= q_tmp; Add(A, lam, q_tmp)`
     proving exact slice accumulation, bit-exact `q_tmp` restoration, and `O(1)`
     stack depth per epoch (`linear_xor_slice_exact_and_restores`,
     `linear_xor_assembly_exact_and_restores`).
  4. Epoch-DAG weighted-path stack bound `W <= E * (m + g + 3)` paying `g` at most
     ONCE per epoch even when `L * b_2 >> S` (`chunk_dag_weighted_path_bound`).
  5. Sharpness negative control (`c_max = 2`): explicit staggered revisit schedule
     `i_t in {chunk t, chunk t + 1}` has `c_max = 2` (`staggered_schedule_cmax_two`),
     forces an intra-epoch nested weight-`g` chain of weight `>= E * (m - 1) * (g + 1)`
     (`staggered_cmax2_path_weight_ge`, `staggered_cmax2_recovers_n18_barrier`),
     and skipping intra-epoch checkpoints corrupts output via stale `A_{e, i}`
     (`cmax2_skipping_mid_checkpoint_corrupts`).
-/

namespace Wall2N19

-- ============================================================================
-- Section 1: Finite Helpers & Characteristic-2 Bit-Vector Algebra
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

theorem allFin_true (n : Nat) : allFin (fun _ : Fin n => true) = true :=
  (allFin_eq_true_iff _).mpr (fun _ => rfl)

/-- Point update on a `Fin n`-indexed array. -/
def updateFin {n : Nat} {α : Type} (f : Fin n -> α) (idx : Fin n) (v : α) : Fin n -> α :=
  fun i => if i = idx then v else f i

theorem updateFin_same {n : Nat} {α : Type} (f : Fin n -> α) (idx : Fin n) (v : α) :
    updateFin f idx v idx = v := by
  simp [updateFin]

theorem updateFin_other {n : Nat} {α : Type} (f : Fin n -> α) (idx i : Fin n) (v : α)
    (hne : i ≠ idx) : updateFin f idx v i = f i := by
  simp [updateFin, hne]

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

-- ============================================================================
-- Section 2: Chunked Hot-Cache + Cold-Block Replay & `<= 2`-Arg Predicates
-- ============================================================================

/-- Specification of an epoch's `k`-tape (`1` primary + `numSec` secondary)
    chunked replay with an epoch-specific hot cache `(isHot1, isHotSec)`. -/
structure ChunkedEpochSpec where
  numSec : Nat
  numB1 : Nat
  numB2 : Nat
  Ctrl : Type
  Blk1 : Type
  Blk2 : Type
  decCtrl : DecidableEq Ctrl
  decBlk1 : DecidableEq Blk1
  decBlk2 : DecidableEq Blk2
  zeroBlk1 : Blk1
  zeroBlk2 : Blk2
  isTerminal : Ctrl -> Bool
  validCtrl : Ctrl -> Bool
  sel1 : Ctrl -> Nat
  selSec : Fin numSec -> Ctrl -> Nat
  isHot1 : Fin numB1 -> Bool
  isHotSec : Fin numSec -> Fin numB2 -> Bool
  localVisit : Ctrl -> Blk1 -> (Fin numSec -> Blk2) -> Ctrl × Blk1 × (Fin numSec -> Blk2)

attribute [instance] ChunkedEpochSpec.decCtrl ChunkedEpochSpec.decBlk1 ChunkedEpochSpec.decBlk2

/-- Guard 2: syntactic controller validity and in-range block indices on all tapes. -/
def inRangeCtrl (M : ChunkedEpochSpec) (z : M.Ctrl) : Bool :=
  M.validCtrl z && decide (M.sel1 z < M.numB1) &&
    allFin (fun h : Fin M.numSec => decide (M.selSec h z < M.numB2))

theorem inRangeCtrl_sel1 {M : ChunkedEpochSpec} {z : M.Ctrl} (h : inRangeCtrl M z = true) :
    M.sel1 z < M.numB1 := by
  simp only [inRangeCtrl, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.2

theorem inRangeCtrl_selSec {M : ChunkedEpochSpec} {z : M.Ctrl} (h : inRangeCtrl M z = true)
    (t : Fin M.numSec) : M.selSec t z < M.numB2 := by
  simp only [inRangeCtrl, Bool.and_eq_true] at h
  exact of_decide_eq_true ((allFin_eq_true_iff _).mp h.2 t)

/-- Chunk boundary state `H_{e, s-1} = (z_{e, s-1}, C_{e, s-1})` carrying the controller
    and the epoch hot cache across chunk boundaries. -/
structure ChunkBoundary (M : ChunkedEpochSpec) where
  z : M.Ctrl
  hot1 : Fin M.numB1 -> M.Blk1
  hotSec : Fin M.numSec -> Fin M.numB2 -> M.Blk2

/-- One visit's guessed entry inside chunk transcript `Y_{e, s}`.
    Keeping `(b1_in, b1_out, bSec_in, bSec_out)` in `Y_{e, s}` keeps `P_hot`,
    `P_cold1`, and `P_coldSec` strictly `<= 2`-argument predicates. -/
structure ChunkVisitEntry (M : ChunkedEpochSpec) where
  z_out : M.Ctrl
  b1_in : M.Blk1
  b1_out : M.Blk1
  bSec_in : Fin M.numSec -> M.Blk2
  bSec_out : Fin M.numSec -> M.Blk2

theorem ChunkVisitEntry.ext {M : ChunkedEpochSpec} {e1 e2 : ChunkVisitEntry M}
    (hz : e1.z_out = e2.z_out)
    (hb1i : e1.b1_in = e2.b1_in)
    (hb1o : e1.b1_out = e2.b1_out)
    (hbsi : ∀ h, e1.bSec_in h = e2.bSec_in h)
    (hbso : ∀ h, e1.bSec_out h = e2.bSec_out h) : e1 = e2 := by
  cases e1 with
  | mk z1 i1 o1 si1 so1 =>
    cases e2 with
    | mk z2 i2 o2 si2 so2 =>
      simp only at hz hb1i hb1o hbsi hbso
      subst hz; subst hb1i; subst hb1o
      have hsi : si1 = si2 := funext hbsi
      have hso : so1 = so2 := funext hbso
      subst hsi; subst hso
      rfl

/-- Combine hot cache `C_{e, s-1}` and cold epoch-start blocks `(A1, ASec)` into
    effective chunk-entry tapes. -/
def effectiveTape1 (M : ChunkedEpochSpec) (H : ChunkBoundary M)
    (A1 : Fin M.numB1 -> M.Blk1) : Fin M.numB1 -> M.Blk1 :=
  fun i => if M.isHot1 i then H.hot1 i else A1 i

def effectiveTapeSec (M : ChunkedEpochSpec) (H : ChunkBoundary M)
    (ASec : Fin M.numSec -> Fin M.numB2 -> M.Blk2) :
    Fin M.numSec -> Fin M.numB2 -> M.Blk2 :=
  fun h j => if M.isHotSec h j then H.hotSec h j else ASec h j

/-- Direct reference execution of a single chunk of `q` visits. -/
def refChunkRun (M : ChunkedEpochSpec) :
    Nat -> M.Ctrl -> (Fin M.numB1 -> M.Blk1) -> (Fin M.numSec -> Fin M.numB2 -> M.Blk2) ->
    List (ChunkVisitEntry M) × M.Ctrl × (Fin M.numB1 -> M.Blk1) × (Fin M.numSec -> Fin M.numB2 -> M.Blk2)
  | 0, z, t1, tSec => ([], z, t1, tSec)
  | q + 1, z, t1, tSec =>
    if M.isTerminal z then
      let entry : ChunkVisitEntry M :=
        { z_out := z
          b1_in := M.zeroBlk1
          b1_out := M.zeroBlk1
          bSec_in := fun _ => M.zeroBlk2
          bSec_out := fun _ => M.zeroBlk2 }
      let (rest, zf, t1f, tSecf) := refChunkRun M q z t1 tSec
      (entry :: rest, zf, t1f, tSecf)
    else if hRange : inRangeCtrl M z = true then
      let i1 : Fin M.numB1 := ⟨M.sel1 z, inRangeCtrl_sel1 hRange⟩
      let b1In := t1 i1
      let bSecIn : Fin M.numSec -> M.Blk2 :=
        fun h => tSec h ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
      let (z', b1Out, bSecOut) := M.localVisit z b1In bSecIn
      let t1' := updateFin t1 i1 b1Out
      let tSec' : Fin M.numSec -> Fin M.numB2 -> M.Blk2 :=
        fun h => updateFin (tSec h) ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩ (bSecOut h)
      let entry : ChunkVisitEntry M :=
        { z_out := z'
          b1_in := b1In
          b1_out := b1Out
          bSec_in := bSecIn
          bSec_out := bSecOut }
      let (rest, zf, t1f, tSecf) := refChunkRun M q z' t1' tSec'
      (entry :: rest, zf, t1f, tSecf)
    else
      -- Out-of-range fallback (excluded by `RefChunkValid`).
      let entry : ChunkVisitEntry M :=
        { z_out := z
          b1_in := M.zeroBlk1
          b1_out := M.zeroBlk1
          bSec_in := fun _ => M.zeroBlk2
          bSec_out := fun _ => M.zeroBlk2 }
      let (rest, zf, t1f, tSecf) := refChunkRun M q z t1 tSec
      (entry :: rest, zf, t1f, tSecf)

/-- Predicate stating that a reference chunk run stays in-range at every non-terminal step. -/
def RefChunkValid (M : ChunkedEpochSpec) :
    Nat -> M.Ctrl -> (Fin M.numB1 -> M.Blk1) -> (Fin M.numSec -> Fin M.numB2 -> M.Blk2) -> Prop
  | 0, _, _, _ => True
  | q + 1, z, t1, tSec =>
    if M.isTerminal z then
      RefChunkValid M q z t1 tSec
    else
      ∃ hRange : inRangeCtrl M z = true,
        let i1 : Fin M.numB1 := ⟨M.sel1 z, inRangeCtrl_sel1 hRange⟩
        let b1In := t1 i1
        let bSecIn : Fin M.numSec -> M.Blk2 :=
          fun h => tSec h ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
        let (z', b1Out, bSecOut) := M.localVisit z b1In bSecIn
        let t1' := updateFin t1 i1 b1Out
        let tSec' : Fin M.numSec -> Fin M.numB2 -> M.Blk2 :=
          fun h => updateFin (tSec h) ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩ (bSecOut h)
        RefChunkValid M q z' t1' tSec'

/-- 1-argument hot-cache & local-transition predicate `P^{(hot)}(H_{e, s-1})` on guess `Y`.
    Depends ONLY on the single prior node `H_{e, s-1} = (z, hot1, hotSec)` and `Y`. -/
def checkHotSteps (M : ChunkedEpochSpec) :
    M.Ctrl -> (Fin M.numB1 -> M.Blk1) -> (Fin M.numSec -> Fin M.numB2 -> M.Blk2) ->
    List (ChunkVisitEntry M) -> Bool
  | _, _, _, [] => true
  | z, h1, hSec, e :: rest =>
    if M.isTerminal z then
      decide (e.z_out = z) &&
      decide (e.b1_in = M.zeroBlk1) &&
      decide (e.b1_out = M.zeroBlk1) &&
      allFin (fun h => decide (e.bSec_in h = M.zeroBlk2) && decide (e.bSec_out h = M.zeroBlk2)) &&
      checkHotSteps M z h1 hSec rest
    else if hRange : inRangeCtrl M z = true then
      let i1 : Fin M.numB1 := ⟨M.sel1 z, inRangeCtrl_sel1 hRange⟩
      let hot1Ok : Bool := if M.isHot1 i1 then decide (e.b1_in = h1 i1) else true
      let hotSecOk : Bool :=
        allFin (fun h : Fin M.numSec =>
          let j : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
          if M.isHotSec h j then decide (e.bSec_in h = hSec h j) else true)
      let (z', b1Out, bSecOut) := M.localVisit z e.b1_in e.bSec_in
      let transOk : Bool :=
        decide (e.z_out = z') &&
        decide (e.b1_out = b1Out) &&
        allFin (fun h => decide (e.bSec_out h = bSecOut h))
      let h1' := if M.isHot1 i1 then updateFin h1 i1 e.b1_out else h1
      let hSec' : Fin M.numSec -> Fin M.numB2 -> M.Blk2 :=
        fun h =>
          let j : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
          if M.isHotSec h j then updateFin (hSec h) j (e.bSec_out h) else hSec h
      hot1Ok && hotSecOk && transOk && checkHotSteps M e.z_out h1' hSec' rest
    else
      false

def P_hot (M : ChunkedEpochSpec) (H : ChunkBoundary M) (q : Nat)
    (Y : List (ChunkVisitEntry M)) : Bool :=
  decide (Y.length = q) && checkHotSteps M H.z H.hot1 H.hotSec Y

/-- 2-argument cold Tape-1 block predicate `P^{(1)}_i(H_{e, s-1}, A_{e, i}^{(1)})` on guess `Y`.
    Depends ONLY on `H_{e, s-1}` (via `H.z`) and the single cold block `A_{e, i}^{(1)}`. -/
def checkCold1Steps (M : ChunkedEpochSpec) (i : Fin M.numB1) :
    M.Ctrl -> M.Blk1 -> List (ChunkVisitEntry M) -> Bool
  | _, _, [] => true
  | z, cur, e :: rest =>
    if M.isTerminal z then
      checkCold1Steps M i z cur rest
    else if M.sel1 z = i.val then
      decide (e.b1_in = cur) && checkCold1Steps M i e.z_out e.b1_out rest
    else
      checkCold1Steps M i e.z_out cur rest

def P_cold1 (M : ChunkedEpochSpec) (i : Fin M.numB1)
    (H : ChunkBoundary M) (a1_i : M.Blk1) (Y : List (ChunkVisitEntry M)) : Bool :=
  if M.isHot1 i then true else checkCold1Steps M i H.z a1_i Y

/-- 2-argument cold secondary-tape block predicate `P^{(sec)}_{h, j}(H_{e, s-1}, A_{e, h, j})` on `Y`.
    Depends ONLY on `H_{e, s-1}` (via `H.z`) and the single cold block `A_{e, h, j}`. -/
def checkColdSecSteps (M : ChunkedEpochSpec) (h : Fin M.numSec) (j : Fin M.numB2) :
    M.Ctrl -> M.Blk2 -> List (ChunkVisitEntry M) -> Bool
  | _, _, [] => true
  | z, cur, e :: rest =>
    if M.isTerminal z then
      checkColdSecSteps M h j z cur rest
    else if M.selSec h z = j.val then
      decide (e.bSec_in h = cur) && checkColdSecSteps M h j e.z_out (e.bSec_out h) rest
    else
      checkColdSecSteps M h j e.z_out cur rest

def P_coldSec (M : ChunkedEpochSpec) (h : Fin M.numSec) (j : Fin M.numB2)
    (H : ChunkBoundary M) (aSec_hj : M.Blk2) (Y : List (ChunkVisitEntry M)) : Bool :=
  if M.isHotSec h j then true else checkColdSecSteps M h j H.z aSec_hj Y

/-- Conjunction of all `<= 2`-argument chunk predicates for chunk `s`. -/
def chunkAccepted (M : ChunkedEpochSpec) (H : ChunkBoundary M)
    (A1 : Fin M.numB1 -> M.Blk1) (ASec : Fin M.numSec -> Fin M.numB2 -> M.Blk2)
    (q : Nat) (Y : List (ChunkVisitEntry M)) : Bool :=
  P_hot M H q Y &&
  allFin (fun i : Fin M.numB1 => P_cold1 M i H (A1 i) Y) &&
  allFin (fun h : Fin M.numSec => allFin (fun j : Fin M.numB2 => P_coldSec M h j H (ASec h j) Y))

theorem refChunkRun_length (M : ChunkedEpochSpec) (q : Nat) (z : M.Ctrl)
    (t1 : Fin M.numB1 -> M.Blk1) (tSec : Fin M.numSec -> Fin M.numB2 -> M.Blk2) :
    (refChunkRun M q z t1 tSec).1.length = q := by
  induction q generalizing z t1 tSec with
  | zero => rfl
  | succ q ih =>
    unfold refChunkRun
    split
    · simp only [List.length_cons, ih]
    · split
      · simp only [List.length_cons, ih]
      · simp only [List.length_cons, ih]

/-- Core step-by-step induction establishing both completeness and soundness of
    the `<= 2`-argument chunk predicates `checkHotSteps`, `checkCold1Steps`, `checkColdSecSteps`. -/
private theorem chunked_steps_iff_refChunkRun (M : ChunkedEpochSpec) :
    ∀ (q : Nat) (z : M.Ctrl)
      (h1 : Fin M.numB1 -> M.Blk1) (hSec : Fin M.numSec -> Fin M.numB2 -> M.Blk2)
      (a1 : Fin M.numB1 -> M.Blk1) (aSec : Fin M.numSec -> Fin M.numB2 -> M.Blk2)
      (Y : List (ChunkVisitEntry M)),
      let t1 : Fin M.numB1 -> M.Blk1 := fun i => if M.isHot1 i then h1 i else a1 i
      let tSec : Fin M.numSec -> Fin M.numB2 -> M.Blk2 :=
        fun h j => if M.isHotSec h j then hSec h j else aSec h j
      RefChunkValid M q z t1 tSec ->
      ((Y.length = q ∧
       checkHotSteps M z h1 hSec Y = true ∧
       (∀ i : Fin M.numB1, M.isHot1 i = false -> checkCold1Steps M i z (a1 i) Y = true) ∧
       (∀ (h : Fin M.numSec) (j : Fin M.numB2),
          M.isHotSec h j = false -> checkColdSecSteps M h j z (aSec h j) Y = true)) ↔
      Y = (refChunkRun M q z t1 tSec).1) := by
  intro q
  induction q with
  | zero =>
    intro z h1 hSec a1 aSec Y t1 tSec _
    constructor
    · rintro ⟨hlen, _, _, _⟩
      cases Y with
      | nil => rfl
      | cons _ _ => simp at hlen
    · intro hY
      subst hY
      refine ⟨rfl, rfl, fun _ _ => rfl, fun _ _ _ => rfl⟩
  | succ q ih =>
    intro z h1 hSec a1 aSec Y t1 tSec hValid
    by_cases hTerm : M.isTerminal z = true
    · -- Terminal step: Guard 1 forces exact zero-padded entry
      have hValid' : RefChunkValid M q z t1 tSec := by
        simpa [RefChunkValid, hTerm] using hValid
      have hRefEq :
          (refChunkRun M (q + 1) z t1 tSec).1 =
          { z_out := z, b1_in := M.zeroBlk1, b1_out := M.zeroBlk1,
            bSec_in := fun _ => M.zeroBlk2, bSec_out := fun _ => M.zeroBlk2 } ::
          (refChunkRun M q z t1 tSec).1 := by
        simp [refChunkRun, hTerm]
      rw [hRefEq]
      constructor
      · rintro ⟨hlen, hHot, hC1, hCSec⟩
        cases Y with
        | nil => simp at hlen
        | cons e rest =>
          simp only [List.length_cons, Nat.succ.injEq] at hlen
          simp only [checkHotSteps, hTerm, ite_true, Bool.and_eq_true, decide_eq_true_eq] at hHot
          rcases hHot with ⟨⟨⟨⟨hzout, hb1i⟩, hb1o⟩, hbsec⟩, hHotRest⟩
          have hbsecAll := (allFin_eq_true_iff _).mp hbsec
          have heEq : e = { z_out := z, b1_in := M.zeroBlk1, b1_out := M.zeroBlk1,
                             bSec_in := fun _ => M.zeroBlk2, bSec_out := fun _ => M.zeroBlk2 } := by
            apply ChunkVisitEntry.ext hzout hb1i hb1o
            · intro h; exact of_decide_eq_true ((Bool.and_eq_true _ _).mp (hbsecAll h)).1
            · intro h; exact of_decide_eq_true ((Bool.and_eq_true _ _).mp (hbsecAll h)).2
          have hC1Rest : ∀ i : Fin M.numB1, M.isHot1 i = false ->
              checkCold1Steps M i z (a1 i) rest = true := by
            intro i hi
            have := hC1 i hi
            simpa [checkCold1Steps, hTerm] using this
          have hCSecRest : ∀ (h : Fin M.numSec) (j : Fin M.numB2), M.isHotSec h j = false ->
              checkColdSecSteps M h j z (aSec h j) rest = true := by
            intro h j hj
            have := hCSec h j hj
            simpa [checkColdSecSteps, hTerm] using this
          have hRestEq := (ih z h1 hSec a1 aSec rest hValid').mp ⟨hlen, hHotRest, hC1Rest, hCSecRest⟩
          rw [heEq, hRestEq]
      · intro hY
        subst hY
        have hSub := (ih z h1 hSec a1 aSec (refChunkRun M q z t1 tSec).1 hValid').mpr rfl
        rcases hSub with ⟨hlen, hHotRest, hC1Rest, hCSecRest⟩
        refine ⟨by simp [hlen], ?_, ?_, ?_⟩
        · simp [checkHotSteps, hTerm, hHotRest, allFin_true]
        · intro i hi
          simpa [checkCold1Steps, hTerm] using hC1Rest i hi
        · intro h j hj
          simpa [checkColdSecSteps, hTerm] using hCSecRest h j hj
    · -- Non-terminal step
      have hTermF : M.isTerminal z = false := Bool.eq_false_iff.mpr hTerm
      simp only [RefChunkValid, hTermF, Bool.false_eq_true, ite_false] at hValid
      rcases hValid with ⟨hRange, hValidNext⟩
      let i1 : Fin M.numB1 := ⟨M.sel1 z, inRangeCtrl_sel1 hRange⟩
      let b1In := t1 i1
      let bSecIn : Fin M.numSec -> M.Blk2 :=
        fun h => tSec h ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
      let res := M.localVisit z b1In bSecIn
      let z' := res.1
      let b1Out := res.2.1
      let bSecOut := res.2.2
      let h1' : Fin M.numB1 -> M.Blk1 :=
        if M.isHot1 i1 then updateFin h1 i1 b1Out else h1
      let a1' : Fin M.numB1 -> M.Blk1 :=
        if M.isHot1 i1 then a1 else updateFin a1 i1 b1Out
      let hSec' : Fin M.numSec -> Fin M.numB2 -> M.Blk2 :=
        fun h =>
          let j : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
          if M.isHotSec h j then updateFin (hSec h) j (bSecOut h) else hSec h
      let aSec' : Fin M.numSec -> Fin M.numB2 -> M.Blk2 :=
        fun h =>
          let j : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
          if M.isHotSec h j then aSec h else updateFin (aSec h) j (bSecOut h)
      have ht1' : (fun i => if M.isHot1 i then h1' i else a1' i) = updateFin t1 i1 b1Out := by
        funext i
        by_cases hi : i = i1
        · rw [hi]
          by_cases hhot : M.isHot1 i1 = true
          · simp [h1', a1', hhot, updateFin]
          · simp [h1', a1', hhot, updateFin]
        · by_cases hhot1 : M.isHot1 i1 = true
          · simp [h1', a1', hhot1, t1, updateFin, hi]
          · simp [h1', a1', hhot1, t1, updateFin, hi]
      have htSec' :
          (fun h j => if M.isHotSec h j then hSec' h j else aSec' h j) =
          (fun h => updateFin (tSec h) ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩ (bSecOut h)) := by
        funext h j
        let j0 : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
        by_cases hj : j = j0
        · rw [hj]
          by_cases hhot : M.isHotSec h j0 = true
          · simp [hSec', aSec', j0, hhot, updateFin]
          · simp [hSec', aSec', j0, hhot, updateFin]
        · by_cases hhot0 : M.isHotSec h j0 = true
          · simp [hSec', aSec', j0, hhot0, tSec, updateFin, hj]
          · simp [hSec', aSec', j0, hhot0, tSec, updateFin, hj]
      have hValidSub : RefChunkValid M q z'
          (fun i => if M.isHot1 i then h1' i else a1' i)
          (fun h j => if M.isHotSec h j then hSec' h j else aSec' h j) := by
        rw [ht1', htSec']
        exact hValidNext
      have hRefEq :
          (refChunkRun M (q + 1) z t1 tSec).1 =
          { z_out := z', b1_in := b1In, b1_out := b1Out, bSec_in := bSecIn, bSec_out := bSecOut } ::
          (refChunkRun M q z'
            (fun i => if M.isHot1 i then h1' i else a1' i)
            (fun h j => if M.isHotSec h j then hSec' h j else aSec' h j)).1 := by
        rw [ht1', htSec']
        simp [refChunkRun, hTermF, hRange, i1, b1In, bSecIn, z', b1Out, bSecOut, res]
      rw [hRefEq]
      constructor
      · rintro ⟨hlen, hHot, hC1, hCSec⟩
        cases Y with
        | nil => simp at hlen
        | cons e rest =>
          simp only [List.length_cons, Nat.succ.injEq] at hlen
          simp only [checkHotSteps, hTermF, Bool.false_eq_true, ite_false, hRange, dite_true,
                     Bool.and_eq_true] at hHot
          rcases hHot with ⟨⟨⟨hHot1Ok, hHotSecOk⟩, hTransOk⟩, hHotRest⟩
          -- Prove e.b1_in = b1In
          have hb1InEq : e.b1_in = b1In := by
            by_cases hhot : M.isHot1 i1 = true
            · simp only [i1, hhot, ite_true, decide_eq_true_eq] at hHot1Ok
              simpa [b1In, t1, i1, hhot] using hHot1Ok
            · have hhotF : M.isHot1 i1 = false := Bool.eq_false_iff.mpr hhot
              have hc := hC1 i1 hhotF
              simp only [checkCold1Steps, hTermF, Bool.false_eq_true, ite_false, i1, ite_true,
                         Bool.and_eq_true, decide_eq_true_eq] at hc
              simpa [b1In, t1, i1, hhotF] using hc.1
          -- Prove ∀ h, e.bSec_in h = bSecIn h
          have hbSecInEq : ∀ h : Fin M.numSec, e.bSec_in h = bSecIn h := by
            intro h
            let j0 : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
            by_cases hhot : M.isHotSec h j0 = true
            · have hh := (allFin_eq_true_iff _).mp hHotSecOk h
              simp only [j0, hhot, ite_true, decide_eq_true_eq] at hh
              simpa [bSecIn, tSec, j0, hhot] using hh
            · have hhotF : M.isHotSec h j0 = false := Bool.eq_false_iff.mpr hhot
              have hc := hCSec h j0 hhotF
              simp only [checkColdSecSteps, hTermF, Bool.false_eq_true, ite_false, j0, ite_true,
                         Bool.and_eq_true, decide_eq_true_eq] at hc
              simpa [bSecIn, tSec, j0, hhotF] using hc.1
          have hbSecInFun : e.bSec_in = bSecIn := funext hbSecInEq
          -- Prove e.z_out = z', e.b1_out = b1Out, e.bSec_out = bSecOut
          simp only [hb1InEq, hbSecInFun, decide_eq_true_eq] at hTransOk
          rcases hTransOk with ⟨⟨hzOutEq0, hb1OutEq0⟩, hbSecOutAll⟩
          have hzOutEq : e.z_out = z' := hzOutEq0
          have hb1OutEq : e.b1_out = b1Out := hb1OutEq0
          have hbSecOutEq : ∀ h : Fin M.numSec, e.bSec_out h = bSecOut h := by
            intro h
            exact of_decide_eq_true ((allFin_eq_true_iff _).mp hbSecOutAll h)
          have hbSecOutFun : e.bSec_out = bSecOut := funext hbSecOutEq
          have heEq : e = { z_out := z', b1_in := b1In, b1_out := b1Out,
                             bSec_in := bSecIn, bSec_out := bSecOut } :=
            ChunkVisitEntry.ext hzOutEq hb1InEq hb1OutEq hbSecInEq hbSecOutEq
          have hHotRest' : checkHotSteps M z' h1' hSec' rest = true := by
            simpa [hzOutEq, hb1OutEq, hbSecOutFun, h1', hSec', i1] using hHotRest
          have hC1Rest : ∀ i : Fin M.numB1, M.isHot1 i = false ->
              checkCold1Steps M i z' (a1' i) rest = true := by
            intro i hi
            have hc := hC1 i hi
            simp only [checkCold1Steps, hTermF, Bool.false_eq_true, ite_false] at hc
            by_cases heq : M.sel1 z = i.val
            · have hiEq : i = i1 := Fin.ext heq.symm
              rw [hiEq] at hi ⊢
              simp only [heq, ite_true, Bool.and_eq_true] at hc
              have hval : a1' i1 = b1Out := by simp [a1', hi, updateFin]
              rw [hval, ← hzOutEq, ← hb1OutEq, ← hiEq]
              exact hc.2
            · have hiNe : i ≠ i1 := fun h => heq (congrArg Fin.val h).symm
              simp only [heq, ite_false] at hc
              have hval : a1' i = a1 i := by
                by_cases hh1 : M.isHot1 i1 = true
                · simp [a1', hh1]
                · simp [a1', hh1, updateFin, hiNe]
              rw [hval, ← hzOutEq]
              exact hc
          have hCSecRest : ∀ (h : Fin M.numSec) (j : Fin M.numB2), M.isHotSec h j = false ->
              checkColdSecSteps M h j z' (aSec' h j) rest = true := by
            intro h j hj
            have hc := hCSec h j hj
            simp only [checkColdSecSteps, hTermF, Bool.false_eq_true, ite_false] at hc
            let j0 : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
            by_cases heq : M.selSec h z = j.val
            · have hjEq : j = j0 := Fin.ext heq.symm
              rw [hjEq] at hj ⊢
              simp only [heq, ite_true, Bool.and_eq_true] at hc
              have hval : aSec' h j0 = bSecOut h := by simp [aSec', j0, hj, updateFin]
              rw [hval, ← hzOutEq, ← hbSecOutEq h, ← hjEq]
              exact hc.2
            · have hjNe : j ≠ j0 := fun hh => heq (congrArg Fin.val hh).symm
              simp only [heq, ite_false] at hc
              have hval : aSec' h j = aSec h j := by
                by_cases hh0 : M.isHotSec h j0 = true
                · simp [aSec', j0, hh0]
                · simp [aSec', j0, hh0, updateFin, hjNe]
              rw [hval, ← hzOutEq]
              exact hc
          have hRestEq := (ih z' h1' hSec' a1' aSec' rest hValidSub).mp
            ⟨hlen, hHotRest', hC1Rest, hCSecRest⟩
          rw [heEq, hRestEq]
      · intro hY
        subst hY
        have hSub := (ih z' h1' hSec' a1' aSec'
          (refChunkRun M q z'
            (fun i => if M.isHot1 i then h1' i else a1' i)
            (fun h j => if M.isHotSec h j then hSec' h j else aSec' h j)).1
          hValidSub).mpr rfl
        rcases hSub with ⟨hlen, hHotRest, hC1Rest, hCSecRest⟩
        refine ⟨by simp [hlen], ?_, ?_, ?_⟩
        · simp only [checkHotSteps, hTermF, Bool.false_eq_true, ite_false, hRange, dite_true,
                     Bool.and_eq_true]
          refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
          · by_cases hhot : M.isHot1 i1 = true
            · simp [b1In, t1, i1, hhot]
            · simp [i1, hhot]
          · refine (allFin_eq_true_iff _).mpr (fun h => ?_)
            let j0 : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
            by_cases hhot : M.isHotSec h j0 = true
            · simp [bSecIn, tSec, j0, hhot]
            · simp [j0, hhot]
          · simp only [decide_eq_true_eq]
            exact ⟨⟨rfl, rfl⟩, (allFin_eq_true_iff _).mpr (fun _ => by simp [bSecOut, res])⟩
          · simpa [h1', hSec', i1] using hHotRest
        · intro i hi
          simp only [checkCold1Steps, hTermF, Bool.false_eq_true, ite_false]
          by_cases heq : M.sel1 z = i.val
          · have hiEq : i = i1 := Fin.ext heq.symm
            simp only [heq, ite_true, Bool.and_eq_true, decide_eq_true_eq]
            rw [hiEq] at hi ⊢
            refine ⟨by simp [b1In, t1, i1, hi], ?_⟩
            have hval : a1' i1 = b1Out := by simp [a1', hi, updateFin]
            rw [← hval]
            exact hC1Rest i1 hi
          · have hiNe : i ≠ i1 := fun h => heq (congrArg Fin.val h).symm
            simp only [heq, ite_false]
            have hval : a1' i = a1 i := by
              by_cases hh1 : M.isHot1 i1 = true
              · simp [a1', hh1]
              · simp [a1', hh1, updateFin, hiNe]
            rw [← hval]
            exact hC1Rest i hi
        · intro h j hj
          simp only [checkColdSecSteps, hTermF, Bool.false_eq_true, ite_false]
          let j0 : Fin M.numB2 := ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩
          by_cases heq : M.selSec h z = j.val
          · have hjEq : j = j0 := Fin.ext heq.symm
            simp only [heq, ite_true, Bool.and_eq_true, decide_eq_true_eq]
            rw [hjEq] at hj ⊢
            refine ⟨by simp [bSecIn, tSec, j0, hj], ?_⟩
            have hval : aSec' h j0 = bSecOut h := by simp [aSec', j0, hj, updateFin]
            rw [← hval]
            exact hCSecRest h j0 hj
          · have hjNe : j ≠ j0 := fun hh => heq (congrArg Fin.val hh).symm
            simp only [heq, ite_false]
            have hval : aSec' h j = aSec h j := by
              by_cases hh0 : M.isHotSec h j0 = true
              · simp [aSec', j0, hh0]
              · simp [aSec', j0, hh0, updateFin, hjNe]
            rw [← hval]
            exact hCSecRest h j hj

/-- **Main Theorem (Chunk Existence & Uniqueness):**
    Under Guard 1 (terminal padding) and Guard 2 (in-range control), a guessed chunk
    transcript `Y` satisfies the strictly `<= 2`-argument predicates `P_hot`, `P_cold1`,
    and `P_coldSec` IF AND ONLY IF `Y` equals the unique true chunk transcript `Y_true`. -/
theorem chunked_replay_iff_true_trace (M : ChunkedEpochSpec) (H : ChunkBoundary M)
    (A1 : Fin M.numB1 -> M.Blk1) (ASec : Fin M.numSec -> Fin M.numB2 -> M.Blk2)
    (q : Nat)
    (hValid : RefChunkValid M q H.z (effectiveTape1 M H A1) (effectiveTapeSec M H ASec))
    (Y : List (ChunkVisitEntry M)) :
    chunkAccepted M H A1 ASec q Y = true ↔
      Y = (refChunkRun M q H.z (effectiveTape1 M H A1) (effectiveTapeSec M H ASec)).1 := by
  unfold chunkAccepted P_hot
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  have hC1Iff :
      allFin (fun i : Fin M.numB1 => P_cold1 M i H (A1 i) Y) = true ↔
      (∀ i : Fin M.numB1, M.isHot1 i = false -> checkCold1Steps M i H.z (A1 i) Y = true) := by
    rw [allFin_eq_true_iff]
    constructor
    · intro hall i hi
      have := hall i
      simpa [P_cold1, hi] using this
    · intro hall i
      unfold P_cold1
      by_cases hhot : M.isHot1 i = true
      · simp [hhot]
      · have hF : M.isHot1 i = false := Bool.eq_false_iff.mpr hhot
        simp [hF, hall i hF]
  have hCSecIff :
      allFin (fun h : Fin M.numSec =>
        allFin (fun j : Fin M.numB2 => P_coldSec M h j H (ASec h j) Y)) = true ↔
      (∀ (h : Fin M.numSec) (j : Fin M.numB2),
        M.isHotSec h j = false -> checkColdSecSteps M h j H.z (ASec h j) Y = true) := by
    rw [allFin_eq_true_iff]
    constructor
    · intro hall h j hj
      have := (allFin_eq_true_iff _).mp (hall h) j
      simpa [P_coldSec, hj] using this
    · intro hall h
      refine (allFin_eq_true_iff _).mpr (fun j => ?_)
      unfold P_coldSec
      by_cases hhot : M.isHotSec h j = true
      · simp [hhot]
      · have hF : M.isHotSec h j = false := Bool.eq_false_iff.mpr hhot
        simp [hF, hall h j hF]
  rw [hC1Iff, hCSecIff]
  have hCore := chunked_steps_iff_refChunkRun M q H.z H.hot1 H.hotSec A1 ASec Y hValid
  constructor
  · rintro ⟨⟨⟨hlen, hHot⟩, hC1⟩, hCSec⟩
    exact hCore.mp ⟨hlen, hHot, hC1, hCSec⟩
  · intro hY
    rcases hCore.mpr hY with ⟨hlen, hHot, hC1, hCSec⟩
    exact ⟨⟨⟨hlen, hHot⟩, hC1⟩, hCSec⟩

/-- Characteristic-2 XOR sum over a list of candidate guesses weighted by a boolean indicator. -/
def xorSum {α : Type} {w : Nat} (pred : α -> Bool) (val : α -> Word w) : List α -> Word w
  | [] => wzero w
  | x :: xs =>
    let rest := xorSum pred val xs
    if pred x then wxor (val x) rest else rest

/-- If `pred` is false on every element of `xs`, `xorSum` is zero. -/
theorem xorSum_all_false {α : Type} {w : Nat} (pred : α -> Bool) (val : α -> Word w)
    (xs : List α) (h : ∀ x ∈ xs, pred x = false) :
    xorSum pred val xs = wzero w := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [xorSum]
    have hx : pred x = false := h x (List.Mem.head _)
    rw [hx]
    exact ih (fun y hy => h y (List.Mem.tail _ hy))

/-- **Characteristic-2 Sum Uniqueness:**
    If `pred x = true ↔ x = y_true` and `y_true` appears once in `xs` (no duplicates),
    summing `pred(x) * val(x)` in characteristic 2 extracts `val(y_true)` with ZERO
    mod-2 cancellation. -/
theorem char2_chunk_sum_unique_witness {α : Type} {w : Nat}
    (pred : α -> Bool) (val : α -> Word w) (y_true : α) (xs : List α)
    (hNodup : xs.Nodup) (hMem : y_true ∈ xs)
    (hUniq : ∀ x, pred x = true ↔ x = y_true) :
    xorSum pred val xs = val y_true := by
  induction xs with
  | nil => cases hMem
  | cons x xs ih =>
    simp only [List.nodup_cons] at hNodup
    rcases hNodup with ⟨hxNotIn, hNodupRest⟩
    simp only [xorSum]
    by_cases hx : x = y_true
    · subst hx
      have hT : pred x = true := (hUniq x).mpr rfl
      rw [hT]
      simp only [ite_true]
      have hRestZero : xorSum pred val xs = wzero w := by
        apply xorSum_all_false
        intro y hy
        cases hp : pred y with
        | false => rfl
        | true =>
          have hyEq : y = x := (hUniq y).mp hp
          subst hyEq
          exact absurd hy hxNotIn
      rw [hRestZero, wxor_zero_right]
    · have hF : pred x = false := by
        cases hp : pred x with
        | false => rfl
        | true => exact absurd ((hUniq x).mp hp) hx
      rw [hF]
      have hMemRest : y_true ∈ xs := by
        cases hMem with
        | head => exact absurd rfl hx
        | tail _ hm => exact hm
      exact ih hNodupRest hMemRest

-- ============================================================================
-- Section 2B: Epoch-Level `c_max = 1` Cold Revisit-Free Equivalence
-- ============================================================================

/-- Check whether Tape-1 block `i` is never written during a reference chunk run
    when every non-terminal controller selects `sel1 z ≠ i.val`. -/
def ChunkAvoids1 (M : ChunkedEpochSpec) (i : Fin M.numB1) :
    Nat -> M.Ctrl -> (Fin M.numB1 -> M.Blk1) -> (Fin M.numSec -> Fin M.numB2 -> M.Blk2) -> Prop
  | 0, _, _, _ => True
  | q + 1, z, t1, tSec =>
    if M.isTerminal z then
      ChunkAvoids1 M i q z t1 tSec
    else if hRange : inRangeCtrl M z = true then
      M.sel1 z ≠ i.val ∧
      let i1 : Fin M.numB1 := ⟨M.sel1 z, inRangeCtrl_sel1 hRange⟩
      let (z', b1Out, bSecOut) :=
        M.localVisit z (t1 i1) (fun h => tSec h ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩)
      ChunkAvoids1 M i q z' (updateFin t1 i1 b1Out)
        (fun h => updateFin (tSec h) ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩ (bSecOut h))
    else
      ChunkAvoids1 M i q z t1 tSec

theorem refChunkRun_preserves_unvisited1 (M : ChunkedEpochSpec) (i : Fin M.numB1) :
    ∀ (q : Nat) (z : M.Ctrl) (t1 : Fin M.numB1 -> M.Blk1)
      (tSec : Fin M.numSec -> Fin M.numB2 -> M.Blk2),
      ChunkAvoids1 M i q z t1 tSec ->
      (refChunkRun M q z t1 tSec).2.2.1 i = t1 i := by
  intro q
  induction q with
  | zero => intro _ _ _ _; rfl
  | succ q ih =>
    intro z t1 tSec hAv
    unfold refChunkRun
    unfold ChunkAvoids1 at hAv
    split
    · exact ih z t1 tSec (by simpa [*] using hAv)
    · split
      · rename_i hNotTerm hRange
        simp only [hNotTerm, hRange, dite_true] at hAv
        rcases hAv with ⟨hne, hAvNext⟩
        have hstep := ih _ _ _ hAvNext
        have hiNe : i ≠ ⟨M.sel1 z, inRangeCtrl_sel1 hRange⟩ :=
          fun h => hne (congrArg Fin.val h).symm
        simpa [updateFin, hiNe] using hstep
      · exact ih z t1 tSec (by simpa [*] using hAv)

/-- Check whether secondary block `(h, j)` is never written during a reference chunk run. -/
def ChunkAvoidsSec (M : ChunkedEpochSpec) (h : Fin M.numSec) (j : Fin M.numB2) :
    Nat -> M.Ctrl -> (Fin M.numB1 -> M.Blk1) -> (Fin M.numSec -> Fin M.numB2 -> M.Blk2) -> Prop
  | 0, _, _, _ => True
  | q + 1, z, t1, tSec =>
    if M.isTerminal z then
      ChunkAvoidsSec M h j q z t1 tSec
    else if hRange : inRangeCtrl M z = true then
      M.selSec h z ≠ j.val ∧
      let i1 : Fin M.numB1 := ⟨M.sel1 z, inRangeCtrl_sel1 hRange⟩
      let (z', b1Out, bSecOut) :=
        M.localVisit z (t1 i1) (fun h' => tSec h' ⟨M.selSec h' z, inRangeCtrl_selSec hRange h'⟩)
      ChunkAvoidsSec M h j q z' (updateFin t1 i1 b1Out)
        (fun h' => updateFin (tSec h') ⟨M.selSec h' z, inRangeCtrl_selSec hRange h'⟩ (bSecOut h'))
    else
      ChunkAvoidsSec M h j q z t1 tSec

theorem refChunkRun_preserves_unvisitedSec (M : ChunkedEpochSpec)
    (h : Fin M.numSec) (j : Fin M.numB2) :
    ∀ (q : Nat) (z : M.Ctrl) (t1 : Fin M.numB1 -> M.Blk1)
      (tSec : Fin M.numSec -> Fin M.numB2 -> M.Blk2),
      ChunkAvoidsSec M h j q z t1 tSec ->
      (refChunkRun M q z t1 tSec).2.2.2 h j = tSec h j := by
  intro q
  induction q with
  | zero => intro _ _ _ _; rfl
  | succ q ih =>
    intro z t1 tSec hAv
    unfold refChunkRun
    unfold ChunkAvoidsSec at hAv
    split
    · exact ih z t1 tSec (by simpa [*] using hAv)
    · split
      · rename_i hNotTerm hRange
        simp only [hNotTerm, hRange, dite_true] at hAv
        rcases hAv with ⟨hne, hAvNext⟩
        have hstep := ih _ _ _ hAvNext
        have hjNe : j ≠ ⟨M.selSec h z, inRangeCtrl_selSec hRange h⟩ :=
          fun he => hne (congrArg Fin.val he).symm
        simpa [updateFin, hjNe] using hstep
      · exact ih z t1 tSec (by simpa [*] using hAv)

/-- Sequential execution of `s` chunks of `q` visits on the full tape state. -/
def runChunksFull (M : ChunkedEpochSpec) (q : Nat) :
    Nat -> M.Ctrl -> (Fin M.numB1 -> M.Blk1) -> (Fin M.numSec -> Fin M.numB2 -> M.Blk2) ->
    M.Ctrl × (Fin M.numB1 -> M.Blk1) × (Fin M.numSec -> Fin M.numB2 -> M.Blk2)
  | 0, z, t1, tSec => (z, t1, tSec)
  | s + 1, z, t1, tSec =>
    let (_, z1, t1', tSec') := refChunkRun M q z t1 tSec
    runChunksFull M q s z1 t1' tSec'

/-- **Epoch-Level `c_max = 1` Invariant (`epoch_cold_revisit_free_matches_full_trace`):**
    If cold Tape-1 block `i` (and cold secondary block `(h, j)`) is NOT visited in any
    chunk prior to chunk `s`, then at the entry of chunk `s`, the full-tape value of
    block `i` (resp. `(h, j)`) is STILL identical to its epoch-start value `A_{e, i}`
    (resp. `A_{e, h, j}`). Consequently, chunk `s` needs ONLY epoch-start `A_e` and
    the hot cache `C_{e, s-1}`, NEVER an intra-epoch cold checkpoint! -/
theorem epoch_cold_revisit_free_matches_full_trace (M : ChunkedEpochSpec) (q : Nat)
    (i : Fin M.numB1) (h : Fin M.numSec) (j : Fin M.numB2) :
    ∀ (s : Nat) (z0 : M.Ctrl) (t1_0 : Fin M.numB1 -> M.Blk1)
      (tSec_0 : Fin M.numSec -> Fin M.numB2 -> M.Blk2),
      (∀ k : Nat, k < s ->
        let st := runChunksFull M q k z0 t1_0 tSec_0
        ChunkAvoids1 M i q st.1 st.2.1 st.2.2 ∧
        ChunkAvoidsSec M h j q st.1 st.2.1 st.2.2) ->
      (runChunksFull M q s z0 t1_0 tSec_0).2.1 i = t1_0 i ∧
      (runChunksFull M q s z0 t1_0 tSec_0).2.2 h j = tSec_0 h j := by
  intro s
  induction s with
  | zero =>
    intro _ _ _ _; exact ⟨rfl, rfl⟩
  | succ s ih =>
    intro z0 t1_0 tSec_0 hAvoid
    have h0 := hAvoid 0 (Nat.zero_lt_succ s)
    simp only [runChunksFull] at h0
    let r0 := refChunkRun M q z0 t1_0 tSec_0
    have hPres1 : r0.2.2.1 i = t1_0 i :=
      refChunkRun_preserves_unvisited1 M i q z0 t1_0 tSec_0 h0.1
    have hPresSec : r0.2.2.2 h j = tSec_0 h j :=
      refChunkRun_preserves_unvisitedSec M h j q z0 t1_0 tSec_0 h0.2
    have hAvoidTail :
        ∀ k : Nat, k < s ->
          let st := runChunksFull M q k r0.2.1 r0.2.2.1 r0.2.2.2
          ChunkAvoids1 M i q st.1 st.2.1 st.2.2 ∧
          ChunkAvoidsSec M h j q st.1 st.2.1 st.2.2 := by
      intro k hk
      have hk' := hAvoid (k + 1) (Nat.succ_lt_succ hk)
      simpa [runChunksFull, r0] using hk'
    have hRec := ih r0.2.1 r0.2.2.1 r0.2.2.2 hAvoidTail
    simpa [runChunksFull, r0, hPres1, hPresSec] using hRec

-- ============================================================================
-- Section 3: Depth-1 Linear XOR Slice Assembly of `C_{e, 0}` in Char 2
-- ============================================================================

/-- Exact 4-step characteristic-2 linear XOR slice assembly step:
    1. `tgt := tgt ^^^ q_tmp`
    2. `q_tmp := q_tmp ^^^ val`  (`Add(A_{e, j_t}, lam, q_tmp)`)
    3. `tgt := tgt ^^^ q_tmp`
    4. `q_tmp := q_tmp ^^^ val`  (`Add(A_{e, j_t}, lam, q_tmp)`)
    Cancels arbitrary dirty initial contents of `q_tmp` completely! -/
def sliceXorStep {w : Nat} (tgt q_tmp val : Word w) : Word w × Word w :=
  let tgt1 := wxor tgt q_tmp
  let q1 := wxor q_tmp val
  let tgt2 := wxor tgt1 q1
  let q2 := wxor q1 val
  (tgt2, q2)

/-- **Exact Linear XOR Slice Cancellation & Bit-Exact Restoration:**
    For ANY dirty target slice `tgt`, ANY dirty scratch register `q_tmp`, and ANY
    scaled value `val = lam * A_{e, j_t}` in characteristic 2, `sliceXorStep`
    accumulates `tgt ^^^ val` AND restores `q_tmp` bit-exact! -/
theorem linear_xor_slice_exact_and_restores {w : Nat} (tgt q_tmp val : Word w) :
    sliceXorStep tgt q_tmp val = (wxor tgt val, q_tmp) := by
  dsimp only [sliceXorStep]
  have htgt : wxor (wxor tgt q_tmp) (wxor q_tmp val) = wxor tgt val := by
    rw [wxor_assoc, ← wxor_assoc q_tmp q_tmp val, wxor_self, wxor_zero_left]
  have hq : wxor (wxor q_tmp val) val = q_tmp := by
    rw [wxor_assoc, wxor_self, wxor_zero_right]
  rw [htgt, hq]

/-- Sequential loop assembling `n` hot-cache slices `C_{e, 0} = ||_{t=0}^{n-1} A_{e, j_t}`
    using a SINGLE shared dirty scratch register `q_tmp`, tracking maximum active
    recursion depth (`<= 1`, independent of `H_hot`!). -/
def assembleHotCacheLoop {w : Nat} :
    (n : Nat) -> (Fin n -> Word w) -> Word w -> (Fin n -> Word w) ->
    (Fin n -> Word w) × Word w × Nat
  | 0, tgt, q_tmp, _ => (tgt, q_tmp, 0)
  | n + 1, tgt, q_tmp, vals =>
    let lastIdx : Fin (n + 1) := ⟨n, Nat.lt_succ_self n⟩
    let (tgtPref, qMid, dPref) :=
      assembleHotCacheLoop n (fun i : Fin n => tgt i.castSucc) q_tmp
        (fun i : Fin n => vals i.castSucc)
    let (tgtLast, qFinal) := sliceXorStep (tgt lastIdx) qMid (vals lastIdx)
    let tgtOut : Fin (n + 1) -> Word w := fun i =>
      if h : i.val < n then tgtPref ⟨i.val, h⟩ else tgtLast
    (tgtOut, qFinal, Nat.max dPref 1)

/-- **Epoch-Boundary `C_{e, 0}` Assembly Theorem (`linear_xor_assembly_exact_and_restores`):**
    Assembling ALL `hHot` slices of `C_{e, 0}` via `assembleHotCacheLoop`:
    1. Accumulates `wxor (tgt t) (vals t)` into every slice `t : Fin hHot`,
    2. Restores the dirty scratch register `q_tmp` bit-exact, AND
    3. Maintains active `Add` stack depth `<= 1` (eliminating the `E * H_hot` stack trap!). -/
theorem linear_xor_assembly_exact_and_restores {w : Nat} (hHot : Nat) :
    ∀ (tgt : Fin hHot -> Word w) (q_tmp : Word w) (vals : Fin hHot -> Word w),
      let res := assembleHotCacheLoop hHot tgt q_tmp vals
      (∀ t : Fin hHot, res.1 t = wxor (tgt t) (vals t)) ∧
      res.2.1 = q_tmp ∧
      res.2.2 ≤ 1 := by
  induction hHot with
  | zero =>
    intro tgt q_tmp vals
    refine ⟨fun t => Fin.elim0 t, rfl, Nat.zero_le 1⟩
  | succ n ih =>
    intro tgt q_tmp vals
    have hPref := ih (fun i : Fin n => tgt i.castSucc) q_tmp (fun i : Fin n => vals i.castSucc)
    rcases hPref with ⟨hPrefTgt, hPrefQ, hPrefD⟩
    dsimp only [assembleHotCacheLoop]
    rw [hPrefQ, linear_xor_slice_exact_and_restores]
    refine ⟨?_, rfl, ?_⟩
    · intro t
      by_cases ht : t.val < n
      · simp only [ht, dite_true]
        have hEq : (⟨t.val, ht⟩ : Fin n).castSucc = t := Fin.ext rfl
        simpa [hEq] using hPrefTgt ⟨t.val, ht⟩
      · simp only [ht, dite_false]
        have hlt : t.val < n + 1 := t.isLt
        have hval : t.val = n := by omega
        have hEq : t = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hval
        rw [hEq]
    · exact Nat.max_le.mpr ⟨hPrefD, Nat.le_refl 1⟩

-- ============================================================================
-- Section 4: Epoch-DAG Weighted-Path Stack Bound `W <= E * (m + g + 3)`
-- ============================================================================

/-- Nodes in the Stage N19 oblivious `(E, H_hot)` chunked replay DAG (`c_max = 1`). -/
inductive ChunkDagNode where
  | init : ChunkDagNode
  | epochBoundary : Nat -> ChunkDagNode        -- A_{e, *} (e >= 0; e = 0 connects to init)
  | hotAssembly : Nat -> ChunkDagNode          -- C_{e, 0} linear depth-1 slice assembly
  | chunkState : Nat -> Nat -> ChunkDagNode    -- H_{e, s} for epoch e, chunk 1 <= s <= m
  deriving DecidableEq

/-- Weighted dependency edges in the `c_max = 1` chunked epoch DAG:
    - `hotAssembly e -> epochBoundary e` (weight `1`: depth-1 linear XOR slice loop)
    - `chunkState e 1 -> hotAssembly e` (weight `1`: hot-cache entry)
    - `chunkState e (s+1) -> chunkState e s` (weight `1`: hot-cache boundary carry `C_{e, s}`)
    - `chunkState e s -> epochBoundary e` (weight `g`: cold block `A_{e, i}` from epoch `e`!)
    - `epochBoundary (e+1) -> chunkState e s` (weight `1`: unique chunk `s^*(e, i) <= m`)
    - `epochBoundary (e+1) -> epochBoundary e` (weight `1`: cold block unvisited in epoch `e`)
    - `epochBoundary 0 -> init` (weight `0`) -/
inductive ChunkDagEdge (m g : Nat) : ChunkDagNode -> ChunkDagNode -> Nat -> Prop where
  | initEdge : ChunkDagEdge m g (.epochBoundary 0) .init 0
  | hotToBoundary (e : Nat) : ChunkDagEdge m g (.hotAssembly e) (.epochBoundary e) 1
  | chunkFirstToHot (e : Nat) : ChunkDagEdge m g (.chunkState e 1) (.hotAssembly e) 1
  | chunkStep (e s : Nat) (hs : 1 ≤ s) (hsm : s < m) :
      ChunkDagEdge m g (.chunkState e (s + 1)) (.chunkState e s) 1
  | chunkColdRead (e s : Nat) (hs : 1 ≤ s) (hsm : s ≤ m) :
      ChunkDagEdge m g (.chunkState e s) (.epochBoundary e) g
  | boundaryToChunk (e s : Nat) (hs : 1 ≤ s) (hsm : s ≤ m) :
      ChunkDagEdge m g (.epochBoundary (e + 1)) (.chunkState e s) 1
  | boundarySkip (e : Nat) :
      ChunkDagEdge m g (.epochBoundary (e + 1)) (.epochBoundary e) 1

/-- Inductive weighted path in the `c_max = 1` chunked epoch DAG. -/
inductive ChunkWeightedPath (m g : Nat) : ChunkDagNode -> ChunkDagNode -> Nat -> Prop where
  | refl (u : ChunkDagNode) : ChunkWeightedPath m g u u 0
  | step {u v z : ChunkDagNode} {w ws : Nat} :
      ChunkDagEdge m g u v w ->
      ChunkWeightedPath m g v z ws ->
      ChunkWeightedPath m g u z (w + ws)

/-- Potential function certifying that `g` is paid AT MOST ONCE per epoch! -/
def chunkDagPot (m g : Nat) : ChunkDagNode -> Nat
  | .init => 0
  | .epochBoundary e => e * (m + g + 3)
  | .hotAssembly e => e * (m + g + 3) + 1
  | .chunkState e s => e * (m + g + 3) + 2 + s + g

theorem chunkDagEdge_pot_le {m g : Nat} {u v : ChunkDagNode} {w : Nat}
    (he : ChunkDagEdge m g u v w) :
    chunkDagPot m g v + w ≤ chunkDagPot m g u := by
  cases he with
  | initEdge =>
    simp [chunkDagPot]
  | hotToBoundary e =>
    simp [chunkDagPot]
  | chunkFirstToHot e =>
    simp [chunkDagPot]
    omega
  | chunkStep e s hs hsm =>
    simp [chunkDagPot]
    omega
  | chunkColdRead e s hs hsm =>
    simp [chunkDagPot]
    omega
  | boundaryToChunk e s hs hsm =>
    simp only [chunkDagPot, Nat.succ_mul]
    omega
  | boundarySkip e =>
    simp only [chunkDagPot, Nat.succ_mul]
    omega

theorem chunk_dag_path_weight_le {m g : Nat} {u v : ChunkDagNode} {W : Nat}
    (hp : ChunkWeightedPath m g u v W) :
    W + chunkDagPot m g v ≤ chunkDagPot m g u := by
  induction hp with
  | refl u =>
    simp
  | step he _ ih =>
    have hEdge := chunkDagEdge_pot_le he
    omega

/-- **Epoch-DAG Weighted-Path Stack Bound (`chunk_dag_weighted_path_bound`):**
    EVERY dependency path from `epochBoundary E` to `init` in the `c_max = 1` chunked
    epoch DAG has total stack weight `W <= E * (m + g + 3)`, paying `g` AT MOST ONCE
    per epoch even when `L * b_2 >> S`! -/
theorem chunk_dag_weighted_path_bound (E m g W : Nat)
    (hp : ChunkWeightedPath m g (.epochBoundary E) .init W) :
    W ≤ E * (m + g + 3) := by
  have h := chunk_dag_path_weight_le hp
  simpa [chunkDagPot] using h

-- ============================================================================
-- Section 5: Sharpness Negative Control (`c_max = 2` Staggered Revisit Barrier)
-- ============================================================================

/-- Staggered revisit schedule inside an `m`-chunk epoch:
    Cold block `t` (`0 <= t < m - 1`) is visited in EXACTLY chunks `t` and `t + 1`. -/
def staggeredBlockInChunk (t s : Nat) : Bool :=
  decide (s = t ∨ s = t + 1)

/-- Count how many chunks `s : Fin n` satisfy predicate `p`. -/
def countFin : {n : Nat} -> (Fin n -> Bool) -> Nat
  | 0, _ => 0
  | n + 1, p => countFin (fun i : Fin n => p i.castSucc) + (if p ⟨n, Nat.lt_succ_self n⟩ then 1 else 0)

theorem countFin_staggered_le_two (t : Nat) :
    ∀ n : Nat,
      (countFin (fun s : Fin n => staggeredBlockInChunk t s.val) ≤
        (if t < n then 1 else 0) + (if t + 1 < n then 1 else 0)) := by
  intro n
  induction n with
  | zero =>
    simp [countFin]
  | succ n ih =>
    simp only [countFin]
    have hCast :
        countFin (fun i : Fin n => staggeredBlockInChunk t i.castSucc.val) =
        countFin (fun s : Fin n => staggeredBlockInChunk t s.val) := rfl
    rw [hCast]
    by_cases h1 : n = t
    · subst h1
      have ht : ¬ (n < n) := Nat.lt_irrefl n
      have ht1 : ¬ (n + 1 < n) := by omega
      simp only [ht, ht1, ite_false] at ih
      have hLast : staggeredBlockInChunk n n = true := by
        simp [staggeredBlockInChunk]
      have hLt : n < n + 1 := Nat.lt_succ_self n
      have hLt1 : ¬ (n + 1 < n + 1) := Nat.lt_irrefl (n + 1)
      simp only [hLast, hLt, hLt1, ite_true, ite_false]
      omega
    · by_cases h2 : n = t + 1
      · subst h2
        have ht : t < t + 1 := Nat.lt_succ_self t
        have ht1 : ¬ (t + 1 < t + 1) := Nat.lt_irrefl (t + 1)
        simp only [ht, ht1, ite_true, ite_false] at ih
        have hLast : staggeredBlockInChunk t (t + 1) = true := by
          simp [staggeredBlockInChunk]
        have hLt : t < t + 1 + 1 := by omega
        have hLt1 : t + 1 < t + 1 + 1 := Nat.lt_succ_self (t + 1)
        simp only [hLast, hLt, hLt1, ite_true]
        omega
      · have hLast : staggeredBlockInChunk t n = false := by
          simp only [staggeredBlockInChunk, decide_eq_false_iff_not]
          intro h
          cases h with
          | inl hl => exact h1 hl
          | inr hr => exact h2 hr
        simp only [hLast, Bool.false_eq_true, ite_false, Nat.add_zero]
        have hI1 : (if t < n + 1 then 1 else 0) = (if t < n then 1 else 0) := by
          by_cases h : t < n
          · have h' : t < n + 1 := by omega
            simp [h, h']
          · have h' : ¬ (t < n + 1) := by omega
            simp [h, h']
        have hI2 : (if t + 1 < n + 1 then 1 else 0) = (if t + 1 < n then 1 else 0) := by
          by_cases h : t + 1 < n
          · have h' : t + 1 < n + 1 := by omega
            simp [h, h']
          · have h' : ¬ (t + 1 < n + 1) := by omega
            simp [h, h']
        rw [hI1, hI2]
        omega

/-- **Sharpness Witness Has `c_max = 2`:**
    Every block `t` in the staggered schedule is visited in at most 2 chunks of the epoch. -/
theorem staggered_schedule_cmax_two (m t : Nat) :
    countFin (fun s : Fin m => staggeredBlockInChunk t s.val) ≤ 2 := by
  have h := countFin_staggered_le_two t m
  split at h <;> split at h <;> omega

/-- Nodes in the `c_max = 2` staggered revisit DAG, which MUST introduce intra-epoch
    cold checkpoints `midBlock e t` (`B_{e, t, i_t}`) between chunk `t` and chunk `t + 1`. -/
inductive RevisitDagNode where
  | epochBoundary : Nat -> RevisitDagNode
  | chunkState : Nat -> Nat -> RevisitDagNode    -- H_{e, s} (1 <= s <= m)
  | midBlock : Nat -> Nat -> RevisitDagNode      -- B_{e, t, i_t} (1 <= t <= m - 1)
  deriving DecidableEq

inductive RevisitDagEdge (m g : Nat) : RevisitDagNode -> RevisitDagNode -> Nat -> Prop where
  | boundaryToLastChunk (e : Nat) :
      RevisitDagEdge m g (.epochBoundary (e + 1)) (.chunkState e m) 1
  | chunkReadsMidBlock (e t : Nat) (ht : 1 ≤ t) (htm : t < m) :
      RevisitDagEdge m g (.chunkState e (t + 1)) (.midBlock e t) g
  | midBlockFromChunk (e t : Nat) (ht : 1 ≤ t) (htm : t < m) :
      RevisitDagEdge m g (.midBlock e t) (.chunkState e t) 1
  | firstChunkToBoundary (e : Nat) :
      RevisitDagEdge m g (.chunkState e 1) (.epochBoundary e) 1

inductive RevisitWeightedPath (m g : Nat) : RevisitDagNode -> RevisitDagNode -> Nat -> Prop where
  | refl (u : RevisitDagNode) : RevisitWeightedPath m g u u 0
  | step {u v z : RevisitDagNode} {w ws : Nat} :
      RevisitDagEdge m g u v w ->
      RevisitWeightedPath m g v z ws ->
      RevisitWeightedPath m g u z (w + ws)

theorem revisitPath_append {m g : Nat} {u v z : RevisitDagNode} {w1 w2 : Nat}
    (p1 : RevisitWeightedPath m g u v w1) (p2 : RevisitWeightedPath m g v z w2) :
    RevisitWeightedPath m g u z (w1 + w2) := by
  induction p1 with
  | refl _ => simpa using p2
  | step he _ ih =>
    rw [Nat.add_assoc]
    exact .step he (ih p2)

/-- Explicit intra-epoch staggered chain:
    `H_{e, k+1} --(g)--> B_{e, k} --(1)--> H_{e, k} --(g)--> ... --(1)--> H_{e, 1}`
    of exact weight `k * (g + 1)`. -/
theorem staggeredIntraChain (m g e : Nat) :
    ∀ k : Nat, k < m ->
      RevisitWeightedPath m g (.chunkState e (k + 1)) (.chunkState e 1) (k * (g + 1))
  | 0, _ => by
    simpa using RevisitWeightedPath.refl (m := m) (g := g) (.chunkState e 1)
  | k + 1, hkm => by
    have hkPos : 1 ≤ k + 1 := Nat.succ_le_succ (Nat.zero_le k)
    have e1 : RevisitDagEdge m g (.chunkState e (k + 2)) (.midBlock e (k + 1)) g :=
      .chunkReadsMidBlock e (k + 1) hkPos hkm
    have e2 : RevisitDagEdge m g (.midBlock e (k + 1)) (.chunkState e (k + 1)) 1 :=
      .midBlockFromChunk e (k + 1) hkPos hkm
    have tail := staggeredIntraChain m g e k (by omega)
    have hEq : g + (1 + k * (g + 1)) = (k + 1) * (g + 1) := by
      rw [Nat.succ_mul]
      omega
    rw [← hEq]
    exact .step e1 (.step e2 tail)

/-- Explicit `E`-epoch staggered `c_max = 2` path from `epochBoundary E` to `epochBoundary 0`. -/
theorem staggeredMultiEpochChain (E m g : Nat) (hm : 1 ≤ m) :
    RevisitWeightedPath m g (.epochBoundary E) (.epochBoundary 0)
      (E * ((m - 1) * (g + 1) + 2)) := by
  induction E with
  | zero =>
    simpa using RevisitWeightedPath.refl (m := m) (g := g) (.epochBoundary 0)
  | succ E ih =>
    have hmEq : (m - 1) + 1 = m := Nat.sub_add_cancel hm
    have hlt : m - 1 < m := by omega
    have hIntra := staggeredIntraChain m g E (m - 1) hlt
    rw [hmEq] at hIntra
    have hEpoch : RevisitWeightedPath m g (.epochBoundary (E + 1)) (.epochBoundary E)
        ((m - 1) * (g + 1) + 2) := by
      have hTail := revisitPath_append hIntra
        (.step (.firstChunkToBoundary E) (.refl (.epochBoundary E)))
      have hFull := RevisitWeightedPath.step (.boundaryToLastChunk E) hTail
      have hW : 1 + ((m - 1) * (g + 1) + (1 + 0)) = (m - 1) * (g + 1) + 2 := by omega
      rw [hW] at hFull
      exact hFull
    have hTotal := revisitPath_append hEpoch ih
    have hSum : ((m - 1) * (g + 1) + 2) + E * ((m - 1) * (g + 1) + 2) =
        (E + 1) * ((m - 1) * (g + 1) + 2) := by
      rw [Nat.succ_mul, Nat.add_comm]
    rw [hSum] at hTotal
    exact hTotal

/-- **Sharpness Lower Bound (`c_max = 2`):**
    There exists an explicit valid path in the `c_max = 2` staggered revisit DAG of
    weight `W >= E * (m - 1) * (g + 1)` — blowing up linearly in `m - 1`! -/
theorem staggered_cmax2_path_weight_ge (E m g : Nat) (hm : 1 ≤ m) :
    ∃ W : Nat,
      RevisitWeightedPath m g (.epochBoundary E) (.epochBoundary 0) W ∧
      E * (m - 1) * (g + 1) ≤ W := by
  refine ⟨E * ((m - 1) * (g + 1) + 2), staggeredMultiEpochChain E m g hm, ?_⟩
  rw [Nat.mul_assoc]
  exact Nat.mul_le_mul_left E (Nat.le_add_right _ 2)

/-- **Snap-Back to Stage N18 Barrier:**
    Whenever `m >= 2`, twice the `c_max = 2` staggered stack weight already exceeds
    `E * m * g = R * b_2`, snapping straight back to Stage N18's `S^3 >= R^2 w_v^2` barrier! -/
theorem staggered_cmax2_recovers_n18_barrier (E m g : Nat) (hm : 2 ≤ m) :
    E * m * g ≤ 2 * (E * (m - 1) * (g + 1)) := by
  have hm2 : m ≤ 2 * (m - 1) := by omega
  have h1 : E * m ≤ E * (2 * (m - 1)) := Nat.mul_le_mul_left E hm2
  have h2 : E * m * g ≤ E * (2 * (m - 1)) * (g + 1) :=
    Nat.mul_le_mul h1 (Nat.le_succ g)
  have hEq : E * (2 * (m - 1)) * (g + 1) = 2 * (E * (m - 1) * (g + 1)) := by
    rw [← Nat.mul_assoc E 2 (m - 1), Nat.mul_comm E 2, Nat.mul_assoc 2 E (m - 1),
        Nat.mul_assoc 2 (E * (m - 1)) (g + 1)]
  omega

/-- Concrete 1-tape (`numSec = 0`, `numB1 = 1`) 2-chunk TM where cold block `0` is
    visited in chunk 1 (`false -> true`) AND revisited in chunk 2 (`true -> false`).
    Proves that skipping the intra-epoch checkpoint `B_{e, 1, 0}` and reading stale
    `A_{e, 0} = false` in chunk 2 accepts a forged transcript `Y_stale != Y_true`! -/
def staleTestSpec : ChunkedEpochSpec where
  numSec := 0
  numB1 := 1
  numB2 := 1
  Ctrl := Bool
  Blk1 := Bool
  Blk2 := Bool
  decCtrl := inferInstance
  decBlk1 := inferInstance
  decBlk2 := inferInstance
  zeroBlk1 := false
  zeroBlk2 := false
  isTerminal := fun _ => false
  validCtrl := fun _ => true
  sel1 := fun _ => 0
  selSec := fun h => Fin.elim0 h
  isHot1 := fun _ => false
  isHotSec := fun h => Fin.elim0 h
  localVisit := fun _z b1 bSec => (!b1, !b1, bSec)

theorem cmax2_skipping_mid_checkpoint_corrupts :
    let A1_epoch0 : Fin 1 -> Bool := fun _ => false
    let ASec_epoch0 : Fin 0 -> Fin 1 -> Bool := fun h => Fin.elim0 h
    let H0 : ChunkBoundary staleTestSpec :=
      { z := false, hot1 := A1_epoch0, hotSec := ASec_epoch0 }
    -- Run chunk 1 (1 visit) directly: mutates cold block 0 from false to true, z -> true
    let (_, z1, t1_after_chunk1, tSec_after_chunk1) :=
      refChunkRun staleTestSpec 1 H0.z A1_epoch0 ASec_epoch0
    -- True chunk 2 transcript uses updated block 0 (true -> false)
    let Y_true_chunk2 :=
      (refChunkRun staleTestSpec 1 z1 t1_after_chunk1 tSec_after_chunk1).1
    -- Stale chunk 2 boundary uses epoch-start A1_epoch0 (false -> true)
    let H1 : ChunkBoundary staleTestSpec :=
      { z := z1, hot1 := A1_epoch0, hotSec := ASec_epoch0 }
    let Y_stale_chunk2 :=
      (refChunkRun staleTestSpec 1 H1.z A1_epoch0 ASec_epoch0).1
    chunkAccepted staleTestSpec H1 A1_epoch0 ASec_epoch0 1 Y_stale_chunk2 = true ∧
    chunkAccepted staleTestSpec H1 A1_epoch0 ASec_epoch0 1 Y_true_chunk2 = false ∧
    Y_stale_chunk2 ≠ Y_true_chunk2 := by
  refine ⟨rfl, rfl, ?_⟩
  intro hEq
  have hHead := congrArg (fun l : List (ChunkVisitEntry staleTestSpec) =>
    l.head?.map (fun e => e.b1_in)) hEq
  cases hHead

end Wall2N19
