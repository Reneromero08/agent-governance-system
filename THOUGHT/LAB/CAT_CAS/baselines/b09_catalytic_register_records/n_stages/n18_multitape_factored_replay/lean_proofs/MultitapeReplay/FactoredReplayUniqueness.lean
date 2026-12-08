/-!
  MultitapeReplay/FactoredReplayUniqueness.lean

  Zero-Mathlib Lean 4.35.0 formalization of:
  1. Multi-tape factored replay predicates `P^{(1)}` and `P^{(sec)}` with both mandatory
     soundness guards (terminal padding + out-of-range block-index rejection),
     proving exact existence, uniqueness (`<-> Y = Y_true`), buffer exactness, and
     characteristic-2 sum uniqueness (no spurious mod-2 cancellations).
  2. Theorem 2 deterministic/unambiguous `k`-party visit communication transcript
     uniqueness (`<-> pi = pi_true`) by induction on transcript bit `m`.
  3. Non-vacuous negative control: dropping `P^{(sec)}` allows a concrete forged
     transcript `Y_fake != Y_true` to satisfy all `P^{(1)}` checks and corrupt
     the characteristic-2 sum (`1 + 1 = 0`).
  4. Weighted-path stack bound `W(V) <= E * (rMax + g + 2)` over ALL dependency
     paths in the epoch DAG.
-/

namespace MultitapeReplay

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

/-- Abstract deterministic `k`-tape (`1` primary + `numSec` secondary tapes)
    epoch-visit specification with explicit terminal flag and range validation. -/
structure MultiTapeEpochSpec where
  numSec : Nat
  numB1 : Nat
  numB2 : Nat
  Ctrl : Type
  Blk1 : Type
  Blk2 : Type
  decCtrl : DecidableEq Ctrl
  decBlk1 : DecidableEq Blk1
  decBlk2 : DecidableEq Blk2
  zeroBlk2 : Blk2
  isTerminal : Ctrl -> Bool
  validCtrl : Ctrl -> Bool
  sel1 : Ctrl -> Nat
  selSec : Fin numSec -> Ctrl -> Nat
  localVisit : Ctrl -> Blk1 -> (Fin numSec -> Blk2) -> Ctrl × Blk1 × (Fin numSec -> Blk2)

attribute [instance] MultiTapeEpochSpec.decCtrl MultiTapeEpochSpec.decBlk1 MultiTapeEpochSpec.decBlk2

/-- Guard 2 predicate: controller is syntactically valid and selects in-range blocks
    on Tape 1 (`< numB1`) and all secondary tapes (`< numB2`). -/
def inRangeCtrl (M : MultiTapeEpochSpec) (z : M.Ctrl) : Bool :=
  M.validCtrl z && decide (M.sel1 z < M.numB1) &&
    allFin (fun h : Fin M.numSec => decide (M.selSec h z < M.numB2))

theorem inRangeCtrl_sel1 {M : MultiTapeEpochSpec} {z : M.Ctrl} (h : inRangeCtrl M z = true) :
    M.sel1 z < M.numB1 := by
  simp only [inRangeCtrl, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.2

theorem inRangeCtrl_selSec {M : MultiTapeEpochSpec} {z : M.Ctrl} (h : inRangeCtrl M z = true)
    (t : Fin M.numSec) : M.selSec t z < M.numB2 := by
  simp only [inRangeCtrl, Bool.and_eq_true] at h
  have hall := (allFin_eq_true_iff _).mp h.2 t
  exact of_decide_eq_true hall

/-- One visit's guessed transcript entry `(z_t, B_{*, t}^{in}, B_{*, t}^{out})`. -/
structure VisitEntry (M : MultiTapeEpochSpec) where
  z_out : M.Ctrl
  b_in : Fin M.numSec -> M.Blk2
  b_out : Fin M.numSec -> M.Blk2

theorem VisitEntry.ext {M : MultiTapeEpochSpec} {e1 e2 : VisitEntry M}
    (hz : e1.z_out = e2.z_out)
    (hin : ∀ h, e1.b_in h = e2.b_in h)
    (hout : ∀ h, e1.b_out h = e2.b_out h) : e1 = e2 := by
  cases e1 with
  | mk z1 i1 o1 =>
    cases e2 with
    | mk z2 i2 o2 =>
      simp only at hz hin hout
      subst hz
      have h1 : i1 = i2 := funext hin
      have h2 : o1 = o2 := funext hout
      subst h1
      subst h2
      rfl

/-- Global reference state (used only to define semantics; never materialized by simulator). -/
structure RefState (M : MultiTapeEpochSpec) where
  z : M.Ctrl
  A1 : Fin M.numB1 -> M.Blk1
  Asec : Fin M.numSec -> Fin M.numB2 -> M.Blk2

/-- One reference visit step with Guard 1 (terminal padding emits `z_t = z_{t-1}` and
    `B^{in} = B^{out} = zeroBlk2`). -/
def refStep (M : MultiTapeEpochSpec) (st : RefState M) : RefState M × VisitEntry M :=
  if M.isTerminal st.z = true then
    (st, ⟨st.z, fun _ => M.zeroBlk2, fun _ => M.zeroBlk2⟩)
  else
    if h1 : M.sel1 st.z < M.numB1 then
      if h2 : allFin (fun h : Fin M.numSec => decide (M.selSec h st.z < M.numB2)) = true then
        let i : Fin M.numB1 := ⟨M.sel1 st.z, h1⟩
        let j : Fin M.numSec -> Fin M.numB2 := fun h =>
          ⟨M.selSec h st.z, of_decide_eq_true ((allFin_eq_true_iff _).mp h2 h)⟩
        let b1 := st.A1 i
        let bsec : Fin M.numSec -> M.Blk2 := fun h => st.Asec h (j h)
        let res := M.localVisit st.z b1 bsec
        let z' := res.1
        let b1' := res.2.1
        let bsec' := res.2.2
        let st' : RefState M :=
          ⟨z', updateFin st.A1 i b1', fun h => updateFin (st.Asec h) (j h) (bsec' h)⟩
        (st', ⟨z', bsec, bsec'⟩)
      else
        (st, ⟨st.z, fun _ => M.zeroBlk2, fun _ => M.zeroBlk2⟩)
    else
      (st, ⟨st.z, fun _ => M.zeroBlk2, fun _ => M.zeroBlk2⟩)

/-- Reference multi-visit evolution of length `m`. -/
def refRun (M : MultiTapeEpochSpec) : Nat -> RefState M -> RefState M × List (VisitEntry M)
  | 0, st => (st, [])
  | m + 1, st =>
    let prev := refRun M m st
    let next := refStep M prev.1
    (next.1, prev.2 ++ [next.2])

theorem refRun_length (M : MultiTapeEpochSpec) (m : Nat) (st : RefState M) :
    (refRun M m st).2.length = m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp [refRun, ih]

/-- Last outgoing controller in a visit list (or `z0` if empty). -/
def lastCtrl {M : MultiTapeEpochSpec} (z0 : M.Ctrl) : List (VisitEntry M) -> M.Ctrl
  | [] => z0
  | e :: es => lastCtrl e.z_out es

theorem lastCtrl_append_singleton {M : MultiTapeEpochSpec} (z0 : M.Ctrl)
    (pref : List (VisitEntry M)) (e : VisitEntry M) :
    lastCtrl z0 (pref ++ [e]) = e.z_out := by
  induction pref generalizing z0 with
  | nil => rfl
  | cons x xs ih => exact ih x.z_out

/-- Guard 2 global check on `Y`: `z0` and every `z_t` in `Y` satisfy `inRangeCtrl`. -/
def guardValidY (M : MultiTapeEpochSpec) (z0 : M.Ctrl) (Y : List (VisitEntry M)) : Bool :=
  inRangeCtrl M z0 && Y.all (fun e => inRangeCtrl M e.z_out)

theorem guardValidY_append_singleton (M : MultiTapeEpochSpec) (z0 : M.Ctrl)
    (pref : List (VisitEntry M)) (e : VisitEntry M) :
    guardValidY M z0 (pref ++ [e]) = (guardValidY M z0 pref && inRangeCtrl M e.z_out) := by
  simp [guardValidY, List.all_append, Bool.and_assoc]

/-- One step of Tape-1 factored replay `P^{(1)}_i`, enforcing Guard 1 (terminal padding). -/
def stepTape1 (M : MultiTapeEpochSpec) (i : Fin M.numB1)
    (acc : M.Ctrl × M.Blk1 × Bool) (e : VisitEntry M) : M.Ctrl × M.Blk1 × Bool :=
  let z_prev := acc.1
  let buf := acc.2.1
  let ok := acc.2.2
  if M.sel1 z_prev = i.val then
    if M.isTerminal z_prev = true then
      let check :=
        decide (e.z_out = z_prev) &&
          allFin (fun h : Fin M.numSec =>
            decide (e.b_in h = M.zeroBlk2) && decide (e.b_out h = M.zeroBlk2))
      (e.z_out, buf, ok && check)
    else
      let res := M.localVisit z_prev buf e.b_in
      let check :=
        decide (e.z_out = res.1) &&
          allFin (fun h : Fin M.numSec => decide (e.b_out h = res.2.2 h))
      (e.z_out, res.2.1, ok && check)
  else
    (e.z_out, buf, ok)

/-- Tape-1 factored replay `P^{(1)}_i(Y, A1_i)` returning `(final_block, predicate_flag)`. -/
def replayTape1 (M : MultiTapeEpochSpec) (z0 : M.Ctrl) (i : Fin M.numB1)
    (initB1 : M.Blk1) (Y : List (VisitEntry M)) : M.Blk1 × Bool :=
  let res := Y.foldl (stepTape1 M i) (z0, initB1, true)
  (res.2.1, res.2.2)

/-- One step of secondary-tape factored consistency `P^{(sec)}_{h, j}`,
    skipping post-terminal visits per Guard 1. -/
def stepSecTape (M : MultiTapeEpochSpec) (h : Fin M.numSec) (j : Fin M.numB2)
    (acc : M.Ctrl × M.Blk2 × Bool) (e : VisitEntry M) : M.Ctrl × M.Blk2 × Bool :=
  let z_prev := acc.1
  let buf := acc.2.1
  let ok := acc.2.2
  if M.isTerminal z_prev = false ∧ M.selSec h z_prev = j.val then
    let check := decide (e.b_in h = buf)
    (e.z_out, e.b_out h, ok && check)
  else
    (e.z_out, buf, ok)

/-- Secondary-tape factored consistency `P^{(sec)}_{h, j}(Y, Asec_{h, j})`
    returning `(final_block, predicate_flag)`. -/
def replaySecTape (M : MultiTapeEpochSpec) (z0 : M.Ctrl) (h : Fin M.numSec)
    (j : Fin M.numB2) (initB2 : M.Blk2) (Y : List (VisitEntry M)) : M.Blk2 × Bool :=
  let res := Y.foldl (stepSecTape M h j) (z0, initB2, true)
  (res.2.1, res.2.2)

private theorem foldl_stepTape1_fst (M : MultiTapeEpochSpec) (i : Fin M.numB1)
    (z0 : M.Ctrl) (buf : M.Blk1) (ok : Bool) (Y : List (VisitEntry M)) :
    (Y.foldl (stepTape1 M i) (z0, buf, ok)).1 = lastCtrl z0 Y := by
  induction Y generalizing z0 buf ok with
  | nil => rfl
  | cons e es ih =>
    simp only [List.foldl, lastCtrl]
    have hstep : (stepTape1 M i (z0, buf, ok) e).1 = e.z_out := by
      simp only [stepTape1]
      split
      · split <;> rfl
      · rfl
    let next := stepTape1 M i (z0, buf, ok) e
    have hnext : next = (e.z_out, next.2.1, next.2.2) := Prod.ext hstep (Prod.ext rfl rfl)
    change (es.foldl (stepTape1 M i) next).1 = lastCtrl e.z_out es
    rw [hnext]
    exact ih e.z_out next.2.1 next.2.2

private theorem foldl_stepSecTape_fst (M : MultiTapeEpochSpec) (h : Fin M.numSec) (j : Fin M.numB2)
    (z0 : M.Ctrl) (buf : M.Blk2) (ok : Bool) (Y : List (VisitEntry M)) :
    (Y.foldl (stepSecTape M h j) (z0, buf, ok)).1 = lastCtrl z0 Y := by
  induction Y generalizing z0 buf ok with
  | nil => rfl
  | cons e es ih =>
    simp only [List.foldl, lastCtrl]
    have hstep : (stepSecTape M h j (z0, buf, ok) e).1 = e.z_out := by
      simp only [stepSecTape]
      split <;> rfl
    let next := stepSecTape M h j (z0, buf, ok) e
    have hnext : next = (e.z_out, next.2.1, next.2.2) := Prod.ext hstep (Prod.ext rfl rfl)
    change (es.foldl (stepSecTape M h j) next).1 = lastCtrl e.z_out es
    rw [hnext]
    exact ih e.z_out next.2.1 next.2.2

private theorem stepTape1_ok_implies (M : MultiTapeEpochSpec) (i : Fin M.numB1)
    (acc : M.Ctrl × M.Blk1 × Bool) (e : VisitEntry M)
    (hok : (stepTape1 M i acc e).2.2 = true) : acc.2.2 = true := by
  simp only [stepTape1] at hok
  split at hok
  · split at hok
    · simp only [Bool.and_eq_true] at hok; exact hok.1
    · simp only [Bool.and_eq_true] at hok; exact hok.1
  · exact hok

private theorem stepSecTape_ok_implies (M : MultiTapeEpochSpec) (h : Fin M.numSec) (j : Fin M.numB2)
    (acc : M.Ctrl × M.Blk2 × Bool) (e : VisitEntry M)
    (hok : (stepSecTape M h j acc e).2.2 = true) : acc.2.2 = true := by
  simp only [stepSecTape] at hok
  split at hok
  · simp only [Bool.and_eq_true] at hok; exact hok.1
  · exact hok

private theorem refStep_preserves_inRange (M : MultiTapeEpochSpec) (st : RefState M)
    (hpres : ∀ z b1 bsec, inRangeCtrl M z = true -> M.isTerminal z = false ->
      inRangeCtrl M (M.localVisit z b1 bsec).1 = true)
    (hin : inRangeCtrl M st.z = true) :
    inRangeCtrl M (refStep M st).1.z = true ∧ (refStep M st).2.z_out = (refStep M st).1.z := by
  unfold refStep
  split
  · exact ⟨hin, rfl⟩
  · rename_i hnt
    have hnt_false : M.isTerminal st.z = false := Bool.eq_false_iff.mpr hnt
    have h1 : M.sel1 st.z < M.numB1 := inRangeCtrl_sel1 hin
    have h2 : allFin (fun h : Fin M.numSec => decide (M.selSec h st.z < M.numB2)) = true :=
      (allFin_eq_true_iff _).mpr (fun t => decide_eq_true (inRangeCtrl_selSec hin t))
    simp only [h1, h2, ↓reduceDIte]
    exact ⟨hpres st.z _ _ hin hnt_false, trivial⟩

private theorem refRun_invariants (M : MultiTapeEpochSpec) (st0 : RefState M)
    (hpres : ∀ z b1 bsec, inRangeCtrl M z = true -> M.isTerminal z = false ->
      inRangeCtrl M (M.localVisit z b1 bsec).1 = true)
    (hin0 : inRangeCtrl M st0.z = true) :
    ∀ m : Nat,
      let st_m := (refRun M m st0).1
      let Y_m := (refRun M m st0).2
      inRangeCtrl M st_m.z = true ∧
      lastCtrl st0.z Y_m = st_m.z ∧
      guardValidY M st0.z Y_m = true ∧
      (∀ i : Fin M.numB1, replayTape1 M st0.z i (st0.A1 i) Y_m = (st_m.A1 i, true)) ∧
      (∀ (h : Fin M.numSec) (j : Fin M.numB2),
        replaySecTape M st0.z h j (st0.Asec h j) Y_m = (st_m.Asec h j, true)) := by
  intro m
  induction m with
  | zero =>
    refine ⟨hin0, rfl, ?_, ?_, ?_⟩
    · simp [guardValidY, refRun, hin0]
    · intro i; simp [replayTape1, refRun]
    · intro h j; simp [replaySecTape, refRun]
  | succ m ih =>
    rcases ih with ⟨hin_m, hlast_m, hguard_m, htap1_m, hsec_m⟩
    let st_m := (refRun M m st0).1
    let Y_m := (refRun M m st0).2
    let stepRes := refStep M st_m
    have hstep_pres := refStep_preserves_inRange M st_m hpres hin_m
    have hlast_next : lastCtrl st0.z (Y_m ++ [stepRes.2]) = stepRes.1.z := by
      rw [lastCtrl_append_singleton, hstep_pres.2]
    have hguard_next : guardValidY M st0.z (Y_m ++ [stepRes.2]) = true := by
      rw [guardValidY_append_singleton, hguard_m, hstep_pres.2, hstep_pres.1]
      rfl
    have htap1_next : ∀ i : Fin M.numB1,
        replayTape1 M st0.z i (st0.A1 i) (Y_m ++ [stepRes.2]) = (stepRes.1.A1 i, true) := by
      intro i
      unfold replayTape1
      rw [List.foldl_append]
      have hfold_fst := foldl_stepTape1_fst M i st0.z (st0.A1 i) true Y_m
      have hfold_snd : (Y_m.foldl (stepTape1 M i) (st0.z, st0.A1 i, true)).2.1 = st_m.A1 i ∧
          (Y_m.foldl (stepTape1 M i) (st0.z, st0.A1 i, true)).2.2 = true := by
        have h := htap1_m i
        unfold replayTape1 at h
        exact ⟨congrArg Prod.fst h, congrArg Prod.snd h⟩
      have hfold_eq : Y_m.foldl (stepTape1 M i) (st0.z, st0.A1 i, true) =
          (st_m.z, st_m.A1 i, true) := by
        cases hacc : Y_m.foldl (stepTape1 M i) (st0.z, st0.A1 i, true) with
        | mk zacc rest =>
          cases rest with
          | mk bacc okacc =>
            rw [hacc] at hfold_fst hfold_snd
            simp only at hfold_fst hfold_snd
            rw [hfold_fst, hlast_m, hfold_snd.1, hfold_snd.2]
      rw [hfold_eq]
      simp only [List.foldl, stepRes]
      unfold refStep
      by_cases hterm : M.isTerminal st_m.z = true
      · simp only [hterm, ↓reduceIte, stepTape1]
        by_cases hsel : M.sel1 st_m.z = i.val
        · simp only [hsel, ↓reduceIte, decide_true, Bool.true_and, allFin_true]
        · simp only [hsel, ↓reduceIte]
      · have h1 : M.sel1 st_m.z < M.numB1 := inRangeCtrl_sel1 hin_m
        have h2 : allFin (fun h : Fin M.numSec => decide (M.selSec h st_m.z < M.numB2)) = true :=
          (allFin_eq_true_iff _).mpr (fun t => decide_eq_true (inRangeCtrl_selSec hin_m t))
        simp only [hterm, Bool.false_eq_true, ↓reduceIte, h1, h2, ↓reduceDIte, stepTape1]
        by_cases hsel : M.sel1 st_m.z = i.val
        · simp only [hsel, ↓reduceIte]
          simp only [Fin.eta, updateFin_same, decide_true, Bool.true_and, allFin_true]
        · simp only [hsel, ↓reduceIte]
          have hne : i ≠ ⟨M.sel1 st_m.z, h1⟩ := by
            intro heq
            exact hsel (congrArg Fin.val heq).symm
          rw [updateFin_other _ _ _ _ hne]
    have hsec_next : ∀ (h : Fin M.numSec) (j : Fin M.numB2),
        replaySecTape M st0.z h j (st0.Asec h j) (Y_m ++ [stepRes.2]) =
          (stepRes.1.Asec h j, true) := by
      intro h j
      unfold replaySecTape
      rw [List.foldl_append]
      have hfold_fst := foldl_stepSecTape_fst M h j st0.z (st0.Asec h j) true Y_m
      have hfold_snd : (Y_m.foldl (stepSecTape M h j) (st0.z, st0.Asec h j, true)).2.1 =
            st_m.Asec h j ∧
          (Y_m.foldl (stepSecTape M h j) (st0.z, st0.Asec h j, true)).2.2 = true := by
        have h' := hsec_m h j
        unfold replaySecTape at h'
        exact ⟨congrArg Prod.fst h', congrArg Prod.snd h'⟩
      have hfold_eq : Y_m.foldl (stepSecTape M h j) (st0.z, st0.Asec h j, true) =
          (st_m.z, st_m.Asec h j, true) := by
        cases hacc : Y_m.foldl (stepSecTape M h j) (st0.z, st0.Asec h j, true) with
        | mk zacc rest =>
          cases rest with
          | mk bacc okacc =>
            rw [hacc] at hfold_fst hfold_snd
            simp only at hfold_fst hfold_snd
            rw [hfold_fst, hlast_m, hfold_snd.1, hfold_snd.2]
      rw [hfold_eq]
      simp only [List.foldl, stepRes]
      unfold refStep
      by_cases hterm : M.isTerminal st_m.z = true
      · simp only [hterm, ↓reduceIte, stepSecTape, Bool.true_eq_false, false_and]
      · have h1 : M.sel1 st_m.z < M.numB1 := inRangeCtrl_sel1 hin_m
        have h2 : allFin (fun t : Fin M.numSec => decide (M.selSec t st_m.z < M.numB2)) = true :=
          (allFin_eq_true_iff _).mpr (fun t => decide_eq_true (inRangeCtrl_selSec hin_m t))
        simp only [hterm, Bool.false_eq_true, ↓reduceIte, h1, h2, ↓reduceDIte, stepSecTape]
        by_cases hsel : M.selSec h st_m.z = j.val
        · split
          · have hj_eq : (⟨M.selSec h st_m.z,
                of_decide_eq_true ((allFin_eq_true_iff _).mp h2 h)⟩ : Fin M.numB2) = j :=
              Fin.ext hsel
            rw [hj_eq, updateFin_same]
            simp only [decide_true, Bool.true_and]
          · rename_i hnc
            exact absurd ⟨trivial, hsel⟩ hnc
        · split
          · rename_i hc
            exact absurd hc.2 hsel
          · have hne : j ≠ ⟨M.selSec h st_m.z,
                of_decide_eq_true ((allFin_eq_true_iff _).mp h2 h)⟩ := by
              intro heq
              exact hsel (congrArg Fin.val heq).symm
            rw [updateFin_other _ _ _ _ hne]
    exact ⟨hstep_pres.1, hlast_next, hguard_next, htap1_next, hsec_next⟩

/-- Helper: splitting a nonempty list into `prefix ++ [last]`. -/
private theorem list_eq_append_singleton {α : Type} {m : Nat} (L : List α) (hlen : L.length = m + 1) :
    ∃ (pref : List α) (e : α), pref.length = m ∧ L = pref ++ [e] := by
  induction L generalizing m with
  | nil => simp at hlen
  | cons x xs ih =>
    cases xs with
    | nil =>
      simp only [List.length] at hlen
      have hm0 : m = 0 := by omega
      subst hm0
      exact ⟨[], x, rfl, rfl⟩
    | cons y ys =>
      simp only [List.length] at hlen
      cases m with
      | zero => omega
      | succ m' =>
        have hlen' : (y :: ys).length = m' + 1 := by simp at hlen ⊢; omega
        obtain ⟨pref', e, hplen', heq'⟩ := ih hlen'
        refine ⟨x :: pref', e, ?_, ?_⟩
        · simp [hplen']
        · simp [heq']

/-- **MAIN THEOREM (Completeness & Exact Uniqueness of Multi-Tape Factored Replay):**
    Under `inRangeCtrl st0.z = true` and range-preserving `localVisit`, a proposed
    transcript `Y` of length `m` satisfies the Guard-2 range check `guardValidY`,
    all Tape-1 factored predicates `P^{(1)}_i`, AND all secondary-tape factored
    predicates `P^{(sec)}_{h, j}` if and only if `Y = Y_true` (`(refRun M m st0).2`). -/
theorem factored_replay_iff_true_trace (M : MultiTapeEpochSpec) (st0 : RefState M)
    (hpres : ∀ z b1 bsec, inRangeCtrl M z = true -> M.isTerminal z = false ->
      inRangeCtrl M (M.localVisit z b1 bsec).1 = true)
    (hin0 : inRangeCtrl M st0.z = true) :
    ∀ (m : Nat) (Y : List (VisitEntry M)), Y.length = m ->
      ((guardValidY M st0.z Y = true ∧
        (∀ i : Fin M.numB1, (replayTape1 M st0.z i (st0.A1 i) Y).2 = true) ∧
        (∀ (h : Fin M.numSec) (j : Fin M.numB2),
          (replaySecTape M st0.z h j (st0.Asec h j) Y).2 = true)) ↔
       Y = (refRun M m st0).2) := by
  intro m
  induction m with
  | zero =>
    intro Y hlen
    cases Y with
    | nil =>
      constructor
      · intro _; rfl
      · intro _
        refine ⟨?_, ?_, ?_⟩
        · simp [guardValidY, hin0]
        · intro i; simp [replayTape1]
        · intro h j; simp [replaySecTape]
    | cons _ _ => simp at hlen
  | succ m ih =>
    intro Y hlen
    constructor
    · rintro ⟨hguard, htap1, hsec⟩
      obtain ⟨pref, e, hplen, rfl⟩ := list_eq_append_singleton Y hlen
      rw [guardValidY_append_singleton, Bool.and_eq_true] at hguard
      have htap1_pref : ∀ i : Fin M.numB1, (replayTape1 M st0.z i (st0.A1 i) pref).2 = true := by
        intro i
        have hi := htap1 i
        unfold replayTape1 at hi ⊢
        rw [List.foldl_append] at hi
        simp only [List.foldl] at hi
        exact stepTape1_ok_implies M i _ e hi
      have hsec_pref : ∀ (h : Fin M.numSec) (j : Fin M.numB2),
          (replaySecTape M st0.z h j (st0.Asec h j) pref).2 = true := by
        intro h j
        have hj := hsec h j
        unfold replaySecTape at hj ⊢
        rw [List.foldl_append] at hj
        simp only [List.foldl] at hj
        exact stepSecTape_ok_implies M h j _ e hj
      have hpref_eq : pref = (refRun M m st0).2 :=
        (ih pref hplen).mp ⟨hguard.1, htap1_pref, hsec_pref⟩
      subst hpref_eq
      have hinv := refRun_invariants M st0 hpres hin0 m
      rcases hinv with ⟨hin_m, hlast_m, _, htap1_m, hsec_m⟩
      let st_m := (refRun M m st0).1
      let Y_m := (refRun M m st0).2
      have he_eq : e = (refStep M st_m).2 := by
        have h1 : M.sel1 st_m.z < M.numB1 := inRangeCtrl_sel1 hin_m
        let i0 : Fin M.numB1 := ⟨M.sel1 st_m.z, h1⟩
        have htap_i0 := htap1 i0
        unfold replayTape1 at htap_i0
        rw [List.foldl_append] at htap_i0
        have hfold_fst := foldl_stepTape1_fst M i0 st0.z (st0.A1 i0) true Y_m
        have hfold_snd : (Y_m.foldl (stepTape1 M i0) (st0.z, st0.A1 i0, true)).2.1 = st_m.A1 i0 ∧
            (Y_m.foldl (stepTape1 M i0) (st0.z, st0.A1 i0, true)).2.2 = true := by
          have h' := htap1_m i0
          unfold replayTape1 at h'
          exact ⟨congrArg Prod.fst h', congrArg Prod.snd h'⟩
        have hfold_eq : Y_m.foldl (stepTape1 M i0) (st0.z, st0.A1 i0, true) =
            (st_m.z, st_m.A1 i0, true) := by
          cases hacc : Y_m.foldl (stepTape1 M i0) (st0.z, st0.A1 i0, true) with
          | mk zacc rest =>
            cases rest with
            | mk bacc okacc =>
              rw [hacc] at hfold_fst hfold_snd
              simp only at hfold_fst hfold_snd
              rw [hfold_fst, hlast_m, hfold_snd.1, hfold_snd.2]
        rw [hfold_eq] at htap_i0
        simp only [List.foldl, stepTape1, i0, ↓reduceIte] at htap_i0
        unfold refStep
        by_cases hterm : M.isTerminal st_m.z = true
        · simp only [hterm, ↓reduceIte] at htap_i0 ⊢
          simp only [Bool.true_and, Bool.and_eq_true, decide_eq_true_eq] at htap_i0
          have hall := (allFin_eq_true_iff _).mp htap_i0.2
          apply VisitEntry.ext
          · exact htap_i0.1
          · intro h
            have hh := hall h
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hh
            exact hh.1
          · intro h
            have hh := hall h
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hh
            exact hh.2
        · have hnt_false : M.isTerminal st_m.z = false := Bool.eq_false_iff.mpr hterm
          have h2 : allFin (fun t : Fin M.numSec => decide (M.selSec t st_m.z < M.numB2)) = true :=
            (allFin_eq_true_iff _).mpr (fun t => decide_eq_true (inRangeCtrl_selSec hin_m t))
          simp only [hterm, Bool.false_eq_true, ↓reduceIte] at htap_i0 ⊢
          simp only [h1, h2, ↓reduceDIte]
          -- First use `P^{(sec)}` to force `e.b_in h = st_m.Asec h (j0 h)` for every `h`
          have hbin_eq : ∀ h : Fin M.numSec,
              e.b_in h = st_m.Asec h ⟨M.selSec h st_m.z,
                of_decide_eq_true ((allFin_eq_true_iff _).mp h2 h)⟩ := by
            intro h
            let j0 : Fin M.numB2 :=
              ⟨M.selSec h st_m.z, of_decide_eq_true ((allFin_eq_true_iff _).mp h2 h)⟩
            have hsec_j0 := hsec h j0
            unfold replaySecTape at hsec_j0
            rw [List.foldl_append] at hsec_j0
            have hf_fst := foldl_stepSecTape_fst M h j0 st0.z (st0.Asec h j0) true Y_m
            have hf_snd : (Y_m.foldl (stepSecTape M h j0) (st0.z, st0.Asec h j0, true)).2.1 =
                  st_m.Asec h j0 ∧
                (Y_m.foldl (stepSecTape M h j0) (st0.z, st0.Asec h j0, true)).2.2 = true := by
              have h' := hsec_m h j0
              unfold replaySecTape at h'
              exact ⟨congrArg Prod.fst h', congrArg Prod.snd h'⟩
            have hf_eq : Y_m.foldl (stepSecTape M h j0) (st0.z, st0.Asec h j0, true) =
                (st_m.z, st_m.Asec h j0, true) := by
              cases hacc : Y_m.foldl (stepSecTape M h j0) (st0.z, st0.Asec h j0, true) with
              | mk zacc rest =>
                cases rest with
                | mk bacc okacc =>
                  rw [hacc] at hf_fst hf_snd
                  simp only at hf_fst hf_snd
                  rw [hf_fst, hlast_m, hf_snd.1, hf_snd.2]
            rw [hf_eq] at hsec_j0
            simp only [List.foldl, stepSecTape] at hsec_j0
            have hcond : M.isTerminal st_m.z = false ∧ M.selSec h st_m.z = j0.val :=
              ⟨hnt_false, rfl⟩
            split at hsec_j0
            · simp only [Bool.true_and, decide_eq_true_eq] at hsec_j0
              exact hsec_j0
            · rename_i hnc
              exact absurd hcond hnc
          have hbin_fun : e.b_in = (fun h => st_m.Asec h ⟨M.selSec h st_m.z,
              of_decide_eq_true ((allFin_eq_true_iff _).mp h2 h)⟩) := funext hbin_eq
          rw [hbin_fun] at htap_i0
          simp only [Bool.true_and, Bool.and_eq_true, decide_eq_true_eq] at htap_i0
          have hall := (allFin_eq_true_iff _).mp htap_i0.2
          apply VisitEntry.ext
          · exact htap_i0.1
          · exact hbin_eq
          · intro h
            exact of_decide_eq_true (hall h)
      simp [refRun, st_m, he_eq]
    · intro heq
      subst heq
      have hinv := refRun_invariants M st0 hpres hin0 (m + 1)
      refine ⟨hinv.2.2.1, ?_, ?_⟩
      · intro i; rw [hinv.2.2.2.1 i]
      · intro h j; rw [hinv.2.2.2.2 h j]

/-- Exact checkpoint buffer outputs on the unique true transcript `Y_true`. -/
theorem factored_replay_buffers_exact (M : MultiTapeEpochSpec) (st0 : RefState M)
    (hpres : ∀ z b1 bsec, inRangeCtrl M z = true -> M.isTerminal z = false ->
      inRangeCtrl M (M.localVisit z b1 bsec).1 = true)
    (hin0 : inRangeCtrl M st0.z = true) (m : Nat) :
    (∀ i : Fin M.numB1,
      (replayTape1 M st0.z i (st0.A1 i) (refRun M m st0).2).1 = (refRun M m st0).1.A1 i) ∧
    (∀ (h : Fin M.numSec) (j : Fin M.numB2),
      (replaySecTape M st0.z h j (st0.Asec h j) (refRun M m st0).2).1 =
        (refRun M m st0).1.Asec h j) := by
  have hinv := refRun_invariants M st0 hpres hin0 m
  exact ⟨fun i => congrArg Prod.fst (hinv.2.2.2.1 i),
         fun h j => congrArg Prod.fst (hinv.2.2.2.2 h j)⟩

/-- Characteristic-2 (XOR) sum over a list of candidate guesses. -/
def xorSum {α : Type} (f : α -> Bool) : List α -> Bool
  | [] => false
  | x :: xs => xor (f x) (xorSum f xs)

/-- Duplicate-free list predicate. -/
def nodupList {α : Type} : List α -> Prop
  | [] => True
  | x :: xs => x ∉ xs ∧ nodupList xs

private theorem xorSum_all_false {α : Type} (f : α -> Bool) (L : List α)
    (h : ∀ x, x ∈ L -> f x = false) : xorSum f L = false := by
  induction L with
  | nil => rfl
  | cons x xs ih =>
    simp only [xorSum]
    rw [h x (List.mem_cons_self ..), ih (fun y hy => h y (List.mem_cons_of_mem x hy))]
    rfl

/-- Characteristic-2 sum uniqueness: if `pred Y = true <-> Y = y_true` on a duplicate-free
    domain containing `y_true`, then `sum_Y (pred Y * val Y) = val y_true` over `GF(2)`
    with zero spurious mod-2 cancellations. -/
theorem char2_sum_unique_witness {α : Type} (L : List α) (y_true : α)
    (pred val : α -> Bool)
    (hnodup : nodupList L)
    (hmem : y_true ∈ L)
    (huniq : ∀ y, y ∈ L -> (pred y = true ↔ y = y_true)) :
    xorSum (fun y => pred y && val y) L = val y_true := by
  induction L with
  | nil => cases hmem
  | cons x xs ih =>
    rcases hnodup with ⟨hx_not_mem, hnodup_xs⟩
    simp only [xorSum]
    rcases List.mem_cons.mp hmem with rfl | hmem_xs
    · have hpx : pred y_true = true := (huniq y_true (List.mem_cons_self ..)).mpr rfl
      have htail : xorSum (fun y => pred y && val y) xs = false := by
        apply xorSum_all_false
        intro y hy
        have hne : y ≠ y_true := fun heq => hx_not_mem (heq ▸ hy)
        have hp_false : pred y = false := by
          cases hp : pred y with
          | false => rfl
          | true => exact absurd ((huniq y (List.mem_cons_of_mem y_true hy)).mp hp) hne
        rw [hp_false]; rfl
      rw [hpx, Bool.true_and, htail, Bool.xor_false]
    · have hne : x ≠ y_true := fun heq => hx_not_mem (heq ▸ hmem_xs)
      have hpx : pred x = false := by
        cases hp : pred x with
        | false => rfl
        | true => exact absurd ((huniq x (List.mem_cons_self ..)).mp hp) hne
      rw [hpx, Bool.false_and, Bool.false_xor]
      exact ih hnodup_xs hmem_xs (fun y hy => huniq y (List.mem_cons_of_mem x hy))

/-!
  Section 2: Theorem 2 Deterministic `k`-Party Visit Communication Transcript Uniqueness
-/

/-- Party `h`'s local verification check on a proposed communication transcript `pi`
    given adaptive deterministic speaker schedule `speaker` and local bit oracle `localBit`. -/
def partyCheckStep {k : Nat} {State : Fin k -> Type}
    (speaker : List Bool -> Fin k)
    (localBit : (h : Fin k) -> State h -> List Bool -> Bool)
    (h : Fin k) (st_h : State h) (acc : List Bool × Bool) (bit : Bool) : List Bool × Bool :=
  let pref := acc.1
  let ok := acc.2
  if speaker pref = h then
    (pref ++ [bit], ok && decide (bit = localBit h st_h pref))
  else
    (pref ++ [bit], ok)

def partyCheck {k : Nat} {State : Fin k -> Type}
    (speaker : List Bool -> Fin k)
    (localBit : (h : Fin k) -> State h -> List Bool -> Bool)
    (h : Fin k) (st_h : State h) (pi : List Bool) : Bool :=
  (pi.foldl (partyCheckStep speaker localBit h st_h) ([], true)).2

/-- True deterministic `k`-party transcript of length `c_comm`. -/
def trueTranscript {k : Nat} {State : Fin k -> Type}
    (speaker : List Bool -> Fin k)
    (localBit : (h : Fin k) -> State h -> List Bool -> Bool)
    (states : (h : Fin k) -> State h) : Nat -> List Bool
  | 0 => []
  | m + 1 =>
    let pref := trueTranscript speaker localBit states m
    let sp := speaker pref
    pref ++ [localBit sp (states sp) pref]

theorem trueTranscript_length {k : Nat} {State : Fin k -> Type}
    (speaker : List Bool -> Fin k)
    (localBit : (h : Fin k) -> State h -> List Bool -> Bool)
    (states : (h : Fin k) -> State h) (m : Nat) :
    (trueTranscript speaker localBit states m).length = m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp [trueTranscript, ih]

private theorem foldl_partyCheckStep_fst {k : Nat} {State : Fin k -> Type}
    (speaker : List Bool -> Fin k)
    (localBit : (h : Fin k) -> State h -> List Bool -> Bool)
    (h : Fin k) (st_h : State h) (pref0 pi : List Bool) (ok0 : Bool) :
    (pi.foldl (partyCheckStep speaker localBit h st_h) (pref0, ok0)).1 = pref0 ++ pi := by
  induction pi generalizing pref0 ok0 with
  | nil => simp
  | cons b bs ih =>
    simp only [List.foldl]
    have hfst : (partyCheckStep speaker localBit h st_h (pref0, ok0) b).1 = pref0 ++ [b] := by
      simp only [partyCheckStep]
      split <;> rfl
    let next := partyCheckStep speaker localBit h st_h (pref0, ok0) b
    have hnext : next = (pref0 ++ [b], next.2) := Prod.ext hfst rfl
    change (bs.foldl (partyCheckStep speaker localBit h st_h) next).1 = pref0 ++ b :: bs
    rw [hnext, ih (pref0 ++ [b]) next.2]
    simp [List.append_assoc]

private theorem partyCheck_append_singleton {k : Nat} {State : Fin k -> Type}
    (speaker : List Bool -> Fin k)
    (localBit : (h : Fin k) -> State h -> List Bool -> Bool)
    (h : Fin k) (st_h : State h) (pref : List Bool) (b : Bool) :
    partyCheck speaker localBit h st_h (pref ++ [b]) =
      (partyCheck speaker localBit h st_h pref &&
        if speaker pref = h then decide (b = localBit h st_h pref) else true) := by
  unfold partyCheck
  rw [List.foldl_append]
  have hfst := foldl_partyCheckStep_fst speaker localBit h st_h [] pref true
  simp only [List.nil_append] at hfst
  let acc := pref.foldl (partyCheckStep speaker localBit h st_h) ([], true)
  have hacc : acc = (pref, acc.2) := Prod.ext hfst rfl
  change (([b]).foldl (partyCheckStep speaker localBit h st_h) acc).2 = _
  rw [hacc]
  simp only [List.foldl, partyCheckStep]
  split
  · rfl
  · simp [acc]

/-- **THEOREM 2 (Deterministic `k`-Party Communication Transcript Uniqueness):**
    For any adaptive deterministic `k`-party protocol of length `c_comm`,
    all `k` local party checks accept a proposed transcript `pi` of length `c_comm`
    if and only if `pi` equals the unique true transcript `trueTranscript`. -/
theorem k_party_transcript_unique {k : Nat} {State : Fin k -> Type}
    (speaker : List Bool -> Fin k)
    (localBit : (h : Fin k) -> State h -> List Bool -> Bool)
    (states : (h : Fin k) -> State h) :
    ∀ (c_comm : Nat) (pi : List Bool), pi.length = c_comm ->
      ((∀ h : Fin k, partyCheck speaker localBit h (states h) pi = true) ↔
       pi = trueTranscript speaker localBit states c_comm) := by
  intro c_comm
  induction c_comm with
  | zero =>
    intro pi hlen
    cases pi with
    | nil =>
      constructor
      · intro _; rfl
      · intro _ h; rfl
    | cons _ _ => simp at hlen
  | succ m ih =>
    intro pi hlen
    constructor
    · intro hall
      obtain ⟨pref, b, hplen, rfl⟩ := list_eq_append_singleton pi hlen
      have hpref_ok : ∀ h : Fin k, partyCheck speaker localBit h (states h) pref = true := by
        intro h
        have hh := hall h
        rw [partyCheck_append_singleton, Bool.and_eq_true] at hh
        exact hh.1
      have hpref_eq : pref = trueTranscript speaker localBit states m :=
        (ih pref hplen).mp hpref_ok
      subst hpref_eq
      let sp := speaker (trueTranscript speaker localBit states m)
      have hsp := hall sp
      rw [partyCheck_append_singleton, Bool.and_eq_true] at hsp
      have hbit := hsp.2
      simp only [sp, ↓reduceIte, decide_eq_true_eq] at hbit
      simp [trueTranscript, hbit]
    · intro heq
      subst heq
      intro h
      simp only [trueTranscript]
      rw [partyCheck_append_singleton, Bool.and_eq_true]
      refine ⟨(ih _ (trueTranscript_length speaker localBit states m)).mpr rfl h, ?_⟩
      split
      · rename_i hsp
        rw [hsp]
        simp
      · rfl

/-!
  Section 3: Non-Vacuous Negative Control (Dropping `P^{(sec)}` Breaks Uniqueness)
-/

/-- Concrete 2-tape specification (`numSec = 1`, `numB1 = 1`, `numB2 = 1`) where
    `localVisit` reads Tape 2's incoming block bit `bsec 0` and outputs `z_out = b1 ^^ bsec 0`,
    `bsec_out = !bsec 0`, terminating immediately. -/
def negSpec : MultiTapeEpochSpec where
  numSec := 1
  numB1 := 1
  numB2 := 1
  Ctrl := Bool × Bool -- (isTerminalFlag, stateBit)
  Blk1 := Bool
  Blk2 := Bool
  decCtrl := inferInstance
  decBlk1 := inferInstance
  decBlk2 := inferInstance
  zeroBlk2 := false
  isTerminal := fun z => z.1
  validCtrl := fun _ => true
  sel1 := fun _ => 0
  selSec := fun _ _ => 0
  localVisit := fun _ b1 bsec =>
    ((true, xor b1 (bsec ⟨0, Nat.zero_lt_one⟩)), b1, fun _ => !(bsec ⟨0, Nat.zero_lt_one⟩))

def negInitState : RefState negSpec where
  z := (false, false)
  A1 := fun _ => false
  Asec := fun _ _ => true -- True Tape 2 initial block bit is `true`

def negYTrue : List (VisitEntry negSpec) :=
  [⟨(true, true), fun _ => true, fun _ => false⟩]

def negYFake : List (VisitEntry negSpec) :=
  [⟨(true, false), fun _ => false, fun _ => true⟩]

/-- **NON-VACUOUS NEGATIVE CONTROL:**
    Dropping `P^{(sec)}` allows a concrete forged transcript `negYFake != negYTrue`
    to pass `guardValidY` and ALL `P^{(1)}` checks, causing mod-2 cancellation (`1 + 1 = 0`)
    in the characteristic-2 sum. Restoring `P^{(sec)}` uniquely rejects `negYFake` and
    recovers the exact output. -/
theorem dropping_Psec_allows_forged_transcript :
    negYFake ≠ negYTrue ∧
    guardValidY negSpec negInitState.z negYTrue = true ∧
    (∀ i : Fin negSpec.numB1, (replayTape1 negSpec negInitState.z i (negInitState.A1 i) negYTrue).2 = true) ∧
    (∀ h j, (replaySecTape negSpec negInitState.z h j (negInitState.Asec h j) negYTrue).2 = true) ∧
    guardValidY negSpec negInitState.z negYFake = true ∧
    (∀ i : Fin negSpec.numB1, (replayTape1 negSpec negInitState.z i (negInitState.A1 i) negYFake).2 = true) ∧
    (replaySecTape negSpec negInitState.z ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩
      (negInitState.Asec ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩) negYFake).2 = false ∧
    xorSum (fun Y =>
      guardValidY negSpec negInitState.z Y &&
      (replayTape1 negSpec negInitState.z ⟨0, Nat.zero_lt_one⟩ (negInitState.A1 ⟨0, Nat.zero_lt_one⟩) Y).2)
      [negYTrue, negYFake] = false ∧
    xorSum (fun Y =>
      guardValidY negSpec negInitState.z Y &&
      (replayTape1 negSpec negInitState.z ⟨0, Nat.zero_lt_one⟩ (negInitState.A1 ⟨0, Nat.zero_lt_one⟩) Y).2 &&
      (replaySecTape negSpec negInitState.z ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩
        (negInitState.Asec ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩) Y).2)
      [negYTrue, negYFake] = true := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro heq
    have h1 := congrArg (fun L => L.head?.map VisitEntry.z_out) heq
    simp [negYFake, negYTrue] at h1
    cases h1
  · decide
  · intro i
    have hi : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp i.isLt)
    rw [hi]; decide
  · intro h j
    have hh : h = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp h.isLt)
    have hj : j = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp j.isLt)
    rw [hh, hj]; decide
  · decide
  · intro i
    have hi : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (Nat.lt_one_iff.mp i.isLt)
    rw [hi]; decide
  · decide
  · decide
  · decide

/-!
  Section 4: Weighted-Path Stack Bound for the Multi-Tape Epoch DAG (`W(V) <= E * (rMax + g + 2)`)
-/

/-- Vertices of the multi-tape epoch dependency DAG (`Block e` represents any `A_{e, i}^{(1)}`
    or `A_{e, h, j}`; `Hist e r` represents `H_{e, r}`). -/
inductive EpochVertex where
  | block (e : Nat) : EpochVertex
  | hist (e : Nat) (r : Nat) : EpochVertex

/-- Directed weighted edges in the epoch DAG (with `rMax = L / q` rounds per epoch and
    round guess length `g`). Every `hist e (r + 1) -> block e` edge has weight `g + 1`
    and immediately transitions to `block e`, whose children lie strictly in epoch `e - 1`. -/
inductive EpochEdge (rMax g : Nat) : EpochVertex -> EpochVertex -> Nat -> Prop where
  | blockToPrevBlock (e : Nat) :
      EpochEdge rMax g (.block (e + 1)) (.block e) 1
  | blockToPrevHist (e : Nat) :
      EpochEdge rMax g (.block (e + 1)) (.hist e rMax) 1
  | histZeroToPrev (e : Nat) :
      EpochEdge rMax g (.hist (e + 1) 0) (.hist e rMax) 1
  | histStepToHist (e r : Nat) :
      EpochEdge rMax g (.hist e (r + 1)) (.hist e r) 1
  | histStepToBlock (e r : Nat) :
      EpochEdge rMax g (.hist e (r + 1)) (.block e) (g + 1)

/-- Base vertices (epoch-0 initial blocks and initial history `H_{0, 0}`). -/
def isBaseVertex : EpochVertex -> Prop
  | .block 0 => True
  | .hist 0 0 => True
  | _ => False

/-- Dependency path from vertex `v` to a base vertex, accumulating exact edge weights. -/
inductive EpochPath (rMax g : Nat) : EpochVertex -> Nat -> Prop where
  | base (v : EpochVertex) (hb : isBaseVertex v) : EpochPath rMax g v 0
  | step {u v : EpochVertex} {w rest : Nat}
      (hedge : EpochEdge rMax g u v w)
      (htail : EpochPath rMax g v rest) :
      EpochPath rMax g u (w + rest)

/-- Exact potential upper bound on weighted paths from each epoch DAG vertex. -/
def vertexPotential (rMax g : Nat) : EpochVertex -> Nat
  | .block e => e * (rMax + g + 2)
  | .hist e r => e * (rMax + g + 2) + r + g + 1

/-- Every dependency path from ANY vertex `u` has total weight bounded by
    `vertexPotential rMax g u`. -/
theorem epoch_dag_path_weight_le (rMax g : Nat) :
    ∀ {u : EpochVertex} {W : Nat}, EpochPath rMax g u W ->
      W ≤ vertexPotential rMax g u := by
  intro u W hpath
  induction hpath with
  | base v _ => exact Nat.zero_le _
  | step hedge htail ih =>
    cases hedge with
    | blockToPrevBlock e =>
      simp only [vertexPotential] at ih ⊢
      have hmul : (e + 1) * (rMax + g + 2) = e * (rMax + g + 2) + (rMax + g + 2) :=
        Nat.succ_mul e (rMax + g + 2)
      omega
    | blockToPrevHist e =>
      simp only [vertexPotential] at ih ⊢
      have hmul : (e + 1) * (rMax + g + 2) = e * (rMax + g + 2) + (rMax + g + 2) :=
        Nat.succ_mul e (rMax + g + 2)
      omega
    | histZeroToPrev e =>
      simp only [vertexPotential] at ih ⊢
      have hmul : (e + 1) * (rMax + g + 2) = e * (rMax + g + 2) + (rMax + g + 2) :=
        Nat.succ_mul e (rMax + g + 2)
      omega
    | histStepToHist e r =>
      simp only [vertexPotential] at ih ⊢
      omega
    | histStepToBlock e r =>
      simp only [vertexPotential] at ih ⊢
      omega

/-- **COROLLARY (Epoch DAG Weighted-Path Stack Bound `W(V) <= E * (L/q + g + 2)`):**
    For `E >= 1` epochs (indexed `0 .. E - 1`) with `rMax = L / q` rounds per epoch,
    every dependency path from the final epoch history `H_{E - 1, rMax}` has total
    suspended stack weight `<= E * (rMax + g + 2)`. -/
theorem epoch_dag_weighted_path_bound (E rMax g W : Nat) (hE : 0 < E)
    (hpath : EpochPath rMax g (.hist (E - 1) rMax) W) :
    W ≤ E * (rMax + g + 2) := by
  have hle := epoch_dag_path_weight_le rMax g hpath
  simp only [vertexPotential] at hle
  cases E with
  | zero => exact absurd hE (Nat.lt_irrefl 0)
  | succ e =>
    simp only [Nat.add_sub_cancel] at hle
    have hmul : (e + 1) * (rMax + g + 2) = e * (rMax + g + 2) + (rMax + g + 2) :=
      Nat.succ_mul e (rMax + g + 2)
    omega

end MultitapeReplay
