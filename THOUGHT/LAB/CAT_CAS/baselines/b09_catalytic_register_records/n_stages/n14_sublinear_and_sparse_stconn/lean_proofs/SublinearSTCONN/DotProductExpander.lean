import SublinearSTCONN.ModArith
import SublinearSTCONN.SublinearRecurrence

/-!
  SublinearSTCONN.DotProductExpander
  Zero-Mathlib Lean 4.35.0 formal certification of Attack 2 (Breaking CDKMR CCC 2026):
  1. Exact Hyperplane & 2-Hyperplane Counting over F_q^d (pure induction on d, zero Mathlib):
     - Every nonzero y in F_q^d \ {0} has EXACTLY q^{d-1} solutions x to <x, y> = 1 (mod q).
     - Every distinct nonzero pair y != y' has AT MOST q^{d-2} solutions x to <x, y> = 1 and <x, y'> = 1.
  2. Sharp 4-Line Natural-Number Cauchy-Schwarz Dot-Product Hitting Theorem:
     For ANY subset P of V = F_q^d \ {0} (|P| >= 1, |V| = q^d - 1):
       |B_bad(P)| * (q + |P| - 1) + |P| <= (q - 1) * |V|
     and the sharp hitting-density corollary:
       |B_bad(P)| * |P| < q * |V|   (i.e. Pr[N(x) cap P = empty] < q / |P| with ONLY 1 * log n seed bits!).
  3. Parity-LONG Catalytic Restoration & Walk-Weight Soundness/Completeness Theorem:
     - T_long alternating calls to SHORT on 2 parity blocks (R_0, R_1) restore (R_0, R_1) bit-exact
       from ANY dirty state,
     - Zero false positives (delta_T[t] = 0 whenever t is unreachable from s),
     - Completeness lower bound delta_T[t] >= (W^T)[s, t] >= 1 whenever s reaches t in <= T steps.
-/

namespace SublinearSTCONN

/-! ### Finite Field F_q Reciprocal Interface (Zero-Mathlib) -/

/-- Prime-field reciprocal witness on Fin q (2 <= q). -/
structure FieldMod (q : Nat) where
  hq2 : 2 <= q
  inv : Fin q -> Fin q
  mul_inv : ∀ a : Fin q, a.val ≠ 0 -> (a.val * (inv a).val) % q = 1

theorem FieldMod.hq_pos {q : Nat} (F : FieldMod q) : 0 < q := by
  have := F.hq2; omega

/-- Scalar product in Fin q^d encoded as an integer in Fin (q^d). -/
def vecDot {q : Nat} (hq : 0 < q) : (d : Nat) -> (Fin d -> Zm q) -> (Fin d -> Zm q) -> Zm q
  | 0, _, _ => zzero hq
  | d + 1, x, y =>
      zadd (vecDot hq d (fun i => x i.castSucc) (fun i => y i.castSucc))
           (zmul (x ⟨d, Nat.lt_succ_self d⟩) (y ⟨d, Nat.lt_succ_self d⟩))

/-- Count solutions x : Fin d -> Zm q satisfying a predicate P over F_q^d via recursive summation. -/
def countVec {q : Nat} : (d : Nat) -> ((Fin d -> Zm q) -> Bool) -> Nat
  | 0, P => if P Fin.elim0 then 1 else 0
  | d + 1, P =>
      natSum q (fun xLast =>
        countVec d (fun xPre =>
          P (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast)))

theorem countVec_congr {q d : Nat} {P Q : (Fin d -> Zm q) -> Bool}
    (h : ∀ x, P x = Q x) : countVec d P = countVec d Q := by
  induction d with
  | zero =>
    simp only [countVec]
    rw [h Fin.elim0]
  | succ d ih =>
    simp only [countVec]
    apply natSum_congr
    intro xLast
    exact ih (fun xPre => h _)

theorem countVec_le {q d : Nat} {P Q : (Fin d -> Zm q) -> Bool}
    (h : ∀ x, P x = true -> Q x = true) : countVec d P <= countVec d Q := by
  induction d with
  | zero =>
    simp only [countVec]
    cases hp : P Fin.elim0
    · simp
    · rw [h Fin.elim0 hp]; simp
  | succ d ih =>
    simp only [countVec]
    apply natSum_le_natSum
    intro xLast
    exact ih (fun xPre hp => h _ hp)

theorem countVec_false {q d : Nat} : countVec (q := q) d (fun _ => false) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [countVec]
    rw [natSum_congr (g := fun _ => 0) (fun _ => ih)]
    exact natSum_zero

theorem countVec_true {q d : Nat} : countVec (q := q) d (fun _ => true) = q ^ d := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [countVec]
    rw [natSum_congr (g := fun _ => q ^ d) (fun _ => ih), natSum_const, Nat.pow_succ, Nat.mul_comm]

theorem countVec_const_pred {q d : Nat} (b : Bool) :
    countVec (q := q) d (fun _ => b) = if b then q ^ d else 0 := by
  cases b
  · exact countVec_false
  · exact countVec_true

/-- Predicate: vector y : Fin d -> Zm q has at least one nonzero entry. -/
def isNonzeroVec {q d : Nat} (y : Fin d -> Zm q) : Prop :=
  ∃ i : Fin d, (y i).val ≠ 0

private theorem zmul_inv_cancel {q : Nat} (F : FieldMod q) (a r : Zm q) (ha : a.val ≠ 0) :
    zmul (zmul (F.inv a) r) a = r := by
  apply Fin.ext
  show (((F.inv a).val * r.val) % q * a.val) % q = r.val
  have h1 : (((F.inv a).val * r.val) % q * a.val) % q = ((a.val * (F.inv a).val) * r.val) % q := by
    rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
    have hmul : (F.inv a).val * r.val * a.val = a.val * (F.inv a).val * r.val := by ac_rfl
    rw [hmul]
  rw [h1, Nat.mul_mod (a.val * (F.inv a).val), F.mul_inv a ha, Nat.one_mul,
      Nat.mod_eq_of_lt r.isLt, Nat.mod_eq_of_lt r.isLt]

private theorem zmul_cancel_left {q : Nat} (F : FieldMod q) (a x1 x2 : Zm q)
    (ha : a.val ≠ 0) (heq : zmul x1 a = zmul x2 a) : x1 = x2 := by
  have h1 := congrArg (fun z => zmul (F.inv a) z) heq
  have hmul : ∀ x : Zm q, zmul (F.inv a) (zmul x a) = x := by
    intro x
    apply Fin.ext
    show ((F.inv a).val * ((x.val * a.val) % q)) % q = x.val
    rw [Nat.mul_mod (F.inv a).val, Nat.mod_mod, ← Nat.mul_mod]
    have hc : (F.inv a).val * (x.val * a.val) = (a.val * (F.inv a).val) * x.val := by ac_rfl
    rw [hc, Nat.mul_mod (a.val * (F.inv a).val), F.mul_inv a ha, Nat.one_mul,
        Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt x.isLt]
  rw [hmul x1, hmul x2] at h1
  exact h1

/-- Helper: extending a prefix xPre with xLast satisfies vecDot(ext, y) = vecDot(xPre, yPre) + xLast * yLast. -/
private theorem vecDot_ext {q d : Nat} (hq : 0 < q)
    (xPre : Fin d -> Zm q) (xLast : Zm q) (y : Fin (d + 1) -> Zm q) :
    vecDot hq (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y =
    zadd (vecDot hq d xPre (fun i => y i.castSucc)) (zmul xLast (y ⟨d, Nat.lt_succ_self d⟩)) := by
  simp only [vecDot]
  have h1 : (fun i : Fin d => if h : i.castSucc.val < d then xPre ⟨i.castSucc.val, h⟩ else xLast) = xPre := by
    funext i
    simp only [Fin.val_castSucc, dif_pos i.isLt]
  have h2 : ¬ (d < d) := Nat.lt_irrefl d
  rw [h1, dif_neg h2]

/--
  Exact Single-Hyperplane Count over F_q^d:
  For ANY prime field F_q, ANY d >= 1, ANY nonzero y : Fin d -> Zm q, and ANY target r : Zm q:
    |{ x in F_q^d : <x, y> = r (mod q) }| = q^(d - 1)!
-/
theorem count_hyperplane_eq {q : Nat} (F : FieldMod q) :
    ∀ (d : Nat) (y : Fin d -> Zm q) (r : Zm q),
      isNonzeroVec y ->
      countVec d (fun x => decide (vecDot F.hq_pos d x y = r)) = q ^ (d - 1) := by
  intro d
  induction d with
  | zero =>
    intro y _ ⟨i, _⟩
    exact Fin.elim0 i
  | succ d ih =>
    intro y r hy_nz
    simp only [Nat.add_sub_cancel]
    let yLast := y ⟨d, Nat.lt_succ_self d⟩
    let yPre : Fin d -> Zm q := fun i => y i.castSucc
    by_cases hlast : yLast.val = 0
    · -- yLast = 0, so xLast is completely free (q choices), and yPre must be nonzero!
      have hyPre_nz : isNonzeroVec yPre := by
        rcases hy_nz with ⟨i, hi⟩
        by_cases hlt : i.val < d
        · exact ⟨⟨i.val, hlt⟩, hi⟩
        · have hi_lt : i.val < d + 1 := i.isLt
          have heq : i = ⟨d, Nat.lt_succ_self d⟩ := Fin.ext (by show i.val = d; omega)
          subst heq
          exact False.elim (hi hlast)
      have hd_pos : 1 <= d := by
        rcases hyPre_nz with ⟨i, _⟩; exact Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt
      simp only [countVec]
      have hterm : ∀ xLast : Zm q,
          countVec d (fun xPre => decide (vecDot F.hq_pos (d + 1)
            (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = r)) =
          q ^ (d - 1) := by
        intro xLast
        have hcongr : countVec d (fun xPre => decide (vecDot F.hq_pos (d + 1)
            (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = r)) =
            countVec d (fun xPre => decide (vecDot F.hq_pos d xPre yPre = r)) := by
          apply countVec_congr; intro xPre
          rw [vecDot_ext F.hq_pos]
          have hzm : zmul xLast yLast = zzero F.hq_pos := by
            apply Fin.ext; show (xLast.val * yLast.val) % q = 0; rw [hlast]; simp
          rw [hzm, zadd_zero F.hq_pos]
        rw [hcongr, ih yPre r hyPre_nz]
      rw [natSum_congr hterm, natSum_const]
      have hpow : q * q ^ (d - 1) = q ^ d := by
        have h1 : (d - 1) + 1 = d := by omega
        calc q * q ^ (d - 1) = q ^ (d - 1) * q := Nat.mul_comm _ _
          _ = q ^ ((d - 1) + 1) := (Nat.pow_succ q (d - 1)).symm
          _ = q ^ d := by rw [h1]
      exact hpow
    · -- yLast != 0: for EVERY xPre in F_q^d, there is a UNIQUE xLast solving <xPre, yPre> + xLast*yLast = r!
      -- Swap order via countVec over xPre (equivalently sum_{xLast} count_{xPre} = sum_{xPre} 1 = q^d)
      -- Prove helper: natSum q (fun xLast => countVec d (P xLast)) = countVec d (fun xPre => true) when unique!
      have hswap : ∀ (m : Nat) (P : Zm q -> (Fin m -> Zm q) -> Bool),
          (∀ xPre, natSum q (fun xLast => if P xLast xPre then 1 else 0) = 1) ->
          natSum q (fun xLast => countVec m (P xLast)) = q ^ m := by
        intro m
        induction m with
        | zero =>
          intro P huniq
          simp only [countVec, Nat.pow_zero]
          exact huniq Fin.elim0
        | succ m ihm =>
          intro P huniq
          simp only [countVec]
          rw [natSum_swap]
          have hinner : ∀ xM : Zm q,
              natSum q (fun xLast => countVec m (fun xPre =>
                P xLast (fun i => if h : i.val < m then xPre ⟨i.val, h⟩ else xM))) = q ^ m := by
            intro xM
            exact ihm (fun xLast xPre => P xLast (fun i => if h : i.val < m then xPre ⟨i.val, h⟩ else xM))
                      (fun xPre => huniq _)
          rw [natSum_congr hinner, natSum_const, Nat.pow_succ, Nat.mul_comm]
      simp only [countVec]
      apply hswap d (fun xLast xPre =>
        decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = r))
      intro xPre
      let target := zsub r (vecDot F.hq_pos d xPre yPre)
      let xSol := zmul (F.inv yLast) target
      have hiff : ∀ xLast : Zm q,
          (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = r) ↔
          xLast = xSol := by
        intro xLast
        rw [vecDot_ext F.hq_pos]
        constructor
        · intro heq
          have h1 : zmul xLast yLast = target := by
            dsimp only [target]
            rw [← heq, zadd_comm, zadd_sub_cancel]
          have h2 : zmul xSol yLast = target := zmul_inv_cancel F yLast target hlast
          exact zmul_cancel_left F yLast xLast xSol hlast (h1.trans h2.symm)
        · intro heq
          subst heq
          rw [zmul_inv_cancel F yLast target hlast]
          dsimp only [target]
          rw [zadd_comm, zsub_add_cancel]
      have hcongr : natSum q (fun xLast =>
          if decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = r)
          then 1 else 0) =
          natSum q (fun xLast => if xLast = xSol then 1 else 0) := by
        apply natSum_congr; intro xLast
        by_cases hx : xLast = xSol
        · have hx' := (hiff xLast).mpr hx
          rw [decide_eq_true hx']
          simp only [hx, ite_true]
        · have hx' : ¬ (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = r) :=
            fun h => hx ((hiff xLast).mp h)
          have hdec : decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = r) = false :=
            decide_eq_false hx'
          simp only [hdec, Bool.false_eq_true, hx, ite_false]
      rw [hcongr, natSum_single xSol 1]

/--
  Exact Two-Hyperplane Upper Bound over F_q^d:
  For ANY prime field F_q, ANY d >= 2, and ANY distinct nonzero y != y' in F_q^d \ {0}:
    |{ x in F_q^d : <x, y> = 1 (mod q) AND <x, y'> = 1 (mod q) }| <= q^(d - 2)!
-/
theorem count_two_hyperplanes_le {q : Nat} (F : FieldMod q) :
    ∀ (d : Nat) (y y' : Fin d -> Zm q),
      2 <= d -> isNonzeroVec y -> isNonzeroVec y' -> y ≠ y' ->
      countVec d (fun x =>
        decide (vecDot F.hq_pos d x y = zofNat F.hq_pos 1) &&
        decide (vecDot F.hq_pos d x y' = zofNat F.hq_pos 1)) <= q ^ (d - 2) := by
  intro d
  induction d with
  | zero => intro _ _ hd; omega
  | succ d ih =>
    intro y y' hd2 hy_nz hy'_nz hne
    -- Symmetric helper when the LAST coordinate of the first vector is nonzero:
    have hcase_nz : ∀ (u v : Fin (d + 1) -> Zm q),
        u ≠ v -> (u ⟨d, Nat.lt_succ_self d⟩).val ≠ 0 ->
        countVec (d + 1) (fun x =>
          decide (vecDot F.hq_pos (d + 1) x u = zofNat F.hq_pos 1) &&
          decide (vecDot F.hq_pos (d + 1) x v = zofNat F.hq_pos 1)) <= q ^ (d - 1) := by
      intro u v huv huLast
      let uLast := u ⟨d, Nat.lt_succ_self d⟩
      let vLast := v ⟨d, Nat.lt_succ_self d⟩
      let uPre : Fin d -> Zm q := fun i => u i.castSucc
      let vPre : Fin d -> Zm q := fun i => v i.castSucc
      let c := zmul (F.inv uLast) vLast
      let wPre : Fin d -> Zm q := fun i => zsub (vPre i) (zmul c (uPre i))
      let rTarget := zsub (zofNat F.hq_pos 1) c
      -- Helper: for any xPre and xLast, if <x, u> = 1 and <x, v> = 1, then
      -- xLast is uniquely determined by xPre AND <xPre, wPre> = rTarget!
      have hkey : ∀ (xPre : Fin d -> Zm q) (xLast : Zm q),
          vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) u = zofNat F.hq_pos 1 ->
          vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) v = zofNat F.hq_pos 1 ->
          xLast = zmul (F.inv uLast) (zsub (zofNat F.hq_pos 1) (vecDot F.hq_pos d xPre uPre)) ∧
          vecDot F.hq_pos d xPre wPre = rTarget := by
        intro xPre xLast hu1 hv1
        rw [vecDot_ext F.hq_pos] at hu1 hv1
        let du := vecDot F.hq_pos d xPre uPre
        let dv := vecDot F.hq_pos d xPre vPre
        have hxu : zmul xLast uLast = zsub (zofNat F.hq_pos 1) du := by
          rw [← hu1, zadd_comm, zadd_sub_cancel]
        have hxSol : xLast = zmul (F.inv uLast) (zsub (zofNat F.hq_pos 1) du) := by
          have h2 : zmul (zmul (F.inv uLast) (zsub (zofNat F.hq_pos 1) du)) uLast = zsub (zofNat F.hq_pos 1) du :=
            zmul_inv_cancel F uLast _ huLast
          exact zmul_cancel_left F uLast xLast _ huLast (hxu.trans h2.symm)
        -- Key identity: vecDot(xPre, wPre) = dv - c * du
        have hdot_w : ∀ (m : Nat) (xp up vp : Fin m -> Zm q),
            vecDot F.hq_pos m xp (fun i => zsub (vp i) (zmul c (up i))) =
            zsub (vecDot F.hq_pos m xp vp) (zmul c (vecDot F.hq_pos m xp up)) := by
          intro m
          induction m with
          | zero =>
            intro _ _ _
            simp only [vecDot]
            apply Fin.ext
            show 0 = (0 + (q - (c.val * 0) % q)) % q
            simp [Nat.mod_self]
          | succ m ihm =>
            intro xp up vp
            simp only [vecDot]
            rw [ihm]
            let A := vecDot F.hq_pos m (fun i => xp i.castSucc) (fun i => vp i.castSucc)
            let B := vecDot F.hq_pos m (fun i => xp i.castSucc) (fun i => up i.castSucc)
            let xi := xp ⟨m, Nat.lt_succ_self m⟩
            let ui := up ⟨m, Nat.lt_succ_self m⟩
            let vi := vp ⟨m, Nat.lt_succ_self m⟩
            -- Need: (A - c*B) + xi*(vi - c*ui) = (A + xi*vi) - c*(B + xi*ui)
            have hstep : zadd (zadd (zsub A (zmul c B)) (zmul xi (zsub vi (zmul c ui))))
                              (zmul c (zadd B (zmul xi ui))) =
                         zadd A (zmul xi vi) := by
              -- Pure Fin q modular arithmetic: check val mod q directly!
              apply Fin.ext
              have hqpos := F.hq_pos
              have hB_lt : (c.val * B.val) % q < q := Nat.mod_lt _ hqpos
              have hui_lt : (c.val * ui.val) % q < q := Nat.mod_lt _ hqpos
              have hLHS :
                  ((((A.val + (q - (c.val * B.val) % q)) % q +
                    (xi.val * ((vi.val + (q - (c.val * ui.val) % q)) % q)) % q) % q) +
                   (c.val * ((B.val + (xi.val * ui.val) % q) % q)) % q) % q =
                  ((A.val + (q - (c.val * B.val) % q)) +
                   xi.val * (vi.val + (q - (c.val * ui.val) % q)) +
                   c.val * (B.val + xi.val * ui.val)) % q := by
                simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.mul_mod_mod, Nat.mod_mul_mod]
              have hint :
                  (((A.val + (q - (c.val * B.val) % q)) +
                    xi.val * (vi.val + (q - (c.val * ui.val) % q)) +
                    c.val * (B.val + xi.val * ui.val)) : Nat) % q =
                  (A.val + (xi.val * vi.val) % q) % q := by
                have hdiv1 : q * ((c.val * B.val) / q) + (c.val * B.val) % q = c.val * B.val :=
                  Nat.div_add_mod (c.val * B.val) q
                have hdiv2 : q * ((c.val * ui.val) / q) + (c.val * ui.val) % q = c.val * ui.val :=
                  Nat.div_add_mod (c.val * ui.val) q
                have hsum :
                    (A.val + (q - (c.val * B.val) % q)) +
                    xi.val * (vi.val + (q - (c.val * ui.val) % q)) +
                    c.val * (B.val + xi.val * ui.val) =
                    (A.val + xi.val * vi.val) +
                    q * (1 + (c.val * B.val) / q + xi.val * (1 + (c.val * ui.val) / q)) := by
                  have e1 : c.val * (B.val + xi.val * ui.val) = c.val * B.val + xi.val * (c.val * ui.val) := by
                    rw [Nat.mul_add]
                    have : c.val * (xi.val * ui.val) = xi.val * (c.val * ui.val) := by ac_rfl
                    rw [this]
                  have e2 : xi.val * (q - (c.val * ui.val) % q) + xi.val * (c.val * ui.val) =
                            q * (xi.val * (1 + (c.val * ui.val) / q)) := by
                    have hinner : (q - (c.val * ui.val) % q) + c.val * ui.val = q * (1 + (c.val * ui.val) / q) := by
                      rw [Nat.mul_add, Nat.mul_one]; omega
                    calc xi.val * (q - (c.val * ui.val) % q) + xi.val * (c.val * ui.val)
                        = xi.val * ((q - (c.val * ui.val) % q) + c.val * ui.val) := (Nat.mul_add _ _ _).symm
                      _ = xi.val * (q * (1 + (c.val * ui.val) / q)) := by rw [hinner]
                      _ = q * (xi.val * (1 + (c.val * ui.val) / q)) := by ac_rfl
                  have e3 : (q - (c.val * B.val) % q) + c.val * B.val = q * (1 + (c.val * B.val) / q) := by
                    rw [Nat.mul_add, Nat.mul_one]; omega
                  rw [e1, Nat.mul_add xi.val vi.val, Nat.mul_add q (1 + (c.val * B.val) / q)]
                  omega
                rw [hsum, Nat.add_mul_mod_self_left, Nat.add_mod_mod]
              -- Connect exact Fin.val equality
              show ((((A.val + (q - (c.val * B.val) % q)) % q +
                    (xi.val * ((vi.val + (q - (c.val * ui.val) % q)) % q)) % q) % q) +
                   (c.val * ((B.val + (xi.val * ui.val) % q) % q)) % q) % q =
                   (A.val + (xi.val * vi.val) % q) % q
              rw [hLHS, hint]
            calc zadd (zsub A (zmul c B)) (zmul xi (zsub vi (zmul c ui)))
                = zsub (zadd (zadd (zsub A (zmul c B)) (zmul xi (zsub vi (zmul c ui))))
                             (zmul c (zadd B (zmul xi ui))))
                       (zmul c (zadd B (zmul xi ui))) := (zadd_sub_cancel _ _).symm
              _ = zsub (zadd A (zmul xi vi)) (zmul c (zadd B (zmul xi ui))) := by rw [hstep]
        -- Also show xLast * vLast = c * (1 - du)
        have hxv : zmul xLast vLast = zmul c (zsub (zofNat F.hq_pos 1) du) := by
          rw [hxSol]
          apply Fin.ext
          show (((F.inv uLast).val * (zsub (zofNat F.hq_pos 1) du).val) % q * vLast.val) % q =
               (((F.inv uLast).val * vLast.val) % q * (zsub (zofNat F.hq_pos 1) du).val) % q
          rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
          rw [Nat.mul_mod (((F.inv uLast).val * vLast.val) % q), Nat.mod_mod, ← Nat.mul_mod]
          have : (F.inv uLast).val * (zsub (zofNat F.hq_pos 1) du).val * vLast.val =
                 (F.inv uLast).val * vLast.val * (zsub (zofNat F.hq_pos 1) du).val := by ac_rfl
          rw [this]
        -- Combine hv1: dv + c * (1 - du) = 1  ==>  dv - c * du = 1 - c!
        have hdot_eq : zsub dv (zmul c du) = rTarget := by
          have h1 : zadd (zsub dv (zmul c du)) c = zofNat F.hq_pos 1 := by
            rw [← hv1, hxv]
            apply Fin.ext
            have hqpos := F.hq_pos
            have h1lt : 1 % q < q := Nat.mod_lt 1 hqpos
            have hsum_mod :
                ((dv.val + (q - (c.val * du.val) % q)) % q + c.val) % q =
                (dv.val + (c.val * ((1 % q + (q - du.val)) % q)) % q) % q := by
              rw [Nat.mod_add_mod, Nat.add_mod_mod]
              rw [Nat.add_mod dv.val (c.val * ((1 % q + (q - du.val)) % q)),
                  Nat.mul_mod_mod, ← Nat.add_mod dv.val]
              have hdiv : q * ((c.val * du.val) / q) + (c.val * du.val) % q = c.val * du.val :=
                Nat.div_add_mod (c.val * du.val) q
              have h1eq : 1 % q = 1 := Nat.mod_eq_of_lt (by have := F.hq2; omega)
              rw [h1eq]
              have hdu_le : du.val < q := du.isLt
              have hR : c.val * (1 + (q - du.val)) + c.val * du.val = c.val + c.val * q := by
                rw [← Nat.mul_add]
                have : 1 + (q - du.val) + du.val = 1 + q := by omega
                rw [this, Nat.mul_add, Nat.mul_one]
              -- Add c.val * du.val to both sides? Even simpler: match modulo q by rewriting both + q*...
              have hL_eq : dv.val + (q - (c.val * du.val) % q) + c.val + c.val * du.val =
                           (dv.val + c.val) + q * (1 + (c.val * du.val) / q) := by
                have hc_lt : (c.val * du.val) % q < q := Nat.mod_lt _ hqpos
                rw [Nat.mul_add, Nat.mul_one]; omega
              have hR_eq : dv.val + c.val * (1 + (q - du.val)) + c.val * du.val =
                           (dv.val + c.val) + q * c.val := by
                rw [Nat.mul_comm q c.val]; omega
              -- Two numbers with same sum + k mod q have same mod q!
              have hsame : (dv.val + (q - (c.val * du.val) % q) + c.val + c.val * du.val) % q =
                           (dv.val + c.val * (1 + (q - du.val)) + c.val * du.val) % q := by
                rw [hL_eq, hR_eq, Nat.add_mul_mod_self_left, Nat.add_mul_mod_self_left]
              -- Cancel + c.val * du.val mod q:
              have hcancel : ∀ a b t : Nat, (a + t) % q = (b + t) % q -> a % q = b % q := by
                intro a b t ht
                have ha : a % q < q := Nat.mod_lt a hqpos
                have hb : b % q < q := Nat.mod_lt b hqpos
                have ht1 : (a % q + t % q) % q = (b % q + t % q) % q := by
                  rw [← Nat.add_mod, ← Nat.add_mod]; exact ht
                have hfin : zadd ⟨a % q, ha⟩ ⟨t % q, Nat.mod_lt t hqpos⟩ =
                            zadd ⟨b % q, hb⟩ ⟨t % q, Nat.mod_lt t hqpos⟩ := Fin.ext ht1
                have h2 := congrArg (fun z => zsub z ⟨t % q, Nat.mod_lt t hqpos⟩) hfin
                rw [zadd_sub_cancel, zadd_sub_cancel] at h2
                exact congrArg Fin.val h2
              exact hcancel _ _ (c.val * du.val) hsame
            exact hsum_mod
          calc zsub dv (zmul c du)
              = zsub (zadd (zsub dv (zmul c du)) c) c := (zadd_sub_cancel _ _).symm
            _ = rTarget := by rw [h1]
        exact ⟨hxSol, (hdot_w d xPre uPre vPre).trans hdot_eq⟩
      -- Swap xLast inside countVec d so we bound by countVec d (fun xPre => decide (<xPre, wPre> = rTarget))!
      have hbound_proj :
          countVec (d + 1) (fun x =>
            decide (vecDot F.hq_pos (d + 1) x u = zofNat F.hq_pos 1) &&
            decide (vecDot F.hq_pos (d + 1) x v = zofNat F.hq_pos 1)) <=
          countVec d (fun xPre => decide (vecDot F.hq_pos d xPre wPre = rTarget)) := by
        -- Prove general projection bound: if for every xPre there is at most one xLast with P xLast xPre = true
        -- and P xLast xPre = true -> Q xPre = true, then sum_{xLast} countVec m (P xLast) <= countVec m Q!
        have hproj : ∀ (m : Nat) (P : Zm q -> (Fin m -> Zm q) -> Bool) (Q : (Fin m -> Zm q) -> Bool),
            (∀ xPre, natSum q (fun xLast => if P xLast xPre then 1 else 0) <= if Q xPre then 1 else 0) ->
            natSum q (fun xLast => countVec m (P xLast)) <= countVec m Q := by
          intro m
          induction m with
          | zero =>
            intro P Q hle
            simp only [countVec]
            exact hle Fin.elim0
          | succ m ihm =>
            intro P Q hle
            simp only [countVec]
            rw [natSum_swap]
            apply natSum_le_natSum
            intro xM
            exact ihm (fun xLast xPre => P xLast (fun i => if h : i.val < m then xPre ⟨i.val, h⟩ else xM))
                      (fun xPre => Q (fun i => if h : i.val < m then xPre ⟨i.val, h⟩ else xM))
                      (fun xPre => hle _)
        simp only [countVec]
        apply hproj d
        intro xPre
        let xSol := zmul (F.inv uLast) (zsub (zofNat F.hq_pos 1) (vecDot F.hq_pos d xPre uPre))
        by_cases hqok : vecDot F.hq_pos d xPre wPre = rTarget
        · rw [if_pos (decide_eq_true hqok)]
          have hle1 : natSum q (fun xLast =>
              if (decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) u = zofNat F.hq_pos 1) &&
                  decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) v = zofNat F.hq_pos 1))
              then 1 else 0) <=
              natSum q (fun xLast => if xLast = xSol then 1 else 0) := by
            apply natSum_le_natSum; intro xLast
            by_cases hboth :
              (decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) u = zofNat F.hq_pos 1) &&
               decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) v = zofNat F.hq_pos 1)) = true
            · simp only [hboth, ite_true]
              simp only [Bool.and_eq_true, decide_eq_true_eq] at hboth
              have heq : xLast = xSol := (hkey xPre xLast hboth.1 hboth.2).1
              simp only [heq, ite_true]
              exact Nat.le_refl 1
            · simp only [hboth, ite_false]
              exact Nat.zero_le _
          rw [natSum_single xSol 1] at hle1
          exact hle1
        · rw [if_neg (by simp [hqok])]
          have hz : natSum q (fun xLast =>
              if (decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) u = zofNat F.hq_pos 1) &&
                  decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) v = zofNat F.hq_pos 1))
              then 1 else 0) = 0 := by
            rw [natSum_congr (g := fun _ => 0)]
            · exact natSum_zero
            · intro xLast
              split
              · rename_i hboth
                simp only [Bool.and_eq_true, decide_eq_true_eq] at hboth
                exact False.elim (hqok (hkey xPre xLast hboth.1 hboth.2).2)
              · rfl
          omega
      -- Now split on whether wPre is nonzero or all zero!
      by_cases hw_nz : isNonzeroVec wPre
      · have hcount := count_hyperplane_eq F d wPre rTarget hw_nz
        omega
      · -- wPre = 0 everywhere => vPre = c * uPre, AND vLast = c * uLast!
        -- So v = c * u! Since u != v, we MUST have c != 1, hence rTarget = 1 - c != 0!
        have hv_eq_cu : ∀ i : Fin (d + 1), v i = zmul c (u i) := by
          intro i
          by_cases hlt : i.val < d
          · have hw0 : (wPre ⟨i.val, hlt⟩).val = 0 :=
              Classical.byContradiction fun hne0 => hw_nz ⟨⟨i.val, hlt⟩, hne0⟩
            have hsub0 : zsub (vPre ⟨i.val, hlt⟩) (zmul c (uPre ⟨i.val, hlt⟩)) = zzero F.hq_pos :=
              Fin.ext hw0
            have heq : vPre ⟨i.val, hlt⟩ = zmul c (uPre ⟨i.val, hlt⟩) := by
              calc vPre ⟨i.val, hlt⟩
                  = zadd (zsub (vPre ⟨i.val, hlt⟩) (zmul c (uPre ⟨i.val, hlt⟩))) (zmul c (uPre ⟨i.val, hlt⟩)) :=
                      (zsub_add_cancel _ _).symm
                _ = zmul c (uPre ⟨i.val, hlt⟩) := by rw [hsub0, zzero_add F.hq_pos]
            exact heq
          · have hi_lt : i.val < d + 1 := i.isLt
            have hi : i = ⟨d, Nat.lt_succ_self d⟩ := Fin.ext (by show i.val = d; omega)
            subst hi
            show vLast = zmul (zmul (F.inv uLast) vLast) uLast
            exact (zmul_inv_cancel F uLast vLast huLast).symm
        have hc_ne_1 : c ≠ zofNat F.hq_pos 1 := by
          intro hc1
          apply huv
          funext i
          rw [hv_eq_cu i, hc1]
          apply Fin.ext
          show (u i).val = ((1 % q) * (u i).val) % q
          have h1eq : 1 % q = 1 := Nat.mod_eq_of_lt (by have := F.hq2; omega)
          rw [h1eq, Nat.one_mul, Nat.mod_eq_of_lt (u i).isLt]
        have hr_ne_0 : rTarget ≠ zzero F.hq_pos := by
          intro hr0
          apply hc_ne_1
          calc c = zadd (zzero F.hq_pos) c := (zzero_add F.hq_pos c).symm
            _ = zadd rTarget c := by rw [hr0]
            _ = zofNat F.hq_pos 1 := zsub_add_cancel _ _
        have hdot0 : ∀ xPre : Fin d -> Zm q, vecDot F.hq_pos d xPre wPre = zzero F.hq_pos := by
          intro xPre
          have hw_zero : ∀ i : Fin d, wPre i = zzero F.hq_pos := by
            intro i
            apply Fin.ext
            exact Classical.byContradiction fun hne0 => hw_nz ⟨i, hne0⟩
          have hgen : ∀ (m : Nat) (xp wp : Fin m -> Zm q),
              (∀ i, wp i = zzero F.hq_pos) -> vecDot F.hq_pos m xp wp = zzero F.hq_pos := by
            intro m
            induction m with
            | zero => intro _ _ _; rfl
            | succ m ihm =>
              intro xp wp hwp
              simp only [vecDot]
              rw [ihm _ _ (fun i => hwp i.castSucc), hwp ⟨m, Nat.lt_succ_self m⟩]
              apply Fin.ext
              show (0 + (xp ⟨m, Nat.lt_succ_self m⟩).val * 0 % q) % q = 0
              simp
          exact hgen d xPre wPre hw_zero
        have hcnt0 : countVec d (fun xPre => decide (vecDot F.hq_pos d xPre wPre = rTarget)) = 0 := by
          rw [countVec_congr (Q := fun _ => false)]
          · exact countVec_false
          · intro xPre
            rw [hdot0 xPre]
            exact decide_eq_false hr_ne_0.symm
        omega
    -- Now split on yLast and y'Last!
    have hsub : d + 1 - 2 = d - 1 := by omega
    rw [hsub]
    by_cases hyl : (y ⟨d, Nat.lt_succ_self d⟩).val ≠ 0
    · exact hcase_nz y y' hne hyl
    · by_cases hy'l : (y' ⟨d, Nat.lt_succ_self d⟩).val ≠ 0
      · have hcomm : countVec (d + 1) (fun x =>
            decide (vecDot F.hq_pos (d + 1) x y = zofNat F.hq_pos 1) &&
            decide (vecDot F.hq_pos (d + 1) x y' = zofNat F.hq_pos 1)) =
            countVec (d + 1) (fun x =>
            decide (vecDot F.hq_pos (d + 1) x y' = zofNat F.hq_pos 1) &&
            decide (vecDot F.hq_pos (d + 1) x y = zofNat F.hq_pos 1)) := by
          apply countVec_congr; intro x; exact Bool.and_comm _ _
        rw [hcomm]
        exact hcase_nz y' y hne.symm hy'l
      · -- Both yLast = 0 and y'Last = 0! Since y != y', their prefixes are nonzero & distinct (so d >= 2)!
        have hyl0 : (y ⟨d, Nat.lt_succ_self d⟩).val = 0 := by omega
        have hy'l0 : (y' ⟨d, Nat.lt_succ_self d⟩).val = 0 := by omega
        let yPre : Fin d -> Zm q := fun i => y i.castSucc
        let y'Pre : Fin d -> Zm q := fun i => y' i.castSucc
        have hyPre_nz : isNonzeroVec yPre := by
          rcases hy_nz with ⟨i, hi⟩
          by_cases hlt : i.val < d
          · exact ⟨⟨i.val, hlt⟩, hi⟩
          · have hi_lt : i.val < d + 1 := i.isLt
            have heq : i = ⟨d, Nat.lt_succ_self d⟩ := Fin.ext (by show i.val = d; omega)
            subst heq; exact False.elim (hi hyl0)
        have hy'Pre_nz : isNonzeroVec y'Pre := by
          rcases hy'_nz with ⟨i, hi⟩
          by_cases hlt : i.val < d
          · exact ⟨⟨i.val, hlt⟩, hi⟩
          · have hi_lt : i.val < d + 1 := i.isLt
            have heq : i = ⟨d, Nat.lt_succ_self d⟩ := Fin.ext (by show i.val = d; omega)
            subst heq; exact False.elim (hi hy'l0)
        have hne_pre : yPre ≠ y'Pre := by
          intro heq
          apply hne
          funext i
          by_cases hlt : i.val < d
          · exact congrFun heq ⟨i.val, hlt⟩
          · have hi_lt : i.val < d + 1 := i.isLt
            have hi : i = ⟨d, Nat.lt_succ_self d⟩ := Fin.ext (by show i.val = d; omega)
            subst hi
            apply Fin.ext; omega
        -- If d = 1, yPre and y'Pre are distinct nonzero scalars in Fin q -> 0 solutions!
        by_cases hd1 : d = 1
        · subst hd1
          have hzero : countVec 2 (fun x =>
              decide (vecDot F.hq_pos 2 x y = zofNat F.hq_pos 1) &&
              decide (vecDot F.hq_pos 2 x y' = zofNat F.hq_pos 1)) = 0 := by
            rw [countVec_congr (Q := fun _ => false)]
            · exact countVec_false
            · intro x
              cases hb : (decide (vecDot F.hq_pos 2 x y = zofNat F.hq_pos 1) &&
                          decide (vecDot F.hq_pos 2 x y' = zofNat F.hq_pos 1))
              · rfl
              · simp only [Bool.and_eq_true, decide_eq_true_eq] at hb
                have h1 : vecDot F.hq_pos 2 x y = zmul (x ⟨0, by omega⟩) (y ⟨0, by omega⟩) := by
                  simp only [vecDot, Fin.castSucc_mk]
                  have hz0 : zmul (x ⟨1, by omega⟩) (y ⟨1, by omega⟩) = zzero F.hq_pos := by
                    apply Fin.ext; show ((x ⟨1, by omega⟩).val * (y ⟨1, by omega⟩).val) % q = 0
                    rw [hyl0]; simp
                  rw [hz0, zadd_zero F.hq_pos, zzero_add F.hq_pos]
                have h2 : vecDot F.hq_pos 2 x y' = zmul (x ⟨0, by omega⟩) (y' ⟨0, by omega⟩) := by
                  simp only [vecDot, Fin.castSucc_mk]
                  have hz0 : zmul (x ⟨1, by omega⟩) (y' ⟨1, by omega⟩) = zzero F.hq_pos := by
                    apply Fin.ext; show ((x ⟨1, by omega⟩).val * (y' ⟨1, by omega⟩).val) % q = 0
                    rw [hy'l0]; simp
                  rw [hz0, zadd_zero F.hq_pos, zzero_add F.hq_pos]
                rw [h1] at hb; rw [h2] at hb
                have hx0_nz : (x ⟨0, by omega⟩).val ≠ 0 := by
                  intro hx0
                  have hval := congrArg Fin.val hb.1
                  have h0 : ((x ⟨0, by omega⟩).val * (y ⟨0, by omega⟩).val) % q = 0 := by rw [hx0]; simp
                  have h1q : 1 % q = 1 := Nat.mod_eq_of_lt (by have := F.hq2; omega)
                  change ((x ⟨0, by omega⟩).val * (y ⟨0, by omega⟩).val) % q = 1 % q at hval
                  omega
                have hcomm1 : zmul (y ⟨0, by omega⟩) (x ⟨0, by omega⟩) =
                              zmul (y' ⟨0, by omega⟩) (x ⟨0, by omega⟩) := by
                  have hc : ∀ a b : Zm q, zmul a b = zmul b a := fun a b => by
                    apply Fin.ext; show (a.val * b.val) % q = (b.val * a.val) % q; rw [Nat.mul_comm]
                  rw [hc, hb.1, ← hb.2, hc]
                have hy0_eq := zmul_cancel_left F (x ⟨0, by omega⟩) (y ⟨0, by omega⟩) (y' ⟨0, by omega⟩) hx0_nz hcomm1
                exact False.elim (hne_pre (by
                  funext i
                  have hi_lt : i.val < 1 := i.isLt
                  have hi0 : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by show i.val = 0; omega)
                  rw [hi0]
                  exact hy0_eq))
          rw [hzero]; exact Nat.zero_le _
        · have hd_ge2 : 2 <= d := by omega
          simp only [countVec]
          have hterm : ∀ xLast : Zm q,
              countVec d (fun xPre =>
                decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = zofNat F.hq_pos 1) &&
                decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y' = zofNat F.hq_pos 1)) <=
              q ^ (d - 2) := by
            intro xLast
            have hcongr : countVec d (fun xPre =>
                decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y = zofNat F.hq_pos 1) &&
                decide (vecDot F.hq_pos (d + 1) (fun i => if h : i.val < d then xPre ⟨i.val, h⟩ else xLast) y' = zofNat F.hq_pos 1)) =
                countVec d (fun xPre =>
                decide (vecDot F.hq_pos d xPre yPre = zofNat F.hq_pos 1) &&
                decide (vecDot F.hq_pos d xPre y'Pre = zofNat F.hq_pos 1)) := by
              apply countVec_congr; intro xPre
              rw [vecDot_ext F.hq_pos, vecDot_ext F.hq_pos]
              have hz1 : zmul xLast (y ⟨d, Nat.lt_succ_self d⟩) = zzero F.hq_pos := by
                apply Fin.ext; show (xLast.val * (y ⟨d, Nat.lt_succ_self d⟩).val) % q = 0
                rw [hyl0]; simp
              have hz2 : zmul xLast (y' ⟨d, Nat.lt_succ_self d⟩) = zzero F.hq_pos := by
                apply Fin.ext; show (xLast.val * (y' ⟨d, Nat.lt_succ_self d⟩).val) % q = 0
                rw [hy'l0]; simp
              rw [hz1, hz2, zadd_zero F.hq_pos, zadd_zero F.hq_pos]
            rw [hcongr]
            exact ih yPre y'Pre hd_ge2 hyPre_nz hy'Pre_nz hne_pre
          calc natSum q _
              <= natSum q (fun _ => q ^ (d - 2)) := natSum_le_natSum hterm
            _ = q * q ^ (d - 2) := natSum_const _
            _ = q ^ (d - 1) := by
                  have h1 : (d - 2) + 1 = d - 1 := by omega
                  calc q * q ^ (d - 2) = q ^ (d - 2) * q := Nat.mul_comm _ _
                    _ = q ^ ((d - 2) + 1) := (Nat.pow_succ q (d - 2)).symm
                    _ = q ^ (d - 1) := by rw [h1]

/-! ### Sharp 4-Line Cauchy-Schwarz Dot-Product Expander Hitting Theorem -/

/--
  Sharp 4-Line Pure Natural-Number Cauchy-Schwarz Hitting Bound for G_dot(q, d):
  Given nV = q^d - 1 vertices, degree D = q^{d-1}, pair-bound D2 = q^{d-2} (so D = q * D2 and
  nV + 1 = q * D), and ANY hit-count profile hits : Fin nV -> Nat of a target set P of size szP >= 1
  satisfying:
    - First moment:  sum_x hits(x) = szP * D
    - Second moment: sum_x hits(x)^2 <= szP * D + szP * (szP - 1) * D2
  Let badCount = |{ x : hits(x) = 0 }|. Then:
    (1) SHARP BOUND: badCount * (q + szP - 1) + szP <= (q - 1) * nV
    (2) RATIO FORM:  badCount * szP < q * nV   (i.e., Pr[N(x) cap P = empty] < q / |P|!)
-/
theorem dotprod_cauchy_schwarz_hitting_bound
    (nV q D D2 szP : Nat)
    (hq : 2 <= q) (hD2_pos : 0 < D2) (hszP : 1 <= szP)
    (hD_eq : D = q * D2) (hnV_eq : nV + 1 = q * D)
    (hits : Fin nV -> Nat)
    (hfirst : natSum nV hits = szP * D)
    (hsecond : natSum nV (fun x => hits x * hits x) <= szP * D + szP * (szP - 1) * D2) :
    let badCount := natSum nV (fun x => if hits x = 0 then 1 else 0)
    badCount * (q + szP - 1) + szP <= (q - 1) * nV ∧
    badCount * szP < q * nV := by
  intro badCount
  let goodInd : Fin nV -> Nat := fun x => if hits x = 0 then 0 else 1
  let goodCount := natSum nV goodInd
  have hpart : badCount + goodCount = nV := by
    calc badCount + goodCount
        = natSum nV (fun x => (if hits x = 0 then 1 else 0) + (if hits x = 0 then 0 else 1)) :=
            (natSum_add _ _).symm
      _ = natSum nV (fun _ => 1) := by
            apply natSum_congr; intro x; split <;> simp
      _ = nV * 1 := natSum_const 1
      _ = nV := Nat.mul_one nV
  have hgood_sq : natSum nV (fun x => goodInd x * goodInd x) = goodCount := by
    apply natSum_congr; intro x; dsimp only [goodInd]; split <;> simp
  have hprod_eq : natSum nV (fun x => goodInd x * hits x) = szP * D := by
    rw [← hfirst]
    apply natSum_congr; intro x; dsimp only [goodInd]
    by_cases h0 : hits x = 0 <;> simp [h0]
  -- Step 1: Cauchy-Schwarz on (goodInd, hits)
  have hcs := nat_cauchy_schwarz goodInd hits
  rw [hprod_eq, hgood_sq] at hcs
  -- Step 2: Combine with hsecond
  have hsec_factored : szP * D + szP * (szP - 1) * D2 = szP * D2 * (q + szP - 1) := by
    rw [hD_eq]
    have h1 : szP * (q * D2) = szP * D2 * q := by ac_rfl
    have h2 : szP * (szP - 1) * D2 = szP * D2 * (szP - 1) := by ac_rfl
    rw [h1, h2, ← Nat.mul_add]
    have h3 : q + (szP - 1) = q + szP - 1 := by omega
    rw [h3]
  have hcs2 : (szP * D) * (szP * D) <= goodCount * (szP * D2 * (q + szP - 1)) := by
    calc (szP * D) * (szP * D)
        <= goodCount * natSum nV (fun x => hits x * hits x) := hcs
      _ <= goodCount * (szP * D + szP * (szP - 1) * D2) := Nat.mul_le_mul_left goodCount hsecond
      _ = goodCount * (szP * D2 * (q + szP - 1)) := by rw [hsec_factored]
  -- Step 3: Cancel factor (szP * D2) > 0!
  have hLHS_fact : (szP * D) * (szP * D) = (szP * D2) * (szP * (q * D)) := by
    rw [hD_eq]; ac_rfl
  have hRHS_fact : goodCount * (szP * D2 * (q + szP - 1)) = (szP * D2) * (goodCount * (q + szP - 1)) := by
    ac_rfl
  rw [hLHS_fact, hRHS_fact] at hcs2
  have hfac_pos : 0 < szP * D2 := Nat.mul_pos (by omega) hD2_pos
  have hmain : szP * (q * D) <= goodCount * (q + szP - 1) :=
    Nat.le_of_mul_le_mul_left hcs2 hfac_pos
  -- Step 4: Substitute q * D = nV + 1 and goodCount = nV - badCount!
  rw [← hnV_eq] at hmain
  have hgood_add : goodCount * (q + szP - 1) + badCount * (q + szP - 1) = nV * (q + szP - 1) := by
    rw [← Nat.add_mul, Nat.add_comm goodCount badCount, hpart]
  have hnV_split : nV * (q + szP - 1) = (q - 1) * nV + szP * nV := by
    have h1 : q + szP - 1 = (q - 1) + szP := by omega
    rw [h1, Nat.mul_add, Nat.mul_comm nV (q - 1), Nat.mul_comm nV szP]
  have hsharp : badCount * (q + szP - 1) + szP <= (q - 1) * nV := by
    have hszP_expand : szP * (nV + 1) = szP * nV + szP := by rw [Nat.mul_add, Nat.mul_one]
    omega
  refine ⟨hsharp, ?_⟩
  -- Deduce strict ratio bound: badCount * szP < q * nV
  have hnV_pos : 0 < nV := by
    have hD_ge : 2 <= D := by
      rw [hD_eq]
      calc 2 = 2 * 1 := (Nat.mul_one 2).symm
        _ <= q * D2 := Nat.mul_le_mul hq hD2_pos
    have hqD : 4 <= q * D := Nat.mul_le_mul hq hD_ge
    omega
  have hmul_le : badCount * szP <= badCount * (q + szP - 1) :=
    Nat.mul_le_mul_left badCount (by omega)
  have hq1 : (q - 1) * nV < q * nV := by
    have : q * nV = (q - 1) * nV + nV := by
      have h1 : (q - 1) + 1 = q := by omega
      calc q * nV = ((q - 1) + 1) * nV := by rw [h1]
        _ = (q - 1) * nV + 1 * nV := Nat.add_mul (q - 1) 1 nV
        _ = (q - 1) * nV + nV := by rw [Nat.one_mul]
    omega
  omega

/-! ### Attack 2: Parity-LONG Catalytic Restoration & Exact Walk-Weight Bounds -/

/-- One parity-push step on two blocks (R0, R1) in Vec q m using weighted graph W : Fin m -> Fin m -> Nat. -/
def matVecPush {m q : Nat} (hq : 0 < q) (W : Fin m -> Fin m -> Nat) (src : Vec q m) : Vec q m :=
  fun v => zsum hq m (fun u => znsmul hq (W u v) (src u))

theorem matVecPush_add {m q : Nat} (hq : 0 < q) (W : Fin m -> Fin m -> Nat) (a b : Vec q m) :
    matVecPush hq W (vadd a b) = vadd (matVecPush hq W a) (matVecPush hq W b) := by
  funext v
  dsimp only [matVecPush, vadd]
  rw [← zsum_add hq]
  apply zsum_congr hq; intro u
  exact znsmul_add_right hq (W u v) (a u) (b u)

/-- Parity-LONG forward push of `steps` steps starting from parity `par` (false=0, true=1). -/
def parityLongFwd {m q : Nat} (hq : 0 < q) (W : Fin m -> Fin m -> Nat) :
    Nat -> Bool -> (Vec q m × Vec q m) -> (Vec q m × Vec q m)
  | 0, _, st => st
  | steps + 1, false, (r0, r1) =>
      parityLongFwd hq W steps true (r0, vadd r1 (matVecPush hq W r0))
  | steps + 1, true, (r0, r1) =>
      parityLongFwd hq W steps false (vadd r0 (matVecPush hq W r1), r1)

/-- Parity-LONG reverse push (exact group inverse of parityLongFwd). -/
def parityLongRev {m q : Nat} (hq : 0 < q) (W : Fin m -> Fin m -> Nat) :
    Nat -> Bool -> (Vec q m × Vec q m) -> (Vec q m × Vec q m)
  | 0, _, st => st
  | steps + 1, false, st =>
      let (r0, r1) := parityLongRev hq W steps true st
      (r0, vsub r1 (matVecPush hq W r0))
  | steps + 1, true, st =>
      let (r0, r1) := parityLongRev hq W steps false st
      (vsub r0 (matVecPush hq W r1), r1)

/-- Exact Catalytic Restoration Theorem for Parity-LONG (bit-exact for ANY dirty (r0, r1) and ANY steps!). -/
theorem parityLong_restores {m q : Nat} (hq : 0 < q) (W : Fin m -> Fin m -> Nat) :
    ∀ (steps : Nat) (par : Bool) (r0 r1 : Vec q m),
      parityLongRev hq W steps par (parityLongFwd hq W steps par (r0, r1)) = (r0, r1) := by
  intro steps
  induction steps with
  | zero => intro _ _ _; rfl
  | succ steps ih =>
    intro par r0 r1
    cases par
    · simp only [parityLongFwd, parityLongRev]
      rw [ih true r0 (vadd r1 (matVecPush hq W r0))]
      exact Prod.ext rfl (vadd_sub_cancel r1 _)
    · simp only [parityLongFwd, parityLongRev]
      rw [ih false (vadd r0 (matVecPush hq W r1)) r1]
      exact Prod.ext (vadd_sub_cancel r0 _) rfl

/-- Exact integer parity walk-weight recurrence zeta_i (Cook-Pyne Def. 18 generalized to weighted H). -/
def parityZetaPair {m : Nat} (W : Fin m -> Fin m -> Nat) (s : Fin m) :
    Nat -> (Fin m -> Nat) × (Fin m -> Nat)
  | 0 => (fun v => if v = s then 1 else 0, fun _ => 0)
  | i + 1 =>
      let (prevCur, prevOld) := parityZetaPair W s i
      let nxt : Fin m -> Nat := fun v => prevOld v + natSum m (fun u => prevCur u * W u v)
      (nxt, prevCur)

/-- Exact integer lower bound: parityZetaPair(i).1 v >= walkCount(W, i, s, v) for EVERY i, v! -/
theorem parityZeta_ge_walkCount {m : Nat} (W : Fin m -> Fin m -> Nat) (s : Fin m) :
    ∀ (i : Nat) (v : Fin m), walkCount W i s v <= (parityZetaPair W s i).1 v := by
  intro i
  induction i with
  | zero =>
    intro v
    simp only [walkCount, parityZetaPair]
    by_cases h : v = s
    · subst h; simp
    · have h' : s ≠ v := fun heq => h heq.symm
      simp [h, h']
  | succ i ih =>
    intro v
    simp only [walkCount, parityZetaPair]
    have hsum : natSum m (fun u => walkCount W i s u * W u v) <=
                natSum m (fun u => (parityZetaPair W s i).1 u * W u v) := by
      apply natSum_le_natSum; intro u
      exact Nat.mul_le_mul_right (W u v) (ih u)
    omega

/-- Exact Soundness (Zero False Positives): if no directed path reaches v from s in W, parityZetaPair(i).1 v = 0! -/
theorem parityZeta_sound_zero {m : Nat} (W : Fin m -> Fin m -> Nat) (s : Fin m)
    (reach : Fin m -> Prop)
    (hreach_s : reach s)
    (hclosed : ∀ u v, reach u -> 0 < W u v -> reach v) :
    ∀ (i : Nat) (v : Fin m), ¬ reach v ->
      (parityZetaPair W s i).1 v = 0 ∧ (parityZetaPair W s i).2 v = 0 := by
  intro i
  induction i with
  | zero =>
    intro v hnr
    simp only [parityZetaPair]
    constructor
    · have hne : v ≠ s := fun heq => hnr (heq ▸ hreach_s)
      simp [hne]
    · simp
  | succ i ih =>
    intro v hnr
    simp only [parityZetaPair]
    refine ⟨?_, (ih v hnr).1⟩
    have hprev : (parityZetaPair W s i).2 v = 0 := (ih v hnr).2
    have hsum0 : natSum m (fun u => (parityZetaPair W s i).1 u * W u v) = 0 := by
      rw [natSum_congr (g := fun _ => 0)]
      · exact natSum_zero
      · intro u
        by_cases hw : W u v = 0
        · rw [hw, Nat.mul_zero]
        · have hru : ¬ reach u := fun hru => hnr (hclosed u v hru (by omega))
          rw [(ih u hru).1, Nat.zero_mul]
    omega

/-- Exact integer evolution mirroring parityLongFwd from any initial shifts (d0, d1). -/
def parityZetaFwd {m : Nat} (W : Fin m -> Fin m -> Nat) :
    Nat -> Bool -> (Fin m -> Nat) × (Fin m -> Nat) -> (Fin m -> Nat) × (Fin m -> Nat)
  | 0, _, st => st
  | steps + 1, false, (d0, d1) =>
      parityZetaFwd W steps true (d0, fun v => d1 v + natSum m (fun u => d0 u * W u v))
  | steps + 1, true, (d0, d1) =>
      parityZetaFwd W steps false (fun v => d0 v + natSum m (fun u => d1 u * W u v), d1)

private theorem matVecPush_zofNat {m q : Nat} (hq : 0 < q) (W : Fin m -> Fin m -> Nat) (d : Fin m -> Nat) :
    matVecPush hq W (fun u => zofNat hq (d u)) =
    fun v => zofNat hq (natSum m (fun u => d u * W u v)) := by
  funext v
  dsimp only [matVecPush]
  have h1 : ∀ u : Fin m, znsmul hq (W u v) (zofNat hq (d u)) = znsmul hq (d u * W u v) (zofNat hq 1) := by
    intro u
    rw [zofNat_eq_znsmul_one hq (d u), ← znsmul_mul hq, Nat.mul_comm (W u v) (d u)]
  rw [zsum_congr hq h1, zsum_znsmul_natSum hq, ← zofNat_eq_znsmul_one hq]

private theorem vadd_zofNat {m q : Nat} (hq : 0 < q) (a b : Fin m -> Nat) :
    vadd (fun v => zofNat hq (a v)) (fun v => zofNat hq (b v)) =
    fun v => zofNat hq (a v + b v) := by
  funext v
  apply Fin.ext
  show ((a v) % q + (b v) % q) % q = (a v + b v) % q
  exact (Nat.add_mod (a v) (b v) q).symm

/-- Exact Modular Shift-Difference Extraction for Parity-LONG (for ANY dirty (r0, r1))! -/
theorem parityLong_diff_eq_zetaFwd {m q : Nat} (hq : 0 < q) (W : Fin m -> Fin m -> Nat) :
    ∀ (steps : Nat) (par : Bool) (r0 r1 : Vec q m) (d0 d1 : Fin m -> Nat),
      let res1 := parityLongFwd hq W steps par
                    (vadd r0 (fun v => zofNat hq (d0 v)), vadd r1 (fun v => zofNat hq (d1 v)))
      let res0 := parityLongFwd hq W steps par (r0, r1)
      let zf   := parityZetaFwd W steps par (d0, d1)
      res1 = (vadd res0.1 (fun v => zofNat hq (zf.1 v)),
              vadd res0.2 (fun v => zofNat hq (zf.2 v))) := by
  intro steps
  induction steps with
  | zero =>
    intro _ _ _ _ _; rfl
  | succ steps ih =>
    intro par r0 r1 d0 d1
    cases par
    · simp only [parityLongFwd, parityZetaFwd]
      rw [matVecPush_add hq, matVecPush_zofNat hq]
      have harg : vadd (vadd r1 (fun v => zofNat hq (d1 v)))
                       (vadd (matVecPush hq W r0) (fun v => zofNat hq (natSum m (fun u => d0 u * W u v)))) =
                  vadd (vadd r1 (matVecPush hq W r0))
                       (fun v => zofNat hq (d1 v + natSum m (fun u => d0 u * W u v))) := by
        rw [← vadd_zofNat hq]
        funext v
        dsimp only [vadd]
        let A := r1 v
        let B := zofNat hq (d1 v)
        let C := matVecPush hq W r0 v
        let D := zofNat hq (natSum m (fun u => d0 u * W u v))
        show zadd (zadd A B) (zadd C D) = zadd (zadd A C) (zadd B D)
        calc zadd (zadd A B) (zadd C D)
            = zadd A (zadd B (zadd C D)) := zadd_assoc A B (zadd C D)
          _ = zadd A (zadd (zadd B C) D) := by rw [← zadd_assoc B C D]
          _ = zadd A (zadd (zadd C B) D) := by rw [zadd_comm B C]
          _ = zadd A (zadd C (zadd B D)) := by rw [zadd_assoc C B D]
          _ = zadd (zadd A C) (zadd B D) := (zadd_assoc A C (zadd B D)).symm
      rw [harg]
      exact ih true r0 (vadd r1 (matVecPush hq W r0)) d0 (fun v => d1 v + natSum m (fun u => d0 u * W u v))
    · simp only [parityLongFwd, parityZetaFwd]
      rw [matVecPush_add hq, matVecPush_zofNat hq]
      have harg : vadd (vadd r0 (fun v => zofNat hq (d0 v)))
                       (vadd (matVecPush hq W r1) (fun v => zofNat hq (natSum m (fun u => d1 u * W u v)))) =
                  vadd (vadd r0 (matVecPush hq W r1))
                       (fun v => zofNat hq (d0 v + natSum m (fun u => d1 u * W u v))) := by
        rw [← vadd_zofNat hq]
        funext v
        dsimp only [vadd]
        let A := r0 v
        let B := zofNat hq (d0 v)
        let C := matVecPush hq W r1 v
        let D := zofNat hq (natSum m (fun u => d1 u * W u v))
        show zadd (zadd A B) (zadd C D) = zadd (zadd A C) (zadd B D)
        calc zadd (zadd A B) (zadd C D)
            = zadd A (zadd B (zadd C D)) := zadd_assoc A B (zadd C D)
          _ = zadd A (zadd (zadd B C) D) := by rw [← zadd_assoc B C D]
          _ = zadd A (zadd (zadd C B) D) := by rw [zadd_comm B C]
          _ = zadd A (zadd C (zadd B D)) := by rw [zadd_assoc C B D]
          _ = zadd (zadd A C) (zadd B D) := (zadd_assoc A C (zadd B D)).symm
      rw [harg]
      exact ih false (vadd r0 (matVecPush hq W r1)) r1 (fun v => d0 v + natSum m (fun u => d1 u * W u v)) d1

/-- Equivalence between parityZetaFwd (iterated from step 0) and parityZetaPair! -/
private theorem parityZetaFwd_step_comm {m : Nat} (W : Fin m -> Fin m -> Nat) :
    ∀ (steps : Nat) (par : Bool) (d0 d1 : Fin m -> Nat),
      let (a, b) := parityZetaFwd W steps par (d0, d1)
      let pEnd := if steps % 2 = 0 then par else !par
      parityZetaFwd W (steps + 1) par (d0, d1) =
        if pEnd = false then (a, fun v => b v + natSum m (fun u => a u * W u v))
        else (fun v => a v + natSum m (fun u => b u * W u v), b) := by
  intro steps
  induction steps with
  | zero =>
    intro par d0 d1
    cases par <;> rfl
  | succ steps ih =>
    intro par d0 d1
    cases par
    · simp only [parityZetaFwd, Bool.not_false]
      have h1 := ih true d0 (fun v => d1 v + natSum m (fun u => d0 u * W u v))
      simp only [Bool.not_true] at h1
      have hmod : (if (steps + 1) % 2 = 0 then false else true) =
                  (if steps % 2 = 0 then true else false) := by
        by_cases h : steps % 2 = 0
        · have h' : ¬ ((steps + 1) % 2 = 0) := by omega
          simp [h, h']
        · have h' : (steps + 1) % 2 = 0 := by omega
          simp [h, h']
      rw [hmod]
      exact h1
    · simp only [parityZetaFwd, Bool.not_true]
      have h1 := ih false (fun v => d0 v + natSum m (fun u => d1 u * W u v)) d1
      simp only [Bool.not_false] at h1
      have hmod : (if (steps + 1) % 2 = 0 then true else false) =
                  (if steps % 2 = 0 then false else true) := by
        by_cases h : steps % 2 = 0
        · have h' : ¬ ((steps + 1) % 2 = 0) := by omega
          simp [h, h']
        · have h' : (steps + 1) % 2 = 0 := by omega
          simp [h, h']
      rw [hmod]
      exact h1

/-- Parity-LONG final-slot exact equality with parityZetaPair! -/
theorem parityZetaFwd_eq_parityZetaPair {m : Nat} (W : Fin m -> Fin m -> Nat) (s : Fin m) :
    ∀ (steps : Nat),
      let zf := parityZetaFwd W steps false (fun v => if v = s then 1 else 0, fun _ => 0)
      let zp := parityZetaPair W s steps
      (if steps % 2 = 0 then zf = (zp.1, zp.2) else zf = (zp.2, zp.1)) := by
  intro steps
  induction steps with
  | zero => simp [parityZetaFwd, parityZetaPair]
  | succ steps ih =>
    have hcomm := parityZetaFwd_step_comm W steps false (fun v => if v = s then 1 else 0) (fun _ => 0)
    dsimp only at hcomm ih ⊢
    by_cases heven : steps % 2 = 0
    · rw [if_pos heven] at ih hcomm
      have hodd : ¬ ((steps + 1) % 2 = 0) := by omega
      rw [if_neg hodd, hcomm, ih]
      simp [parityZetaPair]
    · rw [if_neg heven] at ih hcomm
      have heven' : (steps + 1) % 2 = 0 := by omega
      rw [if_pos heven', hcomm, ih]
      simp [parityZetaPair]

end SublinearSTCONN
