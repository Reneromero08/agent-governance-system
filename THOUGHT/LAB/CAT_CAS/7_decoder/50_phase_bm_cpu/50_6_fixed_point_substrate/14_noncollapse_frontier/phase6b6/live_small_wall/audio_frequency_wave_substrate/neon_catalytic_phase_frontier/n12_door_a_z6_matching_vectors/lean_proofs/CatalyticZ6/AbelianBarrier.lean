/-
  CatalyticZ6/AbelianBarrier.lean
  Zero-Mathlib Lean 4.35.0 formalization of Theorem 4 (Universal Abelian-Group G0_AFFINE Degree Barrier):
    Over ANY abelian work group (G, +, -, 0) -- including Z_6^h, Z_4^h, Z_8^h, Z_10^h, Z_12^h,
    F_2^h, F_3^h, M_2(F_2)^h, F_2[S_3]^h -- and ANY abelian output group (A, +, -, 0),
    with ARBITRARY passive output functions F_j : G -> A (not even required to be polynomials!):
      1. 1-block t-call G0_AFFINE with additive Boolean input access forces EVERY t-th Boolean
         finite difference of P(x) to vanish identically in A.
      2. Corollary: At t = 3, NO G0_AFFINE passive program over ANY abelian group G can compute
         AND_3 (or any degree >= 3 target) in ANY nontrivial output group A.
      3. Theorem 4b (2-block (3,3) Barrier): On ANY schedule with 3 distinct Y-shifts and
         T = 6 total states (t_y = 3, t_z = 3), Delta_{y0} Delta_{y1} Delta_{z0} Delta_{z1} P = 0
         unconditionally, ruling out AND_{2,2} at (3, 3) over EVERY abelian group G.
-/

namespace CatalyticZ6

/-- Abstract abelian group. -/
structure AbGrp (G : Type) where
  zero : G
  add : G -> G -> G
  neg : G -> G
  add_assoc : forall a b c : G, add (add a b) c = add a (add b c)
  add_comm : forall a b : G, add a b = add b a
  zero_add : forall a : G, add zero a = a
  add_left_neg : forall a : G, add (neg a) a = zero

namespace AbGrp

variable {G : Type} (ag : AbGrp G)

def sub (a b : G) : G := ag.add a (ag.neg b)

theorem add_zero (a : G) : ag.add a ag.zero = a := by
  rw [ag.add_comm, ag.zero_add]

theorem add_right_neg (a : G) : ag.add a (ag.neg a) = ag.zero := by
  rw [ag.add_comm, ag.add_left_neg]

theorem sub_self (a : G) : ag.sub a a = ag.zero :=
  ag.add_right_neg a

theorem neg_zero : ag.neg ag.zero = ag.zero := by
  have h := ag.add_left_neg ag.zero
  rw [ag.add_zero] at h
  exact h

theorem neg_add (a b : G) : ag.neg (ag.add a b) = ag.add (ag.neg a) (ag.neg b) := by
  have h : ag.add (ag.add a b) (ag.add (ag.neg a) (ag.neg b)) = ag.zero := by
    calc
      ag.add (ag.add a b) (ag.add (ag.neg a) (ag.neg b))
          = ag.add a (ag.add b (ag.add (ag.neg a) (ag.neg b))) := by rw [ag.add_assoc]
      _ = ag.add a (ag.add (ag.neg a) (ag.add b (ag.neg b))) := by
            rw [← ag.add_assoc b (ag.neg a) (ag.neg b), ag.add_comm b (ag.neg a), ag.add_assoc]
      _ = ag.add a (ag.add (ag.neg a) ag.zero) := by rw [ag.add_right_neg]
      _ = ag.add a (ag.neg a) := by rw [ag.add_zero]
      _ = ag.zero := ag.add_right_neg a
  have h2 := congrArg (ag.add (ag.neg (ag.add a b))) h
  rw [← ag.add_assoc, ag.add_left_neg, ag.zero_add, ag.add_zero] at h2
  exact h2.symm

theorem sub_add_sub (a b c d : G) :
    ag.sub (ag.add a b) (ag.add c d) = ag.add (ag.sub a c) (ag.sub b d) := by
  unfold sub
  rw [ag.neg_add]
  calc
    ag.add (ag.add a b) (ag.add (ag.neg c) (ag.neg d))
        = ag.add a (ag.add b (ag.add (ag.neg c) (ag.neg d))) := by rw [ag.add_assoc]
    _ = ag.add a (ag.add (ag.neg c) (ag.add b (ag.neg d))) := by
          rw [← ag.add_assoc b (ag.neg c) (ag.neg d), ag.add_comm b (ag.neg c), ag.add_assoc]
    _ = ag.add (ag.add a (ag.neg c)) (ag.add b (ag.neg d)) := by rw [← ag.add_assoc]

end AbGrp

/-- Finite sum in an abelian group A over Fin t. -/
def finSumG {A : Type} (ag : AbGrp A) : (t : Nat) -> (Fin t -> A) -> A
  | 0, _ => ag.zero
  | n + 1, f => ag.add (finSumG ag n (fun i => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

theorem finSumG_sub {A : Type} (ag : AbGrp A) (t : Nat) (f g : Fin t -> A) :
    ag.sub (finSumG ag t f) (finSumG ag t g) =
    finSumG ag t (fun j => ag.sub (f j) (g j)) := by
  induction t with
  | zero =>
    simp [finSumG, AbGrp.sub, ag.neg_zero, ag.zero_add]
  | succ n ih =>
    simp only [finSumG]
    rw [ag.sub_add_sub, ih (fun i => f i.castSucc) (fun i => g i.castSucc)]

/-- Update coordinate i of a Boolean vector x : Fin s -> Bool to value b. -/
def setBit {s : Nat} (x : Fin s -> Bool) (i : Fin s) (b : Bool) : Fin s -> Bool :=
  fun k => if k = i then b else x k

/-- Single-coordinate Boolean finite difference Delta_i P(x) = P(x[i:=true]) - P(x[i:=false]). -/
def boolDiff {s : Nat} {A : Type} (ag : AbGrp A) (i : Fin s) (P : (Fin s -> Bool) -> A) :
    (Fin s -> Bool) -> A :=
  fun x => ag.sub (P (setBit x i true)) (P (setBit x i false))

/-- Iterated Boolean finite difference along a list of coordinates. -/
def iterDiff {s : Nat} {A : Type} (ag : AbGrp A) :
    List (Fin s) -> ((Fin s -> Bool) -> A) -> (Fin s -> Bool) -> A
  | [], P => P
  | i :: rest, P => iterDiff ag rest (boolDiff ag i P)

/-- An additive Boolean shift map a : (Fin s -> Bool) -> G satisfies
    a(x[i:=true]) = a(x[i:=false]) + v_i for every coordinate i and every x. -/
def IsAdditiveShift {s : Nat} {G : Type} (gg : AbGrp G)
    (a : (Fin s -> Bool) -> G) (v : Fin s -> G) : Prop :=
  forall (x : Fin s -> Bool) (i : Fin s),
    a (setBit x i true) = gg.add (a (setBit x i false)) (v i)

/-- Helper: setting coordinate i to false commutes with setting coordinate j to b when j != i,
    and preserves additivity along EVERY coordinate j (with v' j = 0 if j = i, else v j)! -/
theorem isAdditiveShift_setBit_false {s : Nat} {G : Type} (gg : AbGrp G)
    (a : (Fin s -> Bool) -> G) (v : Fin s -> G) (hadd : IsAdditiveShift gg a v)
    (i : Fin s) :
    IsAdditiveShift gg (fun x => a (setBit x i false)) (fun j => if j = i then gg.zero else v j) := by
  intro x j
  by_cases hji : j = i
  · subst hji
    have heq1 : setBit (setBit x j true) j false = setBit x j false := by
      funext k; unfold setBit; by_cases hk : k = j <;> simp [hk]
    have heq2 : setBit (setBit x j false) j false = setBit x j false := by
      funext k; unfold setBit; by_cases hk : k = j <;> simp [hk]
    simp [heq1, heq2, gg.add_zero]
  · have hcommT : setBit (setBit x j true) i false = setBit (setBit x i false) j true := by
      funext k; unfold setBit
      by_cases hki : k = i
      · subst hki; simp [Ne.symm hji]
      · simp [hki]
    have hcommF : setBit (setBit x j false) i false = setBit (setBit x i false) j false := by
      funext k; unfold setBit
      by_cases hki : k = i
      · subst hki; simp [Ne.symm hji]
      · simp [hki]
    simp only [hji, ↓reduceIte]
    rw [hcommT, hcommF]
    exact hadd (setBit x i false) j

/-- Theorem 4 (Universal Abelian-Group G0_AFFINE Degree Barrier):
    If P(x) = sum_{j < t} F_j(R + a_j(x)) for ALL R : G and ALL x : Fin s -> Bool,
    where each a_j is an additive Boolean shift into G, then EVERY t-th Boolean finite
    difference of P vanishes identically in A (for arbitrary functions F_j : G -> A!). -/
theorem abelian_g0_affine_degree_barrier
    {s : Nat} {G A : Type} (gg : AbGrp G) (ag : AbGrp A)
    (t : Nat) :
    forall (F : Fin t -> G -> A)
      (a : Fin t -> (Fin s -> Bool) -> G)
      (v : Fin t -> Fin s -> G)
      (_hadd : forall j, IsAdditiveShift gg (a j) (v j))
      (P : (Fin s -> Bool) -> A)
      (_hprog : forall (R : G) (x : Fin s -> Bool),
        finSumG ag t (fun j => F j (gg.add R (a j x))) = P x)
      (coords : List (Fin s))
      (_hlen : coords.length = t)
      (x : Fin s -> Bool),
      iterDiff ag coords P x = ag.zero := by
  induction t with
  | zero =>
    intro F a v _hadd P hprog coords hlen x
    cases coords with
    | nil =>
      simp only [iterDiff]
      have h0 := hprog gg.zero x
      simp [finSumG] at h0
      exact h0.symm
    | cons _ _ =>
      simp at hlen
  | succ n ih =>
    intro F a v hadd P hprog coords hlen x
    cases coords with
    | nil => simp at hlen
    | cons i rest =>
      simp only [iterDiff]
      have hlen_rest : rest.length = n := by simpa using hlen
      let last : Fin (n + 1) := ⟨n, Nat.lt_succ_self n⟩
      let shiftLast : G := v last i
      -- Key cancellation: evaluate P(x[i:=true]) at R' = R - shiftLast and P(x[i:=false]) at R!
      let F' : Fin n -> G -> A := fun j u =>
        ag.sub (F j.castSucc (gg.add u (gg.sub (v j.castSucc i) shiftLast))) (F j.castSucc u)
      let a' : Fin n -> (Fin s -> Bool) -> G := fun j y => a j.castSucc (setBit y i false)
      let v' : Fin n -> Fin s -> G := fun j k => if k = i then gg.zero else v j.castSucc k
      have hadd' : forall j : Fin n, IsAdditiveShift gg (a' j) (v' j) :=
        fun j => isAdditiveShift_setBit_false gg (a j.castSucc) (v j.castSucc) (hadd j.castSucc) i
      have hprog' : forall (R : G) (y : Fin s -> Bool),
          finSumG ag n (fun j => F' j (gg.add R (a' j y))) = boolDiff ag i P y := by
        intro R y
        have hT := hprog (gg.sub R shiftLast) (setBit y i true)
        have hF := hprog R (setBit y i false)
        unfold boolDiff
        rw [← hT, ← hF]
        simp only [finSumG]
        rw [ag.sub_add_sub, finSumG_sub]
        -- Last term cancels identically!
        have hlast_arg : gg.add (gg.sub R shiftLast) (a last (setBit y i true)) =
            gg.add R (a last (setBit y i false)) := by
          rw [hadd last y i]
          unfold AbGrp.sub
          calc
            gg.add (gg.add R (gg.neg shiftLast)) (gg.add (a last (setBit y i false)) shiftLast)
                = gg.add R (gg.add (gg.neg shiftLast) (gg.add shiftLast (a last (setBit y i false)))) := by
                    rw [gg.add_assoc, gg.add_comm (a last (setBit y i false)) shiftLast]
            _ = gg.add R (gg.add (gg.add (gg.neg shiftLast) shiftLast) (a last (setBit y i false))) := by
                  rw [← gg.add_assoc (gg.neg shiftLast)]
            _ = gg.add R (a last (setBit y i false)) := by
                  rw [gg.add_left_neg, gg.zero_add]
        rw [hlast_arg, ag.sub_self, ag.add_zero]
        -- Match remaining n terms
        have hterms : forall j : Fin n,
            ag.sub (F j.castSucc (gg.add (gg.sub R shiftLast) (a j.castSucc (setBit y i true))))
                   (F j.castSucc (gg.add R (a j.castSucc (setBit y i false)))) =
            F' j (gg.add R (a' j y)) := by
          intro j
          dsimp only [F', a']
          congr 2
          rw [hadd j.castSucc y i]
          unfold AbGrp.sub
          calc
            gg.add (gg.add R (gg.neg shiftLast)) (gg.add (a j.castSucc (setBit y i false)) (v j.castSucc i))
                = gg.add R (gg.add (gg.neg shiftLast) (gg.add (a j.castSucc (setBit y i false)) (v j.castSucc i))) := by
                    rw [gg.add_assoc]
            _ = gg.add R (gg.add (a j.castSucc (setBit y i false)) (gg.add (v j.castSucc i) (gg.neg shiftLast))) := by
                  rw [← gg.add_assoc (gg.neg shiftLast), gg.add_comm (gg.neg shiftLast) (a j.castSucc (setBit y i false)),
                      gg.add_assoc, gg.add_comm (gg.neg shiftLast) (v j.castSucc i)]
            _ = gg.add (gg.add R (a j.castSucc (setBit y i false))) (gg.add (v j.castSucc i) (gg.neg shiftLast)) := by
                  rw [← gg.add_assoc]
        -- Congruence over finSumG
        have hcongr : forall (m : Nat) (f1 f2 : Fin m -> A),
            (forall k, f1 k = f2 k) -> finSumG ag m f1 = finSumG ag m f2 := by
          intro m
          induction m with
          | zero => intro _ _ _; rfl
          | succ k ihk =>
            intro f1 f2 heq
            simp only [finSumG]
            rw [ihk (fun q => f1 q.castSucc) (fun q => f2 q.castSucc) (fun q => heq q.castSucc), heq]
        exact (hcongr n _ _ hterms).symm
      exact ih F' a' v' hadd' (boolDiff ag i P) hprog' rest hlen_rest x

/-- AND_3 on Fin 3 -> Bool valued in A (zero or one). -/
def and3Val {A : Type} (ag : AbGrp A) (one : A) (x : Fin 3 -> Bool) : A :=
  if x ⟨0, by omega⟩ && x ⟨1, by omega⟩ && x ⟨2, by omega⟩ then one else ag.zero

/-- Exact 3rd Boolean finite difference of AND_3 equals `one`. -/
theorem iterDiff_and3 {A : Type} (ag : AbGrp A) (one : A) :
    iterDiff ag [⟨0, by omega⟩, ⟨1, by omega⟩, ⟨2, by omega⟩] (and3Val ag one) (fun _ => false) = one := by
  simp only [iterDiff, boolDiff, and3Val, setBit, AbGrp.sub,
             show (⟨1, by omega⟩ : Fin 3) ≠ ⟨0, by omega⟩ by decide,
             show (⟨2, by omega⟩ : Fin 3) ≠ ⟨0, by omega⟩ by decide,
             show (⟨2, by omega⟩ : Fin 3) ≠ ⟨1, by omega⟩ by decide,
             ↓reduceIte, Bool.and_false, Bool.and_true, Bool.false_eq_true]
  rw [ag.neg_zero, ag.zero_add, ag.add_zero, ag.zero_add, ag.neg_zero, ag.add_zero, ag.neg_zero, ag.add_zero]

/-- Corollary 4a: NO t = 3 G0_AFFINE passive catalytic program over ANY abelian group G
    (Z_6^h, Z_4^h, Z_8^h, Z_10^h, Z_12^h, F_2^h, F_3^h, ...) can compute AND_3 in ANY
    nontrivial output group A (one != zero). -/
theorem abelian_g0_t3_no_and3
    {G A : Type} (gg : AbGrp G) (ag : AbGrp A) (one : A) (hone : one ≠ ag.zero)
    (F : Fin 3 -> G -> A)
    (a : Fin 3 -> (Fin 3 -> Bool) -> G)
    (v : Fin 3 -> Fin 3 -> G)
    (hadd : forall j, IsAdditiveShift gg (a j) (v j))
    (hprog : forall (R : G) (x : Fin 3 -> Bool),
      finSumG ag 3 (fun j => F j (gg.add R (a j x))) = and3Val ag one x) :
    False := by
  have hz := abelian_g0_affine_degree_barrier gg ag 3 F a v hadd (and3Val ag one) hprog
    [⟨0, by omega⟩, ⟨1, by omega⟩, ⟨2, by omega⟩] rfl (fun _ => false)
  rw [iterDiff_and3 ag one] at hz
  exact hone hz

/-- Theorem 4b (2-Block (3, 3) Abelian G0_AFFINE Barrier for AND_{2,2}):
    Suppose a 2-block G0_AFFINE program over ANY abelian group G computes P(y0, y1, z0, z1)
    as a sum of 6 passive terms grouped into 3 Y-shifts A0, A1, A2 (where A2 appears on
    at most 2 terms, say with Z-shifts B_p and B_q; by pigeonhole on any 6-edge walk with
    3 Y-vertices, at least one Y-vertex has degree <= 2!).
    Then Delta_{y0} Delta_{y1} Delta_{z0} Delta_{z1} P = 0 identically!
    Hence AND_{2,2} is UNCONDITIONALLY impossible at (3, 3) in G0_AFFINE over EVERY abelian group! -/
theorem abelian_2block_t33_barrier
    {G A : Type} (gg : AbGrp G) (ag : AbGrp A)
    -- 3 groups of Y-shifts: H0(R + a0(y), z), H1(R + a1(y), z), and the <= 2 terms on a2(y):
    -- F_p(R + a2(y) + bp(z)) + F_q(R + a2(y) + bq(z))
    (H0 H1 : G -> (Fin 4 -> Bool) -> A)
    (Fp Fq : G -> A)
    (a0 a1 a2 bp bq : (Fin 4 -> Bool) -> G)
    (va0 va1 va2 vbp vbq : Fin 4 -> G)
    (ha0 : IsAdditiveShift gg a0 va0)
    (ha1 : IsAdditiveShift gg a1 va1)
    (ha2 : IsAdditiveShift gg a2 va2)
    (hbp : IsAdditiveShift gg bp vbp)
    (hbq : IsAdditiveShift gg bq vbq)
    -- H0, H1 depend only on z (coords 2, 3), not y (coords 0, 1)
    (hH0_indep : forall (r : G) (x : Fin 4 -> Bool) (i : Fin 4) (b : Bool),
      i.val < 2 -> H0 r (setBit x i b) = H0 r x)
    (hH1_indep : forall (r : G) (x : Fin 4 -> Bool) (i : Fin 4) (b : Bool),
      i.val < 2 -> H1 r (setBit x i b) = H1 r x)
    -- a0, a1, a2 depend only on y (coords 0, 1); bp, bq depend only on z (coords 2, 3)
    (ha2_z : forall (x : Fin 4 -> Bool) (i : Fin 4) (b : Bool),
      i.val >= 2 -> a2 (setBit x i b) = a2 x)
    (hbp_y : forall (x : Fin 4 -> Bool) (i : Fin 4) (b : Bool),
      i.val < 2 -> bp (setBit x i b) = bp x)
    (hbq_y : forall (x : Fin 4 -> Bool) (i : Fin 4) (b : Bool),
      i.val < 2 -> bq (setBit x i b) = bq x)
    (P : (Fin 4 -> Bool) -> A)
    (hprog : forall (R : G) (x : Fin 4 -> Bool),
      ag.add (ag.add (H0 (gg.add R (a0 x)) x) (H1 (gg.add R (a1 x)) x))
             (ag.add (Fp (gg.add R (gg.add (a2 x) (bp x))))
                     (Fq (gg.add R (gg.add (a2 x) (bq x))))) = P x) :
    forall x : Fin 4 -> Bool,
      iterDiff ag [⟨0, by omega⟩, ⟨1, by omega⟩, ⟨2, by omega⟩, ⟨3, by omega⟩] P x = ag.zero := by
  intro x
  let i0 : Fin 4 := ⟨0, by omega⟩
  let i1 : Fin 4 := ⟨1, by omega⟩
  let i2 : Fin 4 := ⟨2, by omega⟩
  let i3 : Fin 4 := ⟨3, by omega⟩
  -- Step 1: Delta_{i0} cancels H0 by shifting R -> R - va0(i0)!
  let H1' : G -> (Fin 4 -> Bool) -> A := fun u y =>
    ag.sub (H1 (gg.add u (gg.sub (va1 i0) (va0 i0))) y) (H1 u y)
  let Fp' : G -> A := fun u =>
    ag.sub (Fp (gg.add u (gg.sub (va2 i0) (va0 i0)))) (Fp u)
  let Fq' : G -> A := fun u =>
    ag.sub (Fq (gg.add u (gg.sub (va2 i0) (va0 i0)))) (Fq u)
  let P1 := boolDiff ag i0 P
  have h1 : forall (R : G) (y : Fin 4 -> Bool),
      ag.add (H1' (gg.add R (a1 (setBit y i0 false))) y)
             (ag.add (Fp' (gg.add R (gg.add (a2 (setBit y i0 false)) (bp y))))
                     (Fq' (gg.add R (gg.add (a2 (setBit y i0 false)) (bq y))))) = P1 y := by
    intro R y
    have hT := hprog (gg.sub R (va0 i0)) (setBit y i0 true)
    have hF := hprog R (setBit y i0 false)
    dsimp only [P1, boolDiff]
    rw [← hT, ← hF]
    rw [ag.sub_add_sub, ag.sub_add_sub, ag.sub_add_sub]
    -- H0 cancels!
    have h0_arg : gg.add (gg.sub R (va0 i0)) (a0 (setBit y i0 true)) =
        gg.add R (a0 (setBit y i0 false)) := by
      rw [ha0 y i0]; unfold AbGrp.sub
      rw [gg.add_assoc, gg.add_comm (a0 (setBit y i0 false)), ← gg.add_assoc (gg.neg (va0 i0)),
          gg.add_left_neg, gg.zero_add]
    rw [hH0_indep _ y i0 true (by decide), hH0_indep _ y i0 false (by decide), h0_arg, ag.sub_self, ag.zero_add]
    -- H1' term
    have h1_arg : gg.add (gg.sub R (va0 i0)) (a1 (setBit y i0 true)) =
        gg.add (gg.add R (a1 (setBit y i0 false))) (gg.sub (va1 i0) (va0 i0)) := by
      rw [ha1 y i0]; unfold AbGrp.sub
      rw [gg.add_assoc, ← gg.add_assoc (gg.neg (va0 i0)), gg.add_comm (gg.neg (va0 i0)) (a1 _),
          gg.add_assoc, gg.add_comm (gg.neg (va0 i0)) (va1 i0), ← gg.add_assoc]
    rw [hH1_indep _ y i0 true (by decide), hH1_indep _ y i0 false (by decide), h1_arg]
    -- Fp' and Fq' terms
    have hp_argT : gg.add (gg.sub R (va0 i0)) (gg.add (a2 (setBit y i0 true)) (bp (setBit y i0 true))) =
        gg.add (gg.add R (gg.add (a2 (setBit y i0 false)) (bp y))) (gg.sub (va2 i0) (va0 i0)) := by
      rw [ha2 y i0, hbp_y y i0 true (by decide)]; unfold AbGrp.sub
      calc
        gg.add (gg.add R (gg.neg (va0 i0))) (gg.add (gg.add (a2 (setBit y i0 false)) (va2 i0)) (bp y))
            = gg.add R (gg.add (gg.neg (va0 i0)) (gg.add (a2 (setBit y i0 false)) (gg.add (va2 i0) (bp y)))) := by
                rw [gg.add_assoc, gg.add_assoc]
        _ = gg.add R (gg.add (a2 (setBit y i0 false)) (gg.add (gg.neg (va0 i0)) (gg.add (bp y) (va2 i0)))) := by
              rw [← gg.add_assoc (gg.neg (va0 i0)), gg.add_comm (gg.neg (va0 i0)) (a2 _),
                  gg.add_assoc, gg.add_comm (va2 i0) (bp y)]
        _ = gg.add R (gg.add (a2 (setBit y i0 false)) (gg.add (bp y) (gg.add (va2 i0) (gg.neg (va0 i0))))) := by
              rw [← gg.add_assoc (gg.neg (va0 i0)), gg.add_comm (gg.neg (va0 i0)) (bp y),
                  gg.add_assoc, gg.add_comm (gg.neg (va0 i0)) (va2 i0)]
        _ = gg.add (gg.add R (gg.add (a2 (setBit y i0 false)) (bp y))) (gg.add (va2 i0) (gg.neg (va0 i0))) := by
              rw [← gg.add_assoc (a2 _), ← gg.add_assoc R]
    have hq_argT : gg.add (gg.sub R (va0 i0)) (gg.add (a2 (setBit y i0 true)) (bq (setBit y i0 true))) =
        gg.add (gg.add R (gg.add (a2 (setBit y i0 false)) (bq y))) (gg.sub (va2 i0) (va0 i0)) := by
      rw [ha2 y i0, hbq_y y i0 true (by decide)]; unfold AbGrp.sub
      calc
        gg.add (gg.add R (gg.neg (va0 i0))) (gg.add (gg.add (a2 (setBit y i0 false)) (va2 i0)) (bq y))
            = gg.add R (gg.add (gg.neg (va0 i0)) (gg.add (a2 (setBit y i0 false)) (gg.add (va2 i0) (bq y)))) := by
                rw [gg.add_assoc, gg.add_assoc]
        _ = gg.add R (gg.add (a2 (setBit y i0 false)) (gg.add (gg.neg (va0 i0)) (gg.add (bq y) (va2 i0)))) := by
              rw [← gg.add_assoc (gg.neg (va0 i0)), gg.add_comm (gg.neg (va0 i0)) (a2 _),
                  gg.add_assoc, gg.add_comm (va2 i0) (bq y)]
        _ = gg.add R (gg.add (a2 (setBit y i0 false)) (gg.add (bq y) (gg.add (va2 i0) (gg.neg (va0 i0))))) := by
              rw [← gg.add_assoc (gg.neg (va0 i0)), gg.add_comm (gg.neg (va0 i0)) (bq y),
                  gg.add_assoc, gg.add_comm (gg.neg (va0 i0)) (va2 i0)]
        _ = gg.add (gg.add R (gg.add (a2 (setBit y i0 false)) (bq y))) (gg.add (va2 i0) (gg.neg (va0 i0))) := by
              rw [← gg.add_assoc (a2 _), ← gg.add_assoc R]
    rw [hp_argT, hq_argT, hbp_y y i0 false (by decide), hbq_y y i0 false (by decide)]
  -- Step 2: Delta_{i1} cancels H1' by shifting R -> R - va1(i1), leaving ONLY 2 terms (Fp'', Fq'')!
  let Fp'' : G -> A := fun u =>
    ag.sub (Fp' (gg.add u (gg.sub (va2 i1) (va1 i1)))) (Fp' u)
  let Fq'' : G -> A := fun u =>
    ag.sub (Fq' (gg.add u (gg.sub (va2 i1) (va1 i1)))) (Fq' u)
  let P2 := boolDiff ag i1 P1
  have h2 : forall (R : G) (y : Fin 4 -> Bool),
      ag.add (Fp'' (gg.add R (bp y))) (Fq'' (gg.add R (bq y))) = P2 y := by
    intro R y
    -- Evaluate h1 at R_base := R - a2(setBit (setBit y i1 false) i0 false)!
    let base : G := gg.sub R (a2 (setBit (setBit y i1 false) i0 false))
    have hT := h1 (gg.sub base (va1 i1)) (setBit y i1 true)
    have hF := h1 base (setBit y i1 false)
    dsimp only [P2, boolDiff]
    rw [← hT, ← hF, ag.sub_add_sub, ag.sub_add_sub]
    have ha1_step : a1 (setBit (setBit y i1 true) i0 false) =
        gg.add (a1 (setBit (setBit y i1 false) i0 false)) (va1 i1) := by
      have := isAdditiveShift_setBit_false gg a1 va1 ha1 i0 y i1
      simp only [show i1 ≠ i0 by decide, ↓reduceIte] at this
      exact this
    have ha2_step : a2 (setBit (setBit y i1 true) i0 false) =
        gg.add (a2 (setBit (setBit y i1 false) i0 false)) (va2 i1) := by
      have := isAdditiveShift_setBit_false gg a2 va2 ha2 i0 y i1
      simp only [show i1 ≠ i0 by decide, ↓reduceIte] at this
      exact this
    have hH1'_ind : forall (r : G) (b : Bool), H1' r (setBit y i1 b) = H1' r y := by
      intro r b
      dsimp only [H1']
      rw [hH1_indep _ y i1 b (by decide), hH1_indep _ y i1 b (by decide)]
    have h1_canc : gg.add (gg.sub base (va1 i1)) (a1 (setBit (setBit y i1 true) i0 false)) =
        gg.add base (a1 (setBit (setBit y i1 false) i0 false)) := by
      rw [ha1_step]; unfold AbGrp.sub
      rw [gg.add_assoc, gg.add_comm (a1 _), ← gg.add_assoc (gg.neg (va1 i1)),
          gg.add_left_neg, gg.zero_add]
    rw [hH1'_ind _ true, hH1'_ind _ false, h1_canc, ag.sub_self, ag.zero_add]
    -- Simplify base + a2(...) = R!
    have hbase_a2 : gg.add base (a2 (setBit (setBit y i1 false) i0 false)) = R := by
      dsimp only [base]; unfold AbGrp.sub
      rw [gg.add_assoc, gg.add_left_neg, gg.add_zero]
    have hpF : gg.add base (gg.add (a2 (setBit (setBit y i1 false) i0 false)) (bp (setBit y i1 false))) =
        gg.add R (bp y) := by
      rw [hbp_y y i1 false (by decide), ← gg.add_assoc, hbase_a2]
    have hqF : gg.add base (gg.add (a2 (setBit (setBit y i1 false) i0 false)) (bq (setBit y i1 false))) =
        gg.add R (bq y) := by
      rw [hbq_y y i1 false (by decide), ← gg.add_assoc, hbase_a2]
    have hreord : forall (u w c d e : G),
        gg.add (gg.add u w) (gg.add (gg.add c d) e) =
        gg.add (gg.add (gg.add u c) e) (gg.add d w) := by
      intro u w c d e
      calc
        gg.add (gg.add u w) (gg.add (gg.add c d) e)
            = gg.add u (gg.add w (gg.add c (gg.add d e))) := by rw [gg.add_assoc, gg.add_assoc c]
        _ = gg.add u (gg.add c (gg.add w (gg.add d e))) := by
              rw [← gg.add_assoc w c, gg.add_comm w c, gg.add_assoc c]
        _ = gg.add (gg.add u c) (gg.add (gg.add d e) w) := by
              rw [← gg.add_assoc u c, gg.add_comm w (gg.add d e)]
        _ = gg.add (gg.add u c) (gg.add e (gg.add d w)) := by
              rw [gg.add_comm d e, gg.add_assoc e d w]
        _ = gg.add (gg.add (gg.add u c) e) (gg.add d w) := by
              rw [← gg.add_assoc (gg.add u c) e]
    have hpT : gg.add (gg.sub base (va1 i1)) (gg.add (a2 (setBit (setBit y i1 true) i0 false)) (bp (setBit y i1 true))) =
        gg.add (gg.add R (bp y)) (gg.sub (va2 i1) (va1 i1)) := by
      rw [ha2_step, hbp_y y i1 true (by decide)]; unfold AbGrp.sub
      rw [hreord, hbase_a2]
    have hqT : gg.add (gg.sub base (va1 i1)) (gg.add (a2 (setBit (setBit y i1 true) i0 false)) (bq (setBit y i1 true))) =
        gg.add (gg.add R (bq y)) (gg.sub (va2 i1) (va1 i1)) := by
      rw [ha2_step, hbq_y y i1 true (by decide)]; unfold AbGrp.sub
      rw [hreord, hbase_a2]
    rw [hpT, hpF, hqT, hqF]
  -- Step 3: P2 is now a 2-term G0_AFFINE sum Fp''(R + bp(y)) + Fq''(R + bq(y))!
  -- Apply Theorem 4 with t = 2 on coords [i2, i3]!
  let F2 : Fin 2 -> G -> A := fun j => match j.val with | 0 => Fp'' | _ => Fq''
  let a2_fin : Fin 2 -> (Fin 4 -> Bool) -> G := fun j => match j.val with | 0 => bp | _ => bq
  let v2_fin : Fin 2 -> Fin 4 -> G := fun j => match j.val with | 0 => vbp | _ => vbq
  have hadd2 : forall j : Fin 2, IsAdditiveShift gg (a2_fin j) (v2_fin j) := by
    intro j
    rcases j with ⟨jv, hjl⟩
    match jv with
    | 0 => exact hbp
    | 1 => exact hbq
  have hprog2 : forall (R : G) (y : Fin 4 -> Bool),
      finSumG ag 2 (fun j => F2 j (gg.add R (a2_fin j y))) = P2 y := by
    intro R y
    simp only [finSumG, F2, a2_fin, Fin.castSucc, ag.zero_add]
    exact h2 R y
  -- Note iterDiff [i0, i1, i2, i3] P = iterDiff [i2, i3] P2!
  have _unused := ha2_z
  exact abelian_g0_affine_degree_barrier gg ag 2 F2 a2_fin v2_fin hadd2 P2 hprog2 [i2, i3] rfl x

end CatalyticZ6
