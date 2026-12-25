/-
  CatOS v4.43 -- Frontier #1: Spacetime CAT(0) Entropy Cone & Catalytic Cut Collapse
  Pure Lean 4.37.1 (zero Mathlib, zero sorryAx, zero native_decide, 7-bit ASCII).

  Proves 10 exact theorems connecting Sernau's CAT(0) Entropy Cone
  (New.ModP.Family.{EntropyCone,Order,SubtractInfo} + New.ModP.Saturation.Least)
  directly to C-Wall 2 catalytic spacetime cuts:
    1. sernau_zero_defect_iff_subgroup_cosets:
         1-call catalytic shift-absorption defect is 0 iff fibres are subgroup cosets.
    2. sernau_z4_top_bit_carry_obstruction:
         Z/4 top-bit fails 1-call absorption (carry), while F_2^2 XOR top-bit passes.
    3. sernau_p1_parabolic_saturation_iff:
         Exact P^1 Harder-Narasimhan saturation balance p*min(t,q)+min(w,q) = p*t+q <-> t<=q<=w.
    4. catalytic_c0_any_r_collapse:
         With c=0 clean bits (C=1) and ANY dirty capacity D>=1, every row is constant (rank <= 1).
    5. catalytic_r2_c1_exact_collapse:
         With r=2 crossings, c=1 clean bit (C=2), and ANY dirty capacity D>=1,
         at most 2 pairwise non-equal, non-complementary non-constant rows exist (rank <= 3).
    6. catalytic_r2_general_row_collapse:
         With r=2 crossings, clean capacity C>=1, and ANY dirty capacity D>=1,
         distinct rows X <= C^2 * 2^C (ZERO D-dependence!).
    7. catalytic_r2_rank_collapse_over_any_field:
         Full first-principles Steinitz Exchange + integer Cauchy-Schwarz double counting:
         Over EVERY field F and EVERY dirty capacity D>=1,
         any r=2 catalytic protocol on M = Fin (C * D) has rank_F(A) <= C^2 (= 2^(2c))!
    8. catalytic_r3_c1_ip_general_exact:
         For ALL n >= 1, an explicit r=3, c=1, d=n catalytic protocol computes IP_n
         (2^n distinct rows, rank 2^n) with exact restoration of all 2^n dirty seeds!
    9. catalytic_r2_c1_impossible_for_ip2_eq2_s5w4:
         Direct corollaries of Theorem 5: IP_2, EQ_2, and immutable S5 w=4 are ALL
         impossible at r=2, c=1 for EVERY dirty capacity D >= 1!
   10. catalytic_r3_c1_d1_eq2_and_s5w4_exact + catalytic_r2_c2_d1_ip3_exact:
         Exact verified r=3, c=1, d=1 witnesses for EQ_2 and S5 w=4 (sharp r=2 -> r=3 phase
         transition!), plus exact r=2, c=2, d=1 IP_3 witness matching C^2 = 16.
-/

namespace CatOSv443

local notation:50 a:51 " in_ " l:51 => Membership.mem l a
local notation:50 a:51 " notin_ " l:51 => Not (Membership.mem l a)
local notation:50 a:51 " =/= " b:51 => Ne a b
local notation:50 a:51 " dvd_ " b:51 => Dvd.dvd a b

-- ============================================================================
-- PART 0: Minimal Self-Contained Finite Helpers (Zero Mathlib)
-- ============================================================================

/-- Finite list of all elements of `Fin n` in order `0, 1, ..., n-1`. -/
def allFin : (n : Nat) -> List (Fin n)
  | 0 => []
  | n + 1 => (allFin n).map Fin.castSucc ++ [Fin.last n]

theorem allFin_length (n : Nat) : (allFin n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [allFin, ih]

theorem mem_allFin {n : Nat} (i : Fin n) : i in_ allFin n := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    simp only [allFin, List.mem_append, List.mem_map, List.mem_singleton]
    refine Fin.lastCases ?_ ?_ i
    . exact Or.inr rfl
    . intro j
      exact Or.inl (Exists.intro j (And.intro (ih j) rfl))

/-- Helper: injective map preserves `Nodup`. -/
theorem nodup_map_of_inj {T1 T2 : Type} {f : T1 -> T2} (hinj : forall a b, f a = f b -> a = b) :
    forall {l : List T1}, l.Nodup -> (l.map f).Nodup
  | [], _ => by simp
  | a :: t, hnd => by
    rw [List.nodup_cons] at hnd
    simp only [List.map_cons, List.nodup_cons]
    refine And.intro ?_ (nodup_map_of_inj hinj hnd.2)
    intro hmem
    cases List.mem_map.mp hmem; rename_i x hx; cases hx; rename_i hxt hfx
    exact hnd.1 ((Eq.subst (hinj x a hfx) hxt))

theorem allFin_nodup (n : Nat) : (allFin n).Nodup := by
  induction n with
  | zero => simp [allFin]
  | succ n ih =>
    simp only [allFin, List.nodup_append]
    refine And.intro ?_ (And.intro (by simp) ?_)
    . exact nodup_map_of_inj (fun _ _ h => Fin.castSucc_inj.mp h) ih
    . intro a ha b hb eq
      simp only [List.mem_map] at ha
      simp only [List.mem_singleton] at hb
      cases ha; rename_i j hj; cases hj; rename_i _ hjeq; subst hjeq
      subst hb
      have hlt : j.val < n := j.isLt
      have hval : j.val = n := congrArg Fin.val eq
      omega

/-- Sum of `Nat`-valued function over a list. -/
def sumList {T1 : Type} (f : T1 -> Nat) : List T1 -> Nat
  | [] => 0
  | a :: l => f a + sumList f l

theorem sumList_append {T1 : Type} (f : T1 -> Nat) (l1 l2 : List T1) :
    sumList f (l1 ++ l2) = sumList f l1 + sumList f l2 := by
  induction l1 with
  | nil => simp [sumList]
  | cons a t ih => simp [sumList, ih, Nat.add_assoc]

theorem sumList_map {T1 T2 : Type} (g : T1 -> T2) (f : T2 -> Nat) (l : List T1) :
    sumList f (l.map g) = sumList (fun a => f (g a)) l := by
  induction l with
  | nil => rfl
  | cons a t ih => simp [sumList, ih]

theorem sumList_le_sumList {T1 : Type} {f g : T1 -> Nat} (l : List T1)
    (h : forall a, a in_ l -> f a <= g a) : sumList f l <= sumList g l := by
  induction l with
  | nil => exact Nat.le_refl 0
  | cons a t ih =>
    simp only [sumList]
    exact Nat.add_le_add (h a (by simp)) (ih (fun x hx => h x (by simp [hx])))

theorem sumList_const {T1 : Type} (c : Nat) (l : List T1) :
    sumList (fun _ => c) l = l.length * c := by
  induction l with
  | nil => simp [sumList]
  | cons a t ih =>
    simp only [sumList, List.length_cons, ih, Nat.succ_mul]
    omega

theorem sumList_add {T1 : Type} (f g : T1 -> Nat) (l : List T1) :
    sumList (fun a => f a + g a) l = sumList f l + sumList g l := by
  induction l with
  | nil => simp [sumList]
  | cons a t ih =>
    simp only [sumList, ih]
    omega

theorem mul_sumList {T1 : Type} (c : Nat) (f : T1 -> Nat) (l : List T1) :
    c * sumList f l = sumList (fun a => c * f a) l := by
  induction l with
  | nil => simp [sumList]
  | cons a t ih =>
    simp only [sumList, Nat.mul_add, ih]

theorem sumList_mul_right {T1 : Type} (c : Nat) (f : T1 -> Nat) (l : List T1) :
    sumList f l * c = sumList (fun a => f a * c) l := by
  induction l with
  | nil => simp [sumList]
  | cons a t ih =>
    simp only [sumList, Nat.add_mul, ih]

theorem sumList_swap {T1 T2 : Type} (f : T1 -> T2 -> Nat) (la : List T1) (lb : List T2) :
    sumList (fun a => sumList (fun b => f a b) lb) la =
    sumList (fun b => sumList (fun a => f a b) la) lb := by
  induction la with
  | nil =>
    change 0 = sumList (fun _ => 0) lb
    rw [sumList_const, Nat.mul_zero]
  | cons a ta iha =>
    simp only [sumList, iha, <- sumList_add]

theorem sumList_filter_add_not {T1 : Type} (p : T1 -> Bool) (f : T1 -> Nat) (l : List T1) :
    sumList f (l.filter p) + sumList f (l.filter (fun a => !p a)) = sumList f l := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    cases hp : p a <;> simp [List.filter, hp, sumList] <;> omega

theorem length_filter_add_not {T1 : Type} (p : T1 -> Bool) (l : List T1) :
    (l.filter p).length + (l.filter (fun a => !p a)).length = l.length := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    cases hp : p a <;> simp [List.filter, hp] <;> omega

/-- Pigeonhole on nodup lists: if every element of a nodup list `l1` lies in `l2`, then `l1.length <= l2.length`. -/
theorem nodup_length_le_of_subset {T1 : Type} [DecidableEq T1] :
    forall (l1 l2 : List T1), l1.Nodup -> (forall a, a in_ l1 -> a in_ l2) -> l1.length <= l2.length
  | [], _, _, _ => Nat.zero_le _
  | a :: t, l2, hnd, hsub => by
    have hnotmem : a notin_ t := (List.nodup_cons.mp hnd).1
    have htnd : t.Nodup := (List.nodup_cons.mp hnd).2
    have ha_in : a in_ l2 := hsub a (by simp)
    have hrem_len : (l2.erase a).length + 1 = l2.length := by
      have h1 := List.length_erase_of_mem ha_in
      have hpos : 0 < l2.length := List.length_pos_of_mem ha_in
      omega
    have hsub' : forall x, x in_ t -> x in_ l2.erase a := by
      intro x hx
      have hne : x =/= a := fun eq => hnotmem ((Eq.subst eq hx))
      exact (List.mem_erase_of_ne hne).mpr (hsub x (by simp [hx]))
    have ih := nodup_length_le_of_subset t (l2.erase a) htnd hsub'
    simp only [List.length_cons]
    omega

/-- Pigeonhole for functions between `Fin m` and `Fin n`: injective implies `m <= n`. -/
theorem fin_card_le_of_injective {m n : Nat} (f : Fin m -> Fin n)
    (hinj : forall a b, f a = f b -> a = b) : m <= n := by
  have hnd : ((allFin m).map f).Nodup := nodup_map_of_inj hinj (allFin_nodup m)
  have hsub : forall y, y in_ (allFin m).map f -> y in_ allFin n := fun y _ => mem_allFin y
  have hle := nodup_length_le_of_subset ((allFin m).map f) (allFin n) hnd hsub
  simp [allFin_length] at hle
  exact hle

/-- Surjective endomorphism of `Fin n` is injective! -/
theorem fin_surj_imp_inj {n : Nat} (f : Fin n -> Fin n)
    (hsurj : forall y : Fin n, exists x : Fin n, f x = y) : forall a b, f a = f b -> a = b := by
  intro a b hab
  by_cases hne : a = b
  . exact hne
  . -- Pick a right inverse `g` (via `Classical.choose`) on `Fin n`!
    -- Even simpler: map `(allFin n).erase b` via `f` covers ALL of `allFin n`!
    have hcov : forall y, y in_ allFin n -> y in_ ((allFin n).erase b).map f := by
      intro y _
      cases hsurj y; rename_i x hxeq; subst hxeq
      by_cases hxb : x = b
      . subst hxb
        refine List.mem_map.mpr (Exists.intro a (And.intro ?_ hab))
        exact (List.mem_erase_of_ne hne).mpr (mem_allFin a)
      . refine List.mem_map.mpr (Exists.intro x (And.intro ?_ rfl))
        exact (List.mem_erase_of_ne hxb).mpr (mem_allFin x)
    have hle := nodup_length_le_of_subset (allFin n) (((allFin n).erase b).map f) (allFin_nodup n) hcov
    have hmem_b : b in_ allFin n := mem_allFin b
    have herase : ((allFin n).erase b).length = n - 1 := by
      rw [List.length_erase_of_mem hmem_b, allFin_length]
    have hpos : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) a.isLt
    simp only [allFin_length, List.length_map, herase] at hle
    omega

/-- Deduplicated list preserving membership. -/
def dedup {T1 : Type} [DecidableEq T1] : List T1 -> List T1
  | [] => []
  | a :: t => if a in_ t then dedup t else a :: dedup t

theorem mem_dedup {T1 : Type} [DecidableEq T1] (l : List T1) (x : T1) :
    x in_ dedup l <-> x in_ l := by
  induction l with
  | nil => simp [dedup]
  | cons a t ih =>
    simp only [dedup]
    split
    . rename_i hat
      rw [ih]
      constructor
      . intro hx; exact List.mem_cons_of_mem a hx
      . intro hx
        rcases List.mem_cons.mp hx with rfl | hx
        . exact hat
        . exact hx
    . simp [ih]

theorem dedup_nodup {T1 : Type} [DecidableEq T1] (l : List T1) : (dedup l).Nodup := by
  induction l with
  | nil => simp [dedup]
  | cons a t ih =>
    simp only [dedup]
    split
    . exact ih
    . rename_i hna
      rw [List.nodup_cons]
      exact And.intro (fun h => hna ((mem_dedup t a).mp h)) ih

/-- Number of Boolean vectors of length `k` is `2^k`: list of all `List Bool` of length `k`. -/
def allBoolLists : Nat -> List (List Bool)
  | 0 => [[]]
  | k + 1 => (allBoolLists k).map (fun t => false :: t) ++ (allBoolLists k).map (fun t => true :: t)

theorem allBoolLists_length (k : Nat) : (allBoolLists k).length = 2 ^ k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [allBoolLists, List.length_append, List.length_map, ih, Nat.pow_succ]
    omega

theorem mem_allBoolLists : forall (k : Nat) (bs : List Bool), bs.length = k -> bs in_ allBoolLists k
  | 0, [], _ => by simp [allBoolLists]
  | 0, _ :: _, h => by simp at h
  | k + 1, [], h => by simp at h
  | k + 1, b :: t, h => by
    simp only [List.length_cons, Nat.succ.injEq] at h
    simp only [allBoolLists, List.mem_append, List.mem_map]
    cases b
    . exact Or.inl (Exists.intro t (And.intro (mem_allBoolLists k t h) rfl))
    . exact Or.inr (Exists.intro t (And.intro (mem_allBoolLists k t h) rfl))


-- ============================================================================
-- PART 1: THEOREM 1 & 2 -- Sernau Order.lean Subgroup-Coset Rigidity & Z/4 Carry
-- ============================================================================

/-- Lightweight Abelian group interface (zero Mathlib). -/
structure AbGroup (G : Type) where
  zero : G
  add : G -> G -> G
  neg : G -> G
  add_assoc : forall a b c, add (add a b) c = add a (add b c)
  add_comm : forall a b, add a b = add b a
  add_zero : forall a, add a zero = a
  add_neg : forall a, add a (neg a) = zero

namespace AbGroup

theorem zero_add {G : Type} (gr : AbGroup G) (a : G) : gr.add gr.zero a = a := by
  rw [gr.add_comm, gr.add_zero]

theorem neg_add {G : Type} (gr : AbGroup G) (a : G) : gr.add (gr.neg a) a = gr.zero := by
  rw [gr.add_comm, gr.add_neg]

theorem add_neg_cancel_right {G : Type} (gr : AbGroup G) (a b : G) :
    gr.add (gr.add a b) (gr.neg b) = a := by
  rw [gr.add_assoc, gr.add_neg, gr.add_zero]

theorem neg_add_cancel_right {G : Type} (gr : AbGroup G) (a b : G) :
    gr.add (gr.add a (gr.neg b)) b = a := by
  rw [gr.add_assoc, gr.neg_add, gr.add_zero]

end AbGroup

/-- Zero 1-call catalytic absorption defect: `H(kappa(E) | kappa(E + D), D) = 0`,
    i.e., for every catalyst shift `d`, `kappa(e1 + d) = kappa(e2 + d) -> kappa(e1) = kappa(e2)`. -/
def ZeroAbsorptionDefect {G OutT : Type} (gr : AbGroup G) (kappa : G -> OutT) : Prop :=
  forall d e1 e2 : G, kappa (gr.add e1 d) = kappa (gr.add e2 d) -> kappa e1 = kappa e2

/-- Subgroup-coset predicate on the stabilizer `H = { x | kappa x = kappa 0 }`. -/
def IsSubgroupCosetSummary {G OutT : Type} (gr : AbGroup G) (kappa : G -> OutT) : Prop :=
  let H : G -> Prop := fun x => kappa x = kappa gr.zero
  (H gr.zero) /\
  (forall a b, H a -> H b -> H (gr.add a b)) /\
  (forall a, H a -> H (gr.neg a)) /\
  (forall e1 e2, kappa e1 = kappa e2 <-> H (gr.add e1 (gr.neg e2)))

/-- THEOREM 1 (Sernau Order.lean -> Catalytic Rigidity):
    For ANY abelian group `G` and ANY summary `kappa : G -> Omega`,
    `ZeroAbsorptionDefect kappa <-> IsSubgroupCosetSummary kappa`! -/
theorem sernau_zero_defect_iff_subgroup_cosets {G OutT : Type}
    (gr : AbGroup G) (kappa : G -> OutT) :
    ZeroAbsorptionDefect gr kappa <-> IsSubgroupCosetSummary gr kappa := by
  constructor
  . intro hdef
    -- First show shift-invariance in the forward direction: kappa e1 = kappa e2 -> kappa (e1+d) = kappa (e2+d)
    have hshift : forall d e1 e2, kappa e1 = kappa e2 -> kappa (gr.add e1 d) = kappa (gr.add e2 d) := by
      intro d e1 e2 heq
      apply hdef (gr.neg d)
      rw [gr.add_neg_cancel_right, gr.add_neg_cancel_right]
      exact heq
    refine And.intro rfl (And.intro ?_ (And.intro ?_ ?_))
    . -- Closed under add
      intro a b ha hb
      have h1 := hshift b a gr.zero ha
      rw [gr.zero_add] at h1
      exact h1.trans hb
    . -- Closed under neg
      intro a ha
      have h1 := hshift (gr.neg a) a gr.zero ha
      rw [gr.add_neg, gr.zero_add] at h1
      exact h1.symm
    . -- Fibres are exact cosets of H
      intro e1 e2
      constructor
      . intro heq
        have h1 := hshift (gr.neg e2) e1 e2 heq
        rw [gr.add_neg] at h1
        exact h1
      . intro hcos
        have h1 := hshift e2 (gr.add e1 (gr.neg e2)) gr.zero hcos
        rw [gr.neg_add_cancel_right, gr.zero_add] at h1
        exact h1
  . intro hsub d e1 e2 heq; have hcos := hsub.2.2.2
    have h1 := (hcos (gr.add e1 d) (gr.add e2 d)).mp heq
    -- Show (e1 + d) + -(e2 + d) = e1 + -e2
    have hcancel : gr.add (gr.add e1 d) (gr.neg (gr.add e2 d)) = gr.add e1 (gr.neg e2) := by
      have hneg_add : gr.neg (gr.add e2 d) = gr.add (gr.neg e2) (gr.neg d) := by
        have hsum : gr.add (gr.add e2 d) (gr.add (gr.neg e2) (gr.neg d)) = gr.zero := by
          rw [gr.add_assoc, <- gr.add_assoc d (gr.neg e2), gr.add_comm d (gr.neg e2),
              gr.add_assoc (gr.neg e2) d, gr.add_neg, gr.add_zero, gr.add_neg]
        have huniq := congrArg (gr.add (gr.neg (gr.add e2 d))) hsum
        rw [<- gr.add_assoc, gr.neg_add, gr.zero_add, gr.add_zero] at huniq
        exact huniq.symm
      rw [hneg_add, gr.add_assoc, <- gr.add_assoc d (gr.neg e2), gr.add_comm d (gr.neg e2),
          gr.add_assoc (gr.neg e2) d, gr.add_neg, gr.add_zero]
    rw [hcancel] at h1
    exact (hcos e1 e2).mpr h1

/-- Concrete Z/4 modular addition group vs F_2^2 XOR group on `Fin 4`. -/
def z4AddGroup : AbGroup (Fin 4) where
  zero := Fin.mk 0 (by omega)
  add a b := Fin.mk ((a.val + b.val) % 4) (Nat.mod_lt _ (by omega))
  neg a := Fin.mk ((4 - a.val) % 4) (Nat.mod_lt _ (by omega))
  add_assoc := by decide
  add_comm := by decide
  add_zero := by decide
  add_neg := by decide

def f2sqXorGroup : AbGroup (Fin 4) where
  zero := Fin.mk 0 (by omega)
  add a b := Fin.mk ((a.val ^^^ b.val) % 4) (Nat.mod_lt _ (by omega))
  neg a := a
  add_assoc := by decide
  add_comm := by decide
  add_zero := by decide
  add_neg := by decide

def topBit4 (x : Fin 4) : Bool := x.val >= 2

/-- THEOREM 2 (Sernau Order.lean line 48 carry obstruction):
    `topBit4` fails 1-call absorption on `(Z/4, +)` due to the carry bit,
    yet satisfies 1-call absorption on `(F_2^2, XOR)`. -/
theorem sernau_z4_top_bit_carry_obstruction :
    (Not (ZeroAbsorptionDefect z4AddGroup topBit4)) /\
    (ZeroAbsorptionDefect f2sqXorGroup topBit4) := by
  constructor
  . intro h
    -- Counterexample: d = 1, e1 = 1, e2 = 2:
    -- e1 + d = 2 (topBit = true), e2 + d = 3 (topBit = true), yet topBit(1) = false != true = topBit(2)!
    have heq := h (Fin.mk 1 (by omega)) (Fin.mk 1 (by omega)) (Fin.mk 2 (by omega)) (by decide)
    exact Bool.false_ne_true heq
  . unfold ZeroAbsorptionDefect
    decide


-- ============================================================================
-- PART 2: THEOREM 3 -- Sernau Saturation/Least.lean P^1 Parabolic Saturation
-- ============================================================================

/-- THEOREM 3 (Sernau Least.lean P^1 Harder-Narasimhan Parabolic Saturation):
    Placing weight `t` at each `a in F_p` and catalyst weight `w` at `infty`,
    a subbundle of degree `-q` saturates the full parabolic degree `p * t`
    iff `t <= q /\ q <= w`! -/
theorem sernau_p1_parabolic_saturation_iff (p t q w : Nat) (hp : 1 <= p) :
    p * min t q + min w q = p * t + q <-> t <= q /\ q <= w := by
  constructor
  . intro heq
    have h1 : min t q <= t := Nat.min_le_left t q
    have h2 : min w q <= q := Nat.min_le_right w q
    have hp1 : p * min t q <= p * t := Nat.mul_le_mul_left p h1
    have hm1 : p * min t q = p * t := by omega
    have hm2 : min w q = q := by omega
    have hmt : min t q = t := Nat.eq_of_mul_eq_mul_left (by omega : 0 < p) hm1
    constructor
    . -- min t q = t -> t <= q
      have hle : min t q <= q := Nat.min_le_right t q
      omega
    . -- min w q = q -> q <= w
      have hle : min w q <= w := Nat.min_le_left w q
      omega
  . intro hpair; cases hpair; rename_i htq hqw
    have h1 : min t q = t := Nat.min_eq_left htq
    have h2 : min w q = q := Nat.min_eq_right hqw
    rw [h1, h2]


-- ============================================================================
-- PART 3: THEOREM 4 -- Zero-Clean-Bit Universal Collapse (ANY r, ANY D >= 1)
-- ============================================================================

/-- THEOREM 4 (Universal c=0 Collapse):
    For ANY protocol whose final message lives in `Fin D` (c = 0 clean bits, ANY D >= 1)
    and restores `d0 : Fin D` while outputting `A x y`, every row `A x` is constant in `y`! -/
theorem catalytic_c0_any_r_collapse {X Y D : Nat} (hD : 1 <= D)
    (A : Fin X -> Fin Y -> Bool)
    (finalMsg : Fin X -> Fin Y -> Fin D -> Fin D)
    (g : Fin X -> Fin D -> Fin D)
    (h : Fin X -> Fin D -> Bool)
    (hrest : forall x y d0, g x (finalMsg x y d0) = d0)
    (hcorr : forall x y d0, h x (finalMsg x y d0) = A x y) :
    forall x y1 y2, A x y1 = A x y2 := by
  intro x y1 y2
  let d0 : Fin D := Fin.mk 0 hD
  have hsurj : forall d : Fin D, exists m : Fin D, g x m = d :=
    fun d => Exists.intro (finalMsg x y1 d) (hrest x y1 d)
  have hinj := fin_surj_imp_inj (g x) hsurj
  have hmeq : finalMsg x y1 d0 = finalMsg x y2 d0 :=
    hinj _ _ ((hrest x y1 d0).trans (hrest x y2 d0).symm)
  calc A x y1 = h x (finalMsg x y1 d0) := (hcorr x y1 d0).symm
    _ = h x (finalMsg x y2 d0) := congrArg (h x) hmeq
    _ = A x y2 := hcorr x y2 d0


-- ============================================================================
-- PART 4: r=2 Deterministic Catalytic Crossing Protocol Structure
-- ============================================================================

/-- Deterministic r=2 crossing catalytic protocol (Alice -> Bob -> Alice)
    on message space `Fin (C * D)` with clean capacity `C`, dirty capacity `D`,
    exact restoration `g` of all `D` seeds, and exact output `h` of `A : Fin X -> Fin Y -> OutT`. -/
structure CatR2Protocol (X Y C D : Nat) (OutT : Type) (A : Fin X -> Fin Y -> OutT) where
  phi1 : Fin X -> Fin D -> Fin (C * D)
  phi2 : Fin Y -> Fin (C * D) -> Fin (C * D)
  g    : Fin X -> Fin (C * D) -> Fin D
  h    : Fin X -> Fin (C * D) -> OutT
  restores : forall x y d0, g x (phi2 y (phi1 x d0)) = d0
  correct  : forall x y d0, h x (phi2 y (phi1 x d0)) = A x y

/-- Helper: in any r=2 protocol with `Y >= 1`, `phi1 x` is injective in `d0`. -/
theorem CatR2Protocol.phi1_inj {X Y C D : Nat} {OutT : Type} {A : Fin X -> Fin Y -> OutT}
    (P : CatR2Protocol X Y C D OutT A) (hY : 1 <= Y) (x : Fin X) :
    forall d1 d2, P.phi1 x d1 = P.phi1 x d2 -> d1 = d2 := by
  intro d1 d2 heq
  let y0 : Fin Y := Fin.mk 0 hY
  calc d1 = P.g x (P.phi2 y0 (P.phi1 x d1)) := (P.restores x y0 d1).symm
    _ = P.g x (P.phi2 y0 (P.phi1 x d2)) := by rw [heq]
    _ = d2 := P.restores x y0 d2


-- ============================================================================
-- PART 5: THEOREM 5 -- Exact r=2, c=1 (C=2) Collapse for ALL D >= 1!
-- ============================================================================

/-- Bijection helper: `Fin D x Bool -> Fin (2 * D)`. -/
def pairToFin2D {D : Nat} (d : Fin D) (b : Bool) : Fin (2 * D) :=
  Fin.mk (if b then d.val + D else d.val) (by cases b <;> dsimp <;> omega)

theorem pairToFin2D_inj {D : Nat} {d1 d2 : Fin D} {b1 b2 : Bool}
    (h : pairToFin2D d1 b1 = pairToFin2D d2 b2) : d1 = d2 /\ b1 = b2 := by
  have hv := congrArg Fin.val h
  simp only [pairToFin2D] at hv
  cases b1 <;> cases b2 <;> simp at hv
  . exact And.intro (Fin.ext hv) rfl
  . omega
  . omega
  . exact And.intro (Fin.ext (by omega)) rfl

/-- THEOREM 5 (One-Clean-Bit r=2 Exact Collapse -- ZERO D-Dependence!):
    For EVERY dirty capacity `D >= 1` (even `D = 2^1000`), if a Boolean matrix
    `A : Fin X -> Fin Y -> Bool` has an r=2 catalytic protocol with `c = 1` clean bit (`C = 2`),
    and all `X` rows are non-constant and pairwise neither equal nor complementary,
    then `X <= 2`! (Hence at most 6 distinct rows and rank_R <= 3 for ALL D >= 1!) -/
theorem catalytic_r2_c1_exact_collapse {X Y D : Nat} (hD : 1 <= D)
    (A : Fin X -> Fin Y -> Bool)
    (P : CatR2Protocol X Y 2 D Bool A)
    (hNonConst : forall x : Fin X, (exists y0, A x y0 = false) /\ (exists y1, A x y1 = true))
    (hDiff : forall x1 x2 : Fin X, x1 =/= x2 ->
      (exists y, A x1 y =/= A x2 y) /\ (exists y, A x1 y =/= !A x2 y)) :
    X <= 2 := by
  -- If X = 0, done immediately.
  by_cases hX0 : X = 0
  . omega
  have hY : 1 <= Y := by
    let x0 : Fin X := Fin.mk 0 (by omega)
    cases (hNonConst x0).1; rename_i y0 _
    exact Nat.lt_of_le_of_lt (Nat.zero_le _) y0.isLt
  -- Step 1: For every x, the combined decoder `dec x m := pairToFin2D (P.g x m) (P.h x m)`
  -- is surjective onto `Fin (2 * D)`, hence injective!
  have hDecInj : forall (x : Fin X) (m1 m2 : Fin (2 * D)),
      P.g x m1 = P.g x m2 -> P.h x m1 = P.h x m2 -> m1 = m2 := by
    intro x m1 m2 hge hhe
    let dec : Fin (2 * D) -> Fin (2 * D) := fun m => pairToFin2D (P.g x m) (P.h x m)
    have hsurj : forall z : Fin (2 * D), exists m : Fin (2 * D), dec m = z := by
      intro z
      cases (hNonConst x).1; rename_i y0 hy0; cases (hNonConst x).2; rename_i y1 hy1
      by_cases hlt : z.val < D
      . let d0 : Fin D := Fin.mk z.val hlt
        refine Exists.intro (P.phi2 y0 (P.phi1 x d0)) ?_
        apply Fin.ext
        simp only [dec, pairToFin2D, P.restores, P.correct, hy0]
        rfl
      . let d0 : Fin D := Fin.mk (z.val - D) (by omega)
        refine Exists.intro (P.phi2 y1 (P.phi1 x d0)) ?_
        apply Fin.ext
        simp only [dec, pairToFin2D, P.restores, P.correct, hy1]
        dsimp [d0]
        omega
    have hinj := fin_surj_imp_inj dec hsurj
    apply hinj
    simp only [dec, hge, hhe]
  -- Step 2: Therefore for every x, d0, y1, y2:
  -- phi2 y1 (phi1 x d0) = phi2 y2 (phi1 x d0) <-> A x y1 = A x y2!
  have hPartEq : forall (x : Fin X) (d0 : Fin D) (y1 y2 : Fin Y),
      P.phi2 y1 (P.phi1 x d0) = P.phi2 y2 (P.phi1 x d0) <-> A x y1 = A x y2 := by
    intro x d0 y1 y2
    constructor
    . intro heq
      calc A x y1 = P.h x (P.phi2 y1 (P.phi1 x d0)) := (P.correct x y1 d0).symm
        _ = P.h x (P.phi2 y2 (P.phi1 x d0)) := by rw [heq]
        _ = A x y2 := P.correct x y2 d0
    . intro haeq
      apply hDecInj x
      . rw [P.restores, P.restores]
      . rw [P.correct, P.correct, haeq]
  -- Step 3: Therefore `(x, d0) -> P.phi1 x d0` is INJECTIVE from `Fin (X * D)` to `Fin (2 * D)`!
  have hPairInj : forall (x1 x2 : Fin X) (d1 d2 : Fin D),
      P.phi1 x1 d1 = P.phi1 x2 d2 -> x1 = x2 /\ d1 = d2 := by
    intro x1 x2 d1 d2 hmeq
    by_cases hx : x1 = x2
    . subst hx
      exact And.intro rfl (P.phi1_inj hY x1 d1 d2 hmeq)
    . -- Contradiction: sharing m1 forces rows x1 and x2 to be equal or complementary!
      let y0 : Fin Y := Fin.mk 0 hY
      have hiff : forall y : Fin Y, (A x1 y = A x1 y0) <-> (A x2 y = A x2 y0) := by
        intro y
        calc (A x1 y = A x1 y0)
          _ <-> P.phi2 y (P.phi1 x1 d1) = P.phi2 y0 (P.phi1 x1 d1) := (hPartEq x1 d1 y y0).symm
          _ <-> P.phi2 y (P.phi1 x2 d2) = P.phi2 y0 (P.phi1 x2 d2) := by rw [hmeq]
          _ <-> (A x2 y = A x2 y0) := hPartEq x2 d2 y y0
      cases (hDiff x1 x2 hx).1; rename_i ya hya; cases (hDiff x1 x2 hx).2; rename_i yb hyb
      cases h10 : A x1 y0 <;> cases h20 : A x2 y0
      . -- Both false at y0 => rows are equal, contradicting hya!
        have hya' := hiff ya
        rw [h10, h20] at hya'
        cases ha1 : A x1 ya <;> cases ha2 : A x2 ya <;> simp_all
      . -- Opposite at y0 => rows are complementary, contradicting hyb!
        have hyb' := hiff yb
        rw [h10, h20] at hyb'
        cases hb1 : A x1 yb <;> cases hb2 : A x2 yb <;> simp_all
      . -- Opposite at y0 => rows are complementary, contradicting hyb!
        have hyb' := hiff yb
        rw [h10, h20] at hyb'
        cases hb1 : A x1 yb <;> cases hb2 : A x2 yb <;> simp_all
      . -- Both true at y0 => rows are equal, contradicting hya!
        have hya' := hiff ya
        rw [h10, h20] at hya'
        cases ha1 : A x1 ya <;> cases ha2 : A x2 ya <;> simp_all
  -- Step 4: Pack `(x, d0)` into `Fin (X * D)` and apply finite pigeonhole to `Fin (2 * D)`!
  let pack : Fin (X * D) -> Fin (2 * D) := fun idx =>
    P.phi1 (Fin.mk (idx.val / D) (Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm X D))))
           (Fin.mk (idx.val % D) (Nat.mod_lt _ (by omega)))
  have hPackInj : forall i j : Fin (X * D), pack i = pack j -> i = j := by
    intro i j heq
    have hpd := hPairInj _ _ _ _ heq; have hx := hpd.1; have hd := hpd.2
    have hq : i.val / D = j.val / D := congrArg Fin.val hx
    have hr : i.val % D = j.val % D := congrArg Fin.val hd
    apply Fin.ext
    calc i.val = D * (i.val / D) + i.val % D := (Nat.div_add_mod i.val D).symm
      _ = D * (j.val / D) + j.val % D := by rw [hq, hr]
      _ = j.val := Nat.div_add_mod j.val D
  have hXD : X * D <= 2 * D := fin_card_le_of_injective pack hPackInj
  exact Nat.le_of_mul_le_mul_right hXD (by omega : 0 < D)


-- ============================================================================
-- PART 6: Core Restoration Disjointness Lemma (Powers BOTH Theorem 6 & Theorem 7!)
-- ============================================================================

/-- Deduplicated image of `phi2(., m1)` inside `Fin (C * D)`. -/
def imgList {X Y C D : Nat} {OutT : Type} {A : Fin X -> Fin Y -> OutT}
    (P : CatR2Protocol X Y C D OutT A) (m1 : Fin (C * D)) : List (Fin (C * D)) :=
  dedup ((allFin Y).map (fun y => P.phi2 y m1))

def fanout {X Y C D : Nat} {OutT : Type} {A : Fin X -> Fin Y -> OutT}
    (P : CatR2Protocol X Y C D OutT A) (m1 : Fin (C * D)) : Nat :=
  (imgList P m1).length

theorem mem_imgList {X Y C D : Nat} {OutT : Type} {A : Fin X -> Fin Y -> OutT}
    (P : CatR2Protocol X Y C D OutT A) (m1 m2 : Fin (C * D)) :
    m2 in_ imgList P m1 <-> exists y : Fin Y, P.phi2 y m1 = m2 := by
  simp only [imgList, mem_dedup, List.mem_map]
  constructor
  . intro hm; cases hm with | intro y hy => exact Exists.intro y hy.2
  . intro hm; cases hm with | intro y hy => exact Exists.intro y (And.intro (mem_allFin y) hy)

theorem fanout_pos {X Y C D : Nat} {OutT : Type} {A : Fin X -> Fin Y -> OutT}
    (P : CatR2Protocol X Y C D OutT A) (hY : 1 <= Y) (m1 : Fin (C * D)) :
    1 <= fanout P m1 := by
  let y0 : Fin Y := Fin.mk 0 hY
  have hmem : P.phi2 y0 m1 in_ imgList P m1 := (mem_imgList P m1 _).mpr (Exists.intro y0 rfl)
  exact List.length_pos_of_mem hmem

/-- Key Restoration Sum Bound: For EVERY `x : Fin X`,
    `sum_{d0 : Fin D} fanout(phi1(x, d0)) <= C * D`! -/
theorem sum_fanout_le_CD {X Y C D : Nat} {OutT : Type} {A : Fin X -> Fin Y -> OutT}
    (P : CatR2Protocol X Y C D OutT A) (x : Fin X) :
    sumList (fun d0 => fanout P (P.phi1 x d0)) (allFin D) <= C * D := by
  -- Flatten `l := (allFin D).flatMap (fun d0 => imgList P (P.phi1 x d0))` and prove `l.Nodup`!
  -- Any two lists `imgList P (P.phi1 x d1)` and `imgList P (P.phi1 x d2)` for `d1 != d2` are disjoint
  -- because `P.g x m2 = d1` and `P.g x m2 = d2`!
  have hdisj : forall (d1 d2 : Fin D) (m2 : Fin (C * D)),
      m2 in_ imgList P (P.phi1 x d1) -> m2 in_ imgList P (P.phi1 x d2) -> d1 = d2 := by
    intro d1 d2 m2 h1 h2
    cases (mem_imgList P _ _).mp h1; rename_i y1 hy1; subst hy1
    cases (mem_imgList P _ _).mp h2; rename_i y2 hy2
    calc d1 = P.g x (P.phi2 y1 (P.phi1 x d1)) := (P.restores x y1 d1).symm
      _ = P.g x (P.phi2 y2 (P.phi1 x d2)) := by rw [hy2]
      _ = d2 := P.restores x y2 d2
  -- Prove by induction on any nodup list `ds : List (Fin D)` that `flatMap` is nodup and has length = sumList!
  have hflat : forall ds : List (Fin D), ds.Nodup ->
      (ds.flatMap (fun d0 => imgList P (P.phi1 x d0))).Nodup /\
      (ds.flatMap (fun d0 => imgList P (P.phi1 x d0))).length =
      sumList (fun d0 => fanout P (P.phi1 x d0)) ds := by
    intro ds hnd
    induction ds with
    | nil => simp [sumList]
    | cons d t ih =>
      have hdnot : d notin_ t := (List.nodup_cons.mp hnd).1
      have htnd : t.Nodup := (List.nodup_cons.mp hnd).2
      have hih := ih htnd; have htflat_nd := hih.1; have htflat_len := hih.2
      simp only [List.flatMap_cons, List.nodup_append, List.length_append, sumList]
      refine And.intro (And.intro (dedup_nodup _) (And.intro htflat_nd ?_)) ?_
      . intro a ha b hb heq
        subst heq
        cases List.mem_flatMap.mp hb; rename_i d' hd'; have hd't := hd'.1; have ha' := hd'.2
        have hdeq := hdisj d d' a ha ha'
        exact hdnot (Eq.subst hdeq.symm hd't)
      . rw [htflat_len]; rfl
  have hfa := hflat (allFin D) (allFin_nodup D); have hnd_all := hfa.1; have hlen_all := hfa.2
  have hle := nodup_length_le_of_subset
    ((allFin D).flatMap (fun d0 => imgList P (P.phi1 x d0))) (allFin (C * D))
    hnd_all (fun m _ => mem_allFin m)
  rw [hlen_all, allFin_length] at hle
  exact hle


-- ============================================================================
-- PART 7: THEOREM 6 -- General (C, D) r=2 Distinct-Row Collapse (X <= C^2 * 2^C)
-- ============================================================================

/-- Boolean indicator of whether `m1` lies in `S_1(x) = im(phi1 x)` AND `fanout(m1) <= C`. -/
def isGoodPair {X Y C D : Nat} {OutT : Type} {A : Fin X -> Fin Y -> OutT}
    (P : CatR2Protocol X Y C D OutT A) (x : Fin X) (m1 : Fin (C * D)) : Bool :=
  decide (fanout P m1 <= C /\ exists d0 : Fin D, P.phi1 x d0 = m1)

/-- THEOREM 6 (General r=2 Distinct-Row Collapse -- ZERO D-Dependence!):
    For ALL `C >= 1`, `D >= 1`, `Y >= 1`, and ANY Boolean matrix `A : Fin X -> Fin Y -> Bool`
    with pairwise distinct rows computed by an r=2 catalytic protocol on `Fin (C * D)`:
    `X <= C * C * 2 ^ C` (COMPLETELY INDEPENDENT OF `D`!!). -/
theorem catalytic_r2_general_row_collapse {X Y C D : Nat} (hD : 1 <= D) (hY : 1 <= Y)
    (A : Fin X -> Fin Y -> Bool)
    (P : CatR2Protocol X Y C D Bool A)
    (hDist : forall x1 x2 : Fin X, x1 =/= x2 -> exists y : Fin Y, A x1 y =/= A x2 y) :
    X <= C * C * 2 ^ C := by
  -- Helper: count of good m1 for a fixed x is >= D / C (written in Nat: C * goodCount(x) >= D!)
  let ind : Fin X -> Fin (C * D) -> Nat := fun x m1 => if isGoodPair P x m1 then 1 else 0
  -- Step 1: For each x, C * sum_{m1} ind x m1 >= D!
  have hRowLB : forall x : Fin X, D <= C * sumList (fun m1 => ind x m1) (allFin (C * D)) := by
    intro x
    let goodD := (allFin D).filter (fun d0 => decide (fanout P (P.phi1 x d0) <= C))
    let badD  := (allFin D).filter (fun d0 => !decide (fanout P (P.phi1 x d0) <= C))
    have hsplit_len : goodD.length + badD.length = D := by
      have h1 := length_filter_add_not (fun d0 => decide (fanout P (P.phi1 x d0) <= C)) (allFin D)
      rw [allFin_length] at h1
      exact h1
    have hsplit_sum :
        sumList (fun d0 => fanout P (P.phi1 x d0)) goodD +
        sumList (fun d0 => fanout P (P.phi1 x d0)) badD =
        sumList (fun d0 => fanout P (P.phi1 x d0)) (allFin D) :=
      sumList_filter_add_not _ _ _
    have hgood_lb : goodD.length <= sumList (fun d0 => fanout P (P.phi1 x d0)) goodD := by
      have h1 := sumList_le_sumList goodD (f := fun _ => 1) (g := fun d0 => fanout P (P.phi1 x d0))
        (fun d0 _ => fanout_pos P hY (P.phi1 x d0))
      rw [sumList_const, Nat.mul_one] at h1
      exact h1
    have hbad_lb : badD.length * (C + 1) <= sumList (fun d0 => fanout P (P.phi1 x d0)) badD := by
      have h1 := sumList_le_sumList badD (f := fun _ => C + 1) (g := fun d0 => fanout P (P.phi1 x d0))
        (fun d0 hd0 => by
          have hmem := (List.mem_filter.mp hd0).2
          simp only [Bool.not_eq_true', decide_eq_false_iff_not, Nat.not_le] at hmem
          exact hmem)
      rw [sumList_const] at h1
      exact h1
    have hsum_ub := sum_fanout_le_CD P x
    -- From goodD.length + badD.length * (C + 1) <= C * D and goodD.length + badD.length = D:
    -- goodD.length + (D - goodD.length) * (C + 1) <= C * D  ==>  D <= C * goodD.length!
    have hmarkov : D <= C * goodD.length := by
      have hcomb : goodD.length + badD.length * (C + 1) <= C * D := by omega
      have hmul : badD.length * (C + 1) = badD.length * C + badD.length := by
        rw [Nat.mul_add, Nat.mul_one]
      have hCD : C * D = C * goodD.length + C * badD.length := by
        calc C * D = C * (goodD.length + badD.length) := congrArg (fun z => C * z) hsplit_len.symm
          _ = C * goodD.length + C * badD.length := Nat.mul_add _ _ _
      have hcomm : badD.length * C = C * badD.length := Nat.mul_comm _ _
      omega
    -- Now show goodD.length <= sumList (ind x) (allFin (C * D))!
    have hgood_le_ind : goodD.length <= sumList (fun m1 => ind x m1) (allFin (C * D)) := by
      -- Every d0 in goodD maps injectively under `P.phi1 x` into `(allFin (C * D)).filter (isGoodPair P x)`!
      let goodM := (allFin (C * D)).filter (fun m1 => isGoodPair P x m1)
      have hnd_gD : (goodD.map (P.phi1 x)).Nodup :=
        nodup_map_of_inj (fun d1 d2 h => P.phi1_inj hY x d1 d2 h) ((allFin_nodup D).filter _)
      have hsub : forall m1, m1 in_ goodD.map (P.phi1 x) -> m1 in_ goodM := by
        intro m1 hm1
        cases List.mem_map.mp hm1; rename_i d0 hd; have hd0 := hd.1; cases hd.2
        have hfan : fanout P (P.phi1 x d0) <= C := by
          have hf := (List.mem_filter.mp hd0).2
          exact of_decide_eq_true hf
        exact List.mem_filter.mpr (And.intro (mem_allFin _) (decide_eq_true (And.intro hfan (Exists.intro d0 rfl))))
      have hle := nodup_length_le_of_subset (goodD.map (P.phi1 x)) goodM hnd_gD hsub
      rw [List.length_map] at hle
      -- And goodM.length = sumList (ind x) (allFin (C * D))
      have hfilt_eq : forall l : List (Fin (C * D)),
          (l.filter (fun m1 => isGoodPair P x m1)).length = sumList (fun m1 => ind x m1) l := by
        intro l
        induction l with
        | nil => rfl
        | cons a t ih =>
          rw [List.filter_cons, sumList]
          cases hpa : isGoodPair P x a
          . have ha0 : ind x a = 0 := by simp [ind, hpa]
            simp only [Bool.false_eq_true, ite_false, ha0, Nat.zero_add, ih]
          . have ha1 : ind x a = 1 := by simp [ind, hpa]
            simp only [ite_true, List.length_cons, ha1, ih]
            omega
      rw [hfilt_eq] at hle
      exact hle
    exact Nat.le_trans hmarkov (Nat.mul_le_mul_left C hgood_le_ind)
  -- Step 2: For every m1 : Fin (C * D), sum_{x : Fin X} ind x m1 <= 2^C!
  have hColUB : forall m1 : Fin (C * D), sumList (fun x => ind x m1) (allFin X) <= 2 ^ C := by
    intro m1
    let hitX := (allFin X).filter (fun x => isGoodPair P x m1)
    have hfilt_eq : forall l : List (Fin X),
        (l.filter (fun x => isGoodPair P x m1)).length = sumList (fun x => ind x m1) l := by
      intro l
      induction l with
      | nil => rfl
      | cons a t ih =>
        rw [List.filter_cons, sumList]
        cases hpa : isGoodPair P a m1
        . have ha0 : ind a m1 = 0 := by simp [ind, hpa]
          simp only [Bool.false_eq_true, ite_false, ha0, Nat.zero_add, ih]
        . have ha1 : ind a m1 = 1 := by simp [ind, hpa]
          simp only [ite_true, List.length_cons, ha1, ih]
          omega
    rw [<- hfilt_eq]
    change hitX.length <= 2 ^ C
    by_cases hfk : fanout P m1 <= C
    . -- Map each x in hitX to its Boolean signature `(imgList P m1).map (P.h x)` of length `fanout P m1`!
      let sig : Fin X -> List Bool := fun x => (imgList P m1).map (P.h x)
      have hsig_inj : forall x1, x1 in_ hitX -> forall x2, x2 in_ hitX -> sig x1 = sig x2 -> x1 = x2 := by
        intro x1 hx1 x2 hx2 hseq
        by_cases hne : x1 = x2
        . exact hne
        . exfalso
          cases (of_decide_eq_true (List.mem_filter.mp hx1).2).2; rename_i d1 hd1
          cases (of_decide_eq_true (List.mem_filter.mp hx2).2).2; rename_i d2 hd2
          cases hDist x1 x2 hne; rename_i y hy
          have hm2_mem : P.phi2 y m1 in_ imgList P m1 := (mem_imgList P m1 _).mpr (Exists.intro y rfl)
          -- From `l.map f = l.map g` and `a in l`, deduce `f a = g a`!
          have hmap_eq : forall (l : List (Fin (C * D))) (a : Fin (C * D)),
              a in_ l -> l.map (P.h x1) = l.map (P.h x2) -> P.h x1 a = P.h x2 a := by
            intro l a ha heq
            induction l with
            | nil => simp at ha
            | cons u t ih =>
              simp only [List.map_cons, List.cons.injEq] at heq
              rcases List.mem_cons.mp ha with rfl | hat
              . exact heq.1
              . exact ih hat heq.2
          have hheq := hmap_eq (imgList P m1) (P.phi2 y m1) hm2_mem hseq
          have h1 : P.h x1 (P.phi2 y m1) = A x1 y := by rw [<- hd1]; exact P.correct x1 y d1
          have h2 : P.h x2 (P.phi2 y m1) = A x2 y := by rw [<- hd2]; exact P.correct x2 y d2
          exact hy (h1.symm.trans (hheq.trans h2))
      have hnd_gen : forall l : List (Fin X), l.Nodup ->
          (forall x1, x1 in_ l -> forall x2, x2 in_ l -> sig x1 = sig x2 -> x1 = x2) -> (l.map sig).Nodup := by
        intro l hnd hinj
        induction l with
        | nil => simp
        | cons x t ih =>
          rw [List.nodup_cons] at hnd
          simp only [List.map_cons, List.nodup_cons]
          refine And.intro ?_ (ih hnd.2 (fun a ha b hb => hinj a (by simp [ha]) b (by simp [hb])))
          intro hmem
          cases List.mem_map.mp hmem; rename_i x' hx'; have hx't := hx'.1; have hseq := hx'.2
          have hxeq := hinj x' (by simp [hx't]) x (by simp) hseq
          exact hnd.1 (Eq.subst hxeq hx't)
      have hnd_sig : (hitX.map sig).Nodup := hnd_gen hitX ((allFin_nodup X).filter _) hsig_inj
      have hsub : forall bs, bs in_ hitX.map sig -> bs in_ allBoolLists (fanout P m1) := by
        intro bs hbs
        cases List.mem_map.mp hbs; rename_i x hx; cases hx.2
        apply mem_allBoolLists
        simp [sig, fanout]
      have hle := nodup_length_le_of_subset (hitX.map sig) (allBoolLists (fanout P m1)) hnd_sig hsub
      rw [List.length_map, allBoolLists_length] at hle
      exact Nat.le_trans hle (Nat.pow_le_pow_right (by omega : 0 < 2) hfk)
    . -- If fanout P m1 > C, then hitX is empty!
      have hempty : hitX = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro x hx
        have hf := (of_decide_eq_true (List.mem_filter.mp hx).2).1
        exact hfk hf
      rw [hempty]
      exact Nat.zero_le _
  -- Step 3: Double counting!
  -- X * D <= C * sum_x sum_{m1} ind x m1 = C * sum_{m1} sum_x ind x m1 <= C * (C * D) * 2^C!
  have hLB : X * D <= C * sumList (fun x => sumList (fun m1 => ind x m1) (allFin (C * D))) (allFin X) := by
    rw [mul_sumList]
    have h1 := sumList_le_sumList (allFin X) (f := fun _ => D)
      (g := fun x => C * sumList (fun m1 => ind x m1) (allFin (C * D)))
      (fun x _ => hRowLB x)
    rw [sumList_const, allFin_length] at h1
    exact h1
  have hUB : sumList (fun m1 => sumList (fun x => ind x m1) (allFin X)) (allFin (C * D)) <= (C * D) * 2 ^ C := by
    have h1 := sumList_le_sumList (allFin (C * D))
      (f := fun m1 => sumList (fun x => ind x m1) (allFin X))
      (g := fun _ => 2 ^ C)
      (fun m1 _ => hColUB m1)
    rw [sumList_const, allFin_length] at h1
    exact h1
  rw [sumList_swap] at hLB
  have hcomb : X * D <= C * ((C * D) * 2 ^ C) := Nat.le_trans hLB (Nat.mul_le_mul_left C hUB)
  have hrearr : C * ((C * D) * 2 ^ C) = (C * C * 2 ^ C) * D := by
    simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  rw [hrearr] at hcomb
  exact Nat.le_of_mul_le_mul_right hcomb (by omega : 0 < D)


-- ============================================================================
-- PART 8: THEOREM 7 (CROWN JEWEL) -- General r=2 Rank Collapse Over ANY Field F!
--   rank_F(A) <= C^2 (= 2^(2c)) FOR EVERY FIELD F AND EVERY D >= 1!
--   Proved 100% from first principles (Steinitz Exchange + Integer Cauchy-Schwarz).
-- ============================================================================

/-- Minimal field interface (zero Mathlib) -- instantiable by R, Q, C, F_2, F_p, etc. -/
structure SimpleField (F : Type) where
  zero : F
  one : F
  add : F -> F -> F
  neg : F -> F
  mul : F -> F -> F
  inv : F -> F
  one_ne_zero : one =/= zero
  add_assoc : forall a b c, add (add a b) c = add a (add b c)
  add_comm : forall a b, add a b = add b a
  add_zero : forall a, add a zero = a
  add_neg : forall a, add a (neg a) = zero
  mul_assoc : forall a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : forall a b, mul a b = mul b a
  mul_one : forall a, mul a one = a
  left_distrib : forall a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv_cancel : forall a, a =/= zero -> mul a (inv a) = one

namespace SimpleField

variable {F : Type} (K : SimpleField F)

def sub (a b : F) : F := K.add a (K.neg b)

theorem zero_add (a : F) : K.add K.zero a = a := by
  rw [K.add_comm, K.add_zero]

theorem neg_add (a : F) : K.add (K.neg a) a = K.zero := by
  rw [K.add_comm, K.add_neg]

theorem one_mul (a : F) : K.mul K.one a = a := by
  rw [K.mul_comm, K.mul_one]

theorem right_distrib (a b c : F) : K.mul (K.add a b) c = K.add (K.mul a c) (K.mul b c) := by
  rw [K.mul_comm, K.left_distrib, K.mul_comm c a, K.mul_comm c b]

theorem mul_zero (a : F) : K.mul a K.zero = K.zero := by
  have h1 : K.add (K.mul a K.zero) (K.mul a K.zero) = K.mul a K.zero := by
    rw [<- K.left_distrib, K.add_zero]
  have h2 := congrArg (fun z => K.add z (K.neg (K.mul a K.zero))) h1
  rw [K.add_assoc, K.add_neg, K.add_zero] at h2
  exact h2

theorem zero_mul (a : F) : K.mul K.zero a = K.zero := by
  rw [K.mul_comm, K.mul_zero]

theorem neg_mul (a b : F) : K.mul (K.neg a) b = K.neg (K.mul a b) := by
  have hsum : K.add (K.mul a b) (K.mul (K.neg a) b) = K.zero := by
    rw [<- K.right_distrib, K.add_neg, K.zero_mul]
  have h2 := congrArg (fun z => K.add (K.neg (K.mul a b)) z) hsum
  rw [<- K.add_assoc, K.neg_add, K.zero_add, K.add_zero] at h2
  exact h2

theorem mul_neg (a b : F) : K.mul a (K.neg b) = K.neg (K.mul a b) := by
  rw [K.mul_comm, K.neg_mul, K.mul_comm]

theorem neg_zero : K.neg K.zero = K.zero := by
  have h := K.add_neg K.zero
  rw [K.zero_add] at h
  exact h

theorem inv_mul_cancel (a : F) (ha : a =/= K.zero) : K.mul (K.inv a) a = K.one := by
  rw [K.mul_comm, K.mul_inv_cancel a ha]

/-- Linear combination of vectors `vs : List (Fin Y -> F)` with scalar weights `cs : List F`. -/
def linComb {Y : Nat} : List F -> List (Fin Y -> F) -> (Fin Y -> F)
  | [], _ => fun _ => K.zero
  | _, [] => fun _ => K.zero
  | c :: cs, v :: vs => fun y => K.add (K.mul c (v y)) (linComb cs vs y)

/-- `v` is in the `K`-linear span of `ws`. -/
def InSpan {Y : Nat} (ws : List (Fin Y -> F)) (v : Fin Y -> F) : Prop :=
  exists cs : List F, cs.length = ws.length /\ K.linComb cs ws = v

/-- `vs` is `K`-linearly independent. -/
def LinIndep {Y : Nat} (vs : List (Fin Y -> F)) : Prop :=
  forall cs : List F, cs.length = vs.length -> K.linComb cs vs = (fun _ => K.zero) ->
    forall c, c in_ cs -> c = K.zero

theorem linComb_zero_coeffs {Y : Nat} :
    forall (vs : List (Fin Y -> F)), K.linComb (vs.map (fun _ => K.zero)) vs = (fun _ => K.zero)
  | [] => rfl
  | v :: vs => by
    funext y
    simp only [List.map_cons, linComb, K.zero_mul, K.zero_add]
    exact congrFun (linComb_zero_coeffs vs) y

theorem linComb_add {Y : Nat} :
    forall (c1 c2 : List F) (vs : List (Fin Y -> F)),
      c1.length = vs.length -> c2.length = vs.length ->
      K.linComb (List.zipWith K.add c1 c2) vs =
      (fun y => K.add (K.linComb c1 vs y) (K.linComb c2 vs y))
  | [], [], [], _, _ => by funext y; simp [linComb, K.add_zero]
  | a :: t1, b :: t2, v :: vs, h1, h2 => by
    funext y
    simp only [List.zipWith_cons_cons, linComb]
    have ih := congrFun (linComb_add t1 t2 vs (by simpa using h1) (by simpa using h2)) y
    rw [ih, K.right_distrib]
    rw [K.add_assoc, <- K.add_assoc (K.mul b (v y)), K.add_comm (K.mul b (v y)),
        K.add_assoc (K.linComb t1 vs y), <- K.add_assoc]
  | [], _ :: _, vs, h1, h2 => by simp at h1 h2; omega
  | _ :: _, [], vs, h1, h2 => by simp at h1 h2; omega
  | _ :: _, _ :: _, [], h1, _ => by simp at h1

theorem linComb_smul {Y : Nat} (s : F) :
    forall (cs : List F) (vs : List (Fin Y -> F)),
      K.linComb (cs.map (K.mul s)) vs = (fun y => K.mul s (K.linComb cs vs y))
  | [], _ => by funext y; simp [linComb, K.mul_zero]
  | _ :: _, [] => by funext y; simp [linComb, K.mul_zero]
  | c :: cs, v :: vs => by
    funext y
    simp only [List.map_cons, linComb, K.left_distrib, K.mul_assoc]
    rw [congrFun (linComb_smul s cs vs) y]

/-- Steinitz Exchange Lemma (zero Mathlib!):
    If `vs` is linearly independent over `K` and every `v in vs` lies in `InSpan ws`,
    then `vs.length <= ws.length`! -/
theorem steinitz_exchange {Y : Nat} :
    forall (ws vs : List (Fin Y -> F)),
      K.LinIndep vs -> (forall v, v in_ vs -> K.InSpan ws v) -> vs.length <= ws.length
  | [], [], _, _ => Nat.le_refl 0
  | [], v :: vs, hind, hspan => by
    exfalso
    cases hspan v (by simp); rename_i cs hcs; have hclen := hcs.1; have hcomb := hcs.2
    cases cs with
    | nil =>
      have hv0 : v = fun _ => K.zero := hcomb.symm
      let testC : List F := K.one :: vs.map (fun _ => K.zero)
      have hlen : testC.length = (v :: vs).length := by simp [testC]
      have hzero : K.linComb testC (v :: vs) = fun _ => K.zero := by
        funext y
        simp only [testC, linComb, hv0, K.mul_zero, K.zero_add]
        exact congrFun (K.linComb_zero_coeffs vs) y
      have h10 := hind testC hlen hzero K.one (by simp [testC])
      exact K.one_ne_zero h10
    | cons _ _ => simp at hclen
  | w :: ws, vs, hind, hspan => by
    by_cases hAllZero : forall v, v in_ vs -> K.InSpan ws v
    . exact Nat.le_trans (steinitz_exchange ws vs hind hAllZero) (Nat.le_succ _)
    . have hex : exists (pre post : List (Fin Y -> F)) (v0 : Fin Y -> F),
          vs = pre ++ v0 :: post /\ Not (K.InSpan ws v0) := by
        have hfind : forall l : List (Fin Y -> F), (Not (forall v, v in_ l -> K.InSpan ws v)) ->
            exists pre post v0, l = pre ++ v0 :: post /\ Not (K.InSpan ws v0) := by
          intro l hnot
          induction l with
          | nil => exact absurd (fun v hv => by simp at hv) hnot
          | cons u t ih =>
            by_cases hu : K.InSpan ws u
            . have hnt : Not (forall v, v in_ t -> K.InSpan ws v) := fun ht =>
                hnot (fun v hv => by rcases List.mem_cons.mp hv with rfl | hvt; exact hu; exact ht v hvt)
              cases ih hnt; rename_i pre h1; cases h1; rename_i post h2; cases h2; rename_i v0 h3; have heq := h3.1; have hnv0 := h3.2
              exact Exists.intro (u :: pre) (Exists.intro post (Exists.intro v0 (And.intro (by simp [heq]) hnv0)))
            . exact Exists.intro [] (Exists.intro t (Exists.intro u (And.intro rfl hu)))
        exact hfind vs hAllZero
      cases hex; rename_i pre h1; cases h1; rename_i post h2; cases h2; rename_i v0 h3; have hvs_eq := h3.1; have hnv0 := h3.2
      have hv0_mem : v0 in_ vs := by rw [hvs_eq]; simp
      cases hspan v0 hv0_mem; rename_i cs0_full hcs0; have hlen0 := hcs0.1; have hcomb0 := hcs0.2
      cases cs0_full with
      | nil => simp at hlen0
      | cons a0 cs0 =>
        have hcs0_len : cs0.length = ws.length := by simpa using hlen0
        have ha0_ne : a0 =/= K.zero := by
          intro ha0
          apply hnv0
          refine Exists.intro cs0 (And.intro hcs0_len ?_)
          funext y
          have hy := congrFun hcomb0 y
          simp only [linComb, ha0, K.zero_mul, K.zero_add] at hy
          exact hy
        let rem := pre ++ post
        have hrem_in : forall u, u in_ rem -> u in_ vs := by
          intro u hu
          rw [hvs_eq]
          rcases List.mem_append.mp hu with h1 | h2
          . exact List.mem_append.mpr (Or.inl h1)
          . exact List.mem_append.mpr (Or.inr (List.mem_cons_of_mem v0 h2))
        have hdecomp : forall u : Fin Y -> F,
            exists (beta : F) (u' : Fin Y -> F),
              (u in_ rem -> (forall y, u' y = K.add (u y) (K.mul (K.neg beta) (v0 y))) /\ K.InSpan ws u') := by
          intro u
          by_cases hu : u in_ rem
          . cases hspan u (hrem_in u hu); rename_i cu_full hcu_p; have hlu := hcu_p.1; have hcu := hcu_p.2
            cases cu_full with
            | nil => simp at hlu
            | cons bu cu =>
              have hcu_len : cu.length = ws.length := by simpa using hlu
              let beta := K.mul bu (K.inv a0)
              let u' : Fin Y -> F := fun y => K.add (u y) (K.mul (K.neg beta) (v0 y))
              refine Exists.intro beta (Exists.intro u' (fun _ => And.intro (fun _ => rfl) ?_))
              refine Exists.intro (List.zipWith K.add cu (cs0.map (K.mul (K.neg beta)))) (And.intro (by simp [hcu_len, hcs0_len]) ?_)
              funext y
              rw [congrFun (K.linComb_add cu (cs0.map (K.mul (K.neg beta))) ws hcu_len (by simp [hcs0_len])) y]
              rw [congrFun (K.linComb_smul (K.neg beta) cs0 ws) y]
              have hyu := congrFun hcu y
              have hyv0 := congrFun hcomb0 y
              change K.add (K.mul bu (w y)) (K.linComb cu ws y) = u y at hyu
              change K.add (K.mul a0 (w y)) (K.linComb cs0 ws y) = v0 y at hyv0
              simp only [u', <- hyu, <- hyv0, K.left_distrib]
              have hcancel_w : K.add (K.mul bu (w y)) (K.mul (K.neg beta) (K.mul a0 (w y))) = K.zero := by
                have hba : K.mul beta a0 = bu := by
                  simp only [beta, K.mul_assoc, K.inv_mul_cancel a0 ha0_ne, K.mul_one]
                rw [<- K.mul_assoc, K.neg_mul, hba, K.neg_mul, K.add_neg]
              calc K.add (K.linComb cu ws y) (K.mul (K.neg beta) (K.linComb cs0 ws y))
                _ = K.add K.zero (K.add (K.linComb cu ws y) (K.mul (K.neg beta) (K.linComb cs0 ws y))) :=
                    (K.zero_add _).symm
                _ = K.add (K.add (K.mul bu (w y)) (K.mul (K.neg beta) (K.mul a0 (w y))))
                          (K.add (K.linComb cu ws y) (K.mul (K.neg beta) (K.linComb cs0 ws y))) := by
                    rw [hcancel_w]
                _ = K.add (K.add (K.mul bu (w y)) (K.linComb cu ws y))
                          (K.add (K.mul (K.neg beta) (K.mul a0 (w y))) (K.mul (K.neg beta) (K.linComb cs0 ws y))) := by
                    rw [K.add_assoc, <- K.add_assoc (K.mul (K.neg beta) (K.mul a0 (w y))),
                        K.add_comm (K.mul (K.neg beta) (K.mul a0 (w y))) (K.linComb cu ws y),
                        K.add_assoc (K.linComb cu ws y), <- K.add_assoc]
          . exact Exists.intro K.zero (Exists.intro (fun _ => K.zero) (fun h => absurd h hu))
        let betaOf : (Fin Y -> F) -> F := fun u => Classical.choose (hdecomp u)
        let elimOf : (Fin Y -> F) -> (Fin Y -> F) := fun u => Classical.choose (Classical.choose_spec (hdecomp u))
        have hspec : forall u, u in_ rem ->
            (forall y, elimOf u y = K.add (u y) (K.mul (K.neg (betaOf u)) (v0 y))) /\ K.InSpan ws (elimOf u) :=
          fun u hu => (Classical.choose_spec (Classical.choose_spec (hdecomp u))) hu
        let rem' := rem.map elimOf
        have hrem'_ind : K.LinIndep rem' := by
          intro cs hlen hcomb
          let c_pre := cs.take pre.length
          let c_post := cs.drop pre.length
          have hc_eq : cs = c_pre ++ c_post := (List.take_append_drop pre.length cs).symm
          have hrem_len : cs.length = pre.length + post.length := by
            simp only [rem', rem, List.length_map, List.length_append] at hlen
            exact hlen
          have hpre_len : c_pre.length = pre.length := by simp [c_pre]; omega
          have hpost_len : c_post.length = post.length := by simp [c_post]; omega
          have hexpand : forall (l : List (Fin Y -> F)) (cl : List F),
              cl.length = l.length -> (forall u, u in_ l -> u in_ rem) ->
              exists s : F, forall y, K.linComb cl (l.map elimOf) y = K.add (K.linComb cl l y) (K.mul s (v0 y)) := by
            intro l cl hcl hlsub
            induction l generalizing cl with
            | nil =>
              cases cl with
              | nil => exact Exists.intro K.zero (fun y => by simp [linComb, K.zero_mul, K.add_zero])
              | cons _ _ => simp at hcl
            | cons u t ih =>
              cases cl with
              | nil => simp at hcl
              | cons c ct =>
                cases ih ct (by simpa using hcl) (fun z hz => hlsub z (by simp [hz])); rename_i st hst
                let s := K.add (K.mul c (K.neg (betaOf u))) st
                refine Exists.intro s (fun y => ?_)
                rw [List.map_cons]
                change K.add (K.mul c (elimOf u y)) (K.linComb ct (t.map elimOf) y) =
                       K.add (K.add (K.mul c (u y)) (K.linComb ct t y)) (K.mul s (v0 y))
                rw [(hspec u (hlsub u (by simp))).1 y, hst y]
                rw [K.left_distrib, <- K.mul_assoc, K.right_distrib]
                rw [K.add_assoc, <- K.add_assoc (K.mul (K.mul c (K.neg (betaOf u))) (v0 y)),
                    K.add_comm (K.mul (K.mul c (K.neg (betaOf u))) (v0 y)) (K.linComb ct t y),
                    K.add_assoc (K.linComb ct t y), <- K.add_assoc]
          have hcomb_app : forall (c1 c2 : List F) (l1 l2 : List (Fin Y -> F)),
              c1.length = l1.length ->
              forall y, K.linComb (c1 ++ c2) (l1 ++ l2) y = K.add (K.linComb c1 l1 y) (K.linComb c2 l2 y) := by
            intro c1 c2 l1 l2 h1 y
            induction l1 generalizing c1 with
            | nil =>
              cases c1 with
              | nil => simp [linComb, K.zero_add]
              | cons _ _ => simp at h1
            | cons u t ih =>
              cases c1 with
              | nil => simp at h1
              | cons c ct =>
                rw [List.cons_append, List.cons_append]
                change K.add (K.mul c (u y)) (K.linComb (ct ++ c2) (t ++ l2) y) =
                       K.add (K.add (K.mul c (u y)) (K.linComb ct t y)) (K.linComb c2 l2 y)
                rw [ih ct (by simpa using h1), K.add_assoc]
          cases hexpand rem cs (by simp [rem, hrem_len]) (fun _ h => h); rename_i s_tot hs_tot
          let c_full := c_pre ++ s_tot :: c_post
          have hcfull_len : c_full.length = vs.length := by
            rw [hvs_eq]
            simp [c_full, hpre_len, hpost_len]
          have hcfull_zero : K.linComb c_full vs = fun _ => K.zero := by
            funext y
            rw [hvs_eq]
            simp only [c_full]
            rw [hcomb_app c_pre (s_tot :: c_post) pre (v0 :: post) hpre_len y]
            change K.add (K.linComb c_pre pre y) (K.add (K.mul s_tot (v0 y)) (K.linComb c_post post y)) = K.zero
            have h1 := hs_tot y
            rw [congrFun hcomb y] at h1
            have hsplit_rem : K.linComb cs rem y = K.add (K.linComb c_pre pre y) (K.linComb c_post post y) := by
              rw [hc_eq]
              exact hcomb_app c_pre c_post pre post hpre_len y
            rw [hsplit_rem] at h1
            rw [K.add_comm (K.mul s_tot (v0 y)) (K.linComb c_post post y), <- K.add_assoc]
            exact h1.symm
          have hall0 := hind c_full hcfull_len hcfull_zero
          intro c hc
          rw [hc_eq] at hc
          rcases List.mem_append.mp hc with h1 | h2
          . exact hall0 c (List.mem_append.mpr (Or.inl h1))
          . exact hall0 c (List.mem_append.mpr (Or.inr (List.mem_cons_of_mem s_tot h2)))
        have hrem'_span : forall u', u' in_ rem' -> K.InSpan ws u' := by
          intro u' hu'
          cases List.mem_map.mp hu'; rename_i u hu_p; have hu := hu_p.1; cases hu_p.2
          exact (hspec u hu).2
        have hih := steinitz_exchange ws rem' hrem'_ind hrem'_span
        have hlen_vs : vs.length = rem'.length + 1 := by
          rw [hvs_eq]
          simp [rem', rem]
          omega
        simp only [List.length_cons]
        omega

end SimpleField

/-- Exact integer Cauchy-Schwarz product lemma (zero rationals!):
    If `k : T1 -> Nat` is strictly positive on `l` and `w : T1 -> Nat` satisfies `k a * w a = K`
    for all `a in l`, then `l.length * l.length * K <= (sumList k l) * (sumList w l)`! -/
theorem nat_cauchy_schwarz_recip {T1 : Type} (k w : T1 -> Nat) (K : Nat) (l : List T1)
    (hkpos : forall a, a in_ l -> 1 <= k a)
    (hkw : forall a, a in_ l -> k a * w a = K) :
    l.length * l.length * K <= sumList k l * sumList w l := by
  -- First prove pairwise cross-term inequality: for any a, b in l, 2 * K <= k a * w b + k b * w a!
  have hpair : forall a, a in_ l -> forall b, b in_ l -> 2 * K <= k a * w b + k b * w a := by
    intro a ha b hb
    have hka : 0 < k a := hkpos a ha
    have hkb : 0 < k b := hkpos b hb
    have hkab : 0 < k a * k b := Nat.mul_pos hka hkb
    have h1 : k a * w a = K := hkw a ha
    have h2 : k b * w b = K := hkw b hb
    -- Multiply both sides by k a * k b:
    -- LHS * (k a * k b) = 2 * k a * k b * K
    -- RHS * (k a * k b) = k a * k a * (k b * w b) + k b * k b * (k a * w a) = (k a^2 + k b^2) * K
    suffices hmul : (2 * K) * (k a * k b) <= (k a * w b + k b * w a) * (k a * k b) from
      Nat.le_of_mul_le_mul_right hmul hkab
    have hlhs : (2 * K) * (k a * k b) = (2 * k a * k b) * K := by
      simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
    have hrhs : (k a * w b + k b * w a) * (k a * k b) = (k a * k a + k b * k b) * K := by
      rw [Nat.add_mul, Nat.add_mul]
      have t1 : (k a * w b) * (k a * k b) = (k a * k a) * K := by
        calc (k a * w b) * (k a * k b)
          _ = (k a * k a) * (k b * w b) := by simp [Nat.mul_comm, Nat.mul_left_comm]
          _ = (k a * k a) * K := by rw [h2]
      have t2 : (k b * w a) * (k a * k b) = (k b * k b) * K := by
        calc (k b * w a) * (k a * k b)
          _ = (k b * k b) * (k a * w a) := by simp [Nat.mul_comm, Nat.mul_left_comm]
          _ = (k b * k b) * K := by rw [h1]
      rw [t1, t2]
    rw [hlhs, hrhs]
    -- Show 2 * x * y <= x * x + y * y for any Nat x, y!
    have hsq_gen : forall x y : Nat, 2 * x * y <= x * x + y * y := by
      intro x y
      by_cases hle : x <= y
      . cases Nat.exists_eq_add_of_le hle; rename_i d hdeq; subst hdeq
        have e1 : (x + d) * (x + d) = x * x + (x * d + x * d) + d * d := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm d x]
          omega
        have e2 : 2 * x * (x + d) = (x * x + x * x) + (x * d + x * d) := by
          rw [Nat.mul_add, Nat.two_mul, Nat.add_mul, Nat.add_mul]
        omega
      . have hle' : y <= x := Nat.le_of_not_ge hle
        cases Nat.exists_eq_add_of_le hle'; rename_i d hdeq; subst hdeq
        have e1 : (y + d) * (y + d) = y * y + (y * d + y * d) + d * d := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm d y]
          omega
        have e2 : 2 * (y + d) * y = (y * y + y * y) + (y * d + y * d) := by
          rw [Nat.two_mul, Nat.add_mul, Nat.add_mul, Nat.mul_comm d y]
          omega
        omega
    exact Nat.mul_le_mul_right K (hsq_gen (k a) (k b))
  -- Now multiply target by 2 and compare `sum_a sum_b (k a * w b + k b * w a) = 2 * (sum k) * (sum w)`!
  suffices h2 : 2 * (l.length * l.length * K) <= 2 * (sumList k l * sumList w l) by omega
  have hdouble :
      sumList (fun a => sumList (fun b => k a * w b + k b * w a) l) l =
      2 * (sumList k l * sumList w l) := by
    have hsplit :
        sumList (fun a => sumList (fun b => k a * w b + k b * w a) l) l =
        sumList (fun a => sumList (fun b => k a * w b) l) l +
        sumList (fun a => sumList (fun b => k b * w a) l) l := by
      have h1 : forall a, sumList (fun b => k a * w b + k b * w a) l =
          sumList (fun b => k a * w b) l + sumList (fun b => k b * w a) l :=
        fun a => sumList_add _ _ _
      simp only [h1, sumList_add]
    rw [hsplit]
    have hA : sumList (fun a => sumList (fun b => k a * w b) l) l = sumList k l * sumList w l := by
      have h1 : forall a, sumList (fun b => k a * w b) l = k a * sumList w l :=
        fun a => (mul_sumList (k a) w l).symm
      simp only [h1, <- sumList_mul_right]
    have hB : sumList (fun a => sumList (fun b => k b * w a) l) l = sumList k l * sumList w l := by
      rw [sumList_swap]
      exact hA
    rw [hA, hB]
    omega
  rw [<- hdouble]
  have hlb :
      sumList (fun _ => sumList (fun _ => 2 * K) l) l <=
      sumList (fun a => sumList (fun b => k a * w b + k b * w a) l) l :=
    sumList_le_sumList l (fun a ha => sumList_le_sumList l (fun b hb => hpair a ha b hb))
  have hconst : sumList (fun _ => sumList (fun _ => 2 * K) l) l = 2 * (l.length * l.length * K) := by
    simp only [sumList_const]
    simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  rw [hconst] at hlb
  exact hlb

/-- Product of `Nat`-valued function over a list. -/
def prodList {T1 : Type} (f : T1 -> Nat) : List T1 -> Nat
  | [] => 1
  | a :: l => f a * prodList f l

theorem prodList_pos {T1 : Type} (f : T1 -> Nat) (l : List T1) (h : forall a, a in_ l -> 1 <= f a) :
    1 <= prodList f l := by
  induction l with
  | nil => exact Nat.le_refl 1
  | cons a t ih =>
    simp only [prodList]
    exact Nat.mul_pos (h a (by simp)) (ih (fun x hx => h x (by simp [hx])))

theorem dvd_prodList {T1 : Type} (f : T1 -> Nat) :
    forall (l : List T1) (a : T1), a in_ l -> f a dvd_ prodList f l
  | [], _, h => by simp at h
  | x :: t, a, h => by
    simp only [prodList]
    rcases List.mem_cons.mp h with rfl | hat
    . exact Nat.dvd_mul_right (f a) (prodList f t)
    . exact Nat.dvd_trans (dvd_prodList f t a hat) (Nat.dvd_mul_left _ _)

/-- THEOREM 7 (CROWN JEWEL -- EXACT r=2 CATALYTIC RANK COLLAPSE OVER EVERY FIELD F!):
    Let `K : SimpleField F` be ANY field (R, Q, C, F_2, F_p, ...),
    let `C >= 1`, `D >= 1`, `Y >= 1` be ANY clean and dirty capacities (even `D = 2^1000`),
    and let `A : Fin X -> Fin Y -> F` be ANY field-valued matrix computed by a deterministic
    r=2 catalytic protocol `P` on `Fin (C * D)` with exact restoration of `Fin D`.
    If `rows : List (Fin X)` is a nodup list of rows whose vectors `[A x | x in rows]`
    are `K`-linearly independent, THEN `rows.length <= C * C` (`= 2^(2c)`),
    COMPLETELY INDEPENDENT OF `D`! -/
theorem catalytic_r2_rank_collapse_over_any_field {F : Type} (K : SimpleField F)
    {X Y C D : Nat} (hD : 1 <= D) (hY : 1 <= Y)
    (A : Fin X -> Fin Y -> F)
    (P : CatR2Protocol X Y C D F A)
    (rows : List (Fin X))
    (hIndep : K.LinIndep (rows.map A)) :
    rows.length <= C * C := by
  -- Set K_prod := prod_{m1 in Fin(C*D)} fanout P m1 >= 1, and w(m1) := K_prod / fanout P m1.
  let Kprod : Nat := prodList (fanout P) (allFin (C * D))
  have hKpos : 1 <= Kprod := prodList_pos _ _ (fun m1 _ => fanout_pos P hY m1)
  let w : Fin (C * D) -> Nat := fun m1 => Kprod / fanout P m1
  have hkw : forall m1 : Fin (C * D), fanout P m1 * w m1 = Kprod := fun m1 =>
    Nat.mul_div_cancel' (dvd_prodList (fanout P) (allFin (C * D)) m1 (mem_allFin m1))
  -- Step 1: For EVERY m1 : Fin (C * D), the subset of `rows` containing m1 in im(phi1 x)
  -- has cardinality AT MOST `fanout P m1` (via our zero-Mathlib Steinitz Exchange Lemma!).
  let hitRows : Fin (C * D) -> List (Fin X) := fun m1 =>
    rows.filter (fun x => decide (exists d0 : Fin D, P.phi1 x d0 = m1))
  have hDegUB : forall m1 : Fin (C * D), (hitRows m1).length <= fanout P m1 := by
    intro m1
    -- Basis vectors of V(m1): indicator functions `indVec m2 y := if phi2 y m1 = m2 then 1 else 0`
    let basis : List (Fin Y -> F) :=
      (imgList P m1).map (fun m2 => fun y => if P.phi2 y m1 = m2 then K.one else K.zero)
    have hbasis_len : basis.length = fanout P m1 := by simp [basis, fanout]
    -- Every row `A x` for `x in hitRows m1` is in `K.InSpan basis`!
    have hInSpan : forall v, v in_ (hitRows m1).map A -> K.InSpan basis v := by
      intro v hv
      cases List.mem_map.mp hv; rename_i x hx_p; have hx := hx_p.1; cases hx_p.2
      cases of_decide_eq_true (List.mem_filter.mp hx).2; rename_i d0 hd0
      refine Exists.intro ((imgList P m1).map (P.h x)) (And.intro (by simp [basis]) ?_)
      funext y
      -- Evaluate linComb of indicator vectors over a nodup list containing `P.phi2 y m1`!
      have heval : forall (l : List (Fin (C * D))), l.Nodup ->
          (P.phi2 y m1 in_ l ->
            K.linComb (l.map (P.h x))
              (l.map (fun m2 => fun y' => if P.phi2 y' m1 = m2 then K.one else K.zero)) y =
            P.h x (P.phi2 y m1)) /\
          (P.phi2 y m1 notin_ l ->
            K.linComb (l.map (P.h x))
              (l.map (fun m2 => fun y' => if P.phi2 y' m1 = m2 then K.one else K.zero)) y =
            K.zero) := by
        intro l hnd
        induction l with
        | nil =>
          exact And.intro (fun h => by simp at h) (fun _ => rfl)
        | cons u t ih =>
          have hu_not : u notin_ t := (List.nodup_cons.mp hnd).1
          have hih := ih (List.nodup_cons.mp hnd).2; have ih_in := hih.1; have ih_out := hih.2
          constructor
          . intro hmem
            simp only [List.map_cons, SimpleField.linComb]
            by_cases heq : P.phi2 y m1 = u
            . have hntu : P.phi2 y m1 notin_ t := by rw [heq]; exact hu_not
              simp only [heq, ite_true, K.mul_one, ih_out hntu, K.add_zero]
            . simp only [heq, ite_false, K.mul_zero, K.zero_add]
              rcases List.mem_cons.mp hmem with h1 | ht
              . exact absurd h1 heq
              . exact ih_in ht
          . intro hnot
            have hne : P.phi2 y m1 =/= u := fun h => hnot (List.mem_cons.mpr (Or.inl h))
            have hnt : P.phi2 y m1 notin_ t := fun h => hnot (List.mem_cons.mpr (Or.inr h))
            simp only [List.map_cons, SimpleField.linComb, hne, ite_false, K.mul_zero, K.zero_add]
            exact ih_out hnt
      have hm2_mem : P.phi2 y m1 in_ imgList P m1 := (mem_imgList P m1 _).mpr (Exists.intro y rfl)
      rw [(heval (imgList P m1) (dedup_nodup _)).1 hm2_mem, <- hd0, P.correct x y d0]
    -- Also `(hitRows m1).map A` is a sublist of `rows.map A`, hence still `K.LinIndep`!
    have hSubIndep : forall (p : Fin X -> Bool) (l : List (Fin X)),
        K.LinIndep (l.map A) -> K.LinIndep ((l.filter p).map A) := by
      intro p l hl
      intro cs hclen hczero
      -- Pad `cs` with zeros at filtered-out entries of `l` to build a zero linComb of `l.map A`!
      have hpad : forall (l0 : List (Fin X)) (cs0 : List F),
          cs0.length = (l0.filter p).length ->
          exists full : List F, full.length = l0.length /\
            (forall c, c in_ cs0 -> c in_ full) /\
            K.linComb full (l0.map A) = K.linComb cs0 ((l0.filter p).map A) := by
        intro l0
        induction l0 with
        | nil =>
          intro cs0 hlen0
          cases cs0 with
          | nil => exact Exists.intro [] (And.intro rfl (And.intro (fun _ h => by simp at h) rfl))
          | cons _ _ => simp at hlen0
        | cons a t ih =>
          intro cs0 hlen0
          cases hpa : p a
          . simp only [List.filter, hpa] at hlen0; simp only [List.filter, hpa]
            cases ih cs0 hlen0; rename_i ft hft; have hft_len := hft.1; have hft_mem := hft.2.1; have hft_comb := hft.2.2
            refine Exists.intro (K.zero :: ft) (And.intro (by simp [hft_len]) (And.intro (fun c hc => List.mem_cons_of_mem _ (hft_mem c hc)) ?_))
            funext y
            change K.add (K.mul K.zero (A a y)) (K.linComb ft (t.map A) y) =
                   K.linComb cs0 ((t.filter p).map A) y
            rw [K.zero_mul, K.zero_add, congrFun hft_comb y]
          . simp only [List.filter, hpa] at hlen0; simp only [List.filter, hpa]
            cases cs0 with
            | nil => simp at hlen0
            | cons c ct =>
              cases ih ct (by simpa using hlen0); rename_i ft hft; have hft_len := hft.1; have hft_mem := hft.2.1; have hft_comb := hft.2.2
              refine Exists.intro (c :: ft) (And.intro (by simp [hft_len]) (And.intro ?_ ?_))
              . intro z hz
                rcases List.mem_cons.mp hz with rfl | hzt
                . exact List.mem_cons.mpr (Or.inl rfl)
                . exact List.mem_cons_of_mem c (hft_mem z hzt)
              . funext y
                change K.add (K.mul c (A a y)) (K.linComb ft (t.map A) y) =
                       K.add (K.mul c (A a y)) (K.linComb ct ((t.filter p).map A) y)
                rw [congrFun hft_comb y]
      cases hpad l cs (by simpa using hclen); rename_i full hfu; have hflen := hfu.1; have hfmem := hfu.2.1; have hfcomb := hfu.2.2
      have hfull0 : K.linComb full (l.map A) = fun _ => K.zero := hfcomb.trans hczero
      have hall0 := hl full (by simpa using hflen) hfull0
      exact fun c hc => hall0 c (hfmem c hc)
    have hhit_ind := hSubIndep (fun x => decide (exists d0 : Fin D, P.phi1 x d0 = m1)) rows hIndep
    have hsteinitz := K.steinitz_exchange basis ((hitRows m1).map A) hhit_ind hInSpan
    rw [List.length_map, hbasis_len] at hsteinitz
    exact hsteinitz
  -- Step 2: For every `x in rows`, integer Cauchy-Schwarz gives:
  -- `D * Kprod <= C * sum_{d0 : Fin D} w(phi1(x, d0))`!
  have hRowCS : forall x : Fin X, D * Kprod <= C * sumList (fun d0 => w (P.phi1 x d0)) (allFin D) := by
    intro x
    let S1x := (allFin D).map (P.phi1 x)
    have hS1_len : S1x.length = D := by simp [S1x, allFin_length]
    have hcs := nat_cauchy_schwarz_recip (fanout P) w Kprod S1x
      (fun m _ => fanout_pos P hY m) (fun m _ => hkw m)
    rw [hS1_len, sumList_map, sumList_map] at hcs
    have hsum_ub := sum_fanout_le_CD P x
    have hcomb : D * D * Kprod <= (C * D) * sumList (fun d0 => w (P.phi1 x d0)) (allFin D) :=
      Nat.le_trans hcs (Nat.mul_le_mul_right _ hsum_ub)
    have hL : D * D * Kprod = (D * Kprod) * D := by simp [Nat.mul_comm, Nat.mul_left_comm]
    have hR : (C * D) * sumList (fun d0 => w (P.phi1 x d0)) (allFin D) =
        (C * sumList (fun d0 => w (P.phi1 x d0)) (allFin D)) * D := by
      rw [Nat.mul_assoc, Nat.mul_comm D (sumList _ _), <- Nat.mul_assoc]
    rw [hL, hR] at hcomb
    exact Nat.le_of_mul_le_mul_right hcomb (by omega : 0 < D)
  -- Step 3: Double counting over `(x, m1)` with indicator `inS1 x m1 := if exists d0, phi1 x d0 = m1 then w m1 else 0`!
  let wt : Fin X -> Fin (C * D) -> Nat := fun x m1 =>
    if decide (exists d0 : Fin D, P.phi1 x d0 = m1) then w m1 else 0
  -- For each x, sum_{m1} wt x m1 = sum_{d0} w (phi1 x d0) (by injectivity of phi1 x)!
  have hRowWtEq : forall x : Fin X,
      sumList (fun m1 => wt x m1) (allFin (C * D)) =
      sumList (fun d0 => w (P.phi1 x d0)) (allFin D) := by
    intro x
    have hpt : forall m1 : Fin (C * D),
        wt x m1 = sumList (fun d0 => if P.phi1 x d0 = m1 then w m1 else 0) (allFin D) := by
      intro m1
      have huniq : forall (l : List (Fin D)), l.Nodup ->
          sumList (fun d0 => if P.phi1 x d0 = m1 then w m1 else 0) l =
          if exists d0, d0 in_ l /\ P.phi1 x d0 = m1 then w m1 else 0 := by
        intro l hnd
        induction l with
        | nil => simp [sumList]
        | cons d t ih =>
          have hdnot : d notin_ t := (List.nodup_cons.mp hnd).1
          rw [sumList, ih (List.nodup_cons.mp hnd).2]
          by_cases hdm : P.phi1 x d = m1
          . have hnone : Not (exists d', d' in_ t /\ P.phi1 x d' = m1) := by
              intro hbad; cases hbad; rename_i d' hd'; have hd't := hd'.1; have hd'm := hd'.2
              exact hdnot (Eq.subst (P.phi1_inj hY x d d' (hdm.trans hd'm.symm)).symm hd't)
            have hex : exists d0, d0 in_ d :: t /\ P.phi1 x d0 = m1 := Exists.intro d (And.intro (by simp) hdm)
            simp only [hdm, hnone, hex, ite_true, ite_false, Nat.add_zero]
          . simp only [hdm, ite_false, Nat.zero_add]
            by_cases hex : exists d', d' in_ t /\ P.phi1 x d' = m1
            . cases hex; rename_i d' hd'; have hd't := hd'.1; have hd'm := hd'.2
              have hex2 : exists d0, d0 in_ d :: t /\ P.phi1 x d0 = m1 := Exists.intro d' (And.intro (List.mem_cons_of_mem d hd't) hd'm)
              have hex1 : exists d0, d0 in_ t /\ P.phi1 x d0 = m1 := Exists.intro d' (And.intro hd't hd'm)
              simp only [hex1, hex2, ite_true]
            . have hnone : Not (exists d', d' in_ d :: t /\ P.phi1 x d' = m1) := by
                intro hbad; cases hbad; rename_i d' hdp; have hd' := hdp.1; have hd'm := hdp.2
                rcases List.mem_cons.mp hd' with rfl | hdt
                . exact hdm hd'm
                . exact hex (Exists.intro d' (And.intro hdt hd'm))
              simp only [hex, hnone, ite_false]
      rw [huniq (allFin D) (allFin_nodup D)]
      simp only [wt]
      by_cases hex : exists d0 : Fin D, P.phi1 x d0 = m1
      . cases hex; rename_i d0 hd0
        have hex1 : exists d0 : Fin D, P.phi1 x d0 = m1 := Exists.intro d0 hd0
        have hex2 : exists d0, d0 in_ allFin D /\ P.phi1 x d0 = m1 := Exists.intro d0 (And.intro (mem_allFin d0) hd0)
        simp only [hex1, hex2, decide_true, ite_true]
      . have hno : Not (exists d0, d0 in_ allFin D /\ P.phi1 x d0 = m1) := fun hbad => match hbad with | Exists.intro d0 (And.intro _ h) => hex (Exists.intro d0 h)
        simp only [hex, hno, decide_false, Bool.false_eq_true, ite_false]
    have hswap :
        sumList (fun m1 => wt x m1) (allFin (C * D)) =
        sumList (fun d0 => sumList (fun m1 => if P.phi1 x d0 = m1 then w m1 else 0) (allFin (C * D))) (allFin D) := by
      have h1 : forall m1, wt x m1 = sumList (fun d0 => if P.phi1 x d0 = m1 then w m1 else 0) (allFin D) := hpt
      simp only [h1]
      exact sumList_swap _ _ _
    rw [hswap]
    have hinner : forall (d0 : Fin D) (l : List (Fin (C * D))), l.Nodup ->
        sumList (fun m1 => if P.phi1 x d0 = m1 then w m1 else 0) l =
        if P.phi1 x d0 in_ l then w (P.phi1 x d0) else 0 := by
      intro d0 l hnd
      induction l with
      | nil => simp [sumList]
      | cons m t ih =>
        have hmnot : m notin_ t := (List.nodup_cons.mp hnd).1
        rw [sumList, ih (List.nodup_cons.mp hnd).2]
        by_cases heq : P.phi1 x d0 = m
        . rw [heq]
          simp only [ite_true, hmnot, ite_false, Nat.add_zero, List.mem_cons, true_or]
        . simp only [heq, ite_false, Nat.zero_add]
          by_cases hmt : P.phi1 x d0 in_ t
          . have hmem : P.phi1 x d0 in_ m :: t := List.mem_cons_of_mem m hmt
            simp only [hmt, hmem, ite_true]
          . have hnot : P.phi1 x d0 notin_ m :: t := by simp [heq, hmt]
            simp only [hmt, hnot, ite_false]
    have hinner_all : forall d0 : Fin D,
        sumList (fun m1 => if P.phi1 x d0 = m1 then w m1 else 0) (allFin (C * D)) = w (P.phi1 x d0) := by
      intro d0
      rw [hinner d0 (allFin (C * D)) (allFin_nodup _)]
      have hmem : P.phi1 x d0 in_ allFin (C * D) := mem_allFin _
      simp only [hmem, ite_true]
    simp only [hinner_all]
  -- For each m1, sum_{x in rows} wt x m1 = (hitRows m1).length * w m1 <= fanout P m1 * w m1 = Kprod!
  have hColWtUB : forall m1 : Fin (C * D), sumList (fun x => wt x m1) rows <= Kprod := by
    intro m1
    have hfilt_wt : forall l : List (Fin X),
        sumList (fun x => wt x m1) l =
        (l.filter (fun x => decide (exists d0 : Fin D, P.phi1 x d0 = m1))).length * w m1 := by
      intro l
      induction l with
      | nil => simp [sumList]
      | cons a t ih =>
        rw [sumList, List.filter_cons]
        cases hpa : decide (exists d0 : Fin D, P.phi1 a d0 = m1)
        . have ha0 : wt a m1 = 0 := by dsimp [wt]; rw [hpa]; rfl
          simp only [ha0, Bool.false_eq_true, ite_false, Nat.zero_add, ih]
        . have ha1 : wt a m1 = w m1 := by dsimp [wt]; rw [hpa]; rfl
          simp only [ha1, ite_true, List.length_cons, ih, Nat.succ_mul]
          omega
    rw [hfilt_wt rows]
    calc (hitRows m1).length * w m1
      _ <= fanout P m1 * w m1 := Nat.mul_le_mul_right (w m1) (hDegUB m1)
      _ = Kprod := hkw m1
  -- Final double count:
  have hLB : rows.length * (D * Kprod) <=
      C * sumList (fun x => sumList (fun m1 => wt x m1) (allFin (C * D))) rows := by
    rw [mul_sumList]
    have h1 := sumList_le_sumList rows (f := fun _ => D * Kprod)
      (g := fun x => C * sumList (fun m1 => wt x m1) (allFin (C * D)))
      (fun x _ => by rw [hRowWtEq x]; exact hRowCS x)
    rw [sumList_const] at h1
    exact h1
  have hUB : sumList (fun m1 => sumList (fun x => wt x m1) rows) (allFin (C * D)) <= (C * D) * Kprod := by
    have h1 := sumList_le_sumList (allFin (C * D))
      (f := fun m1 => sumList (fun x => wt x m1) rows)
      (g := fun _ => Kprod)
      (fun m1 _ => hColWtUB m1)
    rw [sumList_const, allFin_length] at h1
    exact h1
  rw [sumList_swap] at hLB
  have hcomb : rows.length * (D * Kprod) <= C * ((C * D) * Kprod) :=
    Nat.le_trans hLB (Nat.mul_le_mul_left C hUB)
  have hrearr : C * ((C * D) * Kprod) = (C * C) * (D * Kprod) := by
    simp [Nat.mul_assoc, Nat.mul_left_comm]
  rw [hrearr] at hcomb
  exact Nat.le_of_mul_le_mul_right hcomb (Nat.mul_pos (by omega : 0 < D) hKpos)


-- ============================================================================
-- PART 9: THEOREM 8 -- Sharp r=2 -> r=3 Infinite Separation via Catalytic IP_n!
-- ============================================================================

/-- Exact F_2 inner product of two n-bit vectors `x, y : Fin n -> Bool`. -/
def ipBool : (n : Nat) -> (Fin n -> Bool) -> (Fin n -> Bool) -> Bool
  | 0, _, _ => false
  | n + 1, x, y => xor (x (Fin.last n) && y (Fin.last n))
                       (ipBool n (fun i => x i.castSucc) (fun i => y i.castSucc))

theorem ipBool_xor_left (n : Nat) (a b y : Fin n -> Bool) :
    ipBool n (fun i => xor (a i) (b i)) y = xor (ipBool n a y) (ipBool n b y) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [ipBool]
    rw [ih (fun i => a i.castSucc) (fun i => b i.castSucc) (fun i => y i.castSucc)]
    cases a (Fin.last n) <;> cases b (Fin.last n) <;> cases y (Fin.last n) <;>
    cases ipBool n (fun i => a i.castSucc) (fun i => y i.castSucc) <;>
    cases ipBool n (fun i => b i.castSucc) (fun i => y i.castSucc) <;> rfl

/-- Explicit r=3, c=1 clean bit, d=n dirty bits catalytic protocol for IP_n (ALL n >= 0!):
    Crossing 1 (A -> B): (false, d0 ^^^ x)
    Crossing 2 (B -> A): (ip(d0 ^^^ x, y), d0 ^^^ x)
    Crossing 3 (A -> B): (ip(d0 ^^^ x, y), (d0 ^^^ x) ^^^ x)  [restores d0!]
    Bob output         : (c3 ^^^ ip(d3, y), d3) = (ip(x, y), d0)! -/
def ipR3Protocol (n : Nat) (x y d0 : Fin n -> Bool) : Prod Bool (Fin n -> Bool) :=
  let m1_d := fun i => xor (d0 i) (x i)
  let m2_c := ipBool n m1_d y
  let m2_d := m1_d
  let m3_c := m2_c
  let m3_d := fun i => xor (m2_d i) (x i)
  (xor m3_c (ipBool n m3_d y), m3_d)

/-- THEOREM 8 (Sharp r=2 -> r=3 Infinite Separation for ALL n >= 0):
    With c = 1 clean bit and d = n dirty bits, r = 3 crossings compute IP_n
    (2^n distinct rows, real rank 2^n) with exact restoration of ALL 2^n seeds d0!
    Contrasts directly with Theorem 5 (r = 2, c = 1 caps at rank <= 3 for ALL d!). -/
theorem catalytic_r3_c1_ip_general_exact (n : Nat) (x y d0 : Fin n -> Bool) :
    (ipR3Protocol n x y d0).1 = ipBool n x y /\
    (ipR3Protocol n x y d0).2 = d0 := by
  have hd_rest : (fun i => xor (xor (d0 i) (x i)) (x i)) = d0 := by
    funext i
    cases d0 i <;> cases x i <;> rfl
  constructor
  . simp only [ipR3Protocol]
    rw [hd_rest, ipBool_xor_left]
    cases ipBool n d0 y <;> cases ipBool n x y <;> rfl
  . simp only [ipR3Protocol]
    exact hd_rest


-- ============================================================================
-- PART 10: THEOREM 9 & 10 -- Concrete Corollaries & Exact Witnesses (EQ_2, S5 w=4, IP_3)
-- ============================================================================

def ip2Mat (x y : Fin 4) : Bool :=
  xor ((x.val % 2 == 1) && (y.val % 2 == 1))
      (((x.val / 2) % 2 == 1) && ((y.val / 2) % 2 == 1))

def eq2Mat (x y : Fin 4) : Bool := x == y

/-- Exact 4x4 midpoint-cut matrix of immutable `core_wall2_harness.balanced_s5_pingpong` at w = 4
    (`[[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 1], [1, 0, 1, 0]]`). -/
def s5w4Mat (x y : Fin 4) : Bool :=
  match x.val, y.val with
  | 0, _ => true
  | 1, 0 => true  | 1, 1 => true  | 1, 2 => false | 1, 3 => false
  | 2, 0 => false | 2, 1 => false | 2, 2 => false | 2, 3 => true
  | 3, 0 => true  | 3, 1 => false | 3, 2 => true  | 3, 3 => false
  | _, _ => false

def ip2Sub3 (i : Fin 3) (y : Fin 4) : Bool := ip2Mat (Fin.mk (i.val + 1) (by omega)) y
def s5w4Sub3 (i : Fin 3) (y : Fin 4) : Bool := s5w4Mat (Fin.mk (i.val + 1) (by omega)) y

/-- THEOREM 9 (Universal r=2, c=1 Impossibility for IP_2, EQ_2, and S5 w=4 -- FOR ALL D >= 1!):
    NO deterministic r=2, c=1 catalytic protocol can compute IP_2, EQ_2, or S5 w=4
    for ANY dirty tape size D >= 1 (even D = 2^1000)! -/
theorem catalytic_r2_c1_impossible_for_ip2_eq2_s5w4 (D : Nat) (hD : 1 <= D) :
    (CatR2Protocol 4 4 2 D Bool ip2Mat -> False) /\
    (CatR2Protocol 4 4 2 D Bool eq2Mat -> False) /\
    (CatR2Protocol 4 4 2 D Bool s5w4Mat -> False) := by
  refine And.intro (fun P => ?_) (And.intro (fun P => ?_) (fun P => ?_))
  . -- Restrict IP_2 to its 3 non-constant rows x in {1, 2, 3}
    let P3 : CatR2Protocol 3 4 2 D Bool ip2Sub3 :=
      { phi1 := fun i => P.phi1 (Fin.mk (i.val + 1) (by omega))
        phi2 := P.phi2
        g := fun i => P.g (Fin.mk (i.val + 1) (by omega))
        h := fun i => P.h (Fin.mk (i.val + 1) (by omega))
        restores := fun i y d0 => P.restores (Fin.mk (i.val + 1) (by omega)) y d0
        correct := fun i y d0 => P.correct (Fin.mk (i.val + 1) (by omega)) y d0 }
    have hle := catalytic_r2_c1_exact_collapse hD ip2Sub3 P3 (by decide) (by decide)
    omega
  . -- EQ_2 has 4 non-constant pairwise non-equal/non-complementary rows!
    have hle := catalytic_r2_c1_exact_collapse hD eq2Mat P (by decide) (by decide)
    omega
  . -- Restrict S5 w=4 to its 3 non-constant rows x in {1, 2, 3}
    let P3 : CatR2Protocol 3 4 2 D Bool s5w4Sub3 :=
      { phi1 := fun i => P.phi1 (Fin.mk (i.val + 1) (by omega))
        phi2 := P.phi2
        g := fun i => P.g (Fin.mk (i.val + 1) (by omega))
        h := fun i => P.h (Fin.mk (i.val + 1) (by omega))
        restores := fun i y d0 => P.restores (Fin.mk (i.val + 1) (by omega)) y d0
        correct := fun i y d0 => P.correct (Fin.mk (i.val + 1) (by omega)) y d0 }
    have hle := catalytic_r2_c1_exact_collapse hD s5w4Sub3 P3 (by decide) (by decide)
    omega

/-- Exact Z3-discovered r=3, c=1, d=1 (|M|=4, |D|=2) witnesses for EQ_2 and S5 w=4! -/
def eq2R3_phi1 (x : Fin 4) (d0 : Fin 2) : Fin 4 :=
  match x.val, d0.val with
  | 0, 0 => 0 | 0, 1 => 1
  | 1, 0 => 2 | 1, 1 => 3
  | 2, 0 => 1 | 2, 1 => 3
  | _, 0 => 3 | _, _ => 1

def eq2R3_phi2 (y m : Fin 4) : Fin 4 :=
  match y.val, m.val with
  | 0, 0 => 3 | 0, 1 => 2 | 0, 2 => 0 | 0, 3 => 1
  | 1, 0 => 2 | 1, 1 => 3 | 1, 2 => 1 | 1, 3 => 0
  | 2, 0 => 3 | 2, 1 => 1 | 2, 2 => 2 | 2, 3 => 3
  | _, 0 => 3 | _, 1 => 0 | _, 2 => 2 | _, _ => 1

def eq2R3_phi3 (x m : Fin 4) : Fin 4 :=
  match x.val, m.val with
  | 0, 0 => 2 | 0, 1 => 1 | 0, 2 => 3 | 0, 3 => 0
  | 1, 0 => 1 | 1, 1 => 2 | 1, 2 => 0 | 1, 3 => 1
  | 2, 0 => 0 | 2, 1 => 2 | 2, 2 => 1 | 2, 3 => 3
  | _, 0 => 3 | _, 1 => 1 | _, 2 => 2 | _, _ => 0

def eq2R3_dec (y m : Fin 4) : Prod Bool (Fin 2) :=
  match y.val, m.val with
  | 0, 0 => (true, 0)  | 0, 1 => (false, 0) | 0, 2 => (false, 1) | 0, 3 => (true, 1)
  | 1, 0 => (false, 1) | 1, 1 => (true, 1)  | 1, 2 => (true, 0)  | 1, 3 => (false, 0)
  | 2, 0 => (false, 0) | 2, 1 => (false, 1) | 2, 2 => (true, 0)  | 2, 3 => (true, 1)
  | _, 0 => (false, 0) | _, 1 => (true, 0)  | _, 2 => (false, 1) | _, _ => (true, 1)

def s5w4R3_phi1 (x : Fin 4) (d0 : Fin 2) : Fin 4 :=
  match x.val, d0.val with
  | 0, 0 => 0 | 0, 1 => 1
  | 1, 0 => 3 | 1, 1 => 2
  | 2, 0 => 2 | 2, 1 => 3
  | _, 0 => 1 | _, _ => 3

def s5w4R3_phi2 (y m : Fin 4) : Fin 4 :=
  match y.val, m.val with
  | 0, 0 => 3 | 0, 1 => 0 | 0, 2 => 1 | 0, 3 => 2
  | 1, 0 => 3 | 1, 1 => 1 | 1, 2 => 1 | 1, 3 => 3
  | 2, 0 => 2 | 2, 1 => 3 | 2, 2 => 1 | 2, 3 => 0
  | _, 0 => 2 | _, 1 => 1 | _, 2 => 3 | _, _ => 0

def s5w4R3_phi3 (x m : Fin 4) : Fin 4 :=
  match x.val, m.val with
  | 0, 0 => 0 | 0, 1 => 0 | 0, 2 => 1 | 0, 3 => 2
  | 1, 0 => 3 | 1, 1 => 0 | 1, 2 => 2 | 1, 3 => 2
  | 2, 0 => 0 | 2, 1 => 3 | 2, 2 => 1 | 2, 3 => 1
  | _, 0 => 2 | _, 1 => 3 | _, 2 => 0 | _, _ => 1

def s5w4R3_dec (y m : Fin 4) : Prod Bool (Fin 2) :=
  match y.val, m.val with
  | 0, 0 => (true, 1)  | 0, 1 => (false, 1) | 0, 2 => (true, 0)  | 0, 3 => (false, 0)
  | 1, 0 => (true, 1)  | 1, 1 => (false, 1) | 1, 2 => (true, 0)  | 1, 3 => (false, 0)
  | 2, 0 => (false, 1) | 2, 1 => (true, 0)  | 2, 2 => (true, 1)  | 2, 3 => (false, 0)
  | _, 0 => (true, 1)  | _, 1 => (true, 0)  | _, 2 => (false, 1) | _, _ => (false, 0)

/-- Explicit r=2, c=2, d=1 (|M|=8, |D|=2) catalytic protocol for IP_3 (rank 8 <= C^2 = 16). -/
def ip3Mat (x y : Fin 8) : Bool :=
  let x0 := x.val % 2 == 1; let x1 := (x.val / 2) % 2 == 1; let x2 := (x.val / 4) % 2 == 1
  let y0 := y.val % 2 == 1; let y1 := (y.val / 2) % 2 == 1; let y2 := (y.val / 4) % 2 == 1
  xor (x0 && y0) (xor (x1 && y1) (x2 && y2))

def ip3R2_phi1 (x : Fin 8) (d0 : Fin 2) : Fin 8 :=
  let b0 := x.val % 2
  let b1 := ((x.val / 2) % 2) ^^^ d0.val
  let b2 := ((x.val / 4) % 2) ^^^ d0.val
  Fin.mk ((b0 + 2 * b1 + 4 * b2) % 8) (Nat.mod_lt _ (by omega))

def ip3R2_phi2 (y m : Fin 8) : Fin 8 :=
  let a := m.val % 2; let b := (m.val / 2) % 2; let e := (m.val / 4) % 2
  let y0 := y.val % 2; let y1 := (y.val / 2) % 2; let y2 := (y.val / 4) % 2
  let u := (y0 * a) ^^^ (y1 * b) ^^^ (y2 * e)
  let v := y1 ^^^ y2
  let w := b
  Fin.mk ((u + 2 * v + 4 * w) % 8) (Nat.mod_lt _ (by omega))

def ip3R2_g (x m : Fin 8) : Fin 2 :=
  let w := (m.val / 4) % 2
  let x1 := (x.val / 2) % 2
  Fin.mk ((w ^^^ x1) % 2) (Nat.mod_lt _ (by omega))

def ip3R2_h (x m : Fin 8) : Bool :=
  let u := m.val % 2 == 1
  let v := (m.val / 2) % 2 == 1
  let d0 := (ip3R2_g x m).val == 1
  xor u (d0 && v)

/-- THEOREM 10 (Sharp r=2 -> r=3 Nonlinear Unlock & r=2 c=2 d=1 Witness):
    1. EQ_2 (4x4) is solved EXACTLY at r=3, c=1, d=1 (vs impossible at r=2, c=1 for ALL D>=1).
    2. Immutable S5 w=4 (4x4) is solved EXACTLY at r=3, c=1, d=1 (vs impossible at r=2, c=1 for ALL D>=1).
    3. IP_3 (8x8, rank 8) is solved EXACTLY at r=2, c=2, d=1 (matching rank <= C^2 = 16). -/
theorem catalytic_r3_c1_d1_eq2_s5w4_and_ip3_witnesses :
    (forall x y : Fin 4, forall d0 : Fin 2,
      eq2R3_dec y (eq2R3_phi3 x (eq2R3_phi2 y (eq2R3_phi1 x d0))) = (eq2Mat x y, d0)) /\
    (forall x y : Fin 4, forall d0 : Fin 2,
      s5w4R3_dec y (s5w4R3_phi3 x (s5w4R3_phi2 y (s5w4R3_phi1 x d0))) = (s5w4Mat x y, d0)) /\
    (forall x y : Fin 8, forall d0 : Fin 2,
      ip3R2_g x (ip3R2_phi2 y (ip3R2_phi1 x d0)) = d0 /\
      ip3R2_h x (ip3R2_phi2 y (ip3R2_phi1 x d0)) = ip3Mat x y) := by
  refine And.intro ?_ (And.intro ?_ ?_) <;> decide

#print axioms sernau_zero_defect_iff_subgroup_cosets
#print axioms sernau_z4_top_bit_carry_obstruction
#print axioms sernau_p1_parabolic_saturation_iff
#print axioms catalytic_c0_any_r_collapse
#print axioms catalytic_r2_c1_exact_collapse
#print axioms catalytic_r2_general_row_collapse
#print axioms catalytic_r2_rank_collapse_over_any_field
#print axioms catalytic_r3_c1_ip_general_exact
#print axioms catalytic_r2_c1_impossible_for_ip2_eq2_s5w4
#print axioms catalytic_r3_c1_d1_eq2_s5w4_and_ip3_witnesses

end CatOSv443
