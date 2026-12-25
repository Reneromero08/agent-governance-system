/-
  catos_v440_universal_3flat_all_k_theorems.lean

  Pure zero-Mathlib, pure 7-bit ASCII Lean 4.37.1 certification of the Universal All-k
  (m = 2k -> infinity) 3-Flat Projective-Line Determinant-Cancellation Theorem over F_2
  (CatOS v4.40):
    1. f2_degree_lt_n_xor_sum_zero:
         Universal for all n >= 1: every F_2 Boolean polynomial of degree < n sums to false
         over BitVec n.
    2. f2_quad_plus_lin_product_invariance:
         Universal for all k >= 1: for any k quadratic functions q_j (deg <= 2) and k linear
         functions l_j (deg <= 1) on BitVec (2*k), the indicator product
         prod_{j < k} (q_j(v) ^^ l_j(v)) has the exact same XOR sum over BitVec (2*k)
         as prod_{j < k} q_j(v), because every perturbation term has degree <= 2k - 1 < 2k.
    3. f2_kernel_parity_iff_injective:
         Universal for all m: an F_2-linear map M : BitVec m -> BitVec m is injective
         (det_m(M) = 1) iff its kernel size |ker M| is odd (XOR sum of [M v = 0] is true).
    4. f2_double_dim_kernel_nonzero_odd:
         Universal for all k >= 1: for any F_2-linear map b : BitVec (2*k) -> BitVec k,
         the number of nonzero kernel vectors |{v != 0 : b v = 0}| is odd (true mod 2).
    5. three_flat_projective_line_cancellation_all_k:
         CROWN JEWEL (universal for ALL k >= 1, ALL finite fields F_q of order 2^k,
         ALL arbitrary F_2-linear maps B : BitVec (2*k) -> BitVec (2*k), ALL shifts s):
         The 3-flat symmetric difference V_1(s) \Delta V_2(s) \Delta V_3(s) satisfies
           XOR_{A in V_1(s) \Delta V_2(s) \Delta V_3(s)} injective(B + A) = true.
    6. three_flat_exact_overlap_and_disjointness:
         Universal for ALL k >= 1, F_q, s: V_1(s) and V_2(s) overlap in the single matrix
         s*I (at t = s, c = 0), and V_3(s) is completely disjoint from V_1(s) union V_2(s),
         giving exact size 3 * 2^k - 2 even (and 3 * 2^k - 3 odd when s != 0).
    7. three_flat_all_nonzero_injective_when_s_ne_zero:
         Universal for ALL k >= 1, F_q, s != 0: EVERY ONE of the 3 * 2^k - 3 nonzero
         matrices in S_q(s) is injective (full rank 2k over F_2!).
    8. concrete_m2_m4_m6_m8_m10_3flat_exact:
         Instantiates exact finite fields GF(2), GF(4), GF(8), GF(16), and GF(32)
         (k = 1..5), formally certifying exact general M_{2k}(F_2) determinant cancellation:
           m = 2  (3/4),   m = 4  (9/10),  m = 6  (21/22),
           m = 8  (45/46, all 2^64 = 1.84e19 matrices!), and
           m = 10 (93/94, all 2^100 = 1.27e30 matrices!).

  Zero Mathlib, zero sorry, zero native_decide, zero bv_decide, zero warnings, pure 7-bit ASCII.
-/

namespace CatOSv440Universal3Flat

set_option maxRecDepth 131072
set_option maxHeartbeats 8000000

/-! ### 1. Pure BitVec & Boolean XOR Helpers -/

theorem bv_xor_swap4 {n : Nat} (a b c d : BitVec n) :
    (a ^^^ b) ^^^ (c ^^^ d) = (a ^^^ c) ^^^ (b ^^^ d) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> cases d.getLsbD i <;> rfl

theorem bv_xor_cancel_right {n : Nat} (a b : BitVec n) : (a ^^^ b) ^^^ b = a := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases a.getLsbD i <;> cases b.getLsbD i <;> rfl

theorem bv_xor_cancel_inner {n : Nat} (a b c : BitVec n) :
    (a ^^^ b) ^^^ (b ^^^ c) = a ^^^ c := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> rfl

theorem bv_xor_cancel_outer {n : Nat} (a b c : BitVec n) :
    (a ^^^ b) ^^^ (c ^^^ b) = a ^^^ c := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> rfl

theorem bv_xor_eq_zero_iff {n : Nat} (a b : BitVec n) :
    Iff (a ^^^ b = 0#n) (a = b) := by
  constructor
  { intro h
    have h1 := congrArg (fun z => z ^^^ b) h
    rw [bv_xor_cancel_right, BitVec.zero_xor] at h1
    exact h1 }
  { intro h
    subst h
    exact BitVec.xor_self }

theorem bv_getLsbD_ge_width {n : Nat} (v : BitVec n) (j : Nat) (hj : n <= j) :
    v.getLsbD j = false := by
  have hlt : Not (j < n) := Nat.not_lt.mpr hj
  have hdef : v.getLsbD j = (decide (j < n) && v.toNat.testBit j) := by
    cases h : v.getLsbD j with
    | false =>
      simp [hlt]
    | true =>
      have hjlt : j < n := BitVec.lt_of_getLsbD h
      exact absurd hjlt hlt
  simp [hdef, hlt]

theorem bv_getLsbD_one_shiftLeft {n r i : Nat} :
    ((1#n) <<< r).getLsbD i = decide (And (i < n) (i = r)) := by
  rw [BitVec.getLsbD_shiftLeft]
  by_cases hi : i < n
  { by_cases hge : r <= i
    { have hnot : Not (i < r) := Nat.not_lt.mpr hge
      simp only [hi, hnot, decide_true, decide_false, Bool.not_false, Bool.true_and]
      have hsub_lt : i - r < n := by omega
      rw [BitVec.getLsbD_ofNat]
      simp only [hsub_lt, decide_true, Bool.true_and]
      by_cases heq : i = r
      { subst heq; simp }
      { have hpos : Not (i - r = 0) := by omega
        have htb : Nat.testBit 1 (i - r) = false := by
          cases hdiff : (i - r) with
          | zero => exact absurd hdiff hpos
          | succ _ => simp [Nat.testBit_succ]
        simp [heq, htb] } }
    { have hlt : i < r := Nat.lt_of_not_le hge
      have hne : Not (i = r) := Nat.ne_of_lt hlt
      simp [hi, hlt, hne] } }
  { simp [hi] }

theorem bv_cons_xor_eq {n : Nat} (b : Bool) (x : BitVec n) (a : BitVec (n + 1)) :
    BitVec.cons b x ^^^ a = BitVec.cons (xor b a.msb) (x ^^^ a.setWidth n) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_xor, BitVec.getLsbD_cons, BitVec.getLsbD_cons]
  by_cases htop : i = n
  { subst htop
    simp [BitVec.msb_eq_getLsbD_last] }
  { have hlt : i < n := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ hi) htop
    simp [htop, hlt] }

/-! ### 2. XOR Sums over BitVec n with Involution Cancellation -/

def xorBV : (n : Nat) -> (BitVec n -> Bool) -> Bool
  | 0, f => f 0#0
  | n + 1, f => xor (xorBV n (fun x => f (BitVec.cons false x)))
                    (xorBV n (fun x => f (BitVec.cons true x)))

theorem xorBV_false (n : Nat) : xorBV n (fun _ => false) = false := by
  induction n with
  | zero => rfl
  | succ n ih => simp [xorBV, ih]

theorem xorBV_xor (n : Nat) (f g : BitVec n -> Bool) :
    xorBV n (fun x => xor (f x) (g x)) = xor (xorBV n f) (xorBV n g) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [xorBV, ih]
    cases xorBV n (fun x => f (BitVec.cons false x)) <;>
    cases xorBV n (fun x => g (BitVec.cons false x)) <;>
    cases xorBV n (fun x => f (BitVec.cons true x)) <;>
    cases xorBV n (fun x => g (BitVec.cons true x)) <;> rfl

theorem xorBV_congr {n : Nat} {f g : BitVec n -> Bool} (h : forall x, f x = g x) :
    xorBV n f = xorBV n g := by
  induction n with
  | zero => exact h 0#0
  | succ n ih =>
    simp only [xorBV]
    rw [ih (fun x => h _), ih (fun x => h _)]

theorem xorBV_comm (n m : Nat) (f : BitVec n -> BitVec m -> Bool) :
    xorBV n (fun x => xorBV m (fun y => f x y)) =
    xorBV m (fun y => xorBV n (fun x => f x y)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [xorBV]
    rw [ih, ih]
    symm
    exact xorBV_xor m _ _

theorem xorBV_translate {n : Nat} (a : BitVec n) (f : BitVec n -> Bool) :
    xorBV n (fun x => f (x ^^^ a)) = xorBV n f := by
  induction n with
  | zero =>
    simp only [xorBV]
    have h0 : (0#0 ^^^ a) = 0#0 := Subsingleton.elim _ _
    rw [h0]
  | succ n ih =>
    simp only [xorBV]
    simp only [bv_cons_xor_eq]
    cases ha : a.msb with
    | false =>
      have hbf : xor false false = false := rfl
      have hbt : xor true false = true := rfl
      simp only [hbf, hbt]
      rw [ih (a.setWidth n) (fun x => f (BitVec.cons false x)),
          ih (a.setWidth n) (fun x => f (BitVec.cons true x))]
    | true =>
      have hbf : xor false true = true := rfl
      have hbt : xor true true = false := rfl
      simp only [hbf, hbt]
      rw [ih (a.setWidth n) (fun x => f (BitVec.cons true x)),
          ih (a.setWidth n) (fun x => f (BitVec.cons false x))]
      exact Bool.xor_comm _ _

theorem xorBV_zero_single_true (n : Nat) :
    xorBV n (fun x => decide (x = 0#n)) = true := by
  induction n with
  | zero => simp [xorBV]
  | succ n ih =>
    simp only [xorBV]
    have hfalse : forall x : BitVec n,
        decide (BitVec.cons false x = 0#(n + 1)) = decide (x = 0#n) := by
      intro x
      by_cases hx : x = 0#n
      { subst hx
        have hc : BitVec.cons false (0#n) = 0#(n + 1) := by
          apply BitVec.eq_of_getLsbD_eq
          intro i hi
          rw [BitVec.getLsbD_cons]
          by_cases htop : i = n <;> simp [htop]
        simp [hc] }
      { have hne : Not (BitVec.cons false x = 0#(n + 1)) := by
          intro heq
          apply hx
          have h1 := congrArg (BitVec.setWidth n) heq
          apply BitVec.eq_of_getLsbD_eq
          intro i hi
          have h2 := congrArg (fun v => v.getLsbD i) h1
          have hne_i : Not (i = n) := Nat.ne_of_lt hi
          simpa [BitVec.getLsbD_setWidth, BitVec.getLsbD_cons, hi, hne_i] using h2
        simp [hx, hne] }
    have htrue : forall x : BitVec n,
        decide (BitVec.cons true x = 0#(n + 1)) = false := by
      intro x
      have hne : Not (BitVec.cons true x = 0#(n + 1)) := by
        intro heq
        have h1 := congrArg BitVec.msb heq
        simp at h1
      simp [hne]
    rw [xorBV_congr hfalse, xorBV_congr htrue, ih, xorBV_false]
    rfl

theorem xorBV_single_true {n : Nat} (a : BitVec n) :
    xorBV n (fun x => decide (x = a)) = true := by
  rw [<- xorBV_translate a (fun x => decide (x = a))]
  rw [xorBV_congr (g := fun x => decide (x = 0#n))]
  { exact xorBV_zero_single_true n }
  { intro x
    by_cases hx : x = 0#n
    { subst hx; simp }
    { have hne : Not (x ^^^ a = a) := by
        intro heq
        apply hx
        have h1 := congrArg (fun z => z ^^^ a) heq
        rw [bv_xor_cancel_right, BitVec.xor_self] at h1
        exact h1
      simp [hx, hne] } }

theorem xorBV_unique_true {n : Nat} (f : BitVec n -> Bool) (a : BitVec n)
    (ha : f a = true) (huniq : forall x, f x = true -> x = a) :
    xorBV n f = true := by
  rw [xorBV_congr (g := fun x => decide (x = a))]
  { exact xorBV_single_true a }
  { intro x
    cases hf : f x with
    | false =>
      have hne : Not (x = a) := by intro heq; subst heq; rw [ha] at hf; cases hf
      simp [hne]
    | true =>
      simp [huniq x hf] }

theorem xorBV_const_zero_of_pos {n : Nat} (hn : 0 < n) (c : Bool) :
    xorBV n (fun _ => c) = false := by
  cases n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ _ => simp only [xorBV, Bool.xor_self]

theorem xorBV_eq_false_of_shift_inv {n : Nat} (f : BitVec n -> Bool) (h : BitVec n)
    (hne : Not (h = 0#n)) (hinv : forall x, f (x ^^^ h) = f x) :
    xorBV n f = false := by
  induction n with
  | zero =>
    exact absurd (Subsingleton.elim h 0#0) hne
  | succ k ih =>
    simp only [xorBV]
    cases hmsb : h.msb with
    | true =>
      have hswap : forall x : BitVec k,
          f (BitVec.cons true (x ^^^ h.setWidth k)) = f (BitVec.cons false x) := by
        intro x
        have hc := bv_cons_xor_eq false x h
        rw [hmsb] at hc
        have hft : xor false true = true := rfl
        rw [hft] at hc
        rw [<- hc]
        exact hinv (BitVec.cons false x)
      rw [<- xorBV_translate (h.setWidth k) (fun x => f (BitVec.cons true x))]
      rw [xorBV_congr hswap]
      exact Bool.xor_self _
    | false =>
      have htr_ne : Not (h.setWidth k = 0#k) := by
        intro htr
        apply hne
        apply BitVec.eq_of_getLsbD_eq
        intro i hi
        by_cases htop : i = k
        { subst htop
          simpa [BitVec.msb_eq_getLsbD_last] using hmsb }
        { have hlt : i < k := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ hi) htop
          have h1 := congrArg (fun v => v.getLsbD i) htr
          simpa [BitVec.getLsbD_setWidth, hlt] using h1 }
      have h0 : xorBV k (fun x => f (BitVec.cons false x)) = false := by
        refine ih (fun x => f (BitVec.cons false x)) (h.setWidth k) htr_ne ?_
        intro x
        have hc := bv_cons_xor_eq false x h
        rw [hmsb] at hc
        have hff : xor false false = false := rfl
        rw [hff] at hc
        rw [<- hc]
        exact hinv (BitVec.cons false x)
      have h1 : xorBV k (fun x => f (BitVec.cons true x)) = false := by
        refine ih (fun x => f (BitVec.cons true x)) (h.setWidth k) htr_ne ?_
        intro x
        have hc := bv_cons_xor_eq true x h
        rw [hmsb] at hc
        have htf : xor true false = true := rfl
        rw [htf] at hc
        rw [<- hc]
        exact hinv (BitVec.cons true x)
      simp [h0, h1]

/-! ### 3. Universal Degree-<n Summation Lemma & Quadratic+Linear Invariance -/

inductive HasDegLe (n : Nat) : Nat -> (BitVec n -> Bool) -> Prop
  | mono (L : List Nat) (hL : forall i, List.Mem i L -> i < n) (d : Nat) (hlen : L.length <= d) :
      HasDegLe n d (fun v => L.all (fun i => v.getLsbD i))
  | zero (d : Nat) : HasDegLe n d (fun _ => false)
  | xor {d : Nat} {f g : BitVec n -> Bool} :
      HasDegLe n d f -> HasDegLe n d g -> HasDegLe n d (fun v => Bool.xor (f v) (g v))
  | mono_le {d1 d2 : Nat} {f : BitVec n -> Bool} :
      d1 <= d2 -> HasDegLe n d1 f -> HasDegLe n d2 f
  | congr {d : Nat} {f g : BitVec n -> Bool} :
      (forall v, f v = g v) -> HasDegLe n d f -> HasDegLe n d g

theorem HasDegLe.const {n : Nat} (c : Bool) (d : Nat) : HasDegLe n d (fun _ => c) := by
  cases c with
  | false => exact HasDegLe.zero d
  | true => exact HasDegLe.mono [] (by intro _ h; cases h) d (Nat.zero_le d)

theorem HasDegLe.coord {n : Nat} (i : Nat) (hi : i < n) :
    HasDegLe n 1 (fun v => v.getLsbD i) := by
  apply HasDegLe.congr (f := fun v => [i].all (fun j => v.getLsbD j))
  { intro v; simp }
  { exact HasDegLe.mono [i]
      (by intro j hj; cases hj with | head => exact hi | tail _ ht => cases ht)
      1 (Nat.le_refl 1) }

theorem HasDegLe.and {n d1 d2 : Nat} {f g : BitVec n -> Bool}
    (hf : HasDegLe n d1 f) (hg : HasDegLe n d2 g) :
    HasDegLe n (d1 + d2) (fun v => (f v) && (g v)) := by
  induction hf generalizing d2 g with
  | mono L1 hL1 d1 hlen1 =>
    induction hg with
    | mono L2 hL2 d2 hlen2 =>
      apply HasDegLe.congr (f := fun v => (L1 ++ L2).all (fun i => v.getLsbD i))
      { intro v; simp [List.all_append] }
      { refine HasDegLe.mono (L1 ++ L2) ?_ (d1 + d2) ?_
        { intro i hi
          cases List.mem_append.mp hi with
          | inl h => exact hL1 i h
          | inr h => exact hL2 i h }
        { rw [List.length_append]
          exact Nat.add_le_add hlen1 hlen2 } }
    | zero d2 =>
      apply HasDegLe.congr (f := fun _ => false)
      { intro v; simp }
      { exact HasDegLe.zero (d1 + d2) }
    | @xor dx fx gx _ _ ih1 ih2 =>
      apply HasDegLe.congr
        (f := fun v => Bool.xor ((L1.all (fun i => v.getLsbD i)) && fx v)
                                ((L1.all (fun i => v.getLsbD i)) && gx v))
      { intro v; dsimp only; generalize L1.all (fun i => v.getLsbD i) = b; cases b <;> cases fx v <;> cases gx v <;> rfl }
      { exact HasDegLe.xor ih1 ih2 }
    | mono_le hle _ ih =>
      exact HasDegLe.mono_le (Nat.add_le_add_left hle d1) ih
    | congr heq _ ih =>
      exact HasDegLe.congr (fun v => by rw [heq v]) ih
  | zero d1 =>
    apply HasDegLe.congr (f := fun _ => false)
    { intro v; simp }
    { exact HasDegLe.zero (d1 + d2) }
  | @xor dx fx gx _ _ ih1 ih2 =>
    apply HasDegLe.congr (f := fun v => Bool.xor (fx v && g v) (gx v && g v))
    { intro v; cases g v <;> simp }
    { exact HasDegLe.xor (ih1 hg) (ih2 hg) }
  | mono_le hle _ ih =>
    exact HasDegLe.mono_le (Nat.add_le_add_right hle d2) (ih hg)
  | congr heq _ ih =>
    exact HasDegLe.congr (fun v => by rw [heq v]) (ih hg)

theorem list_filter_len_split (L : List Nat) (p : Nat -> Bool) :
    (L.filter p).length + (L.filter (fun x => !(p x))).length = L.length := by
  induction L with
  | nil => rfl
  | cons a t iht =>
    simp only [List.filter_cons, List.length_cons]
    cases p a with
    | true => simp; omega
    | false => simp; omega

theorem list_filter_pos_of_mem (L : List Nat) (k : Nat) (hmem : List.Mem k L) :
    0 < (L.filter (fun x => decide (x = k))).length := by
  induction L with
  | nil => cases hmem
  | cons a t iht =>
    cases hmem with
    | head => simp
    | tail _ ht =>
      simp only [List.filter_cons]
      have hpos := iht ht
      cases decide (a = k) with
      | true => simp
      | false => simp only [Bool.false_eq_true, ite_false]; exact hpos

theorem exists_lt_not_mem (n : Nat) (L : List Nat) (h : L.length < n) :
    Exists (fun i => And (i < n) (Not (List.Mem i L))) := by
  induction n generalizing L with
  | zero => exact absurd h (Nat.not_lt_zero _)
  | succ k ih =>
    by_cases hmem : List.Mem k L
    { let L' := L.filter (fun x => !(decide (x = k)))
      have hpos := list_filter_pos_of_mem L k hmem
      have hsum := list_filter_len_split L (fun x => decide (x = k))
      have hlt' : L'.length < k := by dsimp only [L']; omega
      cases ih L' hlt' with
      | intro i hi_pair =>
        cases hi_pair with
        | intro hi hni =>
          refine Exists.intro i (And.intro (Nat.lt_succ_of_lt hi) ?_)
          intro hin
          apply hni
          have hne : Not (i = k) := Nat.ne_of_lt hi
          exact List.mem_filter.mpr (And.intro hin (by simp [hne])) }
    { exact Exists.intro k (And.intro (Nat.lt_succ_self k) hmem) }

/-- THEOREM 1: Universal Degree-<n Summation Lemma over BitVec n (all n). -/
theorem f2_degree_lt_n_xor_sum_zero {n d : Nat} {f : BitVec n -> Bool}
    (hd : d < n) (hf : HasDegLe n d f) :
    xorBV n f = false := by
  induction hf with
  | mono L _ d hlen =>
    have hlt : L.length < n := Nat.lt_of_le_of_lt hlen hd
    cases exists_lt_not_mem n L hlt with
    | intro i0 hi0_pair =>
      cases hi0_pair with
      | intro hi0 hni0 =>
        let e : BitVec n := (1#n) <<< i0
        have he_ne : Not (e = 0#n) := by
          intro heq
          have hbit := congrArg (fun v => v.getLsbD i0) heq
          dsimp only [e] at hbit
          rw [bv_getLsbD_one_shiftLeft] at hbit
          simp [hi0] at hbit
        refine xorBV_eq_false_of_shift_inv _ e he_ne ?_
        intro v
        have hsame : forall i, List.Mem i L -> (v ^^^ e).getLsbD i = v.getLsbD i := by
          intro i hi
          have hne : Not (i = i0) := fun heq => hni0 (Eq.mp (congrArg (fun z => List.Mem z L) heq) hi)
          rw [BitVec.getLsbD_xor]
          dsimp only [e]
          rw [bv_getLsbD_one_shiftLeft]
          simp [hne]
        clear he_ne hlt hd hlen hni0
        have hall_eq : forall (M : List Nat),
            (forall i, List.Mem i M -> (v ^^^ e).getLsbD i = v.getLsbD i) ->
            M.all (fun i => (v ^^^ e).getLsbD i) = M.all (fun i => v.getLsbD i) := by
          intro M hM
          induction M with
          | nil => rfl
          | cons a t iht =>
            simp only [List.all_cons]
            rw [hM a (List.Mem.head t), iht (fun i hi => hM i (List.Mem.tail a hi))]
        exact hall_eq L hsame
  | zero _ => exact xorBV_false n
  | xor _ _ ih1 ih2 =>
    rw [xorBV_xor, ih1 hd, ih2 hd]; rfl
  | mono_le hle _ ih =>
    exact ih (Nat.lt_of_le_of_lt hle hd)
  | congr heq _ ih =>
    rw [<- xorBV_congr heq]
    exact ih hd

def linSum {n : Nat} (f : BitVec n -> Bool) : Nat -> BitVec n -> Bool
  | 0, _ => false
  | r + 1, v => Bool.xor (linSum f r v) (f ((1#n) <<< r) && v.getLsbD r)

theorem linSum_degLe {n : Nat} (f : BitVec n -> Bool) (m : Nat) (hm : m <= n) :
    HasDegLe n 1 (linSum f m) := by
  induction m with
  | zero => exact HasDegLe.zero 1
  | succ r ihr =>
    apply HasDegLe.xor (ihr (Nat.le_of_succ_le hm))
    cases hc : f ((1#n) <<< r) with
    | false =>
      apply HasDegLe.congr (f := fun _ => false)
      { intro v; simp }
      { exact HasDegLe.zero 1 }
    | true =>
      apply HasDegLe.congr (f := fun v => v.getLsbD r)
      { intro v; simp }
      { exact HasDegLe.coord r (Nat.lt_of_succ_le hm) }

theorem linSum_congr_bits {n : Nat} (f : BitVec n -> Bool) (m : Nat) (u w : BitVec n)
    (h : forall j, j < m -> u.getLsbD j = w.getLsbD j) :
    linSum f m u = linSum f m w := by
  induction m with
  | zero => rfl
  | succ r ihr =>
    simp only [linSum]
    rw [ihr (fun j hj => h j (Nat.lt_succ_of_lt hj)), h r (Nat.lt_succ_self r)]

theorem linSum_eq_linear {n : Nat} (f : BitVec n -> Bool)
    (h0 : f 0#n = false) (hxor : forall x y, f (x ^^^ y) = Bool.xor (f x) (f y))
    (m : Nat) (hm : m <= n) :
    forall v : BitVec n, (forall j, m <= j -> v.getLsbD j = false) -> linSum f m v = f v := by
  induction m with
  | zero =>
    intro v hv
    have hv0 : v = 0#n := by
      apply BitVec.eq_of_getLsbD_eq
      intro j _
      simpa using hv j (Nat.zero_le j)
    subst hv0; simp [linSum, h0]
  | succ r ihr =>
    intro v hv
    simp only [linSum]
    let vr := v ^^^ (if v.getLsbD r then (1#n) <<< r else 0#n)
    have hvr_hi : forall j, r <= j -> vr.getLsbD j = false := by
      intro j hj
      by_cases heqj : j = r
      { subst heqj
        cases hbr : v.getLsbD j with
        | false =>
          dsimp only [vr]; rw [hbr]; simp [hbr]
        | true =>
          have hlt : j < n := Nat.lt_of_succ_le hm
          dsimp only [vr]; rw [hbr]; simp only [ite_true, BitVec.getLsbD_xor, hbr]
          rw [bv_getLsbD_one_shiftLeft]; simp [hlt] }
      { have hgt : r + 1 <= j := by omega
        have hvj : v.getLsbD j = false := hv j hgt
        cases hbr : v.getLsbD r with
        | false =>
          dsimp only [vr]; rw [hbr]; simp [hvj]
        | true =>
          dsimp only [vr]; rw [hbr]; simp only [ite_true, BitVec.getLsbD_xor, hvj]
          rw [bv_getLsbD_one_shiftLeft]; simp [heqj] }
    have hsame : linSum f r v = linSum f r vr := by
      apply linSum_congr_bits
      intro j hj
      have hne : Not (j = r) := Nat.ne_of_lt hj
      cases hbr : v.getLsbD r with
      | false => dsimp only [vr]; rw [hbr]; simp
      | true =>
        dsimp only [vr]; rw [hbr]; simp only [ite_true, BitVec.getLsbD_xor]
        rw [bv_getLsbD_one_shiftLeft]; simp [hne]
    rw [hsame, ihr (Nat.le_of_succ_le hm) vr hvr_hi]
    cases hbr : v.getLsbD r with
    | false =>
      have hveq : vr = v := by dsimp only [vr]; rw [hbr]; simp
      simp [hveq]
    | true =>
      have hveq : v = vr ^^^ ((1#n) <<< r) := by
        dsimp only [vr]; rw [hbr]; simp only [ite_true]; rw [bv_xor_cancel_right]
      have hfv : f v = Bool.xor (f vr) (f ((1#n) <<< r)) := by
        rw [hveq, hxor]
      rw [hfv]
      simp

theorem hasDegLe_one_of_linear {n : Nat} (f : BitVec n -> Bool)
    (h0 : f 0#n = false) (hxor : forall x y, f (x ^^^ y) = Bool.xor (f x) (f y)) :
    HasDegLe n 1 f := by
  refine HasDegLe.congr
    (fun v => linSum_eq_linear f h0 hxor n (Nat.le_refl n) v (fun j hj => bv_getLsbD_ge_width v j hj))
    (linSum_degLe f n (Nat.le_refl n))

def prodFin : (m : Nat) -> (Nat -> Bool) -> Bool
  | 0, _ => true
  | r + 1, g => prodFin r g && g r

/-- THEOREM 2: Universal Quadratic+Linear Indicator-Product Invariance (all k >= 0). -/
theorem f2_quad_plus_lin_product_invariance {k : Nat}
    (q l : Nat -> BitVec (2 * k) -> Bool)
    (hq : forall j, j < k -> HasDegLe (2 * k) 2 (q j))
    (hl : forall j, j < k -> HasDegLe (2 * k) 1 (l j)) :
    xorBV (2 * k) (fun v => prodFin k (fun j => Bool.xor (q j v) (l j v))) =
    xorBV (2 * k) (fun v => prodFin k (fun j => q j v)) := by
  have hdiff : forall m, m <= k ->
      And (HasDegLe (2 * k) (2 * m) (fun v => prodFin m (fun j => q j v)))
          (Or (m = 0)
              (And (1 <= m)
                (HasDegLe (2 * k) (2 * m - 1)
                  (fun v => Bool.xor (prodFin m (fun j => Bool.xor (q j v) (l j v)))
                                     (prodFin m (fun j => q j v)))))) := by
    intro m hm
    induction m with
    | zero =>
      exact And.intro (HasDegLe.const true 0) (Or.inl rfl)
    | succ r ihr =>
      cases ihr (Nat.le_of_succ_le hm) with
      | intro hq_r hdiff_r =>
        have hr_lt : r < k := Nat.lt_of_succ_le hm
        have hq_succ : HasDegLe (2 * k) (2 * (r + 1)) (fun v => prodFin (r + 1) (fun j => q j v)) :=
          HasDegLe.mono_le (by omega) (HasDegLe.and hq_r (hq r hr_lt))
        refine And.intro hq_succ (Or.inr (And.intro (Nat.succ_le_succ (Nat.zero_le r)) ?_))
        cases hdiff_r with
        | inl hr0 =>
          subst hr0
          have heq : forall v, Bool.xor (prodFin 1 (fun j => Bool.xor (q j v) (l j v)))
                                        (prodFin 1 (fun j => q j v)) = l 0 v := by
            intro v; simp [prodFin]; cases q 0 v <;> cases l 0 v <;> rfl
          exact HasDegLe.congr (fun v => (heq v).symm) (hl 0 hr_lt)
        | inr hd_pair =>
          cases hd_pair with
          | intro hr_pos hd_r =>
            have h1 : HasDegLe (2 * k) (2 * (r + 1) - 1)
                (fun v => Bool.xor (prodFin r (fun j => Bool.xor (q j v) (l j v)))
                                   (prodFin r (fun j => q j v)) && q r v) :=
              HasDegLe.mono_le (by omega) (HasDegLe.and hd_r (hq r hr_lt))
            have h2 : HasDegLe (2 * k) (2 * (r + 1) - 1)
                (fun v => Bool.xor (prodFin r (fun j => Bool.xor (q j v) (l j v)))
                                   (prodFin r (fun j => q j v)) && l r v) :=
              HasDegLe.mono_le (by omega) (HasDegLe.and hd_r (hl r hr_lt))
            have h3 : HasDegLe (2 * k) (2 * (r + 1) - 1)
                (fun v => prodFin r (fun j => q j v) && l r v) :=
              HasDegLe.mono_le (by omega) (HasDegLe.and hq_r (hl r hr_lt))
            have hcomb := HasDegLe.xor (HasDegLe.xor h1 h2) h3
            refine HasDegLe.congr ?_ hcomb
            intro v
            simp only [prodFin]
            cases prodFin r (fun j => Bool.xor (q j v) (l j v)) <;>
            cases prodFin r (fun j => q j v) <;>
            cases q r v <;>
            cases l r v <;> rfl
  cases k with
  | zero => rfl
  | succ r =>
    cases hdiff (r + 1) (Nat.le_refl (r + 1)) with
    | intro _ hdk =>
      cases hdk with
      | inl h0 => cases h0
      | inr hd_pair =>
        cases hd_pair with
        | intro _ hd =>
          have hlt : 2 * (r + 1) - 1 < 2 * (r + 1) := by omega
          have hzero := f2_degree_lt_n_xor_sum_zero hlt hd
          rw [xorBV_xor] at hzero
          cases hA : xorBV (2 * (r + 1)) (fun v => prodFin (r + 1) (fun j => Bool.xor (q j v) (l j v))) <;>
          cases hB : xorBV (2 * (r + 1)) (fun v => prodFin (r + 1) (fun j => q j v)) <;>
          simp_all

/-! ### 4. Universal Kernel-Parity Identity & Double-Dimension Kernel Parity -/

/-- THEOREM 3: Universal Kernel-Parity Identity (all m). -/
theorem f2_kernel_parity_iff_injective {m : Nat} (M : BitVec m -> BitVec m)
    (h0 : M 0#m = 0#m) (hxor : forall x y, M (x ^^^ y) = M x ^^^ M y) :
    Iff (forall x, M x = 0#m -> x = 0#m)
        (xorBV m (fun v => decide (M v = 0#m)) = true) := by
  constructor
  { intro hinj
    exact xorBV_unique_true (fun v => decide (M v = 0#m)) 0#m
      (by simp [h0]) (fun x hx => hinj x (of_decide_eq_true hx)) }
  { intro hsum x hx
    exact Classical.byContradiction (fun hne => by
      have hinv : forall v, decide (M (v ^^^ x) = 0#m) = decide (M v = 0#m) := by
        intro v
        rw [hxor, hx, BitVec.xor_zero]
      have hf := xorBV_eq_false_of_shift_inv (fun v => decide (M v = 0#m)) x hne hinv
      rw [hf] at hsum
      cases hsum) }

/-- Pure Pigeonhole on Fin A -> Fin B when B < A. -/
theorem pigeonhole_fin {A B : Nat} (hAB : B < A) (f : Fin A -> Fin B) :
    Exists (fun x : Fin A => Exists (fun y : Fin A => And (Not (x = y)) (f x = f y))) := by
  induction B generalizing A with
  | zero =>
    exact Fin.elim0 (f (Fin.mk 0 hAB))
  | succ b ih =>
    by_cases htwo : Exists (fun x : Fin A => Exists (fun y : Fin A =>
        And (Not (x = y)) (And (f x = Fin.last b) (f y = Fin.last b))))
    { cases htwo with
      | intro x hx1 =>
        cases hx1 with
        | intro y hy1 =>
          cases hy1 with
          | intro hne hxy =>
            cases hxy with
            | intro hx hy =>
              exact Exists.intro x (Exists.intro y (And.intro hne (hx.trans hy.symm))) }
    { have hA_pos : 0 < A := by omega
      have hex_skip : Exists (fun skip : Fin A =>
          forall x : Fin A, Not (x = skip) -> (f x).val < b) := by
        by_cases hone : Exists (fun s : Fin A => f s = Fin.last b)
        { cases hone with
          | intro s hs =>
            refine Exists.intro s (fun x hne => ?_)
            have hfx : Not (f x = Fin.last b) := fun heq =>
              htwo (Exists.intro x (Exists.intro s (And.intro hne (And.intro heq hs))))
            exact Nat.lt_of_le_of_ne (Nat.le_of_lt_succ (f x).isLt) (fun h => hfx (Fin.ext h)) }
        { refine Exists.intro (Fin.mk 0 hA_pos) (fun x _ => ?_)
          have hfx : Not (f x = Fin.last b) := fun heq => hone (Exists.intro x heq)
          exact Nat.lt_of_le_of_ne (Nat.le_of_lt_succ (f x).isLt) (fun h => hfx (Fin.ext h)) }
      cases hex_skip with
      | intro skip hskip =>
        let A' := A - 1
        have hA' : b < A' := by omega
        let emb : Fin A' -> Fin A := fun i =>
          if hlt : i.val < skip.val then Fin.mk i.val (by omega) else Fin.mk (i.val + 1) (by omega)
        have hemb_val : forall i : Fin A',
            (emb i).val = if i.val < skip.val then i.val else i.val + 1 := by
          intro i
          dsimp only [emb]
          split <;> rfl
        have hemb_ne : forall i : Fin A', Not (emb i = skip) := by
          intro i heq
          have hv : (emb i).val = skip.val := congrArg Fin.val heq
          rw [hemb_val] at hv
          split at hv <;> omega
        have hemb_inj : forall i j : Fin A', emb i = emb j -> i = j := by
          intro i j heq
          have hv : (emb i).val = (emb j).val := congrArg Fin.val heq
          rw [hemb_val, hemb_val] at hv
          split at hv <;> split at hv <;> (apply Fin.ext; omega)
        let f' : Fin A' -> Fin b := fun i => Fin.mk (f (emb i)).val (hskip (emb i) (hemb_ne i))
        cases ih hA' f' with
        | intro i hi1 =>
          cases hi1 with
          | intro j hj1 =>
            cases hj1 with
            | intro hij hfij =>
              refine Exists.intro (emb i) (Exists.intro (emb j)
                (And.intro (fun heq => hij (hemb_inj i j heq)) ?_))
              have hval : (f' i).val = (f' j).val := congrArg Fin.val hfij
              exact Fin.ext hval }

/-- THEOREM 4: Universal Double-Dimension Kernel Parity (all k >= 1). -/
theorem f2_double_dim_kernel_nonzero_odd {k : Nat} (hk : 0 < k)
    (b : BitVec (2 * k) -> BitVec k)
    (h0 : b 0#(2 * k) = 0#k) (hxor : forall x y, b (x ^^^ y) = b x ^^^ b y) :
    xorBV (2 * k) (fun v => decide (And (Not (v = 0#(2 * k))) (b v = 0#k))) = true := by
  have hlt : 2 ^ k < 2 ^ (2 * k) := Nat.pow_lt_pow_right (by omega) (by omega)
  let f : Fin (2 ^ (2 * k)) -> Fin (2 ^ k) := fun i =>
    Fin.mk (b (BitVec.ofNat (2 * k) i.val)).toNat (BitVec.isLt _)
  cases pigeonhole_fin hlt f with
  | intro i hi1 =>
    cases hi1 with
    | intro j hj1 =>
      cases hj1 with
      | intro hij hfij =>
        let u := BitVec.ofNat (2 * k) i.val
        let w := BitVec.ofNat (2 * k) j.val
        have huw : Not (u = w) := by
          intro heq
          apply hij
          apply Fin.ext
          have h1 := congrArg BitVec.toNat heq
          simp only [u, w, BitVec.toNat_ofNat, Nat.mod_eq_of_lt i.isLt, Nat.mod_eq_of_lt j.isLt] at h1
          exact h1
        have hbuw : b u = b w := by
          apply BitVec.eq_of_toNat_eq
          exact congrArg Fin.val hfij
        let h := u ^^^ w
        have hh_ne : Not (h = 0#(2 * k)) := by
          intro heq
          apply huw
          exact (bv_xor_eq_zero_iff u w).mp heq
        have hbh : b h = 0#k := by
          simp [h, hxor, hbuw]
        have hall : xorBV (2 * k) (fun v => decide (b v = 0#k)) = false := by
          refine xorBV_eq_false_of_shift_inv (fun v => decide (b v = 0#k)) h hh_ne ?_
          intro v
          rw [hxor, hbh, BitVec.xor_zero]
        have hsplit : forall v : BitVec (2 * k),
            decide (And (Not (v = 0#(2 * k))) (b v = 0#k)) =
            Bool.xor (decide (b v = 0#k)) (decide (v = 0#(2 * k))) := by
          intro v
          by_cases hv : v = 0#(2 * k)
          { subst hv; simp [h0] }
          { simp [hv] }
        rw [xorBV_congr hsplit, xorBV_xor, hall, xorBV_single_true]
        rfl

/-! ### 5. Finite Field Interface F2Field k & Split/Join Helpers -/

structure F2Field (k : Nat) where
  one : BitVec k
  mul : BitVec k -> BitVec k -> BitVec k
  inv : BitVec k -> BitVec k
  one_ne_zero : Not (one = 0#k)
  mul_zero : forall a, mul a 0#k = 0#k
  mul_comm : forall a b, mul a b = mul b a
  mul_assoc : forall a b c, mul (mul a b) c = mul a (mul b c)
  mul_one : forall a, mul a one = a
  mul_xor_right : forall a b c, mul a (b ^^^ c) = mul a b ^^^ mul a c
  mul_inv_cancel : forall a, Not (a = 0#k) -> mul a (inv a) = one

namespace F2Field

theorem k_pos {k : Nat} (F : F2Field k) : 0 < k := by
  cases k with
  | zero => exact absurd (Subsingleton.elim F.one 0#0) F.one_ne_zero
  | succ _ => exact Nat.succ_pos _

theorem zero_mul {k : Nat} (F : F2Field k) (a : BitVec k) : F.mul 0#k a = 0#k := by
  rw [F.mul_comm]; exact F.mul_zero a

theorem one_mul {k : Nat} (F : F2Field k) (a : BitVec k) : F.mul F.one a = a := by
  rw [F.mul_comm]; exact F.mul_one a

theorem mul_xor_left {k : Nat} (F : F2Field k) (a b c : BitVec k) :
    F.mul (a ^^^ b) c = F.mul a c ^^^ F.mul b c := by
  rw [F.mul_comm, F.mul_xor_right, F.mul_comm, F.mul_comm c b]

theorem inv_mul_cancel {k : Nat} (F : F2Field k) (a : BitVec k) (ha : Not (a = 0#k)) :
    F.mul (F.inv a) a = F.one := by
  rw [F.mul_comm]; exact F.mul_inv_cancel a ha

theorem sq_xor {k : Nat} (F : F2Field k) (a b : BitVec k) :
    F.mul (a ^^^ b) (a ^^^ b) = F.mul a a ^^^ F.mul b b := by
  rw [F.mul_xor_left, F.mul_xor_right, F.mul_xor_right, F.mul_comm b a]
  exact bv_xor_cancel_inner (F.mul a a) (F.mul a b) (F.mul b b)

theorem mul_eq_zero_iff {k : Nat} (F : F2Field k) (a b : BitVec k) :
    Iff (F.mul a b = 0#k) (Or (a = 0#k) (b = 0#k)) := by
  constructor
  { intro h
    by_cases ha : a = 0#k
    { exact Or.inl ha }
    { right
      have h1 := congrArg (F.mul (F.inv a)) h
      rw [<- F.mul_assoc, F.inv_mul_cancel a ha, F.one_mul, F.mul_zero] at h1
      exact h1 } }
  { intro h
    cases h with
    | inl ha => subst ha; exact F.zero_mul b
    | inr hb => subst hb; exact F.mul_zero a }

theorem mul_left_cancel {k : Nat} (F : F2Field k) {a b c : BitVec k}
    (ha : Not (a = 0#k)) (h : F.mul a b = F.mul a c) : b = c := by
  have h1 := congrArg (F.mul (F.inv a)) h
  rw [<- F.mul_assoc, <- F.mul_assoc, F.inv_mul_cancel a ha, F.one_mul, F.one_mul] at h1
  exact h1

theorem unique_div {k : Nat} (F : F2Field k) {a b t : BitVec k} (ha : Not (a = 0#k)) :
    Iff (F.mul t a = b) (t = F.mul b (F.inv a)) := by
  constructor
  { intro h
    have h1 := congrArg (fun z => F.mul z (F.inv a)) h
    rw [F.mul_assoc, F.mul_inv_cancel a ha, F.mul_one] at h1
    exact h1 }
  { intro h
    subst h
    rw [F.mul_assoc, F.inv_mul_cancel a ha, F.mul_one] }

end F2Field

def splitBV {k : Nat} (v : BitVec (2 * k)) : Prod (BitVec k) (BitVec k) :=
  Prod.mk (v.setWidth k) ((v >>> k).setWidth k)

def joinBV {k : Nat} (p : Prod (BitVec k) (BitVec k)) : BitVec (2 * k) :=
  (p.1.setWidth (2 * k)) ^^^ ((p.2.setWidth (2 * k)) <<< k)

theorem split_join {k : Nat} (p : Prod (BitVec k) (BitVec k)) : splitBV (joinBV p) = p := by
  cases p with
  | mk x y =>
    apply Prod.ext
    { apply BitVec.eq_of_getLsbD_eq
      intro i hi
      have h2 : i < 2 * k := by omega
      simp [splitBV, joinBV, hi, h2] }
    { apply BitVec.eq_of_getLsbD_eq
      intro i hi
      have h2' : k + i < 2 * k := by omega
      have h1 : Not (k + i < k) := by omega
      have hsub : k + i - k = i := by omega
      have hi2 : i < 2 * k := by omega
      simp [splitBV, joinBV, hi, h2', h1, hsub, hi2] }

theorem join_split {k : Nat} (v : BitVec (2 * k)) : joinBV (splitBV v) = v := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases hlt : i < k
  { simp [splitBV, joinBV, BitVec.getLsbD_setWidth, hi, hlt] }
  { have hsub : i - k < k := by omega
    have hsub2 : i - k < 2 * k := by omega
    have hadd : k + (i - k) = i := by omega
    simp [splitBV, joinBV, BitVec.getLsbD_setWidth, hi, hlt, hsub, hsub2, hadd] }

theorem split_zero {k : Nat} : splitBV (0#(2 * k)) = Prod.mk 0#k 0#k := by
  apply Prod.ext <;> apply BitVec.eq_of_getLsbD_eq <;> intro i hi <;>
    simp [splitBV, hi]

theorem split_xor {k : Nat} (u w : BitVec (2 * k)) :
    splitBV (u ^^^ w) = Prod.mk ((splitBV u).1 ^^^ (splitBV w).1) ((splitBV u).2 ^^^ (splitBV w).2) := by
  apply Prod.ext <;> apply BitVec.eq_of_getLsbD_eq <;> intro i hi <;>
    simp [splitBV, BitVec.getLsbD_ushiftRight, hi]

theorem join_xor {k : Nat} (p q : Prod (BitVec k) (BitVec k)) :
    joinBV (Prod.mk (p.1 ^^^ q.1) (p.2 ^^^ q.2)) = joinBV p ^^^ joinBV q := by
  have h := split_xor (joinBV p) (joinBV q)
  rw [split_join, split_join] at h
  rw [<- h, join_split]

theorem join_eq_zero_iff {k : Nat} (p : Prod (BitVec k) (BitVec k)) :
    Iff (joinBV p = 0#(2 * k)) (And (p.1 = 0#k) (p.2 = 0#k)) := by
  constructor
  { intro h
    have hs := congrArg splitBV h
    rw [split_join, split_zero] at hs
    exact Prod.mk.inj hs }
  { intro hp
    cases hp with
    | intro h1 h2 =>
      cases p with
      | mk x y =>
        simp only at h1 h2
        subst h1; subst h2
        rw [<- split_zero (k := k), join_split] }

/-! ### 6. Bilinear Degree-<=2 Lemma & BitVec-Zero Product Indicator -/

def mulInnerSum {k : Nat} (F : F2Field k) (L1 L2 : BitVec (2 * k) -> BitVec k)
    (j r1 : Nat) : Nat -> BitVec (2 * k) -> Bool
  | 0, _ => false
  | t2 + 1, v =>
    Bool.xor (mulInnerSum F L1 L2 j r1 t2 v)
      ((F.mul ((1#k) <<< r1) ((1#k) <<< t2)).getLsbD j &&
        ((L1 v).getLsbD r1 && (L2 v).getLsbD t2))

def mulBilinSum {k : Nat} (F : F2Field k) (L1 L2 : BitVec (2 * k) -> BitVec k)
    (j : Nat) : Nat -> BitVec (2 * k) -> Bool
  | 0, _ => false
  | r1 + 1, v => Bool.xor (mulBilinSum F L1 L2 j r1 v) (mulInnerSum F L1 L2 j r1 k v)

theorem mulInnerSum_degLe2 {k : Nat} (F : F2Field k)
    (L1 L2 : BitVec (2 * k) -> BitVec k)
    (h10 : L1 0#(2 * k) = 0#k) (h1x : forall u w, L1 (u ^^^ w) = L1 u ^^^ L1 w)
    (h20 : L2 0#(2 * k) = 0#k) (h2x : forall u w, L2 (u ^^^ w) = L2 u ^^^ L2 w)
    (j r1 m2 : Nat) :
    HasDegLe (2 * k) 2 (mulInnerSum F L1 L2 j r1 m2) := by
  induction m2 with
  | zero => exact HasDegLe.zero 2
  | succ t2 iht2 =>
    apply HasDegLe.xor iht2
    cases hc : (F.mul ((1#k) <<< r1) ((1#k) <<< t2)).getLsbD j with
    | false =>
      apply HasDegLe.congr (f := fun _ => false)
      { intro v; simp }
      { exact HasDegLe.zero 2 }
    | true =>
      have hL1d : HasDegLe (2 * k) 1 (fun v => (L1 v).getLsbD r1) :=
        hasDegLe_one_of_linear _ (by simp [h10]) (fun u w => by simp [h1x])
      have hL2d : HasDegLe (2 * k) 1 (fun v => (L2 v).getLsbD t2) :=
        hasDegLe_one_of_linear _ (by simp [h20]) (fun u w => by simp [h2x])
      exact HasDegLe.congr (fun v => by simp) (HasDegLe.and hL1d hL2d)

theorem mulBilinSum_degLe2 {k : Nat} (F : F2Field k)
    (L1 L2 : BitVec (2 * k) -> BitVec k)
    (h10 : L1 0#(2 * k) = 0#k) (h1x : forall u w, L1 (u ^^^ w) = L1 u ^^^ L1 w)
    (h20 : L2 0#(2 * k) = 0#k) (h2x : forall u w, L2 (u ^^^ w) = L2 u ^^^ L2 w)
    (j m1 : Nat) :
    HasDegLe (2 * k) 2 (mulBilinSum F L1 L2 j m1) := by
  induction m1 with
  | zero => exact HasDegLe.zero 2
  | succ r1 ihr1 =>
    exact HasDegLe.xor ihr1 (mulInnerSum_degLe2 F L1 L2 h10 h1x h20 h2x j r1 k)

theorem mulInnerSum_eq {k : Nat} (F : F2Field k)
    (L1 L2 : BitVec (2 * k) -> BitVec k) (j r1 m2 : Nat) (v : BitVec (2 * k)) :
    mulInnerSum F L1 L2 j r1 m2 v =
    (linSum (fun b => (F.mul ((1#k) <<< r1) b).getLsbD j) m2 (L2 v) && (L1 v).getLsbD r1) := by
  induction m2 with
  | zero => simp [mulInnerSum, linSum]
  | succ t2 iht2 =>
    simp only [mulInnerSum, linSum, iht2]
    cases (L1 v).getLsbD r1 <;> simp

theorem mulBilinSum_eq {k : Nat} (F : F2Field k)
    (L1 L2 : BitVec (2 * k) -> BitVec k) (j m1 : Nat) (v : BitVec (2 * k)) :
    mulBilinSum F L1 L2 j m1 v =
    linSum (fun a => (F.mul a (L2 v)).getLsbD j) m1 (L1 v) := by
  induction m1 with
  | zero => rfl
  | succ r1 ihr1 =>
    simp only [mulBilinSum, linSum, ihr1, mulInnerSum_eq]
    have hinner := linSum_eq_linear
      (fun b => (F.mul ((1#k) <<< r1) b).getLsbD j)
      (by simp [F.mul_zero])
      (fun a b => by simp [F.mul_xor_right])
      k (Nat.le_refl k) (L2 v) (fun p hp => bv_getLsbD_ge_width _ p hp)
    rw [hinner]

theorem hasDegLe_two_of_mul_linear {k : Nat} (F : F2Field k)
    (L1 L2 : BitVec (2 * k) -> BitVec k)
    (h10 : L1 0#(2 * k) = 0#k) (h1x : forall u w, L1 (u ^^^ w) = L1 u ^^^ L1 w)
    (h20 : L2 0#(2 * k) = 0#k) (h2x : forall u w, L2 (u ^^^ w) = L2 u ^^^ L2 w)
    (j : Nat) :
    HasDegLe (2 * k) 2 (fun v => (F.mul (L1 v) (L2 v)).getLsbD j) := by
  refine HasDegLe.congr (fun v => ?_) (mulBilinSum_degLe2 F L1 L2 h10 h1x h20 h2x j k)
  rw [mulBilinSum_eq]
  exact linSum_eq_linear
    (fun a => (F.mul a (L2 v)).getLsbD j)
    (by simp [F.zero_mul])
    (fun a b => by simp [F.mul_xor_left])
    k (Nat.le_refl k) (L1 v) (fun p hp => bv_getLsbD_ge_width _ p hp)

theorem decide_eq_zero_as_prod {k : Nat} (z : BitVec k) :
    decide (z = 0#k) = prodFin k (fun j => Bool.xor true (z.getLsbD j)) := by
  have haux : forall m, m <= k ->
      Iff (prodFin m (fun j => Bool.xor true (z.getLsbD j)) = true)
          (forall j, j < m -> z.getLsbD j = false) := by
    intro m
    induction m with
    | zero => intro _; simp [prodFin]
    | succ r ihr =>
      intro hm
      simp only [prodFin, Bool.and_eq_true, ihr (Nat.le_of_succ_le hm)]
      constructor
      { intro hp j hj
        cases hp with
        | intro h1 h2 =>
          by_cases hjr : j = r
          { subst hjr; cases hb : z.getLsbD j <;> simp_all }
          { exact h1 j (Nat.lt_of_le_of_ne (Nat.le_of_lt_succ hj) hjr) } }
      { intro hall
        exact And.intro (fun j hj => hall j (Nat.lt_succ_of_lt hj))
                        (by simp [hall r (Nat.lt_succ_self r)]) }
  cases h : decide (z = 0#k) with
  | true =>
    have hz : z = 0#k := of_decide_eq_true h
    subst hz
    symm
    exact (haux k (Nat.le_refl k)).mpr (fun _ _ => by simp)
  | false =>
    have hne : Not (z = 0#k) := of_decide_eq_false h
    cases hp : prodFin k (fun j => Bool.xor true (z.getLsbD j)) with
    | false => rfl
    | true =>
      exfalso
      apply hne
      apply BitVec.eq_of_getLsbD_eq
      intro j hj
      simpa using (haux k (Nat.le_refl k)).mp hp j hj

/-! ### 7. The 3-Flat Projective-Line Construction V1(s), V2(s), V3(s) & Universal Proof -/

def flatV1 {k : Nat} (F : F2Field k) (t : BitVec k) (v : BitVec (2 * k)) : BitVec (2 * k) :=
  let p := splitBV v
  joinBV (Prod.mk (F.mul t p.1) (F.mul t p.2))

def flatV2 {k : Nat} (F : F2Field k) (s c : BitVec k) (v : BitVec (2 * k)) : BitVec (2 * k) :=
  let p := splitBV v
  joinBV (Prod.mk (F.mul s p.1 ^^^ F.mul c p.2) (F.mul s p.2))

def flatV3 {k : Nat} (F : F2Field k) (s t : BitVec k) (v : BitVec (2 * k)) : BitVec (2 * k) :=
  let p := splitBV v
  let u := F.mul s s
  joinBV (Prod.mk (F.mul t p.1 ^^^ F.mul (u ^^^ F.mul t t) p.2) (p.1 ^^^ F.mul t p.2))

theorem flatV1_linear {k : Nat} (F : F2Field k) (t : BitVec k) :
    And (flatV1 F t 0#(2 * k) = 0#(2 * k))
        (forall u w, flatV1 F t (u ^^^ w) = flatV1 F t u ^^^ flatV1 F t w) := by
  refine And.intro ?_ ?_
  { simp [flatV1, split_zero, F.mul_zero, join_eq_zero_iff] }
  { intro u w
    simp only [flatV1, split_xor, F.mul_xor_right, <- join_xor] }

theorem flatV2_linear {k : Nat} (F : F2Field k) (s c : BitVec k) :
    And (flatV2 F s c 0#(2 * k) = 0#(2 * k))
        (forall u w, flatV2 F s c (u ^^^ w) = flatV2 F s c u ^^^ flatV2 F s c w) := by
  refine And.intro ?_ ?_
  { simp [flatV2, split_zero, F.mul_zero, join_eq_zero_iff] }
  { intro u w
    simp only [flatV2, split_xor, F.mul_xor_right, <- join_xor]
    congr 1; apply Prod.ext
    { exact (bv_xor_swap4 _ _ _ _).symm }
    { rfl } }

theorem flatV3_linear {k : Nat} (F : F2Field k) (s t : BitVec k) :
    And (flatV3 F s t 0#(2 * k) = 0#(2 * k))
        (forall u w, flatV3 F s t (u ^^^ w) = flatV3 F s t u ^^^ flatV3 F s t w) := by
  refine And.intro ?_ ?_
  { simp [flatV3, split_zero, F.mul_zero, join_eq_zero_iff] }
  { intro u w
    simp only [flatV3, split_xor, F.mul_xor_right, <- join_xor]
    congr 1; apply Prod.ext
    { exact (bv_xor_swap4 _ _ _ _).symm }
    { exact (bv_xor_swap4 _ _ _ _).symm } }

theorem flat_shift_s {k : Nat} (F : F2Field k) (s : BitVec k) :
    And (forall t v, flatV1 F (t ^^^ s) v = flatV1 F s v ^^^ flatV1 F t v)
        (And (forall c v, flatV2 F s c v = flatV1 F s v ^^^ flatV2 F 0#k c v)
             (forall t v, flatV3 F s (t ^^^ s) v = flatV1 F s v ^^^ flatV3 F 0#k t v)) := by
  refine And.intro ?_ (And.intro ?_ ?_)
  { intro t v
    simp only [flatV1, F.mul_xor_left, <- join_xor, BitVec.xor_comm] }
  { intro c v
    simp only [flatV1, flatV2, F.zero_mul, BitVec.zero_xor, <- join_xor, BitVec.xor_zero] }
  { intro t v
    simp only [flatV1, flatV3, F.zero_mul, BitVec.zero_xor, <- join_xor]
    congr 1; apply Prod.ext
    { dsimp only
      rw [F.mul_xor_left, F.sq_xor]
      have hss : F.mul s s ^^^ (F.mul t t ^^^ F.mul s s) = F.mul t t := by
        rw [BitVec.xor_comm (F.mul t t), <- BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
      rw [hss, BitVec.xor_comm (F.mul t (splitBV v).1), BitVec.xor_assoc] }
    { dsimp only
      rw [F.mul_xor_left]
      apply BitVec.eq_of_getLsbD_eq
      intro i _
      simp only [BitVec.getLsbD_xor]
      cases (splitBV v).1.getLsbD i <;>
      cases (F.mul t (splitBV v).2).getLsbD i <;>
      cases (F.mul s (splitBV v).2).getLsbD i <;> rfl } }

theorem fiber_V1_s0 {k : Nat} (F : F2Field k) (x y a b : BitVec k)
    (hne : Or (Not (x = 0#k)) (Not (y = 0#k))) :
    xorBV k (fun t => decide (And (a ^^^ F.mul t x = 0#k) (b ^^^ F.mul t y = 0#k))) =
    (if b = 0#k then (if y = 0#k then true else decide (a = 0#k))
     else decide (F.mul a y = F.mul b x)) := by
  by_cases hb : b = 0#k
  { subst hb
    simp only [ite_true]
    by_cases hy : y = 0#k
    { subst hy
      simp only [ite_true]
      have hx : Not (x = 0#k) := hne.resolve_right (fun h => h rfl)
      let t0 := F.mul a (F.inv x)
      refine xorBV_unique_true _ t0 ?_ ?_
      { simp [F.mul_zero, t0, (F.unique_div hx).mpr rfl] }
      { intro t ht
        have h1 := (of_decide_eq_true ht).1
        rw [bv_xor_eq_zero_iff] at h1
        exact (F.unique_div hx).mp h1.symm } }
    { simp only [hy, ite_false]
      by_cases ha : a = 0#k
      { subst ha
        simp only [decide_true]
        refine xorBV_unique_true _ 0#k ?_ ?_
        { simp [F.zero_mul] }
        { intro t ht
          have h2 := (of_decide_eq_true ht).2
          simp only [BitVec.zero_xor] at h2
          exact (F.mul_eq_zero_iff t y).mp h2 |>.resolve_right hy } }
      { simp only [ha, decide_false]
        rw [xorBV_congr (g := fun _ => false)]
        { exact xorBV_false k }
        { intro t
          simp only [decide_eq_false_iff_not, not_and]
          intro h1 h2
          simp only [BitVec.zero_xor] at h2
          have ht0 := (F.mul_eq_zero_iff t y).mp h2 |>.resolve_right hy
          subst ht0
          simp [F.zero_mul] at h1
          exact ha h1 } } } }
  { simp only [hb, ite_false]
    by_cases hy : y = 0#k
    { subst hy
      have hx : Not (x = 0#k) := hne.resolve_right (fun h => h rfl)
      have hmbx : Not (F.mul b x = 0#k) := fun h => by
        cases (F.mul_eq_zero_iff b x).mp h with
        | inl h1 => exact hb h1
        | inr h2 => exact hx h2
      have hne_eq : Not (F.mul a 0#k = F.mul b x) := by rw [F.mul_zero]; exact Ne.symm hmbx
      simp only [hne_eq, decide_false]
      rw [xorBV_congr (g := fun _ => false)]
      { exact xorBV_false k }
      { intro t; simp [F.mul_zero, hb] } }
    { by_cases hrel : F.mul a y = F.mul b x
      { simp only [hrel, decide_true]
        let t0 := F.mul b (F.inv y)
        refine xorBV_unique_true _ t0 ?_ ?_
        { have h2 : F.mul t0 y = b := (F.unique_div hy).mpr rfl
          have h1 : F.mul t0 x = a := by
            apply F.mul_left_cancel hy
            calc F.mul y (F.mul t0 x)
                = F.mul (F.mul t0 y) x := by rw [<- F.mul_assoc, F.mul_comm y t0]
              _ = F.mul b x := by rw [h2]
              _ = F.mul a y := hrel.symm
              _ = F.mul y a := F.mul_comm a y
          simp [h1, h2] }
        { intro t ht
          have h2 := (of_decide_eq_true ht).2
          rw [bv_xor_eq_zero_iff] at h2
          exact (F.unique_div hy).mp h2.symm } }
      { simp only [hrel, decide_false]
        rw [xorBV_congr (g := fun _ => false)]
        { exact xorBV_false k }
        { intro t
          simp only [decide_eq_false_iff_not, not_and]
          intro h1 h2
          rw [bv_xor_eq_zero_iff] at h1 h2
          apply hrel
          rw [h1, h2, F.mul_assoc, F.mul_comm x y, <- F.mul_assoc] } } } }

theorem fiber_V2_s0 {k : Nat} (F : F2Field k) (y a b : BitVec k) :
    xorBV k (fun c => decide (And (a ^^^ F.mul c y = 0#k) (b = 0#k))) =
    (if b = 0#k then (if y = 0#k then false else true) else false) := by
  by_cases hb : b = 0#k
  { subst hb
    simp only [ite_true]
    by_cases hy : y = 0#k
    { subst hy
      simp only [ite_true, F.mul_zero, BitVec.xor_zero, and_true]
      exact xorBV_const_zero_of_pos F.k_pos _ }
    { simp only [hy, ite_false, and_true]
      let c0 := F.mul a (F.inv y)
      refine xorBV_unique_true _ c0 ?_ ?_
      { simp [c0, (F.unique_div hy).mpr rfl] }
      { intro c hc
        have h1 := of_decide_eq_true hc
        rw [bv_xor_eq_zero_iff] at h1
        exact (F.unique_div hy).mp h1.symm } } }
  { simp only [hb, ite_false]
    rw [xorBV_congr (g := fun _ => false)]
    { exact xorBV_false k }
    { intro c; simp } }

theorem fiber_V3_s0 {k : Nat} (F : F2Field k) (x y a b : BitVec k)
    (hne : Or (Not (x = 0#k)) (Not (y = 0#k))) :
    xorBV k (fun t => decide (And (a ^^^ F.mul t x ^^^ F.mul (F.mul t t) y = 0#k)
                                  (b ^^^ x ^^^ F.mul t y = 0#k))) =
    (if b = 0#k then (if y = 0#k then false else decide (a = 0#k))
     else decide (F.mul a y ^^^ F.mul b x = F.mul b b)) := by
  by_cases hy : y = 0#k
  { subst hy
    have hx : Not (x = 0#k) := hne.resolve_right (fun h => h rfl)
    by_cases hb : b = 0#k
    { subst hb
      simp only [ite_true, F.mul_zero, BitVec.zero_xor, BitVec.xor_zero]
      rw [xorBV_congr (g := fun _ => false)]
      { exact xorBV_false k }
      { intro t; simp [hx] } }
    { simp only [hb, ite_false, F.mul_zero, BitVec.xor_zero, BitVec.zero_xor]
      by_cases hbx : b = x
      { subst hbx
        simp only [decide_true, BitVec.xor_self, and_true]
        let t0 := F.mul a (F.inv b)
        refine xorBV_unique_true _ t0 ?_ ?_
        { simp [t0, (F.unique_div hb).mpr rfl] }
        { intro t ht
          have h1 := of_decide_eq_true ht
          rw [bv_xor_eq_zero_iff] at h1
          exact (F.unique_div hb).mp h1.symm } }
      { have hmb : Not (F.mul b x = F.mul b b) := fun h => hbx (F.mul_left_cancel hb h).symm
        simp only [hmb, decide_false]
        rw [xorBV_congr (g := fun _ => false)]
        { exact xorBV_false k }
        { intro t
          have hne_bx : Not (b ^^^ x = 0#k) := fun h => hbx ((bv_xor_eq_zero_iff b x).mp h)
          simp [hne_bx] } } } }
  { let t0 := F.mul (b ^^^ x) (F.inv y)
    have ht0_eq : F.mul t0 y = b ^^^ x := (F.unique_div hy).mpr rfl
    have huniq_t : forall t, Iff (b ^^^ x ^^^ F.mul t y = 0#k) (t = t0) := by
      intro t
      rw [bv_xor_eq_zero_iff]
      constructor
      { intro h; exact (F.unique_div hy).mp h.symm }
      { intro h; subst h; exact ht0_eq.symm }
    have hkey : Iff (a ^^^ F.mul t0 x ^^^ F.mul (F.mul t0 t0) y = 0#k)
                    (F.mul a y ^^^ F.mul b x = F.mul b b) := by
      have hmul_y : F.mul y (a ^^^ F.mul t0 x ^^^ F.mul (F.mul t0 t0) y) =
                    F.mul a y ^^^ F.mul b x ^^^ F.mul b b := by
        rw [F.mul_xor_right, F.mul_xor_right, F.mul_comm y a]
        have hterm1 : F.mul y (F.mul t0 x) = F.mul (b ^^^ x) x := by
          rw [<- F.mul_assoc, F.mul_comm y t0, ht0_eq]
        have hterm2 : F.mul y (F.mul (F.mul t0 t0) y) = F.mul (b ^^^ x) (b ^^^ x) := by
          calc F.mul y (F.mul (F.mul t0 t0) y)
              = F.mul (F.mul y (F.mul t0 t0)) y := (F.mul_assoc y (F.mul t0 t0) y).symm
            _ = F.mul (F.mul (F.mul y t0) t0) y := by rw [F.mul_assoc y t0 t0]
            _ = F.mul (F.mul y t0) (F.mul t0 y) := F.mul_assoc (F.mul y t0) t0 y
            _ = F.mul (F.mul t0 y) (F.mul t0 y) := by rw [F.mul_comm y t0]
            _ = F.mul (b ^^^ x) (b ^^^ x) := by rw [ht0_eq]
        rw [hterm1, hterm2, F.mul_xor_left, F.sq_xor,
            BitVec.xor_assoc (F.mul a y),
            bv_xor_cancel_outer (F.mul b x) (F.mul x x) (F.mul b b),
            <- BitVec.xor_assoc]
      constructor
      { intro h1
        have h2 := congrArg (F.mul y) h1
        rw [hmul_y, F.mul_zero] at h2
        exact (bv_xor_eq_zero_iff _ _).mp h2 }
      { intro h1
        have h2 : F.mul y (a ^^^ F.mul t0 x ^^^ F.mul (F.mul t0 t0) y) = 0#k := by
          rw [hmul_y, h1, BitVec.xor_self]
        exact (F.mul_eq_zero_iff y _).mp h2 |>.resolve_left hy }
    have hrhs_simp : (if b = 0#k then (if y = 0#k then false else decide (a = 0#k))
                      else decide (F.mul a y ^^^ F.mul b x = F.mul b b)) =
                     decide (F.mul a y ^^^ F.mul b x = F.mul b b) := by
      by_cases hb : b = 0#k
      { subst hb
        simp only [ite_true, hy, ite_false, F.zero_mul, BitVec.xor_zero]
        by_cases ha : a = 0#k
        { subst ha; simp [F.zero_mul] }
        { have hmay : Not (F.mul a y = 0#k) := fun h => by
            cases (F.mul_eq_zero_iff a y).mp h with
            | inl h1 => exact ha h1
            | inr h2 => exact hy h2
          simp [ha, hmay] } }
      { simp only [hb, ite_false] }
    rw [hrhs_simp]
    by_cases hcond : F.mul a y ^^^ F.mul b x = F.mul b b
    { simp only [hcond, decide_true]
      refine xorBV_unique_true _ t0 ?_ ?_
      { simp [hkey.mpr hcond, (huniq_t t0).mpr rfl] }
      { intro t ht
        exact (huniq_t t).mp (of_decide_eq_true ht).2 } }
    { simp only [hcond, decide_false]
      rw [xorBV_congr (g := fun _ => false)]
      { exact xorBV_false k }
      { intro t
        simp only [decide_eq_false_iff_not, not_and]
        intro h1 h2
        have ht := (huniq_t t).mp h2
        subst ht
        exact hcond (hkey.mp h1) } } }

/-- THEOREM 5 (CROWN JEWEL): Universal All-k (m = 2k -> infinity) 3-Flat
    Projective-Line Determinant-Cancellation Theorem! -/
theorem three_flat_projective_line_cancellation_all_k {k : Nat} (F : F2Field k)
    (B : BitVec (2 * k) -> BitVec (2 * k))
    (hB0 : B 0#(2 * k) = 0#(2 * k))
    (hBxor : forall u w, B (u ^^^ w) = B u ^^^ B w)
    (s : BitVec k) :
    Bool.xor (xorBV k (fun t => decide (forall v, B v ^^^ flatV1 F t v = 0#(2 * k) -> v = 0#(2 * k))))
      (Bool.xor (xorBV k (fun c => decide (forall v, B v ^^^ flatV2 F s c v = 0#(2 * k) -> v = 0#(2 * k))))
                (xorBV k (fun t => decide (forall v, B v ^^^ flatV3 F s t v = 0#(2 * k) -> v = 0#(2 * k)))))
    = true := by
  let B' : BitVec (2 * k) -> BitVec (2 * k) := fun v => B v ^^^ flatV1 F s v
  have hB'0 : B' 0#(2 * k) = 0#(2 * k) := by
    simp [B', hB0, (flatV1_linear F s).1]
  have hB'xor : forall u w, B' (u ^^^ w) = B' u ^^^ B' w := by
    intro u w
    dsimp only [B']
    rw [hBxor, (flatV1_linear F s).2]
    exact bv_xor_swap4 _ _ _ _
  cases flat_shift_s F s with
  | intro hsh1 hsh23 =>
    cases hsh23 with
    | intro hsh2 hsh3 =>
      rw [<- xorBV_translate s (fun t => decide (forall v, B v ^^^ flatV1 F t v = 0#(2 * k) -> v = 0#(2 * k)))]
      rw [<- xorBV_translate s (fun t => decide (forall v, B v ^^^ flatV3 F s t v = 0#(2 * k) -> v = 0#(2 * k)))]
      have heq1 : forall t, decide (forall v, B v ^^^ flatV1 F (t ^^^ s) v = 0#(2 * k) -> v = 0#(2 * k)) =
                            decide (forall v, B' v ^^^ flatV1 F t v = 0#(2 * k) -> v = 0#(2 * k)) := by
        intro t; congr 1; exact propext (forall_congr' fun v => by rw [hsh1, <- BitVec.xor_assoc])
      have heq2 : forall c, decide (forall v, B v ^^^ flatV2 F s c v = 0#(2 * k) -> v = 0#(2 * k)) =
                            decide (forall v, B' v ^^^ flatV2 F 0#k c v = 0#(2 * k) -> v = 0#(2 * k)) := by
        intro c; congr 1; exact propext (forall_congr' fun v => by rw [hsh2, <- BitVec.xor_assoc])
      have heq3 : forall t, decide (forall v, B v ^^^ flatV3 F s (t ^^^ s) v = 0#(2 * k) -> v = 0#(2 * k)) =
                            decide (forall v, B' v ^^^ flatV3 F 0#k t v = 0#(2 * k) -> v = 0#(2 * k)) := by
        intro t; congr 1; exact propext (forall_congr' fun v => by rw [hsh3, <- BitVec.xor_assoc])
      rw [xorBV_congr heq1, xorBV_congr heq2, xorBV_congr heq3]
      have hkp1 : forall t, decide (forall v, B' v ^^^ flatV1 F t v = 0#(2 * k) -> v = 0#(2 * k)) =
                            xorBV (2 * k) (fun v => decide (B' v ^^^ flatV1 F t v = 0#(2 * k))) := by
        intro t
        have hiff := f2_kernel_parity_iff_injective (fun v => B' v ^^^ flatV1 F t v)
          (by simp [hB'0, (flatV1_linear F t).1])
          (fun u w => by rw [hB'xor, (flatV1_linear F t).2]; exact bv_xor_swap4 _ _ _ _)
        cases h : xorBV (2 * k) (fun v => decide (B' v ^^^ flatV1 F t v = 0#(2 * k))) with
        | true => exact decide_eq_true (hiff.mpr h)
        | false => exact decide_eq_false (fun hi => by have := hiff.mp hi; rw [h] at this; cases this)
      have hkp2 : forall c, decide (forall v, B' v ^^^ flatV2 F 0#k c v = 0#(2 * k) -> v = 0#(2 * k)) =
                            xorBV (2 * k) (fun v => decide (B' v ^^^ flatV2 F 0#k c v = 0#(2 * k))) := by
        intro c
        have hiff := f2_kernel_parity_iff_injective (fun v => B' v ^^^ flatV2 F 0#k c v)
          (by simp [hB'0, (flatV2_linear F 0#k c).1])
          (fun u w => by rw [hB'xor, (flatV2_linear F 0#k c).2]; exact bv_xor_swap4 _ _ _ _)
        cases h : xorBV (2 * k) (fun v => decide (B' v ^^^ flatV2 F 0#k c v = 0#(2 * k))) with
        | true => exact decide_eq_true (hiff.mpr h)
        | false => exact decide_eq_false (fun hi => by have := hiff.mp hi; rw [h] at this; cases this)
      have hkp3 : forall t, decide (forall v, B' v ^^^ flatV3 F 0#k t v = 0#(2 * k) -> v = 0#(2 * k)) =
                            xorBV (2 * k) (fun v => decide (B' v ^^^ flatV3 F 0#k t v = 0#(2 * k))) := by
        intro t
        have hiff := f2_kernel_parity_iff_injective (fun v => B' v ^^^ flatV3 F 0#k t v)
          (by simp [hB'0, (flatV3_linear F 0#k t).1])
          (fun u w => by rw [hB'xor, (flatV3_linear F 0#k t).2]; exact bv_xor_swap4 _ _ _ _)
        cases h : xorBV (2 * k) (fun v => decide (B' v ^^^ flatV3 F 0#k t v = 0#(2 * k))) with
        | true => exact decide_eq_true (hiff.mpr h)
        | false => exact decide_eq_false (fun hi => by have := hiff.mp hi; rw [h] at this; cases this)
      rw [xorBV_congr hkp1, xorBV_congr hkp2, xorBV_congr hkp3]
      rw [xorBV_comm k (2 * k) (fun t v => decide (B' v ^^^ flatV1 F t v = 0#(2 * k))),
          xorBV_comm k (2 * k) (fun c v => decide (B' v ^^^ flatV2 F 0#k c v = 0#(2 * k))),
          xorBV_comm k (2 * k) (fun t v => decide (B' v ^^^ flatV3 F 0#k t v = 0#(2 * k))),
          <- xorBV_xor, <- xorBV_xor]
      let aMap : BitVec (2 * k) -> BitVec k := fun v => (splitBV (B' v)).1
      let bMap : BitVec (2 * k) -> BitVec k := fun v => (splitBV (B' v)).2
      let xMap : BitVec (2 * k) -> BitVec k := fun v => (splitBV v).1
      let yMap : BitVec (2 * k) -> BitVec k := fun v => (splitBV v).2
      let F0 : BitVec (2 * k) -> BitVec k := fun v => F.mul (aMap v) (yMap v) ^^^ F.mul (bMap v) (xMap v)
      let F1 : BitVec (2 * k) -> BitVec k := fun v => F0 v ^^^ F.mul (bMap v) (bMap v)
      have hpointwise : forall v : BitVec (2 * k),
          Bool.xor (xorBV k (fun t => decide (B' v ^^^ flatV1 F t v = 0#(2 * k))))
            (Bool.xor (xorBV k (fun c => decide (B' v ^^^ flatV2 F 0#k c v = 0#(2 * k))))
                      (xorBV k (fun t => decide (B' v ^^^ flatV3 F 0#k t v = 0#(2 * k))))) =
          Bool.xor (decide (And (Not (v = 0#(2 * k))) (bMap v = 0#k)))
                   (Bool.xor (decide (F0 v = 0#k)) (decide (F1 v = 0#k))) := by
        intro v
        by_cases hv : v = 0#(2 * k)
        { subst hv
          have hz1 : xorBV k (fun t => decide (B' 0#(2 * k) ^^^ flatV1 F t 0#(2 * k) = 0#(2 * k))) = false := by
            rw [xorBV_congr (g := fun _ => true) (fun t => by simp [hB'0, (flatV1_linear F t).1])]
            exact xorBV_const_zero_of_pos F.k_pos true
          have hz2 : xorBV k (fun c => decide (B' 0#(2 * k) ^^^ flatV2 F 0#k c 0#(2 * k) = 0#(2 * k))) = false := by
            rw [xorBV_congr (g := fun _ => true) (fun c => by simp [hB'0, (flatV2_linear F 0#k c).1])]
            exact xorBV_const_zero_of_pos F.k_pos true
          have hz3 : xorBV k (fun t => decide (B' 0#(2 * k) ^^^ flatV3 F 0#k t 0#(2 * k) = 0#(2 * k))) = false := by
            rw [xorBV_congr (g := fun _ => true) (fun t => by simp [hB'0, (flatV3_linear F 0#k t).1])]
            exact xorBV_const_zero_of_pos F.k_pos true
          have hF0z : F0 0#(2 * k) = 0#k := by
            simp [F0, aMap, bMap, xMap, yMap, hB'0, split_zero, F.mul_zero]
          have hF1z : F1 0#(2 * k) = 0#k := by
            simp [F1, hF0z, bMap, hB'0, split_zero, F.mul_zero]
          rw [hz1, hz2, hz3, hF0z, hF1z]
          simp }
        { have hne : Or (Not (xMap v = 0#k)) (Not (yMap v = 0#k)) :=
            Classical.byContradiction (fun hboth => by
              have hx0 : xMap v = 0#k := Classical.byContradiction (fun h => hboth (Or.inl h))
              have hy0 : yMap v = 0#k := Classical.byContradiction (fun h => hboth (Or.inr h))
              apply hv
              rw [<- join_split v]
              exact (join_eq_zero_iff (splitBV v)).mpr (And.intro hx0 hy0))
          have heqV1 : forall t, decide (B' v ^^^ flatV1 F t v = 0#(2 * k)) =
                                 decide (And (aMap v ^^^ F.mul t (xMap v) = 0#k)
                                             (bMap v ^^^ F.mul t (yMap v) = 0#k)) := by
            intro t
            have h : B' v ^^^ flatV1 F t v =
                joinBV (Prod.mk (aMap v ^^^ F.mul t (xMap v)) (bMap v ^^^ F.mul t (yMap v))) := by
              rw [<- join_split (B' v), flatV1, <- join_xor]
            rw [h]; simp [join_eq_zero_iff]
          have heqV2 : forall c, decide (B' v ^^^ flatV2 F 0#k c v = 0#(2 * k)) =
                                 decide (And (aMap v ^^^ F.mul c (yMap v) = 0#k) (bMap v = 0#k)) := by
            intro c
            have h : B' v ^^^ flatV2 F 0#k c v =
                joinBV (Prod.mk (aMap v ^^^ F.mul c (yMap v)) (bMap v)) := by
              rw [<- join_split (B' v), flatV2]
              simp only [F.zero_mul, BitVec.zero_xor]
              rw [<- join_xor]
              simp [aMap, bMap, yMap]
            rw [h]; simp [join_eq_zero_iff]
          have heqV3 : forall t, decide (B' v ^^^ flatV3 F 0#k t v = 0#(2 * k)) =
                                 decide (And (aMap v ^^^ F.mul t (xMap v) ^^^ F.mul (F.mul t t) (yMap v) = 0#k)
                                             (bMap v ^^^ xMap v ^^^ F.mul t (yMap v) = 0#k)) := by
            intro t
            have h : B' v ^^^ flatV3 F 0#k t v =
                joinBV (Prod.mk (aMap v ^^^ F.mul t (xMap v) ^^^ F.mul (F.mul t t) (yMap v))
                                (bMap v ^^^ xMap v ^^^ F.mul t (yMap v))) := by
              rw [<- join_split (B' v), flatV3]
              simp only [F.zero_mul, BitVec.zero_xor]
              rw [<- join_xor]
              simp [aMap, bMap, xMap, yMap, BitVec.xor_assoc]
            rw [h]; simp [join_eq_zero_iff]
          rw [xorBV_congr heqV1, xorBV_congr heqV2, xorBV_congr heqV3]
          rw [fiber_V1_s0 F _ _ _ _ hne, fiber_V2_s0 F, fiber_V3_s0 F _ _ _ _ hne]
          by_cases hb : bMap v = 0#k
          { have hF_same : F1 v = F0 v := by simp [F1, hb, F.mul_zero]
            simp only [hb, ite_true, hv, not_false_eq_true, and_self, decide_true,
                       hF_same, Bool.xor_self, Bool.xor_false]
            by_cases hy : yMap v = 0#k
            { simp only [hy, ite_true]; rfl }
            { simp only [hy, ite_false]
              cases decide (aMap v = 0#k) <;> rfl } }
          { simp only [hb, ite_false, and_false, decide_false, Bool.false_xor]
            have hF0_eq : Iff (F0 v = 0#k) (F.mul (aMap v) (yMap v) = F.mul (bMap v) (xMap v)) :=
              bv_xor_eq_zero_iff _ _
            have hF1_eq : Iff (F1 v = 0#k)
                (F.mul (aMap v) (yMap v) ^^^ F.mul (bMap v) (xMap v) = F.mul (bMap v) (bMap v)) :=
              bv_xor_eq_zero_iff _ _
            simp [hF0_eq, hF1_eq] } }
      rw [xorBV_congr hpointwise, xorBV_xor, xorBV_xor]
      have hb0 : bMap 0#(2 * k) = 0#k := by simp [bMap, hB'0, split_zero]
      have hbxor : forall u w, bMap (u ^^^ w) = bMap u ^^^ bMap w := by
        intro u w; simp [bMap, hB'xor, split_xor]
      have hterm1 : xorBV (2 * k) (fun v => decide (And (Not (v = 0#(2 * k))) (bMap v = 0#k))) = true :=
        f2_double_dim_kernel_nonzero_odd F.k_pos bMap hb0 hbxor
      have hterm2 : xorBV (2 * k) (fun v => decide (F1 v = 0#k)) =
                    xorBV (2 * k) (fun v => decide (F0 v = 0#k)) := by
        rw [xorBV_congr (fun v => decide_eq_zero_as_prod (F1 v))]
        rw [xorBV_congr (fun v => decide_eq_zero_as_prod (F0 v))]
        let q : Nat -> BitVec (2 * k) -> Bool := fun j v => Bool.xor true ((F0 v).getLsbD j)
        let l : Nat -> BitVec (2 * k) -> Bool := fun j v => (F.mul (bMap v) (bMap v)).getLsbD j
        have hF1_bits : forall v, prodFin k (fun j => Bool.xor true ((F1 v).getLsbD j)) =
                                  prodFin k (fun j => Bool.xor (q j v) (l j v)) := by
          intro v
          have haux : forall m, prodFin m (fun j => Bool.xor true ((F1 v).getLsbD j)) =
                                prodFin m (fun j => Bool.xor (q j v) (l j v)) := by
            intro m
            induction m with
            | zero => rfl
            | succ r ihr =>
              simp only [prodFin, q, l, F1, BitVec.getLsbD_xor, Bool.xor_assoc]
          exact haux k
        rw [xorBV_congr hF1_bits]
        refine f2_quad_plus_lin_product_invariance q l ?_ ?_
        { intro j _
          apply HasDegLe.xor (HasDegLe.const true 2)
          simp only [F0, BitVec.getLsbD_xor]
          refine HasDegLe.xor ?_ ?_
          { exact hasDegLe_two_of_mul_linear F aMap yMap
              (by simp [aMap, hB'0, split_zero]) (fun u w => by simp [aMap, hB'xor, split_xor])
              (by simp [yMap, split_zero]) (fun u w => by simp [yMap, split_xor]) j }
          { exact hasDegLe_two_of_mul_linear F bMap xMap
              hb0 hbxor
              (by simp [xMap, split_zero]) (fun u w => by simp [xMap, split_xor]) j } }
        { intro j _
          exact hasDegLe_one_of_linear (l j)
            (by simp [l, hb0, F.mul_zero])
            (fun u w => by simp [l, hbxor, F.sq_xor]) }
      rw [hterm1, hterm2, Bool.xor_self]
      rfl

/-! ### 8. Universal Cardinality (3*2^k - 2 / 3*2^k - 3) & Full-Rank Theorems -/

/-- THEOREM 6: Universal exact overlap & disjointness of the 3 flats (all k >= 1, all s). -/
theorem three_flat_exact_overlap_and_disjointness {k : Nat} (F : F2Field k) (s : BitVec k) :
    And (forall t1 t2, (forall v, flatV1 F t1 v = flatV1 F t2 v) -> t1 = t2)
    (And (forall c1 c2, (forall v, flatV2 F s c1 v = flatV2 F s c2 v) -> c1 = c2)
    (And (forall t1 t2, (forall v, flatV3 F s t1 v = flatV3 F s t2 v) -> t1 = t2)
    (And (forall t c, Iff (forall v, flatV1 F t v = flatV2 F s c v) (And (t = s) (c = 0#k)))
    (And (forall t1 t2, Not (forall v, flatV3 F s t1 v = flatV1 F t2 v))
         (forall t c, Not (forall v, flatV3 F s t v = flatV2 F s c v)))))) := by
  let e1 := joinBV (Prod.mk F.one 0#k)
  let e2 := joinBV (Prod.mk 0#k F.one)
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))))
  { intro t1 t2 h
    have h1 := congrArg (fun v => (splitBV v).1) (h e1)
    simpa [flatV1, e1, split_join, F.mul_one] using h1 }
  { intro c1 c2 h
    have h1 := congrArg (fun v => (splitBV v).1) (h e2)
    simp only [flatV2, e2, split_join, F.mul_zero, F.mul_one, BitVec.zero_xor] at h1
    exact h1 }
  { intro t1 t2 h
    have h1 := congrArg (fun v => (splitBV v).2) (h e2)
    simp only [flatV3, e2, split_join, F.mul_one, BitVec.zero_xor] at h1
    exact h1 }
  { intro t c
    constructor
    { intro h
      have h1 := congrArg (fun v => (splitBV v).2) (h e2)
      simp only [flatV1, flatV2, e2, split_join, F.mul_one] at h1
      have h2 := congrArg (fun v => (splitBV v).1) (h e2)
      simp only [flatV1, flatV2, e2, split_join, F.mul_zero, F.mul_one, BitVec.zero_xor] at h2
      exact And.intro h1 h2.symm }
    { intro htc v
      cases htc with
      | intro ht hc =>
        subst ht; subst hc
        simp [flatV1, flatV2, F.zero_mul] } }
  { intro t1 t2 h
    have h1 := congrArg (fun v => (splitBV v).2) (h e1)
    simp only [flatV3, flatV1, e1, split_join, F.mul_zero, BitVec.xor_zero] at h1
    exact F.one_ne_zero h1 }
  { intro t c h
    have h1 := congrArg (fun v => (splitBV v).2) (h e1)
    simp only [flatV3, flatV2, e1, split_join, F.mul_zero, BitVec.xor_zero] at h1
    exact F.one_ne_zero h1 }

/-- THEOREM 7: Universal Full-Rank Theorem (all k >= 1, all F_q, all s != 0). -/
theorem three_flat_all_nonzero_injective_when_s_ne_zero {k : Nat} (F : F2Field k)
    (s : BitVec k) (hs : Not (s = 0#k)) :
    And (forall t, Not (t = 0#k) -> forall v, flatV1 F t v = 0#(2 * k) -> v = 0#(2 * k))
    (And (forall c, forall v, flatV2 F s c v = 0#(2 * k) -> v = 0#(2 * k))
         (forall t, forall v, flatV3 F s t v = 0#(2 * k) -> v = 0#(2 * k))) := by
  refine And.intro ?_ (And.intro ?_ ?_)
  { intro t ht v hv
    simp only [flatV1, join_eq_zero_iff] at hv
    have hx := (F.mul_eq_zero_iff t (splitBV v).1).mp hv.1 |>.resolve_left ht
    have hy := (F.mul_eq_zero_iff t (splitBV v).2).mp hv.2 |>.resolve_left ht
    rw [<- join_split v]; exact (join_eq_zero_iff _).mpr (And.intro hx hy) }
  { intro c v hv
    simp only [flatV2, join_eq_zero_iff] at hv
    have hy := (F.mul_eq_zero_iff s (splitBV v).2).mp hv.2 |>.resolve_left hs
    rw [hy, F.mul_zero, BitVec.xor_zero] at hv
    have hx := (F.mul_eq_zero_iff s (splitBV v).1).mp hv.1 |>.resolve_left hs
    rw [<- join_split v]; exact (join_eq_zero_iff _).mpr (And.intro hx hy) }
  { intro t v hv
    simp only [flatV3, join_eq_zero_iff] at hv
    have h1 := hv.1
    have h2 := hv.2
    have hx_eq : (splitBV v).1 = F.mul t (splitBV v).2 :=
      (bv_xor_eq_zero_iff (splitBV v).1 (F.mul t (splitBV v).2)).mp h2
    rw [hx_eq, <- F.mul_assoc, F.mul_xor_left,
        BitVec.xor_comm (F.mul (F.mul s s) (splitBV v).2) (F.mul (F.mul t t) (splitBV v).2),
        <- BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor] at h1
    have hss_ne : Not (F.mul s s = 0#k) := fun h => by
      cases (F.mul_eq_zero_iff s s).mp h with | inl h0 => exact hs h0 | inr h0 => exact hs h0
    have hy := (F.mul_eq_zero_iff (F.mul s s) (splitBV v).2).mp h1 |>.resolve_left hss_ne
    rw [hy, F.mul_zero] at hx_eq
    rw [<- join_split v]; exact (join_eq_zero_iff _).mpr (And.intro hx_eq hy) }

/-! ### 9. Concrete Finite Fields GF(2), GF(4), GF(8), GF(16), GF(32) (m = 2, 4, 6, 8, 10) -/

def gfMulLoop (k poly a b : Nat) : Nat -> Nat -> Nat
  | 0, acc => acc
  | i + 1, acc =>
    let bit := k - 1 - i
    let acc' := if b.testBit bit then acc ^^^ a else acc
    let a1 := a <<< 1
    let a2 := if a1.testBit k then a1 ^^^ poly else a1
    gfMulLoop k poly a2 b i acc'

def gfMul {k : Nat} (poly : Nat) (a b : BitVec k) : BitVec k :=
  BitVec.ofNat k (gfMulLoop k poly a.toNat b.toNat k 0)

def gfPow {k : Nat} (poly : Nat) (a : BitVec k) : Nat -> BitVec k
  | 0 => 1#k
  | e + 1 => gfMul poly a (gfPow poly a e)

def gfInv {k : Nat} (poly : Nat) (a : BitVec k) : BitVec k :=
  gfPow poly a (2 ^ k - 2)

theorem gfMulLoop_xor_right (k poly a b c : Nat) :
    forall n acc1 acc2,
      gfMulLoop k poly a (b ^^^ c) n (acc1 ^^^ acc2) =
      gfMulLoop k poly a b n acc1 ^^^ gfMulLoop k poly a c n acc2 := by
  intro n
  induction n generalizing a with
  | zero => intro _ _; rfl
  | succ i ih =>
    intro acc1 acc2
    simp only [gfMulLoop, Nat.testBit_xor]
    have hacc :
        (if Bool.xor (b.testBit (k - 1 - i)) (c.testBit (k - 1 - i))
         then (acc1 ^^^ acc2) ^^^ a else acc1 ^^^ acc2) =
        ((if b.testBit (k - 1 - i) then acc1 ^^^ a else acc1) ^^^
         (if c.testBit (k - 1 - i) then acc2 ^^^ a else acc2)) := by
      cases b.testBit (k - 1 - i) <;> cases c.testBit (k - 1 - i)
      { simp }
      { simp [Nat.xor_assoc] }
      { simp only [Bool.xor_false, Bool.false_eq_true, ite_true, ite_false]
        rw [Nat.xor_assoc, Nat.xor_comm acc2 a, <- Nat.xor_assoc] }
      { simp only [Bool.xor_self, Bool.false_eq_true, ite_false, ite_true]
        rw [Nat.xor_assoc, <- Nat.xor_assoc a acc2 a, Nat.xor_comm a acc2,
            Nat.xor_assoc acc2 a a, Nat.xor_self, Nat.xor_zero] }
    rw [hacc]
    exact ih _ _ _

theorem gfMul_xor_right {k : Nat} (poly : Nat) (a b c : BitVec k) :
    gfMul poly a (b ^^^ c) = gfMul poly a b ^^^ gfMul poly a c := by
  simp only [gfMul, BitVec.toNat_xor]
  have h := gfMulLoop_xor_right k poly a.toNat b.toNat c.toNat k 0 0
  simp only [Nat.xor_zero] at h
  rw [h, BitVec.ofNat_xor]

theorem gfMul_zero {k : Nat} (poly : Nat) (a : BitVec k) :
    gfMul poly a 0#k = 0#k := by
  have h := gfMul_xor_right poly a 0#k 0#k
  simp only [BitVec.xor_self] at h
  exact h

/-- Basis-reduced O(k^3 + q*k) Boolean field-axiom checker (instant even for GF32!). -/
def checkFieldAxiomsFast {k : Nat} (poly : Nat) : Bool :=
  let N := 2 ^ k
  let mul := fun a b => gfMul (k := k) poly a b
  let inv := fun a => gfInv (k := k) poly a
  let all1 (P : BitVec k -> Bool) : Bool :=
    (List.range N).all (fun a => P (BitVec.ofNat k a))
  let allBasis (P : BitVec k -> Bool) : Bool :=
    (List.range k).all (fun i => P ((1#k) <<< i))
  decide (Not (1#k = 0#k)) &&
  all1 (fun a => allBasis (fun b => decide (mul a b = mul b a))) &&
  allBasis (fun a => allBasis (fun b => allBasis (fun c => decide (mul (mul a b) c = mul a (mul b c))))) &&
  all1 (fun a => decide (mul a 1#k = a)) &&
  all1 (fun a => decide (Or (a = 0#k) (mul a (inv a) = 1#k)))

theorem linear_eq_of_basis {k : Nat} (f g : BitVec k -> BitVec k)
    (hf0 : f 0#k = 0#k) (hfx : forall a b, f (a ^^^ b) = f a ^^^ f b)
    (hg0 : g 0#k = 0#k) (hgx : forall a b, g (a ^^^ b) = g a ^^^ g b)
    (hbas : forall i, i < k -> f ((1#k) <<< i) = g ((1#k) <<< i)) :
    forall x : BitVec k, f x = g x := by
  have haux : forall m, m <= k -> forall x : BitVec k,
      (forall j, m <= j -> x.getLsbD j = false) -> f x = g x := by
    intro m
    induction m with
    | zero =>
      intro _ x hx
      have hx0 : x = 0#k := by
        apply BitVec.eq_of_getLsbD_eq; intro j _; simpa using hx j (Nat.zero_le j)
      subst hx0; rw [hf0, hg0]
    | succ r ihr =>
      intro hm x hx
      let xr := x ^^^ (if x.getLsbD r then (1#k) <<< r else 0#k)
      have hxr : forall j, r <= j -> xr.getLsbD j = false := by
        intro j hj
        by_cases heqj : j = r
        { subst heqj
          cases hbr : x.getLsbD j with
          | false => dsimp only [xr]; rw [hbr]; simp [hbr]
          | true =>
            have hlt : j < k := Nat.lt_of_succ_le hm
            dsimp only [xr]; rw [hbr]; simp only [ite_true, BitVec.getLsbD_xor, hbr]
            rw [bv_getLsbD_one_shiftLeft]; simp [hlt] }
        { have hgt : r + 1 <= j := by omega
          have hxj := hx j hgt
          cases hbr : x.getLsbD r with
          | false => dsimp only [xr]; rw [hbr]; simp [hxj]
          | true =>
            dsimp only [xr]; rw [hbr]; simp only [ite_true, BitVec.getLsbD_xor, hxj]
            rw [bv_getLsbD_one_shiftLeft]; simp [heqj] }
      have hih := ihr (Nat.le_of_succ_le hm) xr hxr
      cases hbr : x.getLsbD r with
      | false =>
        have hxeq : xr = x := by dsimp only [xr]; rw [hbr]; simp
        rwa [hxeq] at hih
      | true =>
        have hxeq : x = xr ^^^ ((1#k) <<< r) := by
          dsimp only [xr]; rw [hbr]; simp only [ite_true]; rw [bv_xor_cancel_right]
        rw [hxeq, hfx, hgx, hih, hbas r (Nat.lt_of_succ_le hm)]
  intro x
  exact haux k (Nat.le_refl k) x (fun j hj => bv_getLsbD_ge_width x j hj)

theorem gfMulLoop_xor_left (k poly b : Nat) :
    forall n a1 a2 acc1 acc2,
      gfMulLoop k poly (a1 ^^^ a2) b n (acc1 ^^^ acc2) =
      gfMulLoop k poly a1 b n acc1 ^^^ gfMulLoop k poly a2 b n acc2 := by
  intro n
  induction n with
  | zero => intro _ _ _ _; rfl
  | succ i ih =>
    intro a1 a2 acc1 acc2
    simp only [gfMulLoop]
    have hacc :
        (if b.testBit (k - 1 - i) then (acc1 ^^^ acc2) ^^^ (a1 ^^^ a2) else acc1 ^^^ acc2) =
        ((if b.testBit (k - 1 - i) then acc1 ^^^ a1 else acc1) ^^^
         (if b.testBit (k - 1 - i) then acc2 ^^^ a2 else acc2)) := by
      cases b.testBit (k - 1 - i) with
      | false => rfl
      | true =>
        simp only [ite_true]
        rw [Nat.xor_assoc, Nat.xor_assoc, <- Nat.xor_assoc acc2 a1 a2,
            Nat.xor_comm acc2 a1, Nat.xor_assoc a1 acc2 a2]
    have hshift :
        (if ((a1 ^^^ a2) <<< 1).testBit k then ((a1 ^^^ a2) <<< 1) ^^^ poly else (a1 ^^^ a2) <<< 1) =
        ((if (a1 <<< 1).testBit k then (a1 <<< 1) ^^^ poly else a1 <<< 1) ^^^
         (if (a2 <<< 1).testBit k then (a2 <<< 1) ^^^ poly else a2 <<< 1)) := by
      have hsl : (a1 ^^^ a2) <<< 1 = (a1 <<< 1) ^^^ (a2 <<< 1) := by
        apply Nat.eq_of_testBit_eq
        intro j
        cases j with
        | zero => simp
        | succ _ => simp [Nat.testBit_shiftLeft, Nat.testBit_xor]
      rw [hsl, Nat.testBit_xor]
      cases (a1 <<< 1).testBit k <;> cases (a2 <<< 1).testBit k
      { simp }
      { simp [Nat.xor_assoc] }
      { simp only [Bool.xor_false, Bool.false_eq_true, ite_true, ite_false]
        rw [Nat.xor_assoc, Nat.xor_comm (a2 <<< 1) poly, <- Nat.xor_assoc] }
      { simp only [Bool.xor_self, Bool.false_eq_true, ite_false, ite_true]
        rw [Nat.xor_assoc, <- Nat.xor_assoc poly (a2 <<< 1) poly, Nat.xor_comm poly (a2 <<< 1),
            Nat.xor_assoc (a2 <<< 1) poly poly, Nat.xor_self, Nat.xor_zero] }
    rw [hacc, hshift]
    exact ih _ _ _ _

theorem gfMul_xor_left {k : Nat} (poly : Nat) (a b c : BitVec k) :
    gfMul poly (a ^^^ b) c = gfMul poly a c ^^^ gfMul poly b c := by
  simp only [gfMul, BitVec.toNat_xor]
  have h := gfMulLoop_xor_left k poly c.toNat k a.toNat b.toNat 0 0
  simp only [Nat.xor_zero] at h
  rw [h, BitVec.ofNat_xor]

theorem gfMul_zero_left {k : Nat} (poly : Nat) (a : BitVec k) :
    gfMul poly 0#k a = 0#k := by
  have h := gfMul_xor_left poly 0#k 0#k a
  simp only [BitVec.xor_self] at h
  exact h

def of_checkFieldAxiomsFast {k : Nat} {poly : Nat}
    (h : checkFieldAxiomsFast (k := k) poly = true) : F2Field k := by
  simp only [checkFieldAxiomsFast, Bool.and_eq_true] at h
  cases h with
  | intro h1234 hmi =>
    cases h1234 with
    | intro h123 hm1 =>
      cases h123 with
      | intro h12 hma_b =>
        cases h12 with
        | intro h1 hmc_b =>
          have hcomm : forall a b : BitVec k, gfMul poly a b = gfMul poly b a := by
            intro a
            exact linear_eq_of_basis
              (fun b => gfMul poly a b)
              (fun b => gfMul poly b a)
              (gfMul_zero poly a) (fun x y => gfMul_xor_right poly a x y)
              (gfMul_zero_left poly a) (fun x y => gfMul_xor_left poly x y a)
              (fun i hi => by
                have h1 := List.all_eq_true.mp hmc_b a.toNat (List.mem_range.mpr a.isLt)
                have h2 := List.all_eq_true.mp h1 i (List.mem_range.mpr hi)
                rw [BitVec.ofNat_toNat, BitVec.setWidth_eq] at h2
                exact of_decide_eq_true h2)
          have hassoc : forall a b c : BitVec k,
              gfMul poly (gfMul poly a b) c = gfMul poly a (gfMul poly b c) := by
            intro a b c
            have h_bb : forall i, i < k -> forall j, j < k -> forall z : BitVec k,
                gfMul poly (gfMul poly ((1#k) <<< i) ((1#k) <<< j)) z =
                gfMul poly ((1#k) <<< i) (gfMul poly ((1#k) <<< j) z) := by
              intro i hi j hj
              exact linear_eq_of_basis
                (fun z => gfMul poly (gfMul poly ((1#k) <<< i) ((1#k) <<< j)) z)
                (fun z => gfMul poly ((1#k) <<< i) (gfMul poly ((1#k) <<< j) z))
                (gfMul_zero poly _) (fun x y => gfMul_xor_right poly _ x y)
                (by rw [gfMul_zero, gfMul_zero]) (fun x y => by rw [gfMul_xor_right, gfMul_xor_right])
                (fun l hl => by
                  have h1 := List.all_eq_true.mp hma_b i (List.mem_range.mpr hi)
                  have h2 := List.all_eq_true.mp h1 j (List.mem_range.mpr hj)
                  have h3 := List.all_eq_true.mp h2 l (List.mem_range.mpr hl)
                  exact of_decide_eq_true h3)
            have h_b : forall i, i < k -> forall y : BitVec k,
                gfMul poly (gfMul poly ((1#k) <<< i) y) c =
                gfMul poly ((1#k) <<< i) (gfMul poly y c) := by
              intro i hi
              exact linear_eq_of_basis
                (fun y => gfMul poly (gfMul poly ((1#k) <<< i) y) c)
                (fun y => gfMul poly ((1#k) <<< i) (gfMul poly y c))
                (by rw [gfMul_zero, gfMul_zero_left]) (fun u w => by rw [gfMul_xor_right, gfMul_xor_left])
                (by rw [gfMul_zero_left, gfMul_zero]) (fun u w => by rw [gfMul_xor_left, gfMul_xor_right])
                (fun j hj => h_bb i hi j hj c)
            exact linear_eq_of_basis
              (fun x => gfMul poly (gfMul poly x b) c)
              (fun x => gfMul poly x (gfMul poly b c))
              (by rw [gfMul_zero_left, gfMul_zero_left]) (fun u w => by rw [gfMul_xor_left, gfMul_xor_left])
              (gfMul_zero_left poly _) (fun u w => gfMul_xor_left poly u w _)
              (fun i hi => h_b i hi b) a
          exact {
            one := 1#k
            mul := gfMul poly
            inv := gfInv poly
            one_ne_zero := of_decide_eq_true h1
            mul_zero := gfMul_zero poly
            mul_comm := hcomm
            mul_assoc := hassoc
            mul_one := fun a => by
              have h1 := List.all_eq_true.mp hm1 a.toNat (List.mem_range.mpr a.isLt)
              rw [BitVec.ofNat_toNat, BitVec.setWidth_eq] at h1
              exact of_decide_eq_true h1
            mul_xor_right := gfMul_xor_right poly
            mul_inv_cancel := fun a ha => by
              have hinv := List.all_eq_true.mp hmi a.toNat (List.mem_range.mpr a.isLt)
              rw [BitVec.ofNat_toNat, BitVec.setWidth_eq] at hinv
              exact Or.resolve_left (of_decide_eq_true hinv) ha
          }

def GF2  : F2Field 1 := of_checkFieldAxiomsFast (k := 1) (poly := 0x3)  (by decide)
def GF4  : F2Field 2 := of_checkFieldAxiomsFast (k := 2) (poly := 0x7)  (by decide)
def GF8  : F2Field 3 := of_checkFieldAxiomsFast (k := 3) (poly := 0xb)  (by decide)
def GF16 : F2Field 4 := of_checkFieldAxiomsFast (k := 4) (poly := 0x13) (by decide)
def GF32 : F2Field 5 := of_checkFieldAxiomsFast (k := 5) (poly := 0x25) (by decide)

/-- THEOREM 8: Concrete Lean 4.37.1 instantiation for m = 2 (3/4), m = 4 (9/10),
    m = 6 (21/22), m = 8 (45/46 across all 2^64 = 1.84e19 matrices!), and
    m = 10 (93/94 across all 2^100 = 1.27e30 matrices!)! -/
theorem concrete_m2_m4_m6_m8_m10_3flat_exact :
    And (forall (B : BitVec 2 -> BitVec 2), B 0#2 = 0#2 -> (forall u w, B (u ^^^ w) = B u ^^^ B w) ->
      Bool.xor (xorBV 1 (fun t => decide (forall v, B v ^^^ flatV1 GF2 t v = 0#2 -> v = 0#2)))
        (Bool.xor (xorBV 1 (fun c => decide (forall v, B v ^^^ flatV2 GF2 1#1 c v = 0#2 -> v = 0#2)))
                  (xorBV 1 (fun t => decide (forall v, B v ^^^ flatV3 GF2 1#1 t v = 0#2 -> v = 0#2)))) = true)
    (And (forall (B : BitVec 4 -> BitVec 4), B 0#4 = 0#4 -> (forall u w, B (u ^^^ w) = B u ^^^ B w) ->
      Bool.xor (xorBV 2 (fun t => decide (forall v, B v ^^^ flatV1 GF4 t v = 0#4 -> v = 0#4)))
        (Bool.xor (xorBV 2 (fun c => decide (forall v, B v ^^^ flatV2 GF4 3#2 c v = 0#4 -> v = 0#4)))
                  (xorBV 2 (fun t => decide (forall v, B v ^^^ flatV3 GF4 3#2 t v = 0#4 -> v = 0#4)))) = true)
    (And (forall (B : BitVec 6 -> BitVec 6), B 0#6 = 0#6 -> (forall u w, B (u ^^^ w) = B u ^^^ B w) ->
      Bool.xor (xorBV 3 (fun t => decide (forall v, B v ^^^ flatV1 GF8 t v = 0#6 -> v = 0#6)))
        (Bool.xor (xorBV 3 (fun c => decide (forall v, B v ^^^ flatV2 GF8 1#3 c v = 0#6 -> v = 0#6)))
                  (xorBV 3 (fun t => decide (forall v, B v ^^^ flatV3 GF8 1#3 t v = 0#6 -> v = 0#6)))) = true)
    (And (forall (B : BitVec 8 -> BitVec 8), B 0#8 = 0#8 -> (forall u w, B (u ^^^ w) = B u ^^^ B w) ->
      Bool.xor (xorBV 4 (fun t => decide (forall v, B v ^^^ flatV1 GF16 t v = 0#8 -> v = 0#8)))
        (Bool.xor (xorBV 4 (fun c => decide (forall v, B v ^^^ flatV2 GF16 10#4 c v = 0#8 -> v = 0#8)))
                  (xorBV 4 (fun t => decide (forall v, B v ^^^ flatV3 GF16 10#4 t v = 0#8 -> v = 0#8)))) = true)
         (forall (B : BitVec 10 -> BitVec 10), B 0#10 = 0#10 -> (forall u w, B (u ^^^ w) = B u ^^^ B w) ->
      Bool.xor (xorBV 5 (fun t => decide (forall v, B v ^^^ flatV1 GF32 t v = 0#10 -> v = 0#10)))
        (Bool.xor (xorBV 5 (fun c => decide (forall v, B v ^^^ flatV2 GF32 1#5 c v = 0#10 -> v = 0#10)))
                  (xorBV 5 (fun t => decide (forall v, B v ^^^ flatV3 GF32 1#5 t v = 0#10 -> v = 0#10)))) = true)))) :=
  And.intro (fun B h0 hx => three_flat_projective_line_cancellation_all_k GF2  B h0 hx 1#1)
  (And.intro (fun B h0 hx => three_flat_projective_line_cancellation_all_k GF4  B h0 hx 3#2)
  (And.intro (fun B h0 hx => three_flat_projective_line_cancellation_all_k GF8  B h0 hx 1#3)
  (And.intro (fun B h0 hx => three_flat_projective_line_cancellation_all_k GF16 B h0 hx 10#4)
             (fun B h0 hx => three_flat_projective_line_cancellation_all_k GF32 B h0 hx 1#5))))

#print axioms f2_degree_lt_n_xor_sum_zero
#print axioms f2_quad_plus_lin_product_invariance
#print axioms f2_kernel_parity_iff_injective
#print axioms f2_double_dim_kernel_nonzero_odd
#print axioms three_flat_projective_line_cancellation_all_k
#print axioms three_flat_exact_overlap_and_disjointness
#print axioms three_flat_all_nonzero_injective_when_s_ne_zero
#print axioms concrete_m2_m4_m6_m8_m10_3flat_exact

end CatOSv440Universal3Flat
