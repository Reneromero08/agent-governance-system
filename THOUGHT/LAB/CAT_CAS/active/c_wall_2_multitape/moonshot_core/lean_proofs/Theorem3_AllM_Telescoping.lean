/-
  Theorem3_AllM_Telescoping.lean
  Zero-Mathlib Lean 4.35.0 machine proofs of Theorem 3:
    1. General All-m >= 3 Symmetric Telescoping Theorem (t = m + 2 vs 2^m + 1):
       Proves for EVERY integer m >= 3 (both odd and even m to infinity!) that
       the degree-m target monomial targetMon = (0, ..., 0; m) (representing AND_m(x))
       lies inside the GF(2) span of the (m + 1) shift operators
       {shiftZero, shiftSingle 0, ..., shiftSingle (m - 2), shiftAll}
       using the exact Kummer/Lucas pairwise-disjoint bitmask expansion and our
       one-line invariant alpha(d, dx) := (dx >= 1) && (forall i, d i <= 1).
    2. Concrete m = 2 (GL(6, F_2), 4d + 2c + 1o, t = 4, g = 0) reversible linear
       catalytic circuit: 64/64 gate bijectivity on ALL 5 linear gates + 256/256
       exhaustive restoration + AND_4 computation (zero g_r!).

  Zero Mathlib, zero sorry, pure Lean 4.35.0 core Init only.
-/

namespace Wall3.Theorem3

/-! ==========================================================================
    PART A: Universal All-m >= 3 Symmetric Telescoping Theorem
    ========================================================================== -/

abbrev DegVec (B : Nat) := Fin B → Nat
abbrev MonTuple (B : Nat) := DegVec B × Nat

def sumFin {B : Nat} (a : DegVec B) : Nat :=
  (List.finRange B).foldl (fun acc i => acc + a i) 0

def eqDegVec {B : Nat} (a b : DegVec B) : Bool :=
  (List.finRange B).all (fun i => a i == b i)

theorem eqDegVec_eq_true_iff {B : Nat} (a b : DegVec B) :
    eqDegVec a b = true ↔ a = b := by
  simp only [eqDegVec, List.all_eq_true, beq_iff_eq]
  constructor
  · intro h
    funext i
    exact h i (List.mem_finRange i)
  · intro h i _
    rw [h]

instance instDecidableEqDegVec (B : Nat) : DecidableEq (DegVec B) := fun a b =>
  if h : eqDegVec a b = true then
    isTrue ((eqDegVec_eq_true_iff a b).mp h)
  else
    isFalse (fun heq => h ((eqDegVec_eq_true_iff a b).mpr heq))

/-- Indicator vector of a single symmetric monomial u = (d, dx) over GF(2). -/
def mon {B : Nat} (u : MonTuple B) : MonTuple B → Bool :=
  fun t => decide (t = u)

/-- Update entry j of a degree vector to val. -/
def upd {B : Nat} (a : DegVec B) (j : Fin B) (val : Nat) : DegVec B :=
  fun i => if i = j then val else a i

/-- Zero-shift operator (no x-shift, pure r-monomial c). -/
def shiftZero {B : Nat} (c : DegVec B) : MonTuple B → Bool :=
  fun u => decide (u.1 = c ∧ u.2 = 0)

/-- Single-block shift at block j (multinomial coefficient is always 1 mod 2). -/
def shiftSingle {B : Nat} (j : Fin B) (c : DegVec B) : MonTuple B → Bool :=
  fun u => decide ((∀ i : Fin B, i ≠ j → u.1 i = c i) ∧ u.1 j + u.2 = c j)

/-- All-blocks shift with exact Kummer/Lucas pairwise-disjoint bitmask GF(2) parity. -/
def shiftAll {B : Nat} (c : DegVec B) : MonTuple B → Bool :=
  fun u =>
    decide (
      (∀ i : Fin B, u.1 i ≤ c i) ∧
      sumFin (fun i => c i - u.1 i) = u.2 ∧
      (∀ i1 i2 : Fin B, i1 ≠ i2 → ((c i1 - u.1 i1) &&& (c i2 - u.1 i2)) = 0)
    )

/-- Pointwise GF(2) addition of monomial indicator functions. -/
def gf2Add {B : Nat} (f g : MonTuple B → Bool) : MonTuple B → Bool :=
  fun u => xor (f u) (g u)

def gf2Zero {B : Nat} : MonTuple B → Bool := fun _ => false

/-- Span using ONLY zero-shift and single-block shifts {s_0, ..., s_{B-1}, s_zero}. -/
inductive InSingleZeroSpan (B : Nat) : (MonTuple B → Bool) → Prop
  | zero : InSingleZeroSpan B gf2Zero
  | add {f g} : InSingleZeroSpan B f → InSingleZeroSpan B g → InSingleZeroSpan B (gf2Add f g)
  | of_zero (c : DegVec B) : InSingleZeroSpan B (shiftZero c)
  | of_single (j : Fin B) (c : DegVec B) : InSingleZeroSpan B (shiftSingle j c)

/-- Full (m + 1)-shift span {s_0, ..., s_{B-1}, s_zero, s_all}. -/
inductive InTelescopingSpan (B : Nat) : (MonTuple B → Bool) → Prop
  | of_sz {f} : InSingleZeroSpan B f → InTelescopingSpan B f
  | add {f g} : InTelescopingSpan B f → InTelescopingSpan B g → InTelescopingSpan B (gf2Add f g)
  | of_all (c : DegVec B) : InTelescopingSpan B (shiftAll c)

theorem gf2Add_self {B : Nat} (f : MonTuple B → Bool) : gf2Add f f = gf2Zero := by
  funext u; simp [gf2Add, gf2Zero]

theorem gf2Add_zero_right {B : Nat} (f : MonTuple B → Bool) : gf2Add f gf2Zero = f := by
  funext u; simp [gf2Add, gf2Zero]

theorem gf2Add_zero_left {B : Nat} (f : MonTuple B → Bool) : gf2Add gf2Zero f = f := by
  funext u; simp [gf2Add, gf2Zero]

theorem gf2Add_assoc {B : Nat} (f g h : MonTuple B → Bool) :
    gf2Add (gf2Add f g) h = gf2Add f (gf2Add g h) := by
  funext u; simp [gf2Add]

theorem gf2Add_comm {B : Nat} (f g : MonTuple B → Bool) :
    gf2Add f g = gf2Add g f := by
  funext u; simp [gf2Add, Bool.xor_comm]

theorem inSingleZero_of_eq {B : Nat} {f g : MonTuple B → Bool}
    (hf : InSingleZeroSpan B f) (heq : f = g) : InSingleZeroSpan B g := heq ▸ hf

/-- Fold GF(2) sum over a finite list of functions. -/
def gf2SumList {B : Nat} : List (MonTuple B → Bool) → (MonTuple B → Bool)
  | [] => gf2Zero
  | f :: fs => gf2Add f (gf2SumList fs)

theorem inSingleZero_gf2SumList {B : Nat} (fs : List (MonTuple B → Bool))
    (hall : ∀ f ∈ fs, InSingleZeroSpan B f) :
    InSingleZeroSpan B (gf2SumList fs) := by
  induction fs with
  | nil => exact InSingleZeroSpan.zero
  | cons f rest ih =>
    exact InSingleZeroSpan.add (hall f List.mem_cons_self)
      (ih (fun g hg => hall g (List.mem_cons_of_mem f hg)))

/-! ### Sum Helpers on Fin B -/

theorem foldl_add_init {α : Type} (l : List α) (f : α → Nat) (init : Nat) :
    l.foldl (fun acc x => acc + f x) init = init + l.foldl (fun acc x => acc + f x) 0 := by
  induction l generalizing init with
  | nil => simp
  | cons a xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (init + f a), ih (f a)]
    omega

theorem foldl_add_congr {α : Type} (l : List α) (f g : α → Nat)
    (h : ∀ x ∈ l, f x = g x) :
    l.foldl (fun acc x => acc + f x) 0 = l.foldl (fun acc x => acc + g x) 0 := by
  induction l with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [foldl_add_init xs f (f a), foldl_add_init xs g (g a),
        h a List.mem_cons_self, ih (fun x hx => h x (List.mem_cons_of_mem a hx))]

theorem foldl_add_upd {α : Type} [DecidableEq α] (l : List α) (hnd : l.Nodup)
    (j : α) (hj : j ∈ l) (f : α → Nat) (val : Nat) :
    l.foldl (fun acc x => acc + (if x = j then val else f x)) 0 + f j =
    l.foldl (fun acc x => acc + f x) 0 + val := by
  induction l with
  | nil => cases hj
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    simp only [List.foldl_cons, Nat.zero_add]
    rw [foldl_add_init xs (fun x => if x = j then val else f x),
        foldl_add_init xs f]
    by_cases haj : a = j
    · subst haj
      simp only [↓reduceIte]
      have hsame : xs.foldl (fun acc x => acc + (if x = a then val else f x)) 0 =
                   xs.foldl (fun acc x => acc + f x) 0 := by
        apply foldl_add_congr
        intro x hx
        have hne : x ≠ a := fun heq => hcons.1 (heq ▸ hx)
        simp [hne]
      rw [hsame]
      omega
    · simp only [haj, ↓reduceIte]
      have hj' : j ∈ xs := by
        rcases List.mem_cons.mp hj with rfl | hm
        · exact absurd rfl haj
        · exact hm
      have hrec := ih hcons.2 hj'
      omega

theorem sumFin_upd {B : Nat} (a : DegVec B) (j : Fin B) (val : Nat) :
    sumFin (upd a j val) + a j = sumFin a + val := by
  simpa [sumFin, upd] using
    foldl_add_upd (List.finRange B) (List.nodup_finRange B) j (List.mem_finRange j) a val

theorem foldl_add_const {α : Type} (l : List α) (c : Nat) :
    l.foldl (fun acc _ => acc + c) 0 = l.length * c := by
  induction l with
  | nil => simp
  | cons a xs ih =>
    simp only [List.foldl_cons, Nat.zero_add, List.length_cons, Nat.add_mul, Nat.one_mul]
    rw [foldl_add_init xs (fun _ => c) c, ih]
    omega

theorem sumFin_const {B : Nat} (c : Nat) : sumFin (fun _ : Fin B => c) = B * c := by
  simpa [sumFin, List.length_finRange] using foldl_add_const (List.finRange B) c

theorem foldl_add_ge_of_ge {α : Type} (l : List α) (f g : α → Nat)
    (hle : ∀ x ∈ l, f x ≤ g x) :
    l.foldl (fun acc x => acc + f x) 0 ≤ l.foldl (fun acc x => acc + g x) 0 := by
  induction l with
  | nil => simp
  | cons a xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [foldl_add_init xs f (f a), foldl_add_init xs g (g a)]
    have h1 := hle a List.mem_cons_self
    have h2 := ih (fun x hx => hle x (List.mem_cons_of_mem a hx))
    omega

theorem foldl_add_gt_of_ge_exists_gt {α : Type} (l : List α) (f g : α → Nat)
    (hle : ∀ x ∈ l, f x ≤ g x) (j : α) (hj : j ∈ l) (hgt : f j < g j) :
    l.foldl (fun acc x => acc + f x) 0 < l.foldl (fun acc x => acc + g x) 0 := by
  induction l with
  | nil => cases hj
  | cons a xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [foldl_add_init xs f (f a), foldl_add_init xs g (g a)]
    rcases List.mem_cons.mp hj with rfl | hm
    · have h2 := foldl_add_ge_of_ge xs f g (fun x hx => hle x (List.mem_cons_of_mem j hx))
      omega
    · have h1 := hle a List.mem_cons_self
      have h2 := ih (fun x hx => hle x (List.mem_cons_of_mem a hx)) hm
      omega

theorem exists_zero_of_sum_lt {B : Nat} (d : DegVec B) (hlt : sumFin d < B) :
    ∃ j : Fin B, d j = 0 := by
  by_cases hall : ∀ j : Fin B, 1 ≤ d j
  · exfalso
    have hge : sumFin (fun _ : Fin B => 1) ≤ sumFin d :=
      foldl_add_ge_of_ge (List.finRange B) _ _ (fun j _ => hall j)
    rw [sumFin_const, Nat.mul_one] at hge
    omega
  · -- Find j in finite List.finRange B
    suffices h : ∀ l : List (Fin B), (¬ ∀ j ∈ l, 1 ≤ d j) → ∃ j ∈ l, d j = 0 by
      rcases h (List.finRange B) (fun h1 => hall (fun j => h1 j (List.mem_finRange j))) with
        ⟨j, _, hj⟩
      exact ⟨j, hj⟩
    intro l
    induction l with
    | nil => intro hn; exact absurd (fun _ hm => nomatch hm) hn
    | cons a xs ih =>
      intro hn
      by_cases ha : 1 ≤ d a
      · have hn' : ¬ ∀ j ∈ xs, 1 ≤ d j := by
          intro hxs; apply hn; intro j hj
          rcases List.mem_cons.mp hj with rfl | hm
          · exact ha
          · exact hxs j hm
        rcases ih hn' with ⟨j, hj, h0⟩
        exact ⟨j, List.mem_cons_of_mem a hj, h0⟩
      · exact ⟨a, List.mem_cons_self, by omega⟩

theorem exists_zero_of_sum_eq_ne_ones {B : Nat} (d : DegVec B)
    (hsum : sumFin d = B) (hne : d ≠ fun _ => 1) :
    ∃ j : Fin B, d j = 0 := by
  by_cases hall : ∀ j : Fin B, 1 ≤ d j
  · exfalso
    have hex : ∃ j : Fin B, d j ≠ 1 := by
      by_cases h1 : ∀ j : Fin B, d j = 1
      · exact absurd (funext h1) hne
      · suffices h : ∀ l : List (Fin B), (¬ ∀ j ∈ l, d j = 1) → ∃ j ∈ l, d j ≠ 1 by
          rcases h (List.finRange B) (fun h2 => h1 (fun j => h2 j (List.mem_finRange j))) with
            ⟨j, _, hj⟩
          exact ⟨j, hj⟩
        intro l
        induction l with
        | nil => intro hn; exact absurd (fun _ hm => nomatch hm) hn
        | cons a xs ih =>
          intro hn
          by_cases ha : d a = 1
          · have hn' : ¬ ∀ j ∈ xs, d j = 1 := by
              intro hxs; apply hn; intro j hj
              rcases List.mem_cons.mp hj with rfl | hm
              · exact ha
              · exact hxs j hm
            rcases ih hn' with ⟨j, hj, hneq⟩
            exact ⟨j, List.mem_cons_of_mem a hj, hneq⟩
          · exact ⟨a, List.mem_cons_self, ha⟩
    rcases hex with ⟨j, hjne⟩
    have hgt : 1 < d j := by have := hall j; omega
    have hsum_gt : sumFin (fun _ : Fin B => 1) < sumFin d :=
      foldl_add_gt_of_ge_exists_gt (List.finRange B) _ _ (fun i _ => hall i) j (List.mem_finRange j) hgt
    rw [sumFin_const, Nat.mul_one] at hsum_gt
    omega
  · suffices h : ∀ l : List (Fin B), (¬ ∀ j ∈ l, 1 ≤ d j) → ∃ j ∈ l, d j = 0 by
      rcases h (List.finRange B) (fun h1 => hall (fun j => h1 j (List.mem_finRange j))) with
        ⟨j, _, hj⟩
      exact ⟨j, hj⟩
    intro l
    induction l with
    | nil => intro hn; exact absurd (fun _ hm => nomatch hm) hn
    | cons a xs ih =>
      intro hn
      by_cases ha : 1 ≤ d a
      · have hn' : ¬ ∀ j ∈ xs, 1 ≤ d j := by
          intro hxs; apply hn; intro j hj
          rcases List.mem_cons.mp hj with rfl | hm
          · exact ha
          · exact hxs j hm
        rcases ih hn' with ⟨j, hj, h0⟩
        exact ⟨j, List.mem_cons_of_mem a hj, h0⟩
      · exact ⟨a, List.mem_cons_self, by omega⟩

/-! ### The One-Line Invariant alpha and Reduction Mod uStar -/

def uStar (B : Nat) : MonTuple B := (fun _ => 1, 1)
def targetMon (B : Nat) : MonTuple B := (fun _ => 0, B + 1)

/-- Exact closed-form uStar-coefficient invariant: true iff dx >= 1 and every d_i <= 1. -/
def alpha {B : Nat} (u : MonTuple B) : Bool :=
  decide (1 ≤ u.2 ∧ ∀ i : Fin B, u.1 i ≤ 1)

def redMon {B : Nat} (u : MonTuple B) : MonTuple B → Bool :=
  fun t => xor (mon u t) (alpha u && mon (uStar B) t)

/-- Finite support decomposition of any single-block shift shiftSingle j c. -/
def singleTerms {B : Nat} (j : Fin B) (c : DegVec B) (k_max : Nat) : List (MonTuple B) :=
  (List.range k_max).map (fun k => (upd c j (c j - k), k))

theorem gf2SumList_mon_eval {B : Nat} (us : List (MonTuple B)) (hnd : us.Nodup) (t : MonTuple B) :
    gf2SumList (us.map mon) t = decide (t ∈ us) := by
  induction us with
  | nil => simp [gf2SumList, gf2Zero]
  | cons u rest ih =>
    have hcons := List.nodup_cons.mp hnd
    simp only [List.map_cons, gf2SumList, gf2Add, mon, ih hcons.2, List.mem_cons]
    by_cases htu : t = u
    · subst htu
      simp [hcons.1]
    · simp [htu]

theorem shiftSingle_eq_gf2SumList {B : Nat} (j : Fin B) (c : DegVec B) :
    shiftSingle j c = gf2SumList ((singleTerms j c (c j + 1)).map mon) := by
  have hnd : (singleTerms j c (c j + 1)).Nodup := by
    rw [singleTerms]
    -- distinct second component k implies Nodup
    suffices h : ∀ l : List Nat, l.Nodup → (l.map (fun k => (upd c j (c j - k), k))).Nodup by
      exact h (List.range (c j + 1)) List.nodup_range
    intro l
    induction l with
    | nil => intro _; simp
    | cons a xs ih =>
      intro hnd
      have hcons := List.nodup_cons.mp hnd
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hcons.2⟩
      intro hmem
      rcases List.mem_map.mp hmem with ⟨k, hk, heq⟩
      have hka : k = a := congrArg Prod.snd heq
      subst hka
      exact hcons.1 hk
  funext u
  rw [gf2SumList_mon_eval _ hnd]
  simp only [shiftSingle, singleTerms, List.mem_map, List.mem_range]
  by_cases hL : (∀ i : Fin B, i ≠ j → u.1 i = c i) ∧ u.1 j + u.2 = c j
  · have hR : ∃ k < c j + 1, (upd c j (c j - k), k) = u := by
      refine ⟨u.2, by omega, ?_⟩
      apply Prod.ext
      · funext i
        simp only [upd]
        by_cases hij : i = j
        · subst hij; simp; omega
        · simp [hij, hL.1 i hij]
      · rfl
    rw [decide_eq_true hL, decide_eq_true hR]
  · have hR : ¬ ∃ k < c j + 1, (upd c j (c j - k), k) = u := by
      rintro ⟨k, hk, heq⟩
      apply hL
      have h1 : upd c j (c j - k) = u.1 := congrArg Prod.fst heq
      have h2 : k = u.2 := congrArg Prod.snd heq
      subst h2
      constructor
      · intro i hij
        have := congrFun h1 i
        simp [upd, hij] at this
        exact this.symm
      · have := congrFun h1 j
        simp [upd] at this
        omega
    rw [decide_eq_false hL, decide_eq_false hR]

theorem gf2SumList_map_add {B : Nat} {α : Type} (l : List α) (f g : α → (MonTuple B → Bool)) :
    gf2SumList (l.map (fun x => gf2Add (f x) (g x))) =
    gf2Add (gf2SumList (l.map f)) (gf2SumList (l.map g)) := by
  induction l with
  | nil => funext u; simp [gf2SumList, gf2Add, gf2Zero]
  | cons a xs ih =>
    simp only [List.map_cons, gf2SumList, ih]
    funext u
    simp only [gf2Add]
    cases f a u <;> cases g a u <;>
      cases gf2SumList (xs.map f) u <;> cases gf2SumList (xs.map g) u <;> rfl

theorem gf2SumList_const_scaled {B : Nat} {α : Type} (l : List α) (b : α → Bool)
    (v : MonTuple B → Bool) :
    gf2SumList (l.map (fun x => fun t => b x && v t)) =
    fun t => (l.foldl (fun acc x => xor acc (b x)) false) && v t := by
  induction l with
  | nil =>
    funext t; simp [gf2SumList, gf2Zero]
  | cons a xs ih =>
    simp only [List.map_cons, gf2SumList, ih, List.foldl_cons, Bool.false_xor]
    have hfold : ∀ (l' : List α) (init : Bool),
        l'.foldl (fun acc x => xor acc (b x)) init =
        xor init (l'.foldl (fun acc x => xor acc (b x)) false) := by
      intro l'
      induction l' with
      | nil => intro init; cases init <;> rfl
      | cons y ys ihy =>
        intro init
        simp only [List.foldl_cons]
        rw [ihy (xor init (b y)), ihy (xor false (b y))]
        cases init <;> cases b y <;> cases ys.foldl (fun acc x => xor acc (b x)) false <;> rfl
    rw [hfold xs (b a)]
    funext t
    simp only [gf2Add]
    cases b a <;> cases xs.foldl (fun acc x => xor acc (b x)) false <;> cases v t <;> rfl

/-- Core inductive lemma: EVERY degree-(B+1) monomial u with dx <= B reduces mod
    InSingleZeroSpan B to alpha u && mon (uStar B). -/
theorem mon_mod_uStar {B : Nat} :
    ∀ (dx : Nat) (d : DegVec B),
      sumFin d + dx = B + 1 → dx ≤ B →
      InSingleZeroSpan B (redMon (d, dx)) := by
  intro dx
  induction dx using Nat.strongRecOn with
  | ind dx ih =>
    intro d hsum hle
    by_cases hdx0 : dx = 0
    · subst hdx0
      have hred : redMon (d, 0) = shiftZero d := by
        funext t
        simp only [redMon, alpha, mon, shiftZero]
        have hfalse : ¬ (1 ≤ 0 ∧ ∀ i : Fin B, d i ≤ 1) := by omega
        simp [hfalse, Prod.ext_iff]
      rw [hred]
      exact InSingleZeroSpan.of_zero d
    · by_cases hstar : (d, dx) = uStar B
      · have hred : redMon (d, dx) = gf2Zero := by
          rw [hstar]
          funext t
          simp [redMon, uStar, alpha, gf2Zero]
        rw [hred]
        exact InSingleZeroSpan.zero
      · -- There exists j : Fin B with d j = 0!
        have hex0 : ∃ j : Fin B, d j = 0 := by
          by_cases hdx1 : dx = 1
          · subst hdx1
            have hne : d ≠ fun _ => 1 := fun heq => hstar (Prod.ext heq rfl)
            exact exists_zero_of_sum_eq_ne_ones d (by omega) hne
          · exact exists_zero_of_sum_lt d (by omega)
        rcases hex0 with ⟨j, hdj0⟩
        let c_lift : DegVec B := upd d j dx
        have hcj : c_lift j = dx := by simp [c_lift, upd]
        -- Decompose shiftSingle j c_lift into k = 0..dx-1 (lower terms) plus k = dx (which is (d, dx)!)
        have hlast : (upd c_lift j (c_lift j - dx), dx) = (d, dx) := by
          apply Prod.ext
          · funext i
            simp only [upd, c_lift, hcj, Nat.sub_self]
            by_cases hij : i = j
            · subst hij; simp [hdj0]
            · simp [hij]
          · rfl
        have hsplit : singleTerms j c_lift (c_lift j + 1) =
                      singleTerms j c_lift dx ++ [(d, dx)] := by
          rw [hcj]
          simp only [singleTerms, List.range_succ, List.map_append, List.map_singleton]
          congr 1
          exact congrArg (fun x => [x]) hlast
        have hshift_eq : shiftSingle j c_lift =
            gf2Add (gf2SumList ((singleTerms j c_lift dx).map mon)) (mon (d, dx)) := by
          rw [shiftSingle_eq_gf2SumList j c_lift, hsplit, List.map_append, List.map_singleton]
          suffices happ : ∀ (l : List (MonTuple B → Bool)) (v : MonTuple B → Bool),
              gf2SumList (l ++ [v]) = gf2Add (gf2SumList l) v by
            exact happ _ _
          intro l v
          induction l with
          | nil => simp [gf2SumList, gf2Add_zero_left, gf2Add_zero_right]
          | cons a xs ihx =>
            simp only [List.cons_append, gf2SumList, ihx, gf2Add_assoc]
        -- Each lower term u_k (k < dx) satisfies IH!
        let lower := singleTerms j c_lift dx
        have hlower_in : InSingleZeroSpan B (gf2SumList (lower.map redMon)) := by
          apply inSingleZero_gf2SumList
          intro f hf
          rcases List.mem_map.mp hf with ⟨u_k, hu_k, rfl⟩
          rcases List.mem_map.mp hu_k with ⟨k, hk, rfl⟩
          have hklt : k < dx := List.mem_range.mp hk
          have hsum_k : sumFin (upd c_lift j (c_lift j - k)) + k = B + 1 := by
            have h1 := sumFin_upd d j dx
            rw [hdj0, Nat.add_zero] at h1
            have h1' : sumFin c_lift = sumFin d + dx := h1
            have h2 := sumFin_upd c_lift j (c_lift j - k)
            have h2' : sumFin (upd c_lift j (c_lift j - k)) + dx = sumFin c_lift + (dx - k) := by
              rw [h1'] at h2
              rw [← h1'] at h2
              have hsub : c_lift j - k = dx - k := by rw [hcj]
              have hval : c_lift j = dx := hcj
              omega
            omega
          exact ih k hklt (upd c_lift j (c_lift j - k)) hsum_k (by omega)
        -- Sum of alpha on lower terms k = 0..dx-1 equals alpha (d, dx)!
        have halpha_sum :
            lower.foldl (fun acc u => xor acc (alpha u)) false = alpha (d, dx) := by
          -- Only k = dx - 1 (when dx >= 2) can have alpha = true; all k = 0 or k <= dx - 2 have alpha = false!
          have hterm_alpha : ∀ k < dx,
              alpha (upd c_lift j (c_lift j - k), k) =
              if k + 1 = dx then alpha (d, dx) else false := by
            intro k hk
            by_cases hlastk : k + 1 = dx
            · simp only [hlastk, ↓reduceIte, alpha]
              by_cases hdx1 : dx = 1
              · -- Here k = 0 so LHS is false; and d has d j = 0, sum d = B -> some d i >= 2 -> RHS is false!
                have hk0 : k = 0 := by omega
                have hLfalse : ¬ (1 ≤ k ∧ ∀ i : Fin B, upd c_lift j (c_lift j - k) i ≤ 1) := by omega
                have hRfalse : ¬ (1 ≤ dx ∧ ∀ i : Fin B, d i ≤ 1) := by
                  rintro ⟨_, hall1⟩
                  have hsum_le : sumFin d < B := by
                    have hle_const : sumFin d < sumFin (fun _ : Fin B => 1) :=
                      foldl_add_gt_of_ge_exists_gt (List.finRange B) d (fun _ => 1)
                        (fun i _ => hall1 i) j (List.mem_finRange j) (by omega)
                    rw [sumFin_const, Nat.mul_one] at hle_const
                    exact hle_const
                  omega
                simp [hLfalse, hRfalse]
              · -- dx >= 2, k = dx - 1 >= 1, and upd c_lift j 1 has j-entry = 1 <= 1!
                have hkge1 : 1 ≤ k := by omega
                have hdxge1 : 1 ≤ dx := by omega
                have hiff : (∀ i : Fin B, upd c_lift j (c_lift j - k) i ≤ 1) ↔
                            (∀ i : Fin B, d i ≤ 1) := by
                  constructor
                  · intro h i
                    by_cases hij : i = j
                    · subst hij; omega
                    · have := h i; simpa [upd, c_lift, hij] using this
                  · intro h i
                    by_cases hij : i = j
                    · subst hij; simp [upd, hcj]; omega
                    · simpa [upd, c_lift, hij] using h i
                by_cases hall1 : ∀ i : Fin B, d i ≤ 1
                · have h1 := hiff.mpr hall1
                  simp [hkge1, hdxge1, hall1, h1]
                · have h1 : ¬ ∀ i : Fin B, upd c_lift j (c_lift j - k) i ≤ 1 :=
                    fun h => hall1 (hiff.mp h)
                  simp [hkge1, hdxge1, hall1, h1]
            · simp only [hlastk, ↓reduceIte, alpha]
              have hfalse : ¬ (1 ≤ k ∧ ∀ i : Fin B, upd c_lift j (c_lift j - k) i ≤ 1) := by
                rintro ⟨_, hall1⟩
                have := hall1 j
                simp only [upd, ↓reduceIte, hcj] at this
                omega
              simp [hfalse]
          -- Fold over List.range dx where only k = dx - 1 can be nonzero!
          have hrange_split : List.range dx = List.range (dx - 1) ++ [dx - 1] := by
            rw [← List.range_succ]
            exact congrArg List.range (by omega)
          simp only [lower, singleTerms]
          rw [hrange_split, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil]
          have hprefix_zero :
              ((List.range (dx - 1)).map (fun k => (upd c_lift j (c_lift j - k), k))).foldl
                (fun acc u => xor acc (alpha u)) false = false := by
            suffices h : ∀ l : List Nat, (∀ k ∈ l, k < dx - 1) →
                (l.map (fun k => (upd c_lift j (c_lift j - k), k))).foldl
                  (fun acc u => xor acc (alpha u)) false = false by
              exact h (List.range (dx - 1)) (fun k hk => List.mem_range.mp hk)
            intro l
            induction l with
            | nil => intro _; rfl
            | cons a xs ihx =>
              intro hlt_l
              have ha_lt : a < dx - 1 := hlt_l a List.mem_cons_self
              have hzero : alpha (upd c_lift j (c_lift j - a), a) = false := by
                rw [hterm_alpha a (by omega)]
                have : ¬ (a + 1 = dx) := by omega
                simp [this]
              simp only [List.map_cons, List.foldl_cons, hzero, Bool.xor_false]
              exact ihx (fun k hk => hlt_l k (List.mem_cons_of_mem a hk))
          rw [hprefix_zero, Bool.false_xor, hterm_alpha (dx - 1) (by omega)]
          have : dx - 1 + 1 = dx := by omega
          simp [this]
        -- Combine: gf2Add (shiftSingle j c_lift) (gf2SumList (lower.map redMon)) = redMon (d, dx)!
        have hcomb : gf2Add (shiftSingle j c_lift) (gf2SumList (lower.map redMon)) = redMon (d, dx) := by
          have hexp : gf2SumList (lower.map redMon) =
              gf2Add (gf2SumList (lower.map mon))
                     (fun t => alpha (d, dx) && mon (uStar B) t) := by
            have h1 : lower.map redMon =
                lower.map (fun u => gf2Add (mon u) (fun t => alpha u && mon (uStar B) t)) := rfl
            rw [h1, gf2SumList_map_add, gf2SumList_const_scaled, halpha_sum]
          rw [hshift_eq, hexp]
          funext t
          simp only [gf2Add, redMon]
          cases gf2SumList (lower.map mon) t <;> cases mon (d, dx) t <;>
            cases (alpha (d, dx) && mon (uStar B) t) <;> rfl
        rw [← hcomb]
        exact InSingleZeroSpan.add (InSingleZeroSpan.of_single j c_lift) hlower_in

/-! ### Reducing a Finite Support List Against shiftAll -/

/-- If a function f is the exact GF(2) sum of distinct monomials us, every u in us has
    sumFin u.1 + u.2 = B + 1 and u.2 <= B, and the parity of alpha over us is `true`,
    then mon (uStar B) lies in InTelescopingSpan B (given f in InTelescopingSpan B)! -/
theorem uStar_in_span_of_odd_alpha {B : Nat}
    (f : MonTuple B → Bool) (hf : InTelescopingSpan B f)
    (us : List (MonTuple B)) (_hnd : us.Nodup)
    (hfeq : f = gf2SumList (us.map mon))
    (hdeg : ∀ u ∈ us, sumFin u.1 + u.2 = B + 1 ∧ u.2 ≤ B)
    (hodd : us.foldl (fun acc u => xor acc (alpha u)) false = true) :
    InTelescopingSpan B (mon (uStar B)) := by
  have hred_in : InSingleZeroSpan B (gf2SumList (us.map redMon)) := by
    apply inSingleZero_gf2SumList
    intro g hg
    rcases List.mem_map.mp hg with ⟨u, hu, rfl⟩
    have hd := hdeg u hu
    exact mon_mod_uStar u.2 u.1 hd.1 hd.2
  have hexp : gf2SumList (us.map redMon) = gf2Add f (mon (uStar B)) := by
    have h1 : us.map redMon =
        us.map (fun u => gf2Add (mon u) (fun t => alpha u && mon (uStar B) t)) := rfl
    rw [h1, gf2SumList_map_add, gf2SumList_const_scaled, hodd, ← hfeq]
    funext t; simp [gf2Add]
  have heq : gf2Add f (gf2SumList (us.map redMon)) = mon (uStar B) := by
    rw [hexp, ← gf2Add_assoc, gf2Add_self, gf2Add_zero_left]
  rw [← heq]
  exact InTelescopingSpan.add hf (InTelescopingSpan.of_sz hred_in)

/-- Once mon (uStar B) is in InTelescopingSpan B, lifting c_top = (B + 1, 0, ..., 0) via
    shiftSingle 0 immediately puts mon (targetMon B) into InTelescopingSpan B! -/
theorem targetMon_of_uStar {B : Nat} (hB : 2 ≤ B)
    (hstar : InTelescopingSpan B (mon (uStar B))) :
    InTelescopingSpan B (mon (targetMon B)) := by
  let j0 : Fin B := ⟨0, by omega⟩
  let c_top : DegVec B := fun i => if i = j0 then B + 1 else 0
  have hcj0 : c_top j0 = B + 1 := by simp [c_top]
  have hlast : (upd c_top j0 (c_top j0 - (B + 1)), B + 1) = targetMon B := by
    apply Prod.ext
    · funext i
      simp only [upd, c_top, hcj0, Nat.sub_self, targetMon]
      by_cases hij : i = j0
      · subst hij; simp
      · simp [hij]
    · rfl
  have hsplit : singleTerms j0 c_top (c_top j0 + 1) =
                singleTerms j0 c_top (B + 1) ++ [targetMon B] := by
    simp only [singleTerms, hcj0, List.range_succ, List.map_append, List.map_singleton]
    congr 1
    exact congrArg (fun x => [x]) hlast
  let lower := singleTerms j0 c_top (B + 1)
  have hshift_eq : shiftSingle j0 c_top =
      gf2Add (gf2SumList (lower.map mon)) (mon (targetMon B)) := by
    rw [shiftSingle_eq_gf2SumList j0 c_top, hsplit, List.map_append, List.map_singleton]
    suffices happ : ∀ (l : List (MonTuple B → Bool)) (v : MonTuple B → Bool),
        gf2SumList (l ++ [v]) = gf2Add (gf2SumList l) v by
      exact happ _ _
    intro l v
    induction l with
    | nil => simp [gf2SumList, gf2Add_zero_left, gf2Add_zero_right]
    | cons a xs ihx => simp only [List.cons_append, gf2SumList, ihx, gf2Add_assoc]
  have hsum_top : sumFin c_top = B + 1 := by
    have h1 := sumFin_upd (fun _ : Fin B => 0) j0 (B + 1)
    rw [sumFin_const, Nat.mul_zero, Nat.add_zero, Nat.zero_add] at h1
    have hct : upd (fun _ : Fin B => 0) j0 (B + 1) = c_top := rfl
    rw [hct] at h1
    exact h1
  have hlower_in : InSingleZeroSpan B (gf2SumList (lower.map redMon)) := by
    apply inSingleZero_gf2SumList
    intro f hf
    rcases List.mem_map.mp hf with ⟨u_k, hu_k, rfl⟩
    rcases List.mem_map.mp hu_k with ⟨k, hk, rfl⟩
    have hklt : k < B + 1 := List.mem_range.mp hk
    have hsum_k : sumFin (upd c_top j0 (c_top j0 - k)) + k = B + 1 := by
      have h2 := sumFin_upd c_top j0 (c_top j0 - k)
      rw [hsum_top] at h2
      have h3 : sumFin (upd c_top j0 (c_top j0 - k)) + (B + 1) = (B + 1) + (B + 1 - k) := by
        simpa [hcj0] using h2
      omega
    exact mon_mod_uStar k (upd c_top j0 (c_top j0 - k)) hsum_k (by omega)
  -- Check alpha on k = 0..B: ONLY k = B has B + 1 - k = 1 <= 1!
  have halpha_top : lower.foldl (fun acc u => xor acc (alpha u)) false = true := by
    have hterm : ∀ k < B + 1,
        alpha (upd c_top j0 (c_top j0 - k), k) = decide (k = B) := by
      intro k hk
      by_cases hkB : k = B
      · rw [hkB]
        simp only [alpha, decide_true]
        have h1 : 1 ≤ B := by omega
        have hall1 : ∀ i : Fin B, upd c_top j0 (c_top j0 - B) i ≤ 1 := by
          intro i; simp only [upd, c_top, hcj0]
          by_cases hij : i = j0
          · rw [hij]; simp
          · simp [hij]
        exact decide_eq_true ⟨h1, hall1⟩
      · simp only [alpha, decide_eq_false hkB]
        have hfalse : ¬ (1 ≤ k ∧ ∀ i : Fin B, upd c_top j0 (c_top j0 - k) i ≤ 1) := by
          rintro ⟨_, hall1⟩
          have := hall1 j0
          simp only [upd, ↓reduceIte, hcj0] at this
          omega
        exact decide_eq_false hfalse
    simp only [lower, singleTerms, List.range_succ, List.map_append, List.map_singleton,
               List.foldl_append, List.foldl_cons, List.foldl_nil]
    have hpref : ((List.range B).map (fun k => (upd c_top j0 (c_top j0 - k), k))).foldl
        (fun acc u => xor acc (alpha u)) false = false := by
      suffices h : ∀ l : List Nat, (∀ k ∈ l, k < B) →
          (l.map (fun k => (upd c_top j0 (c_top j0 - k), k))).foldl
            (fun acc u => xor acc (alpha u)) false = false by
        exact h (List.range B) (fun k hk => List.mem_range.mp hk)
      intro l
      induction l with
      | nil => intro _; rfl
      | cons a xs ihx =>
        intro hl
        have ha : a < B := hl a List.mem_cons_self
        have hz : alpha (upd c_top j0 (c_top j0 - a), a) = false := by
          rw [hterm a (by omega)]
          exact decide_eq_false (by omega)
        simp only [List.map_cons, List.foldl_cons, hz, Bool.xor_false]
        exact ihx (fun k hk => hl k (List.mem_cons_of_mem a hk))
    rw [hpref, Bool.false_xor, hterm B (by omega)]
    exact decide_eq_true rfl
  have hexp : gf2SumList (lower.map redMon) =
      gf2Add (gf2SumList (lower.map mon)) (mon (uStar B)) := by
    have h1 : lower.map redMon =
        lower.map (fun u => gf2Add (mon u) (fun t => alpha u && mon (uStar B) t)) := rfl
    rw [h1, gf2SumList_map_add, gf2SumList_const_scaled, halpha_top]
    funext t; simp [gf2Add]
  have htarget_eq :
      gf2Add (gf2Add (shiftSingle j0 c_top) (gf2SumList (lower.map redMon))) (mon (uStar B)) =
      mon (targetMon B) := by
    rw [hshift_eq, hexp]
    funext t
    simp only [gf2Add]
    cases gf2SumList (lower.map mon) t <;> cases mon (targetMon B) t <;> cases mon (uStar B) t <;> rfl
  rw [← htarget_eq]
  exact InTelescopingSpan.add
    (InTelescopingSpan.add
      (InTelescopingSpan.of_sz (InSingleZeroSpan.of_single j0 c_top))
      (InTelescopingSpan.of_sz hlower_in))
    hstar

/-! ### Exact Parity Proof of uStar for Odd m >= 5 and Even m >= 4, plus Direct m = 3 -/

theorem foldl_xor_const_true {α : Type} (l : List α) (f : α → Bool) (h : ∀ x ∈ l, f x = true) :
    l.foldl (fun acc x => xor acc (f x)) false = decide (l.length % 2 = 1) := by
  induction l with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.foldl_cons, h a List.mem_cons_self, Bool.false_xor, List.length_cons]
    have hfold : ∀ (l' : List α) (init : Bool),
        l'.foldl (fun acc x => xor acc (f x)) init =
        xor init (l'.foldl (fun acc x => xor acc (f x)) false) := by
      intro l'
      induction l' with
      | nil => intro init; cases init <;> rfl
      | cons y ys ihy =>
        intro init
        simp only [List.foldl_cons]
        rw [ihy (xor init (f y)), ihy (xor false (f y))]
        cases init <;> cases f y <;> cases ys.foldl (fun acc x => xor acc (f x)) false <;> rfl
    rw [hfold xs true, ih (fun x hx => h x (List.mem_cons_of_mem a hx))]
    cases hmod : xs.length % 2 with
    | zero =>
      have : (xs.length + 1) % 2 = 1 := by omega
      simp [this]
    | succ r =>
      have hr : r = 0 := by omega
      subst hr
      have : (xs.length + 1) % 2 = 0 := by omega
      simp [this]

theorem foldl_xor_const_false {α : Type} (l : List α) (f : α → Bool) (h : ∀ x ∈ l, f x = false) :
    l.foldl (fun acc x => xor acc (f x)) false = false := by
  induction l with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.foldl_cons, h a List.mem_cons_self, Bool.false_xor]
    exact ih (fun x hx => h x (List.mem_cons_of_mem a hx))

theorem foldl_xor_append {α : Type} (l1 l2 : List α) (f : α → Bool) :
    (l1 ++ l2).foldl (fun acc x => xor acc (f x)) false =
    xor (l1.foldl (fun acc x => xor acc (f x)) false) (l2.foldl (fun acc x => xor acc (f x)) false) := by
  rw [List.foldl_append]
  suffices h : ∀ (l : List α) (init : Bool),
      l.foldl (fun acc x => xor acc (f x)) init =
      xor init (l.foldl (fun acc x => xor acc (f x)) false) by
    exact h l2 _
  intro l
  induction l with
  | nil => intro init; cases init <;> rfl
  | cons y ys ih =>
    intro init
    simp only [List.foldl_cons]
    rw [ih (xor init (f y)), ih (xor false (f y))]
    cases init <;> cases f y <;> cases ys.foldl (fun acc x => xor acc (f x)) false <;> rfl

/-- Helper: Nodup of append of disjoint Nodup lists. -/
theorem nodup_app {α : Type} {l1 l2 : List α} (h1 : l1.Nodup) (h2 : l2.Nodup)
    (hdisj : ∀ x ∈ l1, x ∉ l2) : (l1 ++ l2).Nodup := by
  induction l1 with
  | nil => simpa using h2
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp h1
    rw [List.cons_append, List.nodup_cons]
    refine ⟨?_, ih hcons.2 (fun x hx => hdisj x (List.mem_cons_of_mem a hx))⟩
    intro hm
    rcases List.mem_append.mp hm with h | h
    · exact hcons.1 h
    · exact hdisj a List.mem_cons_self h

/-- Case m = 3 (B = 2): direct witness from shiftAll (2, 1)! -/
theorem theorem3_case_m3 : InTelescopingSpan 2 (mon (targetMon 2)) := by
  let c_all : DegVec 2 := fun i => if i = 0 then 2 else 1
  let d00 : DegVec 2 := fun _ => 0
  let d21 : DegVec 2 := c_all
  let d11 : DegVec 2 := fun _ => 1
  let d20 : DegVec 2 := fun i => if i = 0 then 2 else 0
  let d01 : DegVec 2 := fun i => if i = 0 then 0 else 1
  let d10 : DegVec 2 := fun i => if i = 0 then 1 else 0
  let lower : List (MonTuple 2) := [(d21, 0), (d11, 1), (d20, 1), (d01, 2)]
  let full : List (MonTuple 2) := lower ++ [(d00, 3)]
  have htarget : (d00, 3) = targetMon 2 := rfl
  have hnd_full : full.Nodup := by decide
  have hshift_eq : shiftAll c_all = gf2SumList (full.map mon) := by
    funext ⟨d, dx⟩
    rw [gf2SumList_mon_eval _ hnd_full]
    by_cases hbound : d 0 ≤ 2 ∧ d 1 ≤ 1
    · rcases hbound with ⟨h0, h1⟩
      have h0c : d 0 = 0 ∨ d 0 = 1 ∨ d 0 = 2 := by omega
      have h1c : d 1 = 0 ∨ d 1 = 1 := by omega
      have hfin2 : ∀ (i : Fin 2), i = 0 ∨ i = 1 := by
        intro ⟨v, hv⟩
        have : v = 0 ∨ v = 1 := by omega
        rcases this with rfl | rfl
        · left; rfl
        · right; rfl
      have hd_form : d = d00 ∨ d = d01 ∨ d = d10 ∨ d = d11 ∨ d = d20 ∨ d = d21 := by
        rcases h0c with h0e | h0e | h0e <;> rcases h1c with h1e | h1e
        · left; funext i; rcases hfin2 i with rfl | rfl; simp [d00, h0e]; simp [d00, h1e]
        · right; left; funext i; rcases hfin2 i with rfl | rfl; simp [d01, h0e]; simp [d01, h1e]
        · right; right; left; funext i; rcases hfin2 i with rfl | rfl; simp [d10, h0e]; simp [d10, h1e]
        · right; right; right; left; funext i; rcases hfin2 i with rfl | rfl; simp [d11, h0e]; simp [d11, h1e]
        · right; right; right; right; left; funext i; rcases hfin2 i with rfl | rfl; simp [d20, h0e]; simp [d20, h1e]
        · right; right; right; right; right; funext i; rcases hfin2 i with rfl | rfl; simp [d21, c_all, h0e]; simp [d21, c_all, h1e]
      by_cases hdx : dx ≤ 3
      · have hdxc : dx = 0 ∨ dx = 1 ∨ dx = 2 ∨ dx = 3 := by omega
        rcases hd_form with rfl | rfl | rfl | rfl | rfl | rfl <;>
          rcases hdxc with rfl | rfl | rfl | rfl <;> decide
      · have hL : shiftAll c_all (d, dx) = false := by
          simp only [shiftAll, decide_eq_false_iff_not]
          intro ⟨_, hsum, _⟩
          have hsum_le : sumFin (fun i => c_all i - d i) ≤ 3 := by
            rcases hd_form with rfl | rfl | rfl | rfl | rfl | rfl <;> decide
          omega
        have hR : decide ((d, dx) ∈ full) = false := by
          simp only [decide_eq_false_iff_not, full, lower, List.mem_append, List.mem_cons,
                     List.not_mem_nil, or_false]
          intro hm
          rcases hm with (h | h | h | h) | h <;>
            (have := congrArg Prod.snd h; omega)
        rw [hL, hR]
    · have hL : shiftAll c_all (d, dx) = false := by
        simp only [shiftAll, decide_eq_false_iff_not]
        intro ⟨hle, _, _⟩
        apply hbound
        exact ⟨hle 0, hle 1⟩
      have hR : decide ((d, dx) ∈ full) = false := by
        simp only [decide_eq_false_iff_not, full, lower, List.mem_append, List.mem_cons,
                   List.not_mem_nil, or_false]
        intro hm
        apply hbound
        rcases hm with (h | h | h | h) | h <;>
          (have hd' := congrArg Prod.fst h; subst hd'; decide)
      rw [hL, hR]
  have hlower_in : InSingleZeroSpan 2 (gf2SumList (lower.map redMon)) := by
    apply inSingleZero_gf2SumList
    intro g hg
    rcases List.mem_map.mp hg with ⟨u, hu, rfl⟩
    simp only [lower, List.mem_cons, List.not_mem_nil, or_false] at hu
    rcases hu with rfl | rfl | rfl | rfl
    · exact mon_mod_uStar 0 d21 (by decide) (by omega)
    · exact mon_mod_uStar 1 d11 (by decide) (by omega)
    · exact mon_mod_uStar 1 d20 (by decide) (by omega)
    · exact mon_mod_uStar 2 d01 (by decide) (by omega)
  have halpha_even : lower.foldl (fun acc u => xor acc (alpha u)) false = false := by decide
  have hexp : gf2SumList (lower.map redMon) = gf2SumList (lower.map mon) := by
    have h1 : lower.map redMon =
        lower.map (fun u => gf2Add (mon u) (fun t => alpha u && mon (uStar 2) t)) := rfl
    rw [h1, gf2SumList_map_add, gf2SumList_const_scaled, halpha_even]
    funext t; simp [gf2Add]
  have hfull_split : gf2SumList (full.map mon) = gf2Add (gf2SumList (lower.map mon)) (mon (targetMon 2)) := by
    simp only [full, List.map_append, List.map_singleton, htarget]
    suffices happ : ∀ (l : List (MonTuple 2 → Bool)) (v : MonTuple 2 → Bool),
        gf2SumList (l ++ [v]) = gf2Add (gf2SumList l) v by
      exact happ _ _
    intro l v
    induction l with
    | nil => simp [gf2SumList, gf2Add_zero_left, gf2Add_zero_right]
    | cons a xs ihx => simp only [List.cons_append, gf2SumList, ihx, gf2Add_assoc]
  have hfinal : gf2Add (shiftAll c_all) (gf2SumList (lower.map redMon)) = mon (targetMon 2) := by
    rw [hshift_eq, hfull_split, hexp]
    funext t; simp only [gf2Add]
    cases gf2SumList (lower.map mon) t <;> cases mon (targetMon 2) t <;> rfl
  rw [← hfinal]
  exact InTelescopingSpan.add (InTelescopingSpan.of_all c_all) (InTelescopingSpan.of_sz hlower_in)

/-- Helper: bitwise AND of 1 and 1 is 1 != 0; helper for pairwise disjointness of {0,1} masks. -/
theorem land_1_1 : (1 &&& 1 : Nat) = 1 := by decide
theorem land_3_1 : (3 &&& 1 : Nat) = 1 := by decide
theorem land_2_1 : (2 &&& 1 : Nat) = 0 := by decide

/-- Helper: if e : Fin B -> Nat has pairwise disjoint bitmasks,
    then at most ONE index has e b = 1! -/
theorem at_most_one_bit_set {B : Nat} (e : Fin B → Nat)
    (hdisj : ∀ i1 i2 : Fin B, i1 ≠ i2 → (e i1 &&& e i2) = 0)
    (i1 i2 : Fin B) (h1 : e i1 = 1) (h2 : e i2 = 1) : i1 = i2 := by
  by_cases heq : i1 = i2
  · exact heq
  · exfalso
    have h0 := hdisj i1 i2 heq
    rw [h1, h2, land_1_1] at h0
    omega

/-- Helper: sumFin of indicator (if i = b then v else 0) is v. -/
theorem sumFin_single {B : Nat} (b : Fin B) (v : Nat) :
    sumFin (fun i : Fin B => if i = b then v else 0) = v := by
  have h := sumFin_upd (fun _ : Fin B => 0) b v
  rw [sumFin_const, Nat.mul_zero, Nat.add_zero, Nat.zero_add] at h
  exact h

/-- Helper: sumFin of two distinct indicators (i = a -> va, i = b -> vb, else 0) is va + vb. -/
theorem sumFin_double {B : Nat} (a b : Fin B) (hne : a ≠ b) (va vb : Nat) :
    sumFin (fun i : Fin B => if i = a then va else if i = b then vb else 0) = va + vb := by
  let f1 : DegVec B := fun i => if i = b then vb else 0
  have h1 : sumFin f1 = vb := sumFin_single b vb
  have h2 := sumFin_upd f1 a va
  have hf1a : f1 a = 0 := by simp [f1, hne]
  rw [hf1a, Nat.add_zero, h1] at h2
  have heq : upd f1 a va = (fun i => if i = a then va else if i = b then vb else 0) := rfl
  rw [heq] at h2
  omega

/-- Helper: filter length when removing one element from a Nodup list. -/
theorem filter_ne_length {α : Type} [DecidableEq α] (l : List α) (hnd : l.Nodup) (x0 : α) :
    (l.filter (fun b => decide (b ≠ x0))).length + (if x0 ∈ l then 1 else 0) = l.length := by
  induction l with
  | nil => simp
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    simp only [List.filter_cons, List.length_cons, List.mem_cons]
    by_cases ha : a = x0
    · rw [ha]
      have hf : decide (x0 ≠ x0) = false := decide_eq_false (fun h => h rfl)
      have hnot : x0 ∉ xs := ha ▸ hcons.1
      have hrec := ih hcons.2
      simp only [hf, Bool.false_eq_true, ↓reduceIte, true_or]
      simp only [hnot, ↓reduceIte, Nat.add_zero] at hrec
      omega
    · have ht : decide (a ≠ x0) = true := decide_eq_true ha
      have hns : x0 ≠ a := Ne.symm ha
      have hrec := ih hcons.2
      simp only [ht, ↓reduceIte, List.length_cons, hns, false_or]
      omega

/-- Helper: filter length when removing two distinct elements from a Nodup list. -/
theorem filter_ne2_length {α : Type} [DecidableEq α] (l : List α) (hnd : l.Nodup)
    (x0 x1 : α) (hne : x0 ≠ x1) :
    (l.filter (fun b => decide (b ≠ x0 ∧ b ≠ x1))).length +
    (if x0 ∈ l then 1 else 0) + (if x1 ∈ l then 1 else 0) = l.length := by
  induction l with
  | nil => simp
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    simp only [List.filter_cons, List.length_cons, List.mem_cons]
    by_cases ha0 : a = x0
    · rw [ha0]
      have hf : decide (x0 ≠ x0 ∧ x0 ≠ x1) = false := decide_eq_false (fun h => h.1 rfl)
      have hnot : x0 ∉ xs := ha0 ▸ hcons.1
      have hrec := ih hcons.2
      simp only [hf, Bool.false_eq_true, ↓reduceIte, true_or, hne.symm, false_or]
      simp only [hnot, ↓reduceIte, Nat.add_zero] at hrec
      omega
    · by_cases ha1 : a = x1
      · rw [ha1]
        have hf : decide (x1 ≠ x0 ∧ x1 ≠ x1) = false := decide_eq_false (fun h => h.2 rfl)
        have hnot : x1 ∉ xs := ha1 ▸ hcons.1
        have hrec := ih hcons.2
        simp only [hf, Bool.false_eq_true, ↓reduceIte, true_or, hne, false_or]
        simp only [hnot, ↓reduceIte, Nat.add_zero] at hrec
        omega
      · have ht : decide (a ≠ x0 ∧ a ≠ x1) = true := decide_eq_true ⟨ha0, ha1⟩
        have hrec := ih hcons.2
        simp only [ht, ↓reduceIte, List.length_cons, Ne.symm ha0, Ne.symm ha1, false_or]
        omega

/-- Helper: filter preserves Nodup. -/
theorem nodup_filter_list {α : Type} (p : α → Bool) {l : List α} (hnd : l.Nodup) :
    (l.filter p).Nodup := by
  induction l with
  | nil => simp
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    simp only [List.filter_cons]
    cases hp : p a
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact ih hcons.2
    · simp only [↓reduceIte, List.nodup_cons]
      exact ⟨fun hm => hcons.1 (List.mem_filter.mp hm).1, ih hcons.2⟩

/-- Odd m >= 5 (B >= 4 even): shiftAll (2, 1, ..., 1) has m (ODD) alpha=true terms -> uStar in span! -/
theorem theorem3_uStar_odd {B : Nat} (hB : 4 ≤ B) (hBeven : B % 2 = 0) :
    InTelescopingSpan B (mon (uStar B)) := by
  let j0 : Fin B := ⟨0, by omega⟩
  let c_all : DegVec B := fun i => if i = j0 then 2 else 1
  have hsum_c : sumFin c_all = B + 1 := by
    have h := sumFin_upd (fun _ : Fin B => 1) j0 2
    rw [sumFin_const, Nat.mul_one] at h
    have heq : upd (fun _ : Fin B => 1) j0 2 = c_all := rfl
    rw [heq] at h; omega
  let nonzeroIdxs : List (Fin B) := (List.finRange B).filter (fun b => decide (b ≠ j0))
  have hnz_nd : nonzeroIdxs.Nodup := nodup_filter_list _ (List.nodup_finRange B)
  have hnz_len : nonzeroIdxs.length = B - 1 := by
    have h1 := filter_ne_length (List.finRange B) (List.nodup_finRange B) j0
    simp only [List.mem_finRange, ↓reduceIte, List.length_finRange] at h1
    change ((List.finRange B).filter (fun b => decide (b ≠ j0))).length = B - 1
    omega
  let m0 : MonTuple B := (c_all, 0)
  let m1 : MonTuple B := (upd c_all j0 1, 1)
  let m2 : MonTuple B := (upd c_all j0 0, 2)
  let grpA : List (MonTuple B) := nonzeroIdxs.map (fun b => (upd c_all b 0, 1))
  let grpB : List (MonTuple B) := nonzeroIdxs.map (fun b => (upd (upd c_all j0 0) b 0, 3))
  let us : List (MonTuple B) := [m0, m1, m2] ++ grpA ++ grpB
  have hgrpA_nd : grpA.Nodup := by
    suffices h : ∀ l : List (Fin B), l.Nodup → (∀ b ∈ l, b ≠ j0) →
        (l.map (fun b => (upd c_all b 0, 1))).Nodup by
      exact h nonzeroIdxs hnz_nd (fun b hb => of_decide_eq_true (List.mem_filter.mp hb).2)
    intro l
    induction l with
    | nil => intro _ _; simp
    | cons a xs ih =>
      intro hnd hall
      have hcons := List.nodup_cons.mp hnd
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hcons.2 (fun b hb => hall b (List.mem_cons_of_mem a hb))⟩
      intro hm
      rcases List.mem_map.mp hm with ⟨b, hb, heq⟩
      have hdf := congrFun (congrArg Prod.fst heq) a
      have ha_ne : a ≠ j0 := hall a List.mem_cons_self
      have hba : a ≠ b := fun h => hcons.1 (h ▸ hb)
      simp [upd, c_all, ha_ne, hba] at hdf
  have hgrpB_nd : grpB.Nodup := by
    suffices h : ∀ l : List (Fin B), l.Nodup → (∀ b ∈ l, b ≠ j0) →
        (l.map (fun b => (upd (upd c_all j0 0) b 0, 3))).Nodup by
      exact h nonzeroIdxs hnz_nd (fun b hb => of_decide_eq_true (List.mem_filter.mp hb).2)
    intro l
    induction l with
    | nil => intro _ _; simp
    | cons a xs ih =>
      intro hnd hall
      have hcons := List.nodup_cons.mp hnd
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hcons.2 (fun b hb => hall b (List.mem_cons_of_mem a hb))⟩
      intro hm
      rcases List.mem_map.mp hm with ⟨b, hb, heq⟩
      have hdf := congrFun (congrArg Prod.fst heq) a
      have ha_ne : a ≠ j0 := hall a List.mem_cons_self
      have hba : a ≠ b := fun h => hcons.1 (h ▸ hb)
      simp [upd, c_all, ha_ne, hba] at hdf
  have hbase_nd : ([m0, m1, m2] : List (MonTuple B)).Nodup := by
    rw [List.nodup_cons, List.nodup_cons, List.nodup_cons]
    refine ⟨?_, ?_, ?_, List.nodup_nil⟩
    · simp only [List.mem_cons, List.not_mem_nil, or_false]
      rintro (h | h) <;> (have hs := congrArg Prod.snd h; simp [m0, m1, m2] at hs)
    · simp only [List.mem_cons, List.not_mem_nil, or_false]
      intro h; have hs := congrArg Prod.snd h; simp [m1, m2] at hs
    · simp
  have hus_nd : us.Nodup := by
    apply nodup_app (nodup_app hbase_nd hgrpA_nd _) hgrpB_nd
    · intro x hx hm
      rcases List.mem_map.mp hm with ⟨b, _, rfl⟩
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with (h | h | h) | h
      · have hs := congrArg Prod.snd h; simp [m0] at hs
      · have hs := congrArg Prod.snd h; simp [m1] at hs
      · have hs := congrArg Prod.snd h; simp [m2] at hs
      · rcases List.mem_map.mp h with ⟨b', _, h'⟩
        have hs := congrArg Prod.snd h'; simp at hs
    · intro x hx hm
      rcases List.mem_map.mp hm with ⟨b, hb, rfl⟩
      have hb_ne : b ≠ j0 := of_decide_eq_true (List.mem_filter.mp hb).2
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with h | h | h
      · have hs := congrArg Prod.snd h; simp [m0] at hs
      · have hdf := congrFun (congrArg Prod.fst h) j0
        simp [m1, upd, c_all, hb_ne.symm] at hdf
      · have hs := congrArg Prod.snd h; simp [m2] at hs
  have hshift_eq : shiftAll c_all = gf2SumList (us.map mon) := by
    funext ⟨d, dx⟩
    rw [gf2SumList_mon_eval _ hus_nd]
    by_cases hL : (∀ i : Fin B, d i ≤ c_all i) ∧
        sumFin (fun i => c_all i - d i) = dx ∧
        (∀ i1 i2 : Fin B, i1 ≠ i2 → ((c_all i1 - d i1) &&& (c_all i2 - d i2)) = 0)
    · rcases hL with ⟨hle, hsum_e, hdisj⟩
      have he0_le : c_all j0 - d j0 ≤ 2 := by simp [c_all]
      have hei_le : ∀ i : Fin B, i ≠ j0 → c_all i - d i ≤ 1 := by
        intro i hi; simp [c_all, hi]
      have hmem : (d, dx) ∈ us := by
        simp only [us, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
                   grpA, grpB, List.mem_map]
        by_cases hex_b : ∃ b : Fin B, b ≠ j0 ∧ c_all b - d b = 1
        · rcases hex_b with ⟨b, hbne, heb1⟩
          have huniq : ∀ i : Fin B, i ≠ j0 → i ≠ b → c_all i - d i = 0 := by
            intro i hij hib
            have hi1 := hei_le i hij
            by_cases h1 : c_all i - d i = 1
            · exact absurd (at_most_one_bit_set (fun k => c_all k - d k) hdisj i b h1 heb1) hib
            · omega
          have he0_ne1 : c_all j0 - d j0 ≠ 1 := by
            intro h1
            have h0 := hdisj j0 b hbne.symm
            rw [h1, heb1, land_1_1] at h0; omega
          have hbnz : b ∈ nonzeroIdxs := List.mem_filter.mpr ⟨List.mem_finRange b, decide_eq_true hbne⟩
          by_cases he00 : c_all j0 - d j0 = 0
          · left; right
            refine ⟨b, hbnz, ?_⟩
            apply Prod.ext
            · funext i
              by_cases hib : i = b
              · rw [hib]; have hlb := hle b; simp [upd, c_all, hbne] at hlb heb1 ⊢; omega
              · by_cases hij : i = j0
                · rw [hij]; have hlj := hle j0; simp [upd, c_all, hbne.symm] at hlj he00 ⊢; omega
                · have hu := huniq i hij hib; have hli := hle i
                  simp [upd, c_all, hib, hij] at hu hli ⊢; omega
            · rw [← hsum_e]
              have hfeq : (fun i => c_all i - d i) = (fun i => if i = b then 1 else 0) := by
                funext i
                by_cases hib : i = b
                · rw [hib]; simp [heb1]
                · by_cases hij : i = j0
                  · rw [hij]; simp [hbne.symm, he00]
                  · simp [hib, huniq i hij hib]
              rw [hfeq, sumFin_single]
          · have he02 : c_all j0 - d j0 = 2 := by omega
            right
            refine ⟨b, hbnz, ?_⟩
            apply Prod.ext
            · funext i
              by_cases hib : i = b
              · rw [hib]; have hlb := hle b; simp [upd, c_all, hbne] at hlb heb1 ⊢; omega
              · by_cases hij : i = j0
                · rw [hij]; have hlj := hle j0; simp [upd, c_all, hbne.symm] at hlj he02 ⊢; omega
                · have hu := huniq i hij hib; have hli := hle i
                  simp [upd, c_all, hib, hij] at hu hli ⊢; omega
            · rw [← hsum_e]
              have hfeq : (fun i => c_all i - d i) = (fun i => if i = j0 then 2 else if i = b then 1 else 0) := by
                funext i
                by_cases hij : i = j0
                · rw [hij]; simp [he02]
                · by_cases hib : i = b
                  · rw [hib]; simp [hbne, heb1]
                  · simp [hij, hib, huniq i hij hib]
              rw [hfeq, sumFin_double j0 b hbne.symm 2 1]
        · have hall0 : ∀ i : Fin B, i ≠ j0 → c_all i - d i = 0 := by
            intro i hi
            have hi1 := hei_le i hi
            by_cases h1 : c_all i - d i = 1
            · exact absurd ⟨i, hi, h1⟩ hex_b
            · omega
          have hfeq : (fun i => c_all i - d i) = (fun i => if i = j0 then c_all j0 - d j0 else 0) := by
            funext i
            by_cases hij : i = j0
            · rw [hij]; simp
            · simp [hij, hall0 i hij]
          have hdx_eq : dx = c_all j0 - d j0 := by rw [← hsum_e, hfeq, sumFin_single]
          have he0c : c_all j0 - d j0 = 0 ∨ c_all j0 - d j0 = 1 ∨ c_all j0 - d j0 = 2 := by omega
          rcases he0c with he0 | he0 | he0
          · left; left; left
            apply Prod.ext
            · funext i
              by_cases hij : i = j0
              · rw [hij]; have hlj := hle j0; simp [m0, c_all] at hlj he0 ⊢; omega
              · have hu := hall0 i hij; have hli := hle i; simp [m0, c_all, hij] at hu hli ⊢; omega
            · simp [m0, hdx_eq, he0]
          · left; left; right; left
            apply Prod.ext
            · funext i
              by_cases hij : i = j0
              · rw [hij]; have hlj := hle j0; simp [m1, upd, c_all] at hlj he0 ⊢; omega
              · have hu := hall0 i hij; have hli := hle i; simp [m1, upd, c_all, hij] at hu hli ⊢; omega
            · simp [m1, hdx_eq, he0]
          · left; left; right; right
            apply Prod.ext
            · funext i
              by_cases hij : i = j0
              · rw [hij]; have hlj := hle j0; simp [m2, upd, c_all] at hlj he0 ⊢; omega
              · have hu := hall0 i hij; have hli := hle i; simp [m2, upd, c_all, hij] at hu hli ⊢; omega
            · simp [m2, hdx_eq, he0]
      rw [shiftAll, decide_eq_true ⟨hle, hsum_e, hdisj⟩, decide_eq_true hmem]
    · have hnotmem : (d, dx) ∉ us := by
        intro hm
        apply hL
        simp only [us, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
                   grpA, grpB, List.mem_map] at hm
        rcases hm with ((h | h | h) | ⟨b, hb, h⟩) | ⟨b, hb, h⟩
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun _ => Nat.le_refl _, ?_, fun _ _ _ => by simp [m0]⟩
          have : (fun i => c_all i - c_all i) = fun _ => 0 := by funext i; exact Nat.sub_self _
          simp [m0, this, sumFin_const]
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by by_cases hi : i = j0 <;> simp [m1, upd, c_all, hi], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd c_all j0 1 i) = (fun i => if i = j0 then 1 else 0) := by
              funext i; by_cases hi : i = j0 <;> simp [upd, c_all, hi]
            simp [m1, hsub, sumFin_single]
          · intro i1 i2 hne
            by_cases h1 : i1 = j0 <;> by_cases h2 : i2 = j0
            · exact absurd (h1.trans h2.symm) hne
            · simp [m1, upd, c_all, h1, h2]
            · simp [m1, upd, c_all, h1, h2]
            · simp [m1, upd, c_all, h1, h2]
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by by_cases hi : i = j0 <;> simp [m2, upd, c_all, hi], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd c_all j0 0 i) = (fun i => if i = j0 then 2 else 0) := by
              funext i; by_cases hi : i = j0 <;> simp [upd, c_all, hi]
            simp [m2, hsub, sumFin_single]
          · intro i1 i2 hne
            by_cases h1 : i1 = j0 <;> by_cases h2 : i2 = j0
            · exact absurd (h1.trans h2.symm) hne
            · simp [m2, upd, c_all, h1, h2]
            · simp [m2, upd, c_all, h1, h2]
            · simp [m2, upd, c_all, h1, h2]
        · have hbne : b ≠ j0 := of_decide_eq_true (List.mem_filter.mp hb).2
          rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by by_cases hi : i = b <;> simp [upd, hi], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd c_all b 0 i) = (fun i => if i = b then 1 else 0) := by
              funext i; by_cases hi : i = b <;> simp [upd, c_all, hi, hbne]
            rw [hsub, sumFin_single]
          · intro i1 i2 hne
            by_cases h1 : i1 = b <;> by_cases h2 : i2 = b
            · exact absurd (h1.trans h2.symm) hne
            · simp [upd, c_all, h1, h2, hbne]
            · simp [upd, c_all, h1, h2, hbne]
            · simp [upd, c_all, h1, h2, hbne]
        · have hbne : b ≠ j0 := of_decide_eq_true (List.mem_filter.mp hb).2
          rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by
              by_cases hi : i = b
              · simp [upd, hi]
              · by_cases hj : i = j0 <;> simp [upd, c_all, hi, hj], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd (upd c_all j0 0) b 0 i) =
                        (fun i => if i = j0 then 2 else if i = b then 1 else 0) := by
              funext i
              by_cases hij : i = j0
              · rw [hij]; simp [upd, c_all, hbne.symm]
              · by_cases hib : i = b
                · rw [hib]; simp [upd, c_all, hij]
                · simp [upd, c_all, hij, hib]
            rw [hsub, sumFin_double j0 b hbne.symm 2 1]
          · intro i1 i2 hne
            by_cases h1j : i1 = j0 <;> by_cases h2j : i2 = j0 <;>
              by_cases h1b : i1 = b <;> by_cases h2b : i2 = b
            all_goals try exact absurd (h1j.trans h2j.symm) hne
            all_goals try exact absurd (h1b.trans h2b.symm) hne
            all_goals try exact absurd (h1j.symm.trans h1b) hbne.symm
            all_goals try exact absurd (h2j.symm.trans h2b) hbne.symm
            all_goals simp [upd, c_all, h1j, h2j, h1b, h2b, hbne, hbne.symm, land_2_1]
            all_goals decide
      simp [shiftAll, hL, hnotmem]
  apply uStar_in_span_of_odd_alpha (shiftAll c_all) (InTelescopingSpan.of_all c_all) us hus_nd hshift_eq
  · intro u hu
    simp only [us, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
               grpA, grpB, List.mem_map] at hu
    rcases hu with ((rfl | rfl | rfl) | ⟨b, hb, rfl⟩) | ⟨b, hb, rfl⟩
    · exact ⟨by simp [m0, hsum_c], by dsimp only [m0]; omega⟩
    · have h1 := sumFin_upd c_all j0 1; rw [hsum_c] at h1
      have hc0 : c_all j0 = 2 := by simp [c_all]
      rw [hc0] at h1
      exact ⟨by dsimp only [m1]; omega, by dsimp only [m1]; omega⟩
    · have h1 := sumFin_upd c_all j0 0; rw [hsum_c] at h1
      have hc0 : c_all j0 = 2 := by simp [c_all]
      rw [hc0] at h1
      exact ⟨by dsimp only [m2]; omega, by dsimp only [m2]; omega⟩
    · have hbne : b ≠ j0 := of_decide_eq_true (List.mem_filter.mp hb).2
      have h1 := sumFin_upd c_all b 0; rw [hsum_c] at h1
      have hcb : c_all b = 1 := by simp [c_all, hbne]
      rw [hcb] at h1
      exact ⟨by dsimp only; omega, by omega⟩
    · have hbne : b ≠ j0 := of_decide_eq_true (List.mem_filter.mp hb).2
      have h1 := sumFin_upd c_all j0 0; rw [hsum_c] at h1
      have hc0 : c_all j0 = 2 := by simp [c_all]
      rw [hc0] at h1
      have h2 := sumFin_upd (upd c_all j0 0) b 0
      have hub : upd c_all j0 0 b = 1 := by simp [upd, c_all, hbne]
      rw [hub] at h2
      exact ⟨by dsimp only; omega, by omega⟩
  · simp only [us, foldl_xor_append]
    have hbase : ([m0, m1, m2] : List (MonTuple B)).foldl (fun acc u => xor acc (alpha u)) false = false := by
      have hm0 : alpha m0 = false := by simp only [alpha, m0, decide_eq_false_iff_not]; omega
      have hm1 : alpha m1 = true := by
        simp only [alpha, m1, decide_eq_true_eq]
        exact ⟨Nat.le_refl 1, fun i => by by_cases hi : i = j0 <;> simp [upd, c_all, hi]⟩
      have hm2 : alpha m2 = true := by
        simp only [alpha, m2, decide_eq_true_eq]
        exact ⟨by omega, fun i => by by_cases hi : i = j0 <;> simp [upd, c_all, hi]⟩
      simp [hm0, hm1, hm2]
    have hA : grpA.foldl (fun acc u => xor acc (alpha u)) false = false := by
      apply foldl_xor_const_false
      intro u hu
      rcases List.mem_map.mp hu with ⟨b, hb, rfl⟩
      have hbne : b ≠ j0 := of_decide_eq_true (List.mem_filter.mp hb).2
      simp only [alpha, decide_eq_false_iff_not]
      rintro ⟨_, hall1⟩
      have := hall1 j0
      simp [upd, c_all, hbne.symm] at this
    have hB_par : grpB.foldl (fun acc u => xor acc (alpha u)) false = true := by
      rw [foldl_xor_const_true]
      · simp only [grpB, List.length_map, hnz_len]
        have : (B - 1) % 2 = 1 := by omega
        simp [this]
      · intro u hu
        rcases List.mem_map.mp hu with ⟨b, _, rfl⟩
        simp only [alpha, decide_eq_true_eq]
        refine ⟨by omega, fun i => ?_⟩
        by_cases hib : i = b
        · simp [upd, hib]
        · by_cases hij : i = j0 <;> simp [upd, c_all, hib, hij]
    rw [hbase, hA, hB_par]
    rfl

/-- Even m >= 4 (B >= 3 odd): shiftAll (3, 1, ..., 1, 0) has B (ODD) alpha=true terms -> uStar in span! -/
theorem theorem3_uStar_even {B : Nat} (hB : 3 ≤ B) (hBodd : B % 2 = 1) :
    InTelescopingSpan B (mon (uStar B)) := by
  let j0 : Fin B := ⟨0, by omega⟩
  let jlast : Fin B := ⟨B - 1, by omega⟩
  have hj0_ne_last : j0 ≠ jlast := by
    intro h; have := congrArg Fin.val h; dsimp [j0, jlast] at this; omega
  let c_all : DegVec B := fun i => if i = j0 then 3 else if i = jlast then 0 else 1
  have hsum_c : sumFin c_all = B + 1 := by
    have h1 := sumFin_upd (fun _ : Fin B => 1) jlast 0
    rw [sumFin_const, Nat.mul_one] at h1
    have h2 := sumFin_upd (upd (fun _ : Fin B => 1) jlast 0) j0 3
    have hval : upd (fun _ : Fin B => 1) jlast 0 j0 = 1 := by simp [upd, hj0_ne_last]
    rw [hval] at h2
    have heq : upd (upd (fun _ : Fin B => 1) jlast 0) j0 3 = c_all := by
      funext i; by_cases h0 : i = j0 <;> by_cases hl : i = jlast <;> simp [upd, c_all, h0, hl]
    rw [heq] at h2; omega
  let midIdxs : List (Fin B) :=
    (List.finRange B).filter (fun b => decide (b ≠ j0 ∧ b ≠ jlast))
  have hmid_nd : midIdxs.Nodup := nodup_filter_list _ (List.nodup_finRange B)
  have hmid_len : midIdxs.length = B - 2 := by
    have h1 := filter_ne2_length (List.finRange B) (List.nodup_finRange B) j0 jlast hj0_ne_last
    simp only [List.mem_finRange, ↓reduceIte, List.length_finRange] at h1
    change ((List.finRange B).filter (fun b => decide (b ≠ j0 ∧ b ≠ jlast))).length = B - 2
    omega
  let m0 : MonTuple B := (c_all, 0)
  let m1 : MonTuple B := (upd c_all j0 2, 1)
  let m2 : MonTuple B := (upd c_all j0 1, 2)
  let m3 : MonTuple B := (upd c_all j0 0, 3)
  let grpA : List (MonTuple B) := midIdxs.map (fun b => (upd c_all b 0, 1))
  let grpB : List (MonTuple B) := midIdxs.map (fun b => (upd (upd c_all j0 1) b 0, 3))
  let us : List (MonTuple B) := [m0, m1, m2, m3] ++ grpA ++ grpB
  have hgrpA_nd : grpA.Nodup := by
    suffices h : ∀ l : List (Fin B), l.Nodup → (∀ b ∈ l, b ≠ j0 ∧ b ≠ jlast) →
        (l.map (fun b => (upd c_all b 0, 1))).Nodup by
      exact h midIdxs hmid_nd (fun b hb => of_decide_eq_true (List.mem_filter.mp hb).2)
    intro l
    induction l with
    | nil => intro _ _; simp
    | cons a xs ih =>
      intro hnd hall
      have hcons := List.nodup_cons.mp hnd
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hcons.2 (fun b hb => hall b (List.mem_cons_of_mem a hb))⟩
      intro hm
      rcases List.mem_map.mp hm with ⟨b, hb, heq⟩
      have hdf := congrFun (congrArg Prod.fst heq) a
      have ha_ne := hall a List.mem_cons_self
      have hba : a ≠ b := fun h => hcons.1 (h ▸ hb)
      simp [upd, c_all, ha_ne.1, ha_ne.2, hba] at hdf
  have hgrpB_nd : grpB.Nodup := by
    suffices h : ∀ l : List (Fin B), l.Nodup → (∀ b ∈ l, b ≠ j0 ∧ b ≠ jlast) →
        (l.map (fun b => (upd (upd c_all j0 1) b 0, 3))).Nodup by
      exact h midIdxs hmid_nd (fun b hb => of_decide_eq_true (List.mem_filter.mp hb).2)
    intro l
    induction l with
    | nil => intro _ _; simp
    | cons a xs ih =>
      intro hnd hall
      have hcons := List.nodup_cons.mp hnd
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hcons.2 (fun b hb => hall b (List.mem_cons_of_mem a hb))⟩
      intro hm
      rcases List.mem_map.mp hm with ⟨b, hb, heq⟩
      have hdf := congrFun (congrArg Prod.fst heq) a
      have ha_ne := hall a List.mem_cons_self
      have hba : a ≠ b := fun h => hcons.1 (h ▸ hb)
      simp [upd, c_all, ha_ne.1, ha_ne.2, hba] at hdf
  have hbase_nd : ([m0, m1, m2, m3] : List (MonTuple B)).Nodup := by
    rw [List.nodup_cons, List.nodup_cons, List.nodup_cons, List.nodup_cons]
    refine ⟨?_, ?_, ?_, ?_, List.nodup_nil⟩
    · simp only [List.mem_cons, List.not_mem_nil, or_false]
      rintro (h | h | h) <;> (have hs := congrArg Prod.snd h; simp [m0, m1, m2, m3] at hs)
    · simp only [List.mem_cons, List.not_mem_nil, or_false]
      rintro (h | h) <;> (have hs := congrArg Prod.snd h; simp [m1, m2, m3] at hs)
    · simp only [List.mem_cons, List.not_mem_nil, or_false]
      intro h; have hs := congrArg Prod.snd h; simp [m2, m3] at hs
    · simp
  have hus_nd : us.Nodup := by
    apply nodup_app (nodup_app hbase_nd hgrpA_nd _) hgrpB_nd
    · intro x hx hm
      rcases List.mem_map.mp hm with ⟨b, hb, rfl⟩
      have hbne := of_decide_eq_true (List.mem_filter.mp hb).2
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with (h | h | h | h) | h
      · have hs := congrArg Prod.snd h; simp [m0] at hs
      · have hs := congrArg Prod.snd h; simp [m1] at hs
      · have hs := congrArg Prod.snd h; simp [m2] at hs
      · have hdf := congrFun (congrArg Prod.fst h) j0
        simp [m3, upd, c_all, hbne.1.symm] at hdf
      · rcases List.mem_map.mp h with ⟨b', _, h'⟩
        have hs := congrArg Prod.snd h'; simp at hs
    · intro x hx hm
      rcases List.mem_map.mp hm with ⟨b, hb, rfl⟩
      have hbne := of_decide_eq_true (List.mem_filter.mp hb).2
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with h | h | h | h
      · have hs := congrArg Prod.snd h; simp [m0] at hs
      · have hdf := congrFun (congrArg Prod.fst h) j0
        simp [m1, upd, c_all, hbne.1.symm] at hdf
      · have hs := congrArg Prod.snd h; simp [m2] at hs
      · have hs := congrArg Prod.snd h; simp [m3] at hs
  have hshift_eq : shiftAll c_all = gf2SumList (us.map mon) := by
    funext ⟨d, dx⟩
    rw [gf2SumList_mon_eval _ hus_nd]
    by_cases hL : (∀ i : Fin B, d i ≤ c_all i) ∧
        sumFin (fun i => c_all i - d i) = dx ∧
        (∀ i1 i2 : Fin B, i1 ≠ i2 → ((c_all i1 - d i1) &&& (c_all i2 - d i2)) = 0)
    · rcases hL with ⟨hle, hsum_e, hdisj⟩
      have he0_le : c_all j0 - d j0 ≤ 3 := by simp [c_all]
      have helast0 : c_all jlast - d jlast = 0 := by simp [c_all, hj0_ne_last.symm]
      have hei_le : ∀ i : Fin B, i ≠ j0 → i ≠ jlast → c_all i - d i ≤ 1 := by
        intro i h1 h2; simp [c_all, h1, h2]
      have hmem : (d, dx) ∈ us := by
        simp only [us, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
                   grpA, grpB, List.mem_map]
        by_cases hex_b : ∃ b : Fin B, b ≠ j0 ∧ b ≠ jlast ∧ c_all b - d b = 1
        · rcases hex_b with ⟨b, hb0, hbl, heb1⟩
          have huniq : ∀ i : Fin B, i ≠ j0 → i ≠ b → c_all i - d i = 0 := by
            intro i hij hib
            by_cases hil : i = jlast
            · rw [hil]; exact helast0
            · have hi1 := hei_le i hij hil
              by_cases h1 : c_all i - d i = 1
              · exact absurd (at_most_one_bit_set (fun k => c_all k - d k) hdisj i b h1 heb1) hib
              · omega
          have he0_ne1 : c_all j0 - d j0 ≠ 1 := by
            intro h1
            have h0 := hdisj j0 b hb0.symm
            rw [h1, heb1, land_1_1] at h0; omega
          have he0_ne3 : c_all j0 - d j0 ≠ 3 := by
            intro h3
            have h0 := hdisj j0 b hb0.symm
            rw [h3, heb1, land_3_1] at h0; omega
          have hbmid : b ∈ midIdxs :=
            List.mem_filter.mpr ⟨List.mem_finRange b, decide_eq_true ⟨hb0, hbl⟩⟩
          by_cases he00 : c_all j0 - d j0 = 0
          · left; right
            refine ⟨b, hbmid, ?_⟩
            apply Prod.ext
            · funext i
              by_cases hib : i = b
              · rw [hib]; have hlb := hle b; simp [upd, c_all, hb0, hbl] at hlb heb1 ⊢; omega
              · by_cases hij : i = j0
                · rw [hij]; have hlj := hle j0; simp [upd, c_all, hb0.symm] at hlj he00 ⊢; omega
                · have hu := huniq i hij hib; have hli := hle i
                  by_cases hil : i = jlast
                  · rw [hil]; have hll := hle jlast
                    simp [upd, c_all, hbl.symm, hj0_ne_last.symm] at hll ⊢; omega
                  · simp [upd, c_all, hib, hij, hil] at hu hli ⊢; omega
            · rw [← hsum_e]
              have hfeq : (fun i => c_all i - d i) = (fun i => if i = b then 1 else 0) := by
                funext i
                by_cases hib : i = b
                · rw [hib]; simp [heb1]
                · by_cases hij : i = j0
                  · rw [hij]; simp [hb0.symm, he00]
                  · simp [hib, huniq i hij hib]
              rw [hfeq, sumFin_single]
          · have he02 : c_all j0 - d j0 = 2 := by omega
            right
            refine ⟨b, hbmid, ?_⟩
            apply Prod.ext
            · funext i
              by_cases hib : i = b
              · rw [hib]; have hlb := hle b; simp [upd, c_all, hb0, hbl] at hlb heb1 ⊢; omega
              · by_cases hij : i = j0
                · rw [hij]; have hlj := hle j0; simp [upd, c_all, hb0.symm] at hlj he02 ⊢; omega
                · have hu := huniq i hij hib; have hli := hle i
                  by_cases hil : i = jlast
                  · rw [hil]; have hll := hle jlast
                    simp [upd, c_all, hbl.symm, hj0_ne_last.symm] at hll ⊢; omega
                  · simp [upd, c_all, hib, hij, hil] at hu hli ⊢; omega
            · rw [← hsum_e]
              have hfeq : (fun i => c_all i - d i) =
                  (fun i => if i = j0 then 2 else if i = b then 1 else 0) := by
                funext i
                by_cases hij : i = j0
                · rw [hij]; simp [he02]
                · by_cases hib : i = b
                  · rw [hib]; simp [hb0, heb1]
                  · simp [hij, hib, huniq i hij hib]
              rw [hfeq, sumFin_double j0 b hb0.symm 2 1]
        · have hall0 : ∀ i : Fin B, i ≠ j0 → c_all i - d i = 0 := by
            intro i hi
            by_cases hil : i = jlast
            · rw [hil]; exact helast0
            · have hi1 := hei_le i hi hil
              by_cases h1 : c_all i - d i = 1
              · exact absurd ⟨i, hi, hil, h1⟩ hex_b
              · omega
          have hfeq : (fun i => c_all i - d i) = (fun i => if i = j0 then c_all j0 - d j0 else 0) := by
            funext i
            by_cases hij : i = j0
            · rw [hij]; simp
            · simp [hij, hall0 i hij]
          have hdx_eq : dx = c_all j0 - d j0 := by rw [← hsum_e, hfeq, sumFin_single]
          have he0c : c_all j0 - d j0 = 0 ∨ c_all j0 - d j0 = 1 ∨ c_all j0 - d j0 = 2 ∨ c_all j0 - d j0 = 3 := by omega
          rcases he0c with he0 | he0 | he0 | he0
          · left; left; left
            apply Prod.ext
            · funext i
              by_cases hij : i = j0
              · rw [hij]; have hlj := hle j0; simp [m0, c_all] at hlj he0 ⊢; omega
              · have hu := hall0 i hij; have hli := hle i
                by_cases hil : i = jlast
                · rw [hil]; have hll := hle jlast; simp [m0, c_all, hj0_ne_last.symm] at hll ⊢; omega
                · simp [m0, c_all, hij, hil] at hu hli ⊢; omega
            · simp [m0, hdx_eq, he0]
          · left; left; right; left
            apply Prod.ext
            · funext i
              by_cases hij : i = j0
              · rw [hij]; have hlj := hle j0; simp [m1, upd, c_all] at hlj he0 ⊢; omega
              · have hu := hall0 i hij; have hli := hle i
                by_cases hil : i = jlast
                · rw [hil]; have hll := hle jlast; simp [m1, upd, c_all, hj0_ne_last.symm] at hll ⊢; omega
                · simp [m1, upd, c_all, hij, hil] at hu hli ⊢; omega
            · simp [m1, hdx_eq, he0]
          · left; left; right; right; left
            apply Prod.ext
            · funext i
              by_cases hij : i = j0
              · rw [hij]; have hlj := hle j0; simp [m2, upd, c_all] at hlj he0 ⊢; omega
              · have hu := hall0 i hij; have hli := hle i
                by_cases hil : i = jlast
                · rw [hil]; have hll := hle jlast; simp [m2, upd, c_all, hj0_ne_last.symm] at hll ⊢; omega
                · simp [m2, upd, c_all, hij, hil] at hu hli ⊢; omega
            · simp [m2, hdx_eq, he0]
          · left; left; right; right; right
            apply Prod.ext
            · funext i
              by_cases hij : i = j0
              · rw [hij]; have hlj := hle j0; simp [m3, upd, c_all] at hlj he0 ⊢; omega
              · have hu := hall0 i hij; have hli := hle i
                by_cases hil : i = jlast
                · rw [hil]; have hll := hle jlast; simp [m3, upd, c_all, hj0_ne_last.symm] at hll ⊢; omega
                · simp [m3, upd, c_all, hij, hil] at hu hli ⊢; omega
            · simp [m3, hdx_eq, he0]
      rw [shiftAll, decide_eq_true ⟨hle, hsum_e, hdisj⟩, decide_eq_true hmem]
    · have hnotmem : (d, dx) ∉ us := by
        intro hm
        apply hL
        simp only [us, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
                   grpA, grpB, List.mem_map] at hm
        rcases hm with ((h | h | h | h) | ⟨b, hb, h⟩) | ⟨b, hb, h⟩
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun _ => Nat.le_refl _, ?_, fun _ _ _ => by simp [m0]⟩
          have : (fun i => c_all i - c_all i) = fun _ => 0 := by funext i; exact Nat.sub_self _
          simp [m0, this, sumFin_const]
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by by_cases hi : i = j0 <;> simp [m1, upd, c_all, hi], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd c_all j0 2 i) = (fun i => if i = j0 then 1 else 0) := by
              funext i; by_cases hi : i = j0 <;> simp [upd, c_all, hi]
            simp [m1, hsub, sumFin_single]
          · intro i1 i2 hne
            by_cases h1 : i1 = j0 <;> by_cases h2 : i2 = j0
            · exact absurd (h1.trans h2.symm) hne
            · simp [m1, upd, c_all, h1, h2]
            · simp [m1, upd, c_all, h1, h2]
            · simp [m1, upd, c_all, h1, h2]
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by by_cases hi : i = j0 <;> simp [m2, upd, c_all, hi], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd c_all j0 1 i) = (fun i => if i = j0 then 2 else 0) := by
              funext i; by_cases hi : i = j0 <;> simp [upd, c_all, hi]
            simp [m2, hsub, sumFin_single]
          · intro i1 i2 hne
            by_cases h1 : i1 = j0 <;> by_cases h2 : i2 = j0
            · exact absurd (h1.trans h2.symm) hne
            · simp [m2, upd, c_all, h1, h2]
            · simp [m2, upd, c_all, h1, h2]
            · simp [m2, upd, c_all, h1, h2]
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by by_cases hi : i = j0 <;> simp [m3, upd, c_all, hi], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd c_all j0 0 i) = (fun i => if i = j0 then 3 else 0) := by
              funext i; by_cases hi : i = j0 <;> simp [upd, c_all, hi]
            simp [m3, hsub, sumFin_single]
          · intro i1 i2 hne
            by_cases h1 : i1 = j0 <;> by_cases h2 : i2 = j0
            · exact absurd (h1.trans h2.symm) hne
            · simp [m3, upd, c_all, h1, h2]
            · simp [m3, upd, c_all, h1, h2]
            · simp [m3, upd, c_all, h1, h2]
        · have hbne := of_decide_eq_true (List.mem_filter.mp hb).2
          rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by by_cases hi : i = b <;> simp [upd, hi], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd c_all b 0 i) = (fun i => if i = b then 1 else 0) := by
              funext i; by_cases hi : i = b <;> simp [upd, c_all, hi, hbne.1, hbne.2]
            rw [hsub, sumFin_single]
          · intro i1 i2 hne
            by_cases h1 : i1 = b <;> by_cases h2 : i2 = b
            · exact absurd (h1.trans h2.symm) hne
            · simp [upd, c_all, h1, h2, hbne.1, hbne.2]
            · simp [upd, c_all, h1, h2, hbne.1, hbne.2]
            · simp [upd, c_all, h1, h2, hbne.1, hbne.2]
        · have hbne := of_decide_eq_true (List.mem_filter.mp hb).2
          rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          refine ⟨fun i => by
              by_cases hi : i = b
              · simp [upd, hi]
              · by_cases hj : i = j0
                · simp [upd, c_all, hj, hbne.1.symm]
                · simp [upd, c_all, hi, hj], ?_, ?_⟩
          · have hsub : (fun i => c_all i - upd (upd c_all j0 1) b 0 i) =
                        (fun i => if i = j0 then 2 else if i = b then 1 else 0) := by
              funext i
              by_cases hij : i = j0
              · rw [hij]; simp [upd, c_all, hbne.1.symm]
              · by_cases hib : i = b
                · rw [hib]; simp [upd, c_all, hbne.1, hbne.2]
                · simp [upd, c_all, hij, hib]
            rw [hsub, sumFin_double j0 b hbne.1.symm 2 1]
          · intro i1 i2 hne
            by_cases h1j : i1 = j0 <;> by_cases h2j : i2 = j0 <;>
              by_cases h1b : i1 = b <;> by_cases h2b : i2 = b
            all_goals try exact absurd (h1j.trans h2j.symm) hne
            all_goals try exact absurd (h1b.trans h2b.symm) hne
            all_goals try exact absurd (h1j.symm.trans h1b) hbne.1.symm
            all_goals try exact absurd (h2j.symm.trans h2b) hbne.1.symm
            all_goals simp [upd, c_all, h1j, h2j, h1b, h2b, hbne.1, hbne.1.symm, hbne.2]
            all_goals decide
      simp [shiftAll, hL, hnotmem]
  apply uStar_in_span_of_odd_alpha (shiftAll c_all) (InTelescopingSpan.of_all c_all) us hus_nd hshift_eq
  · intro u hu
    simp only [us, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
               grpA, grpB, List.mem_map] at hu
    rcases hu with ((rfl | rfl | rfl | rfl) | ⟨b, hb, rfl⟩) | ⟨b, hb, rfl⟩
    · exact ⟨by simp [m0, hsum_c], by dsimp only [m0]; omega⟩
    · have h1 := sumFin_upd c_all j0 2; rw [hsum_c] at h1
      have hc0 : c_all j0 = 3 := by simp [c_all]
      rw [hc0] at h1
      exact ⟨by dsimp only [m1]; omega, by dsimp only [m1]; omega⟩
    · have h1 := sumFin_upd c_all j0 1; rw [hsum_c] at h1
      have hc0 : c_all j0 = 3 := by simp [c_all]
      rw [hc0] at h1
      exact ⟨by dsimp only [m2]; omega, by dsimp only [m2]; omega⟩
    · have h1 := sumFin_upd c_all j0 0; rw [hsum_c] at h1
      have hc0 : c_all j0 = 3 := by simp [c_all]
      rw [hc0] at h1
      exact ⟨by dsimp only [m3]; omega, by dsimp only [m3]; omega⟩
    · have hbne := of_decide_eq_true (List.mem_filter.mp hb).2
      have h1 := sumFin_upd c_all b 0; rw [hsum_c] at h1
      have hcb : c_all b = 1 := by simp [c_all, hbne.1, hbne.2]
      rw [hcb] at h1
      exact ⟨by dsimp only; omega, by omega⟩
    · have hbne := of_decide_eq_true (List.mem_filter.mp hb).2
      have h1 := sumFin_upd c_all j0 1; rw [hsum_c] at h1
      have hc0 : c_all j0 = 3 := by simp [c_all]
      rw [hc0] at h1
      have h2 := sumFin_upd (upd c_all j0 1) b 0
      have hub : upd c_all j0 1 b = 1 := by simp [upd, c_all, hbne.1, hbne.2]
      rw [hub] at h2
      exact ⟨by dsimp only; omega, by omega⟩
  · simp only [us, foldl_xor_append]
    have hbase : ([m0, m1, m2, m3] : List (MonTuple B)).foldl (fun acc u => xor acc (alpha u)) false = false := by
      have hm0 : alpha m0 = false := by simp only [alpha, m0, decide_eq_false_iff_not]; omega
      have hm1 : alpha m1 = false := by
        simp only [alpha, m1, decide_eq_false_iff_not]
        rintro ⟨_, hall1⟩; have := hall1 j0; simp [upd, c_all] at this
      have hm2 : alpha m2 = true := by
        simp only [alpha, m2, decide_eq_true_eq]
        refine ⟨by omega, fun i => ?_⟩
        by_cases h0 : i = j0
        · simp [upd, h0]
        · by_cases hl : i = jlast <;> simp [upd, c_all, h0, hl, hj0_ne_last.symm]
      have hm3 : alpha m3 = true := by
        simp only [alpha, m3, decide_eq_true_eq]
        refine ⟨by omega, fun i => ?_⟩
        by_cases h0 : i = j0
        · simp [upd, h0]
        · by_cases hl : i = jlast <;> simp [upd, c_all, h0, hl, hj0_ne_last.symm]
      simp [hm0, hm1, hm2, hm3]
    have hA : grpA.foldl (fun acc u => xor acc (alpha u)) false = false := by
      apply foldl_xor_const_false
      intro u hu
      rcases List.mem_map.mp hu with ⟨b, hb, rfl⟩
      have hbne := of_decide_eq_true (List.mem_filter.mp hb).2
      simp only [alpha, decide_eq_false_iff_not]
      rintro ⟨_, hall1⟩
      have := hall1 j0
      simp [upd, c_all, hbne.1.symm] at this
    have hB_par : grpB.foldl (fun acc u => xor acc (alpha u)) false = true := by
      rw [foldl_xor_const_true]
      · simp only [grpB, List.length_map, hmid_len]
        have : (B - 2) % 2 = 1 := by omega
        simp [this]
      · intro u hu
        rcases List.mem_map.mp hu with ⟨b, hb, rfl⟩
        have hbne := of_decide_eq_true (List.mem_filter.mp hb).2
        simp only [alpha, decide_eq_true_eq]
        refine ⟨by omega, fun i => ?_⟩
        by_cases hib : i = b
        · simp [upd, hib]
        · by_cases hij : i = j0
          · simp [upd, hij, hbne.1.symm]
          · by_cases hil : i = jlast <;> simp [upd, c_all, hib, hij, hil, hj0_ne_last.symm, hbne.2.symm]
    rw [hbase, hA, hB_par]
    rfl

/-- **THEOREM 3 (Universal All-m >= 3 Symmetric Telescoping Theorem):**
    For EVERY integer m >= 3 (odd AND even m to infinity!), the degree-m target
    monomial targetMon (m - 1) = (0, ..., 0; m) lies in the GF(2) span of the
    (m + 1) shift operators {s_0, ..., s_{m-2}, s_zero, s_all} (achieving t = m + 2
    linear whole-block calls, shattering the exponential 2^m + 1 wall). -/
theorem theorem3_all_m_telescoping (m : Nat) (hm : 3 ≤ m) :
    InTelescopingSpan (m - 1) (mon (targetMon (m - 1))) := by
  by_cases hm3 : m = 3
  · subst hm3
    exact theorem3_case_m3
  · have hB3 : 3 ≤ m - 1 := by omega
    by_cases hpar : (m - 1) % 2 = 0
    · have hB4 : 4 ≤ m - 1 := by omega
      exact targetMon_of_uStar (by omega) (theorem3_uStar_odd hB4 hpar)
    · have hBodd : (m - 1) % 2 = 1 := by omega
      exact targetMon_of_uStar (by omega) (theorem3_uStar_even hB3 hBodd)

/-! ==========================================================================
    PART B: Concrete m = 2 (GL(6, F_2), 4d + 2c + 1o, t = 4, g = 0) Circuit
    ========================================================================== -/

namespace M2_GL6

/-- 6-bit state (b0, b1, c0) in (BitVec 2)^3: 4 dirty bits + 2 clean bits. -/
abbrev State6 := BitVec 2 × BitVec 2 × BitVec 2

/-- Polynomials from build_constructive_telescoping(2) with g(r) = 0! -/
def p20 (a : BitVec 2) : Bool := a.getLsbD 0 && a.getLsbD 1
def p11 (a b : BitVec 2) : Bool :=
  xor (a.getLsbD 0 && b.getLsbD 1) (b.getLsbD 0 && a.getLsbD 1)

/-- Pure linear GL(6, F_2) reversible gates for m = 2, t = 4 (g_r == 0). -/
def L0 (st : State6) : State6 := (st.1, st.2.1, st.2.2 ^^^ st.2.1)
def L0Inv (st : State6) : State6 := L0 st

def L1 (st : State6) : State6 :=
  let (b0, b1, c0) := st
  let x1 := b1 ^^^ c0
  (c0, b0 ^^^ x1, x1)

def L1Inv (st : State6) : State6 :=
  let (t0, t1, x1) := st
  (t1 ^^^ x1, t0 ^^^ x1, t0)

def L2 (st : State6) : State6 :=
  let (b0, b1, x1) := st
  (b1, b0 ^^^ x1, x1)

def L2Inv (st : State6) : State6 :=
  let (t0, t1, x1) := st
  (t1 ^^^ x1, t0, x1)

def L3 (st : State6) : State6 :=
  let (b0, b1, x1) := st
  (b1, b0 ^^^ x1, b0)

def L3Inv (st : State6) : State6 :=
  let (t0, t1, t2) := st
  (t2, t0, t1 ^^^ t2)

def L4 (st : State6) : State6 :=
  let (b0, b1, c0) := st
  (b1, b0, c0 ^^^ b1)

def L4Inv (st : State6) : State6 :=
  let (t0, t1, t2) := st
  (t1, t0, t2 ^^^ t0)

def oracleXor6 (x0 x1 : BitVec 2) (st : State6) : State6 :=
  (st.1 ^^^ x0, st.2.1 ^^^ x1, st.2.2)

/-- Complete 4-call linear GL(6, F_2) execution with ZERO pre-call g(r)! -/
def runM2GL6 (r0 r1 x0 x1 : BitVec 2) : State6 × Bool :=
  let s1 := oracleXor6 x0 x1 (L0 (r0, r1, 0#2))
  let x1_1 := s1.2.1 ^^^ s1.2.2
  let o1 := if x1_1 == 3#2 then xor (p20 s1.1) (p11 s1.1 s1.2.2) else false
  let s2 := oracleXor6 x0 x1 (L1 s1)
  let o2 := if s2.2.2 == 3#2 then xor o1 (p11 s2.2.1 s2.1) else o1
  let s3 := oracleXor6 x0 x1 (L2 s2)
  let o3 := if s3.2.2 == 3#2 then xor o2 (p20 s3.1) else o2
  let s4 := oracleXor6 x0 x1 (L3 s3)
  (L4 s4, o3)

/-- All 5 linear GL(6, F_2) gates are 64/64 globally bijective AND strictly linear (preserve XOR)! -/
theorem m2_gl6_gates_bijective :
    (∀ st, L0Inv (L0 st) = st ∧ L0 (L0Inv st) = st) ∧
    (∀ st, L1Inv (L1 st) = st ∧ L1 (L1Inv st) = st) ∧
    (∀ st, L2Inv (L2 st) = st ∧ L2 (L2Inv st) = st) ∧
    (∀ st, L3Inv (L3 st) = st ∧ L3 (L3Inv st) = st) ∧
    (∀ st, L4Inv (L4 st) = st ∧ L4 (L4Inv st) = st) := by
  have hc1 : ∀ a b : BitVec 2, (a ^^^ b) ^^^ a = b := by
    intro a b; rw [BitVec.xor_comm a b, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
  have hc2 : ∀ a b : BitVec 2, (a ^^^ b) ^^^ b = a := by
    intro a b; rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
  have hc3 : ∀ a b : BitVec 2, a ^^^ (b ^^^ a) = b := by
    intro a b; rw [BitVec.xor_comm b a, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> (intro ⟨b0, b1, c0⟩; simp [L0, L0Inv, L1, L1Inv, L2, L2Inv, L3, L3Inv, L4, L4Inv, hc1, hc2, hc3])

theorem m2_gl6_gates_linear :
    (∀ a b : State6, L0 (a.1 ^^^ b.1, a.2.1 ^^^ b.2.1, a.2.2 ^^^ b.2.2) =
      ((L0 a).1 ^^^ (L0 b).1, (L0 a).2.1 ^^^ (L0 b).2.1, (L0 a).2.2 ^^^ (L0 b).2.2)) ∧
    (∀ a b : State6, L1 (a.1 ^^^ b.1, a.2.1 ^^^ b.2.1, a.2.2 ^^^ b.2.2) =
      ((L1 a).1 ^^^ (L1 b).1, (L1 a).2.1 ^^^ (L1 b).2.1, (L1 a).2.2 ^^^ (L1 b).2.2)) ∧
    (∀ a b : State6, L2 (a.1 ^^^ b.1, a.2.1 ^^^ b.2.1, a.2.2 ^^^ b.2.2) =
      ((L2 a).1 ^^^ (L2 b).1, (L2 a).2.1 ^^^ (L2 b).2.1, (L2 a).2.2 ^^^ (L2 b).2.2)) ∧
    (∀ a b : State6, L3 (a.1 ^^^ b.1, a.2.1 ^^^ b.2.1, a.2.2 ^^^ b.2.2) =
      ((L3 a).1 ^^^ (L3 b).1, (L3 a).2.1 ^^^ (L3 b).2.1, (L3 a).2.2 ^^^ (L3 b).2.2)) ∧
    (∀ a b : State6, L4 (a.1 ^^^ b.1, a.2.1 ^^^ b.2.1, a.2.2 ^^^ b.2.2) =
      ((L4 a).1 ^^^ (L4 b).1, (L4 a).2.1 ^^^ (L4 b).2.1, (L4 a).2.2 ^^^ (L4 b).2.2)) := by
  have hx4 : ∀ u v w z : BitVec 2, (u ^^^ v) ^^^ (w ^^^ z) = (u ^^^ w) ^^^ (v ^^^ z) := by
    intro u v w z
    rw [BitVec.xor_assoc u v, ← BitVec.xor_assoc v w, BitVec.xor_comm v w,
        BitVec.xor_assoc w v, ← BitVec.xor_assoc u w]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    (intro ⟨a0, a1, a2⟩ ⟨b0, b1, b2⟩; simp [L0, L1, L2, L3, L4, hx4])

/-- Exhaustive 256/256 verification of m = 2 (GL(6, F_2), t = 4, g_r = 0):
    restores (r0, r1, 0) bit-exact AND computes AND_4(x0, x1) on all 256 inputs! -/
theorem m2_gl6_exhaustive_256 :
    ∀ r0 r1 x0 x1 : BitVec 2,
      runM2GL6 r0 r1 x0 x1 = ((r0, r1, 0#2), (x0 == 3#2) && (x1 == 3#2)) := by
  decide

end M2_GL6

end Wall3.Theorem3
