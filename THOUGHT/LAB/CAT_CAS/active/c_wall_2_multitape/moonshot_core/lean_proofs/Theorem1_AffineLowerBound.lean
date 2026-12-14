/-
  Theorem1_AffineLowerBound.lean
  Zero-Mathlib Lean 4.35.0 machine proof of Theorem 1:
  Universal Affine AGL(s + k, F_2) Catalytic Derivative Lower Bound.

  Statement:
    For every s, k, L : Nat with L < s and L + k <= s (so t = L + 1 satisfies
    2 <= t <= s and t <= (s - k) + 1), there is NO affine AGL(s + k, F_2)
    whole-block XOR catalytic program using t = L + 1 oracle calls (with
    arbitrary Boolean readouts g, h_0, ..., h_{L-1}, h_t and arbitrary affine
    gates U_0, ..., U_L in AGL(s + k, F_2)) that computes O <- O ^ AND_s(x)
    on s dirty bits and k clean bits.
    Equivalently: every such affine program MUST satisfy t >= (s - k) + 2 = m + 2.

  Zero Mathlib, zero sorry, pure Lean 4.35.0 core Init only.
-/

namespace Wall3.Theorem1

/-! ## Section 1: Pure List Counting and Pigeonhole Helpers -/

theorem nodup_filter {α : Type} (p : α → Bool) {l : List α} (h : l.Nodup) :
    (l.filter p).Nodup := by
  induction l with
  | nil => simp
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp h
    simp only [List.filter_cons]
    cases hp : p a
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact ih hcons.2
    · simp only [↓reduceIte, List.nodup_cons]
      refine ⟨?_, ih hcons.2⟩
      intro hmem
      exact hcons.1 (List.mem_filter.mp hmem).1

theorem nodup_map_on {α β : Type} {f : α → β} {l : List α}
    (hinj : ∀ x ∈ l, ∀ y ∈ l, f x = f y → x = y) (hnd : l.Nodup) :
    (l.map f).Nodup := by
  induction l with
  | nil => simp
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih (fun x hx y hy => hinj x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy)) hcons.2⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨x, hx, hfx⟩
    have hxa : x = a := hinj x (List.mem_cons_of_mem a hx) a List.mem_cons_self hfx
    subst hxa
    exact hcons.1 hx

theorem length_erase_of_mem [DecidableEq α] {a : α} {l : List α} (h : a ∈ l) :
    (l.erase a).length + 1 = l.length := by
  induction l with
  | nil => cases h
  | cons x xs ih =>
    simp only [List.erase_cons]
    by_cases hxa : x = a
    · subst hxa
      simp
    · have hbeq : (x == a) = false := beq_false_of_ne hxa
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      have hmem : a ∈ xs := by
        rcases List.mem_cons.mp h with rfl | hmem
        · exact absurd rfl hxa
        · exact hmem
      have hlen := ih hmem
      omega

theorem mem_erase_of_ne [DecidableEq α] {a b : α} {l : List α} (hne : a ≠ b) (h : a ∈ l) :
    a ∈ l.erase b := by
  induction l with
  | nil => cases h
  | cons x xs ih =>
    simp only [List.erase_cons]
    by_cases hxb : x = b
    · subst hxb
      simp only [beq_self_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp h with rfl | hmem
      · exact absurd rfl hne
      · exact hmem
    · have hbeq : (x == b) = false := beq_false_of_ne hxb
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp h with rfl | hmem
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem x (ih hmem)

theorem nodup_length_le_of_subset [DecidableEq α] {l1 l2 : List α}
    (hnd : l1.Nodup) (hsub : ∀ x, x ∈ l1 → x ∈ l2) :
    l1.length ≤ l2.length := by
  induction l1 generalizing l2 with
  | nil => simp
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    have ha_notin : a ∉ xs := hcons.1
    have hxs_nd : xs.Nodup := hcons.2
    have ha_in : a ∈ l2 := hsub a List.mem_cons_self
    have hsub' : ∀ x, x ∈ xs → x ∈ l2.erase a := by
      intro x hx
      have hne : x ≠ a := by
        intro heq
        subst heq
        exact ha_notin hx
      exact mem_erase_of_ne hne (hsub x (List.mem_cons_of_mem a hx))
    have hle := ih hxs_nd hsub'
    have her := length_erase_of_mem ha_in
    simp only [List.length_cons]
    omega

theorem exists_not_mem_of_not_subset [DecidableEq α] {l1 l2 : List α}
    (hnot : ¬ ∀ x, x ∈ l1 → x ∈ l2) :
    ∃ x, x ∈ l1 ∧ x ∉ l2 := by
  induction l1 with
  | nil => exact absurd (fun _ h => nomatch h) hnot
  | cons a xs ih =>
    by_cases ha : a ∈ l2
    · have hnot' : ¬ ∀ x, x ∈ xs → x ∈ l2 := by
        intro hxs
        apply hnot
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hx'
        · exact ha
        · exact hxs x hx'
      rcases ih hnot' with ⟨x, hx, hnx⟩
      exact ⟨x, List.mem_cons_of_mem a hx, hnx⟩
    · exact ⟨a, List.mem_cons_self, ha⟩

theorem exists_not_mem_of_length_lt [DecidableEq α] {l1 l2 : List α}
    (hnd : l1.Nodup) (hlt : l2.length < l1.length) :
    ∃ x, x ∈ l1 ∧ x ∉ l2 := by
  apply exists_not_mem_of_not_subset
  intro hall
  have hle := nodup_length_le_of_subset hnd hall
  omega

/-- Sum of list lengths of fibers covers the whole domain. -/
def sumLengths {α : Type} (ls : List (List α)) : Nat :=
  match ls with
  | [] => 0
  | x :: xs => x.length + sumLengths xs

theorem sumLengths_le_mul {α : Type} (ls : List (List α)) (B : Nat)
    (h : ∀ l, l ∈ ls → l.length ≤ B) :
    sumLengths ls ≤ ls.length * B := by
  induction ls with
  | nil => simp [sumLengths]
  | cons x xs ih =>
    simp only [sumLengths, List.length_cons, Nat.add_mul, Nat.one_mul]
    have hx : x.length ≤ B := h x List.mem_cons_self
    have hxs : sumLengths xs ≤ xs.length * B :=
      ih (fun l hl => h l (List.mem_cons_of_mem x hl))
    omega

theorem length_le_sumLengths_fibers {α β : Type} [DecidableEq β]
    (dom : List α) (cod : List β) (f : α → β)
    (hcov : ∀ a, a ∈ dom → f a ∈ cod) :
    dom.length ≤ sumLengths (cod.map (fun y => dom.filter (fun a => decide (f a = y)))) := by
  induction dom with
  | nil =>
    simp
  | cons a xs ih =>
    have hcov_xs : ∀ z, z ∈ xs → f z ∈ cod := fun z hz => hcov z (List.mem_cons_of_mem a hz)
    have hrec := ih hcov_xs
    have hfa : f a ∈ cod := hcov a List.mem_cons_self
    suffices hstep :
        sumLengths (cod.map (fun y => (a :: xs).filter (fun z => decide (f z = y)))) ≥
        sumLengths (cod.map (fun y => xs.filter (fun z => decide (f z = y)))) + 1 by
      simp only [List.length_cons]
      omega
    clear hrec hcov hcov_xs ih
    induction cod with
    | nil => cases hfa
    | cons y ys ihy =>
      rw [List.map_cons, List.map_cons, sumLengths, sumLengths, List.filter_cons]
      by_cases hfy : f a = y
      · simp only [hfy, decide_true, ↓reduceIte, List.length_cons]
        have hge : sumLengths (ys.map (fun y' => (a :: xs).filter (fun z => decide (f z = y')))) ≥
                   sumLengths (ys.map (fun y' => xs.filter (fun z => decide (f z = y')))) := by
          clear hfa hfy ihy
          induction ys with
          | nil => simp [sumLengths]
          | cons y' ys' ihy' =>
            rw [List.map_cons, List.map_cons, sumLengths, sumLengths, List.filter_cons]
            by_cases h' : f a = y'
            · simp only [h', decide_true, ↓reduceIte, List.length_cons]; omega
            · simp only [decide_eq_false h', Bool.false_eq_true, ↓reduceIte]; omega
        omega
      · have hfa' : f a ∈ ys := by
          rcases List.mem_cons.mp hfa with rfl | hmem
          · exact absurd rfl hfy
          · exact hmem
        simp only [decide_eq_false hfy, Bool.false_eq_true, ↓reduceIte]
        have hsub := ihy hfa'
        omega

/-! ## Section 2: Exhaustive BitVec Enumeration -/

def allBitVec (n : Nat) : List (BitVec n) :=
  (List.range (2 ^ n)).map (BitVec.ofNat n)

theorem allBitVec_length (n : Nat) : (allBitVec n).length = 2 ^ n := by
  simp [allBitVec]

theorem mem_allBitVec {n : Nat} (x : BitVec n) : x ∈ allBitVec n := by
  simp only [allBitVec, List.mem_map, List.mem_range]
  refine ⟨x.toNat, x.isLt, ?_⟩
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt x.isLt

theorem allBitVec_nodup (n : Nat) : (allBitVec n).Nodup := by
  rw [allBitVec]
  refine nodup_map_on ?_ List.nodup_range
  intro i hi j hj heq
  have hi' : i < 2 ^ n := List.mem_range.mp hi
  have hj' : j < 2 ^ n := List.mem_range.mp hj
  have h1 := congrArg BitVec.toNat heq
  simp only [BitVec.toNat_ofNat] at h1
  rw [Nat.mod_eq_of_lt hi', Nat.mod_eq_of_lt hj'] at h1
  exact h1

def allPairs (s : Nat) : List (BitVec s × BitVec s) :=
  (allBitVec s).flatMap (fun r => (allBitVec s).map (fun x => (r, x)))

theorem length_flatMap_const {α β : Type} (l : List α) (f : α → List β) (k : Nat)
    (h : ∀ a, a ∈ l → (f a).length = k) :
    (l.flatMap f).length = l.length * k := by
  induction l with
  | nil => simp
  | cons a xs ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons, Nat.add_mul, Nat.one_mul]
    rw [h a List.mem_cons_self, ih (fun z hz => h z (List.mem_cons_of_mem a hz))]
    omega

theorem allPairs_length (s : Nat) : (allPairs s).length = 2 ^ (s + s) := by
  rw [allPairs, length_flatMap_const (allBitVec s) _ (2 ^ s)]
  · rw [allBitVec_length, Nat.pow_add]
  · intro r _
    rw [List.length_map, allBitVec_length]

theorem mem_allPairs {s : Nat} (p : BitVec s × BitVec s) : p ∈ allPairs s := by
  rw [allPairs, List.mem_flatMap]
  refine ⟨p.1, mem_allBitVec p.1, ?_⟩
  rw [List.mem_map]
  exact ⟨p.2, mem_allBitVec p.2, rfl⟩

theorem nodup_append {α : Type} {l1 l2 : List α}
    (h1 : l1.Nodup) (h2 : l2.Nodup) (hdisj : ∀ x, x ∈ l1 → x ∉ l2) :
    (l1 ++ l2).Nodup := by
  induction l1 with
  | nil => simpa using h2
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp h1
    rw [List.cons_append, List.nodup_cons]
    refine ⟨?_, ih hcons.2 (fun x hx => hdisj x (List.mem_cons_of_mem a hx))⟩
    intro hmem
    rcases List.mem_append.mp hmem with hx | hx
    · exact hcons.1 hx
    · exact hdisj a List.mem_cons_self hx

theorem allPairs_nodup (s : Nat) : (allPairs s).Nodup := by
  rw [allPairs]
  suffices h : ∀ l : List (BitVec s), l.Nodup →
      (l.flatMap (fun r => (allBitVec s).map (fun x => (r, x)))).Nodup by
    exact h (allBitVec s) (allBitVec_nodup s)
  intro l hnd
  induction l with
  | nil => simp
  | cons r rs ih =>
    have hcons := List.nodup_cons.mp hnd
    rw [List.flatMap_cons]
    refine nodup_append ?_ (ih hcons.2) ?_
    · refine nodup_map_on ?_ (allBitVec_nodup s)
      intro x1 _ x2 _ heq
      exact (Prod.mk.inj heq).2
    · intro p hp1 hp2
      rcases List.mem_map.mp hp1 with ⟨x1, _, rfl⟩
      rcases List.mem_flatMap.mp hp2 with ⟨r', hr', hp2'⟩
      rcases List.mem_map.mp hp2' with ⟨x2, _, hx2⟩
      have hrr : r' = r := congrArg Prod.fst hx2
      subst hrr
      exact hcons.1 hr'

/-! ## Section 3: GF(2) Linear Span, Independence, and Iterated Finite Differences -/

inductive InSpan {s : Nat} : List (BitVec s) → BitVec s → Prop
  | nil : InSpan [] (0#s)
  | skip {v vs w} : InSpan vs w → InSpan (v :: vs) w
  | take {v vs w} : InSpan vs w → InSpan (v :: vs) (v ^^^ w)

inductive LinIndep {s : Nat} : List (BitVec s) → Prop
  | nil : LinIndep []
  | cons {v vs} : ¬ InSpan vs v → LinIndep vs → LinIndep (v :: vs)

theorem inSpan_zero {s : Nat} (vs : List (BitVec s)) : InSpan vs (0#s) := by
  induction vs with
  | nil => exact InSpan.nil
  | cons v vs ih => exact InSpan.skip ih

theorem inSpan_xor {s : Nat} {vs : List (BitVec s)} {a b : BitVec s}
    (ha : InSpan vs a) (hb : InSpan vs b) : InSpan vs (a ^^^ b) := by
  induction ha generalizing b with
  | nil =>
    cases hb
    simp [InSpan.nil]
  | @skip v vs w hw ih =>
    cases hb with
    | @skip _ _ w' hw' => exact InSpan.skip (ih hw')
    | @take _ _ w' hw' =>
      have hstep := InSpan.take (v := v) (ih hw')
      have heq : v ^^^ (w ^^^ w') = w ^^^ (v ^^^ w') := by
        rw [← BitVec.xor_assoc, BitVec.xor_comm v w, BitVec.xor_assoc]
      rw [heq] at hstep
      exact hstep
  | @take v vs w hw ih =>
    cases hb with
    | @skip _ _ w' hw' =>
      have hstep := InSpan.take (v := v) (ih hw')
      rw [← BitVec.xor_assoc] at hstep
      exact hstep
    | @take _ _ w' hw' =>
      have hstep := InSpan.skip (v := v) (ih hw')
      have heq : (v ^^^ w) ^^^ (v ^^^ w') = w ^^^ w' := by
        rw [BitVec.xor_assoc, ← BitVec.xor_assoc w v w', BitVec.xor_comm w v,
            BitVec.xor_assoc v w w', ← BitVec.xor_assoc v v (w ^^^ w'), BitVec.xor_self,
            BitVec.zero_xor]
      rw [heq]
      exact hstep

def spanList {s : Nat} : List (BitVec s) → List (BitVec s)
  | [] => [0#s]
  | v :: vs => spanList vs ++ (spanList vs).map (fun w => v ^^^ w)

theorem spanList_length {s : Nat} (vs : List (BitVec s)) :
    (spanList vs).length = 2 ^ vs.length := by
  induction vs with
  | nil => simp [spanList]
  | cons v vs ih =>
    simp only [spanList, List.length_append, List.length_map, List.length_cons, ih, Nat.pow_succ]
    omega

theorem mem_spanList_iff {s : Nat} (vs : List (BitVec s)) (w : BitVec s) :
    w ∈ spanList vs ↔ InSpan vs w := by
  induction vs generalizing w with
  | nil =>
    constructor
    · intro h
      simp only [spanList, List.mem_singleton] at h
      subst h
      exact InSpan.nil
    · intro h
      cases h
      simp [spanList]
  | cons v vs ih =>
    simp only [spanList, List.mem_append, List.mem_map]
    constructor
    · rintro (h | ⟨u, hu, rfl⟩)
      · exact InSpan.skip ((ih w).mp h)
      · exact InSpan.take ((ih u).mp hu)
    · intro h
      cases h with
      | skip hw => exact Or.inl ((ih w).mpr hw)
      | take hu => exact Or.inr ⟨_, (ih _).mpr hu, rfl⟩

theorem exists_not_inSpan_of_length_lt {s : Nat} (vs : List (BitVec s)) (hlt : vs.length < s) :
    ∃ w : BitVec s, ¬ InSpan vs w := by
  have hlen : (spanList vs).length < (allBitVec s).length := by
    rw [spanList_length, allBitVec_length]
    exact Nat.pow_lt_pow_right (by omega) hlt
  rcases exists_not_mem_of_length_lt (allBitVec_nodup s) hlen with ⟨w, _, hnotin⟩
  exact ⟨w, fun h => hnotin ((mem_spanList_iff vs w).mpr h)⟩

/-! ## Section 4: Finite Differences and Exact Non-Constancy of AND_s -/

def delta {n : Nat} (v : BitVec n) (f : BitVec n → Bool) (z : BitVec n) : Bool :=
  xor (f z) (f (z ^^^ v))

def iterDelta {n : Nat} : List (BitVec n) → (BitVec n → Bool) → (BitVec n → Bool)
  | [], f => f
  | v :: vs, f => delta v (iterDelta vs f)

def andVec {s : Nat} (x : BitVec s) : Bool :=
  x == BitVec.allOnes s

theorem inSpan_nil_iff {s : Nat} (u : BitVec s) : InSpan [] u ↔ u = 0#s := by
  constructor
  · intro h
    cases h
    rfl
  · intro h
    subst h
    exact InSpan.nil

theorem inSpan_cons_iff {s : Nat} (v : BitVec s) (vs : List (BitVec s)) (u : BitVec s) :
    InSpan (v :: vs) u ↔ InSpan vs u ∨ InSpan vs (v ^^^ u) := by
  constructor
  · intro h
    cases h with
    | skip hw => exact Or.inl hw
    | @take _ _ w hw =>
      right
      have heq : v ^^^ (v ^^^ w) = w := by
        rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
      rw [heq]
      exact hw
  · rintro (h | h)
    · exact InSpan.skip h
    · have hstep := InSpan.take (v := v) h
      have heq : v ^^^ (v ^^^ u) = u := by
        rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
      rw [heq] at hstep
      exact hstep

theorem iterDelta_eq_iff_inSpan {s : Nat} (xs : List (BitVec s)) (hli : LinIndep xs)
    (t : BitVec s) :
    ∀ z : BitVec s, iterDelta xs (fun x => x == t) z = true ↔ InSpan xs (z ^^^ t) := by
  induction hli with
  | nil =>
    intro z
    simp only [iterDelta, beq_iff_eq, inSpan_nil_iff]
    constructor
    · intro h
      subst h
      exact BitVec.xor_self
    · intro h
      have h1 : (z ^^^ t) ^^^ t = (0#s) ^^^ t := congrArg (· ^^^ t) h
      rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero, BitVec.zero_xor] at h1
      exact h1
  | @cons v vs hv hvs ih =>
    intro z
    simp only [iterDelta, delta, inSpan_cons_iff]
    have hcomm_vz : v ^^^ (z ^^^ t) = (z ^^^ v) ^^^ t := by
      rw [← BitVec.xor_assoc, BitVec.xor_comm v z]
    rw [hcomm_vz]
    have hdisj : ¬ (InSpan vs (z ^^^ t) ∧ InSpan vs ((z ^^^ v) ^^^ t)) := by
      rintro ⟨h1, h2⟩
      have h3 := inSpan_xor h1 h2
      have heq : (z ^^^ t) ^^^ ((z ^^^ v) ^^^ t) = v := by
        rw [BitVec.xor_comm (z ^^^ v) t, ← BitVec.xor_assoc (z ^^^ t) t (z ^^^ v),
            BitVec.xor_assoc z t t, BitVec.xor_self, BitVec.xor_zero,
            ← BitVec.xor_assoc z z v, BitVec.xor_self, BitVec.zero_xor]
      rw [heq] at h3
      exact hv h3
    have hz1 := ih z
    have hz2 := ih (z ^^^ v)
    cases b1 : iterDelta vs (fun x => x == t) z <;>
      cases b2 : iterDelta vs (fun x => x == t) (z ^^^ v)
    · simp only [Bool.xor_false, Bool.false_eq_true, false_iff]
      rintro (h1 | h2)
      · have := hz1.mpr h1; rw [b1] at this; cases this
      · have := hz2.mpr h2; rw [b2] at this; cases this
    · simp only [Bool.false_xor, true_iff]
      exact Or.inr (hz2.mp b2)
    · simp only [Bool.xor_false, true_iff]
      exact Or.inl (hz1.mp b1)
    · exact absurd ⟨hz1.mp b1, hz2.mp b2⟩ hdisj

theorem iterDelta_andVec_allOnes {s : Nat} (xs : List (BitVec s)) (hli : LinIndep xs) :
    iterDelta xs andVec (BitVec.allOnes s) = true := by
  change iterDelta xs (fun x => x == BitVec.allOnes s) (BitVec.allOnes s) = true
  exact (iterDelta_eq_iff_inSpan xs hli (BitVec.allOnes s) (BitVec.allOnes s)).mpr
    (by rw [BitVec.xor_self]; exact inSpan_zero xs)

theorem iterDelta_andVec_not_inSpan {s : Nat} (xs : List (BitVec s)) (hli : LinIndep xs)
    {w : BitVec s} (hw : ¬ InSpan xs w) :
    iterDelta xs andVec (BitVec.allOnes s ^^^ w) = false := by
  cases hval : iterDelta xs andVec (BitVec.allOnes s ^^^ w)
  · rfl
  · exfalso
    have hval' : iterDelta xs (fun x => x == BitVec.allOnes s) (BitVec.allOnes s ^^^ w) = true := hval
    have hin := (iterDelta_eq_iff_inSpan xs hli (BitVec.allOnes s) (BitVec.allOnes s ^^^ w)).mp hval'
    have heq : (BitVec.allOnes s ^^^ w) ^^^ BitVec.allOnes s = w := by
      rw [BitVec.xor_comm (BitVec.allOnes s) w, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
    rw [heq] at hin
    exact hw hin

/-! ## Section 5: Two-Variable Iterated Finite Differences on (r, x) -/

def delta2 {s : Nat} (d : BitVec s × BitVec s)
    (F : BitVec s → BitVec s → Bool) (r x : BitVec s) : Bool :=
  xor (F r x) (F (r ^^^ d.1) (x ^^^ d.2))

def iterDelta2 {s : Nat} :
    List (BitVec s × BitVec s) → (BitVec s → BitVec s → Bool) → (BitVec s → BitVec s → Bool)
  | [], F => F
  | d :: ds, F => delta2 d (iterDelta2 ds F)

theorem iterDelta2_xor {s : Nat} (ds : List (BitVec s × BitVec s))
    (F G : BitVec s → BitVec s → Bool) (r x : BitVec s) :
    iterDelta2 ds (fun r x => xor (F r x) (G r x)) r x =
    xor (iterDelta2 ds F r x) (iterDelta2 ds G r x) := by
  induction ds generalizing r x with
  | nil => rfl
  | cons d ds ih =>
    simp only [iterDelta2, delta2]
    rw [ih r x, ih (r ^^^ d.1) (x ^^^ d.2)]
    cases iterDelta2 ds F r x <;> cases iterDelta2 ds G r x <;>
      cases iterDelta2 ds F (r ^^^ d.1) (x ^^^ d.2) <;>
      cases iterDelta2 ds G (r ^^^ d.1) (x ^^^ d.2) <;> rfl

theorem iterDelta2_const_false {s : Nat} (ds : List (BitVec s × BitVec s)) (r x : BitVec s) :
    iterDelta2 ds (fun _ _ => false) r x = false := by
  induction ds generalizing r x with
  | nil => rfl
  | cons d ds ih =>
    simp only [iterDelta2, delta2, ih, Bool.xor_false]

theorem delta2_of_inv {s : Nat} (d : BitVec s × BitVec s)
    (F : BitVec s → BitVec s → Bool)
    (hinv : ∀ r x, F (r ^^^ d.1) (x ^^^ d.2) = F r x) (r x : BitVec s) :
    delta2 d F r x = false := by
  simp only [delta2, hinv r x, Bool.xor_self]

theorem iterDelta2_preserves_inv {s : Nat} (ds : List (BitVec s × BitVec s))
    (d0 : BitVec s × BitVec s) (F : BitVec s → BitVec s → Bool)
    (hinv : ∀ r x, F (r ^^^ d0.1) (x ^^^ d0.2) = F r x) :
    ∀ r x, iterDelta2 ds F (r ^^^ d0.1) (x ^^^ d0.2) = iterDelta2 ds F r x := by
  induction ds with
  | nil => exact hinv
  | cons d ds ih =>
    intro r x
    simp only [iterDelta2, delta2]
    rw [ih r x]
    have hr : (r ^^^ d0.1) ^^^ d.1 = (r ^^^ d.1) ^^^ d0.1 := by
      rw [BitVec.xor_assoc, BitVec.xor_comm d0.1 d.1, ← BitVec.xor_assoc]
    have hx : (x ^^^ d0.2) ^^^ d.2 = (x ^^^ d.2) ^^^ d0.2 := by
      rw [BitVec.xor_assoc, BitVec.xor_comm d0.2 d.2, ← BitVec.xor_assoc]
    rw [hr, hx, ih (r ^^^ d.1) (x ^^^ d.2)]

theorem iterDelta2_mem_inv {s : Nat} (ds : List (BitVec s × BitVec s))
    (d0 : BitVec s × BitVec s) (hmem : d0 ∈ ds) (F : BitVec s → BitVec s → Bool)
    (hinv : ∀ r x, F (r ^^^ d0.1) (x ^^^ d0.2) = F r x) :
    ∀ r x, iterDelta2 ds F r x = false := by
  induction ds with
  | nil => cases hmem
  | cons d ds ih =>
    intro r x
    simp only [iterDelta2]
    rcases List.mem_cons.mp hmem with rfl | htail
    · exact delta2_of_inv d0 (iterDelta2 ds F) (iterDelta2_preserves_inv ds d0 F hinv) r x
    · have hzero := ih htail
      simp only [delta2, hzero, Bool.xor_false]

theorem iterDelta2_only_r {s : Nat} (ds : List (BitVec s × BitVec s))
    (g : BitVec s → Bool) (r x1 x2 : BitVec s) :
    iterDelta2 ds (fun r _ => g r) r x1 = iterDelta2 ds (fun r _ => g r) r x2 := by
  induction ds generalizing r x1 x2 with
  | nil => rfl
  | cons d ds ih =>
    simp only [iterDelta2, delta2]
    rw [ih r x1 x2, ih (r ^^^ d.1) (x1 ^^^ d.2) (x2 ^^^ d.2)]

theorem iterDelta2_only_x {s : Nat} (ds : List (BitVec s × BitVec s))
    (f : BitVec s → Bool) (r x : BitVec s) :
    iterDelta2 ds (fun _ x => f x) r x = iterDelta (ds.map Prod.snd) f x := by
  induction ds generalizing r x with
  | nil => rfl
  | cons d ds ih =>
    simp only [iterDelta2, List.map_cons, iterDelta, delta2, delta]
    rw [ih r x, ih (r ^^^ d.1) (x ^^^ d.2)]

/-! ## Section 6: Fiber-Counting Kernel Step & Greedy Independent Choice -/

/-- A linear map between BitVec spaces preserves XOR. -/
structure LinearMap (n m : Nat) where
  fn : BitVec n → BitVec m
  map_xor : ∀ u v, fn (u ^^^ v) = fn u ^^^ fn v

/-- Key fiber-counting lemma: if A is injective, B is linear, and xs.length + k < s,
    then ker(A r ^^^ B x) contains a pair (dr, dx) with dx NOT in span(xs). -/
theorem exists_kernel_pair_outside_span {s k : Nat}
    (A B : LinearMap s (s + k))
    (hA_inj : ∀ r1 r2, A.fn r1 = A.fn r2 → r1 = r2)
    (xs : List (BitVec s))
    (hlt : xs.length + k < s) :
    ∃ dr dx : BitVec s, A.fn dr ^^^ B.fn dx = 0#(s + k) ∧ ¬ InSpan xs dx := by
  let F : BitVec s × BitVec s → BitVec (s + k) := fun p => A.fn p.1 ^^^ B.fn p.2
  by_cases hex : ∃ p1 ∈ allPairs s, ∃ p2 ∈ allPairs s,
      F p1 = F p2 ∧ (p1.2 ^^^ p2.2) ∉ spanList xs
  · rcases hex with ⟨⟨r1, x1⟩, _, ⟨r2, x2⟩, _, hFeq, hnotmem⟩
    refine ⟨r1 ^^^ r2, x1 ^^^ x2, ?_, fun hin => hnotmem ((mem_spanList_iff xs _).mpr hin)⟩
    rw [A.map_xor, B.map_xor]
    have h1 : A.fn r1 ^^^ B.fn x1 = A.fn r2 ^^^ B.fn x2 := hFeq
    have hrearr : (A.fn r1 ^^^ A.fn r2) ^^^ (B.fn x1 ^^^ B.fn x2) =
                  (A.fn r1 ^^^ B.fn x1) ^^^ (A.fn r2 ^^^ B.fn x2) := by
      rw [BitVec.xor_assoc (A.fn r1) (A.fn r2), ← BitVec.xor_assoc (A.fn r2) (B.fn x1),
          BitVec.xor_comm (A.fn r2) (B.fn x1), BitVec.xor_assoc (B.fn x1) (A.fn r2),
          ← BitVec.xor_assoc (A.fn r1) (B.fn x1)]
    rw [hrearr, h1, BitVec.xor_self]
  · exfalso
    have hfiber : ∀ y : BitVec (s + k),
        ((allPairs s).filter (fun p => decide (F p = y))).length ≤ 2 ^ xs.length := by
      intro y
      generalize hfib_eq : (allPairs s).filter (fun p => decide (F p = y)) = fib
      cases fib with
      | nil => simp
      | cons p0 rest =>
        have hp0_mem : p0 ∈ (allPairs s).filter (fun p => decide (F p = y)) := by
          rw [hfib_eq]; exact List.mem_cons_self
        have hp0_in : p0 ∈ allPairs s ∧ F p0 = y := by
          have hm := List.mem_filter.mp hp0_mem
          exact ⟨hm.1, of_decide_eq_true hm.2⟩
        let fibL := p0 :: rest
        let proj := fibL.map (fun p => p.2 ^^^ p0.2)
        have hproj_sub : ∀ w, w ∈ proj → w ∈ spanList xs := by
          intro w hw
          rcases List.mem_map.mp hw with ⟨p, hp, rfl⟩
          have hp_f : p ∈ (allPairs s).filter (fun p => decide (F p = y)) := by
            rw [hfib_eq]; exact hp
          have hp_in := List.mem_filter.mp hp_f
          have hFp : F p = y := of_decide_eq_true hp_in.2
          by_cases hmem : (p.2 ^^^ p0.2) ∈ spanList xs
          · exact hmem
          · exfalso
            exact hex ⟨p, hp_in.1, p0, hp0_in.1, hFp.trans hp0_in.2.symm, hmem⟩
        have hfib_nd : fibL.Nodup := by
          change (p0 :: rest).Nodup
          rw [← hfib_eq]
          exact nodup_filter _ (allPairs_nodup s)
        have hproj_nd : proj.Nodup := by
          refine nodup_map_on ?_ hfib_nd
          intro p1 hp1 p2 hp2 heq
          have hp1_f := List.mem_filter.mp (by rw [hfib_eq]; exact hp1)
          have hp2_f := List.mem_filter.mp (by rw [hfib_eq]; exact hp2)
          have hx_eq : p1.2 = p2.2 := by
            have h1 := congrArg (· ^^^ p0.2) heq
            simp only [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero] at h1
            exact h1
          have hF_eq : F p1 = F p2 :=
            (of_decide_eq_true hp1_f.2).trans (of_decide_eq_true hp2_f.2).symm
          have hA_eq : A.fn p1.1 = A.fn p2.1 := by
            have h1 : A.fn p1.1 ^^^ B.fn p1.2 = A.fn p2.1 ^^^ B.fn p2.2 := hF_eq
            rw [hx_eq] at h1
            have h2 := congrArg (· ^^^ B.fn p2.2) h1
            simp only [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero] at h2
            exact h2
          exact Prod.ext (hA_inj p1.1 p2.1 hA_eq) hx_eq
        have hle := nodup_length_le_of_subset hproj_nd hproj_sub
        rw [List.length_map, spanList_length] at hle
        exact hle
    have hcov : ∀ p, p ∈ allPairs s → F p ∈ allBitVec (s + k) :=
      fun p _ => mem_allBitVec (F p)
    have hsum_ge := length_le_sumLengths_fibers (allPairs s) (allBitVec (s + k)) F hcov
    have hsum_le := sumLengths_le_mul
      ((allBitVec (s + k)).map (fun y => (allPairs s).filter (fun p => decide (F p = y))))
      (2 ^ xs.length)
      (by
        intro l hl
        rcases List.mem_map.mp hl with ⟨y, _, rfl⟩
        exact hfiber y)
    rw [allPairs_length] at hsum_ge
    rw [List.length_map, allBitVec_length, ← Nat.pow_add] at hsum_le
    have hpow_le : 2 ^ (s + s) ≤ 2 ^ (s + k + xs.length) := Nat.le_trans hsum_ge hsum_le
    have hpow_lt : 2 ^ (s + k + xs.length) < 2 ^ (s + s) :=
      Nat.pow_lt_pow_right (by omega) (by omega)
    omega

/-- Greedy selection of L linearly independent kernel pairs across L affine steps. -/
theorem exists_independent_kernel_list {s k : Nat}
    (steps : List (LinearMap s (s + k) × LinearMap s (s + k)))
    (hinj : ∀ st, st ∈ steps → ∀ r1 r2, st.1.fn r1 = st.1.fn r2 → r1 = r2)
    (hlen : steps.length + k ≤ s) :
    ∃ ds : List (BitVec s × BitVec s),
      ds.length = steps.length ∧
      LinIndep (ds.map Prod.snd) ∧
      ∀ idx (hidx : idx < steps.length) (hidx2 : idx < ds.length),
        let st := steps[idx]
        let d := ds[idx]
        st.1.fn d.1 ^^^ st.2.fn d.2 = 0#(s + k) := by
  induction steps with
  | nil =>
    exact ⟨[], rfl, LinIndep.nil, fun idx hidx _ => nomatch hidx⟩
  | cons st rest ih =>
    have hrest_inj : ∀ st', st' ∈ rest → ∀ r1 r2, st'.1.fn r1 = st'.1.fn r2 → r1 = r2 :=
      fun st' h => hinj st' (List.mem_cons_of_mem st h)
    have hrest_len : rest.length + k ≤ s := by
      simp only [List.length_cons] at hlen
      omega
    rcases ih hrest_inj hrest_len with ⟨ds, hdslen, hli, hker⟩
    have hlt : (ds.map Prod.snd).length + k < s := by
      rw [List.length_map, hdslen]
      simp only [List.length_cons] at hlen
      omega
    have hst_inj := hinj st List.mem_cons_self
    rcases exists_kernel_pair_outside_span st.1 st.2 hst_inj (ds.map Prod.snd) hlt with
      ⟨dr, dx, hker0, hnotspan⟩
    refine ⟨(dr, dx) :: ds, ?_, ?_, ?_⟩
    · simp [hdslen]
    · simp only [List.map_cons]
      exact LinIndep.cons hnotspan hli
    · intro idx hidx hidx2
      cases idx with
      | zero => exact hker0
      | succ j =>
        exact hker j (Nat.lt_of_succ_lt_succ hidx) (Nat.lt_of_succ_lt_succ hidx2)

/-! ## Section 7: Explicit AGL(s + k, F_2) Catalytic Program Model & Theorem 1 -/

/-- An invertible affine gate U(z) = M z ^^^ c in AGL(n, F_2). -/
structure AffineGate (n : Nat) where
  lin : LinearMap n n
  bias : BitVec n
  inv : LinearMap n n
  left_inv : ∀ z, inv.fn (lin.fn z) = z

theorem AffineGate.lin_injective {n : Nat} (U : AffineGate n) :
    ∀ u v, U.lin.fn u = U.lin.fn v → u = v := by
  intro u v heq
  have h := congrArg U.inv.fn heq
  rw [U.left_inv, U.left_inv] at h
  exact h

def AffineGate.apply {n : Nat} (U : AffineGate n) (z : BitVec n) : BitVec n :=
  U.lin.fn z ^^^ U.bias

/-- Embed an s-bit vector into the low s bits of BitVec (s + k) (clean k bits = 0). -/
def embedLow (s k : Nat) (v : BitVec s) : BitVec (s + k) :=
  BitVec.setWidth (s + k) v

theorem embedLow_xor (s k : Nat) (u v : BitVec s) :
    embedLow s k (u ^^^ v) = embedLow s k u ^^^ embedLow s k v := by
  simp [embedLow, BitVec.setWidth_xor]

theorem embedLow_inj (s k : Nat) (u v : BitVec s)
    (h : embedLow s k u = embedLow s k v) : u = v := by
  apply BitVec.eq_of_toNat_eq
  have h1 := congrArg BitVec.toNat h
  simp only [embedLow, BitVec.toNat_setWidth] at h1
  have hpow : 2 ^ s ≤ 2 ^ (s + k) := Nat.pow_le_pow_right (by omega) (Nat.le_add_right s k)
  rw [Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le u.isLt hpow),
      Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le v.isLt hpow)] at h1
  exact h1

def embedLowMap (s k : Nat) : LinearMap s (s + k) where
  fn := embedLow s k
  map_xor := embedLow_xor s k

def LinearMap.comp {a b c : Nat} (g : LinearMap b c) (f : LinearMap a b) : LinearMap a c where
  fn := fun x => g.fn (f.fn x)
  map_xor := fun u v => by rw [f.map_xor, g.map_xor]

def LinearMap.add {a b : Nat} (f g : LinearMap a b) : LinearMap a b where
  fn := fun x => f.fn x ^^^ g.fn x
  map_xor := fun u v => by
    rw [f.map_xor, g.map_xor]
    rw [BitVec.xor_assoc (f.fn u) (f.fn v), ← BitVec.xor_assoc (f.fn v) (g.fn u),
        BitVec.xor_comm (f.fn v) (g.fn u), BitVec.xor_assoc (g.fn u) (f.fn v),
        ← BitVec.xor_assoc (f.fn u) (g.fn u)]

/-- Execute gates U_0 .. U_L with oracle XORs of x into the low s bits. -/
def runAffineStates {s k : Nat} :
    List (AffineGate (s + k)) → BitVec s → BitVec s → List (BitVec (s + k))
  | [], _, _ => []
  | U0 :: Us, r, x =>
    let rec go (st : BitVec (s + k)) : List (AffineGate (s + k)) → List (BitVec (s + k))
      | [] => [st ^^^ embedLow s k x]
      | U :: rest =>
        let postCall := st ^^^ embedLow s k x
        postCall :: go (U.apply postCall) rest
    go (U0.apply (embedLow s k r)) Us

/-- Exact symbolic linear decomposition (A_j, B_j, c_j) of every post-call state. -/
def affineStateDecomp {s k : Nat} :
    List (AffineGate (s + k)) → List (LinearMap s (s + k) × LinearMap s (s + k) × BitVec (s + k))
  | [] => []
  | U0 :: Us =>
    let rec go (A B : LinearMap s (s + k)) (c : BitVec (s + k)) :
        List (AffineGate (s + k)) →
        List (LinearMap s (s + k) × LinearMap s (s + k) × BitVec (s + k))
      | [] => [(A, B.add (embedLowMap s k), c)]
      | U :: rest =>
        let B' := B.add (embedLowMap s k)
        (A, B', c) :: go (U.lin.comp A) (U.lin.comp B') (U.lin.fn c ^^^ U.bias) rest
    go (U0.lin.comp (embedLowMap s k))
       ⟨fun _ => 0#(s + k), fun _ _ => by simp⟩
       U0.bias Us

theorem xor_rearr4 {n : Nat} (a b c d : BitVec n) :
    (a ^^^ b ^^^ c) ^^^ d = a ^^^ (b ^^^ d) ^^^ c := by
  rw [BitVec.xor_assoc a b c, BitVec.xor_assoc a (b ^^^ c) d,
      BitVec.xor_assoc b c d, BitVec.xor_comm c d,
      ← BitVec.xor_assoc b d c, ← BitVec.xor_assoc a (b ^^^ d) c]

theorem runAffineStates_eq_decomp {s k : Nat}
    (Us : List (AffineGate (s + k))) (r x : BitVec s) :
    runAffineStates Us r x =
    (affineStateDecomp Us).map (fun t => t.1.fn r ^^^ t.2.1.fn x ^^^ t.2.2) := by
  cases Us with
  | nil => rfl
  | cons U0 rest =>
    simp only [runAffineStates, affineStateDecomp]
    suffices hgo : ∀ (gs : List (AffineGate (s + k)))
        (A B : LinearMap s (s + k)) (c : BitVec (s + k)),
        runAffineStates.go x (A.fn r ^^^ B.fn x ^^^ c) gs =
        (affineStateDecomp.go A B c gs).map (fun t => t.1.fn r ^^^ t.2.1.fn x ^^^ t.2.2) by
      let B0 : LinearMap s (s + k) := ⟨fun _ => 0#(s + k), fun _ _ => by simp⟩
      have hinit : U0.apply (embedLow s k r) =
          (U0.lin.comp (embedLowMap s k)).fn r ^^^ B0.fn x ^^^ U0.bias := by
        simp [B0, AffineGate.apply, LinearMap.comp, embedLowMap]
      rw [hinit]
      exact hgo rest (U0.lin.comp (embedLowMap s k)) B0 U0.bias
    intro gs
    induction gs with
    | nil =>
      intro A B c
      simp only [runAffineStates.go, affineStateDecomp.go, List.map_cons, List.map_nil,
                 LinearMap.add, embedLowMap]
      congr 1
      exact xor_rearr4 (A.fn r) (B.fn x) c (embedLow s k x)
    | cons U gs ih =>
      intro A B c
      simp only [runAffineStates.go, affineStateDecomp.go, List.map_cons]
      have hhead : (A.fn r ^^^ B.fn x ^^^ c) ^^^ embedLow s k x =
                   A.fn r ^^^ (B.add (embedLowMap s k)).fn x ^^^ c := by
        simp only [LinearMap.add, embedLowMap]
        exact xor_rearr4 (A.fn r) (B.fn x) c (embedLow s k x)
      have hnext : U.apply ((A.fn r ^^^ B.fn x ^^^ c) ^^^ embedLow s k x) =
                   (U.lin.comp A).fn r ^^^ (U.lin.comp (B.add (embedLowMap s k))).fn x ^^^
                   (U.lin.fn c ^^^ U.bias) := by
        rw [hhead]
        simp only [AffineGate.apply, LinearMap.comp]
        rw [U.lin.map_xor, U.lin.map_xor, BitVec.xor_assoc]
      rw [hnext, ih]
      exact congrArg (· :: _) hhead

theorem affineStateDecomp_length {s k : Nat} (U0 : AffineGate (s + k))
    (rest : List (AffineGate (s + k))) :
    (affineStateDecomp (U0 :: rest)).length = rest.length + 1 := by
  simp only [affineStateDecomp]
  suffices h : ∀ (gs : List (AffineGate (s + k)))
      (A B : LinearMap s (s + k)) (c : BitVec (s + k)),
      (affineStateDecomp.go A B c gs).length = gs.length + 1 by
    exact h rest _ _ _
  intro gs
  induction gs with
  | nil => intro A B c; rfl
  | cons U gs ih =>
    intro A B c
    simp only [affineStateDecomp.go, List.length_cons, ih]

theorem affineStateDecomp_A_injective {s k : Nat} (U0 : AffineGate (s + k))
    (rest : List (AffineGate (s + k))) :
    ∀ t, t ∈ affineStateDecomp (U0 :: rest) → ∀ r1 r2, t.1.fn r1 = t.1.fn r2 → r1 = r2 := by
  simp only [affineStateDecomp]
  suffices h : ∀ (gs : List (AffineGate (s + k)))
      (A B : LinearMap s (s + k)) (c : BitVec (s + k)),
      (∀ r1 r2, A.fn r1 = A.fn r2 → r1 = r2) →
      ∀ t, t ∈ affineStateDecomp.go A B c gs → ∀ r1 r2, t.1.fn r1 = t.1.fn r2 → r1 = r2 by
    apply h rest
    intro r1 r2 heq
    exact embedLow_inj s k r1 r2 (U0.lin_injective _ _ heq)
  intro gs
  induction gs with
  | nil =>
    intro A B c hA t ht
    simp only [affineStateDecomp.go, List.mem_singleton] at ht
    subst ht
    exact hA
  | cons U gs ih =>
    intro A B c hA t ht
    simp only [affineStateDecomp.go, List.mem_cons] at ht
    rcases ht with rfl | htail
    · exact hA
    · apply ih (U.lin.comp A) _ _ _ t htail
      intro r1 r2 heq
      exact hA r1 r2 (U.lin_injective _ _ heq)

/-- XOR-fold of arbitrary Boolean readouts h_0 .. h_{L-1} on intermediate states. -/
def evalReadouts {n : Nat} : List (BitVec n → Bool) → List (BitVec n) → Bool
  | [], _ => false
  | _, [] => false
  | h :: hs, st :: sts => xor (h st) (evalReadouts hs sts)

/-- Complete formal specification of an L-intermediate-step (t = L + 1 call)
    affine AGL(s + k, F_2) whole-block XOR catalytic program computing AND_s(x):
    - U_0, U_1, ..., U_L are affine bijections in AGL(s + k, F_2).
    - There are t = L + 1 oracle calls; the first L post-call states feed arbitrary
      Boolean readouts h_0, ..., h_{L-1}.
    - Pre-call readout g(r) (which also absorbs any post-final-call readout h_t(r)
      since the final restored state depends only on r!) is an arbitrary Boolean function of r.
    - Total XOR output equals AND_s(x) for ALL r, x : BitVec s. -/
structure AffineCatalyticProgram (s k L : Nat) where
  U0 : AffineGate (s + k)
  U_mid : List (AffineGate (s + k))
  h_len : U_mid.length = L
  g : BitVec s → Bool
  readouts : List (BitVec (s + k) → Bool)
  h_readouts_len : readouts.length = L
  computes_and : ∀ r x : BitVec s,
    xor (g r) (evalReadouts readouts ((runAffineStates (U0 :: U_mid) r x).take L)) = andVec x

theorem iterDelta2_evalReadouts_zero {s k : Nat}
    (ds : List (BitVec s × BitVec s))
    (hs : List (BitVec (s + k) → Bool))
    (decomps : List (LinearMap s (s + k) × LinearMap s (s + k) × BitVec (s + k)))
    (hmatch : ∀ t, t ∈ decomps → ∃ d ∈ ds, t.1.fn d.1 ^^^ t.2.1.fn d.2 = 0#(s + k)) :
    ∀ r x : BitVec s,
      iterDelta2 ds
        (fun r x => evalReadouts hs (decomps.map (fun t => t.1.fn r ^^^ t.2.1.fn x ^^^ t.2.2)))
        r x = false := by
  induction hs generalizing decomps with
  | nil =>
    intro r x
    exact iterDelta2_const_false ds r x
  | cons h hs ih =>
    cases decomps with
    | nil =>
      intro r x
      exact iterDelta2_const_false ds r x
    | cons t ts =>
      intro r x
      simp only [List.map_cons, evalReadouts]
      rw [iterDelta2_xor]
      have hhead_zero :
          iterDelta2 ds (fun r x => h (t.1.fn r ^^^ t.2.1.fn x ^^^ t.2.2)) r x = false := by
        rcases hmatch t List.mem_cons_self with ⟨d, hd_mem, hd_ker⟩
        apply iterDelta2_mem_inv ds d hd_mem
        intro r' x'
        congr 1
        rw [t.1.map_xor, t.2.1.map_xor]
        have hrearr :
            (t.1.fn r' ^^^ t.1.fn d.1) ^^^ (t.2.1.fn x' ^^^ t.2.1.fn d.2) ^^^ t.2.2 =
            (t.1.fn r' ^^^ t.2.1.fn x' ^^^ t.2.2) ^^^ (t.1.fn d.1 ^^^ t.2.1.fn d.2) := by
          rw [BitVec.xor_assoc (t.1.fn r') (t.1.fn d.1),
              ← BitVec.xor_assoc (t.1.fn d.1) (t.2.1.fn x'),
              BitVec.xor_comm (t.1.fn d.1) (t.2.1.fn x'),
              BitVec.xor_assoc (t.2.1.fn x') (t.1.fn d.1),
              ← BitVec.xor_assoc (t.1.fn r') (t.2.1.fn x'),
              BitVec.xor_assoc (t.1.fn r' ^^^ t.2.1.fn x') (t.1.fn d.1 ^^^ t.2.1.fn d.2) t.2.2,
              BitVec.xor_comm (t.1.fn d.1 ^^^ t.2.1.fn d.2) t.2.2,
              ← BitVec.xor_assoc (t.1.fn r' ^^^ t.2.1.fn x') t.2.2]
        rw [hrearr, hd_ker, BitVec.xor_zero]
      have htail_zero :
          iterDelta2 ds
            (fun r x => evalReadouts hs (ts.map (fun t' => t'.1.fn r ^^^ t'.2.1.fn x ^^^ t'.2.2)))
            r x = false :=
        ih ts (fun t' ht' => hmatch t' (List.mem_cons_of_mem t ht')) r x
      rw [hhead_zero, htail_zero]
      rfl

/-- **THEOREM 1 (Universal Affine AGL(s + k, F_2) Catalytic Lower Bound):**
    For ALL s, k, L : Nat with L < s and L + k <= s (i.e., t = L + 1 <= s and
    t <= (s - k) + 1), NO affine AGL(s + k, F_2) whole-block XOR catalytic program
    can compute AND_s(x) in t = L + 1 calls.
    Equivalently: every valid affine program with t <= s MUST satisfy t >= (s - k) + 2. -/
theorem theorem1_affine_lower_bound {s k L : Nat}
    (hLs : L < s) (hLk : L + k ≤ s) :
    ¬ Nonempty (AffineCatalyticProgram s k L) := by
  rintro ⟨prog⟩
  let fullDecomp := affineStateDecomp (prog.U0 :: prog.U_mid)
  let decomps := fullDecomp.take L
  have hfull_len : fullDecomp.length = L + 1 := by
    rw [affineStateDecomp_length, prog.h_len]
  have hdec_len : decomps.length = L := by
    simp only [decomps, List.length_take, hfull_len]
    omega
  let steps := decomps.map (fun t => (t.1, t.2.1))
  have hsteps_len : steps.length = L := by
    simp [steps, hdec_len]
  have hsteps_inj : ∀ st, st ∈ steps → ∀ r1 r2, st.1.fn r1 = st.1.fn r2 → r1 = r2 := by
    intro st hst
    rcases List.mem_map.mp hst with ⟨t, ht, rfl⟩
    exact affineStateDecomp_A_injective prog.U0 prog.U_mid t (List.mem_of_mem_take ht)
  rcases exists_independent_kernel_list steps hsteps_inj (by rw [hsteps_len]; exact hLk) with
    ⟨ds, hdslen, hli, hker⟩
  have hmatch : ∀ t, t ∈ decomps → ∃ d ∈ ds, t.1.fn d.1 ^^^ t.2.1.fn d.2 = 0#(s + k) := by
    intro t ht
    rcases List.mem_iff_getElem.mp ht with ⟨idx, hidx, rfl⟩
    have hidx_s : idx < steps.length := by rw [hsteps_len]; omega
    have hidx_d : idx < ds.length := by omega
    refine ⟨ds[idx], List.getElem_mem hidx_d, ?_⟩
    have hk := hker idx hidx_s hidx_d
    simpa [steps] using hk
  have heq_fn : ∀ r x : BitVec s,
      xor (prog.g r)
        (evalReadouts prog.readouts (decomps.map (fun t => t.1.fn r ^^^ t.2.1.fn x ^^^ t.2.2))) =
      andVec x := by
    intro r x
    have hc := prog.computes_and r x
    rw [runAffineStates_eq_decomp] at hc
    rw [← List.map_take] at hc
    exact hc
  have hdelta_eq : ∀ x : BitVec s,
      iterDelta2 ds (fun r _ => prog.g r) (0#s) x =
      iterDelta (ds.map Prod.snd) andVec x := by
    intro x
    have h1 :
        iterDelta2 ds
          (fun r x => xor (prog.g r)
            (evalReadouts prog.readouts (decomps.map (fun t => t.1.fn r ^^^ t.2.1.fn x ^^^ t.2.2))))
          (0#s) x =
        iterDelta2 ds (fun _ x => andVec x) (0#s) x := by
      have hf : (fun r x => xor (prog.g r)
            (evalReadouts prog.readouts (decomps.map (fun t => t.1.fn r ^^^ t.2.1.fn x ^^^ t.2.2)))) =
            (fun _ x => andVec x) := by
        funext r x
        exact heq_fn r x
      rw [hf]
    rw [iterDelta2_xor, iterDelta2_evalReadouts_zero ds prog.readouts decomps hmatch,
        Bool.xor_false, iterDelta2_only_x] at h1
    exact h1
  have hxs_lt : (ds.map Prod.snd).length < s := by
    rw [List.length_map, hdslen, hsteps_len]
    exact hLs
  rcases exists_not_inSpan_of_length_lt (ds.map Prod.snd) hxs_lt with ⟨w, hw⟩
  have htrue := hdelta_eq (BitVec.allOnes s)
  have hfalse := hdelta_eq (BitVec.allOnes s ^^^ w)
  rw [iterDelta_andVec_allOnes _ hli] at htrue
  rw [iterDelta_andVec_not_inSpan _ hli hw] at hfalse
  have hsame := iterDelta2_only_r ds prog.g (0#s) (BitVec.allOnes s) (BitVec.allOnes s ^^^ w)
  rw [htrue, hfalse] at hsame
  exact Bool.noConfusion hsame

/-- Corollary at (s = 6, k = 3, L = 3, i.e., t = 4 calls):
    NO affine AGL(9, F_2) catalytic program can compute AND_6 in t = 4 calls. -/
theorem theorem1_corollary_6_3_t4 : ¬ Nonempty (AffineCatalyticProgram 6 3 3) :=
  theorem1_affine_lower_bound (by omega) (by omega)

/-- Corollary for our entire Theorem 5 infinite family m >= 3:
    s = m * (m - 1), k = m * (m - 2), t = m + 1 (L = m):
    NO affine AGL(s + k, F_2) program can compute AND_s in t = m + 1 calls! -/
theorem theorem1_corollary_infinite_family (m : Nat) (hm : 3 ≤ m) :
    ¬ Nonempty (AffineCatalyticProgram (m * (m - 1)) (m * (m - 2)) m) := by
  apply theorem1_affine_lower_bound
  · have h1 : 2 ≤ m - 1 := by omega
    have h2 : m * 2 ≤ m * (m - 1) := Nat.mul_le_mul_left m h1
    omega
  · have h1 : m * (m - 2) + m = m * (m - 1) := by
      have : m - 1 = (m - 2) + 1 := by omega
      rw [this, Nat.mul_add, Nat.mul_one]
    omega

end Wall3.Theorem1
