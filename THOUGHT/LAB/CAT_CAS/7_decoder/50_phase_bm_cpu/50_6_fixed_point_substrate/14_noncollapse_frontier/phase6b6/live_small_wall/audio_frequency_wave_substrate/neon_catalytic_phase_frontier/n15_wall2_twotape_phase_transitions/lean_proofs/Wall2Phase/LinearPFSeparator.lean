import Wall2Phase.PurePFTreewidth

/-!
  Wall2Phase/LinearPFSeparator.lean

  Zero-Mathlib Lean 4.35.0 formalization of Angle B, Tier 2:
  The static + linear-scan Pippenger-Fischer graph H_PF^{lin}(2^(2k)) (k >= 2)
  under the bit-k balanced partition (A, B).
  Proves:
    1. Shift edges with r > k never cross bit k.
    2. Every crossing shift edge with r <= k hits [2^k, 2^(k+1) - 1] (inside B).
    3. Every crossing linear edge (x, x + 1) satisfies x + 1 = m * 2^k for 1 <= m < 2^k.
    4. Every crossing edge hits S_doc = [2^k, 2^(k+1)-1] U {m*2^k : 3 <= m < 2^k}
       AND hits the strictly B-side separator S_B (Audit Catch 2: even m >= 4 has m*2^k in A,
       while m*2^k - 1 is in B).
    5. Both S_doc and S_B have exact cardinality 2 * 2^k - 3 (via explicit Nodup lists).
-/

namespace Wall2Phase

/-- Bit-k side indicator: true iff vertex x belongs to side B = {x : bit_k(x) = 1}. -/
def inSideB (k x : Nat) : Bool :=
  ((x / 2 ^ k) % 2) == 1

/-- Directed edge predicate (x < y) in H_PF^{lin}(2^(2k)): shift edges plus linear scan path. -/
def linPFEdge (k x y : Nat) : Prop :=
  purePFEdge (2 * k) x y \/ (y = x + 1 /\ y < 2 ^ (2 * k))

/-- Crossing edge between A and B in H_PF^{lin}(2^(2k)). -/
def isCrossing (k x y : Nat) : Prop :=
  linPFEdge k x y /\ inSideB k x != inSideB k y

/-- Document separator set S_doc = [2^k, 2^(k+1) - 1] U {m * 2^k : 3 <= m < 2^k}. -/
def inSepDoc (k v : Nat) : Prop :=
  (2 ^ k <= v /\ v < 2 * 2 ^ k) \/
  (exists m : Nat, 3 <= m /\ m < 2 ^ k /\ v = m * 2 ^ k)

/-- Pure B-side separator set S_B: replaces m * 2^k by m * 2^k - 1 for even m >= 4. -/
def inSepPureB (k v : Nat) : Prop :=
  (2 ^ k <= v /\ v < 2 * 2 ^ k) \/
  (exists m : Nat, 3 <= m /\ m < 2 ^ k /\
    ((m % 2 = 1 /\ v = m * 2 ^ k) \/ (m % 2 = 0 /\ v = m * 2 ^ k - 1)))

/-- Helper: 2^(2k) = 2^k * 2^k. -/
theorem pow2_two_mul (k : Nat) : 2 ^ (2 * k) = 2 ^ k * 2 ^ k := by
  have h : 2 * k = k + k := by omega
  rw [h, Nat.pow_add]

/-- Helper: shift edges with r > k never flip bit k. -/
theorem shift_gt_k_never_crosses (k r x : Nat) (hr : k < r) :
    inSideB k (x + 2 ^ r) = inSideB k x := by
  unfold inSideB
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  have hr_eq : r = k + (r - k) := by omega
  have hpow : 2 ^ r = 2 ^ k * 2 ^ (r - k) := by
    conv => lhs; rw [hr_eq, Nat.pow_add]
  have h2_div : 2 ^ (r - k) = 2 * 2 ^ (r - k - 1) := by
    have h1 : r - k = (r - k - 1) + 1 := by omega
    conv => lhs; rw [h1, Nat.pow_succ]
    omega
  rw [hpow, Nat.add_mul_div_left _ _ hpos, h2_div]
  have hmod : (x / 2 ^ k + 2 * 2 ^ (r - k - 1)) % 2 = (x / 2 ^ k) % 2 := by
    omega
  rw [hmod]

/-- Helper: if x < 2^k then inSideB k x = false. -/
theorem inSideB_of_lt (k x : Nat) (hx : x < 2 ^ k) : inSideB k x = false := by
  unfold inSideB
  have hdiv : x / 2 ^ k = 0 := Nat.div_eq_of_lt hx
  rw [hdiv]
  decide

/-- Helper: if 2^k <= x < 2 * 2^k then inSideB k x = true. -/
theorem inSideB_interval (k x : Nat) (hlo : 2 ^ k <= x) (hhi : x < 2 * 2 ^ k) :
    inSideB k x = true := by
  unfold inSideB
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  have hdiv : x / 2 ^ k = 1 := by
    have h1 : 1 <= x / 2 ^ k := (Nat.le_div_iff_mul_le hpos).mpr (by omega)
    have h2 : x / 2 ^ k < 2 := (Nat.div_lt_iff_lt_mul hpos).mpr (by omega)
    omega
  rw [hdiv]
  decide

/-- Helper: for any m >= 1, (m * 2^k) / 2^k = m. -/
theorem mul_pow2_div (k m : Nat) : (m * 2 ^ k) / 2 ^ k = m :=
  Nat.mul_div_cancel m (Nat.pow_pos (by decide : 0 < 2))

/-- Helper: for any m >= 1, (m * 2^k - 1) / 2^k = m - 1. -/
theorem mul_pow2_sub1_div (k m : Nat) (hm : 1 <= m) :
    (m * 2 ^ k - 1) / 2 ^ k = m - 1 := by
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  have hdecomp : m * 2 ^ k - 1 = (2 ^ k - 1) + (m - 1) * 2 ^ k := by
    have hm1 : m = (m - 1) + 1 := by omega
    conv => lhs; rw [hm1, Nat.add_mul, Nat.one_mul]
    omega
  rw [hdecomp, Nat.add_mul_div_right _ _ hpos]
  have hlt : 2 ^ k - 1 < 2 ^ k := by omega
  rw [Nat.div_eq_of_lt hlt]
  omega

/-- Every crossing shift edge (x, y) in H_PF^{pure}(2^(2k)) has its B-side endpoint
    inside the interval [2^k, 2 * 2^k - 1]. -/
theorem crossing_shift_hits_interval
    (k x y : Nat) (hedge : purePFEdge (2 * k) x y) (hcross : inSideB k x != inSideB k y) :
    (2 ^ k <= x /\ x < 2 * 2 ^ k) \/ (2 ^ k <= y /\ y < 2 * 2 ^ k) := by
  rcases hedge with ⟨_, _, r, _, hx_lt, hy_eq⟩
  by_cases hr_gt : k < r
  · -- Impossible: shift > k never crosses
    rw [hy_eq, shift_gt_k_never_crosses k r x hr_gt] at hcross
    cases h : inSideB k x <;> simp [h] at hcross
  · by_cases hr_eq : r = k
    · subst hr_eq
      have h2r1 : 2 ^ (r + 1) = 2 * 2 ^ r := by rw [Nat.pow_succ]; omega
      by_cases hx_lo : x < 2 ^ r
      · right; omega
      · left; omega
    · -- r < k: x < 2^(r+1) <= 2^k so x in A; y = x + 2^r < 3*2^(k-1) < 2*2^k.
      -- Since crossing, y must be in B, so y >= 2^k!
      have hr_le : r + 1 <= k := by omega
      have h2r1_le : 2 ^ (r + 1) <= 2 ^ k := pow2_mono hr_le
      have hx_in_a : inSideB k x = false := inSideB_of_lt k x (by omega)
      have h2r_le : 2 ^ r <= 2 ^ k := pow2_mono (by omega)
      have hy_lt : y < 2 * 2 ^ k := by omega
      by_cases hy_lo : y < 2 ^ k
      · have hy_in_a : inSideB k y = false := inSideB_of_lt k y hy_lo
        rw [hx_in_a, hy_in_a] at hcross
        contradiction
      · right; omega

/-- Crossing characterization for linear edges (x, x + 1):
    if (x, x + 1) crosses bit k inside [0, 2^(2k) - 1], then x + 1 = m * 2^k for 1 <= m < 2^k. -/
theorem linear_edge_crossing_char
    (k x : Nat) (hy_lt : x + 1 < 2 ^ (2 * k))
    (hcross : inSideB k x != inSideB k (x + 1)) :
    exists m : Nat, 1 <= m /\ m < 2 ^ k /\ x + 1 = m * 2 ^ k := by
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  have hdiv_ne : x / 2 ^ k ≠ (x + 1) / 2 ^ k := by
    intro hq
    unfold inSideB at hcross
    rw [hq] at hcross
    simp at hcross
  have hrem_lt : x % 2 ^ k < 2 ^ k := Nat.mod_lt x hpos
  have hdiv_add : 2 ^ k * (x / 2 ^ k) + x % 2 ^ k = x := Nat.div_add_mod x (2 ^ k)
  have hcomm : 2 ^ k * (x / 2 ^ k) = (x / 2 ^ k) * 2 ^ k := Nat.mul_comm _ _
  have hdecomp : x = x % 2 ^ k + (x / 2 ^ k) * 2 ^ k := by omega
  by_cases hrem : x % 2 ^ k + 1 < 2 ^ k
  · exfalso
    have hq1 : (x + 1) / 2 ^ k = x / 2 ^ k := by
      have hx1 : x + 1 = (x % 2 ^ k + 1) + (x / 2 ^ k) * 2 ^ k := by omega
      rw [hx1, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hrem]
      omega
    exact hdiv_ne hq1.symm
  · refine ⟨x / 2 ^ k + 1, Nat.le_add_left 1 (x / 2 ^ k), ?_, ?_⟩
    · have h2k : 2 ^ (2 * k) = 2 ^ k * 2 ^ k := pow2_two_mul k
      have hxp1 : x + 1 = (x / 2 ^ k + 1) * 2 ^ k := by
        rw [Nat.add_mul, Nat.one_mul]
        omega
      rw [hxp1, h2k] at hy_lt
      exact (Nat.mul_lt_mul_right hpos).mp hy_lt
    · rw [Nat.add_mul, Nat.one_mul]
      omega

/-- Main Theorem A: Every crossing edge in H_PF^{lin}(2^(2k)) hits S_doc. -/
theorem every_crossing_edge_hits_sepDoc
    (k x y : Nat) (hcross : isCrossing k x y) :
    inSepDoc k x \/ inSepDoc k y := by
  rcases hcross with ⟨hedge, hdiff⟩
  rcases hedge with hshift | ⟨hy_eq, hy_lt⟩
  · rcases crossing_shift_hits_interval k x y hshift hdiff with hx_int | hy_int
    · left; exact Or.inl hx_int
    · right; exact Or.inl hy_int
  · subst hy_eq
    rcases linear_edge_crossing_char k x hy_lt hdiff with ⟨m, hm1, hm_lt, hx1_eq⟩
    have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
    by_cases hm_eq1 : m = 1
    · right; left; subst hm_eq1; omega
    · by_cases hm_eq2 : m = 2
      · left; left; subst hm_eq2; omega
      · right; right; exact ⟨m, by omega, hm_lt, hx1_eq⟩

/-- Main Theorem B (Audit Catch 2 sharpened): Every crossing edge in H_PF^{lin}(2^(2k))
    hits the strictly B-side separator S_B. -/
theorem every_crossing_edge_hits_sepPureB
    (k x y : Nat) (hcross : isCrossing k x y) :
    inSepPureB k x \/ inSepPureB k y := by
  rcases hcross with ⟨hedge, hdiff⟩
  rcases hedge with hshift | ⟨hy_eq, hy_lt⟩
  · rcases crossing_shift_hits_interval k x y hshift hdiff with hx_int | hy_int
    · left; exact Or.inl hx_int
    · right; exact Or.inl hy_int
  · subst hy_eq
    rcases linear_edge_crossing_char k x hy_lt hdiff with ⟨m, hm1, hm_lt, hx1_eq⟩
    have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
    by_cases hm_eq1 : m = 1
    · right; left; subst hm_eq1; omega
    · by_cases hm_eq2 : m = 2
      · left; left; subst hm_eq2; omega
      · by_cases hodd : m % 2 = 1
        · right; right; exact ⟨m, by omega, hm_lt, Or.inl ⟨hodd, hx1_eq⟩⟩
        · have heven : m % 2 = 0 := by omega
          left; right; exact ⟨m, by omega, hm_lt, Or.inr ⟨heven, by omega⟩⟩

/-- S_B is strictly contained in side B. -/
theorem sepPureB_subset_B (k v : Nat) (hv : inSepPureB k v) :
    inSideB k v = true := by
  rcases hv with ⟨hlo, hhi⟩ | ⟨m, hm3, _, ⟨hodd, hveq⟩ | ⟨heven, hveq⟩⟩
  · exact inSideB_interval k v hlo hhi
  · subst hveq
    unfold inSideB
    rw [mul_pow2_div k m, hodd]
    decide
  · subst hveq
    unfold inSideB
    rw [mul_pow2_sub1_div k m (by omega)]
    have hmod : (m - 1) % 2 = 1 := by omega
    rw [hmod]
    decide

/-- Audit Catch 2 witness: For k >= 3, vertex 4 * 2^k lies in S_doc but in side A, not B. -/
theorem sepDoc_even_m_in_A (k : Nat) (hk : 3 <= k) :
    inSepDoc k (4 * 2 ^ k) /\ inSideB k (4 * 2 ^ k) = false := by
  constructor
  · right
    refine ⟨4, by omega, ?_, rfl⟩
    have h := pow2_mono hk
    have h8 : 2 ^ 3 = 8 := by decide
    omega
  · unfold inSideB
    rw [mul_pow2_div k 4]
    decide

-- ---------------------------------------------------------------------------
-- Exact Cardinality Proofs: |S_doc| = |S_B| = 2 * 2^k - 3 for k >= 2
-- ---------------------------------------------------------------------------

/-- Explicit list enumeration of S_doc for k >= 2. -/
def sepDocList (k : Nat) : List Nat :=
  (List.range (2 ^ k)).map (fun j => 2 ^ k + j) ++
  (List.range (2 ^ k - 3)).map (fun j => (j + 3) * 2 ^ k)

/-- Explicit list enumeration of S_B for k >= 2. -/
def sepPureBList (k : Nat) : List Nat :=
  (List.range (2 ^ k)).map (fun j => 2 ^ k + j) ++
  (List.range (2 ^ k - 3)).map (fun j =>
    let m := j + 3
    if m % 2 = 1 then m * 2 ^ k else m * 2 ^ k - 1)

theorem sepDocList_length (k : Nat) (hk : 2 <= k) :
    (sepDocList k).length = 2 * 2 ^ k - 3 := by
  unfold sepDocList
  simp only [List.length_append, List.length_map, List.length_range]
  have h4 : 4 <= 2 ^ k := by
    have h := pow2_mono hk
    simpa using h
  omega

theorem sepPureBList_length (k : Nat) (hk : 2 <= k) :
    (sepPureBList k).length = 2 * 2 ^ k - 3 := by
  unfold sepPureBList
  simp only [List.length_append, List.length_map, List.length_range]
  have h4 : 4 <= 2 ^ k := by
    have h := pow2_mono hk
    simpa using h
  omega

/-- Helper: Nodup of a mapped List.range under an injective function. -/
theorem nodup_map_range (n : Nat) (f : Nat -> Nat)
    (hinj : forall a b, a < n -> b < n -> f a = f b -> a = b) :
    ((List.range n).map f).Nodup := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_singleton, List.nodup_append]
    refine ⟨ih (fun a b ha hb h => hinj a b (by omega) (by omega) h), by simp, ?_⟩
    intro x hx y hy hxy
    simp only [List.mem_singleton] at hy
    subst hy
    rw [List.mem_map] at hx
    rcases hx with ⟨a, ha, rfl⟩
    rw [List.mem_range] at ha
    have heq : a = n := hinj a n (by omega) (by omega) hxy
    omega

/-- Helper: Nodup of appending two disjoint Nodup lists. -/
theorem nodup_append_of_disjoint {l1 l2 : List Nat}
    (h1 : l1.Nodup) (h2 : l2.Nodup)
    (hdisj : forall x, x ∈ l1 -> x ∈ l2 -> False) :
    (l1 ++ l2).Nodup := by
  rw [List.nodup_append]
  refine ⟨h1, h2, ?_⟩
  intro x hx y hy hxy
  subst hxy
  exact hdisj x hx hy

theorem sepDocList_nodup (k : Nat) : (sepDocList k).Nodup := by
  unfold sepDocList
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  apply nodup_append_of_disjoint
  · apply nodup_map_range
    intro a b _ _ h; omega
  · apply nodup_map_range
    intro a b _ _ h
    have hmul : a + 3 = b + 3 := (Nat.mul_right_cancel hpos h)
    omega
  · intro x hx1 hx2
    rw [List.mem_map] at hx1 hx2
    rcases hx1 with ⟨j1, hj1, rfl⟩
    rcases hx2 with ⟨j2, _, heq⟩
    rw [List.mem_range] at hj1
    have hge : 3 * 2 ^ k <= (j2 + 3) * 2 ^ k := Nat.mul_le_mul_right (2 ^ k) (by omega)
    omega

theorem sepPureBList_nodup (k : Nat) (hk : 2 <= k) : (sepPureBList k).Nodup := by
  unfold sepPureBList
  have h4 : 4 <= 2 ^ k := by
    have h := pow2_mono hk
    simpa using h
  apply nodup_append_of_disjoint
  · apply nodup_map_range
    intro a b _ _ h; omega
  · apply nodup_map_range
    intro a b _ _ h
    -- Compare via division by 2^k, or directly mod 2^k:
    -- odd m gives m * 2^k (mod 2^k = 0); even m gives m * 2^k - 1 (mod 2^k = 2^k - 1 >= 3 != 0).
    have hpos : 0 < 2 ^ k := by omega
    by_cases ha : (a + 3) % 2 = 1 <;> by_cases hb : (b + 3) % 2 = 1 <;> simp [ha, hb] at h
    · have hmul : a + 3 = b + 3 := Nat.mul_right_cancel hpos h
      omega
    · have h1 := congrArg (fun t => t % 2 ^ k) h
      have hm1 : ((a + 3) * 2 ^ k) % 2 ^ k = 0 := Nat.mul_mod_left (a + 3) (2 ^ k)
      have hdecomp : (b + 3) * 2 ^ k - 1 = (2 ^ k - 1) + (b + 2) * 2 ^ k := by
        have : b + 3 = (b + 2) + 1 := by omega
        conv => lhs; rw [this, Nat.add_mul, Nat.one_mul]
        omega
      have hm2 : ((b + 3) * 2 ^ k - 1) % 2 ^ k = 2 ^ k - 1 := by
        rw [hdecomp, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
      omega
    · have h1 := congrArg (fun t => t % 2 ^ k) h
      have hm2 : ((b + 3) * 2 ^ k) % 2 ^ k = 0 := Nat.mul_mod_left (b + 3) (2 ^ k)
      have hdecomp : (a + 3) * 2 ^ k - 1 = (2 ^ k - 1) + (a + 2) * 2 ^ k := by
        have : a + 3 = (a + 2) + 1 := by omega
        conv => lhs; rw [this, Nat.add_mul, Nat.one_mul]
        omega
      have hm1 : ((a + 3) * 2 ^ k - 1) % 2 ^ k = 2 ^ k - 1 := by
        rw [hdecomp, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
      omega
    · have ha_pos : 1 <= (a + 3) * 2 ^ k := Nat.mul_pos (by omega) hpos
      have hb_pos : 1 <= (b + 3) * 2 ^ k := Nat.mul_pos (by omega) hpos
      have h1 : (a + 3) * 2 ^ k = (b + 3) * 2 ^ k := by omega
      have hmul : a + 3 = b + 3 := Nat.mul_right_cancel hpos h1
      omega
  · intro x hx1 hx2
    rw [List.mem_map] at hx1 hx2
    rcases hx1 with ⟨j1, hj1, rfl⟩
    rcases hx2 with ⟨j2, _, heq⟩
    rw [List.mem_range] at hj1
    have hge : 3 * 2 ^ k <= (j2 + 3) * 2 ^ k := Nat.mul_le_mul_right (2 ^ k) (by omega)
    by_cases hodd : (j2 + 3) % 2 = 1 <;> simp [hodd] at heq <;> omega

theorem mem_sepDocList_iff (k v : Nat) :
    v ∈ sepDocList k <-> inSepDoc k v := by
  unfold sepDocList inSepDoc
  simp only [List.mem_append, List.mem_map, List.mem_range]
  constructor
  · rintro (⟨j, hj, rfl⟩ | ⟨j, hj, rfl⟩)
    · left; omega
    · right; exact ⟨j + 3, by omega, by omega, rfl⟩
  · rintro (⟨hlo, hhi⟩ | ⟨m, hm3, hmlt, rfl⟩)
    · left; exact ⟨v - 2 ^ k, by omega, by omega⟩
    · right; exact ⟨m - 3, by omega, congrArg (fun t => t * 2 ^ k) (by omega)⟩

theorem mem_sepPureBList_iff (k v : Nat) :
    v ∈ sepPureBList k <-> inSepPureB k v := by
  unfold sepPureBList inSepPureB
  simp only [List.mem_append, List.mem_map, List.mem_range]
  constructor
  · rintro (⟨j, hj, rfl⟩ | ⟨j, hj, rfl⟩)
    · left; omega
    · right
      refine ⟨j + 3, by omega, by omega, ?_⟩
      by_cases hodd : (j + 3) % 2 = 1
      · left; simp [hodd]
      · right; simp [hodd]; omega
  · rintro (⟨hlo, hhi⟩ | ⟨m, hm3, hmlt, ⟨hodd, rfl⟩ | ⟨heven, rfl⟩⟩)
    · left; exact ⟨v - 2 ^ k, by omega, by omega⟩
    · right
      refine ⟨m - 3, by omega, ?_⟩
      have hm_eq : m - 3 + 3 = m := by omega
      simp [hm_eq, hodd]
    · right
      refine ⟨m - 3, by omega, ?_⟩
      have hm_eq : m - 3 + 3 = m := by omega
      simp [hm_eq, heven]

end Wall2Phase
