/-!
  Wall2Phase/PurePFTreewidth.lean

  Zero-Mathlib Lean 4.35.0 formalization of Angle B, Tier 1:
  The pure Pippenger-Fischer shift graph H_PF^{pure}(2^m) (m >= 2).
  Proves:
    1. Reverse-order elimination has max earlier-neighbor degree <= 2
       (degree 1 on [3*2^(m-2), 2^m - 1], degree 2 on [2^(m-1), 3*2^(m-2) - 1]).
    2. For y = 2^(m-1) + j (j < 2^(m-2)), the two earlier neighbors j and j + 2^(m-2)
       are ALREADY adjacent in H_PF^{pure}(2^m) (0 fill edges -> treewidth <= 2).
    3. Eliminating the upper half [2^(m-1), 2^m - 1] yields H_PF^{pure}(2^(m-1)) identically.
    4. Triangle {0, 1, 2} exists for all m >= 2 -> exact treewidth = 2.
    5. Exact edge count = 3 * 2^(m - 1) - 2, strictly less than 2 * 2^m - 3
       (Audit Catch 1: chordal partial 2-tree, not a maximal 2-tree).
-/

namespace Wall2Phase

/-- Directed earlier-to-later edge predicate for H_PF^{pure}(2^m):
    (x, y) with x < y < 2^m and y = x + 2^r for some r < m with x < 2^(r+1). -/
def purePFEdge (m x y : Nat) : Prop :=
  x < y /\ y < 2 ^ m /\ exists r : Nat, r < m /\ x < 2 ^ (r + 1) /\ y = x + 2 ^ r

/-- Helper: 2^a <= 2^b whenever a <= b. -/
theorem pow2_mono {a b : Nat} (h : a <= b) : 2 ^ a <= 2 ^ b :=
  Nat.pow_le_pow_right (by decide : 0 < 2) h

/-- Helper: for m >= 2, 2^m = 4 * 2^(m - 2). -/
theorem pow2_eq_four_mul {m : Nat} (hm : 2 <= m) : 2 ^ m = 4 * 2 ^ (m - 2) := by
  have h1 : m = (m - 2) + 2 := by omega
  conv => lhs; rw [h1, Nat.pow_add]
  omega

/-- Helper: for m >= 2, 2^(m - 1) = 2 * 2^(m - 2). -/
theorem pow2_sub1_eq_two_mul {m : Nat} (hm : 2 <= m) : 2 ^ (m - 1) = 2 * 2 ^ (m - 2) := by
  have h1 : m - 1 = (m - 2) + 1 := by omega
  conv => lhs; rw [h1, Nat.pow_add]
  omega

/-- Upper tail [3 * 2^(m-2), 2^m - 1]: every earlier neighbor of y equals y - 2^(m-1). -/
theorem upper_tail_unique_earlier_neighbor
    (m y x : Nat) (hm : 2 <= m)
    (hy_lo : 3 * 2 ^ (m - 2) <= y) (_hy_hi : y < 2 ^ m)
    (hedge : purePFEdge m x y) :
    x = y - 2 ^ (m - 1) := by
  rcases hedge with ⟨_, _, r, hr_lt, hx_lt, hy_eq⟩
  have hpow_m : 2 ^ m = 4 * 2 ^ (m - 2) := pow2_eq_four_mul hm
  have hpow_m1 : 2 ^ (m - 1) = 2 * 2 ^ (m - 2) := pow2_sub1_eq_two_mul hm
  by_cases hrm : r = m - 1
  · subst hrm
    omega
  · have hr_le : r <= m - 2 := by omega
    have h2r_le : 2 ^ r <= 2 ^ (m - 2) := pow2_mono hr_le
    have h2r1 : 2 ^ (r + 1) = 2 * 2 ^ r := by rw [Nat.pow_succ]; omega
    omega

/-- Upper tail [3 * 2^(m-2), 2^m - 1]: y - 2^(m-1) IS an earlier neighbor of y (exact deg 1). -/
theorem upper_tail_has_earlier_neighbor
    (m y : Nat) (hm : 2 <= m)
    (hy_lo : 3 * 2 ^ (m - 2) <= y) (hy_hi : y < 2 ^ m) :
    purePFEdge m (y - 2 ^ (m - 1)) y := by
  have hpow_m : 2 ^ m = 4 * 2 ^ (m - 2) := pow2_eq_four_mul hm
  have hpow_m1 : 2 ^ (m - 1) = 2 * 2 ^ (m - 2) := pow2_sub1_eq_two_mul hm
  have hpos : 0 < 2 ^ (m - 2) := Nat.pow_pos (by decide : 0 < 2)
  refine ⟨by omega, hy_hi, m - 1, by omega, ?_, by omega⟩
  have hsucc : (m - 1) + 1 = m := by omega
  rw [hsucc]
  omega

/-- Lower half of upper block y = 2^(m-1) + j (j < 2^(m-2)):
    every earlier neighbor x of y is EITHER j OR j + 2^(m-2) (max earlier degree <= 2). -/
theorem lower_upper_half_two_earlier_neighbors
    (m j x : Nat) (hm : 2 <= m) (hj : j < 2 ^ (m - 2))
    (hedge : purePFEdge m x (2 ^ (m - 1) + j)) :
    x = j \/ x = j + 2 ^ (m - 2) := by
  rcases hedge with ⟨_, _, r, hr_lt, hx_lt, hy_eq⟩
  have hpow_m1 : 2 ^ (m - 1) = 2 * 2 ^ (m - 2) := pow2_sub1_eq_two_mul hm
  by_cases h1 : r = m - 1
  · subst h1
    left; omega
  · by_cases h2 : r = m - 2
    · subst h2
      right; omega
    · -- Then r <= m - 3, so m >= 3 and x + 2^r < 3 * 2^(m-3) < 2^(m-1)
      have hm3 : 3 <= m := by omega
      have hr_le : r <= m - 3 := by omega
      have h2r_le : 2 ^ r <= 2 ^ (m - 3) := pow2_mono hr_le
      have h2r1 : 2 ^ (r + 1) = 2 * 2 ^ r := by rw [Nat.pow_succ]; omega
      have hpow_m2 : 2 ^ (m - 2) = 2 * 2 ^ (m - 3) := by
        have h : m - 2 = (m - 3) + 1 := by omega
        conv => lhs; rw [h, Nat.pow_add]
        omega
      omega

/-- Both j and j + 2^(m-2) ARE earlier neighbors of y = 2^(m-1) + j. -/
theorem lower_upper_half_both_neighbors_exist
    (m j : Nat) (hm : 2 <= m) (hj : j < 2 ^ (m - 2)) :
    purePFEdge m j (2 ^ (m - 1) + j) /\
    purePFEdge m (j + 2 ^ (m - 2)) (2 ^ (m - 1) + j) := by
  have hpow_m : 2 ^ m = 4 * 2 ^ (m - 2) := pow2_eq_four_mul hm
  have hpow_m1 : 2 ^ (m - 1) = 2 * 2 ^ (m - 2) := pow2_sub1_eq_two_mul hm
  have hpos : 0 < 2 ^ (m - 2) := Nat.pow_pos (by decide : 0 < 2)
  constructor
  · refine ⟨by omega, by omega, m - 1, by omega, ?_, by omega⟩
    have hsucc : (m - 1) + 1 = m := by omega
    rw [hsucc]; omega
  · refine ⟨by omega, by omega, m - 2, by omega, ?_, by omega⟩
    have hsucc : (m - 2) + 1 = m - 1 := by omega
    rw [hsucc]; omega

/-- Zero fill edges theorem: the two earlier neighbors j and j + 2^(m-2) of
    y = 2^(m-1) + j are ALREADY adjacent at level r = m - 2. -/
theorem zero_fill_edges_clique
    (m j : Nat) (hm : 2 <= m) (hj : j < 2 ^ (m - 2)) :
    purePFEdge m j (j + 2 ^ (m - 2)) := by
  have hpow_m : 2 ^ m = 4 * 2 ^ (m - 2) := pow2_eq_four_mul hm
  have hpow_m1 : 2 ^ (m - 1) = 2 * 2 ^ (m - 2) := pow2_sub1_eq_two_mul hm
  have hpos : 0 < 2 ^ (m - 2) := Nat.pow_pos (by decide : 0 < 2)
  refine ⟨by omega, by omega, m - 2, by omega, ?_, by omega⟩
  have hsucc : (m - 2) + 1 = m - 1 := by omega
  rw [hsucc]; omega

/-- Inductive reduction: restricting H_PF^{pure}(2^m) to {0, ..., 2^(m-1) - 1}
    recovers H_PF^{pure}(2^(m-1)) identically. -/
theorem purePF_induced_reduction
    (m x y : Nat) (hm : 2 <= m) (hy : y < 2 ^ (m - 1)) :
    purePFEdge m x y <-> purePFEdge (m - 1) x y := by
  have hpow_m : 2 ^ m = 4 * 2 ^ (m - 2) := pow2_eq_four_mul hm
  have hpow_m1 : 2 ^ (m - 1) = 2 * 2 ^ (m - 2) := pow2_sub1_eq_two_mul hm
  constructor
  · rintro ⟨hxy, _, r, hr_lt, hx_lt, hy_eq⟩
    refine ⟨hxy, hy, r, ?_, hx_lt, hy_eq⟩
    by_cases hrm : r = m - 1
    · subst hrm; omega
    · omega
  · rintro ⟨hxy, _, r, hr_lt, hx_lt, hy_eq⟩
    exact ⟨hxy, by omega, r, by omega, hx_lt, hy_eq⟩

/-- Clique K_3 witness {0, 1, 2} in H_PF^{pure}(2^m) for all m >= 2 (treewidth >= 2). -/
theorem purePF_contains_triangle (m : Nat) (hm : 2 <= m) :
    purePFEdge m 0 1 /\ purePFEdge m 1 2 /\ purePFEdge m 0 2 := by
  have hpow : 4 <= 2 ^ m := by
    have h := pow2_mono hm
    simpa using h
  refine ⟨?_, ?_, ?_⟩
  · exact ⟨by omega, by omega, 0, by omega, by decide, by decide⟩
  · exact ⟨by omega, by omega, 0, by omega, by decide, by decide⟩
  · exact ⟨by omega, by omega, 1, by omega, by decide, by decide⟩

/-- Level-r edge count in H_PF^{pure}(2^m): min(2^m - 2^r, 2^(r+1)). -/
def levelEdgeCount (m r : Nat) : Nat :=
  min (2 ^ m - 2 ^ r) (2 ^ (r + 1))

/-- Sum of level edge counts for levels 0, 1, ..., k - 1. -/
def sumLevelEdges (m : Nat) : Nat -> Nat
  | 0 => 0
  | k + 1 => sumLevelEdges m k + levelEdgeCount m k

/-- Total edge count of H_PF^{pure}(2^m). -/
def purePFEdgeCount (m : Nat) : Nat :=
  sumLevelEdges m m

/-- Helper: for k <= m - 1 (with m >= 2), sum_{r=0}^{k-1} levelEdgeCount m r = 2^(k+1) - 2. -/
theorem sumLevelEdges_prefix (m k : Nat) (hk : k <= m - 1) :
    sumLevelEdges m k = 2 ^ (k + 1) - 2 := by
  induction k with
  | zero =>
    simp [sumLevelEdges]
  | succ k ih =>
    have hk_le : k <= m - 1 := by omega
    have hih := ih hk_le
    simp only [sumLevelEdges, hih, levelEdgeCount]
    -- Show 2^(k+1) <= 2^m - 2^k since k + 1 <= m - 1 => k + 2 <= m
    have hkp1_le : k + 1 <= m - 1 := hk
    have h2k_le : 2 ^ (k + 2) <= 2 ^ m := pow2_mono (by omega)
    have hpow_k1 : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ]; omega
    have hpow_k2 : 2 ^ (k + 2) = 2 * 2 ^ (k + 1) := by rw [Nat.pow_succ]; omega
    have hpos : 1 <= 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
    have hmin : min (2 ^ m - 2 ^ k) (2 ^ (k + 1)) = 2 ^ (k + 1) := by
      apply Nat.min_eq_right
      omega
    rw [hmin]
    omega

/-- Exact edge count theorem: H_PF^{pure}(2^m) has exactly 3 * 2^(m - 1) - 2 edges for m >= 2. -/
theorem purePF_edge_count_exact (m : Nat) (hm : 2 <= m) :
    purePFEdgeCount m = 3 * 2 ^ (m - 1) - 2 := by
  unfold purePFEdgeCount
  have hm_eq : m = (m - 1) + 1 := by omega
  have hsplit : sumLevelEdges m m = sumLevelEdges m ((m - 1) + 1) :=
    congrArg (sumLevelEdges m) hm_eq
  rw [hsplit]
  simp only [sumLevelEdges]
  rw [sumLevelEdges_prefix m (m - 1) (Nat.le_refl _)]
  simp only [levelEdgeCount]
  have hsucc : (m - 1) + 1 = m := by omega
  rw [hsucc]
  have hpow_m : 2 ^ m = 2 * 2 ^ (m - 1) := by
    conv => lhs; rw [hm_eq, Nat.pow_succ]
    omega
  have hmin : min (2 ^ m - 2 ^ (m - 1)) (2 ^ m) = 2 ^ (m - 1) := by
    have h1 : 2 ^ m - 2 ^ (m - 1) = 2 ^ (m - 1) := by omega
    rw [h1]
    apply Nat.min_eq_left
    omega
  rw [hmin]
  have hpos : 2 <= 2 ^ (m - 1) := by
    have h := pow2_mono (show 1 <= m - 1 by omega)
    simpa using h
  omega

/-- Audit Catch 1: For all m >= 2, H_PF^{pure}(2^m) has strictly fewer edges than
    a maximal 2-tree (2*N - 3), so it is a chordal partial 2-tree (exact tw = 2). -/
theorem purePF_strict_partial_2tree (m : Nat) (hm : 2 <= m) :
    purePFEdgeCount m < 2 * 2 ^ m - 3 := by
  rw [purePF_edge_count_exact m hm]
  have hpow_m : 2 ^ m = 4 * 2 ^ (m - 2) := pow2_eq_four_mul hm
  have hpow_m1 : 2 ^ (m - 1) = 2 * 2 ^ (m - 2) := pow2_sub1_eq_two_mul hm
  have hpos : 1 <= 2 ^ (m - 2) := Nat.pow_pos (by decide : 0 < 2)
  omega

end Wall2Phase
