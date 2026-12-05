import NestedFM.FM2

namespace NestedFM

/-- Sum of f i over i : Fin b in a CRing. -/
def finSum {R : Type} [CRing R] {b : Nat} (f : Fin b → R) : R :=
  rsum b (fun i => if h : i < b then f ⟨i, h⟩ else rzero)

theorem finSum_add {R : Type} [CRing R] {b : Nat} (f g : Fin b → R) :
    finSum (fun i => radd (f i) (g i)) = radd (finSum f) (finSum g) := by
  unfold finSum
  rw [← rsum_add]
  apply rsum_congr
  intro i hi
  simp only [hi, dite_true]

theorem finSum_congr {R : Type} [CRing R] {b : Nat} {f g : Fin b → R} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  unfold finSum
  apply rsum_congr
  intro i hi
  simp only [hi, dite_true, h]

/-- Count of `true` bits in a Fin b -> Bool vector (Hamming weight). -/
def hammingWeightGo {b : Nat} (v : Fin b → Bool) : Nat → Nat
  | 0 => 0
  | k + 1 => hammingWeightGo v k + if h : k < b then (if v ⟨k, h⟩ then 1 else 0) else 0

def hammingWeight {b : Nat} (v : Fin b → Bool) : Nat :=
  hammingWeightGo v b

theorem hammingWeightGo_le {b : Nat} (v : Fin b → Bool) (n : Nat) :
    hammingWeightGo v n ≤ n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [hammingWeightGo]
    split
    · split <;> omega
    · omega

theorem hammingWeight_le {b : Nat} (v : Fin b → Bool) : hammingWeight v ≤ b :=
  hammingWeightGo_le v b

theorem hammingWeight_eq_iff_all_true {b : Nat} (v : Fin b → Bool) :
    hammingWeight v = b ↔ ∀ i : Fin b, v i = true := by
  unfold hammingWeight
  have hgen : ∀ n, n ≤ b →
      (hammingWeightGo v n = n ↔ ∀ i : Fin b, i.val < n → v i = true) := by
    intro n
    induction n with
    | zero =>
      intro _
      constructor
      · intro _ i hi; omega
      · intro _; rfl
    | succ k ih =>
      intro hkb
      have hklt : k < b := Nat.lt_of_succ_le hkb
      have hkle : k ≤ b := Nat.le_of_lt hklt
      have hle_k : hammingWeightGo v k ≤ k := hammingWeightGo_le v k
      simp only [hammingWeightGo, hklt, dite_true]
      constructor
      · intro heq i hi
        have hbit : v ⟨k, hklt⟩ = true := by
          cases hv : v ⟨k, hklt⟩
          · simp [hv] at heq; omega
          · rfl
        rw [hbit] at heq
        simp only [ite_true] at heq
        have hgk : hammingWeightGo v k = k := by omega
        by_cases hik : i.val < k
        · exact (ih hkle).mp hgk i hik
        · have hidx : i = ⟨k, hklt⟩ := by
            cases i with
            | mk iv ilt =>
              simp only [Fin.mk.injEq]
              dsimp only at hi hik
              omega
          rw [hidx]
          exact hbit
      · intro hall
        have hbit : v ⟨k, hklt⟩ = true := hall ⟨k, hklt⟩ (Nat.lt_succ_self k)
        have hgk : hammingWeightGo v k = k :=
          (ih hkle).mpr (fun i hi => hall i (Nat.lt_succ_of_lt hi))
        rw [hbit, hgk]
        rfl
  constructor
  · intro heq i
    exact (hgen b (Nat.le_refl b)).mp heq i i.isLt
  · intro hall
    exact (hgen b (Nat.le_refl b)).mpr (fun i _ => hall i)

/-- Exact identity relating finSum of (-1)^{v i} to b - 2 * hammingWeight v in any CRing:
      finSum (fun i => bitSign (v i)) + rnatCast (2 * hammingWeight v) = rnatCast b. -/
theorem finSum_bitSign_add_two_wt {R : Type} [CRing R] {b : Nat} (v : Fin b → Bool) :
    radd (finSum (R := R) (fun i => bitSign (v i))) (rnatCast (2 * hammingWeight v)) = rnatCast b := by
  unfold finSum hammingWeight
  suffices ∀ n, n ≤ b →
      radd (rsum n (fun i => if h : i < b then bitSign (R := R) (v ⟨i, h⟩) else rzero))
           (rnatCast (2 * hammingWeightGo v n)) = rnatCast n from
    this b (Nat.le_refl b)
  intro n
  induction n with
  | zero =>
    intro _
    simp [rsum, hammingWeightGo, rnatCast, rzero_add]
  | succ k ih =>
    intro hkb
    have hklt : k < b := Nat.lt_of_succ_le hkb
    have hkle : k ≤ b := Nat.le_of_lt hklt
    rw [rsum_succ]
    simp only [hammingWeightGo, hklt, dite_true]
    cases hv : v ⟨k, hklt⟩
    · have hbs : bitSign (R := R) false = rone := rfl
      simp only [Nat.add_zero, Bool.false_eq_true, ite_false]
      rw [hbs, radd_assoc, radd_comm (rone : R) _, ← radd_assoc, ih hkle]
      rfl
    · have hbs : bitSign (R := R) true = rneg rone := rfl
      simp only [ite_true]
      rw [hbs]
      have hmul2 : 2 * (hammingWeightGo v k + 1) = 2 * hammingWeightGo v k + 2 := by omega
      rw [hmul2]
      have hcast2 : rnatCast (R := R) (2 * hammingWeightGo v k + 2) =
          radd (radd (rnatCast (2 * hammingWeightGo v k)) rone) rone := rfl
      rw [hcast2]
      calc
        radd (radd (rsum k (fun i => if h : i < b then bitSign (v ⟨i, h⟩) else rzero)) (rneg rone))
             (radd (radd (rnatCast (2 * hammingWeightGo v k)) rone) rone)
            = radd (radd (rsum k (fun i => if h : i < b then bitSign (v ⟨i, h⟩) else rzero))
                         (rnatCast (2 * hammingWeightGo v k)))
                   (radd (radd (rneg rone) rone) rone) := by
              rw [radd_assoc, ← radd_assoc (rneg rone) _ rone,
                  ← radd_assoc (rneg rone) _ rone,
                  radd_comm (rneg rone) (rnatCast (2 * hammingWeightGo v k)),
                  radd_assoc (rnatCast (2 * hammingWeightGo v k)) (rneg rone) rone,
                  radd_assoc (rnatCast (2 * hammingWeightGo v k)) _ rone,
                  ← radd_assoc]
        _ = radd (rnatCast k) (radd rzero rone) := by rw [ih hkle, radd_left_neg]
        _ = radd (rnatCast k) rone := by rw [rzero_add]
        _ = rnatCast (k + 1) := rfl

/-- Exact signed sum Delta(y, z) = sum_i alpha_y[i]*(-1)^{y_i} + sum_i alpha_z[i]*(-1)^{z_i} in ZMod p. -/
def deltaWeighted {b p : Nat} (hp : p > 0)
    (alphaY alphaZ : Fin b → ZMod p hp) (y z : Fin b → Bool) : ZMod p hp :=
  radd (finSum (fun i => rmul (alphaY i) (bitSign (y i))))
       (finSum (fun i => rmul (alphaZ i) (bitSign (z i))))

/-- Core 2-Layer Nested FM for ANY 2-block weighted TC^0 linear form Delta(y, z) mod p.
    Uses EXACTLY (4, 4) simultaneous full-rank block calls to (y, z)!
    Restores r1 and r2 identically, and shifts r3[a-1] by weights[a-1] * hInv^{a * Delta(y,z)}. -/
def fm2TC0Core {b p : Nat} (hp : p > 0) {K : Type} [CRing K]
    (h hInv : K)
    (alphaY alphaZ : Fin b → ZMod p hp)
    (weights : Fin (p - 1) → K)
    (y z : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → ZMod p hp) (r3 : Fin (p - 1) → K) :
    (Fin b → Bool) × (Fin b → ZMod p hp) × (Fin (p - 1) → K) × Nat × Nat :=
  let s0 := (finSum r2).val
  let r3_1 : Fin (p - 1) → K := fun j => rmul (r3 j) (rpow hInv ((j.val + 1) * s0))
  let (r1_a, r2_a, cy1) := fm1VecBinary alphaY y r1 r2
  let (r1_b, r2_b, cz1) := fm1VecBinary alphaZ z r1_a r2_a
  let s1 := (finSum r2_b).val
  let r3_2 : Fin (p - 1) → K := fun j =>
    let val := radd (rmul (r3_1 j) (rpow h ((j.val + 1) * s1))) (weights j)
    rmul val (rpow hInv ((j.val + 1) * s1))
  let negAlphaZ := fun i => rneg (alphaZ i)
  let negAlphaY := fun i => rneg (alphaY i)
  let (r1_c, r2_c, cz2) := fm1VecBinary negAlphaZ z r1_b r2_b
  let (r1_d, r2_d, cy2) := fm1VecBinary negAlphaY y r1_c r2_c
  let s2 := (finSum r2_d).val
  let r3_3 : Fin (p - 1) → K := fun j => rmul (r3_2 j) (rpow h ((j.val + 1) * s2))
  (r1_d, r2_d, r3_3, cy1 + cy2, cz1 + cz2)

/-- Theorem 6 (Core 2-Layer TC^0 FM Exact Cleanliness):
    In EXACTLY (4, 4) block calls to (y, z), restores R1 and R2 identically, and shifts
    each R3[j] (frequency a = j + 1) cleanly by weights[j] * hInv^{(j+1) * Delta(y,z).val}! -/
theorem fm2_tc0_core_exact {b p : Nat} (hp : p > 0) {K : Type} [CRing K]
    {h hInv : K}
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p = rone)
    (alphaY alphaZ : Fin b → ZMod p hp)
    (weights : Fin (p - 1) → K)
    (y z : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → ZMod p hp) (r3 : Fin (p - 1) → K) :
    fm2TC0Core hp h hInv alphaY alphaZ weights y z r1 r2 r3 =
      (r1, r2,
       fun j => radd (r3 j) (rmul (weights j) (rpow hInv ((j.val + 1) * (deltaWeighted hp alphaY alphaZ y z).val))),
       4, 4) := by
  unfold fm2TC0Core
  rw [fm1_vec_binary_exact alphaY y r1 r2]
  dsimp only
  rw [fm1_vec_binary_exact alphaZ z r1 _]
  dsimp only
  rw [fm1_vec_binary_exact (fun i => rneg (alphaZ i)) z r1 _]
  dsimp only
  rw [fm1_vec_binary_exact (fun i => rneg (alphaY i)) y r1 _]
  dsimp only
  have hr2_rest :
      (fun i =>
        radd (radd (radd (radd (r2 i) (rmul (alphaY i) (bitSign (y i))))
                         (rmul (alphaZ i) (bitSign (z i))))
                   (rmul (rneg (alphaZ i)) (bitSign (z i))))
             (rmul (rneg (alphaY i)) (bitSign (y i)))) = r2 := by
    funext i
    rw [neg_mul, neg_mul]
    rw [radd_assoc (radd (r2 i) (rmul (alphaY i) (bitSign (y i)))),
        add_right_neg, add_zero, radd_assoc, add_right_neg, add_zero]
  rw [hr2_rest]
  have hsum_mid :
      finSum (fun i => radd (radd (r2 i) (rmul (alphaY i) (bitSign (y i))))
                            (rmul (alphaZ i) (bitSign (z i)))) =
        radd (finSum r2) (deltaWeighted hp alphaY alphaZ y z) := by
    rw [finSum_add, finSum_add, radd_assoc]
    rfl
  rw [hsum_mid]
  let s0 : Nat := (finSum r2).val
  let dval : Nat := (deltaWeighted hp alphaY alphaZ y z).val
  have hs1 : (radd (finSum r2) (deltaWeighted hp alphaY alphaZ y z)).val = (s0 + dval) % p := rfl
  rw [hs1]
  have hh_ordInv : rpow hInv p = rone := rpow_inv_order hh_inv hh_ord
  have hr3_final :
      (fun j : Fin (p - 1) =>
        rmul
          (rmul
            (radd (rmul (rmul (r3 j) (rpow hInv ((j.val + 1) * s0)))
                        (rpow h ((j.val + 1) * ((s0 + dval) % p))))
                  (weights j))
            (rpow hInv ((j.val + 1) * ((s0 + dval) % p))))
          (rpow h ((j.val + 1) * s0))) =
      (fun j : Fin (p - 1) =>
        radd (r3 j) (rmul (weights j) (rpow hInv ((j.val + 1) * dval)))) := by
    funext j
    let a := j.val + 1
    have ha_mod_h : rpow h (a * ((s0 + dval) % p)) = rmul (rpow h (a * s0)) (rpow h (a * dval)) := by
      rw [Nat.mul_comm a ((s0 + dval) % p), rpow_mul, rpow_mod hh_ord, ← rpow_mul,
          Nat.mul_comm (s0 + dval) a, Nat.mul_add, rpow_add]
    have ha_mod_hInv : rpow hInv (a * ((s0 + dval) % p)) = rmul (rpow hInv (a * s0)) (rpow hInv (a * dval)) := by
      rw [Nat.mul_comm a ((s0 + dval) % p), rpow_mul, rpow_mod hh_ordInv, ← rpow_mul,
          Nat.mul_comm (s0 + dval) a, Nat.mul_add, rpow_add]
    rw [ha_mod_h, ha_mod_hInv]
    have hinner :
        rmul (rmul (r3 j) (rpow hInv (a * s0))) (rmul (rpow h (a * s0)) (rpow h (a * dval))) =
          rmul (r3 j) (rpow h (a * dval)) := by
      rw [rmul_assoc, ← rmul_assoc (rpow hInv (a * s0)) (rpow h (a * s0)) (rpow h (a * dval)),
          rpow_inv_mul' hh_inv, rone_mul]
    rw [hinner]
    rw [rmul_assoc,
        rmul_assoc (rpow hInv (a * s0)) (rpow hInv (a * dval)) (rpow h (a * s0)),
        rmul_comm (rpow hInv (a * dval)) (rpow h (a * s0)),
        ← rmul_assoc (rpow hInv (a * s0)) (rpow h (a * s0)) (rpow hInv (a * dval)),
        rpow_inv_mul' hh_inv, rone_mul]
    rw [right_distrib, rmul_assoc, rpow_inv_mul hh_inv, mul_one]
  rw [hr3_final]

/-- Strictly passive 2-Layer Nested FM program for arbitrary linear combination of Fourier weights
    (w0, weights) over K: total calls (8, 8) independent of b; restores (R1, R2, R3) identically! -/
def fm2TC0Passive {b p : Nat} (hp : p > 0) {K : Type} [CRing K]
    (h hInv : K)
    (alphaY alphaZ : Fin b → ZMod p hp)
    (w0 : K) (weights : Fin (p - 1) → K)
    (y z : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → ZMod p hp) (r3 : Fin (p - 1) → K) (o0 : K) :
    (Fin b → Bool) × (Fin b → ZMod p hp) × (Fin (p - 1) → K) × K × Nat × Nat :=
  let o1 := radd (rsub o0 (finSum r3)) w0
  let (r1_1, r2_1, r3_1, cy1, cz1) := fm2TC0Core hp h hInv alphaY alphaZ weights y z r1 r2 r3
  let o2 := radd o1 (finSum r3_1)
  let negWeights := fun j => rneg (weights j)
  let (r1_2, r2_2, r3_2, cy2, cz2) := fm2TC0Core hp h hInv alphaY alphaZ negWeights y z r1_1 r2_1 r3_1
  (r1_2, r2_2, r3_2, o2, cy1 + cy2, cz1 + cz2)

/-- Generic Passive Sum Formula for fm2TC0Passive. -/
theorem fm2_tc0_passive_general {b p : Nat} (hp : p > 0) {K : Type} [CRing K]
    {h hInv : K}
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p = rone)
    (alphaY alphaZ : Fin b → ZMod p hp)
    (w0 : K) (weights : Fin (p - 1) → K)
    (y z : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → ZMod p hp) (r3 : Fin (p - 1) → K) (o0 : K) :
    fm2TC0Passive hp h hInv alphaY alphaZ w0 weights y z r1 r2 r3 o0 =
      (r1, r2, r3,
       radd o0 (radd w0 (finSum (fun j => rmul (weights j) (rpow hInv ((j.val + 1) * (deltaWeighted hp alphaY alphaZ y z).val))))),
       8, 8) := by
  unfold fm2TC0Passive
  rw [fm2_tc0_core_exact hp hh_inv hh_ord alphaY alphaZ weights y z r1 r2 r3]
  dsimp only
  rw [fm2_tc0_core_exact hp hh_inv hh_ord alphaY alphaZ (fun j => rneg (weights j)) y z r1 r2 _]
  dsimp only
  have hr3_rest :
      (fun j : Fin (p - 1) =>
        radd (radd (r3 j) (rmul (weights j) (rpow hInv ((j.val + 1) * (deltaWeighted hp alphaY alphaZ y z).val))))
             (rmul (rneg (weights j)) (rpow hInv ((j.val + 1) * (deltaWeighted hp alphaY alphaZ y z).val)))) = r3 := by
    funext j
    rw [neg_mul, radd_assoc, add_right_neg, add_zero]
  rw [hr3_rest]
  rw [finSum_add]
  let S := finSum (fun j : Fin (p - 1) =>
    rmul (weights j) (rpow hInv ((j.val + 1) * (deltaWeighted hp alphaY alphaZ y z).val)))
  have ho : radd (radd (rsub o0 (finSum r3)) w0) (radd (finSum r3) S) = radd o0 (radd w0 S) := by
    calc
      radd (radd (rsub o0 (finSum r3)) w0) (radd (finSum r3) S)
          = radd (radd (rsub o0 (finSum r3)) (finSum r3)) (radd w0 S) := by
            rw [radd_assoc, ← radd_assoc w0 (finSum r3) S,
                radd_comm w0 (finSum r3), radd_assoc (finSum r3) w0 S,
                ← radd_assoc]
      _ = radd o0 (radd w0 S) := by rw [sub_add_cancel]
  rw [ho]

/-- Single-residue indicator weights for target residue t mod p. -/
def indicatorWeights {p : Nat} {K : Type} [CRing K] (h pInv : K) (t : Nat) : Fin (p - 1) → K :=
  fun j => rmul pInv (rpow h ((j.val + 1) * t))

/-- Helper: exact Fourier inversion identity for a single target residue t mod p. -/
theorem indicator_fourier_sum {p : Nat} (hp : p > 0) {K : Type} [CRing K]
    (hdom : ∀ a b : K, rmul a b = rzero → a = rzero ∨ b = rzero)
    {h hInv pInv : K}
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p = rone)
    (hprim : ∀ u : Nat, 0 < u → u < p → rpow h u ≠ rone)
    (hpInv : rmul pInv (rnatCast p) = rone)
    (t d : Nat) (hd : d < p) :
    radd pInv (finSum (fun j : Fin (p - 1) =>
        rmul (indicatorWeights (p := p) h pInv t j) (rpow hInv ((j.val + 1) * d)))) =
      if d = t % p then rone else rzero := by
  let u : Nat := modSub p t d
  have hterm : ∀ j : Fin (p - 1),
      rmul (indicatorWeights (p := p) h pInv t j) (rpow hInv ((j.val + 1) * d)) =
        rmul pInv (rpow (rpow h u) (j.val + 1)) := by
    intro j
    unfold indicatorWeights
    rw [rmul_assoc]
    apply congrArg (rmul pInv)
    rw [Nat.mul_comm (j.val + 1) t, rpow_mul,
        Nat.mul_comm (j.val + 1) d, rpow_mul, ← rpow_mul_distrib]
    apply congrArg (fun base => rpow base (j.val + 1))
    have hu_add : (u + d) % p = t % p := by
      show (modSub p t d + d) % p = t % p
      unfold modSub
      rw [Nat.mod_add_mod]
      have hdm : d % p = d := Nat.mod_eq_of_lt hd
      rw [hdm]
      have h1 : t + (p - d) + d = t + p := by omega
      rw [h1, Nat.add_mod_right]
    have hpow_eq : rpow h (u + d) = rpow h t := by
      rw [← rpow_mod hh_ord (u + d), hu_add, rpow_mod hh_ord t]
    rw [← hpow_eq, rpow_add, rmul_assoc, rpow_inv_mul hh_inv, mul_one]
  rw [finSum_congr hterm]
  have hcombine :
      radd pInv (finSum (fun j : Fin (p - 1) => rmul pInv (rpow (rpow h u) (j.val + 1)))) =
        rmul pInv (rsum p (fun a => rpow (rpow h u) a)) := by
    have hp_eq : p = (p - 1) + 1 := by omega
    have hrhs : rmul pInv (rsum p (fun a => rpow (rpow h u) a)) =
        radd pInv (rsum (p - 1) (fun i => rmul pInv (rpow (rpow h u) (i + 1)))) := by
      have h1 : rsum p (fun a => rpow (rpow h u) a) =
          rsum ((p - 1) + 1) (fun a => rpow (rpow h u) a) := congrArg (fun n => rsum n _) hp_eq
      rw [h1, rsum_shift_first, rpow_zero, rleft_distrib, mul_one, rsum_mul_left]
    rw [hrhs]
    apply congrArg (radd pInv)
    unfold finSum
    apply rsum_congr
    intro i hi
    simp only [hi, dite_true]
  rw [hcombine]
  rw [char_orthogonality hdom hp hh_ord hprim u]
  have hiff : u % p = 0 ↔ d = t % p := by
    show (modSub p t d) % p = 0 ↔ d = t % p
    unfold modSub
    have hdm : d % p = d := Nat.mod_eq_of_lt hd
    rw [hdm, Nat.mod_mod]
    constructor
    · intro h0
      have h2 : (t % p + (p - d)) % p = 0 := by
        rw [Nat.mod_add_mod]; exact h0
      have htlt : t % p < p := Nat.mod_lt t hp
      by_cases hle : d ≤ t % p
      · have hsplit : t % p + (p - d) = p + (t % p - d) := by omega
        rw [hsplit, Nat.add_mod_left] at h2
        have hlt2 : t % p - d < p := by omega
        rw [Nat.mod_eq_of_lt hlt2] at h2
        omega
      · have hlt2 : t % p + (p - d) < p := by omega
        rw [Nat.mod_eq_of_lt hlt2] at h2
        omega
    · intro heq
      rw [heq]
      have htlt : t % p < p := Nat.mod_lt t hp
      have hdiv : p * (t / p) + t % p = t := Nat.div_add_mod t p
      have h1 : t + (p - t % p) = p * (t / p + 1) := by
        rw [Nat.mul_succ]; omega
      rw [h1, Nat.mul_mod_right]
  by_cases hdt : d = t % p
  · have hu0 : u % p = 0 := hiff.mpr hdt
    simp only [hu0, hdt, ite_true, hpInv]
  · have hu0 : u % p ≠ 0 := fun h0 => hdt (hiff.mp h0)
    simp only [hu0, hdt, ite_false, mul_zero]

/-- Theorem 7 (Exact Single-Residue Indicator Collapse for ANY Weighted Linear Form). -/
theorem fm2_tc0_exact_indicator {b p : Nat} (hp : p > 0) {K : Type} [CRing K]
    (hdom : ∀ a b : K, rmul a b = rzero → a = rzero ∨ b = rzero)
    {h hInv pInv : K}
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p = rone)
    (hprim : ∀ u : Nat, 0 < u → u < p → rpow h u ≠ rone)
    (hpInv : rmul pInv (rnatCast p) = rone)
    (alphaY alphaZ : Fin b → ZMod p hp) (t : Nat)
    (y z : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → ZMod p hp) (r3 : Fin (p - 1) → K) (o0 : K) :
    fm2TC0Passive hp h hInv alphaY alphaZ pInv (indicatorWeights (p := p) h pInv t) y z r1 r2 r3 o0 =
      (r1, r2, r3,
       radd o0 (if (deltaWeighted hp alphaY alphaZ y z).val = t % p then rone else rzero),
       8, 8) := by
  rw [fm2_tc0_passive_general hp hh_inv hh_ord]
  rw [indicator_fourier_sum hp hdom hh_inv hh_ord hprim hpInv t _ (deltaWeighted hp alphaY alphaZ y z).isLt]

/-- Hamming-weight injectivity for AND_{b,b}:
    When p > 2 * b and p is odd, with alphaY = alphaZ = 1 in ZMod p,
    Delta(y, z).val = (p - (2 * b) % p) % p  <->  (all y i = true) /\ (all z i = true)! -/
theorem delta_unit_eq_and_target_iff {b p : Nat} (hp_gt : p > 2 * b) (hp_odd : p % 2 = 1)
    (y z : Fin b → Bool) :
    let hp : p > 0 := by omega
    let ones : Fin b → ZMod p hp := fun _ => rone
    (deltaWeighted hp ones ones y z).val = (p - (2 * b) % p) % p ↔
      (∀ i : Fin b, y i = true) ∧ (∀ i : Fin b, z i = true) := by
  intro hp ones
  have hwtY : hammingWeight y ≤ b := hammingWeight_le y
  have hwtZ : hammingWeight z ≤ b := hammingWeight_le z
  have hy_eq : radd (finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (y i))))
                    (rnatCast (2 * hammingWeight y)) = rnatCast b := by
    have hc : finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (y i))) =
              finSum (R := ZMod p hp) (fun i => bitSign (y i)) :=
      finSum_congr (fun i => rone_mul _)
    rw [hc]
    exact finSum_bitSign_add_two_wt y
  have hz_eq : radd (finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (z i))))
                    (rnatCast (2 * hammingWeight z)) = rnatCast b := by
    have hc : finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (z i))) =
              finSum (R := ZMod p hp) (fun i => bitSign (z i)) :=
      finSum_congr (fun i => rone_mul _)
    rw [hc]
    exact finSum_bitSign_add_two_wt z
  let D := deltaWeighted hp ones ones y z
  have hsum_eq : (D.val + 2 * (hammingWeight y + hammingWeight z)) % p = (2 * b) % p := by
    have h1 : radd (radd (finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (y i))))
                         (rnatCast (2 * hammingWeight y)))
                   (radd (finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (z i))))
                         (rnatCast (2 * hammingWeight z))) =
              radd (rnatCast (R := ZMod p hp) b) (rnatCast b) := by
      rw [hy_eq, hz_eq]
    have hval := congrArg ZMod.val h1
    change (((finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (y i)))).val +
             (rnatCast (R := ZMod p hp) (2 * hammingWeight y)).val) % p +
            ((finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (z i)))).val +
             (rnatCast (R := ZMod p hp) (2 * hammingWeight z)).val) % p) % p =
           ((rnatCast (R := ZMod p hp) b).val + (rnatCast (R := ZMod p hp) b).val) % p at hval
    simp only [ZMod.val_rnatCast, Nat.mod_add_mod, Nat.add_mod_mod] at hval
    have hDval : D.val = ((finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (y i)))).val +
                          (finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (z i)))).val) % p := rfl
    rw [hDval, Nat.mod_add_mod]
    have hrearr1 :
        (finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (y i)))).val +
        (finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (z i)))).val +
        2 * (hammingWeight y + hammingWeight z) =
        (finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (y i)))).val +
        2 * hammingWeight y +
        ((finSum (R := ZMod p hp) (fun i => rmul rone (bitSign (z i)))).val +
        2 * hammingWeight z) := by omega
    have hrearr2 : b + b = 2 * b := by omega
    rw [hrearr1, hval, hrearr2]
  have h2b_lt : 2 * b < p := hp_gt
  have h2b_mod : (2 * b) % p = 2 * b := Nat.mod_eq_of_lt h2b_lt
  rw [h2b_mod] at hsum_eq ⊢
  constructor
  · intro hD
    rw [hD] at hsum_eq
    let W := hammingWeight y + hammingWeight z
    have hW_le : W ≤ 2 * b := by omega
    have hdiv_p : (2 * (2 * b - W)) % p = 0 := by
      have h1 : ((p - 2 * b) + 2 * W) % p = 2 * b := by
        rw [Nat.mod_add_mod] at hsum_eq
        exact hsum_eq
      have hsum_add : (p - 2 * b) + 2 * W + 2 * (2 * b - W) = p + 2 * b := by omega
      have hmod_both : ((p - 2 * b) + 2 * W + 2 * (2 * b - W)) % p = (p + 2 * b) % p :=
        congrArg (· % p) hsum_add
      rw [Nat.add_mod, h1, Nat.add_mod_left, h2b_mod] at hmod_both
      have hlt_rem : (2 * (2 * b - W)) % p < p := Nat.mod_lt _ hp
      by_cases hsum_lt : 2 * b + (2 * (2 * b - W)) % p < p
      · rw [Nat.mod_eq_of_lt hsum_lt] at hmod_both; omega
      · have hsub_lt : 2 * b + (2 * (2 * b - W)) % p - p < p := by omega
        have hsub_mod : (2 * b + (2 * (2 * b - W)) % p) % p = 2 * b + (2 * (2 * b - W)) % p - p := by
          have heq_p : 2 * b + (2 * (2 * b - W)) % p = (2 * b + (2 * (2 * b - W)) % p - p) + p := by omega
          conv => lhs; rw [heq_p]
          rw [Nat.add_mod_right, Nat.mod_eq_of_lt hsub_lt]
        rw [hsub_mod] at hmod_both
        omega
    have hdiff_zero : 2 * b - W = 0 := by
      have h2lt : 2 * (2 * b - W) < 2 * p := by omega
      have hmul := Nat.div_add_mod (2 * (2 * b - W)) p
      rw [hdiv_p, Nat.add_zero] at hmul
      have hq_lt : (2 * (2 * b - W)) / p < 2 := by
        apply Nat.lt_of_not_le
        intro hge
        have hbig : p * ((2 * (2 * b - W)) / p) ≥ p * 2 := Nat.mul_le_mul_left p hge
        omega
      match hq : (2 * (2 * b - W)) / p with
      | 0 => rw [hq, Nat.mul_zero] at hmul; omega
      | 1 => rw [hq, Nat.mul_one] at hmul; omega
      | k + 2 => omega
    have hWy : hammingWeight y = b := by omega
    have hWz : hammingWeight z = b := by omega
    exact ⟨(hammingWeight_eq_iff_all_true y).mp hWy, (hammingWeight_eq_iff_all_true z).mp hWz⟩
  · rintro ⟨hy_all, hz_all⟩
    have hWy : hammingWeight y = b := (hammingWeight_eq_iff_all_true y).mpr hy_all
    have hWz : hammingWeight z = b := (hammingWeight_eq_iff_all_true z).mpr hz_all
    rw [hWy, hWz] at hsum_eq
    have h4b : 2 * (b + b) = 4 * b := by omega
    rw [h4b] at hsum_eq
    have hDlt : D.val < p := D.isLt
    by_cases hb0 : b = 0
    · subst hb0
      simp only [Nat.mul_zero, Nat.add_zero, Nat.sub_zero, Nat.mod_self] at hsum_eq ⊢
      rw [Nat.mod_eq_of_lt hDlt] at hsum_eq
      exact hsum_eq
    · have hp_sub_lt : p - 2 * b < p := by omega
      rw [Nat.mod_eq_of_lt hp_sub_lt]
      have hsum2 : (D.val + 2 * b) % p = 0 := by
        have hstep : (D.val + 4 * b) % p = ((D.val + 2 * b) + 2 * b) % p := by
          congr 1; omega
        rw [hstep, Nat.add_mod] at hsum_eq
        have hrem_lt : (D.val + 2 * b) % p < p := Nat.mod_lt _ hp
        rw [h2b_mod] at hsum_eq
        by_cases hlt2 : (D.val + 2 * b) % p + 2 * b < p
        · rw [Nat.mod_eq_of_lt hlt2] at hsum_eq; omega
        · have hsub_lt : (D.val + 2 * b) % p + 2 * b - p < p := by omega
          have hsub_mod : ((D.val + 2 * b) % p + 2 * b) % p = (D.val + 2 * b) % p + 2 * b - p := by
            have heq_p : (D.val + 2 * b) % p + 2 * b = ((D.val + 2 * b) % p + 2 * b - p) + p := by omega
            conv => lhs; rw [heq_p]
            rw [Nat.add_mod_right, Nat.mod_eq_of_lt hsub_lt]
          rw [hsub_mod] at hsum_eq
          omega
      have hpos_d2b : 0 < D.val + 2 * b := by omega
      have hlt_2p : D.val + 2 * b < 2 * p := by omega
      have hmul := Nat.div_add_mod (D.val + 2 * b) p
      rw [hsum2, Nat.add_zero] at hmul
      have hq_eq_1 : (D.val + 2 * b) / p = 1 := by
        have hq_lt : (D.val + 2 * b) / p < 2 := by
          apply Nat.lt_of_not_le
          intro hge
          have hbig : p * ((D.val + 2 * b) / p) ≥ p * 2 := Nat.mul_le_mul_left p hge
          omega
        match hq : (D.val + 2 * b) / p with
        | 0 => rw [hq, Nat.mul_zero] at hmul; omega
        | 1 => rfl
        | k + 2 => omega
      rw [hq_eq_1, Nat.mul_one] at hmul
      dsimp only [D] at hmul
      omega

/-- Theorem 8 (O(1)-Call / O(b)-Register AND_{b,b} Collapse Theorem):
    For ALL b : Nat, ANY odd p > 2 * b, ANY integral domain K with h of exact order p and pInv * p = 1:
    The 2-Layer Nested FM passive program fm2TC0Passive computes AND_{b,b}(y, z) cleanly into passive O
    in EXACTLY (8, 8) block calls (O(1), completely independent of b!) using 2*b + p total registers
    (b bits in R1, b elements of Z_p in R2, p-1 elements of K in R3, 1 passive O in K),
    restoring ALL work registers (R1, R2, R3) identically for EVERY dirty initial state! -/
theorem fm2_and_bb_collapse {b p : Nat} (hp_gt : p > 2 * b) (hp_odd : p % 2 = 1)
    {K : Type} [CRing K]
    (hdom : ∀ a b : K, rmul a b = rzero → a = rzero ∨ b = rzero)
    {h hInv pInv : K}
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p = rone)
    (hprim : ∀ u : Nat, 0 < u → u < p → rpow h u ≠ rone)
    (hpInv : rmul pInv (rnatCast p) = rone)
    (y z : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → ZMod p (by omega)) (r3 : Fin (p - 1) → K) (o0 : K) :
    let hp : p > 0 := by omega
    let ones : Fin b → ZMod p hp := fun _ => rone
    let tAnd : Nat := (p - (2 * b) % p) % p
    fm2TC0Passive hp h hInv ones ones pInv (indicatorWeights (p := p) h pInv tAnd) y z r1 r2 r3 o0 =
      (r1, r2, r3,
       radd o0 (if (∀ i : Fin b, y i = true) ∧ (∀ i : Fin b, z i = true) then rone else rzero),
       8, 8) := by
  intro hp ones tAnd
  rw [fm2_tc0_exact_indicator hp hdom hh_inv hh_ord hprim hpInv ones ones tAnd y z r1 r2 r3 o0]
  have ht_mod : tAnd % p = tAnd := Nat.mod_mod _ p
  rw [ht_mod]
  have hiff := delta_unit_eq_and_target_iff hp_gt hp_odd y z
  by_cases hcond : (∀ i : Fin b, y i = true) ∧ (∀ i : Fin b, z i = true)
  · have hEq : (deltaWeighted hp ones ones y z).val = tAnd := hiff.mpr hcond
    simp [hEq, hcond]
  · have hNe : (deltaWeighted hp ones ones y z).val ≠ tAnd := fun hEq => hcond (hiff.mp hEq)
    simp [hNe, hcond]

/-- Superposition weights for ANY list T of target residues mod p (TC^0 thresholds, MAJ, EXACT_k). -/
def subsetW0 {K : Type} [CRing K] (pInv : K) : List Nat → K
  | [] => rzero
  | _ :: ts => radd pInv (subsetW0 pInv ts)

def subsetWeights {p : Nat} {K : Type} [CRing K] (h pInv : K) : List Nat → Fin (p - 1) → K
  | [] => fun _ => rzero
  | t :: ts => fun j => radd (indicatorWeights (p := p) h pInv t j) (subsetWeights (p := p) h pInv ts j)

def countMatchesMod (p d : Nat) : List Nat → Nat
  | [] => 0
  | t :: ts => (if d = t % p then 1 else 0) + countMatchesMod p d ts

theorem subset_fourier_sum {p : Nat} (hp : p > 0) {K : Type} [CRing K]
    (hdom : ∀ a b : K, rmul a b = rzero → a = rzero ∨ b = rzero)
    {h hInv pInv : K}
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p = rone)
    (hprim : ∀ u : Nat, 0 < u → u < p → rpow h u ≠ rone)
    (hpInv : rmul pInv (rnatCast p) = rone)
    (T : List Nat) (d : Nat) (hd : d < p) :
    radd (subsetW0 pInv T)
         (finSum (fun j : Fin (p - 1) =>
           rmul (subsetWeights (p := p) h pInv T j) (rpow hInv ((j.val + 1) * d)))) =
      rnatCast (countMatchesMod p d T) := by
  induction T with
  | nil =>
    simp only [subsetW0, subsetWeights, countMatchesMod, rnatCast]
    have hz : finSum (fun j : Fin (p - 1) => rmul (rzero : K) (rpow hInv ((j.val + 1) * d))) = rzero := by
      unfold finSum
      have hcongr : rsum (p - 1) (fun i => if h : i < p - 1 then rmul (rzero : K) (rpow hInv ((i + 1) * d)) else rzero) =
                    rsum (p - 1) (fun _ => (rzero : K)) := by
        apply rsum_congr
        intro i hi
        simp only [hi, dite_true, zero_mul]
      rw [hcongr, rsum_const, zero_mul]
    rw [hz, rzero_add]
  | cons t ts ih =>
    simp only [subsetW0, subsetWeights, countMatchesMod]
    have hsplit :
        finSum (fun j : Fin (p - 1) =>
          rmul (radd (indicatorWeights (p := p) h pInv t j) (subsetWeights (p := p) h pInv ts j))
               (rpow hInv ((j.val + 1) * d))) =
        radd (finSum (fun j : Fin (p - 1) =>
                rmul (indicatorWeights (p := p) h pInv t j) (rpow hInv ((j.val + 1) * d))))
             (finSum (fun j : Fin (p - 1) =>
                rmul (subsetWeights (p := p) h pInv ts j) (rpow hInv ((j.val + 1) * d)))) := by
      rw [← finSum_add]
      apply finSum_congr
      intro j
      exact right_distrib _ _ _
    rw [hsplit]
    have hrearr :
        radd (radd pInv (subsetW0 pInv ts))
             (radd (finSum (fun j : Fin (p - 1) =>
                      rmul (indicatorWeights (p := p) h pInv t j) (rpow hInv ((j.val + 1) * d))))
                   (finSum (fun j : Fin (p - 1) =>
                      rmul (subsetWeights (p := p) h pInv ts j) (rpow hInv ((j.val + 1) * d))))) =
        radd (radd pInv (finSum (fun j : Fin (p - 1) =>
                      rmul (indicatorWeights (p := p) h pInv t j) (rpow hInv ((j.val + 1) * d)))))
             (radd (subsetW0 pInv ts) (finSum (fun j : Fin (p - 1) =>
                      rmul (subsetWeights (p := p) h pInv ts j) (rpow hInv ((j.val + 1) * d))))) := by
      rw [radd_assoc, ← radd_assoc (subsetW0 pInv ts),
          radd_comm (subsetW0 pInv ts), radd_assoc _ (subsetW0 pInv ts),
          ← radd_assoc]
    rw [hrearr]
    rw [indicator_fourier_sum hp hdom hh_inv hh_ord hprim hpInv t d hd, ih]
    by_cases hdt : d = t % p
    · simp only [hdt, ite_true]
      rw [Nat.add_comm 1 (countMatchesMod p (t % p) ts), radd_comm rone _]
      rfl
    · simp only [hdt, ite_false, Nat.zero_add, rzero_add]

/-- Theorem 9 (Arbitrary Weighted TC^0 / Threshold / MAJ / EXACT_k Collapse in (8, 8) Calls):
    For ANY weighted linear form Delta(y, z) mod p and ANY list T of target residues mod p,
    the SINGLE (8, 8)-call passive 2-Layer Nested FM program fm2TC0Passive restores (R1, R2, R3)
    identically and adds rnatCast (countMatchesMod p (Delta(y, z).val) T) to passive output O! -/
theorem fm2_tc0_subset_collapse {b p : Nat} (hp : p > 0) {K : Type} [CRing K]
    (hdom : ∀ a b : K, rmul a b = rzero → a = rzero ∨ b = rzero)
    {h hInv pInv : K}
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p = rone)
    (hprim : ∀ u : Nat, 0 < u → u < p → rpow h u ≠ rone)
    (hpInv : rmul pInv (rnatCast p) = rone)
    (alphaY alphaZ : Fin b → ZMod p hp) (T : List Nat)
    (y z : Fin b → Bool)
    (r1 : Fin b → Bool) (r2 : Fin b → ZMod p hp) (r3 : Fin (p - 1) → K) (o0 : K) :
    fm2TC0Passive hp h hInv alphaY alphaZ (subsetW0 pInv T) (subsetWeights (p := p) h pInv T) y z r1 r2 r3 o0 =
      (r1, r2, r3,
       radd o0 (rnatCast (countMatchesMod p (deltaWeighted hp alphaY alphaZ y z).val T)),
       8, 8) := by
  rw [fm2_tc0_passive_general hp hh_inv hh_ord]
  rw [subset_fourier_sum hp hdom hh_inv hh_ord hprim hpInv T _ (deltaWeighted hp alphaY alphaZ y z).isLt]

end NestedFM
