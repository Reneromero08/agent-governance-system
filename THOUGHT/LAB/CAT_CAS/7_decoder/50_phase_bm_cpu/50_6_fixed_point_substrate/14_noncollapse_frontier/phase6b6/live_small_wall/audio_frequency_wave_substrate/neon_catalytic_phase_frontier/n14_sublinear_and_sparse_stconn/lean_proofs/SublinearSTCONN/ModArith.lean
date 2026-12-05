/-!
  SublinearSTCONN.ModArith
  Zero-Mathlib modular arithmetic over Z/mZ (represented as Fin m with 0 < m),
  finite sums over Fin n (both Nat and Zm), vector operations, and the
  Deterministic Strided-Shift Register Validation Uniqueness & Existence Theorems.
-/

namespace SublinearSTCONN

/-- Modular ring element represented as Fin m. -/
abbrev Zm (m : Nat) := Fin m

section ModOps

variable {m : Nat}

def zzero (hm : 0 < m) : Zm m := ⟨0, hm⟩

def zofNat (hm : 0 < m) (k : Nat) : Zm m := ⟨k % m, Nat.mod_lt k hm⟩

def zadd (a b : Zm m) : Zm m :=
  ⟨(a.val + b.val) % m, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) a.isLt)⟩

def zsub (a b : Zm m) : Zm m :=
  ⟨(a.val + (m - b.val)) % m, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) a.isLt)⟩

def zmul (a b : Zm m) : Zm m :=
  ⟨(a.val * b.val) % m, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) a.isLt)⟩

def znsmul (hm : 0 < m) (k : Nat) (a : Zm m) : Zm m :=
  ⟨(k * a.val) % m, Nat.mod_lt _ hm⟩

theorem zadd_comm (a b : Zm m) : zadd a b = zadd b a := by
  apply Fin.ext
  show (a.val + b.val) % m = (b.val + a.val) % m
  rw [Nat.add_comm]

theorem zadd_assoc (a b c : Zm m) : zadd (zadd a b) c = zadd a (zadd b c) := by
  apply Fin.ext
  show ((a.val + b.val) % m + c.val) % m = (a.val + (b.val + c.val) % m) % m
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [Nat.add_mod a.val, Nat.mod_mod, ← Nat.add_mod, Nat.add_assoc]

theorem zadd_zero (hm : 0 < m) (a : Zm m) : zadd a (zzero hm) = a := by
  apply Fin.ext
  show (a.val + 0) % m = a.val
  rw [Nat.add_zero, Nat.mod_eq_of_lt a.isLt]

theorem zzero_add (hm : 0 < m) (a : Zm m) : zadd (zzero hm) a = a := by
  rw [zadd_comm, zadd_zero]

theorem zadd_sub_cancel (a b : Zm m) : zsub (zadd a b) b = a := by
  apply Fin.ext
  show ((a.val + b.val) % m + (m - b.val)) % m = a.val
  have hb : b.val < m := b.isLt
  have ha : a.val < m := a.isLt
  have h1 : ((a.val + b.val) % m + (m - b.val)) % m = (a.val + b.val + (m - b.val)) % m := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [h1]
  have h2 : a.val + b.val + (m - b.val) = a.val + m := by omega
  rw [h2, Nat.add_mod_right, Nat.mod_eq_of_lt ha]

theorem zsub_add_cancel (a b : Zm m) : zadd (zsub a b) b = a := by
  apply Fin.ext
  show ((a.val + (m - b.val)) % m + b.val) % m = a.val
  have hb : b.val < m := b.isLt
  have ha : a.val < m := a.isLt
  have h1 : ((a.val + (m - b.val)) % m + b.val) % m = (a.val + (m - b.val) + b.val) % m := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [h1]
  have h2 : a.val + (m - b.val) + b.val = a.val + m := by omega
  rw [h2, Nat.add_mod_right, Nat.mod_eq_of_lt ha]

theorem zsub_self (hm : 0 < m) (a : Zm m) : zsub a a = zzero hm := by
  apply Fin.ext
  show (a.val + (m - a.val)) % m = 0
  have ha : a.val < m := a.isLt
  have h : a.val + (m - a.val) = m := by omega
  rw [h, Nat.mod_self]

theorem zsub_zero (hm : 0 < m) (a : Zm m) : zsub a (zzero hm) = a := by
  apply Fin.ext
  show (a.val + (m - 0)) % m = a.val
  rw [Nat.sub_zero, Nat.add_mod_right, Nat.mod_eq_of_lt a.isLt]

theorem zadd_sub_assoc (a b c : Zm m) : zadd a (zsub b c) = zsub (zadd a b) c := by
  apply Fin.ext
  show (a.val + (b.val + (m - c.val)) % m) % m = ((a.val + b.val) % m + (m - c.val)) % m
  rw [Nat.add_mod a.val, Nat.mod_mod, ← Nat.add_mod]
  rw [Nat.add_mod ((a.val + b.val) % m), Nat.mod_mod, ← Nat.add_mod, Nat.add_assoc]

theorem zsub_zsub_right (a b c : Zm m) : zsub a (zsub b c) = zadd (zsub a b) c := by
  have h : zadd (zadd (zsub a b) c) (zsub b c) = a := by
    rw [zadd_assoc, zadd_comm c (zsub b c), zsub_add_cancel, zsub_add_cancel]
  calc zsub a (zsub b c)
      = zsub (zadd (zadd (zsub a b) c) (zsub b c)) (zsub b c) := by rw [h]
    _ = zadd (zsub a b) c := zadd_sub_cancel _ _

theorem zsub_zadd_zsub (a b c : Zm m) : zsub (zadd a b) (zadd a c) = zsub b c := by
  have h : zadd (zsub b c) (zadd a c) = zadd a b := by
    calc zadd (zsub b c) (zadd a c)
        = zadd (zsub b c) (zadd c a) := by rw [zadd_comm a c]
      _ = zadd (zadd (zsub b c) c) a := by rw [← zadd_assoc]
      _ = zadd b a := by rw [zsub_add_cancel]
      _ = zadd a b := zadd_comm b a
  calc zsub (zadd a b) (zadd a c)
      = zsub (zadd (zsub b c) (zadd a c)) (zadd a c) := by rw [h]
    _ = zsub b c := zadd_sub_cancel _ _

theorem zadd_zsub_eq_zadd (a b c : Zm m) : zadd (zsub a b) (zadd b c) = zadd a c := by
  rw [← zadd_assoc, zsub_add_cancel]

theorem znsmul_zero (hm : 0 < m) (a : Zm m) : znsmul hm 0 a = zzero hm := by
  apply Fin.ext
  show (0 * a.val) % m = 0
  simp

theorem znsmul_one (hm : 0 < m) (a : Zm m) : znsmul hm 1 a = a := by
  apply Fin.ext
  show (1 * a.val) % m = a.val
  rw [Nat.one_mul, Nat.mod_eq_of_lt a.isLt]

theorem znsmul_add_right (hm : 0 < m) (k : Nat) (a b : Zm m) :
    znsmul hm k (zadd a b) = zadd (znsmul hm k a) (znsmul hm k b) := by
  apply Fin.ext
  show (k * ((a.val + b.val) % m)) % m = ((k * a.val) % m + (k * b.val) % m) % m
  rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_add, Nat.add_mod]

theorem znsmul_add_left (hm : 0 < m) (k1 k2 : Nat) (a : Zm m) :
    znsmul hm (k1 + k2) a = zadd (znsmul hm k1 a) (znsmul hm k2 a) := by
  apply Fin.ext
  show ((k1 + k2) * a.val) % m = ((k1 * a.val) % m + (k2 * a.val) % m) % m
  rw [Nat.add_mul, Nat.add_mod]

theorem znsmul_mul (hm : 0 < m) (k1 k2 : Nat) (a : Zm m) :
    znsmul hm (k1 * k2) a = znsmul hm k1 (znsmul hm k2 a) := by
  apply Fin.ext
  show ((k1 * k2) * a.val) % m = (k1 * ((k2 * a.val) % m)) % m
  rw [Nat.mul_mod k1, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_assoc]

theorem znsmul_zzero (hm : 0 < m) (k : Nat) : znsmul hm k (zzero hm) = zzero hm := by
  apply Fin.ext
  show (k * 0) % m = 0
  simp

theorem zofNat_eq_znsmul_one (hm : 0 < m) (k : Nat) :
    zofNat hm k = znsmul hm k (zofNat hm 1) := by
  apply Fin.ext
  show k % m = (k * (1 % m)) % m
  rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_one]

theorem zsub_znsmul_eq (hm : 0 < m) (k : Nat) (a b : Zm m) :
    zsub (znsmul hm k (zadd a b)) (znsmul hm k a) = znsmul hm k b := by
  rw [znsmul_add_right, zadd_comm (znsmul hm k a), zadd_sub_cancel]

end ModOps

/-! ### Finite Sums over Nat and Zm -/

def natSum : (n : Nat) -> (Fin n -> Nat) -> Nat
  | 0, _ => 0
  | n + 1, f => natSum n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem natSum_congr {n : Nat} {f g : Fin n -> Nat} (h : ∀ i, f i = g i) :
    natSum n f = natSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [natSum]
    rw [ih (fun i => h i.castSucc), h ⟨n, Nat.lt_succ_self n⟩]

theorem natSum_add {n : Nat} (f g : Fin n -> Nat) :
    natSum n (fun i => f i + g i) = natSum n f + natSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [natSum]
    rw [ih]
    omega

theorem natSum_zero {n : Nat} : natSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [natSum, ih]

theorem natSum_const {n : Nat} (c : Nat) : natSum n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [natSum]
  | succ n ih =>
    simp only [natSum, ih]
    rw [Nat.add_mul, Nat.one_mul]

theorem natSum_mul_left {n : Nat} (c : Nat) (f : Fin n -> Nat) :
    natSum n (fun i => c * f i) = c * natSum n f := by
  induction n with
  | zero => simp [natSum]
  | succ n ih =>
    simp only [natSum, ih, Nat.mul_add]

theorem natSum_mul_right {n : Nat} (f : Fin n -> Nat) (c : Nat) :
    natSum n (fun i => f i * c) = natSum n f * c := by
  induction n with
  | zero => simp [natSum]
  | succ n ih =>
    simp only [natSum, ih, Nat.add_mul]

theorem natSum_le_natSum {n : Nat} {f g : Fin n -> Nat} (h : ∀ i, f i <= g i) :
    natSum n f <= natSum n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [natSum]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨n, Nat.lt_succ_self n⟩
    omega

theorem natSum_swap {n k : Nat} (f : Fin n -> Fin k -> Nat) :
    natSum n (fun i => natSum k (fun j => f i j)) =
    natSum k (fun j => natSum n (fun i => f i j)) := by
  induction n with
  | zero =>
    simp [natSum, natSum_zero]
  | succ n ih =>
    simp only [natSum]
    rw [ih, ← natSum_add]

theorem natSum_single {n : Nat} (idx : Fin n) (val : Nat) :
    natSum n (fun i => if i = idx then val else 0) = val := by
  induction n with
  | zero => exact Fin.elim0 idx
  | succ n ih =>
    simp only [natSum]
    by_cases hlast : idx.val = n
    · have hidx : idx = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hlast
      subst hidx
      have hzero : natSum n (fun i : Fin n => if i.castSucc = ⟨n, Nat.lt_succ_self n⟩ then val else 0) = 0 := by
        rw [natSum_congr (g := fun _ => 0)]
        · exact natSum_zero
        · intro i
          have hne : i.castSucc ≠ ⟨n, Nat.lt_succ_self n⟩ := by
            intro heq
            have hv := congrArg Fin.val heq
            simp only [Fin.val_castSucc] at hv
            omega
          simp [hne]
      rw [hzero]
      simp
    · have hlt : idx.val < n := by omega
      let idx' : Fin n := ⟨idx.val, hlt⟩
      have hne_last : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ idx := by
        intro heq
        have hv : n = idx.val := congrArg Fin.val heq
        omega
      have hcongr : natSum n (fun i : Fin n => if i.castSucc = idx then val else 0) =
                    natSum n (fun i : Fin n => if i = idx' then val else 0) := by
        apply natSum_congr
        intro i
        have hiff : i.castSucc = idx ↔ i = idx' := by
          constructor
          · intro heq
            have hv : i.val = idx.val := congrArg Fin.val heq
            exact Fin.ext hv
          · intro heq
            have hv : i.val = idx.val := congrArg Fin.val heq
            exact Fin.ext hv
        simp only [hiff]
      rw [hcongr, ih idx']
      simp [hne_last]

/-- Finite Cauchy-Schwarz inequality over Nat: (sum a_i * b_i)^2 <= (sum a_i^2) * (sum b_i^2). -/
theorem nat_cauchy_schwarz {n : Nat} (a b : Fin n -> Nat) :
    (natSum n (fun i => a i * b i)) * (natSum n (fun i => a i * b i)) <=
    (natSum n (fun i => a i * a i)) * (natSum n (fun i => b i * b i)) := by
  induction n with
  | zero => simp [natSum]
  | succ n ih =>
    simp only [natSum]
    generalize hSab : natSum n (fun i => a i.castSucc * b i.castSucc) = S_ab
    generalize hSaa : natSum n (fun i => a i.castSucc * a i.castSucc) = S_aa
    generalize hSbb : natSum n (fun i => b i.castSucc * b i.castSucc) = S_bb
    let x := a ⟨n, Nat.lt_succ_self n⟩
    let y := b ⟨n, Nat.lt_succ_self n⟩
    have hih : S_ab * S_ab <= S_aa * S_bb := by
      rw [← hSab, ← hSaa, ← hSbb]
      exact ih (fun i => a i.castSucc) (fun i => b i.castSucc)
    have hcross_sq :
        (2 * S_ab * (x * y)) * (2 * S_ab * (x * y)) <=
        (S_aa * (y * y) + S_bb * (x * x)) * (S_aa * (y * y) + S_bb * (x * x)) := by
      let P := S_aa * (y * y)
      let Q := S_bb * (x * x)
      have hPQ : 4 * (P * Q) <= (P + Q) * (P + Q) := by
        by_cases hle : P <= Q
        · have hdiff : (P + Q) * (P + Q) = 4 * (P * Q) + (Q - P) * (Q - P) := by
            have h1 : Q = P + (Q - P) := (Nat.add_sub_cancel' hle).symm
            generalize Q - P = d at h1 ⊢
            rw [h1]
            simp only [Nat.mul_add, Nat.add_mul]
            rw [Nat.mul_comm d P]
            omega
          omega
        · have hlt : Q <= P := by omega
          have hdiff : (P + Q) * (P + Q) = 4 * (P * Q) + (P - Q) * (P - Q) := by
            have h1 : P = Q + (P - Q) := (Nat.add_sub_cancel' hlt).symm
            generalize P - Q = d at h1 ⊢
            rw [h1]
            simp only [Nat.mul_add, Nat.add_mul]
            rw [Nat.mul_comm d Q]
            omega
          omega
      have hmid : (2 * S_ab * (x * y)) * (2 * S_ab * (x * y)) <= 4 * (P * Q) := by
        have hL : (2 * S_ab * (x * y)) * (2 * S_ab * (x * y)) =
                  4 * ((S_ab * S_ab) * ((x * x) * (y * y))) := by
          ac_rfl
        have hR : 4 * (P * Q) = 4 * ((S_aa * S_bb) * ((x * x) * (y * y))) := by
          dsimp only [P, Q]
          ac_rfl
        rw [hL, hR]
        exact Nat.mul_le_mul_left 4 (Nat.mul_le_mul_right ((x * x) * (y * y)) hih)
      exact Nat.le_trans hmid hPQ
    have hcross : 2 * S_ab * (x * y) <= S_aa * (y * y) + S_bb * (x * x) := by
      by_cases hle : 2 * S_ab * (x * y) <= S_aa * (y * y) + S_bb * (x * x)
      · exact hle
      · have hgt : S_aa * (y * y) + S_bb * (x * x) < 2 * S_ab * (x * y) := by omega
        have hsq_gt :
            (S_aa * (y * y) + S_bb * (x * x)) * (S_aa * (y * y) + S_bb * (x * x)) <
            (2 * S_ab * (x * y)) * (2 * S_ab * (x * y)) := by
          have h1 := Nat.mul_lt_mul_of_pos_right hgt (by omega : 0 < 2 * S_ab * (x * y))
          have h2 := Nat.mul_le_mul_left (S_aa * (y * y) + S_bb * (x * x)) (Nat.le_of_lt hgt)
          exact Nat.lt_of_le_of_lt h2 h1
        omega
    have hLHS : (S_ab + x * y) * (S_ab + x * y) =
                S_ab * S_ab + 2 * S_ab * (x * y) + (x * x) * (y * y) := by
      have hx : (x * y) * (x * y) = (x * x) * (y * y) := by ac_rfl
      calc (S_ab + x * y) * (S_ab + x * y)
          = S_ab * S_ab + S_ab * (x * y) + (x * y) * S_ab + (x * y) * (x * y) := by
              simp only [Nat.mul_add, Nat.add_mul]; omega
        _ = S_ab * S_ab + 2 * S_ab * (x * y) + (x * x) * (y * y) := by
              rw [hx, Nat.mul_comm (x * y) S_ab, Nat.mul_assoc 2 S_ab (x * y)]
              omega
    have hRHS : (S_aa + x * x) * (S_bb + y * y) =
                S_aa * S_bb + (S_aa * (y * y) + S_bb * (x * x)) + (x * x) * (y * y) := by
      simp only [Nat.mul_add, Nat.add_mul]
      rw [Nat.mul_comm (x * x) S_bb]
      omega
    show (S_ab + x * y) * (S_ab + x * y) <= (S_aa + x * x) * (S_bb + y * y)
    rw [hLHS, hRHS]
    omega

/-- Finite sum in Zm m over Fin n. -/
def zsum {m : Nat} (hm : 0 < m) : (n : Nat) -> (Fin n -> Zm m) -> Zm m
  | 0, _ => zzero hm
  | n + 1, f => zadd (zsum hm n (fun i => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

theorem zsum_congr {m n : Nat} (hm : 0 < m) {f g : Fin n -> Zm m} (h : ∀ i, f i = g i) :
    zsum hm n f = zsum hm n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [zsum]
    rw [ih (fun i => h i.castSucc), h ⟨n, Nat.lt_succ_self n⟩]

theorem zsum_zero {m n : Nat} (hm : 0 < m) : zsum hm n (fun _ => zzero hm) = zzero hm := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [zsum, ih, zadd_zero]

theorem zsum_add {m n : Nat} (hm : 0 < m) (f g : Fin n -> Zm m) :
    zsum hm n (fun i => zadd (f i) (g i)) = zadd (zsum hm n f) (zsum hm n g) := by
  induction n with
  | zero => simp [zsum, zadd_zero]
  | succ n ih =>
    simp only [zsum]
    rw [ih]
    let A := zsum hm n (fun i => f i.castSucc)
    let B := zsum hm n (fun i => g i.castSucc)
    let c := f ⟨n, Nat.lt_succ_self n⟩
    let d := g ⟨n, Nat.lt_succ_self n⟩
    show zadd (zadd A B) (zadd c d) = zadd (zadd A c) (zadd B d)
    calc zadd (zadd A B) (zadd c d)
        = zadd A (zadd B (zadd c d)) := zadd_assoc A B (zadd c d)
      _ = zadd A (zadd (zadd B c) d) := by rw [← zadd_assoc B c d]
      _ = zadd A (zadd (zadd c B) d) := by rw [zadd_comm B c]
      _ = zadd A (zadd c (zadd B d)) := by rw [zadd_assoc c B d]
      _ = zadd (zadd A c) (zadd B d) := (zadd_assoc A c (zadd B d)).symm

theorem zsum_swap {m n k : Nat} (hm : 0 < m) (f : Fin n -> Fin k -> Zm m) :
    zsum hm n (fun i => zsum hm k (fun j => f i j)) =
    zsum hm k (fun j => zsum hm n (fun i => f i j)) := by
  induction n with
  | zero => simp [zsum, zsum_zero]
  | succ n ih =>
    simp only [zsum]
    rw [ih, ← zsum_add]

theorem znsmul_zsum {m n : Nat} (hm : 0 < m) (c : Nat) (f : Fin n -> Zm m) :
    znsmul hm c (zsum hm n f) = zsum hm n (fun i => znsmul hm c (f i)) := by
  induction n with
  | zero => simp [zsum, znsmul_zzero]
  | succ n ih =>
    simp only [zsum, znsmul_add_right, ih]

theorem zsum_znsmul_natSum {m n : Nat} (hm : 0 < m) (c : Fin n -> Nat) (a : Zm m) :
    zsum hm n (fun i => znsmul hm (c i) a) = znsmul hm (natSum n c) a := by
  induction n with
  | zero => simp [zsum, natSum, znsmul_zero]
  | succ n ih =>
    simp only [zsum, natSum, ih, znsmul_add_left]

theorem zsum_single {m n : Nat} (hm : 0 < m) (idx : Fin n) (val : Zm m) :
    zsum hm n (fun i => if i = idx then val else zzero hm) = val := by
  induction n with
  | zero => exact Fin.elim0 idx
  | succ n ih =>
    simp only [zsum]
    by_cases hlast : idx.val = n
    · have hidx : idx = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hlast
      subst hidx
      have hz : zsum hm n (fun i : Fin n => if i.castSucc = ⟨n, Nat.lt_succ_self n⟩ then val else zzero hm) = zzero hm := by
        rw [zsum_congr hm (g := fun _ => zzero hm)]
        · exact zsum_zero hm
        · intro i
          have hne : i.castSucc ≠ ⟨n, Nat.lt_succ_self n⟩ := by
            intro heq
            have hv := congrArg Fin.val heq
            simp only [Fin.val_castSucc] at hv
            omega
          simp [hne]
      rw [hz]
      simp [zzero_add]
    · have hlt : idx.val < n := by omega
      let idx' : Fin n := ⟨idx.val, hlt⟩
      have hne_last : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ idx := by
        intro heq
        have hv : n = idx.val := congrArg Fin.val heq
        omega
      have hcongr : zsum hm n (fun i : Fin n => if i.castSucc = idx then val else zzero hm) =
                    zsum hm n (fun i : Fin n => if i = idx' then val else zzero hm) := by
        apply zsum_congr hm
        intro i
        have hiff : i.castSucc = idx ↔ i = idx' := by
          constructor
          · intro heq
            have hv : i.val = idx.val := congrArg Fin.val heq
            exact Fin.ext hv
          · intro heq
            have hv : i.val = idx.val := congrArg Fin.val heq
            exact Fin.ext hv
        simp only [hiff]
      rw [hcongr, ih idx']
      simp [hne_last, zadd_zero]

/-! ### Vector Operations over Zm -/

abbrev Vec (m k : Nat) := Fin k -> Zm m

def vadd {m k : Nat} (u v : Vec m k) : Vec m k := fun i => zadd (u i) (v i)
def vsub {m k : Nat} (u v : Vec m k) : Vec m k := fun i => zsub (u i) (v i)
def vzero {m k : Nat} (hm : 0 < m) : Vec m k := fun _ => zzero hm

def vbasis {m k : Nat} (hm : 0 < m) (idx : Fin k) : Vec m k :=
  fun i => if i = idx then zofNat hm 1 else zzero hm

theorem vadd_sub_cancel {m k : Nat} (u v : Vec m k) : vsub (vadd u v) v = u := by
  funext i; exact zadd_sub_cancel (u i) (v i)

theorem vsub_add_cancel {m k : Nat} (u v : Vec m k) : vadd (vsub u v) v = u := by
  funext i; exact zsub_add_cancel (u i) (v i)

/-! ### Deterministic Strided-Shift Register Validation (Uniqueness + Pigeonhole Existence) -/

/-- A single ell-bit register x is valid for modulus q if x < floor(2^ell / q) * q. -/
def isValidReg (twoEll q x : Nat) : Prop :=
  x % twoEll < (twoEll / q) * q

/--
  Deterministic Strided-Shift Uniqueness Theorem:
  For any register value tau, modulus q with 0 < q <= qMax, and 2^ell >= (nReg + 1) * qMax,
  the strided shifts beta_s = s * qMax (s in {0..nReg}) can make tau INVALID for AT MOST ONE s.
-/
theorem strided_shift_unique_bad
    (twoEll q qMax nReg tau s1 s2 : Nat)
    (hq_pos : 0 < q) (hq_le : q <= qMax)
    (hsize : (nReg + 1) * qMax <= twoEll)
    (hs1 : s1 <= nReg) (hs2 : s2 <= nReg)
    (hbad1 : ¬ isValidReg twoEll q (tau + s1 * qMax))
    (hbad2 : ¬ isValidReg twoEll q (tau + s2 * qMax)) :
    s1 = s2 := by
  have htwo_pos : 0 < twoEll := by
    have hqmax : 0 < qMax := Nat.lt_of_lt_of_le hq_pos hq_le
    have h1 : 1 * 1 <= (nReg + 1) * qMax := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hrem_lt : twoEll - (twoEll / q) * q < q := by
    have hdiv := Nat.div_add_mod twoEll q
    have hmod_lt : twoEll % q < q := Nat.mod_lt twoEll hq_pos
    have hmul_comm : q * (twoEll / q) = (twoEll / q) * q := Nat.mul_comm _ _
    omega
  have hvalid_le : (twoEll / q) * q <= twoEll := by
    have hdiv := Nat.div_add_mod twoEll q
    have hmul_comm : q * (twoEll / q) = (twoEll / q) * q := Nat.mul_comm _ _
    omega
  have hstep : ∀ a b : Nat, a < b -> b <= nReg ->
      ¬ isValidReg twoEll q (tau + a * qMax) ->
      ¬ isValidReg twoEll q (tau + b * qMax) -> False := by
    intro a b hab hb ha_bad hb_bad
    unfold isValidReg at ha_bad hb_bad
    let ra := (tau + a * qMax) % twoEll
    let rb := (tau + b * qMax) % twoEll
    have hra_ge : (twoEll / q) * q <= ra := Nat.le_of_not_lt ha_bad
    have hra_lt : ra < twoEll := Nat.mod_lt _ htwo_pos
    have hrb_ge : (twoEll / q) * q <= rb := Nat.le_of_not_lt hb_bad
    have hrb_lt : rb < twoEll := Nat.mod_lt _ htwo_pos
    have hdelta_pos : qMax <= (b - a) * qMax := by
      have : 1 <= b - a := by omega
      calc qMax = 1 * qMax := (Nat.one_mul qMax).symm
        _ <= (b - a) * qMax := Nat.mul_le_mul_right qMax this
    have hdelta_lt : (b - a) * qMax <= nReg * qMax :=
      Nat.mul_le_mul_right qMax (by omega)
    have hdelta_bound : (b - a) * qMax + qMax <= twoEll := by
      have h1 : (b - a) * qMax + qMax = ((b - a) + 1) * qMax := by
        rw [Nat.add_mul, Nat.one_mul]
      have h2 : (b - a) + 1 <= nReg + 1 := by omega
      calc (b - a) * qMax + qMax = ((b - a) + 1) * qMax := h1
        _ <= (nReg + 1) * qMax := Nat.mul_le_mul_right qMax h2
        _ <= twoEll := hsize
    have hsum_eq : tau + b * qMax = (tau + a * qMax) + (b - a) * qMax := by
      have hba : a + (b - a) = b := by omega
      calc tau + b * qMax = tau + (a + (b - a)) * qMax := by rw [hba]
        _ = tau + (a * qMax + (b - a) * qMax) := by rw [Nat.add_mul]
        _ = (tau + a * qMax) + (b - a) * qMax := (Nat.add_assoc _ _ _).symm
    have hrb_eq : rb = (ra + (b - a) * qMax) % twoEll := by
      show (tau + b * qMax) % twoEll = ((tau + a * qMax) % twoEll + (b - a) * qMax) % twoEll
      rw [hsum_eq, Nat.mod_add_mod]
    have hwrap_ge : twoEll <= ra + (b - a) * qMax := by omega
    have hwrap_lt : ra + (b - a) * qMax < twoEll + (twoEll / q) * q := by omega
    have hrb_sub : rb = ra + (b - a) * qMax - twoEll := by
      rw [hrb_eq, Nat.mod_eq_sub_mod hwrap_ge, Nat.mod_eq_of_lt (by omega)]
    omega
  by_cases hlt : s1 < s2
  · exact False.elim (hstep s1 s2 hlt hs2 hbad1 hbad2)
  · by_cases hgt : s2 < s1
    · exact False.elim (hstep s2 s1 hgt hs1 hbad2 hbad1)
    · omega

/-- Helper: pigeonhole principle on Fin (n + 1) given an avoidance function Fin n -> Nat. -/
private theorem exists_not_in_image :
    ∀ (n : Nat) (f : Fin n -> Nat), ∃ s : Nat, s <= n ∧ ∀ i : Fin n, f i ≠ s := by
  intro n
  induction n with
  | zero =>
    intro _
    exact ⟨0, Nat.le_refl 0, fun i => Fin.elim0 i⟩
  | succ n ih =>
    intro f
    -- Either n + 1 is not hit by any i, or some i0 hits n + 1; swap i0 out and apply ih!
    by_cases hhit : ∃ i0 : Fin (n + 1), f i0 = n + 1
    · rcases hhit with ⟨i0, hi0⟩
      -- Map Fin n into Fin (n + 1) skipping i0
      let skip : Fin n -> Fin (n + 1) := fun j =>
        if hj : j.val < i0.val then ⟨j.val, by omega⟩
        else ⟨j.val + 1, by omega⟩
      have hskip_ne : ∀ j : Fin n, skip j ≠ i0 := by
        intro j heq
        have hv := congrArg Fin.val heq
        dsimp only [skip] at hv
        split at hv
        · dsimp only at hv; omega
        · dsimp only at hv; omega
      have hskip_surj : ∀ i : Fin (n + 1), i ≠ i0 -> ∃ j : Fin n, skip j = i := by
        intro i hne
        by_cases hlt : i.val < i0.val
        · refine ⟨⟨i.val, by omega⟩, ?_⟩
          apply Fin.ext
          dsimp only [skip]
          simp [hlt]
        · have hgt : i0.val < i.val := by
            have hne_val : i.val ≠ i0.val := fun hv => hne (Fin.ext hv)
            omega
          refine ⟨⟨i.val - 1, by omega⟩, ?_⟩
          apply Fin.ext
          dsimp only [skip]
          have hnot : ¬ (i.val - 1 < i0.val) := by omega
          simp [hnot]
          omega
      rcases ih (fun j => f (skip j)) with ⟨s, hs_le, hs_ne⟩
      refine ⟨s, by omega, ?_⟩
      intro i
      by_cases hi : i = i0
      · subst hi
        rw [hi0]
        omega
      · rcases hskip_surj i hi with ⟨j, rfl⟩
        exact hs_ne j
    · refine ⟨n + 1, Nat.le_refl (n + 1), ?_⟩
      intro i hEq
      exact hhit ⟨i, hEq⟩

/--
  Pigeonhole Existence Theorem for Deterministic Strided-Shift Validation:
  For ANY nReg registers tau : Fin nReg -> Nat with moduli q_i (0 < q_i <= qMax) and
  2^ell >= (nReg + 1) * qMax, there EXISTS a strided shift s* <= nReg simultaneously
  validating ALL nReg registers!
-/
theorem exists_valid_strided_shift
    (twoEll qMax nReg : Nat)
    (tau q : Fin nReg -> Nat)
    (hq_pos : ∀ i, 0 < q i)
    (hq_le : ∀ i, q i <= qMax)
    (hsize : (nReg + 1) * qMax <= twoEll) :
    ∃ s : Nat, s <= nReg ∧ ∀ i : Fin nReg, isValidReg twoEll (q i) (tau i + s * qMax) := by
  classical
  -- Map each register i to its unique bad shift in {0..nReg} (or nReg + 1 if always valid)
  let badShift : Fin nReg -> Nat := fun i =>
    if h : ∃ s : Nat, s <= nReg ∧ ¬ isValidReg twoEll (q i) (tau i + s * qMax) then
      Classical.choose h
    else
      nReg + 1
  rcases exists_not_in_image nReg badShift with ⟨s, hs_le, hs_avoid⟩
  refine ⟨s, hs_le, ?_⟩
  intro i
  exact Classical.byContradiction fun hbad => by
    have hex : ∃ s' : Nat, s' <= nReg ∧ ¬ isValidReg twoEll (q i) (tau i + s' * qMax) :=
      ⟨s, hs_le, hbad⟩
    have hch_spec := Classical.choose_spec hex
    have huniq : Classical.choose hex = s :=
      strided_shift_unique_bad twoEll (q i) qMax nReg (tau i) (Classical.choose hex) s
        (hq_pos i) (hq_le i) hsize hch_spec.1 hs_le hch_spec.2 hbad
    have hbad_eq : badShift i = Classical.choose hex := by
      dsimp only [badShift]
      simp [hex]
    exact hs_avoid i (hbad_eq.trans huniq)

end SublinearSTCONN
