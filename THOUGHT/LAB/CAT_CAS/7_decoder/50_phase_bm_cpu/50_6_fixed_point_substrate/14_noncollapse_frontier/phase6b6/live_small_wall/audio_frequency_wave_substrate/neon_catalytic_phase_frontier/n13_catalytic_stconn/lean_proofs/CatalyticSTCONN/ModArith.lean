/-!
  CatalyticSTCONN.ModArith
  Zero-Mathlib modular arithmetic over Z/mZ (represented as Fin m with 0 < m),
  finite sums over Fin n, and the integer/modular Finite Difference Identity.
-/

namespace CatalyticSTCONN

/-- Modular ring element represented as Fin m. -/
abbrev Zm (m : Nat) := Fin m

section ModOps

variable {m : Nat}

/-- Zero element of Zm m (requires 0 < m). -/
def zzero (hm : 0 < m) : Zm m := ⟨0, hm⟩

/-- Embed a Nat into Zm m. -/
def zofNat (hm : 0 < m) (k : Nat) : Zm m := ⟨k % m, Nat.mod_lt k hm⟩

/-- Embed an Int into Zm m using Euclidean modulo. -/
def zofInt (hm : 0 < m) (k : Int) : Zm m :=
  ⟨(k % (m : Int)).toNat, by
    have hm' : (0 : Int) < (m : Int) := by omega
    have hnonneg : 0 <= k % (m : Int) := Int.emod_nonneg k (Int.ne_of_gt hm')
    have hlt : k % (m : Int) < (m : Int) := Int.emod_lt_of_pos k hm'
    omega⟩

/-- Addition modulo m. -/
def zadd (a b : Zm m) : Zm m :=
  ⟨(a.val + b.val) % m, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) a.isLt)⟩

/-- Negation modulo m. -/
def zneg (a : Zm m) : Zm m :=
  ⟨(m - a.val % m) % m, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) a.isLt)⟩

/-- Subtraction modulo m. -/
def zsub (a b : Zm m) : Zm m :=
  ⟨(a.val + (m - b.val)) % m, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) a.isLt)⟩

/-- Multiplication modulo m. -/
def zmul (a b : Zm m) : Zm m :=
  ⟨(a.val * b.val) % m, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) a.isLt)⟩

/-- Natural-number scalar multiplication in Zm m. -/
def znsmul (hm : 0 < m) (k : Nat) (a : Zm m) : Zm m :=
  ⟨(k * a.val) % m, Nat.mod_lt _ hm⟩

/-- Integer scalar multiplication in Zm m. -/
def zzsmul (hm : 0 < m) (k : Int) (a : Zm m) : Zm m :=
  zmul (zofInt hm k) a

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

theorem zsub_eq_zadd_zneg (a b : Zm m) : zsub a b = zadd a (zneg b) := by
  apply Fin.ext
  show (a.val + (m - b.val)) % m = (a.val + (m - b.val % m) % m) % m
  rw [Nat.mod_eq_of_lt b.isLt]
  rw [Nat.add_mod a.val ((m - b.val) % m), Nat.mod_mod, ← Nat.add_mod]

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

theorem zsub_sub_eq_zsub_zadd (a b c : Zm m) : zsub (zsub a b) c = zsub a (zadd b c) := by
  have h : zadd (zsub (zsub a b) c) (zadd b c) = a := by
    rw [← zadd_assoc, zadd_comm (zsub (zsub a b) c) b, zadd_assoc, zsub_add_cancel,
        zadd_comm, zsub_add_cancel]
  calc zsub (zsub a b) c
      = zsub (zadd (zsub (zsub a b) c) (zadd b c)) (zadd b c) := (zadd_sub_cancel _ _).symm
    _ = zsub a (zadd b c) := by rw [h]

theorem zsub_zsub_right (a b c : Zm m) : zsub a (zsub b c) = zadd (zsub a b) c := by
  have h : zadd (zadd (zsub a b) c) (zsub b c) = a := by
    rw [zadd_assoc, zadd_comm c (zsub b c), zsub_add_cancel, zsub_add_cancel]
  calc zsub a (zsub b c)
      = zsub (zadd (zadd (zsub a b) c) (zsub b c)) (zsub b c) := by rw [h]
    _ = zadd (zsub a b) c := zadd_sub_cancel _ _

/-- Key indirect-address zero-test equivalence: a + x = a <-> x.val = 0. -/
theorem zadd_eq_left_iff (a x : Zm m) : zadd a x = a <-> x.val = 0 := by
  constructor
  · intro h
    have hval : (a.val + x.val) % m = a.val := congrArg Fin.val h
    have ha : a.val < m := a.isLt
    have hx : x.val < m := x.isLt
    by_cases hsum : a.val + x.val < m
    · rw [Nat.mod_eq_of_lt hsum] at hval
      omega
    · have hlt2 : a.val + x.val - m < m := by omega
      have hmod : (a.val + x.val) % m = a.val + x.val - m := by
        rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt hlt2]
      rw [hmod] at hval
      omega
  · intro hx
    apply Fin.ext
    show (a.val + x.val) % m = a.val
    rw [hx, Nat.add_zero, Nat.mod_eq_of_lt a.isLt]

theorem znsmul_zero (hm : 0 < m) (a : Zm m) : znsmul hm 0 a = zzero hm := by
  apply Fin.ext
  show (0 * a.val) % m = 0
  simp

theorem znsmul_one (hm : 0 < m) (a : Zm m) : znsmul hm 1 a = a := by
  apply Fin.ext
  show (1 * a.val) % m = a.val
  rw [Nat.one_mul, Nat.mod_eq_of_lt a.isLt]

theorem znsmul_succ (hm : 0 < m) (k : Nat) (a : Zm m) :
    znsmul hm (k + 1) a = zadd (znsmul hm k a) a := by
  apply Fin.ext
  show ((k + 1) * a.val) % m = ((k * a.val) % m + a.val) % m
  rw [Nat.add_mul, Nat.one_mul, Nat.add_mod, Nat.mod_eq_of_lt a.isLt]

theorem zmul_comm (a b : Zm m) : zmul a b = zmul b a := by
  apply Fin.ext
  show (a.val * b.val) % m = (b.val * a.val) % m
  rw [Nat.mul_comm]

theorem zmul_assoc (a b c : Zm m) : zmul (zmul a b) c = zmul a (zmul b c) := by
  apply Fin.ext
  show ((a.val * b.val) % m * c.val) % m = (a.val * ((b.val * c.val) % m)) % m
  rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
  rw [Nat.mul_mod a.val, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_assoc]

theorem zmul_add (a b c : Zm m) : zmul a (zadd b c) = zadd (zmul a b) (zmul a c) := by
  apply Fin.ext
  show (a.val * ((b.val + c.val) % m)) % m = ((a.val * b.val) % m + (a.val * c.val) % m) % m
  rw [Nat.mul_mod a.val, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_add]
  rw [Nat.add_mod]

theorem zadd_mul (a b c : Zm m) : zmul (zadd a b) c = zadd (zmul a c) (zmul b c) := by
  rw [zmul_comm, zmul_add, zmul_comm c a, zmul_comm c b]

theorem zmul_zero (hm : 0 < m) (a : Zm m) : zmul a (zzero hm) = zzero hm := by
  apply Fin.ext
  show (a.val * 0) % m = 0
  simp

theorem zzero_mul (hm : 0 < m) (a : Zm m) : zmul (zzero hm) a = zzero hm := by
  rw [zmul_comm, zmul_zero]

theorem zmul_one (hm : 0 < m) (a : Zm m) : zmul a (zofNat hm 1) = a := by
  apply Fin.ext
  show (a.val * (1 % m)) % m = a.val
  rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_one, Nat.mod_eq_of_lt a.isLt]

theorem zone_mul (hm : 0 < m) (a : Zm m) : zmul (zofNat hm 1) a = a := by
  rw [zmul_comm, zmul_one]

theorem zofNat_add (hm : 0 < m) (x y : Nat) :
    zofNat hm (x + y) = zadd (zofNat hm x) (zofNat hm y) := by
  apply Fin.ext
  show (x + y) % m = (x % m + y % m) % m
  rw [Nat.add_mod]

theorem zofNat_mul (hm : 0 < m) (x y : Nat) :
    zofNat hm (x * y) = zmul (zofNat hm x) (zofNat hm y) := by
  apply Fin.ext
  show (x * y) % m = (x % m * (y % m)) % m
  rw [Nat.mul_mod]

theorem zofInt_add (hm : 0 < m) (x y : Int) :
    zofInt hm (x + y) = zadd (zofInt hm x) (zofInt hm y) := by
  apply Fin.ext
  have hm' : (0 : Int) < (m : Int) := by omega
  have hx0 : 0 <= x % (m : Int) := Int.emod_nonneg x (Int.ne_of_gt hm')
  have hy0 : 0 <= y % (m : Int) := Int.emod_nonneg y (Int.ne_of_gt hm')
  have hxy0 : 0 <= (x + y) % (m : Int) := Int.emod_nonneg (x + y) (Int.ne_of_gt hm')
  have h1 : (x + y) % (m : Int) = (x % (m : Int) + y % (m : Int)) % (m : Int) := Int.add_emod x y m
  show ((x + y) % (m : Int)).toNat = ((x % (m : Int)).toNat + (y % (m : Int)).toNat) % m
  apply Int.ofNat.inj
  change (((x + y) % (m : Int)).toNat : Int) = ((((x % (m : Int)).toNat + (y % (m : Int)).toNat) % m : Nat) : Int)
  rw [Int.toNat_of_nonneg hxy0, Int.natCast_emod, Int.natCast_add,
      Int.toNat_of_nonneg hx0, Int.toNat_of_nonneg hy0, h1]

theorem zofInt_sub (hm : 0 < m) (x y : Int) :
    zofInt hm (x - y) = zsub (zofInt hm x) (zofInt hm y) := by
  have h : zadd (zofInt hm (x - y)) (zofInt hm y) = zofInt hm x := by
    rw [← zofInt_add]
    have hxy : x - y + y = x := by omega
    rw [hxy]
  calc zofInt hm (x - y)
      = zsub (zadd (zofInt hm (x - y)) (zofInt hm y)) (zofInt hm y) := (zadd_sub_cancel _ _).symm
    _ = zsub (zofInt hm x) (zofInt hm y) := by rw [h]

theorem zofInt_mul (hm : 0 < m) (x y : Int) :
    zofInt hm (x * y) = zmul (zofInt hm x) (zofInt hm y) := by
  apply Fin.ext
  have hm' : (0 : Int) < (m : Int) := by omega
  have hx0 : 0 <= x % (m : Int) := Int.emod_nonneg x (Int.ne_of_gt hm')
  have hy0 : 0 <= y % (m : Int) := Int.emod_nonneg y (Int.ne_of_gt hm')
  have hxy0 : 0 <= (x * y) % (m : Int) := Int.emod_nonneg (x * y) (Int.ne_of_gt hm')
  have h1 : (x * y) % (m : Int) = (x % (m : Int) * (y % (m : Int))) % (m : Int) := Int.mul_emod x y m
  show ((x * y) % (m : Int)).toNat = ((x % (m : Int)).toNat * (y % (m : Int)).toNat) % m
  apply Int.ofNat.inj
  change (((x * y) % (m : Int)).toNat : Int) = ((((x % (m : Int)).toNat * (y % (m : Int)).toNat) % m : Nat) : Int)
  rw [Int.toNat_of_nonneg hxy0, Int.natCast_emod, Int.natCast_mul,
      Int.toNat_of_nonneg hx0, Int.toNat_of_nonneg hy0, h1]

theorem zofInt_ofNat (hm : 0 < m) (k : Nat) : zofInt hm (k : Int) = zofNat hm k := by
  apply Fin.ext
  show (((k : Int) % (m : Int)).toNat) = k % m
  have h : (k : Int) % (m : Int) = ((k % m : Nat) : Int) := (Int.natCast_emod k m).symm
  rw [h]
  omega

end ModOps

-- ---------------------------------------------------------------------------
-- Finite Sums over Nat (0 .. n - 1) and Fin n
-- ---------------------------------------------------------------------------

/-- Sum of f(0) + ... + f(n - 1) in Nat. -/
def sumNat : Nat -> (Nat -> Nat) -> Nat
  | 0, _ => 0
  | n + 1, f => sumNat n f + f n

/-- Sum of f(0) + ... + f(n - 1) in Int. -/
def sumInt : Nat -> (Nat -> Int) -> Int
  | 0, _ => 0
  | n + 1, f => sumInt n f + f n

/-- Sum of f(0) + ... + f(n - 1) in Zm m. -/
def sumZm {m : Nat} (hm : 0 < m) : Nat -> (Nat -> Zm m) -> Zm m
  | 0, _ => zzero hm
  | n + 1, f => zadd (sumZm hm n f) (f n)

theorem sumNat_congr {n : Nat} {f g : Nat -> Nat} (h : forall i, i < n -> f i = g i) :
    sumNat n f = sumNat n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumNat]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

theorem sumNat_le {n : Nat} {f g : Nat -> Nat} (h : forall i, i < n -> f i <= g i) :
    sumNat n f <= sumNat n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [sumNat]
    exact Nat.add_le_add (ih (fun i hi => h i (Nat.lt_succ_of_lt hi))) (h n (Nat.lt_succ_self n))

theorem sumNat_const (n c : Nat) : sumNat n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [sumNat]
  | succ n ih =>
    simp only [sumNat, ih]
    rw [Nat.add_mul, Nat.one_mul]

theorem sumNat_pos_iff {n : Nat} {f : Nat -> Nat} :
    sumNat n f > 0 <-> exists i, i < n /\ f i > 0 := by
  induction n with
  | zero =>
    simp [sumNat]
  | succ n ih =>
    simp only [sumNat]
    constructor
    · intro h
      by_cases hn : f n > 0
      · exact ⟨n, Nat.lt_succ_self n, hn⟩
      · have hs : sumNat n f > 0 := by omega
        obtain ⟨i, hi, hfi⟩ := ih.mp hs
        exact ⟨i, Nat.lt_succ_of_lt hi, hfi⟩
    · rintro ⟨i, hi, hfi⟩
      by_cases heq : i = n
      · subst heq; omega
      · have hlt : i < n := by omega
        have hs : sumNat n f > 0 := ih.mpr ⟨i, hlt, hfi⟩
        omega

theorem sumNat_eq_zero_iff {n : Nat} {f : Nat -> Nat} :
    sumNat n f = 0 <-> forall i, i < n -> f i = 0 := by
  induction n with
  | zero => simp [sumNat]
  | succ n ih =>
    simp only [sumNat]
    constructor
    · intro h i hi
      have h1 : sumNat n f = 0 := by omega
      have h2 : f n = 0 := by omega
      by_cases heq : i = n
      · subst heq; exact h2
      · exact ih.mp h1 i (by omega)
    · intro h
      have h1 : sumNat n f = 0 := ih.mpr (fun i hi => h i (Nat.lt_succ_of_lt hi))
      have h2 : f n = 0 := h n (Nat.lt_succ_self n)
      omega

theorem sumInt_congr {n : Nat} {f g : Nat -> Int} (h : forall i, i < n -> f i = g i) :
    sumInt n f = sumInt n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumInt]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

theorem sumInt_zero (n : Nat) : sumInt n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumInt, ih]

theorem sumInt_add (n : Nat) (f g : Nat -> Int) :
    sumInt n (fun i => f i + g i) = sumInt n f + sumInt n g := by
  induction n with
  | zero => simp [sumInt]
  | succ n ih =>
    simp only [sumInt, ih]
    omega

theorem sumInt_mul_left (n : Nat) (c : Int) (f : Nat -> Int) :
    sumInt n (fun i => c * f i) = c * sumInt n f := by
  induction n with
  | zero => simp [sumInt]
  | succ n ih =>
    simp only [sumInt, ih, Int.mul_add]

theorem sumInt_mul_right (n : Nat) (f : Nat -> Int) (c : Int) :
    sumInt n (fun i => f i * c) = sumInt n f * c := by
  induction n with
  | zero => simp [sumInt]
  | succ n ih =>
    simp only [sumInt, ih, Int.add_mul]

theorem sumInt_comm (n k : Nat) (f : Nat -> Nat -> Int) :
    sumInt n (fun i => sumInt k (fun j => f i j)) =
    sumInt k (fun j => sumInt n (fun i => f i j)) := by
  induction n with
  | zero =>
    simp [sumInt, sumInt_zero]
  | succ n ih =>
    simp only [sumInt, ih]
    rw [← sumInt_add]

theorem sumZm_congr {m : Nat} (hm : 0 < m) {n : Nat} {f g : Nat -> Zm m}
    (h : forall i, i < n -> f i = g i) :
    sumZm hm n f = sumZm hm n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumZm]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

theorem zofInt_sumInt {m : Nat} (hm : 0 < m) (n : Nat) (f : Nat -> Int) :
    zofInt hm (sumInt n f) = sumZm hm n (fun i => zofInt hm (f i)) := by
  induction n with
  | zero =>
    apply Fin.ext
    show ((0 : Int) % (m : Int)).toNat = 0
    simp
  | succ n ih =>
    simp only [sumInt, sumZm]
    rw [zofInt_add, ih]

theorem sumZm_add {m : Nat} (hm : 0 < m) (n : Nat) (f g : Nat -> Zm m) :
    sumZm hm n (fun i => zadd (f i) (g i)) = zadd (sumZm hm n f) (sumZm hm n g) := by
  induction n with
  | zero =>
    simp only [sumZm, zadd_zero]
  | succ n ih =>
    simp only [sumZm, ih]
    rw [zadd_assoc, ← zadd_assoc (sumZm hm n g) (f n) (g n),
        zadd_comm (sumZm hm n g) (f n), zadd_assoc (f n), ← zadd_assoc]

-- ---------------------------------------------------------------------------
-- Factorial, Binomial Coefficients, and Integer Finite Difference Identity
-- ---------------------------------------------------------------------------

/-- Factorial function. -/
def fact : Nat -> Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

/-- Binomial coefficient C(n, k). -/
def choose : Nat -> Nat -> Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

theorem choose_self (n : Nat) : choose n n = 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have hgt : choose n (n + 1) = 0 := by
      clear ih
      induction n with
      | zero => rfl
      | succ m ihm =>
        show choose m (m + 1) + choose m (m + 2) = 0
        have h2 : forall a b, a < b -> choose a b = 0 := by
          intro a
          induction a with
          | zero => intro b hb; cases b with | zero => omega | succ b' => rfl
          | succ a iha =>
            intro b hb
            cases b with
            | zero => omega
            | succ b' =>
              simp only [choose]
              rw [iha b' (by omega), iha (b' + 1) (by omega)]
        rw [h2 m (m + 1) (by omega), h2 m (m + 2) (by omega)]
    simp [choose, ih, hgt]

theorem choose_eq_zero_of_lt {n k : Nat} (h : n < k) : choose n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k' => rfl
  | succ n ih =>
    cases k with
    | zero => omega
    | succ k' =>
      simp only [choose]
      rw [ih (by omega), ih (by omega)]

/-- Alternating sign (-1)^n in Int. -/
def altSign : Nat -> Int
  | 0 => 1
  | n + 1 => -(altSign n)

theorem altSign_succ (n : Nat) : altSign (n + 1) = -(altSign n) := rfl

/-- Forward finite difference operator on integer sequences. -/
def fdiff (f : Nat -> Int) (k : Nat) : Int := f (k + 1) - f k

/-- r-fold iterated forward finite difference. -/
def fdiffIter : Nat -> (Nat -> Int) -> Nat -> Int
  | 0, f, k => f k
  | r + 1, f, k => fdiffIter r (fdiff f) k

theorem fdiffIter_succ_outer (r : Nat) (f : Nat -> Int) (k : Nat) :
    fdiffIter (r + 1) f k = fdiffIter r f (k + 1) - fdiffIter r f k := by
  induction r generalizing f k with
  | zero => rfl
  | succ r ih =>
    simp only [fdiffIter]
    exact ih (fdiff f) k

theorem fdiffIter_add (r : Nat) (f g : Nat -> Int) (k : Nat) :
    fdiffIter r (fun x => f x + g x) k = fdiffIter r f k + fdiffIter r g k := by
  induction r generalizing k with
  | zero => rfl
  | succ r ih =>
    rw [fdiffIter_succ_outer, fdiffIter_succ_outer, fdiffIter_succ_outer, ih (k + 1), ih k]
    omega

theorem fdiffIter_mul_const (r : Nat) (c : Int) (f : Nat -> Int) (k : Nat) :
    fdiffIter r (fun x => c * f x) k = c * fdiffIter r f k := by
  induction r generalizing k with
  | zero => rfl
  | succ r ih =>
    rw [fdiffIter_succ_outer, fdiffIter_succ_outer, ih (k + 1), ih k, Int.mul_sub]

theorem fdiffIter_zero_fn (r k : Nat) : fdiffIter r (fun _ => (0 : Int)) k = 0 := by
  induction r generalizing k with
  | zero => rfl
  | succ r ih =>
    rw [fdiffIter_succ_outer, ih (k + 1), ih k]
    omega

theorem fdiffIter_sumInt (r n : Nat) (F : Nat -> Nat -> Int) (k : Nat) :
    fdiffIter r (fun x => sumInt n (fun i => F i x)) k =
    sumInt n (fun i => fdiffIter r (fun x => F i x) k) := by
  induction n with
  | zero =>
    simp only [sumInt]
    exact fdiffIter_zero_fn r k
  | succ n ih =>
    simp only [sumInt]
    rw [fdiffIter_add, ih]

theorem sumInt_succ_head (n : Nat) (g : Nat -> Int) :
    sumInt (n + 1) g = g 0 + sumInt n (fun j => g (j + 1)) := by
  induction n with
  | zero => simp [sumInt]
  | succ n ih =>
    change sumInt (n + 1) g + g (n + 1) = g 0 + (sumInt n (fun j => g (j + 1)) + g (n + 1))
    rw [ih]
    omega

theorem choose_zero (n : Nat) : choose n 0 = 1 := by
  cases n <;> rfl

/-- Closed-form binomial expansion of iterated forward finite difference! -/
theorem fdiffIter_closed_form (r : Nat) (f : Nat -> Int) (x : Nat) :
    fdiffIter r f x = sumInt (r + 1) (fun j => altSign (r - j) * (choose r j : Int) * f (x + j)) := by
  induction r generalizing x with
  | zero =>
    simp [fdiffIter, sumInt, altSign, choose]
  | succ r ih =>
    rw [fdiffIter_succ_outer, ih (x + 1), ih x]
    have hsplit_lhs :
        sumInt (r + 1) (fun j => altSign (r - j) * (choose r j : Int) * f (x + 1 + j)) =
        sumInt r (fun j => altSign (r - j) * (choose r j : Int) * f (x + (j + 1))) +
        altSign 0 * (choose r r : Int) * f (x + (r + 1)) := by
      change sumInt r (fun j => altSign (r - j) * (choose r j : Int) * f (x + 1 + j)) +
          altSign (r - r) * (choose r r : Int) * f (x + 1 + r) = _
      rw [Nat.sub_self]
      have hc : sumInt r (fun j => altSign (r - j) * (choose r j : Int) * f (x + 1 + j))
          = sumInt r (fun j => altSign (r - j) * (choose r j : Int) * f (x + (j + 1))) := by
        apply sumInt_congr
        intro j _
        have hidx : x + 1 + j = x + (j + 1) := by omega
        rw [hidx]
      have hidxr : x + 1 + r = x + (r + 1) := by omega
      rw [hc, hidxr]
    have hsplit_sub :
        sumInt (r + 1) (fun j => altSign (r - j) * (choose r j : Int) * f (x + j)) =
        altSign r * (choose r 0 : Int) * f x +
        sumInt r (fun j => altSign (r - (j + 1)) * (choose r (j + 1) : Int) * f (x + (j + 1))) := by
      have h0 := sumInt_succ_head r (fun j => altSign (r - j) * (choose r j : Int) * f (x + j))
      simp only [Nat.sub_zero, Nat.add_zero] at h0
      exact h0
    have hsplit_rhs :
        sumInt (r + 2) (fun j => altSign (r + 1 - j) * (choose (r + 1) j : Int) * f (x + j)) =
        altSign (r + 1) * (choose (r + 1) 0 : Int) * f x +
        sumInt r (fun j => altSign (r + 1 - (j + 1)) * (choose (r + 1) (j + 1) : Int) * f (x + (j + 1))) +
        altSign 0 * (choose (r + 1) (r + 1) : Int) * f (x + (r + 1)) := by
      change sumInt (r + 1) (fun j => altSign (r + 1 - j) * (choose (r + 1) j : Int) * f (x + j)) +
          altSign (r + 1 - (r + 1)) * (choose (r + 1) (r + 1) : Int) * f (x + (r + 1)) = _
      rw [Nat.sub_self, sumInt_succ_head r (fun j => altSign (r + 1 - j) * (choose (r + 1) j : Int) * f (x + j))]
      simp only [Nat.sub_zero, Nat.add_zero]
    rw [hsplit_lhs, hsplit_sub, hsplit_rhs]
    have hmid :
        sumInt r (fun j => altSign (r - j) * (choose r j : Int) * f (x + (j + 1))) -
        sumInt r (fun j => altSign (r - (j + 1)) * (choose r (j + 1) : Int) * f (x + (j + 1))) =
        sumInt r (fun j => altSign (r + 1 - (j + 1)) * (choose (r + 1) (j + 1) : Int) * f (x + (j + 1))) := by
      have hsub_sum : forall n (a b : Nat -> Int), sumInt n a - sumInt n b = sumInt n (fun j => a j - b j) := by
        intro n a b
        induction n with
        | zero => simp [sumInt]
        | succ n ihn => simp only [sumInt]; omega
      rw [hsub_sum]
      apply sumInt_congr
      intro j hj
      have hsub1 : r + 1 - (j + 1) = r - j := by omega
      have hsub2 : r - j = (r - (j + 1)) + 1 := by omega
      rw [hsub1]
      have hsign : altSign (r - j) = -(altSign (r - (j + 1))) := by
        rw [hsub2]; rfl
      have hpas : (choose (r + 1) (j + 1) : Int) = (choose r j : Int) + (choose r (j + 1) : Int) := by
        simp [choose, Int.natCast_add]
      rw [hpas, hsign]
      have hring : forall (s c1 c2 v : Int),
          (-s) * c1 * v - s * c2 * v = (-s) * (c1 + c2) * v := by
        intro s c1 c2 v
        rw [Int.mul_add, Int.add_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul, Int.neg_mul]
        omega
      exact hring (altSign (r - (j + 1))) (choose r j : Int) (choose r (j + 1) : Int) (f (x + (j + 1)))
    rw [choose_zero r, choose_zero (r + 1), choose_self r, choose_self (r + 1), altSign_succ]
    have hneg1 : -(altSign r) * ((1 : Nat) : Int) * f x = -(altSign r * ((1 : Nat) : Int) * f x) := by
      rw [Int.neg_mul, Int.neg_mul]
    rw [hneg1]
    omega

/-- Binomial theorem in Int for (x + 1)^d. -/
theorem int_add_one_pow (x : Int) (d : Nat) :
    (x + 1) ^ d = sumInt (d + 1) (fun j => (choose d j : Int) * x ^ j) := by
  induction d with
  | zero =>
    simp [sumInt, choose]
  | succ d ih =>
    have hpow : (x + 1) ^ (d + 1) = (x + 1) ^ d * (x + 1) := Int.pow_succ (x + 1) d
    rw [hpow, ih, Int.mul_add, Int.mul_one, ← sumInt_mul_right]
    have hsplit1 :
        sumInt (d + 1) (fun j => (choose d j : Int) * x ^ j * x) =
        sumInt d (fun j => (choose d j : Int) * x ^ (j + 1)) +
        (choose d d : Int) * x ^ (d + 1) := by
      change sumInt d (fun j => (choose d j : Int) * x ^ j * x) +
          (choose d d : Int) * x ^ d * x = _
      have hc : sumInt d (fun j => (choose d j : Int) * x ^ j * x)
          = sumInt d (fun j => (choose d j : Int) * x ^ (j + 1)) := by
        apply sumInt_congr
        intro j _
        rw [Int.mul_assoc, ← Int.pow_succ]
      rw [hc, Int.mul_assoc, ← Int.pow_succ]
    have hsplit2 :
        sumInt (d + 1) (fun j => (choose d j : Int) * x ^ j) =
        (choose d 0 : Int) * x ^ 0 +
        sumInt d (fun j => (choose d (j + 1) : Int) * x ^ (j + 1)) :=
      sumInt_succ_head d (fun j => (choose d j : Int) * x ^ j)
    have hsplit_rhs :
        sumInt (d + 2) (fun j => (choose (d + 1) j : Int) * x ^ j) =
        (choose (d + 1) 0 : Int) * x ^ 0 +
        sumInt d (fun j => (choose (d + 1) (j + 1) : Int) * x ^ (j + 1)) +
        (choose (d + 1) (d + 1) : Int) * x ^ (d + 1) := by
      change sumInt (d + 1) (fun j => (choose (d + 1) j : Int) * x ^ j) +
          (choose (d + 1) (d + 1) : Int) * x ^ (d + 1) = _
      rw [sumInt_succ_head d (fun j => (choose (d + 1) j : Int) * x ^ j)]
    rw [hsplit1, hsplit2, hsplit_rhs]
    have hmid :
        sumInt d (fun j => (choose d j : Int) * x ^ (j + 1)) +
        sumInt d (fun j => (choose d (j + 1) : Int) * x ^ (j + 1)) =
        sumInt d (fun j => (choose (d + 1) (j + 1) : Int) * x ^ (j + 1)) := by
      rw [← sumInt_add]
      apply sumInt_congr
      intro j _
      have hpas : (choose (d + 1) (j + 1) : Int) = (choose d j : Int) + (choose d (j + 1) : Int) := by
        simp [choose, Int.natCast_add]
      rw [hpas, Int.add_mul]
    rw [choose_zero d, choose_zero (d + 1), choose_self d, choose_self (d + 1)]
    omega

/-- Forward difference of x^d has degree d-1 with leading coefficient d. -/
theorem fdiff_pow (d : Nat) (k : Nat) :
    fdiff (fun x => (x : Int) ^ d) k =
    sumInt d (fun j => (choose d j : Int) * (k : Int) ^ j) := by
  simp only [fdiff]
  have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
  rw [hcast, int_add_one_pow]
  change sumInt d (fun j => (choose d j : Int) * (k : Int) ^ j) + (choose d d : Int) * (k : Int) ^ d - (k : Int) ^ d = _
  rw [choose_self]
  have h1 : ((1 : Nat) : Int) * (k : Int) ^ d = (k : Int) ^ d := Int.one_mul _
  rw [h1]
  omega

/-- Finite Difference Vanishing Theorem: for d < r, Delta^r (x^d) = 0 everywhere! -/
theorem fdiffIter_pow_lt (r d : Nat) (h : d < r) (k : Nat) :
    fdiffIter r (fun x => (x : Int) ^ d) k = 0 := by
  induction r generalizing d k with
  | zero => omega
  | succ r ih =>
    simp only [fdiffIter]
    have hfun : fdiff (fun (x : Nat) => (x : Int) ^ d) =
        fun (x : Nat) => sumInt d (fun j => (choose d j : Int) * (x : Int) ^ j) := by
      funext x
      exact fdiff_pow d x
    rw [hfun, fdiffIter_sumInt]
    have hzero : sumInt d (fun j => fdiffIter r (fun (x : Nat) => (choose d j : Int) * (x : Int) ^ j) k) =
        sumInt d (fun _ => 0) := by
      apply sumInt_congr
      intro j hj
      rw [fdiffIter_mul_const, ih j (by omega) k, Int.mul_zero]
    rw [hzero, sumInt_zero]

/-- Finite Difference Leading-Term Theorem: Delta^r (x^r) = r! everywhere! -/
theorem fdiffIter_pow_eq (r : Nat) (k : Nat) :
    fdiffIter r (fun x => (x : Int) ^ r) k = (fact r : Int) := by
  induction r generalizing k with
  | zero =>
    simp [fdiffIter, fact]
  | succ r ih =>
    simp only [fdiffIter]
    have hfun : fdiff (fun (x : Nat) => (x : Int) ^ (r + 1)) =
        fun (x : Nat) => sumInt (r + 1) (fun j => (choose (r + 1) j : Int) * (x : Int) ^ j) := by
      funext x
      exact fdiff_pow (r + 1) x
    rw [hfun, fdiffIter_sumInt]
    change sumInt r (fun j => fdiffIter r (fun (x : Nat) => (choose (r + 1) j : Int) * (x : Int) ^ j) k) +
        fdiffIter r (fun (x : Nat) => (choose (r + 1) r : Int) * (x : Int) ^ r) k = _
    have hlow : sumInt r (fun j => fdiffIter r (fun (x : Nat) => (choose (r + 1) j : Int) * (x : Int) ^ j) k) =
        sumInt r (fun _ => 0) := by
      apply sumInt_congr
      intro j hj
      rw [fdiffIter_mul_const, fdiffIter_pow_lt r j hj k, Int.mul_zero]
    rw [hlow, sumInt_zero, Int.zero_add, fdiffIter_mul_const, ih k]
    have hchoose_top : choose (r + 1) r = r + 1 := by
      clear ih hfun hlow
      induction r with
      | zero => rfl
      | succ m ihm =>
        change choose (m + 1) m + choose (m + 1) (m + 1) = m + 2
        rw [ihm, choose_self]
    rw [hchoose_top]
    simp only [fact, Int.natCast_mul]

/-- Scalar Finite Difference Identity in explicit binomial sum form:
    sum_{j=0}^r (-1)^{r-j} C(r, j) * j^d = (if d = r then r! else 0) for d <= r! -/
theorem scalar_finite_diff_identity (r d : Nat) (hd : d <= r) :
    sumInt (r + 1) (fun j => altSign (r - j) * (choose r j : Int) * (j : Int) ^ d) =
    if d = r then (fact r : Int) else 0 := by
  have hcf := fdiffIter_closed_form r (fun x => (x : Int) ^ d) 0
  have hzero : sumInt (r + 1) (fun j => altSign (r - j) * (choose r j : Int) * ((0 + j : Nat) : Int) ^ d)
      = sumInt (r + 1) (fun j => altSign (r - j) * (choose r j : Int) * (j : Int) ^ d) := by
    apply sumInt_congr
    intro j _
    rw [Nat.zero_add]
  rw [hzero] at hcf
  rw [← hcf]
  by_cases heq : d = r
  · subst heq
    simp [fdiffIter_pow_eq]
  · have hlt : d < r := by omega
    simp [heq, fdiffIter_pow_lt r d hlt 0]

end CatalyticSTCONN
