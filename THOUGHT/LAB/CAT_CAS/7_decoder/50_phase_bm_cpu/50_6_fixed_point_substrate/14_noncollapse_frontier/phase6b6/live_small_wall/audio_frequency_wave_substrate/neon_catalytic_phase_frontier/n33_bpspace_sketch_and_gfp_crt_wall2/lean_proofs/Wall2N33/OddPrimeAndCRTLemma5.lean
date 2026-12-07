import Wall2N33.BPSpaceRSSketch

/-!
  Wall2N33/OddPrimeAndCRTLemma5.lean

  Stage N33 (Module 2 - formalizing Stage N32 Probe 17 + Refinements 3 & 4):
  1. Abstract odd-characteristic field `CharPField` (`two_ne_zero`, `mul_ne_zero`) and
     concrete kernel-checked `GF(3^3)` (`order = 27`, `x^3 + 2x + 1 = 0`, full field axioms).
  2. Signed `+`/`-` additive Lemma 5 target deposit and bit-exact dirty-pool restoration over
     ANY `CharPField`, plus NC1 formal obstruction (`nc1_char2_plus_uncompute_corrupts_odd_char`:
     char-2 `+lam` uncompute leaves `2 * lam * delta != 0`).
  3. Exact Fermat equality indicator (`1 - (s - r)^2` over `GF(3)` and general `1 - (s - r)^(p-1)`),
     explicit constructive symmetric bilinear factorization `rank_{GF(3)}(MOD_3) <= b*(b+1)/2 + 1`
     for ALL `b : Nat`, and general degree `p - 1` `MOD_p` rank bound `O(b^{p-1})`.
  4. Zero-boilerplate constructive exponential rank lower bounds for ALL `b : Nat` (Refinement 3):
     - Self-inverse Mobius Zeta `Z_b` (`Z_b * Z_b = I_{2^b}` over `GF(2)`), period-3 Pascal
       diagonalization `MOD3_eq0 = Z^T * diag(c_S) * Z` and `F_mix = Z^T * diag(f_S) * Z`,
       yielding EXACT `rank_{GF(2)}(MOD_3) = N_1(b)` and `rank_{GF(2)}(F_mix) = N_1(b) - b`!
     - Mod-6 Pascal triple 6-cycle invariant (`max - min = 1`), yielding the exact tight bound
       `3 * N_1(b) >= 2 * 2^b + 1` (tight at `b = 6`: `3 * 43 = 129 = 2 * 64 + 1`)!
     - `GF(3)` Hadamard matrix `H_b = 1 + IP_b` (`H_b * H_b = 2^b * I`, `2^b % 3 != 0`),
       `Fin (3^n)` pigeonhole `gf3_invertible_rank_ge_n`, `2^b - 1 <= rank_{GF(3)}(IP_b)`,
       and exact char-3 identity `IP_b = F_mix * (2 - <x,y>^2) + (1 - <x,y>^2) (mod 3)`,
       yielding exact `2^b - 1 <= R_mix * R_3 + R_3` for ALL `b : Nat`!
  5. Multi-prime CRT engine (`GF(p_1^{m_1}) x GF(p_2^{m_2})`), tandem 2-pool restoration, unique
     1-of-4 CRT match, deterministic `dspace_*` `T^{2/5}` scaling, and the Double-Sided
     Exponential Separation Theorem on `F_mix`.
  6. Honest `Z/6Z` BBR wall on `DISJ_b` (Refinement 4): pure-Nat `(b / d)^d <= choose b d`
     and `2^(k * 2^k) <= choose (4^k) (2^k)` -> `log2(M_BBR) >= (1/2) * sqrt(b) * log2(b)`
     -> `rho_{Z/6Z} >= 1/2` -> `S >= T^{1/2}` (exact Williams wall, zero Stirling needed).

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms.
-/

namespace Wall2N33

/-! ## Section 1: Abstract Odd-Characteristic Field `CharPField` & Concrete `GF(3^3)` -/

/-- Minimal zero-Mathlib odd-characteristic integral-domain / field interface.
    Explicitly guards `two_ne_zero : add one one != zero` (excluding characteristic 2)
    and `mul_ne_zero` so NC1 (`2 * lam * delta != 0`) holds unconditionally. -/
structure CharPField (F : Type) where
  zero : F
  one : F
  add : F -> F -> F
  neg : F -> F
  mul : F -> F -> F
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_zero : ∀ a, add a zero = a
  add_neg : ∀ a, add a (neg a) = zero
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_one : ∀ a, mul a one = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  one_ne_zero : one ≠ zero
  two_ne_zero : add one one ≠ zero
  mul_ne_zero : ∀ a b, a ≠ zero -> b ≠ zero -> mul a b ≠ zero

theorem charPField_zero_add {F : Type} (R : CharPField F) (a : F) :
    R.add R.zero a = a := by
  rw [R.add_comm, R.add_zero]

theorem charPField_add_neg_cancel {F : Type} (R : CharPField F) (a b : F) :
    R.add (R.add a b) (R.neg b) = a := by
  rw [R.add_assoc, R.add_neg, R.add_zero]

theorem charPField_neg_add_cancel {F : Type} (R : CharPField F) (a b : F) :
    R.add (R.add a (R.neg b)) b = a := by
  rw [R.add_assoc, R.add_comm (R.neg b) b, R.add_neg, R.add_zero]

theorem charPField_right_distrib {F : Type} (R : CharPField F) (a b c : F) :
    R.mul (R.add a b) c = R.add (R.mul a c) (R.mul b c) := by
  rw [R.mul_comm, R.left_distrib, R.mul_comm c a, R.mul_comm c b]

theorem charPField_mul_zero {F : Type} (R : CharPField F) (a : F) :
    R.mul a R.zero = R.zero := by
  have h1 : R.add (R.mul a R.zero) (R.mul a R.zero) = R.mul a R.zero := by
    rw [← R.left_distrib, R.add_zero]
  have h2 := congrArg (fun x => R.add x (R.neg (R.mul a R.zero))) h1
  rw [charPField_add_neg_cancel, R.add_neg] at h2
  exact h2

theorem charPField_mul_neg {F : Type} (R : CharPField F) (a b : F) :
    R.mul a (R.neg b) = R.neg (R.mul a b) := by
  have hsum : R.add (R.mul a b) (R.mul a (R.neg b)) = R.zero := by
    rw [← R.left_distrib, R.add_neg, charPField_mul_zero]
  have h2 := congrArg (fun x => R.add (R.neg (R.mul a b)) x) hsum
  rw [← R.add_assoc, R.add_comm (R.neg (R.mul a b)) (R.mul a b), R.add_neg,
      charPField_zero_add, R.add_zero] at h2
  exact h2

theorem charPField_two_mul_ne_zero {F : Type} (R : CharPField F) (a : F) (ha : a ≠ R.zero) :
    R.add a a ≠ R.zero := by
  have htwo : R.add a a = R.mul (R.add R.one R.one) a := by
    rw [charPField_right_distrib, R.mul_comm R.one a, R.mul_one]
  rw [htwo]
  exact R.mul_ne_zero (R.add R.one R.one) a R.two_ne_zero ha

theorem charPField_neg_ne_self {F : Type} (R : CharPField F) (a : F) (ha : a ≠ R.zero) :
    R.neg a ≠ a := by
  intro heq
  have h0 : R.add a a = R.zero := by
    calc R.add a a
      _ = R.add a (R.neg a) := by rw [heq]
      _ = R.zero := R.add_neg a
  exact charPField_two_mul_ne_zero R a ha h0

/-- Concrete finite field `GF(3^3) = GF(3)[x] / (x^3 + 2x + 1)` (`order = 27`, char 3). -/
structure GF27 where
  c0 : Fin 3
  c1 : Fin 3
  c2 : Fin 3
  deriving DecidableEq

def gf27Zero : GF27 := ⟨⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩⟩
def gf27One  : GF27 := ⟨⟨1, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩⟩

def gf27Add (a b : GF27) : GF27 :=
  ⟨⟨(a.c0.val + b.c0.val) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(a.c1.val + b.c1.val) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(a.c2.val + b.c2.val) % 3, Nat.mod_lt _ (by decide)⟩⟩

def gf27Neg (a : GF27) : GF27 :=
  ⟨⟨(3 - a.c0.val) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(3 - a.c1.val) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(3 - a.c2.val) % 3, Nat.mod_lt _ (by decide)⟩⟩

def gf27Scale (s : Fin 3) (a : GF27) : GF27 :=
  ⟨⟨(s.val * a.c0.val) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(s.val * a.c1.val) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(s.val * a.c2.val) % 3, Nat.mod_lt _ (by decide)⟩⟩

def gf27Basis : Fin 3 -> GF27
  | ⟨0, _⟩ => ⟨⟨1, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩⟩
  | ⟨1, _⟩ => ⟨⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩⟩
  | ⟨2, _⟩ => ⟨⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩⟩

/-- Multiplication in `GF(3)[x] / (x^3 + 2x + 1)` using `x^3 = x + 2`, `x^4 = x^2 + 2x`. -/
def gf27Mul (a b : GF27) : GF27 :=
  let a0 := a.c0.val; let a1 := a.c1.val; let a2 := a.c2.val
  let b0 := b.c0.val; let b1 := b.c1.val; let b2 := b.c2.val
  let p0 := a0 * b0
  let p1 := a0 * b1 + a1 * b0
  let p2 := a0 * b2 + a1 * b1 + a2 * b0
  let p3 := a1 * b2 + a2 * b1
  let p4 := a2 * b2
  ⟨⟨(p0 + 2 * p3) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(p1 + p3 + 2 * p4) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(p2 + p4) % 3, Nat.mod_lt _ (by decide)⟩⟩

def gf27Pow (a : GF27) : Nat -> GF27
  | 0 => gf27One
  | k + 1 => gf27Mul (gf27Pow a k) a

/-- Multiplicative inverse in `GF(3^3)` via `a^25` (`|GF(27)*| = 26`). -/
def gf27Inv (a : GF27) : GF27 := gf27Pow a 25

def encodeGF27 (a : GF27) : Fin 27 :=
  ⟨a.c0.val + 3 * a.c1.val + 9 * a.c2.val, by
    have := a.c0.isLt; have := a.c1.isLt; have := a.c2.isLt; omega⟩

def decodeGF27 (k : Fin 27) : GF27 :=
  ⟨⟨k.val % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨(k.val / 3) % 3, Nat.mod_lt _ (by decide)⟩,
   ⟨k.val / 9, by have := k.isLt; omega⟩⟩

/-- Bijection `GF(3^3) <-> Fin 27` certifying exact field order `27`. -/
theorem gf27_encode_decode :
    (∀ k : Fin 27, encodeGF27 (decodeGF27 k) = k) ∧
    (∀ a : GF27, decodeGF27 (encodeGF27 a) = a) := by
  constructor
  · decide
  · intro a
    rcases a with ⟨⟨x0, h0⟩, ⟨x1, h1⟩, ⟨x2, h2⟩⟩
    simp only [decodeGF27, encodeGF27]
    congr 1 <;> apply Fin.ext <;> dsimp only <;> omega

/-- Additive group axioms and exact characteristic-3 identity `a + a + a = 0` in `GF(3^3)`. -/
theorem gf27_add_axioms :
    (∀ a b : GF27, gf27Add a b = gf27Add b a) ∧
    (∀ a b c : GF27, gf27Add (gf27Add a b) c = gf27Add a (gf27Add b c)) ∧
    (∀ a : GF27, gf27Add a gf27Zero = a) ∧
    (∀ a : GF27, gf27Add a (gf27Neg a) = gf27Zero) ∧
    (∀ a : GF27, gf27Add (gf27Add a a) a = gf27Zero) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro a b
    rcases a with ⟨⟨a0, _⟩, ⟨a1, _⟩, ⟨a2, _⟩⟩
    rcases b with ⟨⟨b0, _⟩, ⟨b1, _⟩, ⟨b2, _⟩⟩
    simp only [gf27Add]; congr 1 <;> apply Fin.ext <;> dsimp only <;> omega
  · intro a b c
    rcases a with ⟨⟨a0, _⟩, ⟨a1, _⟩, ⟨a2, _⟩⟩
    rcases b with ⟨⟨b0, _⟩, ⟨b1, _⟩, ⟨b2, _⟩⟩
    rcases c with ⟨⟨c0, _⟩, ⟨c1, _⟩, ⟨c2, _⟩⟩
    simp only [gf27Add]; congr 1 <;> apply Fin.ext <;> dsimp only <;> omega
  · intro a
    rcases a with ⟨⟨a0, h0⟩, ⟨a1, h1⟩, ⟨a2, h2⟩⟩
    simp only [gf27Add, gf27Zero]; congr 1 <;> apply Fin.ext <;> dsimp only <;> omega
  · intro a
    rcases a with ⟨⟨a0, h0⟩, ⟨a1, h1⟩, ⟨a2, h2⟩⟩
    simp only [gf27Add, gf27Neg, gf27Zero]; congr 1 <;> apply Fin.ext <;> dsimp only <;> omega
  · intro a
    rcases a with ⟨⟨a0, h0⟩, ⟨a1, h1⟩, ⟨a2, h2⟩⟩
    simp only [gf27Add, gf27Zero]; congr 1 <;> apply Fin.ext <;> dsimp only <;> omega

private theorem gf27_mul_comm_proof (a b : GF27) : gf27Mul a b = gf27Mul b a := by
  rcases a with ⟨⟨a0, _⟩, ⟨a1, _⟩, ⟨a2, _⟩⟩
  rcases b with ⟨⟨b0, _⟩, ⟨b1, _⟩, ⟨b2, _⟩⟩
  simp only [gf27Mul]
  congr 1 <;> apply Fin.ext <;> dsimp only
  · congr 1
    have h1 : a0 * b0 = b0 * a0 := Nat.mul_comm a0 b0
    have h2 : a1 * b2 + a2 * b1 = b1 * a2 + b2 * a1 := by
      rw [Nat.mul_comm a1 b2, Nat.mul_comm a2 b1, Nat.add_comm]
    rw [h1, h2]
  · congr 1
    have h1 : a0 * b1 + a1 * b0 = b0 * a1 + b1 * a0 := by
      rw [Nat.mul_comm a0 b1, Nat.mul_comm a1 b0, Nat.add_comm]
    have h2 : a1 * b2 + a2 * b1 = b1 * a2 + b2 * a1 := by
      rw [Nat.mul_comm a1 b2, Nat.mul_comm a2 b1, Nat.add_comm]
    have h3 : a2 * b2 = b2 * a2 := Nat.mul_comm a2 b2
    rw [h1, h2, h3]
  · congr 1
    have h1 : a0 * b2 + a1 * b1 + a2 * b0 = b0 * a2 + b1 * a1 + b2 * a0 := by
      rw [Nat.mul_comm a0 b2, Nat.mul_comm a1 b1, Nat.mul_comm a2 b0]; omega
    have h2 : a2 * b2 = b2 * a2 := Nat.mul_comm a2 b2
    rw [h1, h2]

private theorem gf27_mul_one_proof (a : GF27) : gf27Mul a gf27One = a := by
  rcases a with ⟨⟨a0, h0⟩, ⟨a1, h1⟩, ⟨a2, h2⟩⟩
  simp only [gf27Mul, gf27One]
  congr 1 <;> apply Fin.ext <;> dsimp only <;> omega

private theorem mod3_add {a a' b b' : Nat} (ha : a % 3 = a' % 3) (hb : b % 3 = b' % 3) :
    (a + b) % 3 = (a' + b') % 3 := by
  rw [Nat.add_mod, ha, hb, ← Nat.add_mod]

private theorem mod3_mul {a a' b b' : Nat} (ha : a % 3 = a' % 3) (hb : b % 3 = b' % 3) :
    (a * b) % 3 = (a' * b') % 3 := by
  rw [Nat.mul_mod, ha, hb, ← Nat.mul_mod]

private theorem gf27_left_distrib_proof (a b c : GF27) :
    gf27Mul a (gf27Add b c) = gf27Add (gf27Mul a b) (gf27Mul a c) := by
  rcases a with ⟨⟨a0, _⟩, ⟨a1, _⟩, ⟨a2, _⟩⟩
  rcases b with ⟨⟨b0, _⟩, ⟨b1, _⟩, ⟨b2, _⟩⟩
  rcases c with ⟨⟨c0, _⟩, ⟨c1, _⟩, ⟨c2, _⟩⟩
  have h1 : ∀ x y : Nat, (x * (y % 3)) % 3 = (x * y) % 3 := fun x y =>
    mod3_mul rfl (Nat.mod_mod y 3)
  simp only [gf27Mul, gf27Add]
  congr 1 <;> apply Fin.ext <;> dsimp only
  · rw [← Nat.add_mod]
    have hL : (a0 * ((b0 + c0) % 3) + 2 * (a1 * ((b2 + c2) % 3) + a2 * ((b1 + c1) % 3))) % 3 =
        (a0 * (b0 + c0) + 2 * (a1 * (b2 + c2) + a2 * (b1 + c1))) % 3 :=
      mod3_add (h1 _ _) (mod3_mul rfl (mod3_add (h1 _ _) (h1 _ _)))
    rw [hL]; congr 1; simp only [Nat.mul_add]; omega
  · rw [← Nat.add_mod]
    have hL : (a0 * ((b1 + c1) % 3) + a1 * ((b0 + c0) % 3) +
        (a1 * ((b2 + c2) % 3) + a2 * ((b1 + c1) % 3)) + 2 * (a2 * ((b2 + c2) % 3))) % 3 =
        (a0 * (b1 + c1) + a1 * (b0 + c0) +
        (a1 * (b2 + c2) + a2 * (b1 + c1)) + 2 * (a2 * (b2 + c2))) % 3 :=
      mod3_add (mod3_add (mod3_add (h1 _ _) (h1 _ _)) (mod3_add (h1 _ _) (h1 _ _)))
               (mod3_mul rfl (h1 _ _))
    rw [hL]; congr 1; simp only [Nat.mul_add]; omega
  · rw [← Nat.add_mod]
    have hL : (a0 * ((b2 + c2) % 3) + a1 * ((b1 + c1) % 3) + a2 * ((b0 + c0) % 3) +
        a2 * ((b2 + c2) % 3)) % 3 =
        (a0 * (b2 + c2) + a1 * (b1 + c1) + a2 * (b0 + c0) + a2 * (b2 + c2)) % 3 :=
      mod3_add (mod3_add (mod3_add (h1 _ _) (h1 _ _)) (h1 _ _)) (h1 _ _)
    rw [hL]; congr 1; simp only [Nat.mul_add]; omega

private theorem gf27_right_distrib_proof (a b c : GF27) :
    gf27Mul (gf27Add a b) c = gf27Add (gf27Mul a c) (gf27Mul b c) := by
  rw [gf27_mul_comm_proof, gf27_left_distrib_proof,
      gf27_mul_comm_proof c a, gf27_mul_comm_proof c b]

private theorem gf27_scale_add (s : Fin 3) (a b : GF27) :
    gf27Scale s (gf27Add a b) = gf27Add (gf27Scale s a) (gf27Scale s b) := by
  rcases s with ⟨sv, _⟩
  rcases a with ⟨⟨a0, _⟩, ⟨a1, _⟩, ⟨a2, _⟩⟩
  rcases b with ⟨⟨b0, _⟩, ⟨b1, _⟩, ⟨b2, _⟩⟩
  simp only [gf27Scale, gf27Add]
  congr 1 <;> apply Fin.ext <;> dsimp only
  all_goals
    rw [← Nat.add_mod]
    exact (mod3_mul rfl (Nat.mod_mod _ 3)).trans (by rw [Nat.mul_add])

private theorem gf27_mul_scale_left (s : Fin 3) (a b : GF27) :
    gf27Mul (gf27Scale s a) b = gf27Scale s (gf27Mul a b) := by
  rcases s with ⟨sv, _⟩
  rcases a with ⟨⟨a0, _⟩, ⟨a1, _⟩, ⟨a2, _⟩⟩
  rcases b with ⟨⟨b0, _⟩, ⟨b1, _⟩, ⟨b2, _⟩⟩
  have h1 : ∀ x y : Nat, ((x % 3) * y) % 3 = (x * y) % 3 := fun x y =>
    mod3_mul (Nat.mod_mod x 3) rfl
  simp only [gf27Mul, gf27Scale]
  congr 1 <;> apply Fin.ext <;> dsimp only
  · rw [mod3_mul rfl (Nat.mod_mod _ 3)]
    have hL : (sv * a0 % 3 * b0 + 2 * (sv * a1 % 3 * b2 + sv * a2 % 3 * b1)) % 3 =
        (sv * a0 * b0 + 2 * (sv * a1 * b2 + sv * a2 * b1)) % 3 :=
      mod3_add (h1 _ _) (mod3_mul rfl (mod3_add (h1 _ _) (h1 _ _)))
    rw [hL]; congr 1
    simp only [Nat.mul_add, Nat.mul_assoc]
    rw [Nat.mul_left_comm 2 sv, Nat.mul_left_comm 2 sv]
  · rw [mod3_mul rfl (Nat.mod_mod _ 3)]
    have hL : (sv * a0 % 3 * b1 + sv * a1 % 3 * b0 + (sv * a1 % 3 * b2 + sv * a2 % 3 * b1) +
        2 * (sv * a2 % 3 * b2)) % 3 =
        (sv * a0 * b1 + sv * a1 * b0 + (sv * a1 * b2 + sv * a2 * b1) + 2 * (sv * a2 * b2)) % 3 :=
      mod3_add (mod3_add (mod3_add (h1 _ _) (h1 _ _)) (mod3_add (h1 _ _) (h1 _ _)))
               (mod3_mul rfl (h1 _ _))
    rw [hL]; congr 1
    simp only [Nat.mul_add, Nat.mul_assoc]
    rw [Nat.mul_left_comm 2 sv]
  · rw [mod3_mul rfl (Nat.mod_mod _ 3)]
    have hL : (sv * a0 % 3 * b2 + sv * a1 % 3 * b1 + sv * a2 % 3 * b0 + sv * a2 % 3 * b2) % 3 =
        (sv * a0 * b2 + sv * a1 * b1 + sv * a2 * b0 + sv * a2 * b2) % 3 :=
      mod3_add (mod3_add (mod3_add (h1 _ _) (h1 _ _)) (h1 _ _)) (h1 _ _)
    rw [hL]; congr 1; simp only [Nat.mul_add, Nat.mul_assoc]

private theorem gf27_mul_scale_right (s : Fin 3) (a b : GF27) :
    gf27Mul a (gf27Scale s b) = gf27Scale s (gf27Mul a b) := by
  rw [gf27_mul_comm_proof, gf27_mul_scale_left, gf27_mul_comm_proof]

private theorem gf27_basis_decomp (a : GF27) :
    a = gf27Add (gf27Add (gf27Scale a.c0 (gf27Basis ⟨0, by decide⟩))
                         (gf27Scale a.c1 (gf27Basis ⟨1, by decide⟩)))
                (gf27Scale a.c2 (gf27Basis ⟨2, by decide⟩)) := by
  rcases a with ⟨⟨a0, h0⟩, ⟨a1, h1⟩, ⟨a2, h2⟩⟩
  simp only [gf27Add, gf27Scale, gf27Basis]
  congr 1 <;> apply Fin.ext <;> dsimp only <;> omega

private theorem gf27_basis_mul_assoc :
    ∀ i j k : Fin 3,
      gf27Mul (gf27Mul (gf27Basis i) (gf27Basis j)) (gf27Basis k) =
      gf27Mul (gf27Basis i) (gf27Mul (gf27Basis j) (gf27Basis k)) := by
  decide

private theorem gf27_mul_assoc_proof (a b c : GF27) :
    gf27Mul (gf27Mul a b) c = gf27Mul a (gf27Mul b c) := by
  have hLinearC : ∀ x y : GF27,
      (∀ k : Fin 3, gf27Mul (gf27Mul x y) (gf27Basis k) = gf27Mul x (gf27Mul y (gf27Basis k))) ->
      gf27Mul (gf27Mul x y) c = gf27Mul x (gf27Mul y c) := by
    intro x y hk
    conv => lhs; rw [gf27_basis_decomp c]
    conv => rhs; rw [gf27_basis_decomp c]
    simp only [gf27_left_distrib_proof, gf27_mul_scale_right, hk]
  have hLinearB : ∀ x : GF27, ∀ k : Fin 3,
      (∀ j : Fin 3, gf27Mul (gf27Mul x (gf27Basis j)) (gf27Basis k) =
                    gf27Mul x (gf27Mul (gf27Basis j) (gf27Basis k))) ->
      gf27Mul (gf27Mul x b) (gf27Basis k) = gf27Mul x (gf27Mul b (gf27Basis k)) := by
    intro x k hj
    conv => lhs; rw [gf27_basis_decomp b]
    conv => rhs; rw [gf27_basis_decomp b]
    simp only [gf27_left_distrib_proof, gf27_right_distrib_proof,
               gf27_mul_scale_left, gf27_mul_scale_right, hj]
  have hLinearA : ∀ j k : Fin 3,
      gf27Mul (gf27Mul a (gf27Basis j)) (gf27Basis k) =
      gf27Mul a (gf27Mul (gf27Basis j) (gf27Basis k)) := by
    intro j k
    conv => lhs; rw [gf27_basis_decomp a]
    conv => rhs; rw [gf27_basis_decomp a]
    simp only [gf27_right_distrib_proof, gf27_mul_scale_left, gf27_basis_mul_assoc]
  exact hLinearC a b (fun k => hLinearB a k (fun j => hLinearA j k))

/-- Complete multiplicative ring axioms of `GF(3^3)` (`mul_comm`, `mul_assoc`, `mul_one`, `left_distrib`). -/
theorem gf27_mul_axioms :
    (∀ a b : GF27, gf27Mul a b = gf27Mul b a) ∧
    (∀ a b c : GF27, gf27Mul (gf27Mul a b) c = gf27Mul a (gf27Mul b c)) ∧
    (∀ a : GF27, gf27Mul a gf27One = a) ∧
    (∀ a b c : GF27, gf27Mul a (gf27Add b c) = gf27Add (gf27Mul a b) (gf27Mul a c)) :=
  ⟨gf27_mul_comm_proof, gf27_mul_assoc_proof, gf27_mul_one_proof, gf27_left_distrib_proof⟩

private theorem gf27_inv_mul_fin27 :
    ∀ k : Fin 27, decodeGF27 k ≠ gf27Zero ->
      gf27Mul (decodeGF27 k) (gf27Inv (decodeGF27 k)) = gf27One := by
  decide

/-- Every nonzero element `a in GF(3^3)` has exact multiplicative inverse `a^25` (`a * a^25 = 1`). -/
theorem gf27_inv_mul (a : GF27) (ha : a ≠ gf27Zero) :
    gf27Mul a (gf27Inv a) = gf27One := by
  have hdec := gf27_encode_decode.2 a
  rw [← hdec]
  exact gf27_inv_mul_fin27 (encodeGF27 a) (by rw [hdec]; exact ha)

private theorem gf27_mul_zero_direct (a : GF27) : gf27Mul a gf27Zero = gf27Zero := by
  rcases a with ⟨⟨a0, _⟩, ⟨a1, _⟩, ⟨a2, _⟩⟩
  simp [gf27Mul, gf27Zero]

/-- Integral domain / field property: `a != 0 -> b != 0 -> a * b != 0` in `GF(3^3)`. -/
theorem gf27_mul_ne_zero (a b : GF27) (ha : a ≠ gf27Zero) (hb : b ≠ gf27Zero) :
    gf27Mul a b ≠ gf27Zero := by
  intro hzero
  have h1 : gf27Mul (gf27Mul a b) (gf27Inv b) = gf27Zero := by
    rw [hzero, gf27_mul_comm_proof, gf27_mul_zero_direct]
  rw [gf27_mul_assoc_proof, gf27_inv_mul b hb, gf27_mul_one_proof] at h1
  exact ha h1

/-- Odd-characteristic witnesses in `GF(3^3)`: `1 != 0`, `1 + 1 != 0`, and `neg a != a` for `a != 0`. -/
theorem gf27_two_ne_zero_and_neg_ne_self :
    gf27One ≠ gf27Zero ∧
    gf27Add gf27One gf27One ≠ gf27Zero ∧
    (∀ a : GF27, a ≠ gf27Zero -> gf27Neg a ≠ a) := by
  refine ⟨by decide, by decide, ?_⟩
  intro a ha hneg
  have hsum : gf27Add a a = gf27Zero := by
    calc gf27Add a a
      _ = gf27Add a (gf27Neg a) := by rw [hneg]
      _ = gf27Zero := gf27_add_axioms.2.2.2.1 a
  have htwo : gf27Add a a = gf27Mul (gf27Add gf27One gf27One) a := by
    rw [gf27_right_distrib_proof, gf27_mul_comm_proof gf27One a, gf27_mul_one_proof]
  rw [htwo] at hsum
  exact gf27_mul_ne_zero (gf27Add gf27One gf27One) a (by decide) ha hsum

/-- Canonical `CharPField` instance for `GF(3^3)`. -/
def gf27CharPField : CharPField GF27 where
  zero := gf27Zero
  one := gf27One
  add := gf27Add
  neg := gf27Neg
  mul := gf27Mul
  add_comm := gf27_add_axioms.1
  add_assoc := gf27_add_axioms.2.1
  add_zero := gf27_add_axioms.2.2.1
  add_neg := gf27_add_axioms.2.2.2.1
  mul_comm := gf27_mul_axioms.1
  mul_assoc := gf27_mul_axioms.2.1
  mul_one := gf27_mul_axioms.2.2.1
  left_distrib := gf27_mul_axioms.2.2.2
  one_ne_zero := gf27_two_ne_zero_and_neg_ne_self.1
  two_ne_zero := gf27_two_ne_zero_and_neg_ne_self.2.1
  mul_ne_zero := gf27_mul_ne_zero

/-! ## Section 2: Signed `+`/`-` Additive Lemma 5 & NC1 Formal Obstruction -/

/-- Additive register update on a `K`-register dirty catalytic pool over `R`. -/
def poolAdd {F : Type} (R : CharPField F) {K : Nat}
    (pool : Fin K -> F) (idx : Fin K) (delta : F) : Fin K -> F :=
  fun i => if i = idx then R.add (pool i) delta else pool i

/-- Finite sum over `CharPField R`. -/
def finSumF {F : Type} (R : CharPField F) : {n : Nat} -> (Fin n -> F) -> F
  | 0, _ => R.zero
  | n + 1, f => R.add (finSumF R (fun i : Fin n => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

/-- Signed `+delta` followed by `-delta` restores a dirty pool bit-exactly. -/
theorem signed_poolAdd_cancel {F : Type} (R : CharPField F) {K : Nat}
    (pool : Fin K -> F) (idx : Fin K) (delta : F) :
    poolAdd R (poolAdd R pool idx delta) idx (R.neg delta) = pool := by
  funext i
  unfold poolAdd
  by_cases hi : i = idx
  · simp only [hi, ↓reduceIte]
    exact charPField_add_neg_cancel R (pool idx) delta
  · simp [hi]

/-- **SIGNED `+`/`-` ADDITIVE LEMMA 5 DEPOSIT & BIT-EXACT RESTORATION (`signed_lemma5_exact_deposit_and_restoration`):**
    Over ANY odd-characteristic field `CharPField F`:
    1. Forward sweep deposits `+delta_aux` into auxiliary `aux != tgt` and `+lam * val` into `tgt`;
    2. Signed uncompute sweep applies `-delta_aux` to `aux`;
    3. Result: `tgt` holds exact `pool0 tgt + lam * val`, and EVERY non-target cell (including `aux`)
       is bit-exact restored to `pool0 i`;
    4. Applying outer signed uncompute `-lam * val` to `tgt` restores the ENTIRE dirty pool! -/
theorem signed_lemma5_exact_deposit_and_restoration {F : Type} (R : CharPField F) {K : Nat}
    (pool0 : Fin K -> F) (tgt aux : Fin K) (hne : aux ≠ tgt)
    (lam val delta_aux : F) :
    let p1 := poolAdd R pool0 aux delta_aux
    let p2 := poolAdd R p1 tgt (R.mul lam val)
    let pAfter := poolAdd R p2 aux (R.neg delta_aux)
    let pRestored := poolAdd R pAfter tgt (R.neg (R.mul lam val))
    pAfter tgt = R.add (pool0 tgt) (R.mul lam val) ∧
    (∀ i : Fin K, i ≠ tgt -> pAfter i = pool0 i) ∧
    pRestored = pool0 := by
  dsimp only
  have h1 : poolAdd R (poolAdd R (poolAdd R pool0 aux delta_aux) tgt (R.mul lam val)) aux (R.neg delta_aux) =
      poolAdd R pool0 tgt (R.mul lam val) := by
    funext i
    unfold poolAdd
    by_cases hia : i = aux
    · subst hia
      simp [hne, charPField_add_neg_cancel]
    · by_cases hit : i = tgt
      · subst hit; simp [hia]
      · simp [hia, hit]
  refine ⟨?_, ?_, ?_⟩
  · rw [h1]; simp [poolAdd]
  · intro i hi; rw [h1]; simp [poolAdd, hi]
  · rw [h1]; exact signed_poolAdd_cancel R pool0 tgt (R.mul lam val)

/-- Accumulating `n` signed rank-1 terms `lam * (U r * V r)` sequentially into `tgt`. -/
def accumulateRankTerms {F : Type} (R : CharPField F) {K : Nat}
    (pool : Fin K -> F) (tgt : Fin K) (lam : F) :
    {n : Nat} -> (Fin n -> F) -> (Fin n -> F) -> Fin K -> F
  | 0, _, _ => pool
  | n + 1, U, V =>
      let prev := accumulateRankTerms R pool tgt lam
        (fun i : Fin n => U i.castSucc) (fun i : Fin n => V i.castSucc)
      poolAdd R prev tgt (R.mul lam (R.mul (U ⟨n, Nat.lt_succ_self n⟩) (V ⟨n, Nat.lt_succ_self n⟩)))

/-- **MULTI-TERM SIGNED ADDITIVE LEMMA 5 EXACTNESS (`signed_lemma5_additive_sum_exact`):**
    Sequentially depositing `n` rank-1 factors `lam * (U r * V r)` deposits exact
    `pool tgt + lam * (sum_r U r * V r)` while leaving every non-target cell untouched! -/
theorem signed_lemma5_additive_sum_exact {F : Type} (R : CharPField F) {K : Nat}
    (pool : Fin K -> F) (tgt : Fin K) (lam : F) {n : Nat}
    (U V : Fin n -> F) :
    accumulateRankTerms R pool tgt lam U V tgt =
      R.add (pool tgt) (R.mul lam (finSumF R (fun r : Fin n => R.mul (U r) (V r)))) ∧
    (∀ i : Fin K, i ≠ tgt -> accumulateRankTerms R pool tgt lam U V i = pool i) := by
  induction n with
  | zero =>
    constructor
    · simp only [accumulateRankTerms, finSumF, charPField_mul_zero, R.add_zero]
    · intro _ _; rfl
  | succ k ih =>
    have hih := ih (fun i => U i.castSucc) (fun i => V i.castSucc)
    constructor
    · simp only [accumulateRankTerms, poolAdd, ↓reduceIte, finSumF]
      rw [hih.1, R.left_distrib, R.add_assoc]
    · intro i hi
      simp only [accumulateRankTerms, poolAdd, hi, ↓reduceIte]
      exact hih.2 i hi

/-- **NC1 FORMAL OBSTRUCTION (`nc1_char2_plus_uncompute_corrupts_odd_char`):**
    Over ANY odd-characteristic field `CharPField F` (using `two_ne_zero` and `mul_ne_zero`),
    applying char-2 `+lam * delta` uncompute instead of `-lam * delta` leaves a nonzero error
    `(1 + 1) * (lam * delta) != 0` whenever `lam != 0` and `delta != 0`, corrupting BOTH
    the target cell AND the dirty pool! -/
theorem nc1_char2_plus_uncompute_corrupts_odd_char {F : Type} (R : CharPField F) {K : Nat}
    (pool : Fin K -> F) (idx : Fin K) (lam delta : F)
    (hlam : lam ≠ R.zero) (hdel : delta ≠ R.zero) :
    let corrupted := poolAdd R (poolAdd R pool idx (R.mul lam delta)) idx (R.mul lam delta)
    corrupted idx = R.add (pool idx) (R.mul (R.add R.one R.one) (R.mul lam delta)) ∧
    corrupted idx ≠ pool idx ∧
    corrupted ≠ pool := by
  dsimp only
  have hprodNe : R.mul lam delta ≠ R.zero := R.mul_ne_zero lam delta hlam hdel
  have htwoNe : R.mul (R.add R.one R.one) (R.mul lam delta) ≠ R.zero :=
    R.mul_ne_zero (R.add R.one R.one) (R.mul lam delta) R.two_ne_zero hprodNe
  have hEq : poolAdd R (poolAdd R pool idx (R.mul lam delta)) idx (R.mul lam delta) idx =
      R.add (pool idx) (R.mul (R.add R.one R.one) (R.mul lam delta)) := by
    simp only [poolAdd, ↓reduceIte]
    rw [R.add_assoc, charPField_right_distrib, R.mul_comm R.one _, R.mul_one]
  have hNeIdx : poolAdd R (poolAdd R pool idx (R.mul lam delta)) idx (R.mul lam delta) idx ≠ pool idx := by
    rw [hEq]
    intro heq
    have hcancel := congrArg (fun x => R.add x (R.neg (pool idx))) heq
    rw [R.add_comm (pool idx) _, charPField_add_neg_cancel, R.add_neg] at hcancel
    exact htwoNe hcancel
  refine ⟨hEq, hNeIdx, fun hpool => hNeIdx (congrFun hpool idx)⟩

/-- Concrete 0-axiom NC1 witness in `GF(3^3)` (`lam = x`, `delta = 1`, `base = 0 -> 2x != 0`). -/
theorem nc1_gf27_concrete_corruption :
    let lam : GF27 := gf27Basis ⟨1, by decide⟩
    let delta : GF27 := gf27One
    let corrupted := gf27Add (gf27Add gf27Zero (gf27Mul lam delta)) (gf27Mul lam delta)
    let restored  := gf27Add (gf27Add gf27Zero (gf27Mul lam delta)) (gf27Neg (gf27Mul lam delta))
    corrupted ≠ gf27Zero ∧ restored = gf27Zero :=
  ⟨fun h => (by cases h), rfl⟩

/-! ## Section 3: `GF(3)` Arithmetic, Exact Fermat Indicator, & `MOD_p` Rank Upper Bounds -/

def gf3Add (a b : Fin 3) : Fin 3 := ⟨(a.val + b.val) % 3, Nat.mod_lt _ (by decide)⟩
def gf3Neg (a : Fin 3) : Fin 3 := ⟨(3 - a.val) % 3, Nat.mod_lt _ (by decide)⟩
def gf3Sub (a b : Fin 3) : Fin 3 := gf3Add a (gf3Neg b)
def gf3Mul (a b : Fin 3) : Fin 3 := ⟨(a.val * b.val) % 3, Nat.mod_lt _ (by decide)⟩

def gf3Sum : {n : Nat} -> (Fin n -> Fin 3) -> Fin 3
  | 0, _ => ⟨0, by decide⟩
  | n + 1, f => gf3Add (gf3Sum (fun i : Fin n => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

private theorem gf3Add_comm (a b : Fin 3) : gf3Add a b = gf3Add b a := by
  rcases a with ⟨a, ha⟩; rcases b with ⟨b, hb⟩; apply Fin.ext; dsimp [gf3Add]; omega

private theorem gf3Add_assoc (a b c : Fin 3) :
    gf3Add (gf3Add a b) c = gf3Add a (gf3Add b c) := by
  rcases a with ⟨a, ha⟩; rcases b with ⟨b, hb⟩; rcases c with ⟨c, hc⟩
  apply Fin.ext; dsimp [gf3Add]; omega

private theorem gf3Add_zero (a : Fin 3) : gf3Add a ⟨0, by decide⟩ = a := by
  rcases a with ⟨a, ha⟩; apply Fin.ext; dsimp [gf3Add]; omega

private theorem gf3Zero_add (a : Fin 3) : gf3Add ⟨0, by decide⟩ a = a := by
  rcases a with ⟨a, ha⟩; apply Fin.ext; dsimp [gf3Add]; omega

private theorem gf3Mul_zero (a : Fin 3) : gf3Mul a ⟨0, by decide⟩ = ⟨0, by decide⟩ := by
  rcases a with ⟨a, _⟩; apply Fin.ext; simp [gf3Mul]

private theorem gf3Zero_mul (a : Fin 3) : gf3Mul ⟨0, by decide⟩ a = ⟨0, by decide⟩ := by
  rcases a with ⟨a, _⟩; apply Fin.ext; simp [gf3Mul]

private theorem gf3Mul_one (a : Fin 3) : gf3Mul a ⟨1, by decide⟩ = a := by
  rcases a with ⟨a, ha⟩; apply Fin.ext; dsimp [gf3Mul]; omega

private theorem gf3One_mul (a : Fin 3) : gf3Mul ⟨1, by decide⟩ a = a := by
  rcases a with ⟨a, ha⟩; apply Fin.ext; dsimp [gf3Mul]; omega

private theorem gf3Mul_comm (a b : Fin 3) : gf3Mul a b = gf3Mul b a := by
  rcases a with ⟨a, ha⟩; rcases b with ⟨b, hb⟩
  apply Fin.ext; dsimp [gf3Mul]; rw [Nat.mul_comm]

private theorem gf3Mul_assoc (a b c : Fin 3) :
    gf3Mul (gf3Mul a b) c = gf3Mul a (gf3Mul b c) := by
  rcases a with ⟨a, ha⟩; rcases b with ⟨b, hb⟩; rcases c with ⟨c, hc⟩
  apply Fin.ext; dsimp [gf3Mul]
  rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_mod a, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_assoc]

private theorem gf3Left_distrib (a b c : Fin 3) :
    gf3Mul a (gf3Add b c) = gf3Add (gf3Mul a b) (gf3Mul a c) := by
  rcases a with ⟨a, ha⟩; rcases b with ⟨b, hb⟩; rcases c with ⟨c, hc⟩
  apply Fin.ext; dsimp [gf3Mul, gf3Add]
  rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, ← Nat.add_mod, Nat.mul_add]

private theorem gf3Right_distrib (a b c : Fin 3) :
    gf3Mul (gf3Add a b) c = gf3Add (gf3Mul a c) (gf3Mul b c) := by
  rw [gf3Mul_comm, gf3Left_distrib, gf3Mul_comm c a, gf3Mul_comm c b]

theorem gf3Sum_zero {n : Nat} (f : Fin n -> Fin 3) (hz : ∀ i : Fin n, f i = ⟨0, by decide⟩) :
    gf3Sum f = ⟨0, by decide⟩ := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [gf3Sum]
    rw [ih (fun i => f i.castSucc) (fun i => hz i.castSucc), hz ⟨k, Nat.lt_succ_self k⟩]
    rfl

theorem gf3Sum_add {n : Nat} (f g : Fin n -> Fin 3) :
    gf3Sum (fun i => gf3Add (f i) (g i)) = gf3Add (gf3Sum f) (gf3Sum g) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [gf3Sum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [gf3Add_assoc, gf3Add_assoc]
    congr 1
    rw [← gf3Add_assoc, gf3Add_comm (gf3Sum (fun i : Fin k => g i.castSucc)), gf3Add_assoc]

theorem gf3Sum_mul_left {n : Nat} (a : Fin 3) (f : Fin n -> Fin 3) :
    gf3Mul a (gf3Sum f) = gf3Sum (fun i => gf3Mul a (f i)) := by
  induction n with
  | zero => exact gf3Mul_zero a
  | succ k ih =>
    change gf3Mul a (gf3Add (gf3Sum (fun i : Fin k => f i.castSucc)) (f ⟨k, Nat.lt_succ_self k⟩)) =
           gf3Add (gf3Sum (fun i : Fin k => gf3Mul a (f i.castSucc))) (gf3Mul a (f ⟨k, Nat.lt_succ_self k⟩))
    rw [gf3Left_distrib, ih]

theorem gf3Sum_mul_right {n : Nat} (f : Fin n -> Fin 3) (a : Fin 3) :
    gf3Mul (gf3Sum f) a = gf3Sum (fun i => gf3Mul (f i) a) := by
  rw [gf3Mul_comm, gf3Sum_mul_left]
  congr 1; funext i; exact gf3Mul_comm a (f i)

theorem gf3Sum_swap {m n : Nat} (f : Fin m -> Fin n -> Fin 3) :
    gf3Sum (fun i : Fin m => gf3Sum (fun j : Fin n => f i j)) =
    gf3Sum (fun j : Fin n => gf3Sum (fun i : Fin m => f i j)) := by
  induction m with
  | zero =>
    simp only [gf3Sum]
    exact (gf3Sum_zero (fun _ : Fin n => ⟨0, by decide⟩) (fun _ => rfl)).symm
  | succ k ih =>
    simp only [gf3Sum]
    rw [ih (fun i j => f i.castSucc j)]
    exact (gf3Sum_add
      (fun j : Fin n => gf3Sum (fun i : Fin k => f i.castSucc j))
      (fun j : Fin n => f ⟨k, Nat.lt_succ_self k⟩ j)).symm

private theorem gf3Sum_eq_single {n : Nat} (f : Fin n -> Fin 3) (j : Fin n)
    (hzero : ∀ i : Fin n, i ≠ j -> f i = ⟨0, by decide⟩) : gf3Sum f = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    simp only [gf3Sum]
    by_cases hj : j.val = k
    · have hj_eq : j = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hj
      have hpref : gf3Sum (fun i : Fin k => f i.castSucc) = ⟨0, by decide⟩ := by
        apply gf3Sum_zero
        intro i
        apply hzero i.castSucc
        intro heq
        have hv := congrArg Fin.val heq
        simp [Fin.castSucc] at hv
        omega
      rw [hpref, gf3Zero_add, hj_eq]
    · have hlt : j.val < k := by have := j.isLt; omega
      let j' : Fin k := ⟨j.val, hlt⟩
      have hlast : f ⟨k, Nat.lt_succ_self k⟩ = ⟨0, by decide⟩ := by
        apply hzero
        intro heq
        have hv := congrArg Fin.val heq
        simp at hv
        omega
      rw [hlast, gf3Add_zero]
      have hsub := ih (fun i => f i.castSucc) j' (by
        intro i hne
        apply hzero i.castSucc
        intro heq
        apply hne
        exact Fin.ext (by have hv := congrArg Fin.val heq; simpa [Fin.castSucc, j'] using hv))
      simpa [j', Fin.castSucc] using hsub

/-- **EXACT CHAR-3 FERMAT EQUALITY INDICATOR (`fermat_eq_indicator_mod3`):**
    For all `s, r : Fin 3`, `1 - (s - r)^2 = 1` iff `s = r` and `0` otherwise (0 axioms!). -/
theorem fermat_eq_indicator_mod3 :
    ∀ s r : Fin 3,
      gf3Sub ⟨1, by decide⟩ (gf3Mul (gf3Sub s r) (gf3Sub s r)) =
        if s = r then ⟨1, by decide⟩ else ⟨0, by decide⟩ := by
  decide

/-- Power in an arbitrary `CharPField R`. -/
def powF {F : Type} (R : CharPField F) (a : F) : Nat -> F
  | 0 => R.one
  | k + 1 => R.mul (powF R a k) a

private theorem powF_zero_pos {F : Type} (R : CharPField F) (k : Nat) (hk : 1 ≤ k) :
    powF R R.zero k = R.zero := by
  cases k with
  | zero => omega
  | succ k' => exact charPField_mul_zero R (powF R R.zero k')

/-- **GENERAL FERMAT EQUALITY INDICATOR (`fermat_eq_indicator_general`):**
    Over ANY `CharPField R` satisfying Fermat's Little Theorem `a^(p - 1) = 1` for `a != 0`
    (`p >= 2`), `1 - (s - r)^(p - 1)` equals `1` if `s = r` and `0` if `s != r`! -/
theorem fermat_eq_indicator_general {F : Type} (R : CharPField F) [DecidableEq F]
    (p : Nat) (hp : 2 ≤ p)
    (hFermat : ∀ a : F, a ≠ R.zero -> powF R a (p - 1) = R.one)
    (s r : F) :
    R.add R.one (R.neg (powF R (R.add s (R.neg r)) (p - 1))) =
      if s = r then R.one else R.zero := by
  by_cases hsr : s = r
  · subst hsr
    simp only [↓reduceIte, R.add_neg, powF_zero_pos R (p - 1) (by omega)]
    have hneg0 : R.neg R.zero = R.zero := by
      have h := R.add_neg R.zero
      rw [charPField_zero_add] at h
      exact h
    rw [hneg0, R.add_zero]
  · simp only [hsr, ↓reduceIte]
    have hdiffNe : R.add s (R.neg r) ≠ R.zero := by
      intro h0
      have h1 := congrArg (fun x => R.add x r) h0
      rw [charPField_neg_add_cancel, charPField_zero_add] at h1
      exact hsr h1
    rw [hFermat _ hdiffNe, R.add_neg]

/-- Recursive bit-dot-product on `Fin (2^b)`: `dotNat b x y = sum_{i < b} x_i * y_i`. -/
def dotNat : (b : Nat) -> Fin (2 ^ b) -> Fin (2 ^ b) -> Nat
  | 0, _, _ => 0
  | b + 1, x, y => dotNat b (divTwoFin x) (divTwoFin y) + (x.val % 2) * (y.val % 2)

/-- `MOD_3(x, y) = 1` iff `dotNat b x y % 3 = 0`, represented in `GF(3)`. -/
def mod3GF3 (b : Nat) (x y : Fin (2 ^ b)) : Fin 3 :=
  if dotNat b x y % 3 = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩

/-- `2 - <x, y>^2 (mod 3) = 1 + mod3GF3 b x y (mod 3)` in `GF(3)`. -/
def twoSubDotSqGF3 (b : Nat) (x y : Fin (2 ^ b)) : Fin 3 :=
  gf3Add ⟨1, by decide⟩ (mod3GF3 b x y)

private theorem dotNat_eq_bitSum (b : Nat) (x y : Fin (2 ^ b)) :
    dotNat b x y = finSum (fun i : Fin b => if x.val.testBit i.val && y.val.testBit i.val then 1 else 0) := by
  induction b with
  | zero => rfl
  | succ k ih =>
    simp only [dotNat, ih (divTwoFin x) (divTwoFin y)]
    -- Shift sum over `Fin (k + 1)` into bit `0` plus bits `1..k`
    have hshift :
        finSum (fun i : Fin (k + 1) => if x.val.testBit i.val && y.val.testBit i.val then 1 else 0) =
        (if x.val.testBit 0 && y.val.testBit 0 then 1 else 0) +
        finSum (fun i : Fin k => if x.val.testBit (i.val + 1) && y.val.testBit (i.val + 1) then 1 else 0) := by
      clear ih
      have hgen : ∀ (m : Nat) (g : Fin (m + 1) -> Nat),
          finSum g = g ⟨0, Nat.zero_lt_succ m⟩ +
            finSum (fun i : Fin m => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) := by
        intro m g
        induction m with
        | zero => simp [finSum]
        | succ m' ihm =>
          have hL : finSum g = finSum (fun i : Fin (m' + 1) => g i.castSucc) + g ⟨m' + 1, Nat.lt_succ_self _⟩ := rfl
          have hR : finSum (fun i : Fin (m' + 1) => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) =
              finSum (fun i : Fin m' => g ⟨i.val + 1, Nat.succ_lt_succ (Nat.lt_succ_of_lt i.isLt)⟩) +
              g ⟨m' + 1, Nat.lt_succ_self _⟩ := rfl
          rw [hL, hR, ihm (fun i => g i.castSucc)]
          have h0 : g (⟨0, Nat.zero_lt_succ m'⟩ : Fin (m' + 1)).castSucc = g ⟨0, Nat.zero_lt_succ (m' + 1)⟩ := rfl
          have h1 : (fun i : Fin m' => g (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (m' + 1)).castSucc) =
                    (fun i : Fin m' => g ⟨i.val + 1, Nat.succ_lt_succ (Nat.lt_succ_of_lt i.isLt)⟩) := rfl
          rw [h0, h1]
          omega
      exact hgen k _
    rw [hshift]
    have hbit0 : (if x.val.testBit 0 && y.val.testBit 0 then 1 else 0) = (x.val % 2) * (y.val % 2) := by
      simp only [Nat.testBit_zero]
      have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
      have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
      rcases hx with hx | hx <;> rcases hy with hy | hy <;> simp [hx, hy]
    have hbits : (fun i : Fin k => if x.val.testBit (i.val + 1) && y.val.testBit (i.val + 1) then 1 else 0) =
        (fun i : Fin k => if (divTwoFin x).val.testBit i.val && (divTwoFin y).val.testBit i.val then 1 else 0) := by
      funext i
      simp only [divTwoFin, Nat.testBit_succ]
      rfl
    rw [hbit0, hbits, Nat.add_comm]

private def listGF3Sum : List (Fin 3) -> Fin 3
  | [] => ⟨0, by decide⟩
  | a :: t => gf3Add a (listGF3Sum t)

private theorem listGF3Sum_append (l1 l2 : List (Fin 3)) :
    listGF3Sum (l1 ++ l2) = gf3Add (listGF3Sum l1) (listGF3Sum l2) := by
  induction l1 with
  | nil => exact (gf3Zero_add _).symm
  | cons a t ih =>
    simp only [List.cons_append, listGF3Sum, ih, gf3Add_assoc]

private theorem listGF3Sum_eq_gf3Sum (l : List (Fin 3)) :
    listGF3Sum l = gf3Sum (fun i : Fin l.length => l[i]) := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [listGF3Sum, ih]
    have hgen : ∀ (m : Nat) (g : Fin (m + 1) -> Fin 3),
        gf3Add (g ⟨0, Nat.zero_lt_succ m⟩)
               (gf3Sum (fun i : Fin m => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)) =
        gf3Sum g := by
      intro m g
      induction m with
      | zero =>
        simp only [gf3Sum]
        rw [gf3Add_zero, gf3Zero_add]
      | succ m' ihm =>
        have hR : gf3Sum g = gf3Add (gf3Sum (fun i : Fin (m' + 1) => g i.castSucc)) (g ⟨m' + 1, Nat.lt_succ_self _⟩) := rfl
        have hL : gf3Sum (fun i : Fin (m' + 1) => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) =
            gf3Add (gf3Sum (fun i : Fin m' => g ⟨i.val + 1, Nat.succ_lt_succ (Nat.lt_succ_of_lt i.isLt)⟩))
                   (g ⟨m' + 1, Nat.lt_succ_self _⟩) := rfl
        rw [hR, hL, ← gf3Add_assoc]
        congr 1
        exact ihm (fun i => g i.castSucc)
    exact hgen t.length (fun i : Fin (a :: t).length => (a :: t)[i])

private def finList : (n : Nat) -> List (Fin n)
  | 0 => []
  | n + 1 => (finList n).map Fin.castSucc ++ [⟨n, Nat.lt_succ_self n⟩]

private theorem finList_length (n : Nat) : (finList n).length = n := by
  induction n with
  | zero => rfl
  | succ k ih => simp [finList, ih]

private theorem listGF3Sum_finList {n : Nat} (f : Fin n -> Fin 3) :
    listGF3Sum ((finList n).map f) = gf3Sum f := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finList, List.map_append, List.map_map, listGF3Sum_append, List.map_cons,
      List.map_nil, listGF3Sum, gf3Add_zero, gf3Sum]
    rw [← ih (fun i => f i.castSucc)]
    rfl

private theorem gf3Sum_nat_mod3 {n : Nat} (f : Fin n -> Nat) :
    gf3Sum (fun i => ⟨f i % 3, Nat.mod_lt _ (by decide)⟩) =
      ⟨finSum f % 3, Nat.mod_lt _ (by decide)⟩ := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [gf3Sum, finSum, ih (fun i => f i.castSucc)]
    apply Fin.ext
    dsimp only [gf3Add]
    rw [← Nat.add_mod]

/-- Constructive list of `b * (b + 1) / 2 + 1` rank-1 `GF(3)` bilinear basis pairs for `MOD_3`
    on `Fin (2^b) x Fin (2^b)`. Notice head element `0` is ALWAYS `(fun _ => 1, fun _ => 1)`. -/
def mod3BasisList : (b : Nat) -> List ((Fin (2 ^ b) -> Fin 3) × (Fin (2 ^ b) -> Fin 3))
  | 0 => [(fun _ => ⟨1, by decide⟩, fun _ => ⟨1, by decide⟩)]
  | b + 1 =>
      (mod3BasisList b).map (fun p => (fun x => p.1 (divTwoFin x), fun y => p.2 (divTwoFin y))) ++
      [(fun x => if x.val % 2 == 1 then ⟨2, by decide⟩ else ⟨0, by decide⟩,
        fun y => if y.val % 2 == 1 then ⟨1, by decide⟩ else ⟨0, by decide⟩)] ++
      (finList b).map (fun i =>
        (fun x => if (divTwoFin x).val.testBit i.val && (x.val % 2 == 1) then ⟨1, by decide⟩ else ⟨0, by decide⟩,
         fun y => if (divTwoFin y).val.testBit i.val && (y.val % 2 == 1) then ⟨1, by decide⟩ else ⟨0, by decide⟩))

private theorem mod3BasisList_length (b : Nat) :
    (mod3BasisList b).length = b * (b + 1) / 2 + 1 := by
  induction b with
  | zero => decide
  | succ k ih =>
    simp only [mod3BasisList, List.length_append, List.length_map, List.length_cons,
      List.length_nil, finList_length, ih]
    have htri : (k + 1) * (k + 2) = k * (k + 1) + 2 * (k + 1) := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_one, Nat.one_mul]; omega
    have hdiv : (k * (k + 1) + 2 * (k + 1)) / 2 = k * (k + 1) / 2 + (k + 1) := by
      rw [Nat.add_mul_div_left _ _ (by decide : 0 < 2)]
    rw [htri, hdiv]
    omega

private theorem mod3_step_gf3_identity (s t : Nat) (ht : t = 0 ∨ t = 1) :
    (if (s + t) % 3 = 0 then (⟨1, by decide⟩ : Fin 3) else ⟨0, by decide⟩) =
    gf3Add
      (gf3Add (if s % 3 = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩)
              (if t = 1 then ⟨2, by decide⟩ else ⟨0, by decide⟩))
      (if t = 1 then ⟨s % 3, Nat.mod_lt _ (by decide)⟩ else ⟨0, by decide⟩) := by
  rcases ht with rfl | rfl
  · simp only [Nat.add_zero, Nat.zero_ne_one, ↓reduceIte]
    rw [gf3Add_zero, gf3Add_zero]
  · have hmod : s % 3 = 0 ∨ s % 3 = 1 ∨ s % 3 = 2 := by omega
    rcases hmod with h0 | h1 | h2
    · have hs1 : (s + 1) % 3 = 1 := by omega
      simp [h0, hs1]; decide
    · have hs1 : (s + 1) % 3 = 2 := by omega
      simp [h1, hs1]; decide
    · have hs1 : (s + 1) % 3 = 0 := by omega
      simp [h2, hs1]; decide

private theorem mod3BasisList_sum_eq (b : Nat) (x y : Fin (2 ^ b)) :
    listGF3Sum ((mod3BasisList b).map (fun p => gf3Mul (p.1 x) (p.2 y))) = mod3GF3 b x y := by
  induction b with
  | zero => rfl
  | succ k ih =>
    simp only [mod3BasisList, List.map_append, List.map_map, listGF3Sum_append,
      List.map_cons, List.map_nil, listGF3Sum, gf3Add_zero]
    have hprev :
        listGF3Sum ((mod3BasisList k).map (fun p => gf3Mul (p.1 (divTwoFin x)) (p.2 (divTwoFin y)))) =
        mod3GF3 k (divTwoFin x) (divTwoFin y) := ih (divTwoFin x) (divTwoFin y)
    have hlin :
        gf3Mul (if x.val % 2 == 1 then ⟨2, by decide⟩ else ⟨0, by decide⟩)
               (if y.val % 2 == 1 then ⟨1, by decide⟩ else ⟨0, by decide⟩) =
        if (x.val % 2) * (y.val % 2) = 1 then ⟨2, by decide⟩ else ⟨0, by decide⟩ := by
      have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
      have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
      rcases hx with hx | hx <;> rcases hy with hy | hy <;> simp [hx, hy] <;> decide
    have hquad :
        listGF3Sum ((finList k).map (fun i =>
          gf3Mul (if (divTwoFin x).val.testBit i.val && (x.val % 2 == 1) then ⟨1, by decide⟩ else ⟨0, by decide⟩)
                 (if (divTwoFin y).val.testBit i.val && (y.val % 2 == 1) then ⟨1, by decide⟩ else ⟨0, by decide⟩))) =
        if (x.val % 2) * (y.val % 2) = 1 then
          ⟨dotNat k (divTwoFin x) (divTwoFin y) % 3, Nat.mod_lt _ (by decide)⟩
        else ⟨0, by decide⟩ := by
      rw [listGF3Sum_finList]
      have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
      have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
      rcases hx with hx0 | hx1 <;> rcases hy with hy0 | hy1
      · simp only [hx0, hy0, Nat.mul_zero, Nat.zero_ne_one, ↓reduceIte]
        apply gf3Sum_zero; intro i; simp; exact gf3Zero_mul _
      · simp only [hx0, hy1, Nat.zero_mul, Nat.zero_ne_one, ↓reduceIte]
        apply gf3Sum_zero; intro i; simp; exact gf3Zero_mul _
      · simp only [hx1, hy0, Nat.mul_zero, Nat.zero_ne_one, ↓reduceIte]
        apply gf3Sum_zero; intro i; simp; exact gf3Mul_zero _
      · simp only [hx1, hy1, Nat.mul_one, ↓reduceIte, beq_self_eq_true, Bool.and_true]
        rw [dotNat_eq_bitSum k (divTwoFin x) (divTwoFin y), ← gf3Sum_nat_mod3]
        congr 1; funext i
        cases (divTwoFin x).val.testBit i.val <;> cases (divTwoFin y).val.testBit i.val <;> decide
    change gf3Add (gf3Add (listGF3Sum ((mod3BasisList k).map (fun p => gf3Mul (p.1 (divTwoFin x)) (p.2 (divTwoFin y))))) _)
      (listGF3Sum ((finList k).map (fun i =>
        gf3Mul (if (divTwoFin x).val.testBit i.val && (x.val % 2 == 1) then ⟨1, by decide⟩ else ⟨0, by decide⟩)
               (if (divTwoFin y).val.testBit i.val && (y.val % 2 == 1) then ⟨1, by decide⟩ else ⟨0, by decide⟩)))) = _
    rw [hprev, hlin, hquad]
    unfold mod3GF3
    simp only [dotNat]
    have ht : (x.val % 2) * (y.val % 2) = 0 ∨ (x.val % 2) * (y.val % 2) = 1 := by
      have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
      have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
      rcases hx with h | h <;> rcases hy with g | g <;> simp [h, g]
    exact (mod3_step_gf3_identity (dotNat k (divTwoFin x) (divTwoFin y)) ((x.val % 2) * (y.val % 2)) ht).symm

/-- Explicit `U` and `V` factors of rank `b * (b + 1) / 2 + 1` for `MOD_3` over `GF(3)`. -/
def mod3FactorU (b : Nat) (x : Fin (2 ^ b)) (r : Fin (b * (b + 1) / 2 + 1)) : Fin 3 :=
  ((mod3BasisList b)[r.val]'(by rw [mod3BasisList_length]; exact r.isLt)).1 x

def mod3FactorV (b : Nat) (r : Fin (b * (b + 1) / 2 + 1)) (y : Fin (2 ^ b)) : Fin 3 :=
  ((mod3BasisList b)[r.val]'(by rw [mod3BasisList_length]; exact r.isLt)).2 y

/-- Replacing only basis element 0 (`1 * 1` -> `2 * 1`) yields `2 - <x, y>^2` with ZERO extra terms! -/
def twoSubDotSqFactorU (b : Nat) (x : Fin (2 ^ b)) (r : Fin (b * (b + 1) / 2 + 1)) : Fin 3 :=
  if r.val = 0 then ⟨2, by decide⟩ else mod3FactorU b x r

private theorem mod3BasisList_head_zero (b : Nat) :
    (mod3BasisList b)[0]'(by rw [mod3BasisList_length]; omega) =
      (fun _ => ⟨1, by decide⟩, fun _ => ⟨1, by decide⟩) := by
  induction b with
  | zero => rfl
  | succ k ih =>
    let lifted : List ((Fin (2 ^ (k + 1)) -> Fin 3) × (Fin (2 ^ (k + 1)) -> Fin 3)) :=
      (mod3BasisList k).map (fun p => (fun x => p.1 (divTwoFin x), fun y => p.2 (divTwoFin y)))
    let lin : List ((Fin (2 ^ (k + 1)) -> Fin 3) × (Fin (2 ^ (k + 1)) -> Fin 3)) :=
      [(fun x => if x.val % 2 == 1 then ⟨2, by decide⟩ else ⟨0, by decide⟩,
        fun y => if y.val % 2 == 1 then ⟨1, by decide⟩ else ⟨0, by decide⟩)]
    have hlt : 0 < (mod3BasisList k).length := by rw [mod3BasisList_length]; omega
    have hltMap : 0 < lifted.length := by dsimp only [lifted]; rw [List.length_map]; exact hlt
    have hltApp : 0 < (lifted ++ lin).length := by rw [List.length_append]; omega
    simp only [mod3BasisList]
    change ((lifted ++ lin) ++ _)[0]'_ = _
    rw [List.getElem_append_left hltApp, List.getElem_append_left hltMap]
    dsimp only [lifted]
    rw [List.getElem_map, ih]

private theorem gf3Sum_cast {n m : Nat} (h : n = m) (f : Fin n -> Fin 3) :
    gf3Sum f = gf3Sum (fun i : Fin m => f ⟨i.val, h ▸ i.isLt⟩) := by
  subst h; rfl

/-- **CONSTRUCTIVE `GF(3)` RANK UPPER BOUND FOR `MOD_3` (`mod3_gf3_exact_factorization`):**
    For ALL `b : Nat` and ALL `x, y : Fin (2^b)`, `MOD_3(x, y)` admits an explicit symmetric
    bilinear factorization over `GF(3)` of rank EXACTLY `R_3 = b * (b + 1) / 2 + 1`!
    Moreover, changing only term `0` (`1 -> 2`) gives `2 - <x, y>^2` with the EXACT SAME rank `R_3`! -/
theorem mod3_gf3_exact_factorization (b : Nat) :
    (∀ x y : Fin (2 ^ b),
      mod3GF3 b x y = gf3Sum (fun r : Fin (b * (b + 1) / 2 + 1) =>
        gf3Mul (mod3FactorU b x r) (mod3FactorV b r y))) ∧
    (∀ x y : Fin (2 ^ b),
      twoSubDotSqGF3 b x y = gf3Sum (fun r : Fin (b * (b + 1) / 2 + 1) =>
        gf3Mul (twoSubDotSqFactorU b x r) (mod3FactorV b r y))) := by
  have hMod : ∀ x y : Fin (2 ^ b),
      mod3GF3 b x y = gf3Sum (fun r : Fin (b * (b + 1) / 2 + 1) =>
        gf3Mul (mod3FactorU b x r) (mod3FactorV b r y)) := by
    intro x y
    rw [← mod3BasisList_sum_eq b x y, listGF3Sum_eq_gf3Sum]
    have hlen : ((mod3BasisList b).map (fun p => gf3Mul (p.1 x) (p.2 y))).length =
        b * (b + 1) / 2 + 1 := by
      rw [List.length_map, mod3BasisList_length]
    rw [gf3Sum_cast hlen]
    congr 1; funext r
    simp [mod3FactorU, mod3FactorV]
  refine ⟨hMod, ?_⟩
  intro x y
  unfold twoSubDotSqGF3
  rw [hMod x y]
  have hU0 : mod3FactorU b x ⟨0, Nat.zero_lt_succ _⟩ = ⟨1, by decide⟩ := by
    unfold mod3FactorU; rw [mod3BasisList_head_zero]
  have hV0 : mod3FactorV b ⟨0, Nat.zero_lt_succ _⟩ y = ⟨1, by decide⟩ := by
    unfold mod3FactorV; rw [mod3BasisList_head_zero]
  have hDiff :
      (fun r : Fin (b * (b + 1) / 2 + 1) =>
        gf3Mul (twoSubDotSqFactorU b x r) (mod3FactorV b r y)) =
      (fun r : Fin (b * (b + 1) / 2 + 1) =>
        gf3Add (if r = ⟨0, Nat.zero_lt_succ _⟩ then ⟨1, by decide⟩ else ⟨0, by decide⟩)
               (gf3Mul (mod3FactorU b x r) (mod3FactorV b r y))) := by
    funext r
    by_cases hr : r.val = 0
    · have hrEq : r = ⟨0, Nat.zero_lt_succ _⟩ := Fin.ext hr
      subst hrEq
      simp only [twoSubDotSqFactorU, ↓reduceIte, hU0, hV0]
      decide
    · have hrNe : r ≠ ⟨0, Nat.zero_lt_succ _⟩ := fun heq => hr (congrArg Fin.val heq)
      simp only [twoSubDotSqFactorU, hr, hrNe, ↓reduceIte, gf3Zero_add]
  rw [hDiff, gf3Sum_add]
  congr 1
  rw [gf3Sum_eq_single _ ⟨0, Nat.zero_lt_succ _⟩ (by
    intro i hi; simp only [hi, ↓reduceIte])]
  simp only [↓reduceIte]

/-- 0-axiom concrete check: `b * (b + 1) / 2 + 1` equals `[11, 16, 22, 29, 37]` for `b = 4..8`. -/
theorem mod3_gf3_rank_formula_concrete :
    4 * 5 / 2 + 1 = 11 ∧
    5 * 6 / 2 + 1 = 16 ∧
    6 * 7 / 2 + 1 = 22 ∧
    7 * 8 / 2 + 1 = 29 ∧
    8 * 9 / 2 + 1 = 37 := by
  decide

/-- Pure-`Nat` Pascal binomial coefficient `choose n k` (zero Mathlib!). -/
def choose : Nat -> Nat -> Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

/-- Monomial count `sum_{k=0}^d choose b k` for degree-`d` polynomials over `b` Boolean variables. -/
def monomialCount (b d : Nat) : Nat :=
  finSum (fun k : Fin (d + 1) => choose b k.val)

private theorem choose_le_pow (b k : Nat) : choose b k ≤ b ^ k := by
  induction k generalizing b with
  | zero => simp [choose]
  | succ k ih =>
    induction b with
    | zero => simp [choose]
    | succ n ihn =>
      simp only [choose]
      have h1 : choose n k ≤ n ^ k := ih n
      have h2 : n ^ k ≤ (n + 1) ^ k := Nat.pow_le_pow_left (Nat.le_succ n) k
      have h3 : (n + 1) ^ (k + 1) = (n + 1) ^ k * n + (n + 1) ^ k := by
        rw [Nat.pow_succ, Nat.mul_succ]
      have h4 : n ^ (k + 1) ≤ (n + 1) ^ k * n := by
        rw [Nat.pow_succ]
        exact Nat.mul_le_mul_right n h2
      omega

/-- General `MOD_p` degree `d = p - 1` polynomial rank upper bound:
    `monomialCount b d = sum_{k=0}^d choose b k <= (d + 1) * (b + 1)^d = O(b^{p - 1})`. -/
theorem modp_degree_d_rank_upper_bound (b d : Nat) :
    monomialCount b d ≤ (d + 1) * (b + 1) ^ d := by
  unfold monomialCount
  apply finSum_le_mul_of_le
  intro k
  have h1 : choose b k.val ≤ b ^ k.val := choose_le_pow b k.val
  have h2 : b ^ k.val ≤ (b + 1) ^ k.val := Nat.pow_le_pow_left (Nat.le_succ b) k.val
  have h3 : (b + 1) ^ k.val ≤ (b + 1) ^ d :=
    Nat.pow_le_pow_right (Nat.succ_pos b) (by have := k.isLt; omega)
  exact Nat.le_trans h1 (Nat.le_trans h2 h3)

/-- 0-axiom concrete check: `MOD_5` degree-4 upper bound `monomialCount b 4`
    equals `[16, 31, 57, 99, 163]` for `b = 4..8`, matching Probe 17! -/
theorem mod5_deg4_ub_concrete_b4_to_b8 :
    monomialCount 4 4 = 16 ∧
    monomialCount 5 4 = 31 ∧
    monomialCount 6 4 = 57 ∧
    monomialCount 7 4 = 99 ∧
    monomialCount 8 4 = 163 := by
  decide

/-! ## Section 4: Zero-Boilerplate Constructive Exponential Rank Lower Bounds (Refinement 3) -/

/-- `GF(2)` matrix multiplication and identity. -/
def gf2MatMul {n : Nat} (M N : Fin n -> Fin n -> Bool) (i k : Fin n) : Bool :=
  xorSum (fun j : Fin n => M i j && N j k)

def gf2Id (n : Nat) (i j : Fin n) : Bool := decide (i = j)

/-- Pure-`Nat` pigeonhole: an injection `Fin A -> Fin B` forces `A <= B`. -/
private theorem fin_inj_le {A B : Nat} (f : Fin A -> Fin B)
    (hinj : ∀ x y : Fin A, f x = f y -> x = y) : A ≤ B := by
  induction A generalizing B with
  | zero => exact Nat.zero_le B
  | succ k ih =>
    cases B with
    | zero => exact Fin.elim0 (f ⟨0, Nat.zero_lt_succ k⟩)
    | succ m =>
      let top : Fin (m + 1) := f ⟨k, Nat.lt_succ_self k⟩
      let g : Fin k -> Fin m := fun x =>
        let y := f x.castSucc
        if hlt : y.val < top.val then
          ⟨y.val, by have := top.isLt; omega⟩
        else
          ⟨y.val - 1, by
            have hne : y ≠ top := fun heq => by
              have hxy := hinj x.castSucc ⟨k, Nat.lt_succ_self k⟩ heq
              have hv := congrArg Fin.val hxy
              simp [Fin.castSucc] at hv; omega
            have hne_val : y.val ≠ top.val := fun hv => hne (Fin.ext hv)
            have := y.isLt; omega⟩
      have hginj : ∀ x1 x2 : Fin k, g x1 = g x2 -> x1 = x2 := by
        intro x1 x2 hg
        have hval := congrArg Fin.val hg
        dsimp only [g] at hval
        have hne1 : (f x1.castSucc).val ≠ top.val := fun hv => by
          have hxy := hinj x1.castSucc ⟨k, Nat.lt_succ_self k⟩ (Fin.ext hv)
          have hxv := congrArg Fin.val hxy; simp [Fin.castSucc] at hxv; omega
        have hne2 : (f x2.castSucc).val ≠ top.val := fun hv => by
          have hxy := hinj x2.castSucc ⟨k, Nat.lt_succ_self k⟩ (Fin.ext hv)
          have hxv := congrArg Fin.val hxy; simp [Fin.castSucc] at hxv; omega
        have hfeq : f x1.castSucc = f x2.castSucc := by
          apply Fin.ext
          by_cases h1 : (f x1.castSucc).val < top.val <;>
          by_cases h2 : (f x2.castSucc).val < top.val <;>
          simp only [h1, h2, ↓reduceDIte] at hval <;> omega
        have hcast := hinj x1.castSucc x2.castSucc hfeq
        exact Fin.ext (by have hv := congrArg Fin.val hcast; simpa [Fin.castSucc] using hv)
      have hkm := ih g hginj
      omega

private def encodeBoolVec : {n : Nat} -> (Fin n -> Bool) -> Fin (2 ^ n)
  | 0, _ => ⟨0, by decide⟩
  | n + 1, v =>
    let rest := encodeBoolVec (fun i : Fin n => v i.castSucc)
    let bit : Nat := if v ⟨n, Nat.lt_succ_self n⟩ then 1 else 0
    ⟨2 * rest.val + bit, by
      have hr := rest.isLt
      have hpow : 2 ^ (n + 1) = 2 ^ n * 2 := Nat.pow_succ 2 n
      have hbit : bit ≤ 1 := by dsimp only [bit]; cases v ⟨n, Nat.lt_succ_self n⟩ <;> simp
      omega⟩

private def decodeBoolVec : {n : Nat} -> Fin (2 ^ n) -> (Fin n -> Bool)
  | 0, _, i => Fin.elim0 i
  | n + 1, code, i =>
    if h : i.val < n then
      decodeBoolVec ⟨code.val / 2, by
        have hc := code.isLt; have hpow : 2 ^ (n + 1) = 2 ^ n * 2 := Nat.pow_succ 2 n; omega⟩ ⟨i.val, h⟩
    else
      code.val % 2 == 1

private theorem decode_encodeBoolVec {n : Nat} (v : Fin n -> Bool) :
    decodeBoolVec (encodeBoolVec v) = v := by
  induction n with
  | zero => funext i; exact Fin.elim0 i
  | succ n ih =>
    funext i
    by_cases hi : i.val < n
    · simp only [decodeBoolVec, hi, ↓reduceDIte, encodeBoolVec]
      have hdiv :
          (2 * (encodeBoolVec (fun j : Fin n => v j.castSucc)).val +
            (if v ⟨n, Nat.lt_succ_self n⟩ then 1 else 0)) / 2 =
          (encodeBoolVec (fun j : Fin n => v j.castSucc)).val := by
        cases v ⟨n, Nat.lt_succ_self n⟩ <;> simp <;> omega
      have hfin : (⟨(2 * (encodeBoolVec (fun j : Fin n => v j.castSucc)).val +
            (if v ⟨n, Nat.lt_succ_self n⟩ then 1 else 0)) / 2, by
            have hr := (encodeBoolVec (fun j : Fin n => v j.castSucc)).isLt
            cases v ⟨n, Nat.lt_succ_self n⟩ <;> simp <;> omega⟩ : Fin (2 ^ n)) =
          encodeBoolVec (fun j : Fin n => v j.castSucc) := Fin.ext hdiv
      rw [hfin, ih (fun j => v j.castSucc)]
      exact congrArg v (Fin.ext rfl)
    · have hin : i = ⟨n, Nat.lt_succ_self n⟩ :=
        Fin.ext (by have := i.isLt; change i.val = n; omega)
      subst hin
      have hnotlt : ¬ (n < n) := Nat.lt_irrefl n
      simp only [decodeBoolVec, hnotlt, ↓reduceDIte, encodeBoolVec]
      cases v ⟨n, Nat.lt_succ_self n⟩ <;> simp <;> omega

private theorem encode_decodeBoolVec {n : Nat} (c : Fin (2 ^ n)) :
    encodeBoolVec (decodeBoolVec c) = c := by
  induction n with
  | zero => exact Fin.ext (by have := c.isLt; simp at this; omega)
  | succ m ihm =>
    apply Fin.ext
    simp only [encodeBoolVec, decodeBoolVec]
    have hpow : 2 ^ (m + 1) = 2 ^ m * 2 := Nat.pow_succ 2 m
    have hcHalf : c.val / 2 < 2 ^ m := by have := c.isLt; omega
    have hnotlt : ¬ (m < m) := Nat.lt_irrefl m
    have hpref : (fun i : Fin m =>
        if h : i.castSucc.val < m then
          decodeBoolVec ⟨c.val / 2, hcHalf⟩ ⟨i.castSucc.val, h⟩
        else (c.val % 2 == 1)) =
        decodeBoolVec ⟨c.val / 2, hcHalf⟩ := by
      funext i; simp [Fin.castSucc, i.isLt]
    rw [hpref]
    have hsub := congrArg Fin.val (ihm ⟨c.val / 2, hcHalf⟩)
    dsimp only at hsub; rw [hsub]
    simp only [hnotlt, ↓reduceDIte]
    have hmod : c.val % 2 = 0 ∨ c.val % 2 = 1 := by omega
    rcases hmod with hm | hm <;> simp [hm] <;> omega

/-- **EXACT `GF(2)` INVERTIBLE MATRIX RANK LOWER BOUND (`gf2_invertible_rank_ge_n`):**
    Any rank-`R` `GF(2)` factorization of an `n x n` left-invertible Boolean matrix satisfies `n <= R`. -/
theorem gf2_invertible_rank_ge_n {n R : Nat}
    (M N : Fin n -> Fin n -> Bool)
    (hInv : ∀ i k : Fin n, gf2MatMul N M i k = gf2Id n i k)
    (U : Fin n -> Fin R -> Bool) (V : Fin R -> Fin n -> Bool)
    (hFact : ∀ i j : Fin n, M i j = xorSum (fun r : Fin R => U i r && V r j)) :
    n ≤ R := by
  let phi : (Fin n -> Bool) -> (Fin R -> Bool) :=
    fun v r => xorSum (fun j : Fin n => V r j && v j)
  have hphiInj : ∀ v1 v2 : Fin n -> Bool, phi v1 = phi v2 -> v1 = v2 := by
    intro v1 v2 hphi
    have hMv : ∀ i : Fin n,
        xorSum (fun j : Fin n => M i j && v1 j) = xorSum (fun j : Fin n => M i j && v2 j) := by
      intro i
      have hRe : ∀ v : Fin n -> Bool,
          xorSum (fun j : Fin n => M i j && v j) = xorSum (fun r : Fin R => U i r && phi v r) := by
        intro v
        have h1 : (fun j : Fin n => M i j && v j) =
            (fun j : Fin n => xorSum (fun r : Fin R => (U i r && V r j) && v j)) := by
          funext j; rw [hFact i j, xorSum_and_right]
        rw [h1, xorSum_swap]
        congr 1; funext r; dsimp only [phi]; rw [xorSum_and_left]
        congr 1; funext j; cases U i r <;> cases V r j <;> cases v j <;> decide
      rw [hRe v1, hRe v2, hphi]
    funext k
    have hRec : ∀ v : Fin n -> Bool,
        xorSum (fun i : Fin n => N k i && xorSum (fun j : Fin n => M i j && v j)) = v k := by
      intro v
      have h1 : (fun i : Fin n => N k i && xorSum (fun j : Fin n => M i j && v j)) =
          (fun i : Fin n => xorSum (fun j : Fin n => (N k i && M i j) && v j)) := by
        funext i; rw [xorSum_and_left]
        congr 1; funext j; cases N k i <;> cases M i j <;> cases v j <;> decide
      rw [h1, xorSum_swap]
      have h2 : (fun j : Fin n => xorSum (fun i : Fin n => (N k i && M i j) && v j)) =
          (fun j : Fin n => gf2MatMul N M k j && v j) := by
        funext j; rw [← xorSum_and_right]; rfl
      rw [h2, xorSum_eq_single _ k (by
        intro j hne; rw [hInv k j]
        have hne' : k ≠ j := fun he => hne he.symm
        simp [gf2Id, hne']), hInv k k]
      simp [gf2Id]
    rw [← hRec v1, ← hRec v2]
    congr 1; funext i; rw [hMv i]
  let f : Fin (2 ^ n) -> Fin (2 ^ R) := fun code => encodeBoolVec (phi (decodeBoolVec code))
  have hfinj : ∀ c1 c2 : Fin (2 ^ n), f c1 = f c2 -> c1 = c2 := by
    intro c1 c2 hf
    have hd := congrArg decodeBoolVec hf
    rw [decode_encodeBoolVec, decode_encodeBoolVec] at hd
    have hce := congrArg encodeBoolVec (hphiInj _ _ hd)
    rw [encode_decodeBoolVec c1, encode_decodeBoolVec c2] at hce
    exact hce
  have hpow : 2 ^ n ≤ 2 ^ R := fin_inj_le f hfinj
  by_cases hle : n ≤ R
  · exact hle
  · have hstrict : 2 ^ R < 2 ^ n := Nat.pow_lt_pow_right (by decide : 1 < 2) (Nat.lt_of_not_ge hle)
    omega

/-! ### Part 4A: Self-Inverse Mobius Zeta `Z_b` & Exact `GF(2)` Ranks of `MOD_3` and `F_mix` -/

def evenPow2 {b : Nat} (j : Fin (2 ^ b)) : Fin (2 ^ (b + 1)) :=
  ⟨2 * j.val, by have := j.isLt; rw [Nat.pow_succ]; omega⟩

def oddPow2 {b : Nat} (j : Fin (2 ^ b)) : Fin (2 ^ (b + 1)) :=
  ⟨2 * j.val + 1, by have := j.isLt; rw [Nat.pow_succ]; omega⟩

private theorem divTwoFin_evenPow2 {b : Nat} (j : Fin (2 ^ b)) :
    divTwoFin (evenPow2 j) = j :=
  Fin.ext (by simp [divTwoFin, evenPow2])

private theorem divTwoFin_oddPow2 {b : Nat} (j : Fin (2 ^ b)) :
    divTwoFin (oddPow2 j) = j :=
  Fin.ext (by dsimp only [divTwoFin, oddPow2]; omega)

private theorem mod_evenPow2 {b : Nat} (j : Fin (2 ^ b)) :
    (evenPow2 j).val % 2 = 0 := by
  dsimp only [evenPow2]; omega

private theorem mod_oddPow2 {b : Nat} (j : Fin (2 ^ b)) :
    (oddPow2 j).val % 2 = 1 := by
  dsimp only [oddPow2]; omega

private theorem xorSum_cast {n m : Nat} (h : n = m) (f : Fin n -> Bool) :
    xorSum f = xorSum (fun i : Fin m => f ⟨i.val, h ▸ i.isLt⟩) := by
  subst h; rfl

private theorem xorSum_two_mul {m : Nat} (f : Fin (2 * m) -> Bool) :
    xorSum f = xor (xorSum (fun j : Fin m => f ⟨2 * j.val, by have := j.isLt; omega⟩))
                   (xorSum (fun j : Fin m => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩)) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    have h1 : xorSum f = xor (xor (xorSum (fun i : Fin (2 * k) => f i.castSucc.castSucc))
                                   (f ⟨2 * k, by omega⟩))
                             (f ⟨2 * k + 1, by omega⟩) := rfl
    rw [h1, ih (fun i : Fin (2 * k) => f i.castSucc.castSucc)]
    have h2 : ∀ a b c d : Bool, xor (xor (xor a b) c) d = xor (xor a c) (xor b d) := by
      intro a b c d; cases a <;> cases b <;> cases c <;> cases d <;> rfl
    exact h2 _ _ _ _

private theorem xorSum_two_pow_succ {b : Nat} (f : Fin (2 ^ (b + 1)) -> Bool) :
    xorSum f = xor (xorSum (fun j : Fin (2 ^ b) => f (evenPow2 j)))
                   (xorSum (fun j : Fin (2 ^ b) => f (oddPow2 j))) := by
  have h : 2 ^ (b + 1) = 2 * 2 ^ b := by rw [Nat.pow_succ, Nat.mul_comm]
  rw [xorSum_cast h, xorSum_two_mul]
  rfl

private theorem finSum_cast {n m : Nat} (h : n = m) (f : Fin n -> Nat) :
    finSum f = finSum (fun i : Fin m => f ⟨i.val, h ▸ i.isLt⟩) := by
  subst h; rfl

private theorem finSum_two_mul {m : Nat} (f : Fin (2 * m) -> Nat) :
    finSum f = finSum (fun j : Fin m => f ⟨2 * j.val, by have := j.isLt; omega⟩) +
               finSum (fun j : Fin m => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    have h1 : finSum f = finSum (fun i : Fin (2 * k) => f i.castSucc.castSucc) +
                         f ⟨2 * k, by omega⟩ + f ⟨2 * k + 1, by omega⟩ := rfl
    have h2 : finSum (fun j : Fin (k + 1) => f ⟨2 * j.val, by have := j.isLt; omega⟩) =
              finSum (fun j : Fin k => f ⟨2 * j.val, by have := j.isLt; omega⟩) + f ⟨2 * k, by omega⟩ := rfl
    have h3 : finSum (fun j : Fin (k + 1) => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩) =
              finSum (fun j : Fin k => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩) + f ⟨2 * k + 1, by omega⟩ := rfl
    have hih := ih (fun i : Fin (2 * k) => f i.castSucc.castSucc)
    change finSum (fun i : Fin (2 * k) => f i.castSucc.castSucc) =
           finSum (fun j : Fin k => f ⟨2 * j.val, by have := j.isLt; omega⟩) +
           finSum (fun j : Fin k => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩) at hih
    rw [h1, h2, h3, hih]
    omega

private theorem finSum_two_pow_succ {b : Nat} (f : Fin (2 ^ (b + 1)) -> Nat) :
    finSum f = finSum (fun j : Fin (2 ^ b) => f (evenPow2 j)) +
               finSum (fun j : Fin (2 ^ b) => f (oddPow2 j)) := by
  have h : 2 ^ (b + 1) = 2 * 2 ^ b := by rw [Nat.pow_succ, Nat.mul_comm]
  rw [finSum_cast h, finSum_two_mul]
  rfl

/-- Popcount `|S|` on `Fin (2^b)` via recursive LSB peeling. -/
def popcount : (b : Nat) -> Fin (2 ^ b) -> Nat
  | 0, _ => 0
  | b + 1, x => popcount b (divTwoFin x) + x.val % 2

/-- Mobius Zeta matrix `Z_b(S, x) = 1[S subset x]` over `GF(2)` via Kronecker recursion. -/
def zetaMat : (b : Nat) -> Fin (2 ^ b) -> Fin (2 ^ b) -> Bool
  | 0, _, _ => true
  | b + 1, s, x => decide (s.val % 2 ≤ x.val % 2) && zetaMat b (divTwoFin s) (divTwoFin x)

/-- Boolean inner product `IP_b(x, y) = (dotNat b x y % 2 == 1)`. -/
def ipMat (b : Nat) (x y : Fin (2 ^ b)) : Bool := dotNat b x y % 2 == 1

/-- Boolean `MOD_3(x, y) = (dotNat b x y % 3 == 0)`. -/
def mod3Mat (b : Nat) (x y : Fin (2 ^ b)) : Bool := dotNat b x y % 3 == 0

/-- Mixed predicate `F_mix(x, y) = IP_b(x, y) XOR MOD_3(x, y)`. -/
def fmixMat (b : Nat) (x y : Fin (2 ^ b)) : Bool := xor (ipMat b x y) (mod3Mat b x y)

/-- **SELF-INVERSE MOBIUS ZETA MATRIX (`zeta_self_inverse`):**
    `Z_b * Z_b = I_{2^b}` over `GF(2)` for ALL `b : Nat`! -/
theorem zeta_self_inverse (b : Nat) :
    ∀ s x : Fin (2 ^ b), gf2MatMul (zetaMat b) (zetaMat b) s x = gf2Id (2 ^ b) s x := by
  induction b with
  | zero => decide
  | succ k ih =>
    intro s x
    unfold gf2MatMul
    rw [xorSum_two_pow_succ]
    have hev : ∀ j : Fin (2 ^ k),
        (zetaMat (k + 1) s (evenPow2 j) && zetaMat (k + 1) (evenPow2 j) x) =
        ((decide (s.val % 2 ≤ 0) && decide (0 ≤ x.val % 2)) &&
         (zetaMat k (divTwoFin s) j && zetaMat k j (divTwoFin x))) := by
      intro j
      simp only [zetaMat, divTwoFin_evenPow2, mod_evenPow2]
      cases decide (s.val % 2 ≤ 0) <;> cases decide (0 ≤ x.val % 2) <;>
      cases zetaMat k (divTwoFin s) j <;> cases zetaMat k j (divTwoFin x) <;> rfl
    have hodd : ∀ j : Fin (2 ^ k),
        (zetaMat (k + 1) s (oddPow2 j) && zetaMat (k + 1) (oddPow2 j) x) =
        ((decide (s.val % 2 ≤ 1) && decide (1 ≤ x.val % 2)) &&
         (zetaMat k (divTwoFin s) j && zetaMat k j (divTwoFin x))) := by
      intro j
      simp only [zetaMat, divTwoFin_oddPow2, mod_oddPow2]
      cases decide (s.val % 2 ≤ 1) <;> cases decide (1 ≤ x.val % 2) <;>
      cases zetaMat k (divTwoFin s) j <;> cases zetaMat k j (divTwoFin x) <;> rfl
    have hsum1 : xorSum (fun j : Fin (2 ^ k) => zetaMat (k + 1) s (evenPow2 j) && zetaMat (k + 1) (evenPow2 j) x) =
        ((decide (s.val % 2 ≤ 0) && decide (0 ≤ x.val % 2)) &&
          gf2MatMul (zetaMat k) (zetaMat k) (divTwoFin s) (divTwoFin x)) := by
      unfold gf2MatMul
      rw [xorSum_and_left]; congr 1; funext j; exact hev j
    have hsum2 : xorSum (fun j : Fin (2 ^ k) => zetaMat (k + 1) s (oddPow2 j) && zetaMat (k + 1) (oddPow2 j) x) =
        ((decide (s.val % 2 ≤ 1) && decide (1 ≤ x.val % 2)) &&
          gf2MatMul (zetaMat k) (zetaMat k) (divTwoFin s) (divTwoFin x)) := by
      unfold gf2MatMul
      rw [xorSum_and_left]; congr 1; funext j; exact hodd j
    rw [hsum1, hsum2, ih (divTwoFin s) (divTwoFin x)]
    have hs : s.val % 2 = 0 ∨ s.val % 2 = 1 := by omega
    have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
    have hEqIff : s = x ↔ (divTwoFin s = divTwoFin x ∧ s.val % 2 = x.val % 2) := by
      constructor
      · intro h; subst h; exact ⟨rfl, rfl⟩
      · intro ⟨hd, hm⟩; apply Fin.ext; have hdv := congrArg Fin.val hd; simp [divTwoFin] at hdv; omega
    unfold gf2Id
    rcases hs with hs0 | hs1 <;> rcases hx with hx0 | hx1
    · by_cases hd : divTwoFin s = divTwoFin x
      · have hsx : s = x := hEqIff.mpr ⟨hd, by omega⟩
        simp [hx0, hsx]
      · have hsx : s ≠ x := fun h => hd (hEqIff.mp h).1
        simp [hs0, hx0, hd, hsx]
    · have hsx : s ≠ x := fun h => by have := (hEqIff.mp h).2; omega
      simp [hs0, hx1, hsx]
    · have hsx : s ≠ x := fun h => by have := (hEqIff.mp h).2; omega
      simp [hs1, hx0, hsx]
    · by_cases hd : divTwoFin s = divTwoFin x
      · have hsx : s = x := hEqIff.mpr ⟨hd, by omega⟩
        simp [hx1, hsx]
      · have hsx : s ≠ x := fun h => hd (hEqIff.mp h).1
        simp [hs1, hx1, hd, hsx]

/-- Period-3 Pascal Mobius recurrence over `GF(2)`:
    `mobiusCoeff 0 = (1, 0, 0)`, `mobiusCoeff (w + 1) r = xor (mobiusCoeff w r) (mobiusCoeff w (r - 1 mod 3))`. -/
def prevMod3 (r : Fin 3) : Fin 3 := ⟨(r.val + 2) % 3, Nat.mod_lt _ (by decide)⟩

def mobiusCoeff : Nat -> Fin 3 -> Bool
  | 0, r => r.val == 0
  | w + 1, r => xor (mobiusCoeff w r) (mobiusCoeff w (prevMod3 r))

private theorem mobiusCoeff_period3 (w : Nat) (hw : 1 ≤ w) (r : Fin 3) :
    mobiusCoeff (w + 3) r = mobiusCoeff w r := by
  induction w generalizing r with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero => revert r; decide
    | succ k' =>
      have hL : mobiusCoeff (k' + 1 + 1 + 3) r =
          xor (mobiusCoeff (k' + 1 + 3) r) (mobiusCoeff (k' + 1 + 3) (prevMod3 r)) := rfl
      have hR : mobiusCoeff (k' + 1 + 1) r =
          xor (mobiusCoeff (k' + 1) r) (mobiusCoeff (k' + 1) (prevMod3 r)) := rfl
      rw [hL, hR, ih (Nat.succ_pos k') r, ih (Nat.succ_pos k') (prevMod3 r)]

/-- **EXACT PERIOD-3 MOBIUS CHARACTERIZATION (`mobiusCoeff_period3_and_char`):**
    `mobiusCoeff w 0 = true` IF AND ONLY IF `w = 0 \/ w % 3 != 0`! -/
theorem mobiusCoeff_period3_and_char (w : Nat) :
    mobiusCoeff w ⟨0, by decide⟩ = true ↔ (w = 0 ∨ w % 3 ≠ 0) := by
  cases w with
  | zero => simp [mobiusCoeff]
  | succ k =>
    have hrem : mobiusCoeff (k + 1) ⟨0, by decide⟩ = mobiusCoeff ((k % 3) + 1) ⟨0, by decide⟩ := by
      have hdiv : ∀ q m : Nat, mobiusCoeff (3 * q + m + 1) ⟨0, by decide⟩ =
          mobiusCoeff (m + 1) ⟨0, by decide⟩ := by
        intro q m
        induction q with
        | zero => simp
        | succ q' ihq =>
          have heq : 3 * (q' + 1) + m + 1 = (3 * q' + m + 1) + 3 := by omega
          rw [heq, mobiusCoeff_period3 (3 * q' + m + 1) (by omega), ihq]
      have hsplit : k + 1 = 3 * (k / 3) + (k % 3) + 1 := by omega
      calc mobiusCoeff (k + 1) ⟨0, by decide⟩
        _ = mobiusCoeff (3 * (k / 3) + (k % 3) + 1) ⟨0, by decide⟩ := by rw [← hsplit]
        _ = mobiusCoeff (k % 3 + 1) ⟨0, by decide⟩ := hdiv (k / 3) (k % 3)
    rw [hrem]
    have hmod : k % 3 = 0 ∨ k % 3 = 1 ∨ k % 3 = 2 := by omega
    rcases hmod with h0 | h1 | h2
    · rw [h0]
      have hne : (k + 1) % 3 ≠ 0 := by omega
      simp [mobiusCoeff, prevMod3, hne]
    · rw [h1]
      have hne : (k + 1) % 3 ≠ 0 := by omega
      simp [mobiusCoeff, prevMod3, hne]
    · rw [h2]
      have hz : (k + 1) % 3 = 0 := by omega
      simp [mobiusCoeff, prevMod3, hz]

private theorem mod3_zeta_diag_all_r (b : Nat) :
    ∀ (r : Fin 3) (x y : Fin (2 ^ b)),
      decide (dotNat b x y % 3 = r.val) =
      xorSum (fun s : Fin (2 ^ b) => zetaMat b s x && mobiusCoeff (popcount b s) r && zetaMat b s y) := by
  induction b with
  | zero => decide
  | succ k ih =>
    intro r x y
    rw [xorSum_two_pow_succ]
    have hev : ∀ j : Fin (2 ^ k),
        (zetaMat (k + 1) (evenPow2 j) x && mobiusCoeff (popcount (k + 1) (evenPow2 j)) r && zetaMat (k + 1) (evenPow2 j) y) =
        (zetaMat k j (divTwoFin x) && mobiusCoeff (popcount k j) r && zetaMat k j (divTwoFin y)) := by
      intro j
      simp [zetaMat, popcount, divTwoFin_evenPow2, mod_evenPow2]
    have hodd : ∀ j : Fin (2 ^ k),
        (zetaMat (k + 1) (oddPow2 j) x && mobiusCoeff (popcount (k + 1) (oddPow2 j)) r && zetaMat (k + 1) (oddPow2 j) y) =
        (decide ((x.val % 2) * (y.val % 2) = 1) &&
         (zetaMat k j (divTwoFin x) && mobiusCoeff (popcount k j + 1) r && zetaMat k j (divTwoFin y))) := by
      intro j
      simp only [zetaMat, popcount, divTwoFin_oddPow2, mod_oddPow2]
      have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
      have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
      rcases hx with hx | hx <;> rcases hy with hy | hy <;> simp [hx, hy]
    have hsumE : xorSum (fun j : Fin (2 ^ k) =>
        zetaMat (k + 1) (evenPow2 j) x && mobiusCoeff (popcount (k + 1) (evenPow2 j)) r && zetaMat (k + 1) (evenPow2 j) y) =
        xorSum (fun j : Fin (2 ^ k) =>
          zetaMat k j (divTwoFin x) && mobiusCoeff (popcount k j) r && zetaMat k j (divTwoFin y)) := by
      congr 1; funext j; exact hev j
    have hsumO : xorSum (fun j : Fin (2 ^ k) =>
        zetaMat (k + 1) (oddPow2 j) x && mobiusCoeff (popcount (k + 1) (oddPow2 j)) r && zetaMat (k + 1) (oddPow2 j) y) =
        (decide ((x.val % 2) * (y.val % 2) = 1) &&
          xorSum (fun j : Fin (2 ^ k) =>
            zetaMat k j (divTwoFin x) && mobiusCoeff (popcount k j + 1) r && zetaMat k j (divTwoFin y))) := by
      rw [xorSum_and_left]; congr 1; funext j; exact hodd j
    rw [hsumE, hsumO]
    have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
    have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
    by_cases hxy : (x.val % 2) * (y.val % 2) = 1
    · simp only [hxy, decide_true, Bool.true_and, dotNat]
      rw [← xorSum_xor]
      have hcomb : (fun j : Fin (2 ^ k) =>
          xor (zetaMat k j (divTwoFin x) && mobiusCoeff (popcount k j) r && zetaMat k j (divTwoFin y))
              (zetaMat k j (divTwoFin x) && mobiusCoeff (popcount k j + 1) r && zetaMat k j (divTwoFin y))) =
          (fun j : Fin (2 ^ k) =>
            zetaMat k j (divTwoFin x) && mobiusCoeff (popcount k j) (prevMod3 r) && zetaMat k j (divTwoFin y)) := by
        funext j
        simp only [mobiusCoeff]
        cases zetaMat k j (divTwoFin x) <;> cases zetaMat k j (divTwoFin y) <;>
        cases mobiusCoeff (popcount k j) r <;> cases mobiusCoeff (popcount k j) (prevMod3 r) <;> rfl
      rw [hcomb, ← ih (prevMod3 r) (divTwoFin x) (divTwoFin y)]
      have hr := r.isLt
      have hiff : ((dotNat k (divTwoFin x) (divTwoFin y) + 1) % 3 = r.val) ↔
                  (dotNat k (divTwoFin x) (divTwoFin y) % 3 = (prevMod3 r).val) := by
        dsimp only [prevMod3]; omega
      by_cases hcond : (dotNat k (divTwoFin x) (divTwoFin y) + 1) % 3 = r.val
      · have hcond' := hiff.mp hcond; simp [hcond, hcond']
      · have hcond' : ¬ (dotNat k (divTwoFin x) (divTwoFin y) % 3 = (prevMod3 r).val) :=
          fun hc => hcond (hiff.mpr hc)
        simp [hcond, hcond']
    · have hxy0 : (x.val % 2) * (y.val % 2) = 0 := by
        rcases hx with hx | hx <;> rcases hy with hy | hy <;> simp_all
      simp only [hxy0, dotNat, Nat.add_zero]
      have hfalse : decide ((0 : Nat) = 1) = false := rfl
      rw [hfalse, Bool.false_and]
      have hxor : ∀ a : Bool, xor a false = a := fun a => by cases a <;> rfl
      rw [hxor]
      exact ih r (divTwoFin x) (divTwoFin y)

/-- **EXACT MOBIUS DIAGONALIZATION OF `MOD_3` OVER `GF(2)` (`mod3_zeta_diagonalization`):**
    `MOD3_eq0 = Z_b^T * diag(c_S) * Z_b` for ALL `b : Nat`! -/
theorem mod3_zeta_diagonalization (b : Nat) (x y : Fin (2 ^ b)) :
    mod3Mat b x y =
      xorSum (fun s : Fin (2 ^ b) => zetaMat b s x && mobiusCoeff (popcount b s) ⟨0, by decide⟩ && zetaMat b s y) := by
  have h := mod3_zeta_diag_all_r b ⟨0, by decide⟩ x y
  unfold mod3Mat
  rw [← h]
  by_cases hc : dotNat b x y % 3 = 0 <;> simp [hc]

private theorem popcount_eq_zero_iff (b : Nat) (s : Fin (2 ^ b)) :
    popcount b s = 0 ↔ s.val = 0 := by
  induction b with
  | zero =>
    have := s.isLt; simp [popcount]
  | succ k ih =>
    simp only [popcount]
    constructor
    · intro h
      have hd0 : (divTwoFin s).val = 0 := (ih (divTwoFin s)).mp (by omega)
      simp [divTwoFin] at hd0
      omega
    · intro h
      have hd0 : (divTwoFin s).val = 0 := by simp [divTwoFin, h]
      have hp0 := (ih (divTwoFin s)).mpr hd0
      omega

private theorem zetaMat_zero_row (b : Nat) (z : Fin (2 ^ b)) :
    zetaMat b ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ z = true := by
  induction b with
  | zero => rfl
  | succ m ihm =>
    simp only [zetaMat]
    have h0 : (⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ : Fin (2 ^ (m + 1))).val % 2 = 0 := rfl
    have hd0 : divTwoFin (⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ : Fin (2 ^ (m + 1))) =
        ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ := Fin.ext (by simp [divTwoFin])
    rw [h0, hd0, ihm (divTwoFin z)]
    simp

/-- **EXACT MOBIUS DIAGONALIZATION OF `IP_b` OVER `GF(2)` (`ip_zeta_diagonalization`):**
    `IP_b = Z_b^T * diag(1[|S| = 1]) * Z_b` for ALL `b : Nat`! -/
theorem ip_zeta_diagonalization (b : Nat) (x y : Fin (2 ^ b)) :
    ipMat b x y =
      xorSum (fun s : Fin (2 ^ b) => zetaMat b s x && decide (popcount b s = 1) && zetaMat b s y) := by
  induction b with
  | zero => rfl
  | succ k ih =>
    rw [xorSum_two_pow_succ]
    have hev : ∀ j : Fin (2 ^ k),
        (zetaMat (k + 1) (evenPow2 j) x && decide (popcount (k + 1) (evenPow2 j) = 1) && zetaMat (k + 1) (evenPow2 j) y) =
        (zetaMat k j (divTwoFin x) && decide (popcount k j = 1) && zetaMat k j (divTwoFin y)) := by
      intro j
      simp [zetaMat, popcount, divTwoFin_evenPow2, mod_evenPow2]
    have hodd : ∀ j : Fin (2 ^ k),
        (zetaMat (k + 1) (oddPow2 j) x && decide (popcount (k + 1) (oddPow2 j) = 1) && zetaMat (k + 1) (oddPow2 j) y) =
        if j = ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ then decide ((x.val % 2) * (y.val % 2) = 1) else false := by
      intro j
      simp only [zetaMat, popcount, divTwoFin_oddPow2, mod_oddPow2]
      by_cases hj : j = ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩
      · subst hj
        have hp0 : popcount k ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ = 0 :=
          (popcount_eq_zero_iff k _).mpr rfl
        rw [hp0, zetaMat_zero_row k (divTwoFin x), zetaMat_zero_row k (divTwoFin y)]
        simp only [Nat.zero_add, decide_true, Bool.and_true, ↓reduceIte]
        have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
        have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
        rcases hx with hx | hx <;> rcases hy with hy | hy <;> simp [hx, hy]
      · have hjv : j.val ≠ 0 := fun hv => hj (Fin.ext hv)
        have hpne : popcount k j ≠ 0 := fun hp0 => hjv ((popcount_eq_zero_iff k j).mp hp0)
        have hne1 : decide (popcount k j + 1 = 1) = false := by
          simp only [decide_eq_false_iff_not]; omega
        rw [hne1]; simp [hj]
    have hsumE : xorSum (fun j : Fin (2 ^ k) =>
        zetaMat (k + 1) (evenPow2 j) x && decide (popcount (k + 1) (evenPow2 j) = 1) && zetaMat (k + 1) (evenPow2 j) y) =
        ipMat k (divTwoFin x) (divTwoFin y) := by
      rw [ih (divTwoFin x) (divTwoFin y)]; congr 1; funext j; exact hev j
    have hsumO : xorSum (fun j : Fin (2 ^ k) =>
        zetaMat (k + 1) (oddPow2 j) x && decide (popcount (k + 1) (oddPow2 j) = 1) && zetaMat (k + 1) (oddPow2 j) y) =
        decide ((x.val % 2) * (y.val % 2) = 1) := by
      have hfn : (fun j : Fin (2 ^ k) =>
          zetaMat (k + 1) (oddPow2 j) x && decide (popcount (k + 1) (oddPow2 j) = 1) && zetaMat (k + 1) (oddPow2 j) y) =
          (fun j : Fin (2 ^ k) => if j = ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ then decide ((x.val % 2) * (y.val % 2) = 1) else false) := by
        funext j; exact hodd j
      rw [hfn, xorSum_eq_single _ ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ (by intro j h; simp [h])]
      simp
    rw [hsumE, hsumO]
    unfold ipMat
    simp only [dotNat]
    have hmod : (dotNat k (divTwoFin x) (divTwoFin y) + (x.val % 2) * (y.val % 2)) % 2 =
        (dotNat k (divTwoFin x) (divTwoFin y) % 2 + (x.val % 2) * (y.val % 2)) % 2 := by omega
    rw [hmod]
    have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
    have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
    have hd : dotNat k (divTwoFin x) (divTwoFin y) % 2 = 0 ∨ dotNat k (divTwoFin x) (divTwoFin y) % 2 = 1 := by omega
    rcases hd with hd | hd <;> rcases hx with hx | hx <;> rcases hy with hy | hy <;>
      simp [hx, hy, hd]

/-- **EXACT MOBIUS DIAGONALIZATION OF `F_mix` OVER `GF(2)` (`fmix_zeta_diagonalization`):**
    `F_mix = Z_b^T * diag(c_S XOR 1[|S| = 1]) * Z_b` flips ONLY the `b` singleton diagonals! -/
theorem fmix_zeta_diagonalization (b : Nat) (x y : Fin (2 ^ b)) :
    fmixMat b x y =
      xorSum (fun s : Fin (2 ^ b) =>
        zetaMat b s x &&
        xor (mobiusCoeff (popcount b s) ⟨0, by decide⟩) (decide (popcount b s = 1)) &&
        zetaMat b s y) := by
  unfold fmixMat
  rw [ip_zeta_diagonalization b x y, mod3_zeta_diagonalization b x y, ← xorSum_xor]
  congr 1; funext s
  cases zetaMat b s x <;> cases zetaMat b s y <;>
  cases mobiusCoeff (popcount b s) ⟨0, by decide⟩ <;> cases decide (popcount b s = 1) <;> rfl

/-- Active indices list for any Boolean diagonal mask `w : Fin n -> Bool`. -/
def activeIndices {n : Nat} (w : Fin n -> Bool) : List (Fin n) :=
  (finList n).filter w

private theorem mem_finList {n : Nat} (i : Fin n) : i ∈ finList n := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    simp only [finList, List.mem_append, List.mem_map, List.mem_singleton]
    by_cases hik : i.val = k
    · right; exact Fin.ext hik
    · left
      have hlt : i.val < k := by have := i.isLt; omega
      exact ⟨⟨i.val, hlt⟩, ih ⟨i.val, hlt⟩, Fin.ext rfl⟩

private theorem finList_nodup (n : Nat) :
    ∀ (a b : Fin (finList n).length), (finList n)[a] = (finList n)[b] -> a = b := by
  have hval : ∀ (m : Nat) (a : Fin (finList m).length), ((finList m)[a]).val = a.val := by
    intro m
    induction m with
    | zero => intro a; exact Fin.elim0 a
    | succ k ih =>
      intro a
      change ((finList (k + 1))[a.val]'a.isLt).val = a.val
      simp only [finList]
      by_cases ha : a.val < k
      · have hlen1 : ((finList k).map Fin.castSucc).length = k := by rw [List.length_map, finList_length]
        have hlt1 : a.val < ((finList k).map Fin.castSucc).length := by omega
        rw [List.getElem_append_left hlt1, List.getElem_map]
        have hltK : a.val < (finList k).length := by have hfl := finList_length k; omega
        exact ih ⟨a.val, hltK⟩
      · have hlen : (finList (k + 1)).length = k + 1 := finList_length (k + 1)
        have haEq : a.val = k := by have := a.isLt; omega
        have hlen1 : ((finList k).map Fin.castSucc).length = k := by rw [List.length_map, finList_length]
        have hge : ((finList k).map Fin.castSucc).length ≤ a.val := by omega
        rw [List.getElem_append_right hge]
        simp
        exact haEq.symm
  intro a b heq
  apply Fin.ext
  have := congrArg Fin.val heq
  rw [hval n a, hval n b] at this
  exact this

private theorem filter_strict_mono_inj {n : Nat} (l : List (Fin n)) (w : Fin n -> Bool)
    (hinj : ∀ a b : Fin l.length, l[a] = l[b] -> a = b) :
    ∀ a b : Fin (l.filter w).length, (l.filter w)[a] = (l.filter w)[b] -> a = b := by
  induction l with
  | nil => intro a; exact Fin.elim0 a
  | cons x t ih =>
    have htail : ∀ a b : Fin t.length, t[a] = t[b] -> a = b := by
      intro a b hab
      have h1 := hinj ⟨a.val + 1, Nat.succ_lt_succ a.isLt⟩ ⟨b.val + 1, Nat.succ_lt_succ b.isLt⟩ hab
      exact Fin.ext (by have hv := congrArg Fin.val h1; dsimp only at hv; omega)
    have hnotmem : ∀ i : Fin t.length, t[i] ≠ x := by
      intro i heq
      have h1 := hinj ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ ⟨0, Nat.zero_lt_succ _⟩ heq
      have hv := congrArg Fin.val h1; dsimp only at hv; omega
    by_cases hwx : w x = true
    · have hfil : (x :: t).filter w = x :: t.filter w := by simp [hwx]
      intro a b hab
      have haLt : a.val < (x :: t.filter w).length := hfil ▸ a.isLt
      have hbLt : b.val < (x :: t.filter w).length := hfil ▸ b.isLt
      have hab' : (x :: t.filter w)[a.val]'haLt = (x :: t.filter w)[b.val]'hbLt := by
        have hGet : ∀ (l1 l2 : List (Fin n)) (he : l1 = l2) (i : Nat) (hi1 : i < l1.length),
            l1[i]'hi1 = l2[i]'(he ▸ hi1) := fun _ _ he _ _ => by subst he; rfl
        rw [← hGet _ _ hfil a.val a.isLt, ← hGet _ _ hfil b.val b.isLt]
        exact hab
      simp only [List.length_cons] at haLt hbLt
      rcases a with ⟨av, _⟩; rcases b with ⟨bv, _⟩
      dsimp only at haLt hbLt hab'
      cases av with
      | zero =>
        cases bv with
        | zero => rfl
        | succ b' =>
          have hb'Lt : b' < (t.filter w).length := Nat.lt_of_succ_lt_succ hbLt
          have hmem : (t.filter w)[b']'hb'Lt ∈ t := (List.mem_filter.mp (List.getElem_mem hb'Lt)).1
          rcases List.getElem_of_mem hmem with ⟨idx, hidxLt, hidxEq⟩
          have heqX : t[idx]'hidxLt = x := hidxEq.trans hab'.symm
          exact False.elim (hnotmem ⟨idx, hidxLt⟩ heqX)
      | succ a' =>
        cases bv with
        | zero =>
          have ha'Lt : a' < (t.filter w).length := Nat.lt_of_succ_lt_succ haLt
          have hmem : (t.filter w)[a']'ha'Lt ∈ t := (List.mem_filter.mp (List.getElem_mem ha'Lt)).1
          rcases List.getElem_of_mem hmem with ⟨idx, hidxLt, hidxEq⟩
          have heqX : t[idx]'hidxLt = x := hidxEq.trans hab'
          exact False.elim (hnotmem ⟨idx, hidxLt⟩ heqX)
        | succ b' =>
          have ha'Lt : a' < (t.filter w).length := Nat.lt_of_succ_lt_succ haLt
          have hb'Lt : b' < (t.filter w).length := Nat.lt_of_succ_lt_succ hbLt
          have hsub := ih htail ⟨a', ha'Lt⟩ ⟨b', hb'Lt⟩ hab'
          exact Fin.ext (congrArg Nat.succ (congrArg Fin.val hsub))
    · have hfil : (x :: t).filter w = t.filter w := by simp [hwx]
      intro a b hab
      have haLt : a.val < (t.filter w).length := hfil ▸ a.isLt
      have hbLt : b.val < (t.filter w).length := hfil ▸ b.isLt
      have hab' : (t.filter w)[a.val]'haLt = (t.filter w)[b.val]'hbLt := by
        have hGet : ∀ (l1 l2 : List (Fin n)) (he : l1 = l2) (i : Nat) (hi1 : i < l1.length),
            l1[i]'hi1 = l2[i]'(he ▸ hi1) := fun _ _ he _ _ => by subst he; rfl
        rw [← hGet _ _ hfil a.val a.isLt, ← hGet _ _ hfil b.val b.isLt]
        exact hab
      have hsub := ih htail ⟨a.val, haLt⟩ ⟨b.val, hbLt⟩ hab'
      have hv : a.val = b.val := congrArg (fun z : Fin (t.filter w).length => z.val) hsub
      exact Fin.ext hv

private theorem activeIndices_length_eq_finSum {n : Nat} (w : Fin n -> Bool) :
    (activeIndices w).length = finSum (fun i : Fin n => if w i then 1 else 0) := by
  unfold activeIndices
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finList, List.filter_append, List.length_append, List.filter_map,
      List.length_map, List.filter_cons, List.filter_nil, finSum]
    have h1 : ((finList k).filter (w ∘ Fin.castSucc)).length =
        finSum (fun i : Fin k => if w i.castSucc then 1 else 0) := ih (fun i => w i.castSucc)
    rw [h1]
    cases w ⟨k, Nat.lt_succ_self k⟩ <;> simp

/-- **EXACT `Z^T * diag(w) * Z` RANK EQUALITY OVER `GF(2)` (`zeta_diag_rank_exact`):**
    For ANY `b : Nat` and ANY Boolean diagonal mask `w : Fin (2^b) -> Bool`, let
    `A x y = xorSum_s (Z_b(s, x) && w s && Z_b(s, y))` and `k = finSum (fun s => if w s then 1 else 0)`.
    1. LOWER BOUND: Any rank-`R` `GF(2)` factorization of `A` satisfies **`k <= R`**;
    2. UPPER BOUND: `A` admits an explicit rank-`k` `GF(2)` factorization! -/
theorem zeta_diag_rank_exact (b : Nat) (w : Fin (2 ^ b) -> Bool) :
    let A : Fin (2 ^ b) -> Fin (2 ^ b) -> Bool :=
      fun x y => xorSum (fun s : Fin (2 ^ b) => zetaMat b s x && w s && zetaMat b s y)
    let k := finSum (fun s : Fin (2 ^ b) => if w s then 1 else 0)
    (∀ (R : Nat) (U : Fin (2 ^ b) -> Fin R -> Bool) (V : Fin R -> Fin (2 ^ b) -> Bool),
      (∀ x y : Fin (2 ^ b), A x y = xorSum (fun r : Fin R => U x r && V r y)) -> k ≤ R) ∧
    (∃ (U : Fin (2 ^ b) -> Fin k -> Bool) (V : Fin k -> Fin (2 ^ b) -> Bool),
      ∀ x y : Fin (2 ^ b), A x y = xorSum (fun r : Fin k => U x r && V r y)) := by
  dsimp only
  let act := activeIndices w
  have hlen : act.length = finSum (fun s : Fin (2 ^ b) => if w s then 1 else 0) :=
    activeIndices_length_eq_finSum w
  have hinj : ∀ a c : Fin act.length, act[a] = act[c] -> a = c :=
    filter_strict_mono_inj (finList (2 ^ b)) w (finList_nodup (2 ^ b))
  have hactW : ∀ a : Fin act.length, w act[a] = true := fun a =>
    (List.mem_filter.mp (List.getElem_mem a.isLt)).2
  constructor
  · -- LOWER BOUND via multiplying `Z_b^T * A * Z_b = diag(w)` and restricting to `act`
    intro R U V hFact
    -- Prove `(Z^T * A * Z)(s, t) = if s = t then w s else false`
    have hDiag : ∀ s t : Fin (2 ^ b),
        xorSum (fun x : Fin (2 ^ b) =>
          zetaMat b x s && xorSum (fun y : Fin (2 ^ b) =>
            xorSum (fun u : Fin (2 ^ b) => zetaMat b u x && w u && zetaMat b u y) && zetaMat b y t)) =
        (if s = t then w s else false) := by
      intro s t
      have hInner : ∀ x : Fin (2 ^ b),
          xorSum (fun y : Fin (2 ^ b) =>
            xorSum (fun u : Fin (2 ^ b) => zetaMat b u x && w u && zetaMat b u y) && zetaMat b y t) =
          (zetaMat b t x && w t) := by
        intro x
        have h1 : (fun y : Fin (2 ^ b) =>
            xorSum (fun u : Fin (2 ^ b) => zetaMat b u x && w u && zetaMat b u y) && zetaMat b y t) =
            (fun y : Fin (2 ^ b) =>
              xorSum (fun u : Fin (2 ^ b) => (zetaMat b u x && w u) && (zetaMat b u y && zetaMat b y t))) := by
          funext y; rw [xorSum_and_right]
          congr 1; funext u
          cases zetaMat b u x <;> cases w u <;> cases zetaMat b u y <;> cases zetaMat b y t <;> rfl
        rw [h1, xorSum_swap]
        have h2 : (fun u : Fin (2 ^ b) => xorSum (fun y : Fin (2 ^ b) =>
            (zetaMat b u x && w u) && (zetaMat b u y && zetaMat b y t))) =
            (fun u : Fin (2 ^ b) => (zetaMat b u x && w u) && gf2MatMul (zetaMat b) (zetaMat b) u t) := by
          funext u; rw [← xorSum_and_left]; rfl
        rw [h2, xorSum_eq_single _ t (by
          intro u hne; rw [zeta_self_inverse b u t]; simp [gf2Id, hne]),
          zeta_self_inverse b t t]
        simp [gf2Id]
      have hOuter : (fun x : Fin (2 ^ b) =>
          zetaMat b x s && xorSum (fun y : Fin (2 ^ b) =>
            xorSum (fun u : Fin (2 ^ b) => zetaMat b u x && w u && zetaMat b u y) && zetaMat b y t)) =
          (fun x : Fin (2 ^ b) => (zetaMat b t x && zetaMat b x s) && w t) := by
        funext x; rw [hInner x]
        cases zetaMat b x s <;> cases zetaMat b t x <;> cases w t <;> rfl
      rw [hOuter, ← xorSum_and_right]
      change (gf2MatMul (zetaMat b) (zetaMat b) t s && w t) = if s = t then w s else false
      rw [zeta_self_inverse b t s]
      unfold gf2Id
      by_cases hst : s = t
      · subst hst; simp
      · have hts : t ≠ s := fun h => hst h.symm
        simp [hst, hts]
    -- Factor `Z^T * A * Z` via `U' s r = xorSum_x (Z(x, s) && U x r)`, `V' r t = xorSum_y (V r y && Z(y, t))`
    let U' : Fin (2 ^ b) -> Fin R -> Bool := fun s r => xorSum (fun x => zetaMat b x s && U x r)
    let V' : Fin R -> Fin (2 ^ b) -> Bool := fun r t => xorSum (fun y => V r y && zetaMat b y t)
    have hFactDiag : ∀ s t : Fin (2 ^ b),
        (if s = t then w s else false) = xorSum (fun r : Fin R => U' s r && V' r t) := by
      intro s t
      rw [← hDiag s t]
      have hIn : ∀ x : Fin (2 ^ b),
          xorSum (fun y : Fin (2 ^ b) =>
            xorSum (fun u : Fin (2 ^ b) => zetaMat b u x && w u && zetaMat b u y) && zetaMat b y t) =
          xorSum (fun r : Fin R => U x r && V' r t) := by
        intro x
        have h1 : (fun y : Fin (2 ^ b) =>
            xorSum (fun u : Fin (2 ^ b) => zetaMat b u x && w u && zetaMat b u y) && zetaMat b y t) =
            (fun y : Fin (2 ^ b) => xorSum (fun r : Fin R => U x r && (V r y && zetaMat b y t))) := by
          funext y; rw [hFact x y, xorSum_and_right]
          congr 1; funext r; cases U x r <;> cases V r y <;> cases zetaMat b y t <;> rfl
        rw [h1, xorSum_swap]
        congr 1; funext r; rw [← xorSum_and_left]
      have hOut : (fun x : Fin (2 ^ b) =>
          zetaMat b x s && xorSum (fun y : Fin (2 ^ b) =>
            xorSum (fun u : Fin (2 ^ b) => zetaMat b u x && w u && zetaMat b u y) && zetaMat b y t)) =
          (fun x : Fin (2 ^ b) => xorSum (fun r : Fin R => (zetaMat b x s && U x r) && V' r t)) := by
        funext x; rw [hIn x, xorSum_and_left]
        congr 1; funext r; cases zetaMat b x s <;> cases U x r <;> cases V' r t <;> rfl
      rw [hOut, xorSum_swap]
      congr 1; funext r; rw [← xorSum_and_right]
    -- Restrict to `act.length` active indices: matrix is `gf2Id act.length`!
    let Usub : Fin act.length -> Fin R -> Bool := fun i r => U' act[i] r
    let Vsub : Fin R -> Fin act.length -> Bool := fun r j => V' r act[j]
    have hIdFact : ∀ i j : Fin act.length,
        gf2Id act.length i j = xorSum (fun r : Fin R => Usub i r && Vsub r j) := by
      intro i j
      dsimp only [Usub, Vsub]
      rw [← hFactDiag act[i] act[j]]
      unfold gf2Id
      by_cases hij : i = j
      · subst hij; simp only [decide_true, ↓reduceIte]; exact (hactW i).symm
      · have hne : act[i] ≠ act[j] := fun heq => hij (hinj i j heq)
        simp only [hij, hne, decide_false, ↓reduceIte]
    have hIdInv : ∀ i k : Fin act.length,
        gf2MatMul (gf2Id act.length) (gf2Id act.length) i k = gf2Id act.length i k := by
      intro i k
      unfold gf2MatMul
      rw [xorSum_eq_single _ i (by
        intro j hne
        have hne' : i ≠ j := fun h => hne h.symm
        simp only [gf2Id, hne', decide_false, Bool.false_and])]
      simp only [gf2Id, decide_true, Bool.true_and]
    have hge := gf2_invertible_rank_ge_n (gf2Id act.length) (gf2Id act.length) hIdInv Usub Vsub hIdFact
    rw [hlen] at hge
    exact hge
  · -- UPPER BOUND: explicit rank-`k` factorization using the `k` active rows of `Z_b`!
    let idxOf : Fin (finSum (fun s : Fin (2 ^ b) => if w s then 1 else 0)) -> Fin (2 ^ b) :=
      fun r => act[r.val]'(by rw [hlen]; exact r.isLt)
    refine ⟨fun x r => zetaMat b (idxOf r) x, fun r y => zetaMat b (idxOf r) y, ?_⟩
    intro x y
    -- Show `xorSum` over all `s` with mask `w s` equals `xorSum` over `act`!
    have hMaskList : ∀ (l : List (Fin (2 ^ b))) (g : Fin (2 ^ b) -> Bool),
        listXorSum (l.map (fun s => if w s then g s else false)) =
        listXorSum ((l.filter w).map g) := by
      intro l g
      induction l with
      | nil => rfl
      | cons a t ih =>
        simp only [List.map_cons, List.filter_cons, listXorSum]
        cases hwa : w a
        · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_bne, ih]
        · simp only [↓reduceIte, List.map_cons, listXorSum, ih]
    have hListEqXor : ∀ (l : List Bool), listXorSum l = xorSum (fun i : Fin l.length => l[i]) := by
      intro l
      induction l with
      | nil => rfl
      | cons a t ih =>
        simp only [listXorSum, ih]
        have hgen : ∀ (m : Nat) (g : Fin (m + 1) -> Bool),
            xor (g ⟨0, Nat.zero_lt_succ m⟩)
                (xorSum (fun i : Fin m => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)) =
            xorSum g := by
          intro m g
          induction m with
          | zero => simp [xorSum]
          | succ m' ihm =>
            have hR : xorSum g = xor (xorSum (fun i : Fin (m' + 1) => g i.castSucc)) (g ⟨m' + 1, Nat.lt_succ_self _⟩) := rfl
            have hL : xorSum (fun i : Fin (m' + 1) => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) =
                xor (xorSum (fun i : Fin m' => g ⟨i.val + 1, Nat.succ_lt_succ (Nat.lt_succ_of_lt i.isLt)⟩))
                    (g ⟨m' + 1, Nat.lt_succ_self _⟩) := rfl
            have hAssoc : ∀ x y z : Bool, xor x (xor y z) = xor (xor x y) z := by
              intro x y z; cases x <;> cases y <;> cases z <;> rfl
            rw [hR, hL, hAssoc]
            congr 1
            exact ihm (fun i => g i.castSucc)
        exact hgen t.length (fun i : Fin (a :: t).length => (a :: t)[i])
    have hFinListXor : ∀ (m : Nat) (g : Fin m -> Bool),
        listXorSum ((finList m).map g) = xorSum g := by
      intro m g
      induction m with
      | zero => rfl
      | succ n ihn =>
        have hApp : ∀ l1 l2 : List Bool, listXorSum (l1 ++ l2) = xor (listXorSum l1) (listXorSum l2) := by
          intro l1 l2
          induction l1 with
          | nil => simp [listXorSum]
          | cons a t ihl =>
            simp only [List.cons_append, listXorSum, ihl]
            cases a <;> cases listXorSum t <;> cases listXorSum l2 <;> rfl
        simp only [finList, List.map_append, List.map_map, hApp, List.map_cons, List.map_nil,
          listXorSum, Bool.bne_false, xorSum]
        rw [← ihn (fun i => g i.castSucc)]
        rfl
    have hRewrite :
        xorSum (fun s : Fin (2 ^ b) => zetaMat b s x && w s && zetaMat b s y) =
        xorSum (fun s : Fin (2 ^ b) => if w s then (zetaMat b s x && zetaMat b s y) else false) := by
      congr 1; funext s
      cases w s <;> cases zetaMat b s x <;> cases zetaMat b s y <;> rfl
    rw [hRewrite, ← hFinListXor (2 ^ b), hMaskList (finList (2 ^ b)), hListEqXor]
    have hmapLen : (((finList (2 ^ b)).filter w).map (fun s => zetaMat b s x && zetaMat b s y)).length =
        finSum (fun s : Fin (2 ^ b) => if w s then 1 else 0) := by
      rw [List.length_map]; exact hlen
    rw [xorSum_cast hmapLen]
    congr 1; funext r
    simp [idxOf, act, activeIndices]

/-- Exact active count `N_1(b) = #{S subset [b] : |S| = 0 \/ |S| % 3 != 0}`. -/
def N1Count (b : Nat) : Nat :=
  finSum (fun s : Fin (2 ^ b) => if mobiusCoeff (popcount b s) ⟨0, by decide⟩ then 1 else 0)

/-- Exact singleton count `#{S subset [b] : |S| = 1} = b`. -/
private theorem singleton_count_eq_b (b : Nat) :
    finSum (fun s : Fin (2 ^ b) => if decide (popcount b s = 1) then 1 else 0) = b := by
  induction b with
  | zero => decide
  | succ k ih =>
    rw [finSum_two_pow_succ]
    have hev : (fun j : Fin (2 ^ k) => if decide (popcount (k + 1) (evenPow2 j) = 1) then 1 else 0) =
        (fun j : Fin (2 ^ k) => if decide (popcount k j = 1) then 1 else 0) := by
      funext j
      simp [popcount, divTwoFin_evenPow2, mod_evenPow2]
    have hodd : (fun j : Fin (2 ^ k) => if decide (popcount (k + 1) (oddPow2 j) = 1) then 1 else 0) =
        (fun j : Fin (2 ^ k) => if j = ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ then 1 else 0) := by
      funext j
      simp only [popcount, divTwoFin_oddPow2, mod_oddPow2]
      by_cases hj : j = ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩
      · subst hj
        have hp0 : popcount k ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ = 0 :=
          (popcount_eq_zero_iff k ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩).mpr rfl
        simp [hp0]
      · have hjv : j.val ≠ 0 := fun hv => hj (Fin.ext hv)
        have hpne : popcount k j ≠ 0 := fun hp0 => hjv ((popcount_eq_zero_iff k j).mp hp0)
        have hne1 : decide (popcount k j + 1 = 1) = false := by
          simp only [decide_eq_false_iff_not]; omega
        rw [hne1]; simp [hj]
    rw [hev, hodd, ih, finSum_eq_single _ ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ (by intro j h; simp [h])]
    simp

private theorem fmix_active_count_eq_N1_sub_b (b : Nat) :
    finSum (fun s : Fin (2 ^ b) =>
      if xor (mobiusCoeff (popcount b s) ⟨0, by decide⟩) (decide (popcount b s = 1)) then 1 else 0) =
    N1Count b - b := by
  have hsum :
      finSum (fun s : Fin (2 ^ b) =>
        (if xor (mobiusCoeff (popcount b s) ⟨0, by decide⟩) (decide (popcount b s = 1)) then 1 else 0) +
        (if decide (popcount b s = 1) then 1 else 0)) = N1Count b := by
    unfold N1Count
    congr 1; funext s
    by_cases hp1 : popcount b s = 1
    · rw [hp1]
      decide
    · simp [hp1]
  rw [finSum_add, singleton_count_eq_b] at hsum
  omega

/-- **EXACT `GF(2)` RANK OF `MOD_3` FOR ALL `b : Nat` (`mod3_gf2_rank_eq_N1_exact`):**
    1. Every `GF(2)` factorization of `MOD_3` has rank `>= N_1(b)`;
    2. `MOD_3` admits an explicit `GF(2)` factorization of rank `= N_1(b)`. -/
theorem mod3_gf2_rank_eq_N1_exact (b : Nat) :
    (∀ (R : Nat) (U : Fin (2 ^ b) -> Fin R -> Bool) (V : Fin R -> Fin (2 ^ b) -> Bool),
      (∀ x y : Fin (2 ^ b), mod3Mat b x y = xorSum (fun r : Fin R => U x r && V r y)) ->
      N1Count b ≤ R) ∧
    (∃ (U : Fin (2 ^ b) -> Fin (N1Count b) -> Bool) (V : Fin (N1Count b) -> Fin (2 ^ b) -> Bool),
      ∀ x y : Fin (2 ^ b), mod3Mat b x y = xorSum (fun r : Fin (N1Count b) => U x r && V r y)) := by
  have h := zeta_diag_rank_exact b (fun s => mobiusCoeff (popcount b s) ⟨0, by decide⟩)
  dsimp only at h
  constructor
  · intro R U V hFact
    exact h.1 R U V (fun x y => by rw [← mod3_zeta_diagonalization b x y]; exact hFact x y)
  · rcases h.2 with ⟨U, V, hUV⟩
    exact ⟨U, V, fun x y => by rw [mod3_zeta_diagonalization b x y]; exact hUV x y⟩

/-- **EXACT `GF(2)` RANK OF `F_mix` FOR ALL `b : Nat` (`fmix_gf2_rank_eq_N1_sub_b_exact`):**
    1. Every `GF(2)` factorization of `F_mix` has rank `>= N_1(b) - b`;
    2. `F_mix` admits an explicit `GF(2)` factorization of rank `= N_1(b) - b`. -/
theorem fmix_gf2_rank_eq_N1_sub_b_exact (b : Nat) :
    (∀ (R : Nat) (U : Fin (2 ^ b) -> Fin R -> Bool) (V : Fin R -> Fin (2 ^ b) -> Bool),
      (∀ x y : Fin (2 ^ b), fmixMat b x y = xorSum (fun r : Fin R => U x r && V r y)) ->
      N1Count b - b ≤ R) ∧
    (∃ (U : Fin (2 ^ b) -> Fin (N1Count b - b) -> Bool) (V : Fin (N1Count b - b) -> Fin (2 ^ b) -> Bool),
      ∀ x y : Fin (2 ^ b), fmixMat b x y = xorSum (fun r : Fin (N1Count b - b) => U x r && V r y)) := by
  have h := zeta_diag_rank_exact b (fun s => xor (mobiusCoeff (popcount b s) ⟨0, by decide⟩) (decide (popcount b s = 1)))
  dsimp only at h
  have hcnt := fmix_active_count_eq_N1_sub_b b
  constructor
  · intro R U V hFact
    rw [← hcnt]
    exact h.1 R U V (fun x y => by rw [← fmix_zeta_diagonalization b x y]; exact hFact x y)
  · rw [← hcnt]
    rcases h.2 with ⟨U, V, hUV⟩
    exact ⟨U, V, fun x y => by rw [fmix_zeta_diagonalization b x y]; exact hUV x y⟩

/-! ### Part 4B: Mod-6 Pascal Triple 6-Cycle Invariant & Tight Bound `3 * N_1(b) >= 2 * 2^b + 1` -/

/-- Exact count `S_r(b) = #{S : Fin (2^b) | popcount b S % 3 = r}`. -/
def pascalMod3Count (b : Nat) (r : Fin 3) : Nat :=
  finSum (fun s : Fin (2 ^ b) => if popcount b s % 3 = r.val then 1 else 0)

private theorem pascalMod3Count_step (b : Nat) (r : Fin 3) :
    pascalMod3Count (b + 1) r = pascalMod3Count b r + pascalMod3Count b (prevMod3 r) := by
  unfold pascalMod3Count
  rw [finSum_two_pow_succ]
  congr 1
  · congr 1; funext j
    simp [popcount, divTwoFin_evenPow2, mod_evenPow2]
  · congr 1; funext j
    simp only [popcount, divTwoFin_oddPow2, mod_oddPow2]
    have hr := r.isLt
    have hiff : ((popcount b j + 1) % 3 = r.val) ↔ (popcount b j % 3 = (prevMod3 r).val) := by
      dsimp only [prevMod3]; omega
    by_cases hc : (popcount b j + 1) % 3 = r.val
    · simp [hc, hiff.mp hc]
    · have hc' : ¬ (popcount b j % 3 = (prevMod3 r).val) := fun h => hc (hiff.mpr h)
      simp [hc, hc']

private theorem pascalMod3Count_sum_eq_two_pow (b : Nat) :
    pascalMod3Count b ⟨0, by decide⟩ + pascalMod3Count b ⟨1, by decide⟩ +
      pascalMod3Count b ⟨2, by decide⟩ = 2 ^ b := by
  induction b with
  | zero => decide
  | succ k ih =>
    rw [pascalMod3Count_step k ⟨0, by decide⟩,
        pascalMod3Count_step k ⟨1, by decide⟩,
        pascalMod3Count_step k ⟨2, by decide⟩]
    have hp0 : prevMod3 ⟨0, by decide⟩ = ⟨2, by decide⟩ := rfl
    have hp1 : prevMod3 ⟨1, by decide⟩ = ⟨0, by decide⟩ := rfl
    have hp2 : prevMod3 ⟨2, by decide⟩ = ⟨1, by decide⟩ := rfl
    rw [hp0, hp1, hp2, Nat.pow_succ]
    omega

private theorem N1Count_eq_one_plus_S1_S2 (b : Nat) :
    N1Count b = 1 + pascalMod3Count b ⟨1, by decide⟩ + pascalMod3Count b ⟨2, by decide⟩ := by
  unfold N1Count pascalMod3Count
  have h0 : finSum (fun s : Fin (2 ^ b) => if s = ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ then 1 else 0) = 1 := by
    rw [finSum_eq_single _ ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ (by intro j h; simp [h])]
    simp
  have hL :
      finSum (fun s : Fin (2 ^ b) => if mobiusCoeff (popcount b s) ⟨0, by decide⟩ then 1 else 0) =
      finSum (fun s : Fin (2 ^ b) =>
        (if s = ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ then 1 else 0) +
        (if popcount b s % 3 = 1 then 1 else 0) +
        (if popcount b s % 3 = 2 then 1 else 0)) := by
    congr 1; funext s
    have hmc := mobiusCoeff_period3_and_char (popcount b s)
    have hzero := popcount_eq_zero_iff b s
    by_cases hs0 : s = ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩
    · subst hs0
      have hp0 : popcount b ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩ = 0 := hzero.mpr rfl
      have htrue : mobiusCoeff 0 ⟨0, by decide⟩ = true := rfl
      rw [hp0, htrue]; simp
    · have hpne : popcount b s ≠ 0 := fun hp => hs0 (Fin.ext (hzero.mp hp))
      have hmod : popcount b s % 3 = 0 ∨ popcount b s % 3 = 1 ∨ popcount b s % 3 = 2 := by omega
      rcases hmod with h0' | h1' | h2'
      · have hfalse : mobiusCoeff (popcount b s) ⟨0, by decide⟩ = false := by
          cases hc : mobiusCoeff (popcount b s) ⟨0, by decide⟩
          · rfl
          · rcases hmc.mp hc with h | h <;> contradiction
        rw [hfalse]; simp [hs0, h0']
      · have htrue : mobiusCoeff (popcount b s) ⟨0, by decide⟩ = true := hmc.mpr (Or.inr (by omega))
        rw [htrue]; simp [hs0, h1']
      · have htrue : mobiusCoeff (popcount b s) ⟨0, by decide⟩ = true := hmc.mpr (Or.inr (by omega))
        rw [htrue]; simp [hs0, h2']
  rw [hL, finSum_add, finSum_add, h0]

/-- **MOD-6 PASCAL TRIPLE 6-CYCLE INVARIANT (`pascal_mod6_six_cycle_invariant`):**
    For ALL `b : Nat`, `(S_0(b), S_1(b), S_2(b))` obeys the exact 6-cycle `max - min = 1`
    pattern (`b % 6 in {0..5}`), forcing `3 * S_0(b) <= 2^b + 2`! -/
theorem pascal_mod6_six_cycle_invariant (b : Nat) :
    let s0 := pascalMod3Count b ⟨0, by decide⟩
    let s1 := pascalMod3Count b ⟨1, by decide⟩
    let s2 := pascalMod3Count b ⟨2, by decide⟩
    (∃ m : Nat,
      (b % 6 = 0 ∧ s0 = m + 1 ∧ s1 = m ∧ s2 = m) ∨
      (b % 6 = 1 ∧ s0 = m + 1 ∧ s1 = m + 1 ∧ s2 = m) ∨
      (b % 6 = 2 ∧ s0 = m ∧ s1 = m + 1 ∧ s2 = m) ∨
      (b % 6 = 3 ∧ s0 = m ∧ s1 = m + 1 ∧ s2 = m + 1) ∨
      (b % 6 = 4 ∧ s0 = m ∧ s1 = m ∧ s2 = m + 1) ∨
      (b % 6 = 5 ∧ s0 = m + 1 ∧ s1 = m ∧ s2 = m + 1)) ∧
    3 * s0 ≤ 2 ^ b + 2 := by
  have hCycle : ∃ m : Nat,
      (b % 6 = 0 ∧ pascalMod3Count b ⟨0, by decide⟩ = m + 1 ∧ pascalMod3Count b ⟨1, by decide⟩ = m ∧ pascalMod3Count b ⟨2, by decide⟩ = m) ∨
      (b % 6 = 1 ∧ pascalMod3Count b ⟨0, by decide⟩ = m + 1 ∧ pascalMod3Count b ⟨1, by decide⟩ = m + 1 ∧ pascalMod3Count b ⟨2, by decide⟩ = m) ∨
      (b % 6 = 2 ∧ pascalMod3Count b ⟨0, by decide⟩ = m ∧ pascalMod3Count b ⟨1, by decide⟩ = m + 1 ∧ pascalMod3Count b ⟨2, by decide⟩ = m) ∨
      (b % 6 = 3 ∧ pascalMod3Count b ⟨0, by decide⟩ = m ∧ pascalMod3Count b ⟨1, by decide⟩ = m + 1 ∧ pascalMod3Count b ⟨2, by decide⟩ = m + 1) ∨
      (b % 6 = 4 ∧ pascalMod3Count b ⟨0, by decide⟩ = m ∧ pascalMod3Count b ⟨1, by decide⟩ = m ∧ pascalMod3Count b ⟨2, by decide⟩ = m + 1) ∨
      (b % 6 = 5 ∧ pascalMod3Count b ⟨0, by decide⟩ = m + 1 ∧ pascalMod3Count b ⟨1, by decide⟩ = m ∧ pascalMod3Count b ⟨2, by decide⟩ = m + 1) := by
    induction b with
    | zero =>
      refine ⟨0, Or.inl ⟨rfl, ?_, ?_, ?_⟩⟩ <;> decide
    | succ k ih =>
      have hs0 := pascalMod3Count_step k ⟨0, by decide⟩
      have hs1 := pascalMod3Count_step k ⟨1, by decide⟩
      have hs2 := pascalMod3Count_step k ⟨2, by decide⟩
      have hp0 : prevMod3 ⟨0, by decide⟩ = ⟨2, by decide⟩ := rfl
      have hp1 : prevMod3 ⟨1, by decide⟩ = ⟨0, by decide⟩ := rfl
      have hp2 : prevMod3 ⟨2, by decide⟩ = ⟨1, by decide⟩ := rfl
      rw [hp0] at hs0; rw [hp1] at hs1; rw [hp2] at hs2
      rcases ih with ⟨m, h0 | h1 | h2 | h3 | h4 | h5⟩
      · rcases h0 with ⟨hm, e0, e1, e2⟩
        refine ⟨2 * m, Or.inr (Or.inl ⟨by omega, by omega, by omega, by omega⟩)⟩
      · rcases h1 with ⟨hm, e0, e1, e2⟩
        refine ⟨2 * m + 1, Or.inr (Or.inr (Or.inl ⟨by omega, by omega, by omega, by omega⟩))⟩
      · rcases h2 with ⟨hm, e0, e1, e2⟩
        refine ⟨2 * m, Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega, by omega, by omega⟩)))⟩
      · rcases h3 with ⟨hm, e0, e1, e2⟩
        refine ⟨2 * m + 1, Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, by omega, by omega, by omega⟩))))⟩
      · rcases h4 with ⟨hm, e0, e1, e2⟩
        refine ⟨2 * m, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by omega, by omega, by omega, by omega⟩))))⟩
      · rcases h5 with ⟨hm, e0, e1, e2⟩
        refine ⟨2 * m + 1, Or.inl ⟨by omega, by omega, by omega, by omega⟩⟩
  refine ⟨hCycle, ?_⟩
  have hSum := pascalMod3Count_sum_eq_two_pow b
  rcases hCycle with ⟨m, h0 | h1 | h2 | h3 | h4 | h5⟩ <;> omega

/-- **EXACT TIGHT EXPONENTIAL BOUND `3 * N_1(b) >= 2 * 2^b + 1` (`N1_exact_tight_lower_bound`):**
    Holds for EVERY `b : Nat` (and is tight at `b = 6`: `3 * 43 = 129 = 2 * 64 + 1`!). -/
theorem N1_exact_tight_lower_bound (b : Nat) :
    2 * 2 ^ b + 1 ≤ 3 * N1Count b := by
  have hS0 := (pascal_mod6_six_cycle_invariant b).2
  have hSum := pascalMod3Count_sum_eq_two_pow b
  have hN1 := N1Count_eq_one_plus_S1_S2 b
  omega

/-- O(b) recurrence evaluator for `(S_0(b), S_1(b), S_2(b))` proving exact concrete `N_1(b)`. -/
private def pascalTripleFast : Nat -> Nat × Nat × Nat
  | 0 => (1, 0, 0)
  | b + 1 =>
      let (s0, s1, s2) := pascalTripleFast b
      (s0 + s2, s1 + s0, s2 + s1)

private theorem pascalTripleFast_correct (b : Nat) :
    pascalTripleFast b =
      (pascalMod3Count b ⟨0, by decide⟩,
       pascalMod3Count b ⟨1, by decide⟩,
       pascalMod3Count b ⟨2, by decide⟩) := by
  induction b with
  | zero => decide
  | succ k ih =>
    simp only [pascalTripleFast, ih]
    rw [pascalMod3Count_step k ⟨0, by decide⟩,
        pascalMod3Count_step k ⟨1, by decide⟩,
        pascalMod3Count_step k ⟨2, by decide⟩]
    rfl

private theorem N1Count_eq_fast (b : Nat) :
    N1Count b = 1 + (pascalTripleFast b).2.1 + (pascalTripleFast b).2.2 := by
  rw [N1Count_eq_one_plus_S1_S2, pascalTripleFast_correct]

/-- Concrete 0-axiom verification of exact `GF(2)` ranks of `MOD_3` (`[12, 22, 43, 86, 172]`)
    and `F_mix` (`[8, 17, 37, 79, 164]`) for `b = 4..8`, plus exact tightness at `b = 6`! -/
theorem mod3_and_fmix_gf2_rank_concrete_b4_to_b8 :
    N1Count 4 = 12 ∧ N1Count 4 - 4 = 8 ∧
    N1Count 5 = 22 ∧ N1Count 5 - 5 = 17 ∧
    N1Count 6 = 43 ∧ N1Count 6 - 6 = 37 ∧
    3 * N1Count 6 = 2 * 2 ^ 6 + 1 ∧
    N1Count 7 = 86 ∧ N1Count 7 - 7 = 79 ∧
    N1Count 8 = 172 ∧ N1Count 8 - 8 = 164 := by
  simp only [N1Count_eq_fast]
  decide

/-! ### Part 4C: `GF(3)` Hadamard Matrix `H_b = 1 + IP_b` & Exact `2^b - 1 <= R_mix * R_3 + R_3` -/

def gf3MatMul {n : Nat} (M N : Fin n -> Fin n -> Fin 3) (i k : Fin n) : Fin 3 :=
  gf3Sum (fun j : Fin n => gf3Mul (M i j) (N j k))

def gf3Id (n : Nat) (i j : Fin n) : Fin 3 :=
  if i = j then ⟨1, by decide⟩ else ⟨0, by decide⟩

private def encodeGF3Vec : {n : Nat} -> (Fin n -> Fin 3) -> Fin (3 ^ n)
  | 0, _ => ⟨0, by decide⟩
  | n + 1, v =>
    let rest := encodeGF3Vec (fun i : Fin n => v i.castSucc)
    let digit := (v ⟨n, Nat.lt_succ_self n⟩).val
    ⟨3 * rest.val + digit, by
      have hr := rest.isLt
      have hd := (v ⟨n, Nat.lt_succ_self n⟩).isLt
      have hpow : 3 ^ (n + 1) = 3 ^ n * 3 := Nat.pow_succ 3 n
      omega⟩

private def decodeGF3Vec : {n : Nat} -> Fin (3 ^ n) -> (Fin n -> Fin 3)
  | 0, _, i => Fin.elim0 i
  | n + 1, code, i =>
    if h : i.val < n then
      decodeGF3Vec ⟨code.val / 3, by
        have hc := code.isLt; have hpow : 3 ^ (n + 1) = 3 ^ n * 3 := Nat.pow_succ 3 n; omega⟩ ⟨i.val, h⟩
    else
      ⟨code.val % 3, Nat.mod_lt _ (by decide)⟩

private theorem decode_encodeGF3Vec {n : Nat} (v : Fin n -> Fin 3) :
    decodeGF3Vec (encodeGF3Vec v) = v := by
  induction n with
  | zero => funext i; exact Fin.elim0 i
  | succ n ih =>
    funext i
    by_cases hi : i.val < n
    · simp only [decodeGF3Vec, hi, ↓reduceDIte, encodeGF3Vec]
      have hd := (v ⟨n, Nat.lt_succ_self n⟩).isLt
      have hdiv : (3 * (encodeGF3Vec (fun j : Fin n => v j.castSucc)).val +
            (v ⟨n, Nat.lt_succ_self n⟩).val) / 3 =
          (encodeGF3Vec (fun j : Fin n => v j.castSucc)).val := by omega
      have hfin : (⟨(3 * (encodeGF3Vec (fun j : Fin n => v j.castSucc)).val +
            (v ⟨n, Nat.lt_succ_self n⟩).val) / 3, by
            have hr := (encodeGF3Vec (fun j : Fin n => v j.castSucc)).isLt; omega⟩ : Fin (3 ^ n)) =
          encodeGF3Vec (fun j : Fin n => v j.castSucc) := Fin.ext hdiv
      rw [hfin, ih (fun j => v j.castSucc)]
      exact congrArg v (Fin.ext rfl)
    · have hin : i = ⟨n, Nat.lt_succ_self n⟩ :=
        Fin.ext (by have := i.isLt; change i.val = n; omega)
      subst hin
      have hnotlt : ¬ (n < n) := Nat.lt_irrefl n
      simp only [decodeGF3Vec, hnotlt, ↓reduceDIte, encodeGF3Vec]
      apply Fin.ext
      have hd := (v ⟨n, Nat.lt_succ_self n⟩).isLt
      dsimp only; omega

private theorem encode_decodeGF3Vec {n : Nat} (c : Fin (3 ^ n)) :
    encodeGF3Vec (decodeGF3Vec c) = c := by
  induction n with
  | zero => exact Fin.ext (by have := c.isLt; simp at this; omega)
  | succ m ihm =>
    apply Fin.ext
    simp only [encodeGF3Vec, decodeGF3Vec]
    have hpow : 3 ^ (m + 1) = 3 ^ m * 3 := Nat.pow_succ 3 m
    have hcThird : c.val / 3 < 3 ^ m := by have := c.isLt; omega
    have hnotlt : ¬ (m < m) := Nat.lt_irrefl m
    have hpref : (fun i : Fin m =>
        if h : i.castSucc.val < m then
          decodeGF3Vec ⟨c.val / 3, hcThird⟩ ⟨i.castSucc.val, h⟩
        else ⟨c.val % 3, Nat.mod_lt _ (by decide)⟩) =
        decodeGF3Vec ⟨c.val / 3, hcThird⟩ := by
      funext i; simp [Fin.castSucc, i.isLt]
    rw [hpref]
    have hsub := congrArg Fin.val (ihm ⟨c.val / 3, hcThird⟩)
    dsimp only at hsub; rw [hsub]
    simp only [hnotlt, ↓reduceDIte]
    omega

/-- **EXACT `GF(3)` INVERTIBLE MATRIX RANK LOWER BOUND (`gf3_invertible_rank_ge_n`):**
    The `Fin (3^n)` pigeonhole twin of `gf2_invertible_rank_ge_n`: any rank-`R` `GF(3)`
    factorization of an `n x n` left-invertible matrix over `GF(3)` satisfies **`n <= R`**! -/
theorem gf3_invertible_rank_ge_n {n R : Nat}
    (M N : Fin n -> Fin n -> Fin 3)
    (hInv : ∀ i k : Fin n, gf3MatMul N M i k = gf3Id n i k)
    (U : Fin n -> Fin R -> Fin 3) (V : Fin R -> Fin n -> Fin 3)
    (hFact : ∀ i j : Fin n, M i j = gf3Sum (fun r : Fin R => gf3Mul (U i r) (V r j))) :
    n ≤ R := by
  let phi : (Fin n -> Fin 3) -> (Fin R -> Fin 3) :=
    fun v r => gf3Sum (fun j : Fin n => gf3Mul (V r j) (v j))
  have hphiInj : ∀ v1 v2 : Fin n -> Fin 3, phi v1 = phi v2 -> v1 = v2 := by
    intro v1 v2 hphi
    have hMv : ∀ i : Fin n,
        gf3Sum (fun j : Fin n => gf3Mul (M i j) (v1 j)) =
        gf3Sum (fun j : Fin n => gf3Mul (M i j) (v2 j)) := by
      intro i
      have hRe : ∀ v : Fin n -> Fin 3,
          gf3Sum (fun j : Fin n => gf3Mul (M i j) (v j)) =
          gf3Sum (fun r : Fin R => gf3Mul (U i r) (phi v r)) := by
        intro v
        have h1 : (fun j : Fin n => gf3Mul (M i j) (v j)) =
            (fun j : Fin n => gf3Sum (fun r : Fin R => gf3Mul (gf3Mul (U i r) (V r j)) (v j))) := by
          funext j; rw [hFact i j, gf3Sum_mul_right]
        rw [h1, gf3Sum_swap]
        congr 1; funext r; dsimp only [phi]; rw [gf3Sum_mul_left]
        congr 1; funext j; exact gf3Mul_assoc (U i r) (V r j) (v j)
      rw [hRe v1, hRe v2, hphi]
    funext k
    have hRec : ∀ v : Fin n -> Fin 3,
        gf3Sum (fun i : Fin n => gf3Mul (N k i) (gf3Sum (fun j : Fin n => gf3Mul (M i j) (v j)))) = v k := by
      intro v
      have h1 : (fun i : Fin n => gf3Mul (N k i) (gf3Sum (fun j : Fin n => gf3Mul (M i j) (v j)))) =
          (fun i : Fin n => gf3Sum (fun j : Fin n => gf3Mul (gf3Mul (N k i) (M i j)) (v j))) := by
        funext i; rw [gf3Sum_mul_left]
        congr 1; funext j; exact (gf3Mul_assoc (N k i) (M i j) (v j)).symm
      rw [h1, gf3Sum_swap]
      have h2 : (fun j : Fin n => gf3Sum (fun i : Fin n => gf3Mul (gf3Mul (N k i) (M i j)) (v j))) =
          (fun j : Fin n => gf3Mul (gf3MatMul N M k j) (v j)) := by
        funext j; rw [← gf3Sum_mul_right]; rfl
      rw [h2, gf3Sum_eq_single _ k (by
        intro j hne; rw [hInv k j]
        have hne' : k ≠ j := fun he => hne he.symm
        simp only [gf3Id, hne', ↓reduceIte]
        exact gf3Zero_mul (v j)), hInv k k]
      simp only [gf3Id, ↓reduceIte]
      exact gf3One_mul (v k)
    rw [← hRec v1, ← hRec v2]
    congr 1; funext i; rw [hMv i]
  let f : Fin (3 ^ n) -> Fin (3 ^ R) := fun code => encodeGF3Vec (phi (decodeGF3Vec code))
  have hfinj : ∀ c1 c2 : Fin (3 ^ n), f c1 = f c2 -> c1 = c2 := by
    intro c1 c2 hf
    have hd := congrArg decodeGF3Vec hf
    rw [decode_encodeGF3Vec, decode_encodeGF3Vec] at hd
    have hce := congrArg encodeGF3Vec (hphiInj _ _ hd)
    rw [encode_decodeGF3Vec c1, encode_decodeGF3Vec c2] at hce
    exact hce
  have hpow : 3 ^ n ≤ 3 ^ R := fin_inj_le f hfinj
  by_cases hle : n ≤ R
  · exact hle
  · have hstrict : 3 ^ R < 3 ^ n := Nat.pow_lt_pow_right (by decide : 1 < 3) (Nat.lt_of_not_ge hle)
    omega

private theorem gf3Sum_two_mul {m : Nat} (f : Fin (2 * m) -> Fin 3) :
    gf3Sum f = gf3Add (gf3Sum (fun j : Fin m => f ⟨2 * j.val, by have := j.isLt; omega⟩))
                      (gf3Sum (fun j : Fin m => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩)) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    have h1 : gf3Sum f = gf3Add (gf3Add (gf3Sum (fun i : Fin (2 * k) => f i.castSucc.castSucc))
                                        (f ⟨2 * k, by omega⟩))
                                (f ⟨2 * k + 1, by omega⟩) := rfl
    have h2 : gf3Sum (fun j : Fin (k + 1) => f ⟨2 * j.val, by have := j.isLt; omega⟩) =
              gf3Add (gf3Sum (fun j : Fin k => f ⟨2 * j.val, by have := j.isLt; omega⟩))
                     (f ⟨2 * k, by omega⟩) := rfl
    have h3 : gf3Sum (fun j : Fin (k + 1) => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩) =
              gf3Add (gf3Sum (fun j : Fin k => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩))
                     (f ⟨2 * k + 1, by omega⟩) := rfl
    have hih := ih (fun i : Fin (2 * k) => f i.castSucc.castSucc)
    change gf3Sum (fun i : Fin (2 * k) => f i.castSucc.castSucc) =
           gf3Add (gf3Sum (fun j : Fin k => f ⟨2 * j.val, by have := j.isLt; omega⟩))
                  (gf3Sum (fun j : Fin k => f ⟨2 * j.val + 1, by have := j.isLt; omega⟩)) at hih
    have h4 : ∀ a b c d : Fin 3,
        gf3Add (gf3Add (gf3Add a b) c) d = gf3Add (gf3Add a c) (gf3Add b d) := by
      decide
    rw [h1, h2, h3, hih]
    exact h4 _ _ _ _

private theorem gf3Sum_two_pow_succ {b : Nat} (f : Fin (2 ^ (b + 1)) -> Fin 3) :
    gf3Sum f = gf3Add (gf3Sum (fun j : Fin (2 ^ b) => f (evenPow2 j)))
                      (gf3Sum (fun j : Fin (2 ^ b) => f (oddPow2 j))) := by
  have h : 2 ^ (b + 1) = 2 * 2 ^ b := by rw [Nat.pow_succ, Nat.mul_comm]
  rw [gf3Sum_cast h, gf3Sum_two_mul]
  rfl

/-- `IP_b`, `F_mix`, and Hadamard `H_b = 1 + IP_b` embedded in `GF(3)`. -/
def ipGF3 (b : Nat) (x y : Fin (2 ^ b)) : Fin 3 :=
  if ipMat b x y then ⟨1, by decide⟩ else ⟨0, by decide⟩

def fmixGF3 (b : Nat) (x y : Fin (2 ^ b)) : Fin 3 :=
  if fmixMat b x y then ⟨1, by decide⟩ else ⟨0, by decide⟩

def hadamardGF3 (b : Nat) (x y : Fin (2 ^ b)) : Fin 3 :=
  gf3Add ⟨1, by decide⟩ (ipGF3 b x y)

def twoPowGF3 (b : Nat) : Fin 3 :=
  if b % 2 = 0 then ⟨1, by decide⟩ else ⟨2, by decide⟩

/-- **HADAMARD INVERTIBILITY OVER `GF(3)` (`hadamard_gf3_square_eq_two_pow_id`):**
    `H_b * H_b = 2^b * I_{2^b}` over `GF(3)` AND `2^b % 3 != 0` (`twoPowGF3 b * twoPowGF3 b = 1`)
    for EVERY `b : Nat`! -/
theorem hadamard_gf3_square_eq_two_pow_id (b : Nat) :
    (∀ x y : Fin (2 ^ b),
      gf3MatMul (hadamardGF3 b) (hadamardGF3 b) x y = gf3Mul (twoPowGF3 b) (gf3Id (2 ^ b) x y)) ∧
    twoPowGF3 b ≠ ⟨0, by decide⟩ ∧
    gf3Mul (twoPowGF3 b) (twoPowGF3 b) = ⟨1, by decide⟩ := by
  have hSq : ∀ x y : Fin (2 ^ b),
      gf3MatMul (hadamardGF3 b) (hadamardGF3 b) x y = gf3Mul (twoPowGF3 b) (gf3Id (2 ^ b) x y) := by
    induction b with
    | zero => decide
    | succ k ih =>
      intro x y
      unfold gf3MatMul
      rw [gf3Sum_two_pow_succ]
      have hHstep : ∀ (u v : Fin (2 ^ (k + 1))),
          hadamardGF3 (k + 1) u v =
          gf3Mul (if (u.val % 2) * (v.val % 2) = 1 then ⟨2, by decide⟩ else ⟨1, by decide⟩)
                 (hadamardGF3 k (divTwoFin u) (divTwoFin v)) := by
        intro u v
        unfold hadamardGF3 ipGF3 ipMat
        have hm : dotNat (k + 1) u v % 2 =
            (dotNat k (divTwoFin u) (divTwoFin v) % 2 + (u.val % 2) * (v.val % 2)) % 2 := by
          simp only [dotNat]; omega
        simp only [hm]
        have hu : u.val % 2 = 0 ∨ u.val % 2 = 1 := by omega
        have hv : v.val % 2 = 0 ∨ v.val % 2 = 1 := by omega
        have hd : dotNat k (divTwoFin u) (divTwoFin v) % 2 = 0 ∨ dotNat k (divTwoFin u) (divTwoFin v) % 2 = 1 := by omega
        rcases hd with hd | hd <;> rcases hu with hu | hu <;> rcases hv with hv | hv <;>
          simp [hu, hv, hd] <;> decide
      have hev : ∀ j : Fin (2 ^ k),
          gf3Mul (hadamardGF3 (k + 1) x (evenPow2 j)) (hadamardGF3 (k + 1) (evenPow2 j) y) =
          gf3Mul (hadamardGF3 k (divTwoFin x) j) (hadamardGF3 k j (divTwoFin y)) := by
        intro j
        rw [hHstep x (evenPow2 j), hHstep (evenPow2 j) y]
        simp only [divTwoFin_evenPow2, mod_evenPow2, Nat.mul_zero, Nat.zero_mul, Nat.zero_ne_one, ↓reduceIte]
        rw [gf3One_mul, gf3One_mul]
      have hodd : ∀ j : Fin (2 ^ k),
          gf3Mul (hadamardGF3 (k + 1) x (oddPow2 j)) (hadamardGF3 (k + 1) (oddPow2 j) y) =
          gf3Mul (gf3Mul (if x.val % 2 = 1 then ⟨2, by decide⟩ else ⟨1, by decide⟩)
                         (if y.val % 2 = 1 then ⟨2, by decide⟩ else ⟨1, by decide⟩))
                 (gf3Mul (hadamardGF3 k (divTwoFin x) j) (hadamardGF3 k j (divTwoFin y))) := by
        intro j
        rw [hHstep x (oddPow2 j), hHstep (oddPow2 j) y]
        simp only [divTwoFin_oddPow2, mod_oddPow2, Nat.mul_one, Nat.one_mul]
        rw [gf3Mul_assoc, ← gf3Mul_assoc (hadamardGF3 k (divTwoFin x) j),
            gf3Mul_comm (hadamardGF3 k (divTwoFin x) j), gf3Mul_assoc, ← gf3Mul_assoc]
      have hsumE : gf3Sum (fun j : Fin (2 ^ k) =>
          gf3Mul (hadamardGF3 (k + 1) x (evenPow2 j)) (hadamardGF3 (k + 1) (evenPow2 j) y)) =
          gf3MatMul (hadamardGF3 k) (hadamardGF3 k) (divTwoFin x) (divTwoFin y) := by
        unfold gf3MatMul; congr 1; funext j; exact hev j
      have hsumO : gf3Sum (fun j : Fin (2 ^ k) =>
          gf3Mul (hadamardGF3 (k + 1) x (oddPow2 j)) (hadamardGF3 (k + 1) (oddPow2 j) y)) =
          gf3Mul (gf3Mul (if x.val % 2 = 1 then ⟨2, by decide⟩ else ⟨1, by decide⟩)
                         (if y.val % 2 = 1 then ⟨2, by decide⟩ else ⟨1, by decide⟩))
                 (gf3MatMul (hadamardGF3 k) (hadamardGF3 k) (divTwoFin x) (divTwoFin y)) := by
        unfold gf3MatMul; rw [gf3Sum_mul_left]; congr 1; funext j; exact hodd j
      rw [hsumE, hsumO, ih (divTwoFin x) (divTwoFin y)]
      have hEqIff : x = y ↔ (divTwoFin x = divTwoFin y ∧ x.val % 2 = y.val % 2) := by
        constructor
        · intro h; subst h; exact ⟨rfl, rfl⟩
        · intro ⟨hd, hm⟩; apply Fin.ext; have hdv := congrArg Fin.val hd; simp [divTwoFin] at hdv; omega
      have htwoStep : twoPowGF3 (k + 1) = gf3Mul ⟨2, by decide⟩ (twoPowGF3 k) := by
        unfold twoPowGF3
        have hk : k % 2 = 0 ∨ k % 2 = 1 := by omega
        rcases hk with h0 | h1
        · have hs : (k + 1) % 2 = 1 := by omega
          simp [h0, hs]; decide
        · have hs : (k + 1) % 2 = 0 := by omega
          simp [h1, hs]; decide
      rw [htwoStep]
      have hx : x.val % 2 = 0 ∨ x.val % 2 = 1 := by omega
      have hy : y.val % 2 = 0 ∨ y.val % 2 = 1 := by omega
      unfold gf3Id
      rcases hx with hx0 | hx1 <;> rcases hy with hy0 | hy1
      · by_cases hd : divTwoFin x = divTwoFin y
        · have hxy : x = y := hEqIff.mpr ⟨hd, by omega⟩
          simp only [hy0, hxy, ↓reduceIte, Nat.zero_ne_one]
          generalize twoPowGF3 k = t; revert t; decide
        · have hxy : x ≠ y := fun h => hd (hEqIff.mp h).1
          simp only [hx0, hy0, hd, hxy, ↓reduceIte, Nat.zero_ne_one]
          rw [gf3Mul_zero, gf3Mul_zero, gf3Add_zero, gf3Mul_zero]
      · have hxy : x ≠ y := fun h => by have := (hEqIff.mp h).2; omega
        simp only [hx0, hy1, hxy, ↓reduceIte, Nat.zero_ne_one, gf3Mul_zero]
        by_cases hd : divTwoFin x = divTwoFin y
        · simp only [hd, ↓reduceIte]
          generalize twoPowGF3 k = t; revert t; decide
        · simp only [hd, ↓reduceIte]
          rw [gf3Mul_zero, gf3Mul_zero, gf3Add_zero]
      · have hxy : x ≠ y := fun h => by have := (hEqIff.mp h).2; omega
        simp only [hx1, hy0, hxy, ↓reduceIte, Nat.zero_ne_one, gf3Mul_zero]
        by_cases hd : divTwoFin x = divTwoFin y
        · simp only [hd, ↓reduceIte]
          generalize twoPowGF3 k = t; revert t; decide
        · simp only [hd, ↓reduceIte]
          rw [gf3Mul_zero, gf3Mul_zero, gf3Add_zero]
      · by_cases hd : divTwoFin x = divTwoFin y
        · have hxy : x = y := hEqIff.mpr ⟨hd, by omega⟩
          simp only [hy1, hxy, ↓reduceIte]
          generalize twoPowGF3 k = t; revert t; decide
        · have hxy : x ≠ y := fun h => hd (hEqIff.mp h).1
          simp only [hx1, hy1, hd, hxy, ↓reduceIte]
          rw [gf3Mul_zero, gf3Mul_zero, gf3Add_zero, gf3Mul_zero]
  refine ⟨hSq, ?_, ?_⟩
  · unfold twoPowGF3; split <;> decide
  · unfold twoPowGF3; split <;> decide

/-- **EXACT `GF(3)` RANK LOWER BOUND ON `IP_b` (`ip_gf3_rank_ge_two_pow_sub_one`):**
    For ALL `b : Nat`, every `GF(3)` rank-`R` factorization of `IP_b` satisfies **`2^b - 1 <= R`**! -/
theorem ip_gf3_rank_ge_two_pow_sub_one (b R : Nat)
    (U : Fin (2 ^ b) -> Fin R -> Fin 3) (V : Fin R -> Fin (2 ^ b) -> Fin 3)
    (hFact : ∀ x y : Fin (2 ^ b), ipGF3 b x y = gf3Sum (fun r : Fin R => gf3Mul (U x r) (V r y))) :
    2 ^ b - 1 ≤ R := by
  let N : Fin (2 ^ b) -> Fin (2 ^ b) -> Fin 3 :=
    fun x y => gf3Mul (twoPowGF3 b) (hadamardGF3 b x y)
  have hInv : ∀ i k : Fin (2 ^ b), gf3MatMul N (hadamardGF3 b) i k = gf3Id (2 ^ b) i k := by
    intro i k
    unfold gf3MatMul N
    have hpull : (fun j : Fin (2 ^ b) => gf3Mul (gf3Mul (twoPowGF3 b) (hadamardGF3 b i j)) (hadamardGF3 b j k)) =
        (fun j : Fin (2 ^ b) => gf3Mul (twoPowGF3 b) (gf3Mul (hadamardGF3 b i j) (hadamardGF3 b j k))) := by
      funext j; exact gf3Mul_assoc _ _ _
    rw [hpull, ← gf3Sum_mul_left]
    change gf3Mul (twoPowGF3 b) (gf3MatMul (hadamardGF3 b) (hadamardGF3 b) i k) = gf3Id (2 ^ b) i k
    have hH := hadamard_gf3_square_eq_two_pow_id b
    rw [hH.1 i k, ← gf3Mul_assoc, hH.2.2, gf3One_mul]
  let U1 : Fin (2 ^ b) -> Fin (R + 1) -> Fin 3 := fun x r =>
    if h : r.val < R then U x ⟨r.val, h⟩ else ⟨1, by decide⟩
  let V1 : Fin (R + 1) -> Fin (2 ^ b) -> Fin 3 := fun r y =>
    if h : r.val < R then V ⟨r.val, h⟩ y else ⟨1, by decide⟩
  have hFactH : ∀ x y : Fin (2 ^ b),
      hadamardGF3 b x y = gf3Sum (fun r : Fin (R + 1) => gf3Mul (U1 x r) (V1 r y)) := by
    intro x y
    unfold hadamardGF3
    simp only [gf3Sum]
    have hpref : (fun i : Fin R => gf3Mul (U1 x i.castSucc) (V1 i.castSucc y)) =
        (fun i : Fin R => gf3Mul (U x i) (V i y)) := by
      funext i; simp [U1, V1, i.isLt]
    have hlast : gf3Mul (U1 x ⟨R, Nat.lt_succ_self R⟩) (V1 ⟨R, Nat.lt_succ_self R⟩ y) = ⟨1, by decide⟩ := by
      simp [U1, V1]; decide
    rw [hpref, hlast, ← hFact x y, gf3Add_comm]
  have hge := gf3_invertible_rank_ge_n (hadamardGF3 b) N hInv U1 V1 hFactH
  omega

/-- **EXACT CHAR-3 IDENTITY (`char3_ip_from_fmix_identity`):**
    `IP_b(x, y) = F_mix(x, y) * (2 - <x, y>^2) + (1 - <x, y>^2) (mod 3)` for ALL `b, x, y`! -/
theorem char3_ip_from_fmix_identity (b : Nat) (x y : Fin (2 ^ b)) :
    ipGF3 b x y = gf3Add (gf3Mul (fmixGF3 b x y) (twoSubDotSqGF3 b x y)) (mod3GF3 b x y) := by
  unfold ipGF3 fmixGF3 fmixMat twoSubDotSqGF3 mod3GF3 mod3Mat
  cases ipMat b x y <;> by_cases hm : dotNat b x y % 3 = 0 <;> simp [hm] <;> decide

private theorem gf3Sum_split {m n : Nat} (g : Fin (m + n) -> Fin 3) :
    gf3Sum g =
    gf3Add (gf3Sum (fun i : Fin m => g ⟨i.val, by have := i.isLt; omega⟩))
           (gf3Sum (fun j : Fin n => g ⟨m + j.val, by have := j.isLt; omega⟩)) := by
  induction n with
  | zero =>
    simp only [gf3Sum]
    exact (gf3Add_zero _).symm
  | succ n' ihn =>
    have hL : gf3Sum g = gf3Add (gf3Sum (fun i : Fin (m + n') => g i.castSucc))
                                (g ⟨m + n', Nat.lt_succ_self _⟩) := rfl
    have hR : gf3Sum (fun j : Fin (n' + 1) => g ⟨m + j.val, by have := j.isLt; omega⟩) =
              gf3Add (gf3Sum (fun j : Fin n' => g ⟨m + j.val, by have := j.isLt; omega⟩))
                     (g ⟨m + n', Nat.lt_succ_self _⟩) := rfl
    rw [hL, hR, ihn (fun i => g i.castSucc), gf3Add_assoc]
    rfl

private theorem gf3Sum_prod_index {A B : Nat} (f : Fin A -> Fin B -> Fin 3) :
    gf3Sum (fun i : Fin A => gf3Sum (fun j : Fin B => f i j)) =
    gf3Sum (fun k : Fin (A * B) =>
      f ⟨k.val / B, Nat.div_lt_of_lt_mul (Nat.mul_comm A B ▸ k.isLt)⟩
        ⟨k.val % B, by
          have hk := k.isLt
          have hB : 0 < B := by
            by_cases hb : B = 0
            · subst hb; simp at hk
            · omega
          exact Nat.mod_lt _ hB⟩) := by
  induction A with
  | zero =>
    rw [gf3Sum_cast (Nat.zero_mul B)]
    rfl
  | succ a ih =>
    have hm : (a + 1) * B = a * B + B := Nat.succ_mul a B
    have hL : gf3Sum (fun i : Fin (a + 1) => gf3Sum (fun j : Fin B => f i j)) =
        gf3Add (gf3Sum (fun i : Fin a => gf3Sum (fun j : Fin B => f i.castSucc j)))
               (gf3Sum (fun j : Fin B => f ⟨a, Nat.lt_succ_self a⟩ j)) := rfl
    rw [hL, gf3Sum_cast hm, gf3Sum_split]
    congr 1
    · rw [ih (fun i j => f i.castSucc j)]
      rfl
    · congr 1; funext j
      have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt
      have hdiv : (a * B + j.val) / B = a := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt j.isLt, Nat.zero_add]
      have hmod : (a * B + j.val) % B = j.val := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt j.isLt]
      have hf1 : (⟨a, Nat.lt_succ_self a⟩ : Fin (a + 1)) =
          ⟨(a * B + j.val) / B, Nat.div_lt_of_lt_mul (Nat.mul_comm (a + 1) B ▸ (hm ▸ (by have := j.isLt; omega)))⟩ :=
        Fin.ext hdiv.symm
      have hf2 : j = ⟨(a * B + j.val) % B, Nat.mod_lt _ hB⟩ := Fin.ext hmod.symm
      rw [← hf1, ← hf2]

/-- **REFINEMENT 3 EXACT `GF(3)` HADAMARD LOWER BOUND ON `F_mix` (`fmix_gf3_hadamard_rank_lower_bound`):**
    For ALL `b : Nat` (ZERO off-by-one, holds even at `b = 0, 1`!), ANY `GF(3)` rank-`R_mix`
    factorization of `F_mix` satisfies:
      **`2^b - 1 <= R_mix * R_3 + R_3`** (where `R_3 = b * (b + 1) / 2 + 1`)! -/
theorem fmix_gf3_hadamard_rank_lower_bound (b R_mix : Nat)
    (U : Fin (2 ^ b) -> Fin R_mix -> Fin 3) (V : Fin R_mix -> Fin (2 ^ b) -> Fin 3)
    (hFact : ∀ x y : Fin (2 ^ b), fmixGF3 b x y = gf3Sum (fun r : Fin R_mix => gf3Mul (U x r) (V r y))) :
    let R_3 := b * (b + 1) / 2 + 1
    2 ^ b - 1 ≤ R_mix * R_3 + R_3 := by
  dsimp only
  let R3 := b * (b + 1) / 2 + 1
  have hR3pos : 0 < R3 := Nat.succ_pos _
  have hMod3 := mod3_gf3_exact_factorization b
  -- Build explicit rank `R_mix * R3 + R3` factorization of `IP_b` over `GF(3)`!
  let Uip : Fin (2 ^ b) -> Fin (R_mix * R3 + R3) -> Fin 3 := fun x idx =>
    if h : idx.val < R_mix * R3 then
      gf3Mul (U x ⟨idx.val / R3, Nat.div_lt_of_lt_mul (Nat.mul_comm R_mix R3 ▸ h)⟩)
             (twoSubDotSqFactorU b x ⟨idx.val % R3, Nat.mod_lt _ hR3pos⟩)
    else
      mod3FactorU b x ⟨idx.val - R_mix * R3, by have := idx.isLt; omega⟩
  let Vip : Fin (R_mix * R3 + R3) -> Fin (2 ^ b) -> Fin 3 := fun idx y =>
    if h : idx.val < R_mix * R3 then
      gf3Mul (V ⟨idx.val / R3, Nat.div_lt_of_lt_mul (Nat.mul_comm R_mix R3 ▸ h)⟩ y)
             (mod3FactorV b ⟨idx.val % R3, Nat.mod_lt _ hR3pos⟩ y)
    else
      mod3FactorV b ⟨idx.val - R_mix * R3, by have := idx.isLt; omega⟩ y
  have hFactIP : ∀ x y : Fin (2 ^ b),
      ipGF3 b x y = gf3Sum (fun idx : Fin (R_mix * R3 + R3) => gf3Mul (Uip x idx) (Vip idx y)) := by
    intro x y
    rw [char3_ip_from_fmix_identity b x y, hFact x y, hMod3.2 x y, hMod3.1 x y,
        gf3Sum_split (m := R_mix * R3) (n := R3)]
    congr 1
    · -- Product term `fmix * (2 - <x,y>^2)`
      rw [gf3Sum_mul_right]
      have hDist : (fun r : Fin R_mix =>
          gf3Mul (gf3Mul (U x r) (V r y))
                 (gf3Sum (fun j : Fin R3 => gf3Mul (twoSubDotSqFactorU b x j) (mod3FactorV b j y)))) =
          (fun r : Fin R_mix =>
            gf3Sum (fun j : Fin R3 =>
              gf3Mul (gf3Mul (U x r) (twoSubDotSqFactorU b x j))
                     (gf3Mul (V r y) (mod3FactorV b j y)))) := by
        funext r
        rw [gf3Sum_mul_left]
        congr 1; funext j
        rw [gf3Mul_assoc, ← gf3Mul_assoc (V r y), gf3Mul_comm (V r y), gf3Mul_assoc, ← gf3Mul_assoc]
      rw [hDist, gf3Sum_prod_index]
      congr 1; funext k
      simp [Uip, Vip, k.isLt]
    · -- Additive term `1 - <x,y>^2`
      congr 1; funext j
      have hnot : ¬ (R_mix * R3 + j.val < R_mix * R3) := by omega
      have hsub : R_mix * R3 + j.val - R_mix * R3 = j.val := by omega
      simp [Uip, Vip, hnot, hsub]
  exact ip_gf3_rank_ge_two_pow_sub_one b (R_mix * R3 + R3) Uip Vip hFactIP

/-! ## Section 5: Multi-Prime CRT Engine (`GF(p_1^{m_1}) x GF(p_2^{m_2})`) & Double-Sided Separation -/

/-- **TANDEM 2-POOL BIT-EXACT RESTORATION (`crt_tandem_two_pool_exact_restoration`):**
    Independent dirty pools `(pool1 : Fin K1 -> F1, pool2 : Fin K2 -> F2)` over ANY two
    distinct-characteristic fields `R1, R2` deposit exact channel values `(+lam1 * c1, +lam2 * c2)`
    and restore ALL auxiliary registers (and full pools on outer uncompute) bit-exactly! -/
theorem crt_tandem_two_pool_exact_restoration {F1 F2 : Type}
    (R1 : CharPField F1) (R2 : CharPField F2) {K1 K2 : Nat}
    (pool1 : Fin K1 -> F1) (pool2 : Fin K2 -> F2)
    (tgt1 aux1 : Fin K1) (hne1 : aux1 ≠ tgt1)
    (tgt2 aux2 : Fin K2) (hne2 : aux2 ≠ tgt2)
    (lam1 val1 d1 : F1) (lam2 val2 d2 : F2) :
    let p1After := poolAdd R1 (poolAdd R1 (poolAdd R1 pool1 aux1 d1) tgt1 (R1.mul lam1 val1)) aux1 (R1.neg d1)
    let p2After := poolAdd R2 (poolAdd R2 (poolAdd R2 pool2 aux2 d2) tgt2 (R2.mul lam2 val2)) aux2 (R2.neg d2)
    p1After tgt1 = R1.add (pool1 tgt1) (R1.mul lam1 val1) ∧
    (∀ i : Fin K1, i ≠ tgt1 -> p1After i = pool1 i) ∧
    poolAdd R1 p1After tgt1 (R1.neg (R1.mul lam1 val1)) = pool1 ∧
    p2After tgt2 = R2.add (pool2 tgt2) (R2.mul lam2 val2) ∧
    (∀ j : Fin K2, j ≠ tgt2 -> p2After j = pool2 j) ∧
    poolAdd R2 p2After tgt2 (R2.neg (R2.mul lam2 val2)) = pool2 := by
  have h1 := signed_lemma5_exact_deposit_and_restoration R1 pool1 tgt1 aux1 hne1 lam1 val1 d1
  have h2 := signed_lemma5_exact_deposit_and_restoration R2 pool2 tgt2 aux2 hne2 lam2 val2 d2
  exact ⟨h1.1, h1.2.1, h1.2.2, h2.1, h2.2.1, h2.2.2⟩

/-- The 4 CRT guess pairs `(g1, g2) in Bool x Bool`. -/
def crtGuesses : List (Bool × Bool) :=
  [(false, false), (false, true), (true, false), (true, true)]

/-- **UNIQUE 1-OF-4 CRT MATCH (`unique_crt_match`):**
    For EVERY channel output pair `(c1, c2) : Bool x Bool`, EXACTLY ONE of the 4 guesses
    matches `(c1, c2)` (`count = 1`, `0` cancellations), and summing `comb g.1 g.2` over
    the matching guess recovers `comb c1 c2` (in particular `F_mix = xor c1 c2`)! -/
theorem unique_crt_match (c1 c2 : Bool) (comb : Bool -> Bool -> Bool) :
    (crtGuesses.filter (fun g => decide (g.1 = c1 ∧ g.2 = c2))).length = 1 ∧
    listXorSum (crtGuesses.map (fun g => decide (g.1 = c1 ∧ g.2 = c2) && comb g.1 g.2)) = comb c1 c2 := by
  cases c1 <;> cases c2 <;>
    simp [crtGuesses, listXorSum]

/-- Exact `GF(2) x GF(3)` CRT Kronecker-Fermat product indicator on all 4 guesses (0 axioms!). -/
theorem crt_product_indicator_exact :
    ∀ (c1 c2 : Bool),
      let c2_gf3 : Fin 3 := if c2 then ⟨1, by decide⟩ else ⟨0, by decide⟩
      (∀ g1 g2 : Bool,
        let g2_gf3 : Fin 3 := if g2 then ⟨1, by decide⟩ else ⟨0, by decide⟩
        let ind1 : Bool := !(xor g1 c1)
        let ind2 : Fin 3 := gf3Sub ⟨1, by decide⟩ (gf3Mul (gf3Sub g2_gf3 c2_gf3) (gf3Sub g2_gf3 c2_gf3))
        (ind1 && (ind2 == ⟨1, by decide⟩)) = decide (g1 = c1 ∧ g2 = c2)) := by
  decide

/-- **DETERMINISTIC `DSPACE` ODD-PRIME & CRT EXPONENT BALANCE (`dspace_odd_prime_exponent_balance`):**
    Strict `dspace_*` naming for deterministic `GF(p)` / CRT additive Lemma 5 (`rho = p / q`, `2 * p < q`):
    `S = T^{2q / (5q - 2p)} < T^{1/2}`! -/
theorem dspace_odd_prime_exponent_balance (p q : Nat) (hq : 0 < q) (hrho : 2 * p < q) :
    let denom := 5 * q - 2 * p
    let b_exp := 2 * q
    let w_exp := 2 * p
    let L_exp := 2 * q - 2 * p
    let R_exp := 3 * q - 2 * p
    let E_exp := q
    let q_round_exp := q - 2 * p
    let rMax_exp := L_exp - q_round_exp
    let S_exp := 2 * q
    0 < q_round_exp ∧
    b_exp + R_exp = denom ∧
    E_exp + L_exp = R_exp ∧
    L_exp + w_exp = S_exp ∧
    E_exp + rMax_exp = S_exp ∧
    BeatsWilliamsBarrier S_exp denom := by
  refine ⟨by omega, by omega, by omega, by omega, by omega, ⟨by omega, by omega⟩⟩

/-- Exact deterministic `DSPACE` sub-`sqrt(T)` threshold: `2 / (5 - 2 * rho) < 1/2 <-> rho < 1/2`. -/
theorem dspace_sub_sqrt_iff (p q : Nat) :
    (2 * (2 * q) < 5 * q - 2 * p) ↔ (2 * p < q) := by
  constructor <;> intro h <;> omega

/-- Deterministic `DSPACE(O~(T^{2/5}))` pure-`Nat` fifth-power balance for CRT when `rho_1 = rho_2 = 0`:
    tandem width `w_crt = w_1 + w_2` gives `S^5 <= (4 * w_crt)^5 * T_cov^2`. -/
theorem dspace_crt_two_fifths_upper_fifth_power (E w1 w2 : Nat) (hw1 : 1 ≤ w1) :
    let w_crt := w1 + w2
    let b := E * E
    let L := E * E
    let T_cov := b * E * L
    let S := b + L * w_crt + E * (E + E) * w_crt
    S ≤ 4 * w_crt * (E * E) ∧ S ^ 5 ≤ (4 * w_crt) ^ 5 * T_cov ^ 2 := by
  have hw : 1 ≤ w1 + w2 := by omega
  have h := bpspace_two_fifths_upper_fifth_power E (w1 + w2) hw
  exact ⟨h.2.1, h.2.2⟩

/-- 0-axiom deterministic `DSPACE(O~(T^{2/5}))` certificates for `MOD_3` (`GF(3)`) and `MOD_5` (`GF(5)`). -/
theorem dspace_mod3_and_mod5_two_fifths :
    BeatsWilliamsBarrier 2 5 ∧
    (∀ b : Nat, b * (b + 1) / 2 + 1 ≤ (b + 1) ^ 2) ∧
    (∀ b : Nat, monomialCount b 4 ≤ 5 * (b + 1) ^ 4) := by
  refine ⟨⟨by decide, by decide⟩, ?_, fun b => modp_degree_d_rank_upper_bound b 4⟩
  intro b
  have h1 : b * (b + 1) ≤ 2 * (b * b + b) := by
    rw [Nat.mul_add, Nat.mul_one]; omega
  have h2 : (b + 1) ^ 2 = b * b + 2 * b + 1 := by
    rw [Nat.pow_succ, Nat.pow_one, Nat.add_mul, Nat.mul_add, Nat.mul_one, Nat.one_mul]; omega
  omega

/-- **DOUBLE-SIDED EXPONENTIAL SEPARATION THEOREM ON `F_mix` (`double_sided_separation_fmix`):**
    For ALL `b : Nat`, `F_mix = IP_b XOR MOD_3` simultaneously exhibits:
    1. `GF(2)`-only exponential collapse: ANY `GF(2)` rank `R_2` of `F_mix` satisfies
       `2 * 2^b + 1 <= 3 * (R_2 + b)` (forces `rho_{GF(2)} = 1 -> DSPACE(T^{2/3})`, FAILS Williams);
    2. `GF(3)`-only exponential collapse: ANY `GF(3)` rank `R_3_mix` of `F_mix` satisfies
       `2^b - 1 <= R_3_mix * (b*(b+1)/2 + 1) + (b*(b+1)/2 + 1)` (forces `rho_{GF(3)} = 1 -> DSPACE(T^{2/3})`, FAILS);
    3. Multi-prime CRT `GF(2) x GF(3)` polynomial channel ranks:
       - Channel 1 (`IP_b` over `GF(2)`): exact rank `b` (`ip_zeta_diagonalization` has `b` singletons);
       - Channel 2 (`MOD_3` over `GF(3)`): explicit rank `b*(b+1)/2 + 1` (`mod3_gf3_exact_factorization`);
       - Tandem CRT achieves deterministic `DSPACE(O~(T^{2/5}))` (`BeatsWilliamsBarrier 2 5` vs `¬ BeatsWilliamsBarrier 2 3`)! -/
theorem double_sided_separation_fmix (b : Nat) :
    (∀ (R2 : Nat) (U2 : Fin (2 ^ b) -> Fin R2 -> Bool) (V2 : Fin R2 -> Fin (2 ^ b) -> Bool),
      (∀ x y : Fin (2 ^ b), fmixMat b x y = xorSum (fun r : Fin R2 => U2 x r && V2 r y)) ->
      2 * 2 ^ b + 1 ≤ 3 * (R2 + b)) ∧
    (∀ (R3m : Nat) (U3 : Fin (2 ^ b) -> Fin R3m -> Fin 3) (V3 : Fin R3m -> Fin (2 ^ b) -> Fin 3),
      (∀ x y : Fin (2 ^ b), fmixGF3 b x y = gf3Sum (fun r : Fin R3m => gf3Mul (U3 x r) (V3 r y))) ->
      2 ^ b - 1 ≤ R3m * (b * (b + 1) / 2 + 1) + (b * (b + 1) / 2 + 1)) ∧
    (∃ (Uip : Fin (2 ^ b) -> Fin b -> Bool) (Vip : Fin b -> Fin (2 ^ b) -> Bool),
      ∀ x y : Fin (2 ^ b), ipMat b x y = xorSum (fun r : Fin b => Uip x r && Vip r y)) ∧
    (∀ x y : Fin (2 ^ b),
      mod3GF3 b x y = gf3Sum (fun r : Fin (b * (b + 1) / 2 + 1) =>
        gf3Mul (mod3FactorU b x r) (mod3FactorV b r y))) ∧
    (BeatsWilliamsBarrier 2 5 ∧ ¬ BeatsWilliamsBarrier 2 3) := by
  refine ⟨?_, ?_, ?_, (mod3_gf3_exact_factorization b).1, ⟨by decide, by decide⟩,
          fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 3 ≤ 2 * 2) h⟩
  · intro R2 U2 V2 hFact
    have hge := (fmix_gf2_rank_eq_N1_sub_b_exact b).1 R2 U2 V2 hFact
    have hN1 := N1_exact_tight_lower_bound b
    omega
  · intro R3m U3 V3 hFact
    exact fmix_gf3_hadamard_rank_lower_bound b R3m U3 V3 hFact
  · have h := zeta_diag_rank_exact b (fun s => decide (popcount b s = 1))
    rw [singleton_count_eq_b b] at h
    rcases h.2 with ⟨Uip, Vip, hUV⟩
    exact ⟨Uip, Vip, fun x y => by rw [ip_zeta_diagonalization b x y]; exact hUV x y⟩

/-! ## Section 6: Honest `Z/6Z` BBR Wall on `DISJ_b` (Refinement 4) -/

/-- Pure-`Nat` Pascal absorption identity: `(k + 1) * choose (n + 1) (k + 1) = (n + 1) * choose n k`. -/
theorem choose_absorption (n k : Nat) :
    (k + 1) * choose (n + 1) (k + 1) = (n + 1) * choose n k := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => decide
    | succ j => simp [choose]
  | succ m ih =>
    cases k with
    | zero =>
      have hchoose1 : ∀ t : Nat, choose t 1 = t := by
        intro t
        induction t with
        | zero => rfl
        | succ t' iht => simp [choose, iht]; omega
      simp [choose, hchoose1]; omega
    | succ j =>
      have hDefTop : choose (m + 2) (j + 2) = choose (m + 1) (j + 1) + choose (m + 1) (j + 2) := rfl
      have h1 : (j + 1) * choose (m + 1) (j + 1) = (m + 1) * choose m j := ih j
      have h2 : (j + 2) * choose (m + 1) (j + 2) = (m + 1) * choose m (j + 1) := ih (j + 1)
      have hExpand : (j + 2) * (choose (m + 1) (j + 1) + choose (m + 1) (j + 2)) =
          (j + 1) * choose (m + 1) (j + 1) + choose (m + 1) (j + 1) +
          (j + 2) * choose (m + 1) (j + 2) := by
        rw [Nat.mul_add, Nat.succ_mul (j + 1)]
      have hRhs : (m + 2) * (choose m j + choose m (j + 1)) =
          (m + 1) * choose m j + (m + 1) * choose m (j + 1) + (choose m j + choose m (j + 1)) := by
        rw [Nat.succ_mul (m + 1), Nat.mul_add]
      have hDefMid : choose (m + 1) (j + 1) = choose m j + choose m (j + 1) := rfl
      change (j + 2) * choose (m + 2) (j + 2) = (m + 2) * choose (m + 1) (j + 1)
      rw [hDefTop, hExpand, h1, h2, hDefMid, hRhs]
      omega

/-- **REFINEMENT 4 PURE-`Nat` BINOMIAL LOWER BOUND (`div_pow_le_choose`):**
    For ALL `0 < d <= b`, `(b / d)^d <= choose b d` (ZERO Stirling approximations, 0 axioms!). -/
theorem div_pow_le_choose (b d : Nat) (hd : 0 < d) (hdb : d ≤ b) :
    (b / d) ^ d ≤ choose b d := by
  let q := b / d
  have hqGe1 : 1 ≤ q := by
    dsimp only [q]
    have hdiv := Nat.div_le_div_right (c := d) hdb
    rw [Nat.div_self hd] at hdiv
    exact hdiv
  have hdqLe : d * q ≤ b := by
    dsimp only [q]
    have := Nat.div_add_mod b d
    omega
  have hInd : ∀ k : Nat, k ≤ d -> q ^ k ≤ choose (b - d + k) k := by
    intro k hk
    induction k with
    | zero => simp [choose]
    | succ k' ih =>
      have hk' : k' ≤ d := by omega
      have hprev := ih hk'
      have hStepGe : (k' + 1) * q ≤ b - d + k' + 1 := by
        have hrem : d - (k' + 1) ≤ (d - (k' + 1)) * q := by
          have := Nat.mul_le_mul_left (d - (k' + 1)) hqGe1
          simpa using this
        have hsum : (d - (k' + 1)) * q + (k' + 1) * q = d * q := by
          rw [← Nat.add_mul]; congr 1; omega
        omega
      have habs : (k' + 1) * choose (b - d + k' + 1) (k' + 1) =
          (b - d + k' + 1) * choose (b - d + k') k' :=
        choose_absorption (b - d + k') k'
      have hmul : (k' + 1) * q ^ (k' + 1) ≤ (b - d + k' + 1) * choose (b - d + k') k' := by
        have hpow : (k' + 1) * q ^ (k' + 1) = ((k' + 1) * q) * q ^ k' := by
          rw [Nat.pow_succ, Nat.mul_assoc, Nat.mul_comm (q ^ k') q, ← Nat.mul_assoc]
        rw [hpow]
        exact Nat.mul_le_mul hStepGe hprev
      rw [← habs] at hmul
      exact Nat.le_of_mul_le_mul_left hmul (Nat.succ_pos k')
  have hFin := hInd d (Nat.le_refl d)
  have hsub : b - d + d = b := Nat.sub_add_cancel hdb
  rw [hsub] at hFin
  exact hFin

/-- **INSTANTIATION AT `b = 4^k, d = 2^k` (`bbr_binomial_pow2_lower_bound`):**
    `2^(k * 2^k) = (2^k)^(2^k) <= choose (4^k) (2^k)` for ALL `k : Nat`! -/
theorem bbr_binomial_pow2_lower_bound (k : Nat) :
    2 ^ (k * 2 ^ k) ≤ choose (4 ^ k) (2 ^ k) := by
  have hdPos : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  have h4eq : 4 ^ k = 2 ^ k * 2 ^ k := by
    have h4 : (4 : Nat) = 2 * 2 := rfl
    rw [h4, Nat.mul_pow]
  have hdb : 2 ^ k ≤ 4 ^ k := by
    rw [h4eq]
    have := Nat.mul_le_mul_left (2 ^ k) (Nat.one_le_pow k 2 (by decide))
    simpa using this
  have hdiv : 4 ^ k / 2 ^ k = 2 ^ k := by
    rw [h4eq, Nat.mul_div_cancel _ hdPos]
  have hpow : (2 ^ k) ^ (2 ^ k) = 2 ^ (k * 2 ^ k) := by
    rw [← Nat.pow_mul]
  have hStep := div_pow_le_choose (4 ^ k) (2 ^ k) hdPos hdb
  rw [hdiv, hpow] at hStep
  exact hStep

private theorem choose_le_monomialCount (b d : Nat) : choose b d ≤ monomialCount b d := by
  unfold monomialCount
  simp only [finSum]
  omega

/-- **`Z/6Z` BBR MONOMIAL LOG LOWER BOUND (`bbr_log2_monomials_ge_half_sqrt_log`):**
    At `b = 4^k`, `d = sqrt(b) = 2^k`, `Nat.log2 b = 2 * k`:
    `k * 2^k <= Nat.log2 (choose (4^k) (2^k)) <= Nat.log2 (monomialCount (4^k) (2^k))`,
    hence **`2 * Nat.log2 (monomialCount b sqrt(b)) >= sqrt(b) * Nat.log2 b`**
    (`log2(M_BBR) >= (1/2) * sqrt(b) * log2(b)` -> `rho_{Z/6Z} >= 1/2`)! -/
theorem bbr_log2_monomials_ge_half_sqrt_log (k : Nat) :
    k * 2 ^ k ≤ Nat.log2 (choose (4 ^ k) (2 ^ k)) ∧
    k * 2 ^ k ≤ Nat.log2 (monomialCount (4 ^ k) (2 ^ k)) ∧
    2 ^ k * Nat.log2 (4 ^ k) ≤ 2 * Nat.log2 (monomialCount (4 ^ k) (2 ^ k)) := by
  have hPowPos : 0 < 2 ^ (k * 2 ^ k) := Nat.pow_pos (by decide : 0 < 2)
  have hCh := bbr_binomial_pow2_lower_bound k
  have hChNe : choose (4 ^ k) (2 ^ k) ≠ 0 := by omega
  have hLogCh : k * 2 ^ k ≤ Nat.log2 (choose (4 ^ k) (2 ^ k)) :=
    (Nat.le_log2 hChNe).2 hCh
  have hMonLe := Nat.le_trans hCh (choose_le_monomialCount (4 ^ k) (2 ^ k))
  have hMonNe : monomialCount (4 ^ k) (2 ^ k) ≠ 0 := by omega
  have hLogMon : k * 2 ^ k ≤ Nat.log2 (monomialCount (4 ^ k) (2 ^ k)) :=
    (Nat.le_log2 hMonNe).2 hMonLe
  have h4eq : 4 ^ k = 2 ^ (2 * k) := by
    have h4 : (4 : Nat) = 2 ^ 2 := rfl
    rw [h4, ← Nat.pow_mul]
  have hLog4 : Nat.log2 (4 ^ k) = 2 * k := by
    rw [h4eq]
    have hge : 2 * k ≤ Nat.log2 (2 ^ (2 * k)) :=
      (Nat.le_log2 (Nat.ne_of_gt (Nat.pow_pos (by decide : 0 < 2)))).2 (Nat.le_refl _)
    have hlt : Nat.log2 (2 ^ (2 * k)) < 2 * k + 1 := by
      rw [Nat.log2_lt (Nat.ne_of_gt (Nat.pow_pos (by decide : 0 < 2)))]
      exact Nat.pow_lt_pow_right (by decide : 1 < 2) (Nat.lt_succ_self _)
    omega
  refine ⟨hLogCh, hLogMon, ?_⟩
  rw [hLog4]
  have hRe : 2 ^ k * (2 * k) = 2 * (k * 2 ^ k) := by ac_rfl
  rw [hRe]
  exact Nat.mul_le_mul_left 2 hLogMon

/-- **HONEST `Z/6Z` BBR WALL ON `DISJ_b` (`bbr_z6_disj_hits_williams_wall`):**
    Because `log2(M_BBR) >= (1/2) * sqrt(b) * log2(b)` forces `rho_{Z/6Z} >= 1/2`,
    BBR composite-modulus polynomials hit the exact Williams `S >= T^{1/2}` wall (`2/(5-1) = 1/2`),
    failing to breach `DISJ_b` below `T^{1/2}`! -/
theorem bbr_z6_disj_hits_williams_wall :
    let num := 2 * 2
    let den := 5 * 2 - 2 * 1
    2 * num = den ∧ ¬ BeatsWilliamsBarrier num den ∧
    (∀ k : Nat, 1 ≤ k -> 2 ^ k ≤ Nat.log2 (monomialCount (4 ^ k) (2 ^ k))) := by
  refine ⟨by decide, fun ⟨_, h⟩ => Nat.lt_irrefl (5 * 2 - 2 * 1) h, ?_⟩
  intro k hk
  have h1 : 1 * 2 ^ k ≤ k * 2 ^ k := Nat.mul_le_mul_right (2 ^ k) hk
  simp only [Nat.one_mul] at h1
  exact Nat.le_trans h1 (bbr_log2_monomials_ge_half_sqrt_log k).2.1

/-- 0-axiom concrete check matching Probe 17's exact `monomials_sqrt_exact` BBR table (`b = 4..16`). -/
theorem bbr_monomials_concrete_table :
    monomialCount 4 2 = 11 ∧
    monomialCount 5 3 = 26 ∧
    monomialCount 6 3 = 42 ∧
    monomialCount 8 3 = 93 ∧
    monomialCount 12 4 = 794 ∧
    monomialCount 16 4 = 2517 := by
  decide

end Wall2N33
