/-!
  Wall2Phase/FeistelSponge.lean

  Zero-Mathlib Lean 4.35.0 formalization of Angle D:
  M_adv's 2-pass Feistel modular-addition sponge F(S, X) on Fin (2^W) x Fin (2^W)
  with bit-reversal revBits.
  Proves:
    1. revBits is bounded (< 2^W) and is an exact involution on {0, ..., 2^W - 1}.
    2. Explicit inverse feistelInv satisfies:
         feistelInv W (feistelF W p) = p   and   feistelF W (feistelInv W p) = p.
    3. Exact bijectivity (injective + surjective) of feistelF on Fin (2^W) x Fin (2^W).
    4. Carry-in sub-window modular addition (s + x + c_in) mod 2^(B2) is an exact
       bijection on Fin (2^(B2)) for EVERY fixed x and EVERY carry-in c_in : Bool
       (establishing full permutation matrix rank 2^(B2)).
-/

namespace Wall2Phase

/-- Bit-reversal on W-bit natural numbers:
    reverses the lowest W bits of x into a value in [0, 2^W - 1]. -/
def revBits : Nat -> Nat -> Nat
  | 0, _ => 0
  | w + 1, x => (x % 2) * 2 ^ w + revBits w (x / 2)

theorem revBits_lt (w x : Nat) : revBits w x < 2 ^ w := by
  induction w generalizing x with
  | zero =>
    simp [revBits]
  | succ w ih =>
    simp only [revBits]
    have hlt := ih (x / 2)
    have hpow : 2 ^ (w + 1) = 2 * 2 ^ w := by rw [Nat.pow_succ]; omega
    have hmod : x % 2 <= 1 := by omega
    by_cases hm : x % 2 = 0
    · rw [hm]; omega
    · have hm1 : x % 2 = 1 := by omega
      rw [hm1]; omega

/-- Bit-extraction formula for revBits: bit i of (revBits w x) equals bit (w - 1 - i) of x
    for all i < w. -/
theorem revBits_bit (w x i : Nat) (hi : i < w) :
    (revBits w x / 2 ^ i) % 2 = (x / 2 ^ (w - 1 - i)) % 2 := by
  induction w generalizing x i with
  | zero => omega
  | succ w ih =>
    simp only [revBits]
    have hlt : revBits w (x / 2) < 2 ^ w := revBits_lt w (x / 2)
    by_cases hiw : i = w
    · subst hiw
      have hpos : 0 < 2 ^ i := Nat.pow_pos (by decide : 0 < 2)
      have hdiv : ((x % 2) * 2 ^ i + revBits i (x / 2)) / 2 ^ i = x % 2 := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hlt]
        omega
      rw [hdiv]
      have hsub : i + 1 - 1 - i = 0 := by omega
      rw [hsub, Nat.pow_zero, Nat.div_one]
      omega
    · have hi_lt : i < w := by omega
      have hpos : 0 < 2 ^ i := Nat.pow_pos (by decide : 0 < 2)
      have hpow_split : 2 ^ w = 2 ^ (w - i) * 2 ^ i := by
        have h : w = (w - i) + i := by omega
        conv => lhs; rw [h, Nat.pow_add]
      have hpow_even : 2 ^ (w - i) = 2 * 2 ^ (w - i - 1) := by
        have h : w - i = (w - i - 1) + 1 := by omega
        conv => lhs; rw [h, Nat.pow_succ]
        omega
      have hmul : (x % 2) * 2 ^ w = ((x % 2) * 2 ^ (w - i)) * 2 ^ i := by
        rw [hpow_split, Nat.mul_assoc]
      have hdiv : ((x % 2) * 2 ^ w + revBits w (x / 2)) / 2 ^ i =
          (x % 2) * 2 ^ (w - i) + revBits w (x / 2) / 2 ^ i := by
        rw [hmul, Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.add_comm]
      rw [hdiv, hpow_even]
      have hmod_drop : ((x % 2) * (2 * 2 ^ (w - i - 1)) + revBits w (x / 2) / 2 ^ i) % 2 =
          (revBits w (x / 2) / 2 ^ i) % 2 := by
        have h2 : (x % 2) * (2 * 2 ^ (w - i - 1)) = 2 * ((x % 2) * 2 ^ (w - i - 1)) := by
          rw [← Nat.mul_assoc, Nat.mul_comm (x % 2) 2, Nat.mul_assoc]
        rw [h2]
        omega
      rw [hmod_drop, ih (x / 2) i hi_lt]
      rw [Nat.div_div_eq_div_mul]
      have hexp : 2 * 2 ^ (w - 1 - i) = 2 ^ (w + 1 - 1 - i) := by
        have h : w + 1 - 1 - i = (w - 1 - i) + 1 := by omega
        rw [h, Nat.pow_succ]
        omega
      rw [hexp]

/-- Two natural numbers < 2^w with identical bits 0 .. w-1 are equal. -/
theorem nat_eq_of_bits_eq (w a b : Nat) (ha : a < 2 ^ w) (hb : b < 2 ^ w)
    (hbits : forall i : Nat, i < w -> (a / 2 ^ i) % 2 = (b / 2 ^ i) % 2) :
    a = b := by
  induction w generalizing a b with
  | zero =>
    simp at ha hb
    omega
  | succ w ih =>
    have hpow : 2 ^ (w + 1) = 2 * 2 ^ w := by rw [Nat.pow_succ]; omega
    have ha' : a / 2 < 2 ^ w := by omega
    have hb' : b / 2 < 2 ^ w := by omega
    have h0 : a % 2 = b % 2 := by
      have h := hbits 0 (by omega)
      simpa using h
    have hdiv_eq : a / 2 = b / 2 := by
      apply ih (a / 2) (b / 2) ha' hb'
      intro i hi
      have h := hbits (i + 1) (by omega)
      have hexp : 2 ^ (i + 1) = 2 * 2 ^ i := by rw [Nat.pow_succ]; omega
      rw [Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, ← hexp]
      exact h
    omega

/-- revBits is an exact involution on [0, 2^w - 1]. -/
theorem revBits_involutive (w x : Nat) (hx : x < 2 ^ w) :
    revBits w (revBits w x) = x := by
  apply nat_eq_of_bits_eq w (revBits w (revBits w x)) x (revBits_lt w _) hx
  intro i hi
  rw [revBits_bit w (revBits w x) i hi]
  have hi' : w - 1 - i < w := by omega
  rw [revBits_bit w x (w - 1 - i) hi']
  have hidx : w - 1 - (w - 1 - i) = i := by omega
  rw [hidx]

-- ---------------------------------------------------------------------------
-- Modular Addition / Subtraction Cancellation mod M
-- ---------------------------------------------------------------------------

theorem mod_sub_add_cancel (M a b : Nat) (ha : a < M) :
    ((a + b) % M + (M - b % M)) % M = a := by
  have hM : 0 < M := by omega
  have hb_lt : b % M < M := Nat.mod_lt b hM
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h1 : a + b + (M - b % M) = a + (b / M + 1) * M := by
    have hdiv := Nat.div_add_mod b M
    have hcomm : M * (b / M) = (b / M) * M := Nat.mul_comm _ _
    rw [Nat.add_mul, Nat.one_mul]
    omega
  rw [h1, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha]

theorem mod_add_sub_cancel (M a b : Nat) (ha : a < M) :
    ((a + (M - b % M)) % M + b) % M = a := by
  have hM : 0 < M := by omega
  have hb_lt : b % M < M := Nat.mod_lt b hM
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  have h1 : a + (M - b % M) + b = a + (b / M + 1) * M := by
    have hdiv := Nat.div_add_mod b M
    have hcomm : M * (b / M) = (b / M) * M := Nat.mul_comm _ _
    rw [Nat.add_mul, Nat.one_mul]
    omega
  rw [h1, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha]

-- ---------------------------------------------------------------------------
-- M_adv 2-Pass Feistel Modular-Addition Sponge F(S, X) and Explicit Inverse
-- ---------------------------------------------------------------------------

/-- Forward 2-pass Feistel modular-addition sponge F(S, X) on Fin (2^W) x Fin (2^W). -/
def feistelF (w : Nat) (p : Fin (2 ^ w) × Fin (2 ^ w)) : Fin (2 ^ w) × Fin (2 ^ w) :=
  let s := p.1.val
  let x := p.2.val
  let s' := (s + x) % 2 ^ w
  let x' := revBits w ((revBits w x + revBits w s') % 2 ^ w)
  (⟨s', Nat.mod_lt _ (Nat.pow_pos (by decide : 0 < 2))⟩,
   ⟨x', revBits_lt w _⟩)

/-- Explicit inverse F^{-1}(S', X') on Fin (2^W) x Fin (2^W). -/
def feistelInv (w : Nat) (p : Fin (2 ^ w) × Fin (2 ^ w)) : Fin (2 ^ w) × Fin (2 ^ w) :=
  let s' := p.1.val
  let x' := p.2.val
  let rx := (revBits w x' + (2 ^ w - revBits w s' % 2 ^ w)) % 2 ^ w
  let x := revBits w rx
  let s := (s' + (2 ^ w - x % 2 ^ w)) % 2 ^ w
  (⟨s, Nat.mod_lt _ (Nat.pow_pos (by decide : 0 < 2))⟩,
   ⟨x, revBits_lt w _⟩)

/-- Exact left inverse: feistelInv w (feistelF w p) = p for every W and every p. -/
theorem feistelInv_feistelF (w : Nat) (p : Fin (2 ^ w) × Fin (2 ^ w)) :
    feistelInv w (feistelF w p) = p := by
  rcases p with ⟨⟨s, hs⟩, ⟨x, hx⟩⟩
  simp only [feistelF, feistelInv]
  have hpos : 0 < 2 ^ w := Nat.pow_pos (by decide : 0 < 2)
  have hmod_lt : (revBits w x + revBits w ((s + x) % 2 ^ w)) % 2 ^ w < 2 ^ w :=
    Nat.mod_lt _ hpos
  have hrev1 : revBits w (revBits w ((revBits w x + revBits w ((s + x) % 2 ^ w)) % 2 ^ w)) =
      (revBits w x + revBits w ((s + x) % 2 ^ w)) % 2 ^ w :=
    revBits_involutive w _ hmod_lt
  have hrx : ((revBits w x + revBits w ((s + x) % 2 ^ w)) % 2 ^ w +
      (2 ^ w - revBits w ((s + x) % 2 ^ w) % 2 ^ w)) % 2 ^ w = revBits w x :=
    mod_sub_add_cancel (2 ^ w) (revBits w x) (revBits w ((s + x) % 2 ^ w)) (revBits_lt w x)
  have hx_rec : revBits w ((revBits w (revBits w ((revBits w x + revBits w ((s + x) % 2 ^ w)) % 2 ^ w)) +
      (2 ^ w - revBits w ((s + x) % 2 ^ w) % 2 ^ w)) % 2 ^ w) = x := by
    rw [hrev1, hrx, revBits_involutive w x hx]
  have hs_rec : ((s + x) % 2 ^ w + (2 ^ w - x % 2 ^ w)) % 2 ^ w = s :=
    mod_sub_add_cancel (2 ^ w) s x hs
  apply Prod.ext
  · apply Fin.ext
    simp only [hx_rec, hs_rec]
  · apply Fin.ext
    exact hx_rec

/-- Exact right inverse: feistelF w (feistelInv w p) = p for every W and every p. -/
theorem feistelF_feistelInv (w : Nat) (p : Fin (2 ^ w) × Fin (2 ^ w)) :
    feistelF w (feistelInv w p) = p := by
  rcases p with ⟨⟨s', hs'⟩, ⟨x', hx'⟩⟩
  simp only [feistelF, feistelInv]
  have hpos : 0 < 2 ^ w := Nat.pow_pos (by decide : 0 < 2)
  let rx := (revBits w x' + (2 ^ w - revBits w s' % 2 ^ w)) % 2 ^ w
  let x := revBits w rx
  have hs_rec : ((s' + (2 ^ w - x % 2 ^ w)) % 2 ^ w + x) % 2 ^ w = s' :=
    mod_add_sub_cancel (2 ^ w) s' x hs'
  have hrx_lt : rx < 2 ^ w := Nat.mod_lt _ hpos
  have hrev_x : revBits w x = rx := revBits_involutive w rx hrx_lt
  have hrx_rec : (rx + revBits w s') % 2 ^ w = revBits w x' :=
    mod_add_sub_cancel (2 ^ w) (revBits w x') (revBits w s') (revBits_lt w x')
  have hx_rec : revBits w ((revBits w x + revBits w s') % 2 ^ w) = x' := by
    rw [hrev_x, hrx_rec, revBits_involutive w x' hx']
  apply Prod.ext
  · apply Fin.ext
    exact hs_rec
  · apply Fin.ext
    change revBits w ((revBits w x +
      revBits w (((s' + (2 ^ w - x % 2 ^ w)) % 2 ^ w + x) % 2 ^ w)) % 2 ^ w) = x'
    rw [hs_rec]
    exact hx_rec

/-- Exact bijectivity of feistelF on Fin (2^W) x Fin (2^W). -/
theorem feistelF_bijective (w : Nat) :
    (forall p q, feistelF w p = feistelF w q -> p = q) /\
    (forall y, exists p, feistelF w p = y) := by
  constructor
  · intro p q h
    have h1 := congrArg (feistelInv w) h
    rw [feistelInv_feistelF, feistelInv_feistelF] at h1
    exact h1
  · intro y
    exact ⟨feistelInv w y, feistelF_feistelInv w y⟩

-- ---------------------------------------------------------------------------
-- Carry-In Sub-Window Bijectivity (Full Permutation Rank 2^(B2))
-- ---------------------------------------------------------------------------

/-- Sub-window Pass-1 map: s |-> (s + x + c_in) mod 2^(b2). -/
def subWindowAdd (b2 x : Nat) (c_in : Bool) (s : Fin (2 ^ b2)) : Fin (2 ^ b2) :=
  let c := if c_in then 1 else 0
  ⟨(s.val + (x + c)) % 2 ^ b2, Nat.mod_lt _ (Nat.pow_pos (by decide : 0 < 2))⟩

/-- Explicit inverse of subWindowAdd for any fixed x and carry-in c_in. -/
def subWindowInv (b2 x : Nat) (c_in : Bool) (y : Fin (2 ^ b2)) : Fin (2 ^ b2) :=
  let c := if c_in then 1 else 0
  ⟨(y.val + (2 ^ b2 - (x + c) % 2 ^ b2)) % 2 ^ b2,
   Nat.mod_lt _ (Nat.pow_pos (by decide : 0 < 2))⟩

theorem subWindowInv_subWindowAdd (b2 x : Nat) (c_in : Bool) (s : Fin (2 ^ b2)) :
    subWindowInv b2 x c_in (subWindowAdd b2 x c_in s) = s := by
  apply Fin.ext
  simp only [subWindowAdd, subWindowInv]
  exact mod_sub_add_cancel (2 ^ b2) s.val (x + if c_in then 1 else 0) s.isLt

theorem subWindowAdd_subWindowInv (b2 x : Nat) (c_in : Bool) (y : Fin (2 ^ b2)) :
    subWindowAdd b2 x c_in (subWindowInv b2 x c_in y) = y := by
  apply Fin.ext
  simp only [subWindowAdd, subWindowInv]
  exact mod_add_sub_cancel (2 ^ b2) y.val (x + if c_in then 1 else 0) y.isLt

/-- Carry-in sub-window bijectivity: for every width b2, fixed Tape-1 sub-block x,
    and carry-in bit c_in in {false, true}, the transition is an exact bijection on Fin (2^b2). -/
theorem subWindowAdd_bijective (b2 x : Nat) (c_in : Bool) :
    (forall s1 s2, subWindowAdd b2 x c_in s1 = subWindowAdd b2 x c_in s2 -> s1 = s2) /\
    (forall y, exists s, subWindowAdd b2 x c_in s = y) := by
  constructor
  · intro s1 s2 h
    have h1 := congrArg (subWindowInv b2 x c_in) h
    rw [subWindowInv_subWindowAdd, subWindowInv_subWindowAdd] at h1
    exact h1
  · intro y
    exact ⟨subWindowInv b2 x c_in y, subWindowAdd_subWindowInv b2 x c_in y⟩

end Wall2Phase
