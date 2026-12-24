-- m4_t6_formal_lower_bound_v425.lean
-- End-to-End Formal Lean 4.37.1 Proof: t_even*(4; F_2) >= 8 and t_odd*(4; F_2) >= 7
-- Zero sorry, zero Python/GPU trusted base (matrix algebra + Mobius minor extraction +
-- GL_4 Krylov cover + all 78 LRAT kernel-verified bv_decide refutations).
import Std.Tactic.BVDecide

namespace CatOSFormalM4LowerBound
set_option maxHeartbeats 16000000
set_option maxRecDepth 65536

def I4 : BitVec 16 := 0x8421#16
def Z4 : BitVec 16 := 0x0000#16

def bit (m : BitVec 16) (r c : Nat) : Bool := m.getLsbD (4 * r + c)
def d2 (a b c d : Bool) : Bool := xor (a && d) (b && c)
def d3 (m : BitVec 16) (r0 r1 r2 c0 c1 c2 : Nat) : Bool :=
  xor (bit m r0 c0 && d2 (bit m r1 c1) (bit m r1 c2) (bit m r2 c1) (bit m r2 c2))
  (xor (bit m r0 c1 && d2 (bit m r1 c0) (bit m r1 c2) (bit m r2 c0) (bit m r2 c2))
       (bit m r0 c2 && d2 (bit m r1 c0) (bit m r1 c1) (bit m r2 c0) (bit m r2 c1)))
def d4 (m : BitVec 16) : Bool :=
  xor (bit m 0 0 && d3 m 1 2 3 1 2 3)
  (xor (bit m 0 1 && d3 m 1 2 3 0 2 3)
  (xor (bit m 0 2 && d3 m 1 2 3 0 1 3)
       (bit m 0 3 && d3 m 1 2 3 0 1 2)))

def pack16 (b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15 : Bool) : BitVec 16 :=
  (if b0 then 1#16 else 0#16) ||| (if b1 then 2#16 else 0#16) ||| (if b2 then 4#16 else 0#16) ||| (if b3 then 8#16 else 0#16) |||
  (if b4 then 16#16 else 0#16) ||| (if b5 then 32#16 else 0#16) ||| (if b6 then 64#16 else 0#16) ||| (if b7 then 128#16 else 0#16) |||
  (if b8 then 256#16 else 0#16) ||| (if b9 then 512#16 else 0#16) ||| (if b10 then 1024#16 else 0#16) ||| (if b11 then 2048#16 else 0#16) |||
  (if b12 then 4096#16 else 0#16) ||| (if b13 then 8192#16 else 0#16) ||| (if b14 then 16384#16 else 0#16) ||| (if b15 then 32768#16 else 0#16)

def mmEntry (a b : BitVec 16) (r c : Nat) : Bool :=
  xor (bit a r 0 && bit b 0 c) (xor (bit a r 1 && bit b 1 c)
    (xor (bit a r 2 && bit b 2 c) (bit a r 3 && bit b 3 c)))

def mm4 (a b : BitVec 16) : BitVec 16 :=
  pack16 (mmEntry a b 0 0) (mmEntry a b 0 1) (mmEntry a b 0 2) (mmEntry a b 0 3) (mmEntry a b 1 0) (mmEntry a b 1 1) (mmEntry a b 1 2) (mmEntry a b 1 3) (mmEntry a b 2 0) (mmEntry a b 2 1) (mmEntry a b 2 2) (mmEntry a b 2 3) (mmEntry a b 3 0) (mmEntry a b 3 1) (mmEntry a b 3 2) (mmEntry a b 3 3)

-- Adjugate (exact inverse over GL_4(F_2)): (inv4 a)_{r,c} = det3(a_{rows!=c, cols!=r})
def inv4 (a : BitVec 16) : BitVec 16 :=
  pack16 (d3 a 1 2 3 1 2 3) (d3 a 0 2 3 1 2 3) (d3 a 0 1 3 1 2 3) (d3 a 0 1 2 1 2 3) (d3 a 1 2 3 0 2 3) (d3 a 0 2 3 0 2 3) (d3 a 0 1 3 0 2 3) (d3 a 0 1 2 0 2 3) (d3 a 1 2 3 0 1 3) (d3 a 0 2 3 0 1 3) (d3 a 0 1 3 0 1 3) (d3 a 0 1 2 0 1 3) (d3 a 1 2 3 0 1 2) (d3 a 0 2 3 0 1 2) (d3 a 0 1 3 0 1 2) (d3 a 0 1 2 0 1 2)

def conj4 (p m : BitVec 16) : BitVec 16 := mm4 (inv4 p) (mm4 m p)

-- 1. Matrix algebra identities over M_4(F_2) (LRAT kernel-verified via bv_decide)
def mv4 (m : BitVec 16) (v : BitVec 4) : BitVec 4 :=
  let dot (r : Nat) : Bool :=
    xor (bit m r 0 && v.getLsbD 0) (xor (bit m r 1 && v.getLsbD 1)
    (xor (bit m r 2 && v.getLsbD 2) (bit m r 3 && v.getLsbD 3)))
  (if dot 0 then 1#4 else 0#4) ||| (if dot 1 then 2#4 else 0#4) |||
  (if dot 2 then 4#4 else 0#4) ||| (if dot 3 then 8#4 else 0#4)

def hasKer (m : BitVec 16) : Bool :=
  (mv4 m 1#4 == 0#4) || (mv4 m 2#4 == 0#4) || (mv4 m 3#4 == 0#4) || (mv4 m 4#4 == 0#4) || (mv4 m 5#4 == 0#4) ||
  (mv4 m 6#4 == 0#4) || (mv4 m 7#4 == 0#4) || (mv4 m 8#4 == 0#4) || (mv4 m 9#4 == 0#4) || (mv4 m 10#4 == 0#4) ||
  (mv4 m 11#4 == 0#4) || (mv4 m 12#4 == 0#4) || (mv4 m 13#4 == 0#4) || (mv4 m 14#4 == 0#4) || (mv4 m 15#4 == 0#4)

theorem det4_iff_hasKer (a : BitVec 16) : d4 a = !hasKer a := by
  unfold d4 d3 d2 hasKer mv4 bit; bv_decide
theorem mv4_mm4 (a b : BitVec 16) (v : BitVec 4) : mv4 (mm4 a b) v = mv4 a (mv4 b v) := by
  unfold mv4 mm4 mmEntry pack16 bit; bv_decide
theorem mv4_eye (v : BitVec 4) : mv4 I4 v = v := by
  unfold I4 mv4 bit; bv_decide
theorem mv4_zero_vec (a : BitVec 16) : mv4 a 0#4 = 0#4 := by
  unfold mv4 bit; bv_decide
theorem mul_add_left (a b c : BitVec 16) : mm4 a (b ^^^ c) = (mm4 a b) ^^^ (mm4 a c) := by
  unfold mm4 mmEntry pack16 bit; bv_decide
theorem mul_add_right (a b c : BitVec 16) : mm4 (a ^^^ b) c = (mm4 a c) ^^^ (mm4 b c) := by
  unfold mm4 mmEntry pack16 bit; bv_decide
theorem mul_assoc_4 (a b c : BitVec 16) : mm4 (mm4 a b) c = mm4 a (mm4 b c) := by
  unfold mm4 mmEntry pack16 bit; bv_decide
theorem mul_eye_left (a : BitVec 16) : mm4 I4 a = a := by
  unfold I4 mm4 mmEntry pack16 bit; bv_decide
theorem mul_eye_right (a : BitVec 16) : mm4 a I4 = a := by
  unfold I4 mm4 mmEntry pack16 bit; bv_decide
theorem mul_zero_left (a : BitVec 16) : mm4 Z4 a = Z4 := by
  unfold Z4 mm4 mmEntry pack16 bit; bv_decide
theorem mul_zero_right (a : BitVec 16) : mm4 a Z4 = Z4 := by
  unfold Z4 mm4 mmEntry pack16 bit; bv_decide
theorem mul_inv_left (g : BitVec 16) (h : d4 g = true) : mm4 (inv4 g) g = I4 := by
  unfold I4 inv4 mm4 mmEntry pack16 d4 d3 d2 bit at *; bv_decide
theorem mul_inv_right (g : BitVec 16) (h : d4 g = true) : mm4 g (inv4 g) = I4 := by
  unfold I4 inv4 mm4 mmEntry pack16 d4 d3 d2 bit at *; bv_decide
theorem det4_inv (g : BitVec 16) (h : d4 g = true) : d4 (inv4 g) = true := by
  unfold inv4 d4 d3 d2 pack16 bit at *; bv_decide
theorem det4_zero : d4 Z4 = false := by decide
theorem det4_eye : d4 I4 = true := by decide

theorem hasKer_iff_exists (a : BitVec 16) : hasKer a = true <-> Exists (fun v : BitVec 4 => v != 0#4 /\ mv4 a v = 0#4) := by
  constructor
  . intro hk; unfold hasKer at hk; simp only [Bool.or_eq_true, beq_iff_eq, or_assoc] at hk
    rcases hk with h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 | h10 | h11 | h12 | h13 | h14 | h15
    . exact Exists.intro 1#4 (And.intro (by decide) h1)
    . exact Exists.intro 2#4 (And.intro (by decide) h2)
    . exact Exists.intro 3#4 (And.intro (by decide) h3)
    . exact Exists.intro 4#4 (And.intro (by decide) h4)
    . exact Exists.intro 5#4 (And.intro (by decide) h5)
    . exact Exists.intro 6#4 (And.intro (by decide) h6)
    . exact Exists.intro 7#4 (And.intro (by decide) h7)
    . exact Exists.intro 8#4 (And.intro (by decide) h8)
    . exact Exists.intro 9#4 (And.intro (by decide) h9)
    . exact Exists.intro 10#4 (And.intro (by decide) h10)
    . exact Exists.intro 11#4 (And.intro (by decide) h11)
    . exact Exists.intro 12#4 (And.intro (by decide) h12)
    . exact Exists.intro 13#4 (And.intro (by decide) h13)
    . exact Exists.intro 14#4 (And.intro (by decide) h14)
    . exact Exists.intro 15#4 (And.intro (by decide) h15)
  . intro hex; cases hex with | intro v hv => cases hv with | intro hne hzv =>
    have hcases : v = 1#4 \/ v = 2#4 \/ v = 3#4 \/ v = 4#4 \/ v = 5#4 \/ v = 6#4 \/ v = 7#4 \/ v = 8#4 \/ v = 9#4 \/ v = 10#4 \/ v = 11#4 \/ v = 12#4 \/ v = 13#4 \/ v = 14#4 \/ v = 15#4 := by
      revert hne; bv_decide
    unfold hasKer; simp only [Bool.or_eq_true, beq_iff_eq, or_assoc]
    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    . exact Or.inl hzv
    . exact Or.inr (Or.inl hzv)
    . exact Or.inr (Or.inr (Or.inl hzv))
    . exact Or.inr (Or.inr (Or.inr (Or.inl hzv)))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv)))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv))))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv)))))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv))))))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv)))))))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv))))))))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv)))))))))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv))))))))))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hzv)))))))))))))
    . exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (hzv))))))))))))))

theorem mv4_inj_of_det4 {g : BitVec 16} (hg : d4 g = true) {v : BitVec 4} (hv : mv4 g v = 0#4) : v = 0#4 := by
  have h1 : mv4 (mm4 (inv4 g) g) v = 0#4 := by rw [mv4_mm4, hv, mv4_zero_vec]
  rw [mul_inv_left g hg, mv4_eye] at h1; exact h1

theorem det4_mul_inv_left (g a : BitVec 16) (hg : d4 g = true) : d4 (mm4 g a) = d4 a := by
  rw [det4_iff_hasKer, det4_iff_hasKer]
  suffices h : hasKer (mm4 g a) = hasKer a by rw [h]
  apply Bool.eq_iff_iff.mpr
  rw [hasKer_iff_exists, hasKer_iff_exists]
  constructor
  . intro hex; cases hex with | intro v hv => cases hv with | intro hne h0 =>
    rw [mv4_mm4] at h0
    exact Exists.intro v (And.intro hne (mv4_inj_of_det4 hg h0))
  . intro hex; cases hex with | intro v hv => cases hv with | intro hne h0 =>
    exact Exists.intro v (And.intro hne (by rw [mv4_mm4, h0, mv4_zero_vec]))

theorem det4_mul_inv_right (a g : BitVec 16) (hg : d4 g = true) : d4 (mm4 a g) = d4 a := by
  rw [det4_iff_hasKer, det4_iff_hasKer]
  suffices h : hasKer (mm4 a g) = hasKer a by rw [h]
  apply Bool.eq_iff_iff.mpr
  rw [hasKer_iff_exists, hasKer_iff_exists]
  constructor
  . intro hex; cases hex with | intro v hv => cases hv with | intro hne h0 =>
    rw [mv4_mm4] at h0
    have hwn : mv4 g v != 0#4 := by
      cases hgv : (mv4 g v == 0#4)
      . simp [bne, hgv]
      . have hgv0 : mv4 g v = 0#4 := beq_iff_eq.mp hgv
        have hv0 := mv4_inj_of_det4 hg hgv0
        rw [hv0] at hne; exact absurd rfl (bne_iff_ne.mp hne)
    exact Exists.intro (mv4 g v) (And.intro hwn h0)
  . intro hex; cases hex with | intro w hw => cases hw with | intro hne h0 =>
    have hgi : d4 (inv4 g) = true := det4_inv g hg
    have hvn : mv4 (inv4 g) w != 0#4 := by
      cases hgv : (mv4 (inv4 g) w == 0#4)
      . simp [bne, hgv]
      . have hgv0 : mv4 (inv4 g) w = 0#4 := beq_iff_eq.mp hgv
        have hw0 := mv4_inj_of_det4 hgi hgv0
        rw [hw0] at hne; exact absurd rfl (bne_iff_ne.mp hne)
    have hmv : mv4 (mm4 a g) (mv4 (inv4 g) w) = 0#4 := by
      rw [mv4_mm4 a g, <- mv4_mm4 g (inv4 g) w, mul_inv_right g hg, mv4_eye, h0]
    exact Exists.intro (mv4 (inv4 g) w) (And.intro hvn hmv)

-- 2. Definition of exact t=6 even and t=5 odd witnesses
def sum6 (a0 a1 a2 a3 a4 a5 b : BitVec 16) : Bool :=
  xor (d4 (b ^^^ a0)) (xor (d4 (b ^^^ a1)) (xor (d4 (b ^^^ a2))
  (xor (d4 (b ^^^ a3)) (xor (d4 (b ^^^ a4)) (d4 (b ^^^ a5))))))

def is_t6_witness (a0 a1 a2 a3 a4 a5 : BitVec 16) : Prop :=
  forall b : BitVec 16, sum6 a0 a1 a2 a3 a4 a5 b = true

def is_t5_odd_witness (a1 a2 a3 a4 a5 : BitVec 16) : Prop :=
  forall b : BitVec 16, xor (d4 (b ^^^ a1)) (xor (d4 (b ^^^ a2)) (xor (d4 (b ^^^ a3))
    (xor (d4 (b ^^^ a4)) (d4 (b ^^^ a5))))) = !d4 b

-- Translation, swap, left-mul, and GL_4 conjugation invariance of is_t6_witness
theorem t6_translate {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) :
    is_t6_witness Z4 (a1 ^^^ a0) (a2 ^^^ a0) (a3 ^^^ a0) (a4 ^^^ a0) (a5 ^^^ a0) := by
  intro b
  have hb := h (b ^^^ a0)
  have e0 : (b ^^^ a0) ^^^ a0 = b ^^^ Z4 := by unfold Z4; bv_decide
  have e1 : (b ^^^ a0) ^^^ a1 = b ^^^ (a1 ^^^ a0) := by bv_decide
  have e2 : (b ^^^ a0) ^^^ a2 = b ^^^ (a2 ^^^ a0) := by bv_decide
  have e3 : (b ^^^ a0) ^^^ a3 = b ^^^ (a3 ^^^ a0) := by bv_decide
  have e4 : (b ^^^ a0) ^^^ a4 = b ^^^ (a4 ^^^ a0) := by bv_decide
  have e5 : (b ^^^ a0) ^^^ a5 = b ^^^ (a5 ^^^ a0) := by bv_decide
  unfold sum6 at hb
  unfold sum6
  rw [e0, e1, e2, e3, e4, e5] at hb
  exact hb

theorem d4_lmul_shift (g b a : BitVec 16) (hg : d4 g = true) :
    d4 (b ^^^ mm4 (inv4 g) a) = d4 (mm4 g b ^^^ a) := by
  have h1 : mm4 (inv4 g) (mm4 g b ^^^ a) = b ^^^ mm4 (inv4 g) a := by
    rw [mul_add_left, <- mul_assoc_4, mul_inv_left g hg, mul_eye_left]
  rw [<- h1, det4_mul_inv_left (inv4 g) _ (det4_inv g hg)]

theorem t6_lmul {a1 a2 a3 a4 a5 : BitVec 16} (hg : d4 a1 = true)
    (h : is_t6_witness Z4 a1 a2 a3 a4 a5) :
    is_t6_witness Z4 I4 (mm4 (inv4 a1) a2) (mm4 (inv4 a1) a3) (mm4 (inv4 a1) a4) (mm4 (inv4 a1) a5) := by
  intro b
  have hb := h (mm4 a1 b)
  unfold sum6 at hb
  unfold sum6
  have ez : d4 (b ^^^ Z4) = d4 (mm4 a1 b ^^^ Z4) := by
    have hz := d4_lmul_shift a1 b Z4 hg; rw [mul_zero_right] at hz; exact hz
  have e1 : d4 (b ^^^ I4) = d4 (mm4 a1 b ^^^ a1) := by
    have h1 := d4_lmul_shift a1 b a1 hg; rw [mul_inv_left a1 hg] at h1; exact h1
  rw [ez, e1, d4_lmul_shift a1 b a2 hg, d4_lmul_shift a1 b a3 hg, d4_lmul_shift a1 b a4 hg, d4_lmul_shift a1 b a5 hg]
  exact hb

theorem d4_conj_shift (p b a : BitVec 16) (hp : d4 p = true) :
    d4 (b ^^^ conj4 p a) = d4 (mm4 (mm4 p b) (inv4 p) ^^^ a) := by
  unfold conj4
  have h1 : mm4 (inv4 p) (mm4 (mm4 (mm4 p b) (inv4 p) ^^^ a) p) = b ^^^ mm4 (inv4 p) (mm4 a p) := by
    rw [mul_add_right, mul_add_left, mul_assoc_4 (mm4 p b), mul_inv_left p hp, mul_eye_right, <- mul_assoc_4, mul_inv_left p hp, mul_eye_left]
  rw [<- h1, det4_mul_inv_left (inv4 p) _ (det4_inv p hp), det4_mul_inv_right _ p hp]

theorem t6_conj {a2 a3 a4 a5 p : BitVec 16} (hp : d4 p = true)
    (h : is_t6_witness Z4 I4 a2 a3 a4 a5) :
    is_t6_witness Z4 I4 (conj4 p a2) (conj4 p a3) (conj4 p a4) (conj4 p a5) := by
  intro b
  have hb := h (mm4 (mm4 p b) (inv4 p))
  unfold sum6 at hb
  unfold sum6
  have cz : conj4 p Z4 = Z4 := by unfold conj4; rw [mul_zero_left, mul_zero_right]
  have ci : conj4 p I4 = I4 := by unfold conj4; rw [mul_eye_left, mul_inv_left p hp]
  have ez : d4 (b ^^^ Z4) = d4 (mm4 (mm4 p b) (inv4 p) ^^^ Z4) := by
    have hz := d4_conj_shift p b Z4 hp; rw [cz] at hz; exact hz
  have ei : d4 (b ^^^ I4) = d4 (mm4 (mm4 p b) (inv4 p) ^^^ I4) := by
    have hi := d4_conj_shift p b I4 hp; rw [ci] at hi; exact hi
  rw [ez, ei, d4_conj_shift p b a2 hp, d4_conj_shift p b a3 hp, d4_conj_shift p b a4 hp, d4_conj_shift p b a5 hp]
  exact hb

-- Permute any invertible slot into slot 1
theorem t6_normalize {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) :
    Exists (fun c2 => Exists (fun c3 => Exists (fun c4 => Exists (fun c5 => is_t6_witness Z4 I4 c2 c3 c4 c5)))) := by
  have ht := t6_translate h
  have h0 := ht Z4
  unfold sum6 at h0
  have xz : forall x : BitVec 16, Z4 ^^^ x = x := by intro x; unfold Z4; bv_decide
  rw [xz Z4, xz (a1 ^^^ a0), xz (a2 ^^^ a0), xz (a3 ^^^ a0), xz (a4 ^^^ a0), xz (a5 ^^^ a0), det4_zero] at h0
  have hor : d4 (a1 ^^^ a0) = true \/ d4 (a2 ^^^ a0) = true \/ d4 (a3 ^^^ a0) = true \/ d4 (a4 ^^^ a0) = true \/ d4 (a5 ^^^ a0) = true := by
    cases h1 : d4 (a1 ^^^ a0) <;> cases h2 : d4 (a2 ^^^ a0) <;> cases h3 : d4 (a3 ^^^ a0) <;> cases h4 : d4 (a4 ^^^ a0) <;> cases h5 : d4 (a5 ^^^ a0) <;> simp_all
  have swap12 : forall u1 u2 u3 u4 u5, is_t6_witness Z4 u1 u2 u3 u4 u5 -> is_t6_witness Z4 u2 u1 u3 u4 u5 := by
    intro u1 u2 u3 u4 u5 hu b; have hb := hu b; unfold sum6 at hb; unfold sum6; bv_decide
  have swap13 : forall u1 u2 u3 u4 u5, is_t6_witness Z4 u1 u2 u3 u4 u5 -> is_t6_witness Z4 u3 u2 u1 u4 u5 := by
    intro u1 u2 u3 u4 u5 hu b; have hb := hu b; unfold sum6 at hb; unfold sum6; bv_decide
  have swap14 : forall u1 u2 u3 u4 u5, is_t6_witness Z4 u1 u2 u3 u4 u5 -> is_t6_witness Z4 u4 u2 u3 u1 u5 := by
    intro u1 u2 u3 u4 u5 hu b; have hb := hu b; unfold sum6 at hb; unfold sum6; bv_decide
  have swap15 : forall u1 u2 u3 u4 u5, is_t6_witness Z4 u1 u2 u3 u4 u5 -> is_t6_witness Z4 u5 u2 u3 u4 u1 := by
    intro u1 u2 u3 u4 u5 hu b; have hb := hu b; unfold sum6 at hb; unfold sum6; bv_decide
  rcases hor with h1 | h2 | h3 | h4 | h5
  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h1 ht))))
  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h2 (swap12 _ _ _ _ _ ht)))))
  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h3 (swap13 _ _ _ _ _ ht)))))
  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h4 (swap14 _ _ _ _ _ ht)))))
  . exact Exists.intro _ (Exists.intro _ (Exists.intro _ (Exists.intro _ (t6_lmul h5 (swap15 _ _ _ _ _ ht)))))

-- 3. Exact Mobius minor extraction: is_t6_witness Z4 I4 a2 a3 a4 a5 -> a5 = I4^a2^a3^a4 && valid_m4_t6
theorem xor6_pair (x0 x1 x2 x3 x4 x5 y0 y1 y2 y3 y4 y5 : Bool) :
    xor (xor x0 (xor x1 (xor x2 (xor x3 (xor x4 x5))))) (xor y0 (xor y1 (xor y2 (xor y3 (xor y4 y5))))) =
    xor (xor x0 y0) (xor (xor x1 y1) (xor (xor x2 y2) (xor (xor x3 y3) (xor (xor x4 y4) (xor x5 y5))))) := by
  bv_decide

def m2_eq (a2 a3 a4 a5 : BitVec 16) (r0 r1 c0 c1 : Nat) : Bool :=
  let f (m : BitVec 16) := d2 (bit m r0 c0) (bit m r0 c1) (bit m r1 c0) (bit m r1 c1)
  xor (f I4) (xor (f a2) (xor (f a3) (xor (f a4) (f a5)))) == false
def m3_eq (a2 a3 a4 a5 : BitVec 16) (r0 r1 r2 c0 c1 c2 : Nat) : Bool :=
  let f (m : BitVec 16) := d3 m r0 r1 r2 c0 c1 c2
  xor (f I4) (xor (f a2) (xor (f a3) (xor (f a4) (f a5)))) == false

def valid_m4_t6 (a2 a3 a4 : BitVec 16) : Bool :=
  let a5 : BitVec 16 := I4 ^^^ a2 ^^^ a3 ^^^ a4
  (xor (d4 I4) (xor (d4 a2) (xor (d4 a3) (xor (d4 a4) (d4 a5)))) == true) &&
  m2_eq a2 a3 a4 a5 0 1 0 1 &&
  m2_eq a2 a3 a4 a5 0 1 0 2 &&
  m2_eq a2 a3 a4 a5 0 1 0 3 &&
  m2_eq a2 a3 a4 a5 0 1 1 2 &&
  m2_eq a2 a3 a4 a5 0 1 1 3 &&
  m2_eq a2 a3 a4 a5 0 1 2 3 &&
  m2_eq a2 a3 a4 a5 0 2 0 1 &&
  m2_eq a2 a3 a4 a5 0 2 0 2 &&
  m2_eq a2 a3 a4 a5 0 2 0 3 &&
  m2_eq a2 a3 a4 a5 0 2 1 2 &&
  m2_eq a2 a3 a4 a5 0 2 1 3 &&
  m2_eq a2 a3 a4 a5 0 2 2 3 &&
  m2_eq a2 a3 a4 a5 0 3 0 1 &&
  m2_eq a2 a3 a4 a5 0 3 0 2 &&
  m2_eq a2 a3 a4 a5 0 3 0 3 &&
  m2_eq a2 a3 a4 a5 0 3 1 2 &&
  m2_eq a2 a3 a4 a5 0 3 1 3 &&
  m2_eq a2 a3 a4 a5 0 3 2 3 &&
  m2_eq a2 a3 a4 a5 1 2 0 1 &&
  m2_eq a2 a3 a4 a5 1 2 0 2 &&
  m2_eq a2 a3 a4 a5 1 2 0 3 &&
  m2_eq a2 a3 a4 a5 1 2 1 2 &&
  m2_eq a2 a3 a4 a5 1 2 1 3 &&
  m2_eq a2 a3 a4 a5 1 2 2 3 &&
  m2_eq a2 a3 a4 a5 1 3 0 1 &&
  m2_eq a2 a3 a4 a5 1 3 0 2 &&
  m2_eq a2 a3 a4 a5 1 3 0 3 &&
  m2_eq a2 a3 a4 a5 1 3 1 2 &&
  m2_eq a2 a3 a4 a5 1 3 1 3 &&
  m2_eq a2 a3 a4 a5 1 3 2 3 &&
  m2_eq a2 a3 a4 a5 2 3 0 1 &&
  m2_eq a2 a3 a4 a5 2 3 0 2 &&
  m2_eq a2 a3 a4 a5 2 3 0 3 &&
  m2_eq a2 a3 a4 a5 2 3 1 2 &&
  m2_eq a2 a3 a4 a5 2 3 1 3 &&
  m2_eq a2 a3 a4 a5 2 3 2 3 &&
  m3_eq a2 a3 a4 a5 0 1 2 0 1 2 &&
  m3_eq a2 a3 a4 a5 0 1 2 0 1 3 &&
  m3_eq a2 a3 a4 a5 0 1 2 0 2 3 &&
  m3_eq a2 a3 a4 a5 0 1 2 1 2 3 &&
  m3_eq a2 a3 a4 a5 0 1 3 0 1 2 &&
  m3_eq a2 a3 a4 a5 0 1 3 0 1 3 &&
  m3_eq a2 a3 a4 a5 0 1 3 0 2 3 &&
  m3_eq a2 a3 a4 a5 0 1 3 1 2 3 &&
  m3_eq a2 a3 a4 a5 0 2 3 0 1 2 &&
  m3_eq a2 a3 a4 a5 0 2 3 0 1 3 &&
  m3_eq a2 a3 a4 a5 0 2 3 0 2 3 &&
  m3_eq a2 a3 a4 a5 0 2 3 1 2 3 &&
  m3_eq a2 a3 a4 a5 1 2 3 0 1 2 &&
  m3_eq a2 a3 a4 a5 1 2 3 0 1 3 &&
  m3_eq a2 a3 a4 a5 1 2 3 0 2 3 &&
  m3_eq a2 a3 a4 a5 1 2 3 1 2 3

theorem mobius2_sum {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) (b0 b1 : BitVec 16) :
    xor (xor (d4 (b0 ^^^ a0)) (d4 (b1 ^^^ a0)))
    (xor (xor (d4 (b0 ^^^ a1)) (d4 (b1 ^^^ a1)))
    (xor (xor (d4 (b0 ^^^ a2)) (d4 (b1 ^^^ a2)))
    (xor (xor (d4 (b0 ^^^ a3)) (d4 (b1 ^^^ a3)))
    (xor (xor (d4 (b0 ^^^ a4)) (d4 (b1 ^^^ a4)))
         (xor (d4 (b0 ^^^ a5)) (d4 (b1 ^^^ a5))))))) = false := by
  have h0 := h b0; have h1 := h b1; unfold sum6 at h0 h1
  have hx := xor6_pair (d4 (b0 ^^^ a0)) (d4 (b0 ^^^ a1)) (d4 (b0 ^^^ a2)) (d4 (b0 ^^^ a3)) (d4 (b0 ^^^ a4)) (d4 (b0 ^^^ a5))
                       (d4 (b1 ^^^ a0)) (d4 (b1 ^^^ a1)) (d4 (b1 ^^^ a2)) (d4 (b1 ^^^ a3)) (d4 (b1 ^^^ a4)) (d4 (b1 ^^^ a5))
  rw [h0, h1] at hx; exact hx.symm

theorem mobius4_sum {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) (b0 b1 b2 b3 : BitVec 16) :
    xor (xor (xor (d4 (b0 ^^^ a0)) (d4 (b1 ^^^ a0))) (xor (d4 (b2 ^^^ a0)) (d4 (b3 ^^^ a0))))
    (xor (xor (xor (d4 (b0 ^^^ a1)) (d4 (b1 ^^^ a1))) (xor (d4 (b2 ^^^ a1)) (d4 (b3 ^^^ a1))))
    (xor (xor (xor (d4 (b0 ^^^ a2)) (d4 (b1 ^^^ a2))) (xor (d4 (b2 ^^^ a2)) (d4 (b3 ^^^ a2))))
    (xor (xor (xor (d4 (b0 ^^^ a3)) (d4 (b1 ^^^ a3))) (xor (d4 (b2 ^^^ a3)) (d4 (b3 ^^^ a3))))
    (xor (xor (xor (d4 (b0 ^^^ a4)) (d4 (b1 ^^^ a4))) (xor (d4 (b2 ^^^ a4)) (d4 (b3 ^^^ a4))))
         (xor (xor (d4 (b0 ^^^ a5)) (d4 (b1 ^^^ a5))) (xor (d4 (b2 ^^^ a5)) (d4 (b3 ^^^ a5)))))))) = false := by
  have ha := mobius2_sum h b0 b1; have hb := mobius2_sum h b2 b3
  bv_decide

theorem mobius8_sum {a0 a1 a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness a0 a1 a2 a3 a4 a5) (b0 b1 b2 b3 b4 b5 b6 b7 : BitVec 16) :
    xor (xor (xor (xor (d4 (b0 ^^^ a0)) (d4 (b1 ^^^ a0))) (xor (d4 (b2 ^^^ a0)) (d4 (b3 ^^^ a0)))) (xor (xor (d4 (b4 ^^^ a0)) (d4 (b5 ^^^ a0))) (xor (d4 (b6 ^^^ a0)) (d4 (b7 ^^^ a0)))))
    (xor (xor (xor (xor (d4 (b0 ^^^ a1)) (d4 (b1 ^^^ a1))) (xor (d4 (b2 ^^^ a1)) (d4 (b3 ^^^ a1)))) (xor (xor (d4 (b4 ^^^ a1)) (d4 (b5 ^^^ a1))) (xor (d4 (b6 ^^^ a1)) (d4 (b7 ^^^ a1)))))
    (xor (xor (xor (xor (d4 (b0 ^^^ a2)) (d4 (b1 ^^^ a2))) (xor (d4 (b2 ^^^ a2)) (d4 (b3 ^^^ a2)))) (xor (xor (d4 (b4 ^^^ a2)) (d4 (b5 ^^^ a2))) (xor (d4 (b6 ^^^ a2)) (d4 (b7 ^^^ a2)))))
    (xor (xor (xor (xor (d4 (b0 ^^^ a3)) (d4 (b1 ^^^ a3))) (xor (d4 (b2 ^^^ a3)) (d4 (b3 ^^^ a3)))) (xor (xor (d4 (b4 ^^^ a3)) (d4 (b5 ^^^ a3))) (xor (d4 (b6 ^^^ a3)) (d4 (b7 ^^^ a3)))))
    (xor (xor (xor (xor (d4 (b0 ^^^ a4)) (d4 (b1 ^^^ a4))) (xor (d4 (b2 ^^^ a4)) (d4 (b3 ^^^ a4)))) (xor (xor (d4 (b4 ^^^ a4)) (d4 (b5 ^^^ a4))) (xor (d4 (b6 ^^^ a4)) (d4 (b7 ^^^ a4)))))
         (xor (xor (xor (d4 (b0 ^^^ a5)) (d4 (b1 ^^^ a5))) (xor (d4 (b2 ^^^ a5)) (d4 (b3 ^^^ a5)))) (xor (xor (d4 (b4 ^^^ a5)) (d4 (b5 ^^^ a5))) (xor (d4 (b6 ^^^ a5)) (d4 (b7 ^^^ a5))))))))) = false := by
  have ha := mobius4_sum h b0 b1 b2 b3; have hb := mobius4_sum h b4 b5 b6 b7
  bv_decide

theorem mob_d1_0_0 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0020#16 ^^^ a))) (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0420#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8020#16 ^^^ a))) (xor (d4 (0x8400#16 ^^^ a)) (d4 (0x8420#16 ^^^ a)))) = bit a 0 0 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_0_1 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0410#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8010#16 ^^^ a))) (xor (d4 (0x8400#16 ^^^ a)) (d4 (0x8410#16 ^^^ a)))) = bit a 0 1 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_0_2 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x0200#16 ^^^ a)) (d4 (0x0210#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8010#16 ^^^ a))) (xor (d4 (0x8200#16 ^^^ a)) (d4 (0x8210#16 ^^^ a)))) = bit a 0 2 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_0_3 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x0200#16 ^^^ a)) (d4 (0x0210#16 ^^^ a)))) (xor (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4010#16 ^^^ a))) (xor (d4 (0x4200#16 ^^^ a)) (d4 (0x4210#16 ^^^ a)))) = bit a 0 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_1_0 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0402#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8002#16 ^^^ a))) (xor (d4 (0x8400#16 ^^^ a)) (d4 (0x8402#16 ^^^ a)))) = bit a 1 0 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_1_1 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0401#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8001#16 ^^^ a))) (xor (d4 (0x8400#16 ^^^ a)) (d4 (0x8401#16 ^^^ a)))) = bit a 1 1 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_1_2 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0200#16 ^^^ a)) (d4 (0x0201#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8001#16 ^^^ a))) (xor (d4 (0x8200#16 ^^^ a)) (d4 (0x8201#16 ^^^ a)))) = bit a 1 2 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_1_3 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0200#16 ^^^ a)) (d4 (0x0201#16 ^^^ a)))) (xor (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4001#16 ^^^ a))) (xor (d4 (0x4200#16 ^^^ a)) (d4 (0x4201#16 ^^^ a)))) = bit a 1 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_2_0 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x0040#16 ^^^ a)) (d4 (0x0042#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8002#16 ^^^ a))) (xor (d4 (0x8040#16 ^^^ a)) (d4 (0x8042#16 ^^^ a)))) = bit a 2 0 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_2_1 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0040#16 ^^^ a)) (d4 (0x0041#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8001#16 ^^^ a))) (xor (d4 (0x8040#16 ^^^ a)) (d4 (0x8041#16 ^^^ a)))) = bit a 2 1 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_2_2 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0020#16 ^^^ a)) (d4 (0x0021#16 ^^^ a)))) (xor (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8001#16 ^^^ a))) (xor (d4 (0x8020#16 ^^^ a)) (d4 (0x8021#16 ^^^ a)))) = bit a 2 2 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_2_3 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0020#16 ^^^ a)) (d4 (0x0021#16 ^^^ a)))) (xor (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4001#16 ^^^ a))) (xor (d4 (0x4020#16 ^^^ a)) (d4 (0x4021#16 ^^^ a)))) = bit a 2 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_3_0 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x0040#16 ^^^ a)) (d4 (0x0042#16 ^^^ a)))) (xor (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0802#16 ^^^ a))) (xor (d4 (0x0840#16 ^^^ a)) (d4 (0x0842#16 ^^^ a)))) = bit a 3 0 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_3_1 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0040#16 ^^^ a)) (d4 (0x0041#16 ^^^ a)))) (xor (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0801#16 ^^^ a))) (xor (d4 (0x0840#16 ^^^ a)) (d4 (0x0841#16 ^^^ a)))) = bit a 3 1 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_3_2 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0020#16 ^^^ a)) (d4 (0x0021#16 ^^^ a)))) (xor (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0801#16 ^^^ a))) (xor (d4 (0x0820#16 ^^^ a)) (d4 (0x0821#16 ^^^ a)))) = bit a 3 2 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d1_3_3 (a : BitVec 16) : xor (xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0020#16 ^^^ a)) (d4 (0x0021#16 ^^^ a)))) (xor (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0401#16 ^^^ a))) (xor (d4 (0x0420#16 ^^^ a)) (d4 (0x0421#16 ^^^ a)))) = bit a 3 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_01_01 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0400#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8400#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 1) (bit a 1 0) (bit a 1 1) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_01_02 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0200#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8200#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 2) (bit a 1 0) (bit a 1 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_01_03 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0200#16 ^^^ a))) (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4200#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 3) (bit a 1 0) (bit a 1 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_01_12 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0100#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8100#16 ^^^ a))) = d2 (bit a 0 1) (bit a 0 2) (bit a 1 1) (bit a 1 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_01_13 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0100#16 ^^^ a))) (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4100#16 ^^^ a))) = d2 (bit a 0 1) (bit a 0 3) (bit a 1 1) (bit a 1 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_01_23 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0100#16 ^^^ a))) (xor (d4 (0x2000#16 ^^^ a)) (d4 (0x2100#16 ^^^ a))) = d2 (bit a 0 2) (bit a 0 3) (bit a 1 2) (bit a 1 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_02_01 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0040#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8040#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 1) (bit a 2 0) (bit a 2 1) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_02_02 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0020#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8020#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 2) (bit a 2 0) (bit a 2 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_02_03 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0020#16 ^^^ a))) (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4020#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 3) (bit a 2 0) (bit a 2 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_02_12 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8010#16 ^^^ a))) = d2 (bit a 0 1) (bit a 0 2) (bit a 2 1) (bit a 2 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_02_13 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4010#16 ^^^ a))) = d2 (bit a 0 1) (bit a 0 3) (bit a 2 1) (bit a 2 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_02_23 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x2000#16 ^^^ a)) (d4 (0x2010#16 ^^^ a))) = d2 (bit a 0 2) (bit a 0 3) (bit a 2 2) (bit a 2 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_03_01 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0040#16 ^^^ a))) (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0840#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 1) (bit a 3 0) (bit a 3 1) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_03_02 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0020#16 ^^^ a))) (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0820#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 2) (bit a 3 0) (bit a 3 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_03_03 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0020#16 ^^^ a))) (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0420#16 ^^^ a))) = d2 (bit a 0 0) (bit a 0 3) (bit a 3 0) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_03_12 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0810#16 ^^^ a))) = d2 (bit a 0 1) (bit a 0 2) (bit a 3 1) (bit a 3 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_03_13 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0410#16 ^^^ a))) = d2 (bit a 0 1) (bit a 0 3) (bit a 3 1) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_03_23 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a))) (xor (d4 (0x0200#16 ^^^ a)) (d4 (0x0210#16 ^^^ a))) = d2 (bit a 0 2) (bit a 0 3) (bit a 3 2) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_12_01 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0004#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8004#16 ^^^ a))) = d2 (bit a 1 0) (bit a 1 1) (bit a 2 0) (bit a 2 1) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_12_02 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8002#16 ^^^ a))) = d2 (bit a 1 0) (bit a 1 2) (bit a 2 0) (bit a 2 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_12_03 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4002#16 ^^^ a))) = d2 (bit a 1 0) (bit a 1 3) (bit a 2 0) (bit a 2 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_12_12 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x8000#16 ^^^ a)) (d4 (0x8001#16 ^^^ a))) = d2 (bit a 1 1) (bit a 1 2) (bit a 2 1) (bit a 2 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_12_13 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x4000#16 ^^^ a)) (d4 (0x4001#16 ^^^ a))) = d2 (bit a 1 1) (bit a 1 3) (bit a 2 1) (bit a 2 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_12_23 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x2000#16 ^^^ a)) (d4 (0x2001#16 ^^^ a))) = d2 (bit a 1 2) (bit a 1 3) (bit a 2 2) (bit a 2 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_13_01 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0004#16 ^^^ a))) (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0804#16 ^^^ a))) = d2 (bit a 1 0) (bit a 1 1) (bit a 3 0) (bit a 3 1) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_13_02 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0802#16 ^^^ a))) = d2 (bit a 1 0) (bit a 1 2) (bit a 3 0) (bit a 3 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_13_03 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0402#16 ^^^ a))) = d2 (bit a 1 0) (bit a 1 3) (bit a 3 0) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_13_12 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0800#16 ^^^ a)) (d4 (0x0801#16 ^^^ a))) = d2 (bit a 1 1) (bit a 1 2) (bit a 3 1) (bit a 3 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_13_13 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0400#16 ^^^ a)) (d4 (0x0401#16 ^^^ a))) = d2 (bit a 1 1) (bit a 1 3) (bit a 3 1) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_13_23 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0200#16 ^^^ a)) (d4 (0x0201#16 ^^^ a))) = d2 (bit a 1 2) (bit a 1 3) (bit a 3 2) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_23_01 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0004#16 ^^^ a))) (xor (d4 (0x0080#16 ^^^ a)) (d4 (0x0084#16 ^^^ a))) = d2 (bit a 2 0) (bit a 2 1) (bit a 3 0) (bit a 3 1) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_23_02 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x0080#16 ^^^ a)) (d4 (0x0082#16 ^^^ a))) = d2 (bit a 2 0) (bit a 2 2) (bit a 3 0) (bit a 3 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_23_03 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a))) (xor (d4 (0x0040#16 ^^^ a)) (d4 (0x0042#16 ^^^ a))) = d2 (bit a 2 0) (bit a 2 3) (bit a 3 0) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_23_12 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0080#16 ^^^ a)) (d4 (0x0081#16 ^^^ a))) = d2 (bit a 2 1) (bit a 2 2) (bit a 3 1) (bit a 3 2) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_23_13 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0040#16 ^^^ a)) (d4 (0x0041#16 ^^^ a))) = d2 (bit a 2 1) (bit a 2 3) (bit a 3 1) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d2_23_23 (a : BitVec 16) : xor (xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a))) (xor (d4 (0x0020#16 ^^^ a)) (d4 (0x0021#16 ^^^ a))) = d2 (bit a 2 2) (bit a 2 3) (bit a 3 2) (bit a 3 3) := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_012_012 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x8000#16 ^^^ a)) = d3 a 0 1 2 0 1 2 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_012_013 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x4000#16 ^^^ a)) = d3 a 0 1 2 0 1 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_012_023 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x2000#16 ^^^ a)) = d3 a 0 1 2 0 2 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_012_123 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x1000#16 ^^^ a)) = d3 a 0 1 2 1 2 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_013_012 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0800#16 ^^^ a)) = d3 a 0 1 3 0 1 2 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_013_013 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0400#16 ^^^ a)) = d3 a 0 1 3 0 1 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_013_023 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0200#16 ^^^ a)) = d3 a 0 1 3 0 2 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_013_123 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0100#16 ^^^ a)) = d3 a 0 1 3 1 2 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_023_012 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0080#16 ^^^ a)) = d3 a 0 2 3 0 1 2 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_023_013 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0040#16 ^^^ a)) = d3 a 0 2 3 0 1 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_023_023 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0020#16 ^^^ a)) = d3 a 0 2 3 0 2 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_023_123 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0010#16 ^^^ a)) = d3 a 0 2 3 1 2 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_123_012 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0008#16 ^^^ a)) = d3 a 1 2 3 0 1 2 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_123_013 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0004#16 ^^^ a)) = d3 a 1 2 3 0 1 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_123_023 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0002#16 ^^^ a)) = d3 a 1 2 3 0 2 3 := by unfold d4 d3 d2 bit; bv_decide
theorem mob_d3_123_123 (a : BitVec 16) : xor (d4 (0x0000#16 ^^^ a)) (d4 (0x0001#16 ^^^ a)) = d3 a 1 2 3 1 2 3 := by unfold d4 d3 d2 bit; bv_decide

theorem bv16_eq_of_bits (x y : BitVec 16)
    (h00 : bit x 0 0 = bit y 0 0)
    (h01 : bit x 0 1 = bit y 0 1)
    (h02 : bit x 0 2 = bit y 0 2)
    (h03 : bit x 0 3 = bit y 0 3)
    (h10 : bit x 1 0 = bit y 1 0)
    (h11 : bit x 1 1 = bit y 1 1)
    (h12 : bit x 1 2 = bit y 1 2)
    (h13 : bit x 1 3 = bit y 1 3)
    (h20 : bit x 2 0 = bit y 2 0)
    (h21 : bit x 2 1 = bit y 2 1)
    (h22 : bit x 2 2 = bit y 2 2)
    (h23 : bit x 2 3 = bit y 2 3)
    (h30 : bit x 3 0 = bit y 3 0)
    (h31 : bit x 3 1 = bit y 3 1)
    (h32 : bit x 3 2 = bit y 3 2)
    (h33 : bit x 3 3 = bit y 3 3)
    : x = y := by unfold bit at *; bv_decide

theorem t6_implies_valid {a2 a3 a4 a5 : BitVec 16} (h : is_t6_witness Z4 I4 a2 a3 a4 a5) :
    valid_m4_t6 a2 a3 a4 = true := by
  have hb_0_0 : bit a5 0 0 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 0 := by
    have hs := mobius8_sum h 0x0000#16 0x0020#16 0x0400#16 0x0420#16 0x8000#16 0x8020#16 0x8400#16 0x8420#16
    simp only [mob_d1_0_0] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_0_1 : bit a5 0 1 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 := by
    have hs := mobius8_sum h 0x0000#16 0x0010#16 0x0400#16 0x0410#16 0x8000#16 0x8010#16 0x8400#16 0x8410#16
    simp only [mob_d1_0_1] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_0_2 : bit a5 0 2 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 := by
    have hs := mobius8_sum h 0x0000#16 0x0010#16 0x0200#16 0x0210#16 0x8000#16 0x8010#16 0x8200#16 0x8210#16
    simp only [mob_d1_0_2] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_0_3 : bit a5 0 3 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 3 := by
    have hs := mobius8_sum h 0x0000#16 0x0010#16 0x0200#16 0x0210#16 0x4000#16 0x4010#16 0x4200#16 0x4210#16
    simp only [mob_d1_0_3] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_1_0 : bit a5 1 0 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 0 := by
    have hs := mobius8_sum h 0x0000#16 0x0002#16 0x0400#16 0x0402#16 0x8000#16 0x8002#16 0x8400#16 0x8402#16
    simp only [mob_d1_1_0] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_1_1 : bit a5 1 1 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 1 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0400#16 0x0401#16 0x8000#16 0x8001#16 0x8400#16 0x8401#16
    simp only [mob_d1_1_1] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_1_2 : bit a5 1 2 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0200#16 0x0201#16 0x8000#16 0x8001#16 0x8200#16 0x8201#16
    simp only [mob_d1_1_2] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_1_3 : bit a5 1 3 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 3 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0200#16 0x0201#16 0x4000#16 0x4001#16 0x4200#16 0x4201#16
    simp only [mob_d1_1_3] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_2_0 : bit a5 2 0 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 0 := by
    have hs := mobius8_sum h 0x0000#16 0x0002#16 0x0040#16 0x0042#16 0x8000#16 0x8002#16 0x8040#16 0x8042#16
    simp only [mob_d1_2_0] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_2_1 : bit a5 2 1 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 1 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0040#16 0x0041#16 0x8000#16 0x8001#16 0x8040#16 0x8041#16
    simp only [mob_d1_2_1] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_2_2 : bit a5 2 2 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 2 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0020#16 0x0021#16 0x8000#16 0x8001#16 0x8020#16 0x8021#16
    simp only [mob_d1_2_2] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_2_3 : bit a5 2 3 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 3 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0020#16 0x0021#16 0x4000#16 0x4001#16 0x4020#16 0x4021#16
    simp only [mob_d1_2_3] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_3_0 : bit a5 3 0 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 3 0 := by
    have hs := mobius8_sum h 0x0000#16 0x0002#16 0x0040#16 0x0042#16 0x0800#16 0x0802#16 0x0840#16 0x0842#16
    simp only [mob_d1_3_0] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_3_1 : bit a5 3 1 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 3 1 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0040#16 0x0041#16 0x0800#16 0x0801#16 0x0840#16 0x0841#16
    simp only [mob_d1_3_1] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_3_2 : bit a5 3 2 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 3 2 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0020#16 0x0021#16 0x0800#16 0x0801#16 0x0820#16 0x0821#16
    simp only [mob_d1_3_2] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have hb_3_3 : bit a5 3 3 = bit (I4 ^^^ a2 ^^^ a3 ^^^ a4) 3 3 := by
    have hs := mobius8_sum h 0x0000#16 0x0001#16 0x0020#16 0x0021#16 0x0400#16 0x0401#16 0x0420#16 0x0421#16
    simp only [mob_d1_3_3] at hs
    unfold Z4 I4 bit at hs; unfold I4 bit; bv_decide
  have ha5 : a5 = I4 ^^^ a2 ^^^ a3 ^^^ a4 := bv16_eq_of_bits a5 (I4 ^^^ a2 ^^^ a3 ^^^ a4) hb_0_0 hb_0_1 hb_0_2 hb_0_3 hb_1_0 hb_1_1 hb_1_2 hb_1_3 hb_2_0 hb_2_1 hb_2_2 hb_2_3 hb_3_0 hb_3_1 hb_3_2 hb_3_3
  subst ha5
  have hd4 : (xor (d4 I4) (xor (d4 a2) (xor (d4 a3) (xor (d4 a4) (d4 (I4 ^^^ a2 ^^^ a3 ^^^ a4))))) == true) = true := by
    have h0 := h Z4; unfold sum6 at h0
    have xz : forall x : BitVec 16, Z4 ^^^ x = x := by intro x; unfold Z4; bv_decide
    rw [xz Z4, xz I4, xz a2, xz a3, xz a4, xz (I4 ^^^ a2 ^^^ a3 ^^^ a4), det4_zero] at h0
    simpa using h0
  have hm2_01_01 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 0 1 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0400#16 0x8000#16 0x8400#16
    simp only [mob_d2_01_01] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 1) (bit Z4 1 0) (bit Z4 1 1) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_01_02 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 0 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0200#16 0x8000#16 0x8200#16
    simp only [mob_d2_01_02] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 2) (bit Z4 1 0) (bit Z4 1 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_01_03 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 0 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0200#16 0x4000#16 0x4200#16
    simp only [mob_d2_01_03] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 3) (bit Z4 1 0) (bit Z4 1 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_01_12 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 1 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0100#16 0x8000#16 0x8100#16
    simp only [mob_d2_01_12] at hs
    have hz0 : d2 (bit Z4 0 1) (bit Z4 0 2) (bit Z4 1 1) (bit Z4 1 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_01_13 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 1 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0100#16 0x4000#16 0x4100#16
    simp only [mob_d2_01_13] at hs
    have hz0 : d2 (bit Z4 0 1) (bit Z4 0 3) (bit Z4 1 1) (bit Z4 1 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_01_23 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 2 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0100#16 0x2000#16 0x2100#16
    simp only [mob_d2_01_23] at hs
    have hz0 : d2 (bit Z4 0 2) (bit Z4 0 3) (bit Z4 1 2) (bit Z4 1 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_02_01 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 0 1 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0040#16 0x8000#16 0x8040#16
    simp only [mob_d2_02_01] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 1) (bit Z4 2 0) (bit Z4 2 1) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_02_02 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 0 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0020#16 0x8000#16 0x8020#16
    simp only [mob_d2_02_02] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 2) (bit Z4 2 0) (bit Z4 2 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_02_03 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 0 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0020#16 0x4000#16 0x4020#16
    simp only [mob_d2_02_03] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 3) (bit Z4 2 0) (bit Z4 2 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_02_12 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 1 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0010#16 0x8000#16 0x8010#16
    simp only [mob_d2_02_12] at hs
    have hz0 : d2 (bit Z4 0 1) (bit Z4 0 2) (bit Z4 2 1) (bit Z4 2 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_02_13 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 1 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0010#16 0x4000#16 0x4010#16
    simp only [mob_d2_02_13] at hs
    have hz0 : d2 (bit Z4 0 1) (bit Z4 0 3) (bit Z4 2 1) (bit Z4 2 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_02_23 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 2 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0010#16 0x2000#16 0x2010#16
    simp only [mob_d2_02_23] at hs
    have hz0 : d2 (bit Z4 0 2) (bit Z4 0 3) (bit Z4 2 2) (bit Z4 2 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_03_01 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 3 0 1 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0040#16 0x0800#16 0x0840#16
    simp only [mob_d2_03_01] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 1) (bit Z4 3 0) (bit Z4 3 1) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_03_02 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 3 0 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0020#16 0x0800#16 0x0820#16
    simp only [mob_d2_03_02] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 2) (bit Z4 3 0) (bit Z4 3 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_03_03 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 3 0 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0020#16 0x0400#16 0x0420#16
    simp only [mob_d2_03_03] at hs
    have hz0 : d2 (bit Z4 0 0) (bit Z4 0 3) (bit Z4 3 0) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_03_12 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 3 1 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0010#16 0x0800#16 0x0810#16
    simp only [mob_d2_03_12] at hs
    have hz0 : d2 (bit Z4 0 1) (bit Z4 0 2) (bit Z4 3 1) (bit Z4 3 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_03_13 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 3 1 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0010#16 0x0400#16 0x0410#16
    simp only [mob_d2_03_13] at hs
    have hz0 : d2 (bit Z4 0 1) (bit Z4 0 3) (bit Z4 3 1) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_03_23 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 3 2 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0010#16 0x0200#16 0x0210#16
    simp only [mob_d2_03_23] at hs
    have hz0 : d2 (bit Z4 0 2) (bit Z4 0 3) (bit Z4 3 2) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_12_01 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 0 1 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0004#16 0x8000#16 0x8004#16
    simp only [mob_d2_12_01] at hs
    have hz0 : d2 (bit Z4 1 0) (bit Z4 1 1) (bit Z4 2 0) (bit Z4 2 1) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_12_02 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 0 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0002#16 0x8000#16 0x8002#16
    simp only [mob_d2_12_02] at hs
    have hz0 : d2 (bit Z4 1 0) (bit Z4 1 2) (bit Z4 2 0) (bit Z4 2 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_12_03 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 0 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0002#16 0x4000#16 0x4002#16
    simp only [mob_d2_12_03] at hs
    have hz0 : d2 (bit Z4 1 0) (bit Z4 1 3) (bit Z4 2 0) (bit Z4 2 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_12_12 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 1 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x8000#16 0x8001#16
    simp only [mob_d2_12_12] at hs
    have hz0 : d2 (bit Z4 1 1) (bit Z4 1 2) (bit Z4 2 1) (bit Z4 2 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_12_13 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 1 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x4000#16 0x4001#16
    simp only [mob_d2_12_13] at hs
    have hz0 : d2 (bit Z4 1 1) (bit Z4 1 3) (bit Z4 2 1) (bit Z4 2 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_12_23 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 2 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x2000#16 0x2001#16
    simp only [mob_d2_12_23] at hs
    have hz0 : d2 (bit Z4 1 2) (bit Z4 1 3) (bit Z4 2 2) (bit Z4 2 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_13_01 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 3 0 1 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0004#16 0x0800#16 0x0804#16
    simp only [mob_d2_13_01] at hs
    have hz0 : d2 (bit Z4 1 0) (bit Z4 1 1) (bit Z4 3 0) (bit Z4 3 1) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_13_02 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 3 0 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0002#16 0x0800#16 0x0802#16
    simp only [mob_d2_13_02] at hs
    have hz0 : d2 (bit Z4 1 0) (bit Z4 1 2) (bit Z4 3 0) (bit Z4 3 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_13_03 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 3 0 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0002#16 0x0400#16 0x0402#16
    simp only [mob_d2_13_03] at hs
    have hz0 : d2 (bit Z4 1 0) (bit Z4 1 3) (bit Z4 3 0) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_13_12 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 3 1 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x0800#16 0x0801#16
    simp only [mob_d2_13_12] at hs
    have hz0 : d2 (bit Z4 1 1) (bit Z4 1 2) (bit Z4 3 1) (bit Z4 3 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_13_13 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 3 1 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x0400#16 0x0401#16
    simp only [mob_d2_13_13] at hs
    have hz0 : d2 (bit Z4 1 1) (bit Z4 1 3) (bit Z4 3 1) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_13_23 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 3 2 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x0200#16 0x0201#16
    simp only [mob_d2_13_23] at hs
    have hz0 : d2 (bit Z4 1 2) (bit Z4 1 3) (bit Z4 3 2) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_23_01 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 3 0 1 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0004#16 0x0080#16 0x0084#16
    simp only [mob_d2_23_01] at hs
    have hz0 : d2 (bit Z4 2 0) (bit Z4 2 1) (bit Z4 3 0) (bit Z4 3 1) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_23_02 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 3 0 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0002#16 0x0080#16 0x0082#16
    simp only [mob_d2_23_02] at hs
    have hz0 : d2 (bit Z4 2 0) (bit Z4 2 2) (bit Z4 3 0) (bit Z4 3 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_23_03 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 3 0 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0002#16 0x0040#16 0x0042#16
    simp only [mob_d2_23_03] at hs
    have hz0 : d2 (bit Z4 2 0) (bit Z4 2 3) (bit Z4 3 0) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_23_12 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 3 1 2 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x0080#16 0x0081#16
    simp only [mob_d2_23_12] at hs
    have hz0 : d2 (bit Z4 2 1) (bit Z4 2 2) (bit Z4 3 1) (bit Z4 3 2) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_23_13 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 3 1 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x0040#16 0x0041#16
    simp only [mob_d2_23_13] at hs
    have hz0 : d2 (bit Z4 2 1) (bit Z4 2 3) (bit Z4 3 1) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm2_23_23 : m2_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 2 3 2 3 = true := by
    have hs := mobius4_sum h 0x0000#16 0x0001#16 0x0020#16 0x0021#16
    simp only [mob_d2_23_23] at hs
    have hz0 : d2 (bit Z4 2 2) (bit Z4 2 3) (bit Z4 3 2) (bit Z4 3 3) = false := by decide
    rw [hz0] at hs; unfold m2_eq; simpa using hs
  have hm3_012_012 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 2 0 1 2 = true := by
    have hs := mobius2_sum h 0x0000#16 0x8000#16
    simp only [mob_d3_012_012] at hs
    have hz0 : d3 Z4 0 1 2 0 1 2 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_012_013 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 2 0 1 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x4000#16
    simp only [mob_d3_012_013] at hs
    have hz0 : d3 Z4 0 1 2 0 1 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_012_023 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 2 0 2 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x2000#16
    simp only [mob_d3_012_023] at hs
    have hz0 : d3 Z4 0 1 2 0 2 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_012_123 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 2 1 2 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x1000#16
    simp only [mob_d3_012_123] at hs
    have hz0 : d3 Z4 0 1 2 1 2 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_013_012 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 3 0 1 2 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0800#16
    simp only [mob_d3_013_012] at hs
    have hz0 : d3 Z4 0 1 3 0 1 2 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_013_013 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 3 0 1 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0400#16
    simp only [mob_d3_013_013] at hs
    have hz0 : d3 Z4 0 1 3 0 1 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_013_023 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 3 0 2 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0200#16
    simp only [mob_d3_013_023] at hs
    have hz0 : d3 Z4 0 1 3 0 2 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_013_123 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 1 3 1 2 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0100#16
    simp only [mob_d3_013_123] at hs
    have hz0 : d3 Z4 0 1 3 1 2 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_023_012 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 3 0 1 2 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0080#16
    simp only [mob_d3_023_012] at hs
    have hz0 : d3 Z4 0 2 3 0 1 2 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_023_013 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 3 0 1 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0040#16
    simp only [mob_d3_023_013] at hs
    have hz0 : d3 Z4 0 2 3 0 1 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_023_023 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 3 0 2 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0020#16
    simp only [mob_d3_023_023] at hs
    have hz0 : d3 Z4 0 2 3 0 2 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_023_123 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 0 2 3 1 2 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0010#16
    simp only [mob_d3_023_123] at hs
    have hz0 : d3 Z4 0 2 3 1 2 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_123_012 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 3 0 1 2 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0008#16
    simp only [mob_d3_123_012] at hs
    have hz0 : d3 Z4 1 2 3 0 1 2 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_123_013 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 3 0 1 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0004#16
    simp only [mob_d3_123_013] at hs
    have hz0 : d3 Z4 1 2 3 0 1 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_123_023 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 3 0 2 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0002#16
    simp only [mob_d3_123_023] at hs
    have hz0 : d3 Z4 1 2 3 0 2 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  have hm3_123_123 : m3_eq a2 a3 a4 (I4 ^^^ a2 ^^^ a3 ^^^ a4) 1 2 3 1 2 3 = true := by
    have hs := mobius2_sum h 0x0000#16 0x0001#16
    simp only [mob_d3_123_123] at hs
    have hz0 : d3 Z4 1 2 3 1 2 3 = false := by decide
    rw [hz0] at hs; unfold m3_eq; simpa using hs
  unfold valid_m4_t6
  simp only [hd4, hm2_01_01, hm2_01_02, hm2_01_03, hm2_01_12, hm2_01_13, hm2_01_23, hm2_02_01, hm2_02_02, hm2_02_03, hm2_02_12, hm2_02_13, hm2_02_23, hm2_03_01, hm2_03_02, hm2_03_03, hm2_03_12, hm2_03_13, hm2_03_23, hm2_12_01, hm2_12_02, hm2_12_03, hm2_12_12, hm2_12_13, hm2_12_23, hm2_13_01, hm2_13_02, hm2_13_03, hm2_13_12, hm2_13_13, hm2_13_23, hm2_23_01, hm2_23_02, hm2_23_03, hm2_23_12, hm2_23_13, hm2_23_23, hm3_012_012, hm3_012_013, hm3_012_023, hm3_012_123, hm3_013_012, hm3_013_013, hm3_013_023, hm3_013_123, hm3_023_012, hm3_023_013, hm3_023_023, hm3_023_123, hm3_123_012, hm3_123_013, hm3_123_023, hm3_123_123, Bool.and_self]

-- 4. Deterministic Krylov basis normalizer covering ALL 65,536 matrices in M_4(F_2)
def cols4 (c0 c1 c2 c3 : BitVec 4) : BitVec 16 :=
  pack16 (c0.getLsbD 0) (c1.getLsbD 0) (c2.getLsbD 0) (c3.getLsbD 0) (c0.getLsbD 1) (c1.getLsbD 1) (c2.getLsbD 1) (c3.getLsbD 1) (c0.getLsbD 2) (c1.getLsbD 2) (c2.getLsbD 2) (c3.getLsbD 2) (c0.getLsbD 3) (c1.getLsbD 3) (c2.getLsbD 3) (c3.getLsbD 3)

def krylovTier1 (m : BitVec 16) : BitVec 16 :=
  (let v1 := mv4 m 1#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 1#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 2#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 2#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 3#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 3#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 4#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 4#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 5#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 5#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 6#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 6#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 7#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 7#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 8#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 8#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 9#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 9#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 10#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 10#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 11#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 11#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 12#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 12#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 13#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 13#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 14#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 14#4 v1 v2 v3; if d4 p then p else (let v1 := mv4 m 15#4; let v2 := mv4 m v1; let v3 := mv4 m v2; let p := cols4 15#4 v1 v2 v3; if d4 p then p else 0#16)))))))))))))))

def krylovTier2 (m : BitVec 16) : BitVec 16 :=
  let vh := (let v1 := mv4 m 1#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 1#4 && v2 != 0#4 && v2 != 1#4 && v2 != v1 && v2 != (1#4 ^^^ v1) then 1#4 else (let v1 := mv4 m 2#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 2#4 && v2 != 0#4 && v2 != 2#4 && v2 != v1 && v2 != (2#4 ^^^ v1) then 2#4 else (let v1 := mv4 m 3#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 3#4 && v2 != 0#4 && v2 != 3#4 && v2 != v1 && v2 != (3#4 ^^^ v1) then 3#4 else (let v1 := mv4 m 4#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 4#4 && v2 != 0#4 && v2 != 4#4 && v2 != v1 && v2 != (4#4 ^^^ v1) then 4#4 else (let v1 := mv4 m 5#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 5#4 && v2 != 0#4 && v2 != 5#4 && v2 != v1 && v2 != (5#4 ^^^ v1) then 5#4 else (let v1 := mv4 m 6#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 6#4 && v2 != 0#4 && v2 != 6#4 && v2 != v1 && v2 != (6#4 ^^^ v1) then 6#4 else (let v1 := mv4 m 7#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 7#4 && v2 != 0#4 && v2 != 7#4 && v2 != v1 && v2 != (7#4 ^^^ v1) then 7#4 else (let v1 := mv4 m 8#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 8#4 && v2 != 0#4 && v2 != 8#4 && v2 != v1 && v2 != (8#4 ^^^ v1) then 8#4 else (let v1 := mv4 m 9#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 9#4 && v2 != 0#4 && v2 != 9#4 && v2 != v1 && v2 != (9#4 ^^^ v1) then 9#4 else (let v1 := mv4 m 10#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 10#4 && v2 != 0#4 && v2 != 10#4 && v2 != v1 && v2 != (10#4 ^^^ v1) then 10#4 else (let v1 := mv4 m 11#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 11#4 && v2 != 0#4 && v2 != 11#4 && v2 != v1 && v2 != (11#4 ^^^ v1) then 11#4 else (let v1 := mv4 m 12#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 12#4 && v2 != 0#4 && v2 != 12#4 && v2 != v1 && v2 != (12#4 ^^^ v1) then 12#4 else (let v1 := mv4 m 13#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 13#4 && v2 != 0#4 && v2 != 13#4 && v2 != v1 && v2 != (13#4 ^^^ v1) then 13#4 else (let v1 := mv4 m 14#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 14#4 && v2 != 0#4 && v2 != 14#4 && v2 != v1 && v2 != (14#4 ^^^ v1) then 14#4 else (let v1 := mv4 m 15#4; let v2 := mv4 m v1; if v1 != 0#4 && v1 != 15#4 && v2 != 0#4 && v2 != 15#4 && v2 != v1 && v2 != (15#4 ^^^ v1) then 15#4 else 0#4)))))))))))))))
  if vh == 0#4 then 0#16 else
    let v1 := mv4 m vh; let v2 := mv4 m v1
    let p1 := cols4 vh v1 v2 1#4; let p2 := cols4 vh v1 v2 2#4
    let p4 := cols4 vh v1 v2 4#4; let p8 := cols4 vh v1 v2 8#4
    if d4 p1 then p1 else if d4 p2 then p2 else if d4 p4 then p4 else p8

def krylovTier3 (m : BitVec 16) : BitVec 16 :=
  let vh := (let v1 := mv4 m 1#4; if v1 != 0#4 && v1 != 1#4 then 1#4 else (let v1 := mv4 m 2#4; if v1 != 0#4 && v1 != 2#4 then 2#4 else (let v1 := mv4 m 3#4; if v1 != 0#4 && v1 != 3#4 then 3#4 else (let v1 := mv4 m 4#4; if v1 != 0#4 && v1 != 4#4 then 4#4 else (let v1 := mv4 m 5#4; if v1 != 0#4 && v1 != 5#4 then 5#4 else (let v1 := mv4 m 6#4; if v1 != 0#4 && v1 != 6#4 then 6#4 else (let v1 := mv4 m 7#4; if v1 != 0#4 && v1 != 7#4 then 7#4 else (let v1 := mv4 m 8#4; if v1 != 0#4 && v1 != 8#4 then 8#4 else (let v1 := mv4 m 9#4; if v1 != 0#4 && v1 != 9#4 then 9#4 else (let v1 := mv4 m 10#4; if v1 != 0#4 && v1 != 10#4 then 10#4 else (let v1 := mv4 m 11#4; if v1 != 0#4 && v1 != 11#4 then 11#4 else (let v1 := mv4 m 12#4; if v1 != 0#4 && v1 != 12#4 then 12#4 else (let v1 := mv4 m 13#4; if v1 != 0#4 && v1 != 13#4 then 13#4 else (let v1 := mv4 m 14#4; if v1 != 0#4 && v1 != 14#4 then 14#4 else (let v1 := mv4 m 15#4; if v1 != 0#4 && v1 != 15#4 then 15#4 else 0#4)))))))))))))))
  if vh == 0#4 then I4 else
    let v1 := mv4 m vh
    let q1 := cols4 vh v1 1#4 (mv4 m 1#4); let q2 := cols4 vh v1 2#4 (mv4 m 2#4)
    let q4 := cols4 vh v1 4#4 (mv4 m 4#4); let q8 := cols4 vh v1 8#4 (mv4 m 8#4)
    let r1 := cols4 vh v1 1#4 2#4; let r2 := cols4 vh v1 1#4 4#4; let r3 := cols4 vh v1 1#4 8#4
    let r4 := cols4 vh v1 2#4 4#4; let r5 := cols4 vh v1 2#4 8#4; let r6 := cols4 vh v1 4#4 8#4
    if d4 q1 then q1 else if d4 q2 then q2 else if d4 q4 then q4 else if d4 q8 then q8
    else if d4 r1 then r1 else if d4 r2 then r2 else if d4 r3 then r3
    else if d4 r4 then r4 else if d4 r5 then r5 else r6

def krylovP (m : BitVec 16) : BitVec 16 :=
  let p1 := krylovTier1 m
  if p1 != 0#16 then p1 else
    let p2 := krylovTier2 m
    if p2 != 0#16 then p2 else krylovTier3 m

def isCanon (c : BitVec 16) : Bool :=
  (c == 0x0000#16) || (c == 0x0010#16) || (c == 0x0030#16) || (c == 0x0050#16) || (c == 0x0070#16) || (c == 0x0090#16) ||
  (c == 0x00b0#16) || (c == 0x00d0#16) || (c == 0x00f0#16) || (c == 0x0210#16) || (c == 0x0250#16) || (c == 0x0290#16) ||
  (c == 0x02d0#16) || (c == 0x0430#16) || (c == 0x0474#16) || (c == 0x04b0#16) || (c == 0x04f4#16) || (c == 0x0610#16) ||
  (c == 0x0650#16) || (c == 0x0690#16) || (c == 0x06d0#16) || (c == 0x0a10#16) || (c == 0x0a50#16) || (c == 0x0a90#16) ||
  (c == 0x0ad0#16) || (c == 0x0e10#16) || (c == 0x0e50#16) || (c == 0x0e90#16) || (c == 0x0ed0#16) || (c == 0x4010#16) ||
  (c == 0x4210#16) || (c == 0x4218#16) || (c == 0x4290#16) || (c == 0x4298#16) || (c == 0x4812#16) || (c == 0x4a10#16) ||
  (c == 0x4a18#16) || (c == 0x4a90#16) || (c == 0x4a98#16) || (c == 0x8030#16) || (c == 0x8070#16) || (c == 0x80b8#16) ||
  (c == 0x80f8#16) || (c == 0x8214#16) || (c == 0x8250#16) || (c == 0x829c#16) || (c == 0x82d8#16) || (c == 0x8412#16) ||
  (c == 0x8421#16) || (c == 0x8430#16) || (c == 0x8456#16) || (c == 0x8474#16) || (c == 0x849a#16) || (c == 0x84b8#16) ||
  (c == 0x84de#16) || (c == 0x84fc#16) || (c == 0x8610#16) || (c == 0x8654#16) || (c == 0x8698#16) || (c == 0x86dc#16) ||
  (c == 0x8a1c#16) || (c == 0x8a58#16) || (c == 0x8a94#16) || (c == 0x8ad0#16) || (c == 0x8e18#16) || (c == 0x8e5c#16) ||
  (c == 0x8e90#16) || (c == 0x8ed4#16) || (c == 0xc030#16) || (c == 0xc210#16) || (c == 0xc218#16) || (c == 0xc290#16) ||
  (c == 0xc298#16) || (c == 0xc832#16) || (c == 0xca10#16) || (c == 0xca18#16) || (c == 0xca90#16) || (c == 0xca98#16)

theorem krylov_det_ok (m : BitVec 16) : d4 (krylovP m) = true := by
  unfold krylovP krylovTier1 krylovTier2 krylovTier3 I4 cols4 mv4 pack16 d4 d3 d2 bit; bv_decide
theorem krylov_in_canon_step (m p mp ip c : BitVec 16)
    (h1 : p = krylovP m) (h2 : mp = mm4 m p) (h3 : ip = inv4 p) (h4 : c = mm4 ip mp) :
    isCanon c = true := by
  unfold krylovP krylovTier1 krylovTier2 krylovTier3 I4 cols4 mv4 pack16 d4 d3 d2 bit at h1
  unfold mm4 mmEntry pack16 bit at h2 h4
  unfold inv4 d3 d2 pack16 bit at h3
  unfold isCanon
  bv_decide
theorem krylov_in_canon (m : BitVec 16) : isCanon (conj4 (krylovP m) m) = true := by
  unfold conj4
  exact krylov_in_canon_step m (krylovP m) (mm4 m (krylovP m)) (inv4 (krylovP m)) (mm4 (inv4 (krylovP m)) (mm4 m (krylovP m))) rfl rfl rfl rfl

-- 5. All 78 LRAT kernel-verified bv_decide refutations (32 free bits each)
theorem unsat_c_0000 (a3 a4 : BitVec 16) : valid_m4_t6 0x0000#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0010 (a3 a4 : BitVec 16) : valid_m4_t6 0x0010#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0030 (a3 a4 : BitVec 16) : valid_m4_t6 0x0030#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0050 (a3 a4 : BitVec 16) : valid_m4_t6 0x0050#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0070 (a3 a4 : BitVec 16) : valid_m4_t6 0x0070#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0090 (a3 a4 : BitVec 16) : valid_m4_t6 0x0090#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_00b0 (a3 a4 : BitVec 16) : valid_m4_t6 0x00b0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_00d0 (a3 a4 : BitVec 16) : valid_m4_t6 0x00d0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_00f0 (a3 a4 : BitVec 16) : valid_m4_t6 0x00f0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0210 (a3 a4 : BitVec 16) : valid_m4_t6 0x0210#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0250 (a3 a4 : BitVec 16) : valid_m4_t6 0x0250#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0290 (a3 a4 : BitVec 16) : valid_m4_t6 0x0290#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_02d0 (a3 a4 : BitVec 16) : valid_m4_t6 0x02d0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0430 (a3 a4 : BitVec 16) : valid_m4_t6 0x0430#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0474 (a3 a4 : BitVec 16) : valid_m4_t6 0x0474#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_04b0 (a3 a4 : BitVec 16) : valid_m4_t6 0x04b0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_04f4 (a3 a4 : BitVec 16) : valid_m4_t6 0x04f4#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0610 (a3 a4 : BitVec 16) : valid_m4_t6 0x0610#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0650 (a3 a4 : BitVec 16) : valid_m4_t6 0x0650#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0690 (a3 a4 : BitVec 16) : valid_m4_t6 0x0690#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_06d0 (a3 a4 : BitVec 16) : valid_m4_t6 0x06d0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0a10 (a3 a4 : BitVec 16) : valid_m4_t6 0x0a10#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0a50 (a3 a4 : BitVec 16) : valid_m4_t6 0x0a50#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0a90 (a3 a4 : BitVec 16) : valid_m4_t6 0x0a90#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0ad0 (a3 a4 : BitVec 16) : valid_m4_t6 0x0ad0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0e10 (a3 a4 : BitVec 16) : valid_m4_t6 0x0e10#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0e50 (a3 a4 : BitVec 16) : valid_m4_t6 0x0e50#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0e90 (a3 a4 : BitVec 16) : valid_m4_t6 0x0e90#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_0ed0 (a3 a4 : BitVec 16) : valid_m4_t6 0x0ed0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4010 (a3 a4 : BitVec 16) : valid_m4_t6 0x4010#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4210 (a3 a4 : BitVec 16) : valid_m4_t6 0x4210#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4218 (a3 a4 : BitVec 16) : valid_m4_t6 0x4218#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4290 (a3 a4 : BitVec 16) : valid_m4_t6 0x4290#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4298 (a3 a4 : BitVec 16) : valid_m4_t6 0x4298#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4812 (a3 a4 : BitVec 16) : valid_m4_t6 0x4812#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4a10 (a3 a4 : BitVec 16) : valid_m4_t6 0x4a10#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4a18 (a3 a4 : BitVec 16) : valid_m4_t6 0x4a18#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4a90 (a3 a4 : BitVec 16) : valid_m4_t6 0x4a90#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_4a98 (a3 a4 : BitVec 16) : valid_m4_t6 0x4a98#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8030 (a3 a4 : BitVec 16) : valid_m4_t6 0x8030#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8070 (a3 a4 : BitVec 16) : valid_m4_t6 0x8070#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_80b8 (a3 a4 : BitVec 16) : valid_m4_t6 0x80b8#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_80f8 (a3 a4 : BitVec 16) : valid_m4_t6 0x80f8#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8214 (a3 a4 : BitVec 16) : valid_m4_t6 0x8214#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8250 (a3 a4 : BitVec 16) : valid_m4_t6 0x8250#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_829c (a3 a4 : BitVec 16) : valid_m4_t6 0x829c#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_82d8 (a3 a4 : BitVec 16) : valid_m4_t6 0x82d8#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8412 (a3 a4 : BitVec 16) : valid_m4_t6 0x8412#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8421 (a3 a4 : BitVec 16) : valid_m4_t6 0x8421#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8430 (a3 a4 : BitVec 16) : valid_m4_t6 0x8430#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8456 (a3 a4 : BitVec 16) : valid_m4_t6 0x8456#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8474 (a3 a4 : BitVec 16) : valid_m4_t6 0x8474#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_849a (a3 a4 : BitVec 16) : valid_m4_t6 0x849a#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_84b8 (a3 a4 : BitVec 16) : valid_m4_t6 0x84b8#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_84de (a3 a4 : BitVec 16) : valid_m4_t6 0x84de#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_84fc (a3 a4 : BitVec 16) : valid_m4_t6 0x84fc#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8610 (a3 a4 : BitVec 16) : valid_m4_t6 0x8610#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8654 (a3 a4 : BitVec 16) : valid_m4_t6 0x8654#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8698 (a3 a4 : BitVec 16) : valid_m4_t6 0x8698#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_86dc (a3 a4 : BitVec 16) : valid_m4_t6 0x86dc#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8a1c (a3 a4 : BitVec 16) : valid_m4_t6 0x8a1c#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8a58 (a3 a4 : BitVec 16) : valid_m4_t6 0x8a58#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8a94 (a3 a4 : BitVec 16) : valid_m4_t6 0x8a94#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8ad0 (a3 a4 : BitVec 16) : valid_m4_t6 0x8ad0#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8e18 (a3 a4 : BitVec 16) : valid_m4_t6 0x8e18#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8e5c (a3 a4 : BitVec 16) : valid_m4_t6 0x8e5c#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8e90 (a3 a4 : BitVec 16) : valid_m4_t6 0x8e90#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_8ed4 (a3 a4 : BitVec 16) : valid_m4_t6 0x8ed4#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_c030 (a3 a4 : BitVec 16) : valid_m4_t6 0xc030#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_c210 (a3 a4 : BitVec 16) : valid_m4_t6 0xc210#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_c218 (a3 a4 : BitVec 16) : valid_m4_t6 0xc218#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_c290 (a3 a4 : BitVec 16) : valid_m4_t6 0xc290#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_c298 (a3 a4 : BitVec 16) : valid_m4_t6 0xc298#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_c832 (a3 a4 : BitVec 16) : valid_m4_t6 0xc832#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_ca10 (a3 a4 : BitVec 16) : valid_m4_t6 0xca10#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_ca18 (a3 a4 : BitVec 16) : valid_m4_t6 0xca18#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_ca90 (a3 a4 : BitVec 16) : valid_m4_t6 0xca90#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide
theorem unsat_c_ca98 (a3 a4 : BitVec 16) : valid_m4_t6 0xca98#16 a3 a4 = false := by
  unfold valid_m4_t6 m2_eq m3_eq I4 d4 d3 d2 bit; bv_decide

theorem unsat_of_isCanon {c a3 a4 : BitVec 16} (hc : isCanon c = true) : valid_m4_t6 c a3 a4 = false := by
  unfold isCanon at hc
  simp only [Bool.or_eq_true, beq_iff_eq, or_assoc] at hc
  rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  . exact unsat_c_0000 a3 a4
  . exact unsat_c_0010 a3 a4
  . exact unsat_c_0030 a3 a4
  . exact unsat_c_0050 a3 a4
  . exact unsat_c_0070 a3 a4
  . exact unsat_c_0090 a3 a4
  . exact unsat_c_00b0 a3 a4
  . exact unsat_c_00d0 a3 a4
  . exact unsat_c_00f0 a3 a4
  . exact unsat_c_0210 a3 a4
  . exact unsat_c_0250 a3 a4
  . exact unsat_c_0290 a3 a4
  . exact unsat_c_02d0 a3 a4
  . exact unsat_c_0430 a3 a4
  . exact unsat_c_0474 a3 a4
  . exact unsat_c_04b0 a3 a4
  . exact unsat_c_04f4 a3 a4
  . exact unsat_c_0610 a3 a4
  . exact unsat_c_0650 a3 a4
  . exact unsat_c_0690 a3 a4
  . exact unsat_c_06d0 a3 a4
  . exact unsat_c_0a10 a3 a4
  . exact unsat_c_0a50 a3 a4
  . exact unsat_c_0a90 a3 a4
  . exact unsat_c_0ad0 a3 a4
  . exact unsat_c_0e10 a3 a4
  . exact unsat_c_0e50 a3 a4
  . exact unsat_c_0e90 a3 a4
  . exact unsat_c_0ed0 a3 a4
  . exact unsat_c_4010 a3 a4
  . exact unsat_c_4210 a3 a4
  . exact unsat_c_4218 a3 a4
  . exact unsat_c_4290 a3 a4
  . exact unsat_c_4298 a3 a4
  . exact unsat_c_4812 a3 a4
  . exact unsat_c_4a10 a3 a4
  . exact unsat_c_4a18 a3 a4
  . exact unsat_c_4a90 a3 a4
  . exact unsat_c_4a98 a3 a4
  . exact unsat_c_8030 a3 a4
  . exact unsat_c_8070 a3 a4
  . exact unsat_c_80b8 a3 a4
  . exact unsat_c_80f8 a3 a4
  . exact unsat_c_8214 a3 a4
  . exact unsat_c_8250 a3 a4
  . exact unsat_c_829c a3 a4
  . exact unsat_c_82d8 a3 a4
  . exact unsat_c_8412 a3 a4
  . exact unsat_c_8421 a3 a4
  . exact unsat_c_8430 a3 a4
  . exact unsat_c_8456 a3 a4
  . exact unsat_c_8474 a3 a4
  . exact unsat_c_849a a3 a4
  . exact unsat_c_84b8 a3 a4
  . exact unsat_c_84de a3 a4
  . exact unsat_c_84fc a3 a4
  . exact unsat_c_8610 a3 a4
  . exact unsat_c_8654 a3 a4
  . exact unsat_c_8698 a3 a4
  . exact unsat_c_86dc a3 a4
  . exact unsat_c_8a1c a3 a4
  . exact unsat_c_8a58 a3 a4
  . exact unsat_c_8a94 a3 a4
  . exact unsat_c_8ad0 a3 a4
  . exact unsat_c_8e18 a3 a4
  . exact unsat_c_8e5c a3 a4
  . exact unsat_c_8e90 a3 a4
  . exact unsat_c_8ed4 a3 a4
  . exact unsat_c_c030 a3 a4
  . exact unsat_c_c210 a3 a4
  . exact unsat_c_c218 a3 a4
  . exact unsat_c_c290 a3 a4
  . exact unsat_c_c298 a3 a4
  . exact unsat_c_c832 a3 a4
  . exact unsat_c_ca10 a3 a4
  . exact unsat_c_ca18 a3 a4
  . exact unsat_c_ca90 a3 a4
  . exact unsat_c_ca98 a3 a4

-- 6. MASTER THEOREMS: Exact Formal Lower Bounds t_even*(4; F_2) >= 8 and t_odd*(4; F_2) >= 7
theorem no_m4_t6_witness (a0 a1 a2 a3 a4 a5 : BitVec 16) : Not (is_t6_witness a0 a1 a2 a3 a4 a5) := by
  intro hw
  cases t6_normalize hw with | intro c2 h2 =>
  cases h2 with | intro c3 h3 =>
  cases h3 with | intro c4 h4 =>
  cases h4 with | intro c5 hn =>
  have hp : d4 (krylovP c2) = true := krylov_det_ok c2
  have hcj := t6_conj hp hn
  have hv := t6_implies_valid hcj
  have hcan : isCanon (conj4 (krylovP c2) c2) = true := krylov_in_canon c2
  have hfalse := unsat_of_isCanon (a3 := conj4 (krylovP c2) c3) (a4 := conj4 (krylovP c2) c4) hcan
  rw [hv] at hfalse; contradiction

theorem no_m4_t5_odd_witness (a1 a2 a3 a4 a5 : BitVec 16) : Not (is_t5_odd_witness a1 a2 a3 a4 a5) := by
  intro ho
  apply no_m4_t6_witness Z4 a1 a2 a3 a4 a5
  intro b
  have hb := ho b
  unfold sum6
  have bz : b ^^^ Z4 = b := by unfold Z4; bv_decide
  rw [bz, hb]; cases d4 b <;> rfl

#print axioms no_m4_t6_witness
#print axioms no_m4_t5_odd_witness
end CatOSFormalM4LowerBound
