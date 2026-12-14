/-
  Theorem6_7_Universality_And_T3_LowerBound.lean
  Zero-Mathlib Lean 4.35.0 machine proofs of Theorems 6 and 7 for C-Wall 3:

  PART A (Theorem 6: Full 2^{2^s} Arbitrary Boolean Universality at t = m + 1 < m + 2):
    1. Concrete m = 3 (6d + 3c + 1o, t = 4 < 5):
       Upgrades Wall3.NonlinearSeparations.Thm5_M3 from product predicates
       g_hi(x1) * AND_3(x0) to EVERY SINGLE ONE of the 2^64 arbitrary Boolean
       functions f : BitVec 3 -> BitVec 3 -> Bool using the EXACT same 5 globally
       bijective S_512 gates U0..U4 (512/512 bijective) and FIXED pre-call g = P3!
       Proved universally for all f (zero sorry, zero native_decide).
    2. All-m >= 3 Symbolic Universality (Uniform p = 0 Walk + Zero-g(r) Embedding):
       - Formalizes the uniform p = 0 single-block walk
           S_1 = e_0, S_2 = 0, S_3 = e_1, ..., S_m = e_{B-1}
         for ALL m >= 3 (no odd/even case split; every step transition mask is
         nonzero; lands on identical pre-merge mask e_{B-1}).
       - Formalizes the ONE-LINE zero-g(r) embedding theorem for ALL m >= 4:
         embedding Wall3.Theorem3.theorem3_all_m_telescoping at B' = m - 2 into
         the first m - 2 blocks of B = m - 1 blocks realizes shiftZero via
         shiftSingle (m - 2) (the unused last block), proving that
         {shiftSingle 0, ..., shiftSingle (m - 2), shiftAll} (with ZERO g(r)!)
         spans degree-(m - 1) AND_{m-1} for EVERY m >= 4 to infinity!

  PART B (Theorem 7: Unconditional All-S_{2^{s+k}} t = 3 Lower Bound):
    For EVERY s >= 3, k >= 0, and EVERY arbitrary nonlinear 3-call catalytic circuit
    (U0, U1, U2, U3 in S_{2^{s+k}} -- zero linearity or peeling assumptions!) computing
    AND_s(x) with arbitrary readouts g, h1, h2:
      1. Exact reduction of any restoring 3-call S_{2^{s+k}} gate circuit to T3CatalyticSpec.
      2. Lemma 7.0 (t3_no_parallel_edges): G = (F_2^k, F_2^k, E) is simple (=> k >= s/2).
      3. Lemma 7.1 (t3_four_cycle_valid4): Exact 4-cycle rigidity for ALL s >= 3.
      4. Lemma 7.2 (t3_k23_classify): Exact 4-pattern classification outside plane P.
      5. Lemma 7.3 (t3_k33_plane_lock): EVERY K_{3,3} is 100% locked inside the 4-element
         2-dim plane P = {0, v1, v2, v1 ^^^ v2} for EVERY s >= 3 to infinity!
      6. Theorem 7A (t3_no_k35): NO K_{3,5} subgraph exists for ANY s >= 3 (Pigeonhole 5 > 4!).
      7. Theorem 7B (t3_no_k44): NO K_{4,4} subgraph exists for ANY s >= 3 (coset-difference
         g-elimination into BitVec 2 + exhaustive 16/16 check)!
      8. Theorem 7C (theorem7_t3_k35_lower_bound): Exact Kovari-Sos-Turan triple double-counting
         in Nat gives for EVERY s >= 3, k <= s (m = s - k):
           2^m * (2^m - 1) * (2^m - 2) <= 4 * (2^k - 1) * (2^k - 2)
         (hence k >= (3/5) s - 2/5, strictly beating k >= s/2 for all s >= 6!).
      9. Explicit Corollaries (ALL arbitrary nonlinear circuits in S_{2^{s+k}}!):
           - (4d + 2c, t = 3) IMPOSSIBLE across all S_{64}   (via t3_no_k44!)
           - (6d + 3c, t = 3) IMPOSSIBLE across all S_{512}  (via t3_no_k35 & t3_no_k44 -- closes t = m = 3!)
           - (8d + 4c, t = 3) IMPOSSIBLE across all S_{4096} (via theorem7_t3_k35_lower_bound!)

  Zero Mathlib, zero sorry, zero native_decide, pure Lean 4.35.0 Init only.
-/
import Theorem1_AffineLowerBound
import Theorem2_5_NonlinearSeparations
import Theorem3_AllM_Telescoping

namespace Wall3.Theorem6_7

/-! ==========================================================================
    PART A1: Theorem 6 Concrete m = 3 Full 2^64 Universality (6d+3c+1o, t=4<5)
    ========================================================================== -/

namespace Thm6_M3

open Wall3.NonlinearSeparations.Thm5_M3

def xorAll3 (h : BitVec 3 → Bool) : Bool :=
  xor (h 0#3) (xor (h 1#3) (xor (h 2#3) (xor (h 3#3)
  (xor (h 4#3) (xor (h 5#3) (xor (h 6#3) (h 7#3)))))))

def topParity (f : BitVec 3 → BitVec 3 → Bool) (x1 : BitVec 3) : Bool :=
  xorAll3 (fun u => f u x1)

def remSlice (f : BitVec 3 → BitVec 3 → Bool) (x1 x0 : BitVec 3) : Bool :=
  xor (f x0 x1) (topParity f x1 && (x0 == 7#3))

def anfCoeff3 (q : BitVec 3 → Bool) (m : BitVec 3) : Bool :=
  xorAll3 (fun u => if (u &&& m) == u then q u else false)

def evalMon3 (m x0 : BitVec 3) : Bool :=
  (x0 &&& m) == m

theorem anf3_reconstruct (q : BitVec 3 → Bool) (x0 : BitVec 3) :
    xorAll3 (fun m => anfCoeff3 q m && evalMon3 m x0) = q x0 := by
  have hlin : ∀ (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) (x0 : BitVec 3),
      let q : BitVec 3 → Bool := fun u =>
        match u.toNat with
        | 0 => b0 | 1 => b1 | 2 => b2 | 3 => b3
        | 4 => b4 | 5 => b5 | 6 => b6 | _ => b7
      xorAll3 (fun m => anfCoeff3 q m && evalMon3 m x0) = q x0 := by
    decide
  have hqeq : q = (fun u =>
      match u.toNat with
      | 0 => q 0#3 | 1 => q 1#3 | 2 => q 2#3 | 3 => q 3#3
      | 4 => q 4#3 | 5 => q 5#3 | 6 => q 6#3 | _ => q 7#3) := by
    funext u
    have hcases : u = 0#3 ∨ u = 1#3 ∨ u = 2#3 ∨ u = 3#3 ∨ u = 4#3 ∨ u = 5#3 ∨ u = 6#3 ∨ u = 7#3 := by
      revert u; decide
    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
  rw [hqeq]
  exact hlin (q 0#3) (q 1#3) (q 2#3) (q 3#3) (q 4#3) (q 5#3) (q 6#3) (q 7#3) x0

theorem anfCoeff3_remSlice_top (f : BitVec 3 → BitVec 3 → Bool) (x1 : BitVec 3) :
    anfCoeff3 (remSlice f x1) 7#3 = false := by
  have h : ∀ (b0 b1 b2 b3 b4 b5 b6 b7 : Bool),
      let q : BitVec 3 → Bool := fun u =>
        match u.toNat with
        | 0 => b0 | 1 => b1 | 2 => b2 | 3 => b3
        | 4 => b4 | 5 => b5 | 6 => b6 | _ => b7
      anfCoeff3 (fun x0 => xor (q x0) (xorAll3 q && (x0 == 7#3))) 7#3 = false := by
    decide
  have hqeq : (fun u => f u x1) = (fun u =>
      match u.toNat with
      | 0 => f 0#3 x1 | 1 => f 1#3 x1 | 2 => f 2#3 x1 | 3 => f 3#3 x1
      | 4 => f 4#3 x1 | 5 => f 5#3 x1 | 6 => f 6#3 x1 | _ => f 7#3 x1) := by
    funext u
    have hcases : u = 0#3 ∨ u = 1#3 ∨ u = 2#3 ∨ u = 3#3 ∨ u = 4#3 ∨ u = 5#3 ∨ u = 6#3 ∨ u = 7#3 := by
      revert u; decide
    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
  have hrem : remSlice f x1 = (fun x0 => xor ((fun u => f u x1) x0) (xorAll3 (fun u => f u x1) && (x0 == 7#3))) := rfl
  rw [hrem, hqeq]
  exact h (f 0#3 x1) (f 1#3 x1) (f 2#3 x1) (f 3#3 x1) (f 4#3 x1) (f 5#3 x1) (f 6#3 x1) (f 7#3 x1)

def monP1_h1 (m a b : BitVec 3) : Bool :=
  match m.toNat with
  | 0 => true
  | 1 => a.getLsbD 0
  | 2 => a.getLsbD 1
  | 4 => a.getLsbD 2
  | 3 => xor (a.getLsbD 0 && a.getLsbD 1) (xor (a.getLsbD 0 && b.getLsbD 1) (b.getLsbD 0 && a.getLsbD 1))
  | 5 => xor (a.getLsbD 0 && a.getLsbD 2) (xor (a.getLsbD 0 && b.getLsbD 2) (b.getLsbD 0 && a.getLsbD 2))
  | 6 => xor (a.getLsbD 1 && a.getLsbD 2) (xor (a.getLsbD 1 && b.getLsbD 2) (b.getLsbD 1 && a.getLsbD 2))
  | _ => false

def monP1_h2 (m a b : BitVec 3) : Bool :=
  match m.toNat with
  | 3 => xor (a.getLsbD 0 && b.getLsbD 1) (b.getLsbD 0 && a.getLsbD 1)
  | 5 => xor (a.getLsbD 0 && b.getLsbD 2) (b.getLsbD 0 && a.getLsbD 2)
  | 6 => xor (a.getLsbD 1 && b.getLsbD 2) (b.getLsbD 1 && a.getLsbD 2)
  | _ => false

def monP1_h3 (m a _b : BitVec 3) : Bool :=
  match m.toNat with
  | 1 => a.getLsbD 0
  | 2 => a.getLsbD 1
  | 4 => a.getLsbD 2
  | 3 => a.getLsbD 0 && a.getLsbD 1
  | 5 => a.getLsbD 0 && a.getLsbD 2
  | 6 => a.getLsbD 1 && a.getLsbD 2
  | _ => false

theorem monP1_correct :
    ∀ m a b x0 : BitVec 3, m ≠ 7#3 →
      xor (monP1_h1 m (a ^^^ x0) b)
        (xor (monP1_h2 m (a ^^^ x0) (b ^^^ x0)) (monP1_h3 m a (b ^^^ x0))) =
      evalMon3 m x0 := by
  decide

def monP0_h1 (m a _b : BitVec 3) : Bool :=
  match m.toNat with
  | 0 => true
  | 1 => a.getLsbD 0
  | 2 => a.getLsbD 1
  | 4 => a.getLsbD 2
  | 3 => a.getLsbD 0 && a.getLsbD 1
  | 5 => a.getLsbD 0 && a.getLsbD 2
  | 6 => a.getLsbD 1 && a.getLsbD 2
  | _ => false

def monP0_h2 (m a b : BitVec 3) : Bool :=
  match m.toNat with
  | 1 => a.getLsbD 0
  | 2 => a.getLsbD 1
  | 4 => a.getLsbD 2
  | 3 => xor (a.getLsbD 0 && a.getLsbD 1) (xor (a.getLsbD 0 && b.getLsbD 1) (b.getLsbD 0 && a.getLsbD 1))
  | 5 => xor (a.getLsbD 0 && a.getLsbD 2) (xor (a.getLsbD 0 && b.getLsbD 2) (b.getLsbD 0 && a.getLsbD 2))
  | 6 => xor (a.getLsbD 1 && a.getLsbD 2) (xor (a.getLsbD 1 && b.getLsbD 2) (b.getLsbD 1 && a.getLsbD 2))
  | _ => false

def monP0_h3 (m a b : BitVec 3) : Bool :=
  match m.toNat with
  | 3 => xor (a.getLsbD 0 && b.getLsbD 1) (b.getLsbD 0 && a.getLsbD 1)
  | 5 => xor (a.getLsbD 0 && b.getLsbD 2) (b.getLsbD 0 && a.getLsbD 2)
  | 6 => xor (a.getLsbD 1 && b.getLsbD 2) (b.getLsbD 1 && a.getLsbD 2)
  | _ => false

theorem monP0_correct :
    ∀ m a b x0 : BitVec 3, m ≠ 7#3 →
      xor (monP0_h1 m (a ^^^ x0) b)
        (xor (monP0_h2 m a b) (monP0_h3 m a (b ^^^ x0))) =
      evalMon3 m x0 := by
  decide

def h1Univ (f : BitVec 3 → BitVec 3 → Bool) (st : State9) : Bool :=
  let (b0, b1, c0) := st
  let x1 := b1 ^^^ c0
  let p := topParity f x1
  let base := if p then P3 b0 c0 else false
  let q := remSlice f x1
  let corr := xorAll3 (fun m =>
    if m == 7#3 then false
    else anfCoeff3 q m && (if p then monP1_h1 m b0 c0 else monP0_h1 m b0 c0))
  xor base corr

def h2Univ (f : BitVec 3 → BitVec 3 → Bool) (st : State9) : Bool :=
  let (b0, b1, x1) := st
  let u1 := b1 ^^^ x1
  let p := topParity f x1
  let (a, b) := if p then (u1, b0) else (b0, u1)
  let base := P3 a b
  let q := remSlice f x1
  let corr := xorAll3 (fun m =>
    if m == 7#3 then false
    else anfCoeff3 q m && (if p then monP1_h2 m a b else monP0_h2 m a b))
  xor base corr

def h3Univ (f : BitVec 3 → BitVec 3 → Bool) (st : State9) : Bool :=
  let (b0, b1, x1) := st
  let u1 := b1 ^^^ x1
  let p := topParity f x1
  let (a, b) := if p then (b0, u1) else (u1, b0)
  let base := if p then P3 a b else false
  let q := remSlice f x1
  let corr := xorAll3 (fun m =>
    if m == 7#3 then false
    else anfCoeff3 q m && (if p then monP1_h3 m a b else monP0_h3 m a b))
  xor base corr

def runThm6M3 (f : BitVec 3 → BitVec 3 → Bool) (r0 r1 x0 x1 : BitVec 3) (o_init : Bool) :
    State9 × Bool :=
  let p := topParity f
  let o0 := xor o_init (P3 r0 r1)
  let s1 := oracleXor9 x0 x1 (U0 (r0, r1, 0#3))
  let o1 := xor o0 (h1Univ f s1)
  let s2 := oracleXor9 x0 x1 (U1 p s1)
  let o2 := xor o1 (h2Univ f s2)
  let s3 := oracleXor9 x0 x1 (U2 p s2)
  let o3 := xor o2 (h3Univ f s3)
  let s4 := oracleXor9 x0 x1 (U3 p s3)
  (U4 s4, o3)

private theorem xorAll3_xor (u v : BitVec 3 → Bool) :
    xor (xorAll3 u) (xorAll3 v) = xorAll3 (fun m => xor (u m) (v m)) := by
  have h : ∀ a0 a1 a2 a3 a4 a5 a6 a7 b0 b1 b2 b3 b4 b5 b6 b7 : Bool,
      xor (xor a0 (xor a1 (xor a2 (xor a3 (xor a4 (xor a5 (xor a6 a7)))))))
          (xor b0 (xor b1 (xor b2 (xor b3 (xor b4 (xor b5 (xor b6 b7))))))) =
      xor (xor a0 b0) (xor (xor a1 b1) (xor (xor a2 b2) (xor (xor a3 b3)
      (xor (xor a4 b4) (xor (xor a5 b5) (xor (xor a6 b6) (xor a7 b7))))))) := by
    decide
  exact h _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

private theorem xor_and_left (c a b : Bool) : xor (c && a) (c && b) = (c && xor a b) := by
  cases c <;> cases a <;> cases b <;> rfl

/-- **THEOREM 6 (Concrete m = 3 Full 2^64 Universality in t = 4 < 5 Calls):**
    For EVERY arbitrary Boolean function f : BitVec 3 -> BitVec 3 -> Bool (ALL 2^64
    functions on F_2^6!), EVERY catalyst (r0, r1), EVERY input (x0, x1), and EVERY
    initial output bit o_init:
      1. ALL 5 gates U0..U4 are 512/512 globally bijective in S_512,
      2. The 4-call execution restores (r0, r1, 0#3) BIT-EXACT, and
      3. Outputs xor o_init (f x0 x1) BIT-EXACT! -/
theorem theorem6_m3_full_universality (f : BitVec 3 → BitVec 3 → Bool) :
    (∀ st, U0Inv (U0 st) = st ∧ U0 (U0Inv st) = st) ∧
    (∀ st, U1Inv (topParity f) (U1 (topParity f) st) = st ∧ U1 (topParity f) (U1Inv (topParity f) st) = st) ∧
    (∀ st, U2Inv (topParity f) (U2 (topParity f) st) = st ∧ U2 (topParity f) (U2Inv (topParity f) st) = st) ∧
    (∀ st, U3Inv (topParity f) (U3 (topParity f) st) = st ∧ U3 (topParity f) (U3Inv (topParity f) st) = st) ∧
    (∀ st, U4Inv (U4 st) = st ∧ U4 (U4Inv st) = st) ∧
    (∀ r0 r1 x0 x1 : BitVec 3, ∀ o_init : Bool,
      runThm6M3 f r0 r1 x0 x1 o_init = ((r0, r1, 0#3), xor o_init (f x0 x1))) := by
  have hbij := theorem5_m3_all_gates_bijective (topParity f)
  refine ⟨hbij.1, hbij.2.1, hbij.2.2.1, hbij.2.2.2.1, hbij.2.2.2.2, ?_⟩
  intro r0 r1 x0 x1 o_init
  have hst : ∀ (b : Bool) (r0 r1 x0 x1 : BitVec 3),
      let g : BitVec 3 → Bool := fun _ => b
      let s1 := oracleXor9 x0 x1 (U0 (r0, r1, 0#3))
      let s2 := oracleXor9 x0 x1 (U1 g s1)
      let s3 := oracleXor9 x0 x1 (U2 g s2)
      let s4 := oracleXor9 x0 x1 (U3 g s3)
      s1 = (r0 ^^^ x0, r1 ^^^ x1, r1) ∧
      s2 = (if b then (r1 ^^^ x0, r0 ^^^ x0 ^^^ x1, x1) else (r0, r1 ^^^ x1, x1)) ∧
      s3 = (if b then (r0, r1 ^^^ x0 ^^^ x1, x1) else (r1 ^^^ x0, r0 ^^^ x1, x1)) ∧
      U4 s4 = (r0, r1, 0#3) := by
    decide
  have hx1_cancel : (r1 ^^^ x1) ^^^ r1 = x1 := by
    rw [BitVec.xor_comm r1 x1, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
  have hs1 : oracleXor9 x0 x1 (U0 (r0, r1, 0#3)) = (r0 ^^^ x0, r1 ^^^ x1, r1) := by
    simp [oracleXor9, U0, BitVec.zero_xor]
  have hU1_eq : U1 (topParity f) (r0 ^^^ x0, r1 ^^^ x1, r1) =
                U1 (fun _ => topParity f x1) (r0 ^^^ x0, r1 ^^^ x1, r1) := by
    simp [U1, hx1_cancel]
  have hspec := hst (topParity f x1) r0 r1 x0 x1
  dsimp only at hspec
  have hs2 : oracleXor9 x0 x1 (U1 (topParity f) (oracleXor9 x0 x1 (U0 (r0, r1, 0#3)))) =
      (if topParity f x1 then (r1 ^^^ x0, r0 ^^^ x0 ^^^ x1, x1) else (r0, r1 ^^^ x1, x1)) := by
    rw [hs1, hU1_eq, ← hs1]; exact hspec.2.1
  have hU2_eq : U2 (topParity f) (if topParity f x1 then (r1 ^^^ x0, r0 ^^^ x0 ^^^ x1, x1) else (r0, r1 ^^^ x1, x1)) =
                U2 (fun _ => topParity f x1) (if topParity f x1 then (r1 ^^^ x0, r0 ^^^ x0 ^^^ x1, x1) else (r0, r1 ^^^ x1, x1)) := by
    cases hp : topParity f x1 <;> rfl
  have hs3 : oracleXor9 x0 x1 (U2 (topParity f) (oracleXor9 x0 x1 (U1 (topParity f) (oracleXor9 x0 x1 (U0 (r0, r1, 0#3)))))) =
      (if topParity f x1 then (r0, r1 ^^^ x0 ^^^ x1, x1) else (r1 ^^^ x0, r0 ^^^ x1, x1)) := by
    rw [hs2, hU2_eq]; rw [← hspec.2.1]; exact hspec.2.2.1
  have hU3_eq : U3 (topParity f) (if topParity f x1 then (r0, r1 ^^^ x0 ^^^ x1, x1) else (r1 ^^^ x0, r0 ^^^ x1, x1)) =
                U3 (fun _ => topParity f x1) (if topParity f x1 then (r0, r1 ^^^ x0 ^^^ x1, x1) else (r1 ^^^ x0, r0 ^^^ x1, x1)) := by
    cases hp : topParity f x1 <;> simp [U3, hp]
  have hs4 : U4 (oracleXor9 x0 x1 (U3 (topParity f)
      (oracleXor9 x0 x1 (U2 (topParity f) (oracleXor9 x0 x1 (U1 (topParity f) (oracleXor9 x0 x1 (U0 (r0, r1, 0#3))))))))) =
      (r0, r1, 0#3) := by
    rw [hs3, hU3_eq]; rw [← hspec.2.2.1]; exact hspec.2.2.2
  apply Prod.ext
  · exact hs4
  · dsimp only [runThm6M3]
    rw [hs3, hs2, hs1]
    have hrearr : ∀ o g0 b1 c1 b2 c2 b3 c3 : Bool,
        xor (xor (xor (xor o g0) (xor b1 c1)) (xor b2 c2)) (xor b3 c3) =
        xor o (xor (xor g0 (xor b1 (xor b2 b3))) (xor c1 (xor c2 c3))) := by
      decide
    have hrem_xor : xor (topParity f x1 && (x0 == 7#3)) (remSlice f x1 x0) = f x0 x1 := by
      simp only [remSlice]
      cases f x0 x1 <;> cases (topParity f x1 && (x0 == 7#3)) <;> rfl
    have hcancel_r0 : ((r0 ^^^ x0) ^^^ x1) ^^^ x1 = r0 ^^^ x0 := by
      rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
    have hcancel_r1 : ((r1 ^^^ x0) ^^^ x1) ^^^ x1 = r1 ^^^ x0 := by
      rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
    have hcancel_r0_1 : (r0 ^^^ x1) ^^^ x1 = r0 := by
      rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
    have hcancel_r1_1 : (r1 ^^^ x1) ^^^ x1 = r1 := by
      rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
    cases hp : topParity f x1
    · simp only [h1Univ, h2Univ, h3Univ, hx1_cancel, hp, Bool.false_eq_true, ↓reduceIte, hcancel_r1_1, hcancel_r0_1]
      rw [hrearr]
      have hbase0 : xor (P3 r0 r1) (xor false (xor (P3 r0 r1) false)) = false := by
        cases P3 r0 r1 <;> rfl
      rw [hbase0, Bool.false_xor, xorAll3_xor, xorAll3_xor]
      have hfn : (fun m => xor (if m == 7#3 then false else anfCoeff3 (remSlice f x1) m && monP0_h1 m (r0 ^^^ x0) r1)
          (xor (if m == 7#3 then false else anfCoeff3 (remSlice f x1) m && monP0_h2 m r0 r1)
               (if m == 7#3 then false else anfCoeff3 (remSlice f x1) m && monP0_h3 m r0 (r1 ^^^ x0)))) =
          (fun m => anfCoeff3 (remSlice f x1) m && evalMon3 m x0) := by
        funext m
        by_cases hm7 : m = 7#3
        · subst hm7; simp [anfCoeff3_remSlice_top f x1]
        · have hne : (m == 7#3) = false := beq_false_of_ne hm7
          simp only [hne, Bool.false_eq_true, ↓reduceIte]
          rw [xor_and_left, xor_and_left, monP0_correct m r0 r1 x0 hm7]
      rw [hfn, anf3_reconstruct (remSlice f x1) x0]
      simp only [remSlice, hp, Bool.false_and, Bool.xor_false]
    · simp only [h1Univ, h2Univ, h3Univ, hx1_cancel, hp, ↓reduceIte, hcancel_r0, hcancel_r1]
      rw [hrearr, p3_telescoping_identity r0 r1 x0, xorAll3_xor, xorAll3_xor]
      have hfn : (fun m => xor (if m == 7#3 then false else anfCoeff3 (remSlice f x1) m && monP1_h1 m (r0 ^^^ x0) r1)
          (xor (if m == 7#3 then false else anfCoeff3 (remSlice f x1) m && monP1_h2 m (r0 ^^^ x0) (r1 ^^^ x0))
               (if m == 7#3 then false else anfCoeff3 (remSlice f x1) m && monP1_h3 m r0 (r1 ^^^ x0)))) =
          (fun m => anfCoeff3 (remSlice f x1) m && evalMon3 m x0) := by
        funext m
        by_cases hm7 : m = 7#3
        · subst hm7; simp [anfCoeff3_remSlice_top f x1]
        · have hne : (m == 7#3) = false := beq_false_of_ne hm7
          simp only [hne, Bool.false_eq_true, ↓reduceIte]
          rw [xor_and_left, xor_and_left, monP1_correct m r0 r1 x0 hm7]
      rw [hfn, anf3_reconstruct (remSlice f x1) x0]
      have hrem_true : xor (x0 == 7#3) (remSlice f x1 x0) = f x0 x1 := by
        simpa [hp] using hrem_xor
      rw [hrem_true]

end Thm6_M3

/-! ==========================================================================
    PART A2: Theorem 6 All-m >= 3 Uniform p=0 Walk & Zero-g(r) Embedding
    ========================================================================== -/

namespace Thm6_AllM

open Wall3.Theorem3

def p0ShiftMask (B : Nat) (q : Nat) (i : Fin B) : Bool :=
  if q = 1 then decide (i.val = 0)
  else if q = 2 then false
  else decide (i.val + 2 = q)

def p0StepMask (B : Nat) (q : Nat) (i : Fin B) : Bool :=
  xor (p0ShiftMask B (q - 1) i) (p0ShiftMask B q i)

theorem p0StepMask_nonzero (B : Nat) (hB : 2 ≤ B) (q : Nat) (hq1 : 2 ≤ q) (hq2 : q ≤ B + 1) :
    ∃ i : Fin B, p0StepMask B q i = true := by
  by_cases h2 : q = 2
  · subst h2; refine ⟨⟨0, by omega⟩, ?_⟩; simp [p0StepMask, p0ShiftMask]
  · refine ⟨⟨q - 2, by omega⟩, ?_⟩
    simp only [p0StepMask, p0ShiftMask]
    by_cases h3 : q = 3
    · subst h3; simp
    · have h1 : ¬ (q - 1 = 1) := by omega
      have h2' : ¬ (q - 1 = 2) := by omega
      have h3' : ¬ (q = 1) := by omega
      have h4' : ¬ (q = 2) := by omega
      have heq : q - 2 + 2 = q := by omega
      have hne' : ¬ (q = q - 1) := by omega
      simp only [h1, h2', h3', h4', ↓reduceIte, heq, hne', decide_false, decide_true, Bool.false_xor]

theorem p0ShiftMask_final_eq_last (B : Nat) (hB : 2 ≤ B) (i : Fin B) :
    p0ShiftMask B (B + 1) i = decide (i.val = B - 1) := by
  have h1 : ¬ (B + 1 = 1) := by omega
  have h2 : ¬ (B + 1 = 2) := by omega
  simp only [p0ShiftMask, h1, h2, ↓reduceIte]
  by_cases hi : i.val = B - 1
  · have hsum : B - 1 + 2 = B + 1 := by omega
    simp only [hi, hsum, decide_true]
  · have hnsum : ¬ (i.val + 2 = B + 1) := by omega
    simp only [hnsum, hi, decide_false]

inductive InNoZeroSpan (B : Nat) : (MonTuple B → Bool) → Prop
  | zero : InNoZeroSpan B gf2Zero
  | add {f g} : InNoZeroSpan B f → InNoZeroSpan B g → InNoZeroSpan B (gf2Add f g)
  | of_single (j : Fin B) (c : DegVec B) : InNoZeroSpan B (shiftSingle j c)
  | of_all (c : DegVec B) : InNoZeroSpan B (shiftAll c)

def appendZero {B' : Nat} (c : DegVec B') : DegVec (B' + 1) :=
  fun i => if h : i.val < B' then c ⟨i.val, h⟩ else 0

def dropLast {B' : Nat} (d : DegVec (B' + 1)) : DegVec B' :=
  fun i => d ⟨i.val, by omega⟩

def liftFn {B' : Nat} (f : MonTuple B' → Bool) : MonTuple (B' + 1) → Bool :=
  fun u => if u.1 ⟨B', by omega⟩ = 0 then f (dropLast u.1, u.2) else false

private theorem sumFin_step {B' : Nat} (a : DegVec (B' + 1)) :
    sumFin a = sumFin (dropLast a) + a ⟨B', by omega⟩ := by
  have hrange : List.finRange (B' + 1) =
      (List.finRange B').map (fun i : Fin B' => (⟨i.val, by omega⟩ : Fin (B' + 1))) ++
      [(⟨B', by omega⟩ : Fin (B' + 1))] := by
    apply List.ext_getElem
    · simp
    · intro k hk1 hk2
      simp only [List.getElem_finRange]
      by_cases hlt : k < B'
      · rw [List.getElem_append_left (by simp [hlt]), List.getElem_map, List.getElem_finRange]
        apply Fin.ext; simp
      · have hkeq : k = B' := by simp at hk1; omega
        subst hkeq
        rw [List.getElem_append_right (by simp)]
        apply Fin.ext; simp
  simp only [sumFin, hrange, List.foldl_append, List.foldl_cons, List.foldl_nil, List.foldl_map]
  rfl

private theorem liftFn_gf2Zero (B' : Nat) : liftFn (B' := B') gf2Zero = gf2Zero := by
  funext u; simp [liftFn, gf2Zero]

private theorem liftFn_gf2Add {B' : Nat} (f g : MonTuple B' → Bool) :
    liftFn (gf2Add f g) = gf2Add (liftFn f) (liftFn g) := by
  funext u; by_cases hz : u.1 ⟨B', by omega⟩ = 0 <;> simp [liftFn, gf2Add, hz]

theorem liftFn_shiftZero {B' : Nat} (c : DegVec B') :
    liftFn (shiftZero c) = shiftSingle ⟨B', by omega⟩ (appendZero c) := by
  funext ⟨d, dx⟩
  simp only [liftFn, shiftZero, shiftSingle]
  by_cases hz : d ⟨B', by omega⟩ = 0
  · simp only [hz, ↓reduceIte, decide_eq_decide]
    constructor
    · rintro ⟨hd, hdx⟩
      refine ⟨?_, by simp [appendZero, hdx]⟩
      intro i hne
      have hlt : i.val < B' := by have : i.val ≠ B' := fun heq => hne (Fin.ext heq); omega
      simp only [appendZero, hlt, ↓reduceDIte]
      exact congrFun hd ⟨i.val, hlt⟩
    · rintro ⟨hall, hdx⟩
      refine ⟨?_, by simp [appendZero] at hdx; exact hdx⟩
      funext i
      have hne : (⟨i.val, by omega⟩ : Fin (B' + 1)) ≠ ⟨B', by omega⟩ := by
        intro heq; have := congrArg Fin.val heq; dsimp at this; omega
      simpa [dropLast, appendZero, i.isLt] using hall ⟨i.val, by omega⟩ hne
  · simp only [hz, ↓reduceIte]
    symm
    rw [decide_eq_false_iff_not]
    rintro ⟨_, hsum⟩; simp [appendZero] at hsum; omega

theorem liftFn_shiftSingle {B' : Nat} (j : Fin B') (c : DegVec B') :
    liftFn (shiftSingle j c) = shiftSingle ⟨j.val, by omega⟩ (appendZero c) := by
  funext ⟨d, dx⟩
  simp only [liftFn, shiftSingle]
  have hjne : (⟨B', by omega⟩ : Fin (B' + 1)) ≠ ⟨j.val, by omega⟩ := by
    intro heq; have := congrArg Fin.val heq; dsimp at this; omega
  by_cases hz : d ⟨B', by omega⟩ = 0
  · simp only [hz, ↓reduceIte, decide_eq_decide]
    constructor
    · rintro ⟨hall, hsum⟩
      refine ⟨?_, by simpa [dropLast, appendZero, j.isLt] using hsum⟩
      intro i hne
      by_cases hlt : i.val < B'
      · simp only [appendZero, hlt, ↓reduceDIte]
        have hne' : (⟨i.val, hlt⟩ : Fin B') ≠ j := by
          intro heq; apply hne; exact Fin.ext (by simpa using congrArg Fin.val heq)
        exact hall ⟨i.val, hlt⟩ hne'
      · have heq : i = ⟨B', by omega⟩ := Fin.ext (by dsimp; omega)
        simp [appendZero, heq, hz]
    · rintro ⟨hall, hsum⟩
      refine ⟨?_, by simpa [dropLast, appendZero, j.isLt] using hsum⟩
      intro i hne
      have hne' : (⟨i.val, by omega⟩ : Fin (B' + 1)) ≠ ⟨j.val, by omega⟩ := by
        intro heq; apply hne; exact Fin.ext (by simpa using congrArg Fin.val heq)
      simpa [dropLast, appendZero, i.isLt] using hall ⟨i.val, by omega⟩ hne'
  · simp only [hz, ↓reduceIte]
    symm
    rw [decide_eq_false_iff_not]
    rintro ⟨hall, _⟩; have := hall ⟨B', by omega⟩ hjne; simp [appendZero] at this; exact hz this

theorem liftFn_shiftAll {B' : Nat} (c : DegVec B') :
    liftFn (shiftAll c) = shiftAll (appendZero c) := by
  funext ⟨d, dx⟩
  simp only [liftFn, shiftAll]
  by_cases hz : d ⟨B', by omega⟩ = 0
  · simp only [hz, ↓reduceIte, decide_eq_decide]
    have hsum_eq :
        sumFin (fun i : Fin (B' + 1) => appendZero c i - d i) =
        sumFin (fun i : Fin B' => c i - dropLast d i) := by
      rw [sumFin_step]
      have hlast : appendZero c ⟨B', by omega⟩ - d ⟨B', by omega⟩ = 0 := by simp [appendZero, hz]
      rw [hlast, Nat.add_zero]
      apply foldl_add_congr; intro i _; simp [dropLast, appendZero, i.isLt]
    rw [hsum_eq]
    constructor
    · rintro ⟨hle, hsm, hdisj⟩
      refine ⟨?_, hsm, ?_⟩
      · intro i
        by_cases hlt : i.val < B'
        · simp only [appendZero, hlt, ↓reduceDIte]; exact hle ⟨i.val, hlt⟩
        · have heq : i = ⟨B', by omega⟩ := Fin.ext (by dsimp; omega); simp [appendZero, heq, hz]
      · intro i1 i2 hne
        by_cases h1 : i1.val < B'
        · by_cases h2 : i2.val < B'
          · simp only [appendZero, h1, h2, ↓reduceDIte]
            have hne' : (⟨i1.val, h1⟩ : Fin B') ≠ ⟨i2.val, h2⟩ := by
              intro heq; apply hne; exact Fin.ext (by simpa using congrArg Fin.val heq)
            exact hdisj ⟨i1.val, h1⟩ ⟨i2.val, h2⟩ hne'
          · simp [appendZero, h2]
        · simp [appendZero, h1]
    · rintro ⟨hle, hsm, hdisj⟩
      refine ⟨fun i => by simpa [dropLast, appendZero, i.isLt] using hle ⟨i.val, by omega⟩, hsm, ?_⟩
      intro i1 i2 hne
      have hne' : (⟨i1.val, by omega⟩ : Fin (B' + 1)) ≠ ⟨i2.val, by omega⟩ := by
        intro heq; apply hne; exact Fin.ext (by simpa using congrArg Fin.val heq)
      simpa [dropLast, appendZero, i1.isLt, i2.isLt] using hdisj ⟨i1.val, by omega⟩ ⟨i2.val, by omega⟩ hne'
  · simp only [hz, ↓reduceIte]
    symm
    rw [decide_eq_false_iff_not]
    rintro ⟨hle, _, _⟩; have := hle ⟨B', by omega⟩; simp [appendZero] at this; exact hz this

theorem liftFn_inNoZeroSpan {B' : Nat} {f : MonTuple B' → Bool}
    (hf : InTelescopingSpan B' f) :
    InNoZeroSpan (B' + 1) (liftFn f) := by
  induction hf with
  | of_sz hsz =>
    induction hsz with
    | zero => rw [liftFn_gf2Zero]; exact InNoZeroSpan.zero
    | add _ _ ih1 ih2 => rw [liftFn_gf2Add]; exact InNoZeroSpan.add ih1 ih2
    | of_zero c => rw [liftFn_shiftZero]; exact InNoZeroSpan.of_single ⟨B', by omega⟩ (appendZero c)
    | of_single j c => rw [liftFn_shiftSingle]; exact InNoZeroSpan.of_single ⟨j.val, by omega⟩ (appendZero c)
  | add _ _ ih1 ih2 => rw [liftFn_gf2Add]; exact InNoZeroSpan.add ih1 ih2
  | of_all c => rw [liftFn_shiftAll]; exact InNoZeroSpan.of_all (appendZero c)

theorem liftFn_mon_pureX (B' d : Nat) :
    liftFn (B' := B') (mon (fun _ => 0, d)) = mon (B := B' + 1) (fun _ => 0, d) := by
  funext ⟨dv, dx⟩
  simp only [liftFn, mon]
  by_cases hz : dv ⟨B', by omega⟩ = 0
  · simp only [hz, ↓reduceIte, decide_eq_decide]
    constructor
    · intro h
      have h1 := (Prod.mk.inj h).1
      have h2 := (Prod.mk.inj h).2
      apply Prod.ext
      · funext i
        by_cases hlt : i.val < B'
        · exact congrFun h1 ⟨i.val, hlt⟩
        · have heq : i = ⟨B', by omega⟩ := Fin.ext (by dsimp; omega); simp [heq, hz]
      · exact h2
    · intro h
      have h1 := (Prod.mk.inj h).1
      have h2 := (Prod.mk.inj h).2
      apply Prod.ext
      · funext i; exact congrFun h1 ⟨i.val, by omega⟩
      · exact h2
  · simp only [hz, ↓reduceIte]
    symm
    rw [decide_eq_false_iff_not]
    intro heq; exact hz (congrFun (Prod.mk.inj heq).1 ⟨B', by omega⟩)

/-- **THEOREM 6 (All-m >= 4 Zero-g(r) Degree-(m-1) Spanning Theorem):** -/
theorem theorem6_all_m_zero_gr_deg_m_minus_1 (m : Nat) (hm : 4 ≤ m) :
    InNoZeroSpan (m - 1) (mon (fun _ => 0, m - 1)) := by
  have hthm3 := theorem3_all_m_telescoping (m - 1) (by omega)
  have hlift := liftFn_inNoZeroSpan hthm3
  have hB : m - 1 - 1 + 1 = m - 1 := by omega
  have hmon : liftFn (B' := m - 1 - 1) (mon (targetMon (m - 1 - 1))) =
      mon (B := m - 1 - 1 + 1) (fun _ => 0, m - 1) := by
    have h1 : targetMon (m - 1 - 1) = (fun _ : Fin (m - 1 - 1) => 0, m - 1) := by
      unfold targetMon; exact Prod.ext rfl (by omega)
    rw [h1]
    exact liftFn_mon_pureX (m - 1 - 1) (m - 1)
  rw [hmon] at hlift
  exact hB ▸ hlift

end Thm6_AllM

/-! ==========================================================================
    PART B: Theorem 7 -- Unconditional All-S_{2^{s+k}} t = 3 Lower Bound
            (No K_{3,5}, No K_{4,4}, k >= (3/5) s - 2/5, 4d+2c & 6d+3c closed!)
    ========================================================================== -/

namespace Thm7_T3_LowerBound

structure T3CatalyticSpec (s k : Nat) where
  u_lo : BitVec s → BitVec s
  u_hi : BitVec s → BitVec k
  w_lo : BitVec s → BitVec s
  w_hi : BitVec s → BitVec k
  u_inj : ∀ r1 r2 : BitVec s, u_lo r1 = u_lo r2 → u_hi r1 = u_hi r2 → r1 = r2
  w_inj : ∀ r1 r2 : BitVec s, w_lo r1 = w_lo r2 → w_hi r1 = w_hi r2 → r1 = r2
  g : BitVec s → Bool
  A : BitVec k → BitVec s → Bool
  B : BitVec k → BitVec s → Bool
  readout : ∀ r x : BitVec s,
    xor (g r) (xor (A (u_hi r) (x ^^^ u_lo r)) (B (w_hi r) (x ^^^ w_lo r))) =
    (x == BitVec.allOnes s)

/-- Exact reduction from ANY 4 globally bijective gates U0..U3 in S_{2^{s+k}} to T3CatalyticSpec. -/
def of_t3_gates {s k : Nat}
    (U0 U0Inv U1 U2 U2Inv U3 U3Inv : (BitVec s × BitVec k) → (BitVec s × BitVec k))
    (hU0 : ∀ z, U0Inv (U0 z) = z)
    (hU2 : ∀ z, U2Inv (U2 z) = z)
    (hU3 : ∀ z, U3Inv (U3 z) = z)
    (hRestore : ∀ r x : BitVec s,
      let s1 := let p := U0 (r, 0#k); (p.1 ^^^ x, p.2)
      let s2 := let p := U1 s1; (p.1 ^^^ x, p.2)
      let s3 := let p := U2 s2; (p.1 ^^^ x, p.2)
      U3 s3 = (r, 0#k))
    (g : BitVec s → Bool)
    (h1 h2 : (BitVec s × BitVec k) → Bool)
    (hCompute : ∀ r x : BitVec s,
      let s1 := let p := U0 (r, 0#k); (p.1 ^^^ x, p.2)
      let s2 := let p := U1 s1; (p.1 ^^^ x, p.2)
      xor (g r) (xor (h1 s1) (h2 s2)) = (x == BitVec.allOnes s)) :
    T3CatalyticSpec s k where
  u_lo := fun r => (U0 (r, 0#k)).1
  u_hi := fun r => (U0 (r, 0#k)).2
  w_lo := fun r => (U3Inv (r, 0#k)).1
  w_hi := fun r => (U3Inv (r, 0#k)).2
  u_inj := by
    intro r1 r2 hlo hhi
    have hinv := congrArg U0Inv (Prod.ext hlo hhi)
    rw [hU0, hU0] at hinv
    exact (Prod.mk.inj hinv).1
  w_inj := by
    intro r1 r2 hlo hhi
    have h3inv : ∀ r : BitVec s, U3 (U3Inv (r, 0#k)) = (r, 0#k) := by
      intro r
      have hr := hRestore r 0#s
      dsimp only at hr
      have h1 := congrArg U3Inv hr
      rw [hU3] at h1
      rw [← h1]
      exact hr
    have hinv := congrArg U3 (Prod.ext hlo hhi)
    rw [h3inv r1, h3inv r2] at hinv
    exact (Prod.mk.inj hinv).1
  g := g
  A := fun a y => h1 (y, a)
  B := fun b y => h2 (U2Inv (y, b))
  readout := by
    intro r x
    have hc := hCompute r x
    have hr := hRestore r x
    dsimp only at hc hr
    have hs3 : (let p := U2 (let p1 := U1 (let p0 := U0 (r, 0#k); (p0.1 ^^^ x, p0.2)); (p1.1 ^^^ x, p1.2));
        (p.1 ^^^ x, p.2)) = U3Inv (r, 0#k) := by
      have h1 := congrArg U3Inv hr; rw [hU3] at h1; exact h1
    have hU2s2 : U2 (let p1 := U1 (let p0 := U0 (r, 0#k); (p0.1 ^^^ x, p0.2)); (p1.1 ^^^ x, p1.2)) =
        (x ^^^ (U3Inv (r, 0#k)).1, (U3Inv (r, 0#k)).2) := by
      apply Prod.ext
      · have h1 := (Prod.mk.inj hs3).1; dsimp only at h1
        rw [← h1, BitVec.xor_comm x, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
      · exact (Prod.mk.inj hs3).2
    have hs2 : (let p1 := U1 (let p0 := U0 (r, 0#k); (p0.1 ^^^ x, p0.2)); (p1.1 ^^^ x, p1.2)) =
        U2Inv (x ^^^ (U3Inv (r, 0#k)).1, (U3Inv (r, 0#k)).2) := by
      rw [← hU2s2, hU2]
    rw [hs2] at hc
    simpa [BitVec.xor_comm] using hc

/-- Dual spec swapping A and B (used for 1-line symmetry proofs!). -/
def T3CatalyticSpec.swap {s k : Nat} (spec : T3CatalyticSpec s k) : T3CatalyticSpec s k where
  u_lo := spec.w_lo
  u_hi := spec.w_hi
  w_lo := spec.u_lo
  w_hi := spec.u_hi
  u_inj := spec.w_inj
  w_inj := spec.u_inj
  g := spec.g
  A := spec.B
  B := spec.A
  readout := fun r x => by rw [Bool.xor_comm (spec.B _ _)]; exact spec.readout r x

private theorem bv_xor_cancel_right {s : Nat} (a b : BitVec s) : (a ^^^ b) ^^^ b = a := by
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

private theorem bv_xor_cancel_left {s : Nat} (a b : BitVec s) : a ^^^ (a ^^^ b) = b := by
  rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]

private theorem bv_eq_of_xor_eq_zero {s : Nat} {a b : BitVec s} (h : a ^^^ b = 0#s) : a = b := by
  have h1 := congrArg (fun z => z ^^^ b) h
  simpa [bv_xor_cancel_right, BitVec.zero_xor] using h1

private theorem bv_xor_ne_zero {s : Nat} {a b : BitVec s} (h : a ≠ b) : a ^^^ b ≠ 0#s :=
  fun hz => h (bv_eq_of_xor_eq_zero hz)

private theorem bv_xor_eq_iff {s : Nat} (a b c : BitVec s) : (a ^^^ b = c) ↔ (a = b ^^^ c) := by
  constructor
  · intro h; rw [← h, BitVec.xor_comm a b, bv_xor_cancel_left]
  · intro h; rw [h, BitVec.xor_comm b c, bv_xor_cancel_right]

private theorem exists_fresh_of_two {s : Nat} (hs : 2 ≤ s) (a b : BitVec s) :
    ∃ y : BitVec s, y ≠ a ∧ y ≠ b := by
  have hpow : 4 ≤ 2 ^ s := by
    calc 4 = 2 ^ 2 := by decide
      _ ≤ 2 ^ s := Nat.pow_le_pow_right (by omega) hs
  have hne : ∀ m n : Nat, m < 3 → n < 3 → m ≠ n → (BitVec.ofNat s m) ≠ (BitVec.ofNat s n) := by
    intro m n hm hn hmn heq
    have := congrArg BitVec.toNat heq
    simp [Nat.mod_eq_of_lt (by omega : m < 2^s), Nat.mod_eq_of_lt (by omega : n < 2^s)] at this
    exact hmn this
  by_cases h0 : BitVec.ofNat s 0 ≠ a ∧ BitVec.ofNat s 0 ≠ b; · exact ⟨BitVec.ofNat s 0, h0⟩
  by_cases h1 : BitVec.ofNat s 1 ≠ a ∧ BitVec.ofNat s 1 ≠ b; · exact ⟨BitVec.ofNat s 1, h1⟩
  by_cases h2 : BitVec.ofNat s 2 ≠ a ∧ BitVec.ofNat s 2 ≠ b; · exact ⟨BitVec.ofNat s 2, h2⟩
  exfalso
  have hm : ∀ n : Nat, n < 3 → BitVec.ofNat s n = a ∨ BitVec.ofNat s n = b := by
    intro n hn
    have hn' : ¬ (BitVec.ofNat s n ≠ a ∧ BitVec.ofNat s n ≠ b) := by
      match n with | 0 => exact h0 | 1 => exact h1 | 2 => exact h2 | n + 3 => omega
    by_cases ha : BitVec.ofNat s n = a; · exact Or.inl ha
    by_cases hb : BitVec.ofNat s n = b; · exact Or.inr hb
    exact absurd ⟨ha, hb⟩ hn'
  rcases hm 0 (by omega) with e0 | e0 <;>
  rcases hm 1 (by omega) with e1 | e1 <;>
  try exact hne 0 1 (by omega) (by omega) (by omega) (e0.trans e1.symm)
  all_goals
    rcases hm 2 (by omega) with e2 | e2 <;>
    first
    | exact hne 0 2 (by omega) (by omega) (by omega) (e0.trans e2.symm)
    | exact hne 1 2 (by omega) (by omega) (by omega) (e1.trans e2.symm)

private theorem exists_fresh_of_four {s : Nat} (hs : 3 ≤ s) (a b c d : BitVec s) :
    ∃ y : BitVec s, y ≠ a ∧ y ≠ b ∧ y ≠ c ∧ y ≠ d := by
  have hpow : 8 ≤ 2 ^ s := by
    calc 8 = 2 ^ 3 := by decide
      _ ≤ 2 ^ s := Nat.pow_le_pow_right (by omega) hs
  have hne : ∀ m n : Fin 5, m ≠ n → BitVec.ofNat s m.val ≠ BitVec.ofNat s n.val := by
    intro m n hmn heq
    have := congrArg BitVec.toNat heq
    simp [Nat.mod_eq_of_lt (by omega : m.val < 2^s), Nat.mod_eq_of_lt (by omega : n.val < 2^s)] at this
    exact hmn (Fin.ext this)
  by_cases h0 : BitVec.ofNat s 0 ≠ a ∧ BitVec.ofNat s 0 ≠ b ∧ BitVec.ofNat s 0 ≠ c ∧ BitVec.ofNat s 0 ≠ d
  · exact ⟨BitVec.ofNat s 0, h0⟩
  by_cases h1 : BitVec.ofNat s 1 ≠ a ∧ BitVec.ofNat s 1 ≠ b ∧ BitVec.ofNat s 1 ≠ c ∧ BitVec.ofNat s 1 ≠ d
  · exact ⟨BitVec.ofNat s 1, h1⟩
  by_cases h2 : BitVec.ofNat s 2 ≠ a ∧ BitVec.ofNat s 2 ≠ b ∧ BitVec.ofNat s 2 ≠ c ∧ BitVec.ofNat s 2 ≠ d
  · exact ⟨BitVec.ofNat s 2, h2⟩
  by_cases h3 : BitVec.ofNat s 3 ≠ a ∧ BitVec.ofNat s 3 ≠ b ∧ BitVec.ofNat s 3 ≠ c ∧ BitVec.ofNat s 3 ≠ d
  · exact ⟨BitVec.ofNat s 3, h3⟩
  by_cases h4 : BitVec.ofNat s 4 ≠ a ∧ BitVec.ofNat s 4 ≠ b ∧ BitVec.ofNat s 4 ≠ c ∧ BitVec.ofNat s 4 ≠ d
  · exact ⟨BitVec.ofNat s 4, h4⟩
  exfalso
  let targets : Fin 4 → BitVec s := fun j => match j with | 0 => a | 1 => b | 2 => c | 3 => d
  let pick : Fin 5 → Fin 4 := fun m =>
    if BitVec.ofNat s m.val = a then 0
    else if BitVec.ofNat s m.val = b then 1
    else if BitVec.ofNat s m.val = c then 2
    else 3
  have hpick : ∀ m : Fin 5, BitVec.ofNat s m.val = targets (pick m) := by
    intro m
    have hnot : ¬ (BitVec.ofNat s m.val ≠ a ∧ BitVec.ofNat s m.val ≠ b ∧ BitVec.ofNat s m.val ≠ c ∧ BitVec.ofNat s m.val ≠ d) := by
      match m with | ⟨0,_⟩ => exact h0 | ⟨1,_⟩ => exact h1 | ⟨2,_⟩ => exact h2 | ⟨3,_⟩ => exact h3 | ⟨4,_⟩ => exact h4
    by_cases ha : BitVec.ofNat s m.val = a
    · have hp : pick m = 0 := by simp only [pick, ha, ↓reduceIte]
      rw [hp]; exact ha
    by_cases hb : BitVec.ofNat s m.val = b
    · have hp : pick m = 1 := by simp only [pick, ha, ↓reduceIte]; simp only [hb, ↓reduceIte]
      rw [hp]; exact hb
    by_cases hc : BitVec.ofNat s m.val = c
    · have hp : pick m = 2 := by simp only [pick, ha, hb, ↓reduceIte]; simp only [hc, ↓reduceIte]
      rw [hp]; exact hc
    have hp : pick m = 3 := by simp only [pick, ha, hb, hc, ↓reduceIte]
    rw [hp]
    by_cases hd : BitVec.ofNat s m.val = d
    · exact hd
    · exact absurd ⟨ha, hb, hc, hd⟩ hnot
  have hpig : ∀ f : Fin 5 → Fin 4, ∃ i j : Fin 5, i ≠ j ∧ f i = f j := by
    intro f
    have h5 : ∀ x0 x1 x2 x3 x4 : Fin 4,
        x0 = x1 ∨ x0 = x2 ∨ x0 = x3 ∨ x0 = x4 ∨
        x1 = x2 ∨ x1 = x3 ∨ x1 = x4 ∨ x2 = x3 ∨ x2 = x4 ∨ x3 = x4 := by decide
    rcases h5 (f 0) (f 1) (f 2) (f 3) (f 4) with h | h | h | h | h | h | h | h | h | h
    · exact ⟨0, 1, by decide, h⟩
    · exact ⟨0, 2, by decide, h⟩
    · exact ⟨0, 3, by decide, h⟩
    · exact ⟨0, 4, by decide, h⟩
    · exact ⟨1, 2, by decide, h⟩
    · exact ⟨1, 3, by decide, h⟩
    · exact ⟨1, 4, by decide, h⟩
    · exact ⟨2, 3, by decide, h⟩
    · exact ⟨2, 4, by decide, h⟩
    · exact ⟨3, 4, by decide, h⟩
  obtain ⟨i, j, hij, heq⟩ := hpig pick
  exact hne i j hij ((hpick i).trans ((congrArg targets heq).trans (hpick j).symm))

private theorem bv_xor_r_cancel {s : Nat} (x a b : BitVec s) :
    (x ^^^ (a ^^^ b)) ^^^ b = x ^^^ a := by
  rw [BitVec.xor_assoc x, BitVec.xor_assoc a, BitVec.xor_self, BitVec.xor_zero]

private theorem bv_xor_cancel_mid {s : Nat} (x a b : BitVec s) :
    (x ^^^ a) ^^^ (x ^^^ b) = a ^^^ b := by
  rw [BitVec.xor_assoc x a (x ^^^ b), BitVec.xor_comm a (x ^^^ b),
      ← BitVec.xor_assoc x (x ^^^ b) a, bv_xor_cancel_left, BitVec.xor_comm]

private theorem bv_xor_shift_ne {s : Nat} (y a t : BitVec s) (hy : y ≠ t) :
    (y ^^^ a) ^^^ t ≠ a := by
  intro h
  have h2 := congrArg (fun z => z ^^^ a) h
  rw [BitVec.xor_comm (y ^^^ a) t, BitVec.xor_assoc t (y ^^^ a) a,
      BitVec.xor_assoc y a a, BitVec.xor_self, BitVec.xor_zero] at h2
  exact hy (bv_eq_of_xor_eq_zero h2).symm

/-! ### Lemma 7.0: No Parallel Edges -/

theorem t3_no_parallel_edges {s k : Nat} (hs : 2 ≤ s) (spec : T3CatalyticSpec s k)
    {r1 r2 : BitVec s} (hu : spec.u_hi r1 = spec.u_hi r2) (hw : spec.w_hi r1 = spec.w_hi r2) :
    r1 = r2 := by
  apply Classical.byContradiction; intro hne
  have hdu : spec.u_lo r1 ^^^ spec.u_lo r2 ≠ 0#s := by
    intro h0; exact hne (spec.u_inj r1 r2 (bv_eq_of_xor_eq_zero h0) hu)
  have hdw : spec.w_lo r1 ^^^ spec.w_lo r2 ≠ 0#s := by
    intro h0; exact hne (spec.w_inj r1 r2 (bv_eq_of_xor_eq_zero h0) hw)
  let d := spec.u_lo r1 ^^^ spec.u_lo r2
  let delta := (spec.w_lo r1 ^^^ spec.w_lo r2) ^^^ d
  have helim : ∀ y : BitVec s,
      xor (spec.B (spec.w_hi r1) (y ^^^ BitVec.allOnes s ^^^ spec.w_lo r1))
          (spec.B (spec.w_hi r1) (y ^^^ BitVec.allOnes s ^^^ (spec.w_lo r2 ^^^ d))) =
      xor (xor (spec.g r1) (spec.g r2)) (xor (y == 0#s) (y == d)) := by
    intro y
    let x := y ^^^ BitVec.allOnes s
    have h1 := spec.readout r1 x
    have h2 := spec.readout r2 (x ^^^ d)
    have hA : (x ^^^ d) ^^^ spec.u_lo r2 = x ^^^ spec.u_lo r1 := bv_xor_r_cancel x _ _
    rw [← hu, ← hw, hA] at h2
    have hshift : ∀ t : BitVec s, ((x ^^^ t) == BitVec.allOnes s) = (y == t) := by
      intro t; simp only [x]
      by_cases hy : y = t
      · subst hy
        have : (y ^^^ BitVec.allOnes s) ^^^ y = BitVec.allOnes s := by
          rw [BitVec.xor_comm y, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        rw [this]; simp
      · have hne2 : (y ^^^ BitVec.allOnes s) ^^^ t ≠ BitVec.allOnes s := bv_xor_shift_ne y (BitVec.allOnes s) t hy
        rw [beq_false_of_ne hne2, beq_false_of_ne hy]
    have h1' : (x == BitVec.allOnes s) = (y == 0#s) := by simpa [BitVec.xor_zero] using hshift 0#s
    rw [h1'] at h1; rw [hshift d] at h2
    have hcomb : ∀ g1 g2 a b1 b2 t1 t2 : Bool,
        xor g1 (xor a b1) = t1 → xor g2 (xor a b2) = t2 →
        xor b1 b2 = xor (xor g1 g2) (xor t1 t2) := by decide
    have hres := hcomb _ _ _ _ _ _ _ h1 h2
    have harg : (x ^^^ d) ^^^ spec.w_lo r2 = x ^^^ (spec.w_lo r2 ^^^ d) := by
      rw [BitVec.xor_assoc x, BitVec.xor_comm d (spec.w_lo r2)]
    rw [harg] at hres
    exact hres
  have hdiff : spec.w_lo r1 ^^^ (spec.w_lo r2 ^^^ d) = delta := by
    simp only [delta]; rw [BitVec.xor_assoc]
  by_cases hdel0 : delta = 0#s
  · have hconst : ∀ y : BitVec s, xor (y == 0#s) (y == d) = xor (spec.g r1) (spec.g r2) := by
      intro y; have hy := helim y
      have heqB : spec.w_lo r1 = spec.w_lo r2 ^^^ d := bv_eq_of_xor_eq_zero (hdiff.trans hdel0)
      rw [heqB, Bool.xor_self] at hy
      have hbool : ∀ a b : Bool, false = xor a b → b = a := by decide
      exact hbool _ _ hy
    obtain ⟨yf, hyf0, hyfd⟩ := exists_fresh_of_two hs 0#s d
    have h1 := hconst 0#s; have h2 := hconst yf
    rw [beq_self_eq_true, beq_false_of_ne hdu.symm, Bool.xor_false] at h1
    rw [beq_false_of_ne hyf0, beq_false_of_ne hyfd, Bool.xor_false] at h2
    exact Bool.noConfusion (h1.trans h2.symm)
  · have hper : ∀ y : BitVec s, xor (y == 0#s) (y == d) = xor ((y ^^^ delta) == 0#s) ((y ^^^ delta) == d) := by
      intro y; have hy1 := helim y; have hy2 := helim (y ^^^ delta)
      have hsw1 : (y ^^^ delta) ^^^ BitVec.allOnes s ^^^ spec.w_lo r1 =
                  y ^^^ BitVec.allOnes s ^^^ (spec.w_lo r2 ^^^ d) := by
        rw [BitVec.xor_assoc y delta, BitVec.xor_comm delta (BitVec.allOnes s), ← BitVec.xor_assoc y,
            BitVec.xor_assoc _ delta, BitVec.xor_comm delta, ← hdiff, bv_xor_cancel_left]
      have hsw2 : (y ^^^ delta) ^^^ BitVec.allOnes s ^^^ (spec.w_lo r2 ^^^ d) =
                  y ^^^ BitVec.allOnes s ^^^ spec.w_lo r1 := by
        rw [BitVec.xor_assoc y delta, BitVec.xor_comm delta (BitVec.allOnes s), ← BitVec.xor_assoc y,
            BitVec.xor_assoc _ delta, ← hdiff, bv_xor_cancel_right]
      rw [hsw1, hsw2, Bool.xor_comm] at hy2
      have hEq := hy1.symm.trans hy2
      cases xor (spec.g r1) (spec.g r2) <;> simpa using hEq
    have h0 := hper 0#s
    rw [beq_self_eq_true, beq_false_of_ne hdu.symm, BitVec.zero_xor, Bool.xor_false,
        beq_false_of_ne hdel0, Bool.false_xor] at h0
    have hdeld : delta = d := beq_iff_eq.mp h0.symm
    have hdw0 : spec.w_lo r1 ^^^ spec.w_lo r2 = 0#s := by
      have h1 := congrArg (fun z => z ^^^ d) hdeld
      simpa [delta, bv_xor_cancel_right, BitVec.xor_self] using h1
    exact hdw hdw0

/-! ### Lemma 7.1: Exact 4-Cycle Rigidity Lemma (ALL s >= 3 to infinity!) -/

def ThreeOfFour {s : Nat} (a b c d : BitVec s) : Prop :=
  (a = b ∧ b = c) ∨ (a = b ∧ b = d) ∨ (a = c ∧ c = d) ∨ (b = c ∧ c = d)

def Valid4 {s : Nat} (d0 d1 e0 e1 : BitVec s) : Prop :=
  ThreeOfFour d0 d1 e0 e1 ∨ (d0 = d1 ∧ e1 = d0 ^^^ e0) ∨ (e0 = e1 ∧ d1 = d0 ^^^ e0)

/-- Exact 4-Cycle Rigidity Lemma for EVERY s >= 3 to infinity! -/
theorem t3_four_cycle_valid4 {s k : Nat} (hs : 3 ≤ s) (spec : T3CatalyticSpec s k)
    {r00 r01 r10 r11 : BitVec s}
    (ha0 : spec.u_hi r00 = spec.u_hi r01)
    (ha1 : spec.u_hi r10 = spec.u_hi r11)
    (hb0 : spec.w_hi r00 = spec.w_hi r10)
    (hb1 : spec.w_hi r01 = spec.w_hi r11)
    (hd0 : spec.u_lo r00 ^^^ spec.u_lo r01 ≠ 0#s)
    (hd1 : spec.u_lo r10 ^^^ spec.u_lo r11 ≠ 0#s)
    (he0 : spec.w_lo r00 ^^^ spec.w_lo r10 ≠ 0#s)
    (he1 : spec.w_lo r01 ^^^ spec.w_lo r11 ≠ 0#s) :
    Valid4 (spec.u_lo r00 ^^^ spec.u_lo r01) (spec.u_lo r10 ^^^ spec.u_lo r11)
           (spec.w_lo r00 ^^^ spec.w_lo r10) (spec.w_lo r01 ^^^ spec.w_lo r11) := by
  let d0 := spec.u_lo r00 ^^^ spec.u_lo r01
  let d1 := spec.u_lo r10 ^^^ spec.u_lo r11
  let e0 := spec.w_lo r00 ^^^ spec.w_lo r10
  let e1 := spec.w_lo r01 ^^^ spec.w_lo r11
  have hd0' : d0 ≠ 0#s := hd0
  have hd1' : d1 ≠ 0#s := hd1
  have he0' : e0 ≠ 0#s := he0
  have he1' : e1 ≠ 0#s := he1
  change Valid4 d0 d1 e0 e1
  let c := xor (xor (spec.g r00) (spec.g r01)) (xor (spec.g r10) (spec.g r11))
  let P : BitVec s → Bool := fun y =>
    xor (xor (y == 0#s) (y == d0)) (xor (y == e0) (y == (d1 ^^^ e0)))
  let delta := (d0 ^^^ d1) ^^^ (e0 ^^^ e1)
  have helim : ∀ y : BitVec s,
      xor (spec.B (spec.w_hi r01) (y ^^^ BitVec.allOnes s ^^^ (spec.w_lo r01 ^^^ d0)))
          (spec.B (spec.w_hi r01) (y ^^^ BitVec.allOnes s ^^^ ((spec.w_lo r11 ^^^ d1) ^^^ e0))) =
      xor c (P y) := by
    intro y
    let x := y ^^^ BitVec.allOnes s
    have h00 := spec.readout r00 x
    have h01 := spec.readout r01 (x ^^^ d0)
    have h10 := spec.readout r10 (x ^^^ e0)
    have h11 := spec.readout r11 ((x ^^^ e0) ^^^ d1)
    have hA0 : (x ^^^ d0) ^^^ spec.u_lo r01 = x ^^^ spec.u_lo r00 := bv_xor_r_cancel x _ _
    have hA1 : ((x ^^^ e0) ^^^ d1) ^^^ spec.u_lo r11 = (x ^^^ e0) ^^^ spec.u_lo r10 := bv_xor_r_cancel (x ^^^ e0) _ _
    have hB0 : (x ^^^ e0) ^^^ spec.w_lo r10 = x ^^^ spec.w_lo r00 := bv_xor_r_cancel x _ _
    rw [← ha0, hA0] at h01
    rw [← hb0, hB0] at h10
    rw [← ha1, ← hb1, hA1] at h11
    have hshift : ∀ t : BitVec s, ((x ^^^ t) == BitVec.allOnes s) = (y == t) := by
      intro t; simp only [x]
      by_cases hy : y = t
      · subst hy
        have : (y ^^^ BitVec.allOnes s) ^^^ y = BitVec.allOnes s := by
          rw [BitVec.xor_comm y, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        rw [this]; simp
      · have hne : (y ^^^ BitVec.allOnes s) ^^^ t ≠ BitVec.allOnes s := bv_xor_shift_ne y (BitVec.allOnes s) t hy
        rw [beq_false_of_ne hne, beq_false_of_ne hy]
    have h00' : (x == BitVec.allOnes s) = (y == 0#s) := by simpa [BitVec.xor_zero] using hshift 0#s
    have h11' : (((x ^^^ e0) ^^^ d1) == BitVec.allOnes s) = (y == (d1 ^^^ e0)) := by
      rw [BitVec.xor_assoc x, BitVec.xor_comm e0 d1]; exact hshift (d1 ^^^ e0)
    rw [h00'] at h00; rw [hshift d0] at h01; rw [hshift e0] at h10; rw [h11'] at h11
    have h4 : ∀ g00 g01 g10 g11 a0 a1 b0 b1_1 b1_2 t00 t01 t10 t11 : Bool,
        xor g00 (xor a0 b0) = t00 → xor g01 (xor a0 b1_1) = t01 →
        xor g10 (xor a1 b0) = t10 → xor g11 (xor a1 b1_2) = t11 →
        xor b1_1 b1_2 = xor (xor (xor g00 g01) (xor g10 g11)) (xor (xor t00 t01) (xor t10 t11)) := by
      decide
    have hres := h4 _ _ _ _ _ _ _ _ _ _ _ _ _ h00 h01 h10 h11
    have harg1 : (x ^^^ d0) ^^^ spec.w_lo r01 = x ^^^ (spec.w_lo r01 ^^^ d0) := by
      rw [BitVec.xor_assoc x, BitVec.xor_comm d0 (spec.w_lo r01)]
    have harg2 : ((x ^^^ e0) ^^^ d1) ^^^ spec.w_lo r11 = x ^^^ ((spec.w_lo r11 ^^^ d1) ^^^ e0) := by
      have hsub : ∀ p q r w : BitVec s, ((p ^^^ q) ^^^ r) ^^^ w = p ^^^ ((w ^^^ r) ^^^ q) := by
        intro p q r w
        rw [BitVec.xor_assoc p q r, BitVec.xor_assoc p (q ^^^ r) w,
            BitVec.xor_comm (q ^^^ r) w, BitVec.xor_comm q r, ← BitVec.xor_assoc w r q]
      exact hsub x e0 d1 (spec.w_lo r11)
    rw [harg1, harg2] at hres
    exact hres
  have hdiff : (spec.w_lo r01 ^^^ d0) ^^^ ((spec.w_lo r11 ^^^ d1) ^^^ e0) = delta := by
    simp only [delta, e1]
    have hx4 : ∀ a b c d : BitVec s, (a ^^^ b) ^^^ (c ^^^ d) = (a ^^^ c) ^^^ (b ^^^ d) := by
      intro a b c d
      rw [BitVec.xor_assoc a b, ← BitVec.xor_assoc b c, BitVec.xor_comm b c,
          BitVec.xor_assoc c b, ← BitVec.xor_assoc a c]
    have hstep1 : (spec.w_lo r01 ^^^ d0) ^^^ ((spec.w_lo r11 ^^^ d1) ^^^ e0) =
                  (spec.w_lo r01 ^^^ d0) ^^^ (spec.w_lo r11 ^^^ (d1 ^^^ e0)) := by
      rw [BitVec.xor_assoc (spec.w_lo r11) d1 e0]
    have hstep3 : (spec.w_lo r01 ^^^ spec.w_lo r11) ^^^ (d0 ^^^ (d1 ^^^ e0)) =
                  (spec.w_lo r01 ^^^ spec.w_lo r11) ^^^ ((d0 ^^^ d1) ^^^ e0) := by
      rw [BitVec.xor_assoc d0 d1 e0]
    calc (spec.w_lo r01 ^^^ d0) ^^^ ((spec.w_lo r11 ^^^ d1) ^^^ e0)
        = (spec.w_lo r01 ^^^ d0) ^^^ (spec.w_lo r11 ^^^ (d1 ^^^ e0)) := hstep1
      _ = (spec.w_lo r01 ^^^ spec.w_lo r11) ^^^ (d0 ^^^ (d1 ^^^ e0)) := hx4 _ _ _ _
      _ = (spec.w_lo r01 ^^^ spec.w_lo r11) ^^^ ((d0 ^^^ d1) ^^^ e0) := hstep3
      _ = ((d0 ^^^ d1) ^^^ e0) ^^^ (spec.w_lo r01 ^^^ spec.w_lo r11) := BitVec.xor_comm _ _
      _ = (d0 ^^^ d1) ^^^ (e0 ^^^ (spec.w_lo r01 ^^^ spec.w_lo r11)) := BitVec.xor_assoc _ _ _
  -- Case 1: delta = 0#s -> P = false everywhere -> d0 = d1 = e0 = e1!
  by_cases hdel0 : delta = 0#s
  · have hPconst : ∀ y : BitVec s, P y = c := by
      intro y; have hy := helim y
      have heqArg := bv_eq_of_xor_eq_zero (hdiff.trans hdel0)
      rw [heqArg, Bool.xor_self] at hy
      have hbool : ∀ a b : Bool, false = xor a b → b = a := by decide
      exact hbool c (P y) hy
    obtain ⟨yf, hy0, hyd0, hye0, hyd1e0⟩ := exists_fresh_of_four hs 0#s d0 e0 (d1 ^^^ e0)
    have hcF : c = false := by
      have := hPconst yf
      simp only [P, beq_false_of_ne hy0, beq_false_of_ne hyd0, beq_false_of_ne hye0,
        beq_false_of_ne hyd1e0] at this
      exact this.symm
    have hP0 := (hPconst 0#s).trans hcF
    have hPd0 := (hPconst d0).trans hcF
    have hd1e0 : d1 ^^^ e0 = 0#s := by
      apply Classical.byContradiction; intro hne
      simp only [P, beq_self_eq_true, beq_false_of_ne hd0'.symm, beq_false_of_ne he0'.symm,
        beq_false_of_ne (Ne.symm hne), Bool.xor_false] at hP0
      exact Bool.noConfusion hP0
    have hd1_eq_e0 : d1 = e0 := bv_eq_of_xor_eq_zero hd1e0
    have hd0_eq_e0 : d0 = e0 := by
      apply Classical.byContradiction; intro hne
      simp only [P, hd1e0, beq_false_of_ne hd0', beq_self_eq_true, beq_false_of_ne hne,
        Bool.xor_false, Bool.false_xor] at hPd0
      exact Bool.noConfusion hPd0
    exact Or.inl (Or.inl ⟨hd0_eq_e0.trans hd1_eq_e0.symm, hd1_eq_e0⟩)
  · -- Case 2: delta != 0#s -> P(y ^^^ delta) = P(y) for all y!
    have hper : ∀ y : BitVec s, P (y ^^^ delta) = P y := by
      intro y; have hy1 := helim y; have hy2 := helim (y ^^^ delta)
      have hsw1 : (y ^^^ delta) ^^^ BitVec.allOnes s ^^^ (spec.w_lo r01 ^^^ d0) =
                  y ^^^ BitVec.allOnes s ^^^ ((spec.w_lo r11 ^^^ d1) ^^^ e0) := by
        rw [BitVec.xor_assoc y delta, BitVec.xor_comm delta (BitVec.allOnes s), ← BitVec.xor_assoc y,
            BitVec.xor_assoc _ delta, BitVec.xor_comm delta, ← hdiff, bv_xor_cancel_left]
      have hsw2 : (y ^^^ delta) ^^^ BitVec.allOnes s ^^^ ((spec.w_lo r11 ^^^ d1) ^^^ e0) =
                  y ^^^ BitVec.allOnes s ^^^ (spec.w_lo r01 ^^^ d0) := by
        rw [BitVec.xor_assoc y delta, BitVec.xor_comm delta (BitVec.allOnes s), ← BitVec.xor_assoc y,
            BitVec.xor_assoc _ delta, ← hdiff, bv_xor_cancel_right]
      rw [hsw1, hsw2, Bool.xor_comm] at hy2
      have hEq := hy2.symm.trans hy1
      cases c <;> simpa using hEq
    by_cases hd1e0 : d1 = e0
    · by_cases hd0e0 : d0 = e0
      · exact Or.inl (Or.inl ⟨hd0e0.trans hd1e0.symm, hd1e0⟩)
      · have hPd0 : P d0 = true := by
          simp only [P, hd1e0, BitVec.xor_self, beq_false_of_ne hd0', beq_self_eq_true,
            beq_false_of_ne hd0e0, Bool.xor_false, Bool.false_xor]
        have hPdd := (hper d0).trans hPd0
        have hmem : d0 ^^^ delta = e0 := by
          apply Classical.byContradiction; intro hne
          have hne_d0 : d0 ^^^ delta ≠ d0 := by
            intro h; have := congrArg (fun z => z ^^^ d0) h
            rw [BitVec.xor_comm d0 delta, bv_xor_cancel_right, BitVec.xor_self] at this
            exact hdel0 this
          simp only [P, hd1e0, BitVec.xor_self, beq_false_of_ne hne_d0, beq_false_of_ne hne,
            Bool.xor_false, Bool.false_xor, Bool.xor_self] at hPdd
          exact Bool.noConfusion hPdd
        have hds : delta = d0 ^^^ e1 := by
          simp only [delta, hd1e0]; rw [BitVec.xor_assoc d0 e0, bv_xor_cancel_left]
        rw [hds, bv_xor_cancel_left] at hmem
        exact Or.inl (Or.inr (Or.inr (Or.inr ⟨hd1e0, hmem.symm⟩)))
    · have hd1e0_nz : d1 ^^^ e0 ≠ 0#s := bv_xor_ne_zero hd1e0
      by_cases hd0e0 : d0 = e0
      · have hP0 : P 0#s = true := by
          simp only [P, hd0e0, beq_self_eq_true, beq_false_of_ne he0'.symm,
            beq_false_of_ne hd1e0_nz.symm, Bool.xor_false]
        have hPdel : P delta = true := by simpa [BitVec.zero_xor] using (hper 0#s).trans hP0
        have hdel_eq : delta = d1 ^^^ e0 := by
          apply Classical.byContradiction; intro hne
          simp only [P, hd0e0, beq_false_of_ne hdel0, beq_false_of_ne hne,
            Bool.xor_false, Bool.false_xor, Bool.xor_self] at hPdel
          exact Bool.noConfusion hPdel
        have hds : delta = d1 ^^^ e1 := by
          simp only [delta, hd0e0]; rw [BitVec.xor_comm e0 d1, BitVec.xor_assoc d1 e0, bv_xor_cancel_left]
        rw [hds] at hdel_eq
        have he1e0 : e1 = e0 := by
          have := congrArg (fun z => d1 ^^^ z) hdel_eq; simpa [bv_xor_cancel_left] using this
        exact Or.inl (Or.inr (Or.inr (Or.inl ⟨hd0e0, he1e0.symm⟩)))
      · by_cases hd0_d1e0 : d0 = d1 ^^^ e0
        · -- Subcase d1 = d0 ^^^ e0 -> P(y) = xor (y == 0) (y == e0)!
          have hP0 : P 0#s = true := by
            simp only [P, ← hd0_d1e0, beq_self_eq_true, beq_false_of_ne he0'.symm,
              beq_false_of_ne hd0'.symm, Bool.xor_false]
          have hPdel : P delta = true := by simpa [BitVec.zero_xor] using (hper 0#s).trans hP0
          have hdel_eq : delta = e0 := by
            apply Classical.byContradiction; intro hne
            simp only [P, ← hd0_d1e0, beq_false_of_ne hdel0, beq_false_of_ne hne,
              Bool.false_xor, Bool.xor_self] at hPdel
            exact Bool.noConfusion hPdel
          have hd1_eq : d1 = d0 ^^^ e0 := by
            have := congrArg (fun z => z ^^^ e0) hd0_d1e0
            simpa [bv_xor_cancel_right] using this.symm
          have hds : delta = e1 := by
            simp only [delta, hd1_eq]
            rw [bv_xor_cancel_left, bv_xor_cancel_left]
          rw [hds] at hdel_eq
          exact Or.inr (Or.inr ⟨hdel_eq.symm, hd1_eq⟩)
        · -- All 4 points {0, d0, e0, d1 ^^^ e0} are pairwise distinct!
          have he0_ne_d1e0 : e0 ≠ d1 ^^^ e0 := by
            intro h; have := congrArg (fun z => z ^^^ e0) h
            rw [BitVec.xor_self, bv_xor_cancel_right] at this
            exact hd1' this.symm
          have hP_iff : ∀ y : BitVec s, P y = true ↔ (y = 0#s ∨ y = d0 ∨ y = e0 ∨ y = d1 ^^^ e0) := by
            intro y
            constructor
            · intro hPy
              apply Classical.byContradiction; intro hnot
              have h1 : y ≠ 0#s := fun h => hnot (Or.inl h)
              have h2 : y ≠ d0 := fun h => hnot (Or.inr (Or.inl h))
              have h3 : y ≠ e0 := fun h => hnot (Or.inr (Or.inr (Or.inl h)))
              have h4 : y ≠ d1 ^^^ e0 := fun h => hnot (Or.inr (Or.inr (Or.inr h)))
              simp only [P, beq_false_of_ne h1, beq_false_of_ne h2, beq_false_of_ne h3,
                beq_false_of_ne h4, Bool.xor_false] at hPy
              exact Bool.noConfusion hPy
            · intro hmem
              rcases hmem with hy | hy | hy | hy <;> rw [hy]
              · simp only [P, beq_self_eq_true, beq_false_of_ne hd0'.symm, beq_false_of_ne he0'.symm,
                  beq_false_of_ne hd1e0_nz.symm, Bool.xor_false]
              · simp only [P, beq_self_eq_true, beq_false_of_ne hd0', beq_false_of_ne hd0e0,
                  beq_false_of_ne hd0_d1e0, Bool.xor_false, Bool.false_xor]
              · simp only [P, beq_self_eq_true, beq_false_of_ne he0', beq_false_of_ne (Ne.symm hd0e0),
                  beq_false_of_ne he0_ne_d1e0, Bool.xor_false, Bool.false_xor]
              · simp only [P, beq_self_eq_true, beq_false_of_ne hd1e0_nz, beq_false_of_ne (Ne.symm hd0_d1e0),
                  beq_false_of_ne (Ne.symm he0_ne_d1e0), Bool.xor_false, Bool.false_xor]
          have hPdel : P delta = true := by
            simpa [BitVec.zero_xor] using (hper 0#s).trans ((hP_iff 0#s).mpr (Or.inl rfl))
          rcases (hP_iff delta).mp hPdel with h | h | h | h
          · exact absurd h hdel0
          · -- delta = d0: check P(e0 ^^^ d0) = true!
            have hPe0d0 : P (e0 ^^^ d0) = true := by
              rw [← h]; exact (hper e0).trans ((hP_iff e0).mpr (Or.inr (Or.inr (Or.inl rfl))))
            rcases (hP_iff (e0 ^^^ d0)).mp hPe0d0 with h1 | h1 | h1 | h1
            · exact absurd (bv_eq_of_xor_eq_zero h1).symm hd0e0
            · have := congrArg (fun z => z ^^^ d0) h1
              rw [bv_xor_cancel_right, BitVec.xor_self] at this; exact absurd this he0
            · have := congrArg (fun z => e0 ^^^ z) h1
              rw [bv_xor_cancel_left, BitVec.xor_self] at this; exact absurd this hd0
            · have hd0d1 : d0 = d1 := by
                have := congrArg (fun z => z ^^^ e0) h1
                rw [BitVec.xor_comm e0 d0, bv_xor_cancel_right, bv_xor_cancel_right] at this
                exact this
              have he1_eq : e1 = d0 ^^^ e0 := by
                have hds : delta = e0 ^^^ e1 := by simp only [delta, hd0d1, BitVec.xor_self, BitVec.zero_xor]
                rw [hds] at h
                have := congrArg (fun z => e0 ^^^ z) h
                simpa [bv_xor_cancel_left, BitVec.xor_comm] using this
              exact Or.inr (Or.inl ⟨hd0d1, he1_eq⟩)
          · -- delta = e0: check P(d0 ^^^ e0) = true -> d1 = d0 -> e1 = 0, contradiction!
            have hPd0e0 : P (d0 ^^^ e0) = true := by
              rw [← h]; exact (hper d0).trans ((hP_iff d0).mpr (Or.inr (Or.inl rfl)))
            rcases (hP_iff (d0 ^^^ e0)).mp hPd0e0 with h1 | h1 | h1 | h1
            · exact absurd (bv_eq_of_xor_eq_zero h1) hd0e0
            · have := congrArg (fun z => d0 ^^^ z) h1
              rw [bv_xor_cancel_left, BitVec.xor_self] at this; exact absurd this he0
            · have := congrArg (fun z => z ^^^ e0) h1
              rw [bv_xor_cancel_right, BitVec.xor_self] at this; exact absurd this hd0
            · have hd0d1 : d0 = d1 := by
                have := congrArg (fun z => z ^^^ e0) h1
                rw [bv_xor_cancel_right, bv_xor_cancel_right] at this; exact this
              have hds : delta = e0 ^^^ e1 := by simp only [delta, hd0d1, BitVec.xor_self, BitVec.zero_xor]
              rw [hds] at h
              have := congrArg (fun z => e0 ^^^ z) h
              rw [bv_xor_cancel_left, BitVec.xor_self] at this
              exact absurd this he1
          · -- delta = d1 ^^^ e0: check P(d0 ^^^ delta) = true -> forces d0 = d1 and e1 = d0!
            have hPd0del : P (d0 ^^^ (d1 ^^^ e0)) = true := by
              rw [← h]; exact (hper d0).trans ((hP_iff d0).mpr (Or.inr (Or.inl rfl)))
            rcases (hP_iff (d0 ^^^ (d1 ^^^ e0))).mp hPd0del with h1 | h1 | h1 | h1
            · exact absurd (bv_eq_of_xor_eq_zero h1) hd0_d1e0
            · have := congrArg (fun z => d0 ^^^ z) h1
              rw [bv_xor_cancel_left, BitVec.xor_self] at this; exact absurd this hd1e0_nz
            · have hd0d1 : d0 = d1 := by
                have := congrArg (fun z => z ^^^ e0) h1
                rw [BitVec.xor_assoc d0 (d1 ^^^ e0) e0, bv_xor_cancel_right, BitVec.xor_self] at this
                exact bv_eq_of_xor_eq_zero this
              have he1_eq : e1 = d0 := by
                have hds : delta = e0 ^^^ e1 := by simp only [delta, hd0d1, BitVec.xor_self, BitVec.zero_xor]
                rw [hds, ← hd0d1] at h
                have := congrArg (fun z => e0 ^^^ z) h
                rw [bv_xor_cancel_left, BitVec.xor_comm d0 e0, bv_xor_cancel_left] at this
                exact this
              exact Or.inl (Or.inr (Or.inl ⟨hd0d1, hd0d1.symm.trans he1_eq.symm⟩))
            · have := congrArg (fun z => z ^^^ (d1 ^^^ e0)) h1
              rw [bv_xor_cancel_right, BitVec.xor_self] at this; exact absurd this hd0

/-! ### Lemma 7.2 & 7.3: Exact K_{2,3} Classification & K_{3,3} 2-Dim Plane Lock -/

def InPlane {s : Nat} (v1 v2 x : BitVec s) : Prop :=
  x = 0#s ∨ x = v1 ∨ x = v2 ∨ x = v1 ^^^ v2

private theorem valid4_same_d {s : Nat} {d c1 c2 : BitVec s} (_hd : d ≠ 0#s) (hc1 : c1 ≠ 0#s) (_hc2 : c2 ≠ 0#s)
    (hv : Valid4 d d c1 c2) : c1 = d ∨ c2 = d ∨ c2 = d ^^^ c1 := by
  rcases hv with (⟨_, h⟩ | ⟨_, h⟩ | ⟨h1, _⟩ | ⟨h1, _⟩) | ⟨_, h⟩ | ⟨_, h⟩
  · exact Or.inl h.symm
  · exact Or.inr (Or.inl h.symm)
  · exact Or.inl h1.symm
  · exact Or.inl h1.symm
  · exact Or.inr (Or.inr h)
  · exfalso
    have := congrArg (fun z => d ^^^ z) h
    rw [BitVec.xor_self, bv_xor_cancel_left] at this
    exact hc1 this.symm

private theorem valid4_same_both {s : Nat} {a c : BitVec s} (ha : a ≠ 0#s) (hc : c ≠ 0#s)
    (hv : Valid4 a a c c) : a = c := by
  rcases valid4_same_d ha hc hc hv with h | h | h
  · exact h.symm
  · exact h.symm
  · exfalso
    have := congrArg (fun z => z ^^^ c) h
    rw [BitVec.xor_self, bv_xor_cancel_right] at this
    exact ha this.symm

private theorem valid4_ne_d {s : Nat} {a b c d : BitVec s} (hne : a ≠ b) (hv : Valid4 a b c d) :
    c = d ∧ (a = c ∨ b = c ∨ b = a ^^^ c) := by
  rcases hv with (⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩) | ⟨h1, _⟩ | ⟨h1, h2⟩
  · exact absurd h1 hne
  · exact absurd h1 hne
  · exact ⟨h2, Or.inl h1⟩
  · exact ⟨h2, Or.inr (Or.inl h1)⟩
  · exact absurd h1 hne
  · exact ⟨h1, Or.inr (Or.inr h2)⟩

private theorem not_inPlane_ne {s : Nat} {v1 v2 x : BitVec s} (hx : ¬ InPlane v1 v2 x) :
    x ≠ 0#s ∧ x ≠ v1 ∧ x ≠ v2 ∧ x ≠ v1 ^^^ v2 :=
  ⟨fun h => hx (Or.inl h), fun h => hx (Or.inr (Or.inl h)),
   fun h => hx (Or.inr (Or.inr (Or.inl h))), fun h => hx (Or.inr (Or.inr (Or.inr h)))⟩

/-- Exact K_{2,3} classification: given nonzero distinct v1, v2 and nonzero distinct u11, u12
    and nonzero e0, e1, e2 satisfying the 3 Valid4 cycles of K_{2,3}, EITHER all 5 lie in
    P = {0, v1, v2, v1 ^^^ v2}, OR (u11 = v1 ∧ u12 = v2) and (e0, e1, e2) matches one of
    the 4 exact outside-P patterns! -/
theorem valid4_k23_classify {s : Nat}
    {v1 v2 u11 u12 e0 e1 e2 : BitVec s}
    (hv1 : v1 ≠ 0#s) (hv2 : v2 ≠ 0#s) (hv12 : v1 ≠ v2)
    (hu11 : u11 ≠ 0#s) (hu12 : u12 ≠ 0#s) (hu112 : u11 ≠ u12)
    (he0 : e0 ≠ 0#s) (he1 : e1 ≠ 0#s) (he2 : e2 ≠ 0#s)
    (hc01 : Valid4 v1 u11 e0 e1)
    (hc02 : Valid4 v2 u12 e0 e2)
    (hc12 : Valid4 (v1 ^^^ v2) (u11 ^^^ u12) e1 e2) :
    (InPlane v1 v2 u11 ∧ InPlane v1 v2 u12 ∧ InPlane v1 v2 e0 ∧ InPlane v1 v2 e1 ∧ InPlane v1 v2 e2) ∨
    (u11 = v1 ∧ u12 = v2 ∧
      ((e0 = v1 ∧ e2 = v1 ^^^ v2 ∧ ¬ InPlane v1 v2 e1) ∨
       (e0 = v2 ∧ e1 = v1 ^^^ v2 ∧ ¬ InPlane v1 v2 e2) ∨
       (e1 = v1 ∧ e2 = v2 ∧ ¬ InPlane v1 v2 e0) ∨
       (¬ InPlane v1 v2 e0 ∧ e1 = v1 ^^^ e0 ∧ e2 = v2 ^^^ e0))) := by
  have hv12_nz : v1 ^^^ v2 ≠ 0#s := bv_xor_ne_zero hv12
  have hu112_nz : u11 ^^^ u12 ≠ 0#s := bv_xor_ne_zero hu112
  have hP_xor : ∀ x y : BitVec s, InPlane v1 v2 x → InPlane v1 v2 y → InPlane v1 v2 (x ^^^ y) := by
    intro x y hx hy
    rcases hx with hx | hx | hx | hx <;> rcases hy with hy | hy | hy | hy <;> rw [hx, hy]
    · simp [InPlane]
    · simp [InPlane]
    · simp [InPlane]
    · simp [InPlane]
    · simp [InPlane]
    · rw [BitVec.xor_self]; exact Or.inl rfl
    · exact Or.inr (Or.inr (Or.inr rfl))
    · rw [bv_xor_cancel_left]; exact Or.inr (Or.inr (Or.inl rfl))
    · simp [InPlane]
    · rw [BitVec.xor_comm]; exact Or.inr (Or.inr (Or.inr rfl))
    · rw [BitVec.xor_self]; exact Or.inl rfl
    · rw [BitVec.xor_comm v1 v2, bv_xor_cancel_left]; exact Or.inr (Or.inl rfl)
    · simp [InPlane]
    · rw [BitVec.xor_comm v1 v2, bv_xor_cancel_right]; exact Or.inr (Or.inr (Or.inl rfl))
    · rw [bv_xor_cancel_right]; exact Or.inr (Or.inl rfl)
    · rw [BitVec.xor_self]; exact Or.inl rfl
  have heq3_inP : e0 = e1 → e1 = e2 → InPlane v1 v2 u11 ∧ InPlane v1 v2 u12 ∧ InPlane v1 v2 e0 := by
    intro h01 h12
    subst e1; subst e2
    by_cases hP : InPlane v1 v2 e0
    · rcases hP with hP | hP | hP | hP <;> subst e0
      · exact absurd rfl he0
      · have hu12P : InPlane v1 v2 u12 := by
          have hne : v2 ≠ u12 := fun heq => hv12 (valid4_same_both hv2 hv1 (heq ▸ hc02)).symm
          rcases (valid4_ne_d hne hc02).2 with h | h | h
          · exact absurd h.symm hv12
          · exact h ▸ Or.inr (Or.inl rfl)
          · exact h ▸ (by rw [BitVec.xor_comm]; exact Or.inr (Or.inr (Or.inr rfl)))
        have hsumP : InPlane v1 v2 (u11 ^^^ u12) := by
          have hv12_ne : v1 ^^^ v2 ≠ v1 := by
            intro h; have := congrArg (fun z => v1 ^^^ z) h
            rw [bv_xor_cancel_left, BitVec.xor_self] at this; exact hv2 this
          have hne : v1 ^^^ v2 ≠ u11 ^^^ u12 := fun heq => hv12_ne (valid4_same_both hv12_nz hv1 (heq ▸ hc12))
          rcases (valid4_ne_d hne hc12).2 with h | h | h
          · exact absurd h hv12_ne
          · exact h ▸ Or.inr (Or.inl rfl)
          · exact h ▸ (by rw [BitVec.xor_comm v1 v2, bv_xor_cancel_right]; exact Or.inr (Or.inr (Or.inl rfl)))
        have hu11P : InPlane v1 v2 u11 := by
          have heq : u11 = (u11 ^^^ u12) ^^^ u12 := (bv_xor_cancel_right u11 u12).symm
          rw [heq]; exact hP_xor _ _ hsumP hu12P
        exact ⟨hu11P, hu12P, Or.inr (Or.inl rfl)⟩
      · have hu11P : InPlane v1 v2 u11 := by
          have hne : v1 ≠ u11 := fun heq => hv12 (valid4_same_both hv1 hv2 (heq ▸ hc01))
          rcases (valid4_ne_d hne hc01).2 with h | h | h
          · exact absurd h hv12
          · exact h ▸ Or.inr (Or.inr (Or.inl rfl))
          · exact h ▸ Or.inr (Or.inr (Or.inr rfl))
        have hsumP : InPlane v1 v2 (u11 ^^^ u12) := by
          have hv12_ne : v1 ^^^ v2 ≠ v2 := by
            intro h; have := congrArg (fun z => z ^^^ v2) h
            rw [bv_xor_cancel_right, BitVec.xor_self] at this; exact hv1 this
          have hne : v1 ^^^ v2 ≠ u11 ^^^ u12 := fun heq => hv12_ne (valid4_same_both hv12_nz hv2 (heq ▸ hc12))
          rcases (valid4_ne_d hne hc12).2 with h | h | h
          · exact absurd h hv12_ne
          · exact h ▸ Or.inr (Or.inr (Or.inl rfl))
          · exact h ▸ (by rw [bv_xor_cancel_right]; exact Or.inr (Or.inl rfl))
        have hu12P : InPlane v1 v2 u12 := by
          have heq : u12 = u11 ^^^ (u11 ^^^ u12) := (bv_xor_cancel_left u11 u12).symm
          rw [heq]; exact hP_xor _ _ hu11P hsumP
        exact ⟨hu11P, hu12P, Or.inr (Or.inr (Or.inl rfl))⟩
      · have hv1_ne : v1 ≠ v1 ^^^ v2 := by
          intro h; have := congrArg (fun z => v1 ^^^ z) h
          rw [BitVec.xor_self, bv_xor_cancel_left] at this; exact hv2 this.symm
        have hv2_ne : v2 ≠ v1 ^^^ v2 := by
          intro h; have := congrArg (fun z => z ^^^ v2) h
          rw [BitVec.xor_self, bv_xor_cancel_right] at this; exact hv1 this.symm
        have hu11P : InPlane v1 v2 u11 := by
          have hne : v1 ≠ u11 := fun heq => hv1_ne (valid4_same_both hv1 hv12_nz (heq ▸ hc01))
          rcases (valid4_ne_d hne hc01).2 with h | h | h
          · exact absurd h hv1_ne
          · exact h ▸ Or.inr (Or.inr (Or.inr rfl))
          · exact h ▸ (by rw [bv_xor_cancel_left]; exact Or.inr (Or.inr (Or.inl rfl)))
        have hu12P : InPlane v1 v2 u12 := by
          have hne : v2 ≠ u12 := fun heq => hv2_ne (valid4_same_both hv2 hv12_nz (heq ▸ hc02))
          rcases (valid4_ne_d hne hc02).2 with h | h | h
          · exact absurd h hv2_ne
          · exact h ▸ Or.inr (Or.inr (Or.inr rfl))
          · exact h ▸ (by rw [BitVec.xor_comm v1 v2, bv_xor_cancel_left]; exact Or.inr (Or.inl rfl))
        exact ⟨hu11P, hu12P, Or.inr (Or.inr (Or.inr rfl))⟩
    · -- e0 not in P: then u11 != v1, u12 != v2, u11^u12 != v1^v2 (by valid4_same_both!)
      have hnP := not_inPlane_ne hP
      have h1 : v1 ≠ u11 := fun heq => hnP.2.1 (valid4_same_both hv1 he0 (heq ▸ hc01)).symm
      have h2 : v2 ≠ u12 := fun heq => hnP.2.2.1 (valid4_same_both hv2 he0 (heq ▸ hc02)).symm
      have h3 : v1 ^^^ v2 ≠ u11 ^^^ u12 := fun heq => hnP.2.2.2 (valid4_same_both hv12_nz he0 (heq ▸ hc12)).symm
      have hr1 := (valid4_ne_d h1 hc01).2
      have hr2 := (valid4_ne_d h2 hc02).2
      have hr3 := (valid4_ne_d h3 hc12).2
      have hu11_c : u11 = e0 ∨ u11 = v1 ^^^ e0 := by
        rcases hr1 with hh | hh | hh
        · exact absurd hh.symm hnP.2.1
        · exact Or.inl hh
        · exact Or.inr hh
      have hu12_c : u12 = e0 ∨ u12 = v2 ^^^ e0 := by
        rcases hr2 with hh | hh | hh
        · exact absurd hh.symm hnP.2.2.1
        · exact Or.inl hh
        · exact Or.inr hh
      have hu12_s : u11 ^^^ u12 = e0 ∨ u11 ^^^ u12 = (v1 ^^^ v2) ^^^ e0 := by
        rcases hr3 with hh | hh | hh
        · exact absurd hh.symm hnP.2.2.2
        · exact Or.inl hh
        · exact Or.inr hh
      -- Contradiction: u11 ^^^ u12 lies in P, yet also in e0 ^^^ P!
      exfalso
      rcases hu11_c with hu11' | hu11' <;> subst u11 <;> rcases hu12_c with hu12' | hu12' <;> subst u12
      · exact hu112 rfl
      · rcases hu12_s with hs | hs
        · rw [BitVec.xor_comm v2 e0, bv_xor_cancel_left] at hs; exact hnP.2.2.1 hs.symm
        · rw [BitVec.xor_comm v2 e0, bv_xor_cancel_left] at hs
          have := congrArg (fun z => v2 ^^^ z) hs
          rw [BitVec.xor_self, BitVec.xor_comm v1 v2, BitVec.xor_assoc v2 v1, bv_xor_cancel_left] at this
          have : e0 = v1 := bv_eq_of_xor_eq_zero (by rw [BitVec.xor_comm]; exact this.symm)
          exact hnP.2.1 this
      · rcases hu12_s with hs | hs
        · rw [bv_xor_cancel_right] at hs; exact hnP.2.1 hs.symm
        · rw [bv_xor_cancel_right] at hs
          have := congrArg (fun z => v1 ^^^ z) hs
          rw [BitVec.xor_self, BitVec.xor_assoc v1 v2, bv_xor_cancel_left] at this
          have : e0 = v2 := bv_eq_of_xor_eq_zero (by rw [BitVec.xor_comm]; exact this.symm)
          exact hnP.2.2.1 this
      · have hsum : (v1 ^^^ e0) ^^^ (v2 ^^^ e0) = v1 ^^^ v2 := by
          rw [BitVec.xor_assoc v1 e0, ← BitVec.xor_assoc e0 v2, BitVec.xor_comm e0 v2,
              BitVec.xor_assoc v2 e0, BitVec.xor_self, BitVec.xor_zero]
        rw [hsum] at hu12_s
        rcases hu12_s with hs | hs
        · exact hnP.2.2.2 hs.symm
        · have := congrArg (fun z => (v1 ^^^ v2) ^^^ z) hs
          rw [BitVec.xor_self, bv_xor_cancel_left] at this
          exact he0 this.symm
  by_cases hsame : u11 = v1 ∧ u12 = v2
  · rcases hsame with ⟨hu11', hu12'⟩; subst u11; subst u12
    by_cases hallP : InPlane v1 v2 e0 ∧ InPlane v1 v2 e1 ∧ InPlane v1 v2 e2
    · exact Or.inl ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), hallP.1, hallP.2.1, hallP.2.2⟩
    · refine Or.inr ⟨rfl, rfl, ?_⟩
      have hr01 := valid4_same_d hv1 he0 he1 hc01
      have hr02 := valid4_same_d hv2 he0 he2 hc02
      have hr12 := valid4_same_d hv12_nz he1 he2 hc12
      have hP1 : InPlane v1 v2 v1 := Or.inr (Or.inl rfl)
      have hP2 : InPlane v1 v2 v2 := Or.inr (Or.inr (Or.inl rfl))
      have hP12 : InPlane v1 v2 (v1 ^^^ v2) := Or.inr (Or.inr (Or.inr rfl))
      rcases hr01 with h1 | h1 | h1
      · rcases hr02 with h2 | h2 | h2
        · exact absurd (h1.symm.trans h2) hv12
        · rcases hr12 with h3 | h3 | h3
          · exfalso; exact hallP ⟨h1 ▸ hP1, h3 ▸ hP12, h2 ▸ hP2⟩
          · exfalso; have := h2.symm.trans h3
            have h0 := congrArg (fun z => z ^^^ v2) this
            rw [BitVec.xor_self, bv_xor_cancel_right] at h0; exact hv1 h0.symm
          · exfalso
            have h3' : e1 = v1 := by
              rw [h2] at h3
              have := congrArg (fun z => (v1 ^^^ v2) ^^^ z) h3
              rw [bv_xor_cancel_left, BitVec.xor_comm v1 v2, BitVec.xor_comm v2 v1, bv_xor_cancel_right] at this
              exact this.symm
            exact hallP ⟨h1 ▸ hP1, h3' ▸ hP1, h2 ▸ hP2⟩
        · have he2_eq : e2 = v1 ^^^ v2 := by rw [h2, h1, BitVec.xor_comm]
          by_cases he1P : InPlane v1 v2 e1
          · exfalso; exact hallP ⟨h1 ▸ hP1, he1P, he2_eq ▸ hP12⟩
          · exact Or.inl ⟨h1, he2_eq, he1P⟩
      · rcases hr02 with h2 | h2 | h2
        · rcases hr12 with h3 | h3 | h3
          · exfalso; have := h1.symm.trans h3
            have h0 := congrArg (fun z => v1 ^^^ z) this
            rw [BitVec.xor_self, bv_xor_cancel_left] at h0; exact hv2 h0.symm
          · exfalso; exact hallP ⟨h2 ▸ hP2, h1 ▸ hP1, h3 ▸ hP12⟩
          · exfalso
            have h3' : e2 = v2 := by rw [h3, h1, BitVec.xor_comm v1 v2, bv_xor_cancel_right]
            exact hallP ⟨h2 ▸ hP2, h1 ▸ hP1, h3' ▸ hP2⟩
        · by_cases he0P : InPlane v1 v2 e0
          · exfalso; exact hallP ⟨he0P, h1 ▸ hP1, h2 ▸ hP2⟩
          · exact Or.inr (Or.inr (Or.inl ⟨h1, h2, he0P⟩))
        · rcases hr12 with h3 | h3 | h3
          · exfalso; have := h1.symm.trans h3
            have h0 := congrArg (fun z => v1 ^^^ z) this
            rw [BitVec.xor_self, bv_xor_cancel_left] at h0; exact hv2 h0.symm
          · exfalso
            have he0_eq : e0 = v1 := by
              rw [h3] at h2
              have := congrArg (fun z => v2 ^^^ z) h2
              rw [bv_xor_cancel_left, BitVec.xor_comm v1 v2, bv_xor_cancel_left] at this
              exact this.symm
            exact hallP ⟨he0_eq ▸ hP1, h1 ▸ hP1, h3 ▸ hP12⟩
          · exfalso
            rw [h1, BitVec.xor_comm v1 v2, bv_xor_cancel_right] at h3
            rw [h3] at h2
            have := congrArg (fun z => v2 ^^^ z) h2
            rw [BitVec.xor_self, bv_xor_cancel_left] at this
            exact he0 this.symm
      · rcases hr02 with h2 | h2 | h2
        · have he1_eq : e1 = v1 ^^^ v2 := by rw [h1, h2]
          by_cases he2P : InPlane v1 v2 e2
          · exfalso; exact hallP ⟨h2 ▸ hP2, he1_eq ▸ hP12, he2P⟩
          · exact Or.inr (Or.inl ⟨h2, he1_eq, he2P⟩)
        · rcases hr12 with h3 | h3 | h3
          · exfalso
            have he0_eq : e0 = v2 := by
              rw [h3] at h1
              have := congrArg (fun z => v1 ^^^ z) h1
              rw [bv_xor_cancel_left, bv_xor_cancel_left] at this
              exact this.symm
            exact hallP ⟨he0_eq ▸ hP2, h3 ▸ hP12, h2 ▸ hP2⟩
          · exfalso; have := h2.symm.trans h3
            have h0 := congrArg (fun z => z ^^^ v2) this
            rw [BitVec.xor_self, bv_xor_cancel_right] at h0; exact hv1 h0.symm
          · exfalso
            rw [h2, h1] at h3
            have h4 : (v1 ^^^ v2) ^^^ (v1 ^^^ e0) = v2 ^^^ e0 := by
              rw [BitVec.xor_assoc v1 v2, ← BitVec.xor_assoc v2 v1, BitVec.xor_comm v2 v1,
                  BitVec.xor_assoc v1 v2, ← BitVec.xor_assoc v1 v1, BitVec.xor_self, BitVec.zero_xor]
            rw [h4] at h3
            have := congrArg (fun z => v2 ^^^ z) h3
            rw [BitVec.xor_self, bv_xor_cancel_left] at this
            exact he0 this.symm
        · by_cases he0P : InPlane v1 v2 e0
          · exfalso
            exact hallP ⟨he0P, h1 ▸ hP_xor v1 e0 hP1 he0P, h2 ▸ hP_xor v2 e0 hP2 he0P⟩
          · exact Or.inr (Or.inr (Or.inr ⟨he0P, h1, h2⟩))
  · have htwo : e0 = e1 ∧ e1 = e2 := by
      by_cases h1 : v1 = u11
      · have h2 : v2 ≠ u12 := fun heq => hsame ⟨h1.symm, heq.symm⟩
        have h3 : v1 ^^^ v2 ≠ u11 ^^^ u12 := by
          intro h; rw [← h1] at h
          have := congrArg (fun z => v1 ^^^ z) h
          rw [bv_xor_cancel_left, bv_xor_cancel_left] at this; exact h2 this
        have he02 := (valid4_ne_d h2 hc02).1
        have he12 := (valid4_ne_d h3 hc12).1
        exact ⟨he02.trans he12.symm, he12⟩
      · by_cases h2 : v2 = u12
        · have h3 : v1 ^^^ v2 ≠ u11 ^^^ u12 := by
            intro h; rw [← h2] at h
            have := congrArg (fun z => z ^^^ v2) h
            rw [bv_xor_cancel_right, bv_xor_cancel_right] at this; exact h1 this
          have he01 := (valid4_ne_d h1 hc01).1
          have he12 := (valid4_ne_d h3 hc12).1
          exact ⟨he01, he12⟩
        · exact ⟨(valid4_ne_d h1 hc01).1, (valid4_ne_d h1 hc01).1.symm.trans (valid4_ne_d h2 hc02).1⟩
    have h3 := heq3_inP htwo.1 htwo.2
    exact Or.inl ⟨h3.1, h3.2.1, h3.2.2, htwo.1 ▸ h3.2.2, (htwo.1.trans htwo.2) ▸ h3.2.2⟩

private theorem inPlane_xor {s : Nat} {v1 v2 x y : BitVec s}
    (hx : InPlane v1 v2 x) (hy : InPlane v1 v2 y) : InPlane v1 v2 (x ^^^ y) := by
  rcases hx with hx | hx | hx | hx <;> rcases hy with hy | hy | hy | hy <;> rw [hx, hy]
  · simp [InPlane]
  · simp [InPlane]
  · simp [InPlane]
  · simp [InPlane]
  · simp [InPlane]
  · rw [BitVec.xor_self]; exact Or.inl rfl
  · exact Or.inr (Or.inr (Or.inr rfl))
  · rw [bv_xor_cancel_left]; exact Or.inr (Or.inr (Or.inl rfl))
  · simp [InPlane]
  · rw [BitVec.xor_comm]; exact Or.inr (Or.inr (Or.inr rfl))
  · rw [BitVec.xor_self]; exact Or.inl rfl
  · rw [BitVec.xor_comm v1 v2, bv_xor_cancel_left]; exact Or.inr (Or.inl rfl)
  · simp [InPlane]
  · rw [BitVec.xor_comm v1 v2, bv_xor_cancel_right]; exact Or.inr (Or.inr (Or.inl rfl))
  · rw [bv_xor_cancel_right]; exact Or.inr (Or.inl rfl)
  · rw [BitVec.xor_self]; exact Or.inl rfl

private theorem xor_inPlane_not_inPlane {s : Nat} {v1 v2 a x : BitVec s}
    (ha : InPlane v1 v2 a) (hx : ¬ InPlane v1 v2 x) : ¬ InPlane v1 v2 (a ^^^ x) := by
  intro hax; apply hx
  have heq : x = a ^^^ (a ^^^ x) := (bv_xor_cancel_left a x).symm
  rw [heq]; exact inPlane_xor ha hax

private theorem k33_no_row_outside_plane {s : Nat}
    {v1 v2 a0 a1 a2 b0 b1 b2 x1 x2 : BitVec s}
    (hv1 : v1 ≠ 0#s) (hv2 : v2 ≠ 0#s) (hv12 : v1 ≠ v2)
    (hx1 : x1 ≠ 0#s) (hx2 : x2 ≠ 0#s) (hx12 : x1 ≠ x2)
    (ha0 : a0 ≠ 0#s) (ha1 : a1 ≠ 0#s) (ha2 : a2 ≠ 0#s)
    (hb0 : b0 ≠ 0#s) (hb1 : b1 ≠ 0#s) (hb2 : b2 ≠ 0#s)
    (hab0 : a0 ≠ b0) (hab1 : a1 ≠ b1) (hab2 : a2 ≠ b2)
    (hb01 : Valid4 v1 x1 b0 b1) (hb02 : Valid4 v2 x2 b0 b2) (hb12 : Valid4 (v1 ^^^ v2) (x1 ^^^ x2) b1 b2)
    (hg01 : Valid4 v1 x1 (a0 ^^^ b0) (a1 ^^^ b1)) (hg02 : Valid4 v2 x2 (a0 ^^^ b0) (a2 ^^^ b2))
    (hg12 : Valid4 (v1 ^^^ v2) (x1 ^^^ x2) (a1 ^^^ b1) (a2 ^^^ b2))
    (hout : (a0 = v1 ∧ a2 = v1 ^^^ v2 ∧ ¬ InPlane v1 v2 a1) ∨
            (a0 = v2 ∧ a1 = v1 ^^^ v2 ∧ ¬ InPlane v1 v2 a2) ∨
            (a1 = v1 ∧ a2 = v2 ∧ ¬ InPlane v1 v2 a0) ∨
            (¬ InPlane v1 v2 a0 ∧ a1 = v1 ^^^ a0 ∧ a2 = v2 ^^^ a0)) :
    False := by
  have hP1 : InPlane v1 v2 v1 := Or.inr (Or.inl rfl)
  have hP2 : InPlane v1 v2 v2 := Or.inr (Or.inr (Or.inl rfl))
  have hP12 : InPlane v1 v2 (v1 ^^^ v2) := Or.inr (Or.inr (Or.inr rfl))
  have hgb0 : a0 ^^^ b0 ≠ 0#s := bv_xor_ne_zero hab0
  have hgb1 : a1 ^^^ b1 ≠ 0#s := bv_xor_ne_zero hab1
  have hgb2 : a2 ^^^ b2 ≠ 0#s := bv_xor_ne_zero hab2
  have hcb := valid4_k23_classify hv1 hv2 hv12 hx1 hx2 hx12 hb0 hb1 hb2 hb01 hb02 hb12
  have hcg := valid4_k23_classify hv1 hv2 hv12 hx1 hx2 hx12 hgb0 hgb1 hgb2 hg01 hg02 hg12
  have hnot_both_in : ∀ p q r : BitVec s,
      (InPlane v1 v2 p ∧ InPlane v1 v2 q ∧ InPlane v1 v2 r) →
      (InPlane v1 v2 (a0 ^^^ p) ∧ InPlane v1 v2 (a1 ^^^ q) ∧ InPlane v1 v2 (a2 ^^^ r)) → False := by
    intro p q r hp hq
    have ha0P : InPlane v1 v2 a0 := by rw [← bv_xor_cancel_right a0 p]; exact inPlane_xor hq.1 hp.1
    have ha1P : InPlane v1 v2 a1 := by rw [← bv_xor_cancel_right a1 q]; exact inPlane_xor hq.2.1 hp.2.1
    have ha2P : InPlane v1 v2 a2 := by rw [← bv_xor_cancel_right a2 r]; exact inPlane_xor hq.2.2 hp.2.2
    rcases hout with ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨h, _, _⟩
    · exact h ha1P
    · exact h ha2P
    · exact h ha0P
    · exact h ha0P
  have h_xor_out_l : ∀ p q : BitVec s, InPlane v1 v2 p → ¬ InPlane v1 v2 q → ¬ InPlane v1 v2 (q ^^^ p) := by
    intro p q hp hq; rw [BitVec.xor_comm]; exact xor_inPlane_not_inPlane hp hq
  rcases hcb with hbIn | ⟨hx1_eq, hx2_eq, hbout⟩
  · rcases hcg with hgIn | ⟨hx1_eq, hx2_eq, hgout⟩
    · exact hnot_both_in b0 b1 b2 ⟨hbIn.2.2.1, hbIn.2.2.2.1, hbIn.2.2.2.2⟩ ⟨hgIn.2.2.1, hgIn.2.2.2.1, hgIn.2.2.2.2⟩
    · subst x1; subst x2
      have hb0P := hbIn.2.2.1; have hb1P := hbIn.2.2.2.1; have hb2P := hbIn.2.2.2.2
      rcases hout with ⟨ha0', ha2', hna1⟩ | ⟨ha0', ha1', hna2⟩ | ⟨ha1', ha2', hna0⟩ | ⟨hna0, ha1', ha2'⟩
      · subst a0; subst a2
        have hn1 := h_xor_out_l b1 a1 hb1P hna1
        rcases hgout with ⟨h0, _, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _, _⟩ | ⟨hn0, _, _⟩
        · have := congrArg (fun z => v1 ^^^ z) h0; rw [bv_xor_cancel_left, BitVec.xor_self] at this; exact hb0 this
        · exact hn1 (h1 ▸ hP12)
        · exact hn1 (by rw [h1]; exact hP1)
        · exact hn0 (inPlane_xor hP1 hb0P)
      · subst a0; subst a1
        have hn2 := h_xor_out_l b2 a2 hb2P hna2
        rcases hgout with ⟨_, h2, _⟩ | ⟨h0, _, _⟩ | ⟨_, h2, _⟩ | ⟨hn0, _, _⟩
        · exact hn2 (h2 ▸ hP12)
        · have := congrArg (fun z => v2 ^^^ z) h0; rw [bv_xor_cancel_left, BitVec.xor_self] at this; exact hb0 this
        · exact hn2 (h2 ▸ hP2)
        · exact hn0 (inPlane_xor hP2 hb0P)
      · subst a1; subst a2
        have hn0 := h_xor_out_l b0 a0 hb0P hna0
        rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨h1, _, _⟩ | ⟨_, h1, _⟩
        · exact hn0 (h0 ▸ hP1)
        · exact hn0 (h0 ▸ hP2)
        · have := congrArg (fun z => v1 ^^^ z) h1; rw [bv_xor_cancel_left, BitVec.xor_self] at this; exact hb1 this
        · have t := congrArg (fun z => v1 ^^^ z) h1; rw [bv_xor_cancel_left, bv_xor_cancel_left] at t
          exact hn0 (t ▸ hb1P)
      · subst a1; subst a2
        have hn0 := h_xor_out_l b0 a0 hb0P hna0
        have hn1 := h_xor_out_l b1 (v1 ^^^ a0) hb1P (xor_inPlane_not_inPlane hP1 hna0)
        rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨h1, _, _⟩ | ⟨_, h1, h2⟩
        · exact hn0 (h0 ▸ hP1)
        · exact hn0 (h0 ▸ hP2)
        · exact hn1 (by rw [h1]; exact hP1)
        · have hb10 : b1 = b0 := by
            rw [BitVec.xor_assoc v1 a0 b1] at h1
            have t1 := congrArg (fun z => v1 ^^^ z) h1; rw [bv_xor_cancel_left, bv_xor_cancel_left] at t1
            have t2 := congrArg (fun z => a0 ^^^ z) t1; simpa [bv_xor_cancel_left] using t2
          have hb20 : b2 = b0 := by
            rw [BitVec.xor_assoc v2 a0 b2] at h2
            have t1 := congrArg (fun z => v2 ^^^ z) h2; rw [bv_xor_cancel_left, bv_xor_cancel_left] at t1
            have t2 := congrArg (fun z => a0 ^^^ z) t1; simpa [bv_xor_cancel_left] using t2
          exact hv12 ((valid4_same_both hv1 hb0 (hb10 ▸ hb01)).trans (valid4_same_both hv2 hb0 (hb20 ▸ hb02)).symm)
  · subst x1; subst x2
    rcases hcg with hgIn | ⟨_, _, hgout⟩
    · have hg0P := hgIn.2.2.1; have hg1P := hgIn.2.2.2.1; have hg2P := hgIn.2.2.2.2
      rcases hout with ⟨ha0', ha2', hna1⟩ | ⟨ha0', ha1', hna2⟩ | ⟨ha1', ha2', hna0⟩ | ⟨hna0, ha1', ha2'⟩
      · subst a0; subst a2
        have hn1 : ¬ InPlane v1 v2 b1 := by rw [← bv_xor_cancel_left a1 b1]; exact h_xor_out_l _ a1 hg1P hna1
        rcases hbout with ⟨h0, _, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _, _⟩ | ⟨hn0, _, _⟩
        · exact hab0 h0.symm
        · exact hn1 (h1 ▸ hP12)
        · exact hn1 (by rw [h1]; exact hP1)
        · exact hn0 (by rw [← bv_xor_cancel_left v1 b0]; exact inPlane_xor hP1 hg0P)
      · subst a0; subst a1
        have hn2 : ¬ InPlane v1 v2 b2 := by rw [← bv_xor_cancel_left a2 b2]; exact h_xor_out_l _ a2 hg2P hna2
        rcases hbout with ⟨_, h2, _⟩ | ⟨h0, _, _⟩ | ⟨_, h2, _⟩ | ⟨hn0, _, _⟩
        · exact hn2 (h2 ▸ hP12)
        · exact hab0 h0.symm
        · exact hn2 (h2 ▸ hP2)
        · exact hn0 (by rw [← bv_xor_cancel_left v2 b0]; exact inPlane_xor hP2 hg0P)
      · subst a1; subst a2
        have hn0 : ¬ InPlane v1 v2 b0 := by rw [← bv_xor_cancel_left a0 b0]; exact h_xor_out_l _ a0 hg0P hna0
        rcases hbout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨h1, _, _⟩ | ⟨_, h1, _⟩
        · exact hn0 (h0 ▸ hP1)
        · exact hn0 (h0 ▸ hP2)
        · exact hab1 h1.symm
        · have t := congrArg (fun z => v1 ^^^ z) h1; rw [bv_xor_cancel_left] at t
          exact hn0 (t ▸ hg1P)
      · subst a1; subst a2
        have hn0 : ¬ InPlane v1 v2 b0 := by rw [← bv_xor_cancel_left a0 b0]; exact h_xor_out_l _ a0 hg0P hna0
        have hn1 : ¬ InPlane v1 v2 b1 := by
          rw [← bv_xor_cancel_left (v1 ^^^ a0) b1]
          exact h_xor_out_l _ (v1 ^^^ a0) hg1P (xor_inPlane_not_inPlane hP1 hna0)
        rcases hbout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨h1, _, _⟩ | ⟨_, h1, h2⟩
        · exact hn0 (h0 ▸ hP1)
        · exact hn0 (h0 ▸ hP2)
        · exact hn1 (by rw [h1]; exact hP1)
        · have hg10 : (v1 ^^^ a0) ^^^ b1 = a0 ^^^ b0 := by
            rw [h1]; exact bv_xor_cancel_mid v1 a0 b0
          have hg20 : (v2 ^^^ a0) ^^^ b2 = a0 ^^^ b0 := by
            rw [h2]; exact bv_xor_cancel_mid v2 a0 b0
          exact hv12 ((valid4_same_both hv1 hgb0 (hg10 ▸ hg01)).trans (valid4_same_both hv2 hgb0 (hg20 ▸ hg02)).symm)
    · rcases hout with ⟨ha0', ha2', hna1⟩ | ⟨ha0', ha1', hna2⟩ | ⟨ha1', ha2', hna0⟩ | ⟨hna0, ha1', ha2'⟩
      · subst a0; subst a2
        rcases hbout with ⟨hb0', _, _⟩ | ⟨hb0', hb1', hnb2⟩ | ⟨hb1', hb2', hnb0⟩ | ⟨hnb0, hb1', hb2'⟩
        · exact hab0 hb0'.symm
        · have hg0P : InPlane v1 v2 (v1 ^^^ b0) := inPlane_xor hP1 (by rw [hb0']; exact hP2)
          have hng1 : ¬ InPlane v1 v2 (a1 ^^^ b1) := h_xor_out_l b1 a1 (by rw [hb1']; exact hP12) hna1
          have hng2 : ¬ InPlane v1 v2 ((v1 ^^^ v2) ^^^ b2) := xor_inPlane_not_inPlane hP12 hnb2
          rcases hgout with ⟨_, h2, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _, _⟩ | ⟨hn0, _, _⟩
          · exact hng2 (by rw [h2]; exact hP12)
          · exact hng1 (by rw [h1]; exact hP12)
          · exact hng1 (by rw [h1]; exact hP1)
          · exact hn0 hg0P
        · have hng0 : ¬ InPlane v1 v2 (v1 ^^^ b0) := xor_inPlane_not_inPlane hP1 hnb0
          have hng1 : ¬ InPlane v1 v2 (a1 ^^^ b1) := h_xor_out_l b1 a1 (by rw [hb1']; exact hP1) hna1
          have hg2P : InPlane v1 v2 ((v1 ^^^ v2) ^^^ b2) := inPlane_xor hP12 (by rw [hb2']; exact hP2)
          rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨h1, _, _⟩ | ⟨hn0, _, h2⟩
          · exact hng0 (by rw [h0]; exact hP1)
          · exact hng0 (by rw [h0]; exact hP2)
          · exact hng1 (by rw [h1]; exact hP1)
          · exact xor_inPlane_not_inPlane hP2 hn0 (by rw [← h2]; exact hg2P)
        · have hng0 : ¬ InPlane v1 v2 (v1 ^^^ b0) := xor_inPlane_not_inPlane hP1 hnb0
          have hng2 : ¬ InPlane v1 v2 ((v1 ^^^ v2) ^^^ b2) := xor_inPlane_not_inPlane hP12 (by rw [hb2']; exact xor_inPlane_not_inPlane hP2 hnb0)
          rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨_, h2, _⟩ | ⟨_, _, h2⟩
          · exact hng0 (by rw [h0]; exact hP1)
          · exact hng0 (by rw [h0]; exact hP2)
          · exact hng2 (by rw [h2]; exact hP2)
          · rw [hb2'] at h2
            have hL : (v1 ^^^ v2) ^^^ (v2 ^^^ b0) = v1 ^^^ b0 := by
              rw [BitVec.xor_assoc v1 v2, ← BitVec.xor_assoc v2 v2, BitVec.xor_self, BitVec.zero_xor]
            rw [hL] at h2
            have := congrArg (fun z => z ^^^ (v1 ^^^ b0)) h2
            rw [BitVec.xor_self, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero] at this
            exact hv2 this.symm
      · subst a0; subst a1
        rcases hbout with ⟨hb0', hb2', hnb1⟩ | ⟨hb0', _, _⟩ | ⟨hb1', hb2', hnb0⟩ | ⟨hnb0, hb1', hb2'⟩
        · have hg0P : InPlane v1 v2 (v2 ^^^ b0) := inPlane_xor hP2 (by rw [hb0']; exact hP1)
          have hng1 : ¬ InPlane v1 v2 ((v1 ^^^ v2) ^^^ b1) := xor_inPlane_not_inPlane hP12 hnb1
          have hng2 : ¬ InPlane v1 v2 (a2 ^^^ b2) := h_xor_out_l b2 a2 (by rw [hb2']; exact hP12) hna2
          rcases hgout with ⟨_, h2, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _, _⟩ | ⟨hn0, _, _⟩
          · exact hng2 (by rw [h2]; exact hP12)
          · exact hng1 (by rw [h1]; exact hP12)
          · exact hng1 (by rw [h1]; exact hP1)
          · exact hn0 hg0P
        · exact hab0 hb0'.symm
        · have hng0 : ¬ InPlane v1 v2 (v2 ^^^ b0) := xor_inPlane_not_inPlane hP2 hnb0
          have hg1P : InPlane v1 v2 ((v1 ^^^ v2) ^^^ b1) := inPlane_xor hP12 (by rw [hb1']; exact hP1)
          have hng2 : ¬ InPlane v1 v2 (a2 ^^^ b2) := h_xor_out_l b2 a2 (by rw [hb2']; exact hP2) hna2
          rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨_, h2, _⟩ | ⟨hn0, h1, _⟩
          · exact hng0 (by rw [h0]; exact hP1)
          · exact hng0 (by rw [h0]; exact hP2)
          · exact hng2 (by rw [h2]; exact hP2)
          · exact xor_inPlane_not_inPlane hP1 hn0 (by rw [← h1]; exact hg1P)
        · have hng0 : ¬ InPlane v1 v2 (v2 ^^^ b0) := xor_inPlane_not_inPlane hP2 hnb0
          have hng1 : ¬ InPlane v1 v2 ((v1 ^^^ v2) ^^^ b1) := xor_inPlane_not_inPlane hP12 (by rw [hb1']; exact xor_inPlane_not_inPlane hP1 hnb0)
          rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨h1, _, _⟩ | ⟨_, h1, _⟩
          · exact hng0 (by rw [h0]; exact hP1)
          · exact hng0 (by rw [h0]; exact hP2)
          · exact hng1 (by rw [h1]; exact hP1)
          · rw [hb1'] at h1
            have hL : (v1 ^^^ v2) ^^^ (v1 ^^^ b0) = v2 ^^^ b0 := by
              rw [BitVec.xor_comm v1 v2, BitVec.xor_assoc v2 v1, ← BitVec.xor_assoc v1 v1,
                  BitVec.xor_self, BitVec.zero_xor]
            rw [hL] at h1
            have := congrArg (fun z => z ^^^ (v2 ^^^ b0)) h1
            rw [BitVec.xor_self, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero] at this
            exact hv1 this.symm
      · subst a1; subst a2
        rcases hbout with ⟨hb0', hb2', hnb1⟩ | ⟨hb0', hb1', hnb2⟩ | ⟨hb1', _, _⟩ | ⟨hnb0, hb1', hb2'⟩
        · have hng0 : ¬ InPlane v1 v2 (a0 ^^^ b0) := h_xor_out_l b0 a0 (by rw [hb0']; exact hP1) hna0
          have hng1 : ¬ InPlane v1 v2 (v1 ^^^ b1) := xor_inPlane_not_inPlane hP1 hnb1
          have hg2P : InPlane v1 v2 (v2 ^^^ b2) := inPlane_xor hP2 (by rw [hb2']; exact hP12)
          rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨h1, _, _⟩ | ⟨hn0, _, h2⟩
          · exact hng0 (by rw [h0]; exact hP1)
          · exact hng0 (by rw [h0]; exact hP2)
          · exact hng1 (by rw [h1]; exact hP1)
          · exact xor_inPlane_not_inPlane hP2 hn0 (by rw [← h2]; exact hg2P)
        · have hng0 : ¬ InPlane v1 v2 (a0 ^^^ b0) := h_xor_out_l b0 a0 (by rw [hb0']; exact hP2) hna0
          have hg1P : InPlane v1 v2 (v1 ^^^ b1) := inPlane_xor hP1 (by rw [hb1']; exact hP12)
          have hng2 : ¬ InPlane v1 v2 (v2 ^^^ b2) := xor_inPlane_not_inPlane hP2 hnb2
          rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨_, h2, _⟩ | ⟨hn0, h1, _⟩
          · exact hng0 (by rw [h0]; exact hP1)
          · exact hng0 (by rw [h0]; exact hP2)
          · exact hng2 (by rw [h2]; exact hP2)
          · exact xor_inPlane_not_inPlane hP1 hn0 (by rw [← h1]; exact hg1P)
        · exact hab1 hb1'.symm
        · have hng1 : ¬ InPlane v1 v2 (v1 ^^^ b1) := xor_inPlane_not_inPlane hP1 (by rw [hb1']; exact xor_inPlane_not_inPlane hP1 hnb0)
          have hng2 : ¬ InPlane v1 v2 (v2 ^^^ b2) := xor_inPlane_not_inPlane hP2 (by rw [hb2']; exact xor_inPlane_not_inPlane hP2 hnb0)
          rcases hgout with ⟨_, h2, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _, _⟩ | ⟨_, h1, _⟩
          · exact hng2 (by rw [h2]; exact hP12)
          · exact hng1 (by rw [h1]; exact hP12)
          · exact hng1 (by rw [h1]; exact hP1)
          · rw [hb1', bv_xor_cancel_left] at h1
            have t := congrArg (fun z => z ^^^ b0) h1
            rw [BitVec.xor_self, BitVec.xor_assoc v1 (a0 ^^^ b0) b0, bv_xor_cancel_right] at t
            exact hna0 (by rw [(bv_eq_of_xor_eq_zero t.symm).symm]; exact hP1)
      · subst a1; subst a2
        have hna1 := xor_inPlane_not_inPlane hP1 hna0
        have hna2 := xor_inPlane_not_inPlane hP2 hna0
        rcases hbout with ⟨hb0', hb2', hnb1⟩ | ⟨hb0', hb1', hnb2⟩ | ⟨hb1', hb2', hnb0⟩ | ⟨hnb0, hb1', hb2'⟩
        · have hng0 := h_xor_out_l b0 a0 (by rw [hb0']; exact hP1) hna0
          have hng2 := h_xor_out_l b2 (v2 ^^^ a0) (by rw [hb2']; exact hP12) hna2
          rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨_, h2, _⟩ | ⟨_, _, h2⟩
          · exact hng0 (by rw [h0]; exact hP1)
          · exact hng0 (by rw [h0]; exact hP2)
          · exact hng2 (by rw [h2]; exact hP2)
          · rw [hb0', hb2'] at h2
            have hL : (v2 ^^^ a0) ^^^ (v1 ^^^ v2) = v1 ^^^ a0 := by
              rw [BitVec.xor_comm v1 v2]; exact bv_xor_cancel_mid v2 a0 v1 |>.trans (BitVec.xor_comm a0 v1)
            have hR : v2 ^^^ (a0 ^^^ v1) = (v1 ^^^ a0) ^^^ v2 := by
              rw [BitVec.xor_comm a0 v1, BitVec.xor_comm]
            rw [hL, hR] at h2
            have := congrArg (fun z => (v1 ^^^ a0) ^^^ z) h2
            rw [BitVec.xor_self, bv_xor_cancel_left] at this
            exact hv2 this.symm
        · have hng0 := h_xor_out_l b0 a0 (by rw [hb0']; exact hP2) hna0
          have hng1 := h_xor_out_l b1 (v1 ^^^ a0) (by rw [hb1']; exact hP12) hna1
          rcases hgout with ⟨h0, _, _⟩ | ⟨h0, _, _⟩ | ⟨h1, _, _⟩ | ⟨_, h1, _⟩
          · exact hng0 (by rw [h0]; exact hP1)
          · exact hng0 (by rw [h0]; exact hP2)
          · exact hng1 (by rw [h1]; exact hP1)
          · rw [hb0', hb1'] at h1
            have hL : (v1 ^^^ a0) ^^^ (v1 ^^^ v2) = v2 ^^^ a0 :=
              (bv_xor_cancel_mid v1 a0 v2).trans (BitVec.xor_comm a0 v2)
            have hR : v1 ^^^ (a0 ^^^ v2) = (v2 ^^^ a0) ^^^ v1 := by
              rw [BitVec.xor_comm a0 v2, BitVec.xor_comm]
            rw [hL, hR] at h1
            have := congrArg (fun z => (v2 ^^^ a0) ^^^ z) h1
            rw [BitVec.xor_self, bv_xor_cancel_left] at this
            exact hv1 this.symm
        · have hng1 := h_xor_out_l b1 (v1 ^^^ a0) (by rw [hb1']; exact hP1) hna1
          have hng2 := h_xor_out_l b2 (v2 ^^^ a0) (by rw [hb2']; exact hP2) hna2
          rcases hgout with ⟨_, h2, _⟩ | ⟨_, h1, _⟩ | ⟨h1, _, _⟩ | ⟨_, h1, _⟩
          · exact hng2 (by rw [h2]; exact hP12)
          · exact hng1 (by rw [h1]; exact hP12)
          · exact hng1 (by rw [h1]; exact hP1)
          · rw [hb1', BitVec.xor_comm (v1 ^^^ a0) v1, bv_xor_cancel_left] at h1
            have hb0eq : b0 = v1 := by
              have t := congrArg (fun z => a0 ^^^ z) h1
              rw [BitVec.xor_self, BitVec.xor_comm v1 (a0 ^^^ b0), ← BitVec.xor_assoc a0 (a0 ^^^ b0) v1,
                  bv_xor_cancel_left] at t
              exact bv_eq_of_xor_eq_zero t.symm
            exact hnb0 (by rw [hb0eq]; exact hP1)
        · have hg10 : (v1 ^^^ a0) ^^^ b1 = a0 ^^^ b0 := by
            rw [hb1']; exact bv_xor_cancel_mid v1 a0 b0
          have hg20 : (v2 ^^^ a0) ^^^ b2 = a0 ^^^ b0 := by
            rw [hb2']; exact bv_xor_cancel_mid v2 a0 b0
          exact hv12 ((valid4_same_both hv1 hgb0 (hg10 ▸ hg01)).trans (valid4_same_both hv2 hgb0 (hg20 ▸ hg02)).symm)

theorem valid4_k33_plane_lock {s : Nat}
    {v1 v2 u11 u12 u21 u22 e0 e1 e2 f0 f1 f2 : BitVec s}
    (hv1 : v1 ≠ 0#s) (hv2 : v2 ≠ 0#s) (hv12 : v1 ≠ v2)
    (hu11 : u11 ≠ 0#s) (hu12 : u12 ≠ 0#s) (hu112 : u11 ≠ u12)
    (hu21 : u21 ≠ 0#s) (hu22 : u22 ≠ 0#s) (hu212 : u21 ≠ u22)
    (he0 : e0 ≠ 0#s) (he1 : e1 ≠ 0#s) (he2 : e2 ≠ 0#s)
    (hf0 : f0 ≠ 0#s) (hf1 : f1 ≠ 0#s) (hf2 : f2 ≠ 0#s)
    (hef0 : e0 ≠ f0) (hef1 : e1 ≠ f1) (hef2 : e2 ≠ f2)
    (h01_01 : Valid4 v1 u11 e0 e1) (h01_02 : Valid4 v2 u12 e0 e2)
    (h01_12 : Valid4 (v1 ^^^ v2) (u11 ^^^ u12) e1 e2)
    (h02_01 : Valid4 v1 u21 f0 f1) (h02_02 : Valid4 v2 u22 f0 f2)
    (h02_12 : Valid4 (v1 ^^^ v2) (u21 ^^^ u22) f1 f2)
    (h12_01 : Valid4 u11 u21 (e0 ^^^ f0) (e1 ^^^ f1))
    (h12_02 : Valid4 u12 u22 (e0 ^^^ f0) (e2 ^^^ f2))
    (h12_12 : Valid4 (u11 ^^^ u12) (u21 ^^^ u22) (e1 ^^^ f1) (e2 ^^^ f2)) :
    InPlane v1 v2 u11 ∧ InPlane v1 v2 u12 ∧ InPlane v1 v2 u21 ∧ InPlane v1 v2 u22 ∧
    InPlane v1 v2 e0 ∧ InPlane v1 v2 e1 ∧ InPlane v1 v2 e2 ∧
    InPlane v1 v2 f0 ∧ InPlane v1 v2 f1 ∧ InPlane v1 v2 f2 := by
  have hc1 := valid4_k23_classify hv1 hv2 hv12 hu11 hu12 hu112 he0 he1 he2 h01_01 h01_02 h01_12
  have hc2 := valid4_k23_classify hv1 hv2 hv12 hu21 hu22 hu212 hf0 hf1 hf2 h02_01 h02_02 h02_12
  have hsym_v4 : ∀ {a b c d : BitVec s}, Valid4 a b c d → Valid4 b a c d := by
    intro a b c d hv
    rcases hv with (⟨h1,h2⟩|⟨h1,h2⟩|⟨h1,h2⟩|⟨h1,h2⟩)|⟨h1,h2⟩|⟨h1,h2⟩
    · exact Or.inl (Or.inl ⟨h1.symm, h1.trans h2⟩)
    · exact Or.inl (Or.inr (Or.inl ⟨h1.symm, h1.trans h2⟩))
    · exact Or.inl (Or.inr (Or.inr (Or.inr ⟨h1, h2⟩)))
    · exact Or.inl (Or.inr (Or.inr (Or.inl ⟨h1, h2⟩)))
    · exact Or.inr (Or.inl ⟨h1.symm, h1 ▸ h2⟩)
    · exact Or.inr (Or.inr ⟨h1, by have := congrArg (fun z => z ^^^ c) h2; simpa [bv_xor_cancel_right] using this.symm⟩)
  rcases hc1 with h1In | ⟨hu11_eq, hu12_eq, h1Out⟩
  · rcases hc2 with h2In | ⟨hu21_eq, hu22_eq, h2Out⟩
    · exact ⟨h1In.1, h1In.2.1, h2In.1, h2In.2.1, h1In.2.2.1, h1In.2.2.2.1, h1In.2.2.2.2,
             h2In.2.2.1, h2In.2.2.2.1, h2In.2.2.2.2⟩
    · subst u21; subst u22
      exfalso
      have h21_01 : Valid4 v1 u11 (f0 ^^^ e0) (f1 ^^^ e1) := by
        rw [BitVec.xor_comm f0 e0, BitVec.xor_comm f1 e1]; exact hsym_v4 h12_01
      have h21_02 : Valid4 v2 u12 (f0 ^^^ e0) (f2 ^^^ e2) := by
        rw [BitVec.xor_comm f0 e0, BitVec.xor_comm f2 e2]; exact hsym_v4 h12_02
      have h21_12 : Valid4 (v1 ^^^ v2) (u11 ^^^ u12) (f1 ^^^ e1) (f2 ^^^ e2) := by
        rw [BitVec.xor_comm f1 e1, BitVec.xor_comm f2 e2]; exact hsym_v4 h12_12
      exact k33_no_row_outside_plane hv1 hv2 hv12 hu11 hu12 hu112 hf0 hf1 hf2 he0 he1 he2
        hef0.symm hef1.symm hef2.symm h01_01 h01_02 h01_12 h21_01 h21_02 h21_12 h2Out
  · subst u11; subst u12
    exact absurd (k33_no_row_outside_plane hv1 hv2 hv12 hu21 hu22 hu212 he0 he1 he2 hf0 hf1 hf2
      hef0 hef1 hef2 h02_01 h02_02 h02_12 h12_01 h12_02 h12_12 h1Out) id

private theorem spec_four_cycle {s k : Nat} (hs : 3 ≤ s) (spec : T3CatalyticSpec s k)
    {r00 r01 r10 r11 : BitVec s}
    (ha0 : spec.u_hi r00 = spec.u_hi r01) (ha1 : spec.u_hi r10 = spec.u_hi r11)
    (hb0 : spec.w_hi r00 = spec.w_hi r10) (hb1 : spec.w_hi r01 = spec.w_hi r11)
    (h01 : r00 ≠ r01) (h11 : r10 ≠ r11) (hr0 : r00 ≠ r10) (hr1 : r01 ≠ r11) :
    Valid4 (spec.u_lo r00 ^^^ spec.u_lo r01) (spec.u_lo r10 ^^^ spec.u_lo r11)
           (spec.w_lo r00 ^^^ spec.w_lo r10) (spec.w_lo r01 ^^^ spec.w_lo r11) :=
  t3_four_cycle_valid4 hs spec ha0 ha1 hb0 hb1
    (fun h => h01 (spec.u_inj r00 r01 (bv_eq_of_xor_eq_zero h) ha0))
    (fun h => h11 (spec.u_inj r10 r11 (bv_eq_of_xor_eq_zero h) ha1))
    (fun h => hr0 (spec.w_inj r00 r10 (bv_eq_of_xor_eq_zero h) hb0))
    (fun h => hr1 (spec.w_inj r01 r11 (bv_eq_of_xor_eq_zero h) hb1))

theorem t3_spec_k33_plane_lock {s k : Nat} (hs : 3 ≤ s) (spec : T3CatalyticSpec s k)
    (a : Fin 3 → BitVec k) (b : Fin 3 → BitVec k)
    (ha_inj : ∀ i j, a i = a j → i = j) (hb_inj : ∀ i j, b i = b j → i = j)
    (R : Fin 3 → Fin 3 → BitVec s)
    (hRu : ∀ i j, spec.u_hi (R i j) = a i) (hRw : ∀ i j, spec.w_hi (R i j) = b j) :
    let v1 := spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 1)
    let v2 := spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 2)
    (∀ i j, InPlane v1 v2 (spec.u_lo (R i 0) ^^^ spec.u_lo (R i j))) ∧
    (∀ i j, InPlane v1 v2 (spec.w_lo (R 0 j) ^^^ spec.w_lo (R i j))) := by
  intro v1 v2
  have hRne_row : ∀ i j1 j2, j1 ≠ j2 → R i j1 ≠ R i j2 := fun i j1 j2 hne heq =>
    hne (hb_inj j1 j2 (by rw [← hRw i j1, ← hRw i j2, heq]))
  have hRne_col : ∀ i1 i2 j, i1 ≠ i2 → R i1 j ≠ R i2 j := fun i1 i2 j hne heq =>
    hne (ha_inj i1 i2 (by rw [← hRu i1 j, ← hRu i2 j, heq]))
  have hu_ne : ∀ i j1 j2, j1 ≠ j2 → spec.u_lo (R i j1) ≠ spec.u_lo (R i j2) :=
    fun i j1 j2 hne heq => hRne_row i j1 j2 hne (spec.u_inj _ _ heq ((hRu i j1).trans (hRu i j2).symm))
  have hw_ne : ∀ i1 i2 j, i1 ≠ i2 → spec.w_lo (R i1 j) ≠ spec.w_lo (R i2 j) :=
    fun i1 i2 j hne heq => hRne_col i1 i2 j hne (spec.w_inj _ _ heq ((hRw i1 j).trans (hRw i2 j).symm))
  have hxor_tr : ∀ x y z : BitVec s, (x ^^^ y) ^^^ (x ^^^ z) = y ^^^ z := bv_xor_cancel_mid
  have hcyc : ∀ i1 i2 j1 j2 : Fin 3, i1 ≠ i2 → j1 ≠ j2 →
      Valid4 (spec.u_lo (R i1 j1) ^^^ spec.u_lo (R i1 j2))
             (spec.u_lo (R i2 j1) ^^^ spec.u_lo (R i2 j2))
             (spec.w_lo (R i1 j1) ^^^ spec.w_lo (R i2 j1))
             (spec.w_lo (R i1 j2) ^^^ spec.w_lo (R i2 j2)) := by
    intro i1 i2 j1 j2 hi hj
    exact spec_four_cycle hs spec
      ((hRu i1 j1).trans (hRu i1 j2).symm) ((hRu i2 j1).trans (hRu i2 j2).symm)
      ((hRw i1 j1).trans (hRw i2 j1).symm) ((hRw i1 j2).trans (hRw i2 j2).symm)
      (hRne_row i1 j1 j2 hj) (hRne_row i2 j1 j2 hj) (hRne_col i1 i2 j1 hi) (hRne_col i1 i2 j2 hi)
  have hlock := valid4_k33_plane_lock
    (bv_xor_ne_zero (hu_ne 0 0 1 (by decide))) (bv_xor_ne_zero (hu_ne 0 0 2 (by decide)))
    (fun h => hu_ne 0 1 2 (by decide) (by have := congrArg (fun z => spec.u_lo (R 0 0) ^^^ z) h; simpa [bv_xor_cancel_left] using this))
    (bv_xor_ne_zero (hu_ne 1 0 1 (by decide))) (bv_xor_ne_zero (hu_ne 1 0 2 (by decide)))
    (fun h => hu_ne 1 1 2 (by decide) (by have := congrArg (fun z => spec.u_lo (R 1 0) ^^^ z) h; simpa [bv_xor_cancel_left] using this))
    (bv_xor_ne_zero (hu_ne 2 0 1 (by decide))) (bv_xor_ne_zero (hu_ne 2 0 2 (by decide)))
    (fun h => hu_ne 2 1 2 (by decide) (by have := congrArg (fun z => spec.u_lo (R 2 0) ^^^ z) h; simpa [bv_xor_cancel_left] using this))
    (bv_xor_ne_zero (hw_ne 0 1 0 (by decide))) (bv_xor_ne_zero (hw_ne 0 1 1 (by decide))) (bv_xor_ne_zero (hw_ne 0 1 2 (by decide)))
    (bv_xor_ne_zero (hw_ne 0 2 0 (by decide))) (bv_xor_ne_zero (hw_ne 0 2 1 (by decide))) (bv_xor_ne_zero (hw_ne 0 2 2 (by decide)))
    (fun h => hw_ne 1 2 0 (by decide) (by have := congrArg (fun z => spec.w_lo (R 0 0) ^^^ z) h; simpa [bv_xor_cancel_left] using this))
    (fun h => hw_ne 1 2 1 (by decide) (by have := congrArg (fun z => spec.w_lo (R 0 1) ^^^ z) h; simpa [bv_xor_cancel_left] using this))
    (fun h => hw_ne 1 2 2 (by decide) (by have := congrArg (fun z => spec.w_lo (R 0 2) ^^^ z) h; simpa [bv_xor_cancel_left] using this))
    (hcyc 0 1 0 1 (by decide) (by decide)) (hcyc 0 1 0 2 (by decide) (by decide))
    (by rw [hxor_tr, hxor_tr]; exact hcyc 0 1 1 2 (by decide) (by decide))
    (hcyc 0 2 0 1 (by decide) (by decide)) (hcyc 0 2 0 2 (by decide) (by decide))
    (by rw [hxor_tr, hxor_tr]; exact hcyc 0 2 1 2 (by decide) (by decide))
    (by rw [hxor_tr, hxor_tr]; exact hcyc 1 2 0 1 (by decide) (by decide))
    (by rw [hxor_tr, hxor_tr]; exact hcyc 1 2 0 2 (by decide) (by decide))
    (by rw [hxor_tr, hxor_tr, hxor_tr, hxor_tr]; exact hcyc 1 2 1 2 (by decide) (by decide))
  constructor
  · intro i j
    match i, j with
    | 0, 0 => rw [BitVec.xor_self]; exact Or.inl rfl
    | 0, 1 => exact Or.inr (Or.inl rfl)
    | 0, 2 => exact Or.inr (Or.inr (Or.inl rfl))
    | 1, 0 => rw [BitVec.xor_self]; exact Or.inl rfl
    | 1, 1 => exact hlock.1
    | 1, 2 => exact hlock.2.1
    | 2, 0 => rw [BitVec.xor_self]; exact Or.inl rfl
    | 2, 1 => exact hlock.2.2.1
    | 2, 2 => exact hlock.2.2.2.1
  · intro i j
    match i, j with
    | 0, 0 => rw [BitVec.xor_self]; exact Or.inl rfl
    | 0, 1 => rw [BitVec.xor_self]; exact Or.inl rfl
    | 0, 2 => rw [BitVec.xor_self]; exact Or.inl rfl
    | 1, 0 => exact hlock.2.2.2.2.1
    | 1, 1 => exact hlock.2.2.2.2.2.1
    | 1, 2 => exact hlock.2.2.2.2.2.2.1
    | 2, 0 => exact hlock.2.2.2.2.2.2.2.1
    | 2, 1 => exact hlock.2.2.2.2.2.2.2.2.1
    | 2, 2 => exact hlock.2.2.2.2.2.2.2.2.2

theorem t3_no_k35 {s k : Nat} (hs : 3 ≤ s) (spec : T3CatalyticSpec s k)
    (a : Fin 3 → BitVec k) (b : Fin 5 → BitVec k)
    (ha_inj : ∀ i j, a i = a j → i = j) (hb_inj : ∀ i j, b i = b j → i = j)
    (R : Fin 3 → Fin 5 → BitVec s)
    (hRu : ∀ i j, spec.u_hi (R i j) = a i) (hRw : ∀ i j, spec.w_hi (R i j) = b j) :
    False := by
  let e0 := spec.w_lo (R 0 0) ^^^ spec.w_lo (R 1 0)
  let f0 := spec.w_lo (R 0 0) ^^^ spec.w_lo (R 2 0)
  have hu_in_Pw : ∀ j : Fin 5, InPlane e0 f0 (spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 j)) := by
    intro j
    by_cases hj0 : j = 0
    · subst hj0; rw [BitVec.xor_self]; exact Or.inl rfl
    · let j2 : Fin 5 := if j = 1 then 2 else 1
      have hj2_0 : j2 ≠ 0 := by simp only [j2]; split <;> decide
      have hj2_j : j2 ≠ j := by simp only [j2]; split <;> (intro h; omega)
      let colMap : Fin 3 → Fin 5 := fun t => match t with | 0 => 0 | 1 => j | 2 => j2
      have hcol_inj : ∀ t1 t2 : Fin 3, colMap t1 = colMap t2 → t1 = t2 := by
        intro t1 t2 h
        match t1, t2 with
        | ⟨0,_⟩, ⟨0,_⟩ => rfl | ⟨1,_⟩, ⟨1,_⟩ => rfl | ⟨2,_⟩, ⟨2,_⟩ => rfl
        | ⟨0,_⟩, ⟨1,_⟩ => exact absurd h.symm hj0 | ⟨0,_⟩, ⟨2,_⟩ => exact absurd h.symm hj2_0
        | ⟨1,_⟩, ⟨0,_⟩ => exact absurd h hj0 | ⟨1,_⟩, ⟨2,_⟩ => exact absurd h.symm hj2_j
        | ⟨2,_⟩, ⟨0,_⟩ => exact absurd h hj2_0 | ⟨2,_⟩, ⟨1,_⟩ => exact absurd h hj2_j
      have hsw := t3_spec_k33_plane_lock hs spec.swap
        (fun t => b (colMap t)) a
        (fun t1 t2 h => hcol_inj t1 t2 (hb_inj _ _ h)) ha_inj
        (fun t i => R i (colMap t))
        (fun t i => hRw i (colMap t)) (fun t i => hRu i (colMap t))
      simpa [T3CatalyticSpec.swap, colMap, e0, f0] using hsw.2 1 0
  have hx_inj : ∀ j1 j2 : Fin 5,
      spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 j1) = spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 j2) → j1 = j2 := by
    intro j1 j2 h
    have hlo : spec.u_lo (R 0 j1) = spec.u_lo (R 0 j2) := by
      have := congrArg (fun z => spec.u_lo (R 0 0) ^^^ z) h
      simpa [bv_xor_cancel_left] using this
    have hR : R 0 j1 = R 0 j2 := spec.u_inj _ _ hlo ((hRu 0 j1).trans (hRu 0 j2).symm)
    exact hb_inj j1 j2 (by rw [← hRw 0 j1, ← hRw 0 j2, hR])
  let x : Fin 5 → BitVec s := fun j => spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 j)
  let targets : Fin 4 → BitVec s := fun t => match t with | 0 => 0#s | 1 => e0 | 2 => f0 | 3 => e0 ^^^ f0
  let pick : Fin 5 → Fin 4 := fun j =>
    if x j = 0#s then 0 else if x j = e0 then 1 else if x j = f0 then 2 else 3
  have hpick : ∀ j : Fin 5, x j = targets (pick j) := by
    intro j
    by_cases h0 : x j = 0#s
    · have hp : pick j = 0 := by simp only [pick, h0, ↓reduceIte]
      rw [hp]; exact h0
    by_cases h1 : x j = e0
    · have hp : pick j = 1 := by simp only [pick, h0, ↓reduceIte]; simp only [h1, ↓reduceIte]
      rw [hp]; exact h1
    by_cases h2 : x j = f0
    · have hp : pick j = 2 := by simp only [pick, h0, h1, ↓reduceIte]; simp only [h2, ↓reduceIte]
      rw [hp]; exact h2
    have hp : pick j = 3 := by simp only [pick, h0, h1, h2, ↓reduceIte]
    rw [hp]
    rcases hu_in_Pw j with h | h | h | h
    · exact absurd h h0
    · exact absurd h h1
    · exact absurd h h2
    · exact h
  have hpig : ∀ f : Fin 5 → Fin 4, ∃ i j : Fin 5, i ≠ j ∧ f i = f j := by
    intro f
    have h5 : ∀ x0 x1 x2 x3 x4 : Fin 4,
        x0 = x1 ∨ x0 = x2 ∨ x0 = x3 ∨ x0 = x4 ∨
        x1 = x2 ∨ x1 = x3 ∨ x1 = x4 ∨ x2 = x3 ∨ x2 = x4 ∨ x3 = x4 := by decide
    rcases h5 (f 0) (f 1) (f 2) (f 3) (f 4) with h | h | h | h | h | h | h | h | h | h
    · exact ⟨0, 1, by decide, h⟩
    · exact ⟨0, 2, by decide, h⟩
    · exact ⟨0, 3, by decide, h⟩
    · exact ⟨0, 4, by decide, h⟩
    · exact ⟨1, 2, by decide, h⟩
    · exact ⟨1, 3, by decide, h⟩
    · exact ⟨1, 4, by decide, h⟩
    · exact ⟨2, 3, by decide, h⟩
    · exact ⟨2, 4, by decide, h⟩
    · exact ⟨3, 4, by decide, h⟩
  obtain ⟨j1, j2, hne, heq⟩ := hpig pick
  exact hne (hx_inj j1 j2 ((hpick j1).trans ((congrArg targets heq).trans (hpick j2).symm)))

private def bv4OfBools (b0 b1 b2 b3 : Bool) : BitVec 4 :=
  (if b0 then 1#4 else 0#4) ||| (if b1 then 2#4 else 0#4) |||
  (if b2 then 4#4 else 0#4) ||| (if b3 then 8#4 else 0#4)

private theorem bv4OfBools_getLsbD (b0 b1 b2 b3 : Bool) (k : Nat) (hk : k < 4) :
    (bv4OfBools b0 b1 b2 b3).getLsbD k =
      if k = 0 then b0 else if k = 1 then b1 else if k = 2 then b2 else b3 := by
  have h : ∀ (b0 b1 b2 b3 : Bool) (k : Fin 4),
      (bv4OfBools b0 b1 b2 b3).getLsbD k.val =
        if k.val = 0 then b0 else if k.val = 1 then b1 else if k.val = 2 then b2 else b3 := by decide
  exact h b0 b1 b2 b3 ⟨k, hk⟩

private def bv2Shift (mask : BitVec 4) (v : BitVec 2) : BitVec 4 :=
  bv4OfBools
    (mask.getLsbD (0#2 ^^^ v).toNat)
    (mask.getLsbD (1#2 ^^^ v).toNat)
    (mask.getLsbD (2#2 ^^^ v).toNat)
    (mask.getLsbD (3#2 ^^^ v).toNat)

private theorem bitvec2_k44_impossible :
    ∀ (E0 : BitVec 4),
      let D : Fin 4 → BitVec 4 := fun a => bv2Shift E0 (BitVec.ofNat 2 a.val) ^^^ 1#4
      ∃ a b c : Fin 4, a ≠ b ∧ a ≠ c ∧ b ≠ c ∧ ∃ u_miss : BitVec 2,
        ∀ Eb : BitVec 4, ∀ wa : BitVec 2, (bv2Shift (D a) u_miss ^^^ bv2Shift Eb wa = 1#4) →
        ∀ wb : BitVec 2, wb ≠ wa → ∀ ub : BitVec 2, (bv2Shift (D b) ub ^^^ bv2Shift Eb wb = 1#4) →
        ∀ wc : BitVec 2, wc ≠ wa → wc ≠ wb → ∀ uc : BitVec 2, (bv2Shift (D c) uc ^^^ bv2Shift Eb wc ≠ 1#4) := by
  decide

private theorem bv2_cases (p : BitVec 2) : p = 0#2 ∨ p = 1#2 ∨ p = 2#2 ∨ p = 3#2 := by
  have h : ∀ x : BitVec 2, x = 0#2 ∨ x = 1#2 ∨ x = 2#2 ∨ x = 3#2 := by decide
  exact h p

private theorem bv2_four_distinct_surj (v v0 v1 v2 v3 : BitVec 2)
    (h01 : v0 ≠ v1) (h02 : v0 ≠ v2) (h03 : v0 ≠ v3)
    (h12 : v1 ≠ v2) (h13 : v1 ≠ v3) (h23 : v2 ≠ v3) :
    v0 = v ∨ v1 = v ∨ v2 = v ∨ v3 = v := by
  have h : ∀ v v0 v1 v2 v3 : BitVec 2,
      v0 ≠ v1 → v0 ≠ v2 → v0 ≠ v3 → v1 ≠ v2 → v1 ≠ v3 → v2 ≠ v3 →
      v0 = v ∨ v1 = v ∨ v2 = v ∨ v3 = v := by decide
  exact h v v0 v1 v2 v3 h01 h02 h03 h12 h13 h23

theorem bitvec2_k44_no_solution
    (D E : Fin 4 → BitVec 2 → Bool)
    (u w : Fin 4 → Fin 4 → BitVec 2)
    (hu_row : ∀ a j1 j2, u a j1 = u a j2 → j1 = j2)
    (hw_col : ∀ b i1 i2, w i1 b = w i2 b → i1 = i2)
    (heq : ∀ (a b : Fin 4) (p : BitVec 2), xor (D a (p ^^^ u a b)) (E b (p ^^^ w a b)) = (p == 0#2)) :
    False := by
  have hcol0_surj : ∀ v : BitVec 2, ∃ a : Fin 4, w a 0 = v := by
    intro v; apply Classical.byContradiction; intro hnot
    have hne : ∀ a : Fin 4, w a 0 ≠ v := fun a h => hnot ⟨a, h⟩
    rcases bv2_four_distinct_surj v (w 0 0) (w 1 0) (w 2 0) (w 3 0)
      (fun h => absurd (hw_col 0 0 1 h) (by decide))
      (fun h => absurd (hw_col 0 0 2 h) (by decide))
      (fun h => absurd (hw_col 0 0 3 h) (by decide))
      (fun h => absurd (hw_col 0 1 2 h) (by decide))
      (fun h => absurd (hw_col 0 1 3 h) (by decide))
      (fun h => absurd (hw_col 0 2 3 h) (by decide)) with h | h | h | h
    · exact hne 0 h
    · exact hne 1 h
    · exact hne 2 h
    · exact hne 3 h
  let rowOf : BitVec 2 → Fin 4 := fun v => Classical.choose (hcol0_surj v)
  have hrowOf : ∀ v : BitVec 2, w (rowOf v) 0 = v := fun v => Classical.choose_spec (hcol0_surj v)
  have hrow_inj : ∀ v1 v2 : BitVec 2, rowOf v1 = rowOf v2 → v1 = v2 := by
    intro v1 v2 h; rw [← hrowOf v1, ← hrowOf v2, h]
  let pack : (BitVec 2 → Bool) → BitVec 4 := fun f =>
    bv4OfBools (f 0#2) (f 1#2) (f 2#2) (f 3#2)
  have hpack_bit : ∀ (f : BitVec 2 → Bool) (k : Nat) (hk : k < 4),
      (pack f).getLsbD k = f (BitVec.ofNat 2 k) := by
    intro f k hk
    rw [bv4OfBools_getLsbD _ _ _ _ k hk]
    match k with | 0 => rfl | 1 => rfl | 2 => rfl | 3 => rfl
  have h1_bit : ∀ (k : Nat) (hk : k < 4), (1#4 : BitVec 4).getLsbD k = (BitVec.ofNat 2 k == 0#2) := by
    intro k hk
    have h : ∀ j : Fin 4, (1#4 : BitVec 4).getLsbD j.val = (BitVec.ofNat 2 j.val == 0#2) := by decide
    exact h ⟨k, hk⟩
  have hbv2_ofNat_toNat : ∀ v : BitVec 2, BitVec.ofNat 2 v.toNat = v := fun v =>
    BitVec.eq_of_toNat_eq (by simp)
  have hpack_shift : ∀ (f : BitVec 2 → Bool) (v : BitVec 2),
      bv2Shift (pack f) v = pack (fun p => f (p ^^^ v)) := by
    intro f v; apply BitVec.eq_of_getLsbD_eq; intro k hk
    dsimp only [bv2Shift]
    rw [bv4OfBools_getLsbD _ _ _ _ k hk, hpack_bit (fun p => f (p ^^^ v)) k hk]
    match k with
    | 0 => simp only [↓reduceIte]; rw [hpack_bit f _ (0#2 ^^^ v).isLt, hbv2_ofNat_toNat]
    | 1 => simp only [Nat.one_ne_zero, ↓reduceIte]; rw [hpack_bit f _ (1#2 ^^^ v).isLt, hbv2_ofNat_toNat]
    | 2 => simp only [show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide, ↓reduceIte]; rw [hpack_bit f _ (2#2 ^^^ v).isLt, hbv2_ofNat_toNat]
    | 3 => simp only [show (3 : Nat) ≠ 0 by decide, show (3 : Nat) ≠ 1 by decide, show (3 : Nat) ≠ 2 by decide, ↓reduceIte]; rw [hpack_bit f _ (3#2 ^^^ v).isLt, hbv2_ofNat_toNat]
  let E0 := pack (E 0)
  let D' : Fin 4 → BitVec 2 → Bool := fun i p => D (rowOf (BitVec.ofNat 2 i.val)) (p ^^^ u (rowOf (BitVec.ofNat 2 i.val)) 0)
  let u' : Fin 4 → Fin 4 → BitVec 2 := fun i b => u (rowOf (BitVec.ofNat 2 i.val)) b ^^^ u (rowOf (BitVec.ofNat 2 i.val)) 0
  let w' : Fin 4 → Fin 4 → BitVec 2 := fun i b => w (rowOf (BitVec.ofNat 2 i.val)) b
  have hD'_eq : ∀ i : Fin 4, pack (D' i) = bv2Shift E0 (BitVec.ofNat 2 i.val) ^^^ 1#4 := by
    intro i; rw [hpack_shift]; apply BitVec.eq_of_getLsbD_eq; intro k hk
    rw [BitVec.getLsbD_xor, hpack_bit (D' i) k hk, hpack_bit (fun p => E 0 (p ^^^ BitVec.ofNat 2 i.val)) k hk, h1_bit k hk]
    have h0 := heq (rowOf (BitVec.ofNat 2 i.val)) 0 (BitVec.ofNat 2 k)
    rw [hrowOf] at h0
    have hbool : ∀ a b c : Bool, xor a b = c → a = xor b c := by decide
    exact hbool _ _ _ h0
  have hrel : ∀ (i b : Fin 4),
      bv2Shift (bv2Shift E0 (BitVec.ofNat 2 i.val) ^^^ 1#4) (u' i b) ^^^ bv2Shift (pack (E b)) (w' i b) = 1#4 := by
    intro i b; rw [← hD'_eq i, hpack_shift, hpack_shift]
    apply BitVec.eq_of_getLsbD_eq; intro k hk
    rw [BitVec.getLsbD_xor, hpack_bit (fun p => D' i (p ^^^ u' i b)) k hk, hpack_bit (fun p => E b (p ^^^ w' i b)) k hk, h1_bit k hk]
    have hmain := heq (rowOf (BitVec.ofNat 2 i.val)) b (BitVec.ofNat 2 k)
    dsimp only [D', u', w']
    rw [BitVec.xor_assoc, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
    exact hmain
  have hu'_inj : ∀ i b1 b2, u' i b1 = u' i b2 → b1 = b2 := by
    intro i b1 b2 h
    have := congrArg (fun z => z ^^^ u (rowOf (BitVec.ofNat 2 i.val)) 0) h
    simp only [u', bv_xor_cancel_right] at this
    exact hu_row _ _ _ this
  have hw'_inj : ∀ b i1 i2, w' i1 b = w' i2 b → i1 = i2 := by
    intro b i1 i2 h
    have hr := hw_col b _ _ h
    have hv := hrow_inj _ _ hr
    have ht := congrArg BitVec.toNat hv
    simp at ht
    exact Fin.ext ht
  obtain ⟨a, b, c, hab, hac, hbc, u_miss, hkill⟩ := bitvec2_k44_impossible E0
  have hsurj : u' a 0 = u_miss ∨ u' a 1 = u_miss ∨ u' a 2 = u_miss ∨ u' a 3 = u_miss :=
    bv2_four_distinct_surj u_miss (u' a 0) (u' a 1) (u' a 2) (u' a 3)
      (fun h => absurd (hu'_inj a 0 1 h) (by decide))
      (fun h => absurd (hu'_inj a 0 2 h) (by decide))
      (fun h => absurd (hu'_inj a 0 3 h) (by decide))
      (fun h => absurd (hu'_inj a 1 2 h) (by decide))
      (fun h => absurd (hu'_inj a 1 3 h) (by decide))
      (fun h => absurd (hu'_inj a 2 3 h) (by decide))
  have hcol : ∀ col : Fin 4, u' a col = u_miss → False := by
    intro col hcol_eq
    exact hkill (pack (E col)) (w' a col) (hcol_eq ▸ hrel a col)
      (w' b col) (fun h => hab (hw'_inj col b a h).symm) (u' b col) (hrel b col)
      (w' c col) (fun h => hac (hw'_inj col c a h).symm)
                 (fun h => hbc (hw'_inj col c b h).symm) (u' c col) (hrel c col)
  rcases hsurj with h0 | h1 | h2 | h3
  · exact hcol 0 h0
  · exact hcol 1 h1
  · exact hcol 2 h2
  · exact hcol 3 h3

theorem t3_no_k44 {s k : Nat} (hs : 3 ≤ s) (spec : T3CatalyticSpec s k)
    (a b : Fin 4 → BitVec k)
    (ha_inj : ∀ i j, a i = a j → i = j) (hb_inj : ∀ i j, b i = b j → i = j)
    (R : Fin 4 → Fin 4 → BitVec s)
    (hRu : ∀ i j, spec.u_hi (R i j) = a i) (hRw : ∀ i j, spec.w_hi (R i j) = b j) :
    False := by
  let v1 := spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 1)
  let v2 := spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 2)
  have hv1 : v1 ≠ 0#s := fun h => absurd (hb_inj 0 1 (by rw [← hRw 0 0, ← hRw 0 1, spec.u_inj _ _ (bv_eq_of_xor_eq_zero h) ((hRu 0 0).trans (hRu 0 1).symm)])) (by decide)
  have hv2 : v2 ≠ 0#s := fun h => absurd (hb_inj 0 2 (by rw [← hRw 0 0, ← hRw 0 2, spec.u_inj _ _ (bv_eq_of_xor_eq_zero h) ((hRu 0 0).trans (hRu 0 2).symm)])) (by decide)
  have hv12 : v1 ≠ v2 := fun h => by
    have hlo : spec.u_lo (R 0 1) = spec.u_lo (R 0 2) := by
      have := congrArg (fun z => spec.u_lo (R 0 0) ^^^ z) h; simpa [v1, v2, bv_xor_cancel_left] using this
    exact absurd (hb_inj 1 2 (by rw [← hRw 0 1, ← hRw 0 2, spec.u_inj _ _ hlo ((hRu 0 1).trans (hRu 0 2).symm)])) (by decide)
  have hlock0 := t3_spec_k33_plane_lock hs spec
    (fun i => a ⟨i.val, by omega⟩) (fun j => b ⟨j.val, by omega⟩)
    (fun i1 i2 h => Fin.ext (by simpa using congrArg Fin.val (ha_inj _ _ h)))
    (fun j1 j2 h => Fin.ext (by simpa using congrArg Fin.val (hb_inj _ _ h)))
    (fun i j => R ⟨i.val, by omega⟩ ⟨j.val, by omega⟩)
    (fun i j => hRu _ _) (fun i j => hRw _ _)
  let e0 := spec.w_lo (R 0 0) ^^^ spec.w_lo (R 1 0)
  let f0 := spec.w_lo (R 0 0) ^^^ spec.w_lo (R 2 0)
  have hPe0 : InPlane v1 v2 e0 := hlock0.2 1 0
  have hPf0 : InPlane v1 v2 f0 := hlock0.2 2 0
  have hP_of_Pw : ∀ x : BitVec s, InPlane e0 f0 x → InPlane v1 v2 x := by
    intro x hx; rcases hx with hx | hx | hx | hx <;> rw [hx]
    · exact Or.inl rfl
    · exact hPe0
    · exact hPf0
    · exact inPlane_xor hPe0 hPf0
  have hmap3_inj : ∀ (f : Fin 4 → BitVec k) (hf : ∀ x y, f x = f y → x = y)
      (t1 t2 : Fin 3),
      let m : Fin 3 → Fin 4 := fun t => match t with | 0 => 0 | 1 => 1 | 2 => 3
      f (m t1) = f (m t2) → t1 = t2 := by
    intro f hf t1 t2 m h
    have h' := hf _ _ h
    match t1, t2 with
    | ⟨0,_⟩, ⟨0,_⟩ => rfl | ⟨1,_⟩, ⟨1,_⟩ => rfl | ⟨2,_⟩, ⟨2,_⟩ => rfl
    | ⟨0,_⟩, ⟨1,_⟩ => simp [m] at h' | ⟨0,_⟩, ⟨2,_⟩ => simp [m] at h'
    | ⟨1,_⟩, ⟨0,_⟩ => simp [m] at h' | ⟨1,_⟩, ⟨2,_⟩ => simp [m] at h'
    | ⟨2,_⟩, ⟨0,_⟩ => simp [m] at h' | ⟨2,_⟩, ⟨1,_⟩ => simp [m] at h'
  let m013 : Fin 3 → Fin 4 := fun t => match t with | 0 => 0 | 1 => 1 | 2 => 3
  have hu_all : ∀ i j : Fin 4, InPlane v1 v2 (spec.u_lo (R i 0) ^^^ spec.u_lo (R i j)) := by
    intro i j
    by_cases hi3 : i.val < 3
    · by_cases hj3 : j.val < 3
      · exact hlock0.1 ⟨i.val, hi3⟩ ⟨j.val, hj3⟩
      · have hj_eq : j = 3 := Fin.ext (by omega); subst hj_eq
        have hsw := t3_spec_k33_plane_lock hs spec.swap
          (fun t => b (m013 t)) (fun r => a ⟨r.val, by omega⟩)
          (hmap3_inj b hb_inj)
          (fun r1 r2 h => Fin.ext (by simpa using congrArg Fin.val (ha_inj _ _ h)))
          (fun t r => R ⟨r.val, by omega⟩ (m013 t))
          (fun t r => hRw _ _) (fun t r => hRu _ _)
        exact hP_of_Pw _ (hsw.2 2 ⟨i.val, hi3⟩)
    · have hi_eq : i = 3 := Fin.ext (by omega); subst hi_eq
      by_cases hj3 : j.val < 3
      · have hlk := t3_spec_k33_plane_lock hs spec
          (fun t => a (m013 t)) (fun c => b ⟨c.val, by omega⟩)
          (hmap3_inj a ha_inj)
          (fun c1 c2 h => Fin.ext (by simpa using congrArg Fin.val (hb_inj _ _ h)))
          (fun t c => R (m013 t) ⟨c.val, by omega⟩)
          (fun t c => hRu _ _) (fun t c => hRw _ _)
        exact hlk.1 2 ⟨j.val, hj3⟩
      · have hj_eq : j = 3 := Fin.ext (by omega); subst hj_eq
        have h03P : InPlane v1 v2 (spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 3)) := by
          have hsw := t3_spec_k33_plane_lock hs spec.swap
            (fun t => b (m013 t)) (fun r => a ⟨r.val, by omega⟩)
            (hmap3_inj b hb_inj)
            (fun r1 r2 h => Fin.ext (by simpa using congrArg Fin.val (ha_inj _ _ h)))
            (fun t r => R ⟨r.val, by omega⟩ (m013 t))
            (fun t r => hRw _ _) (fun t r => hRu _ _)
          exact hP_of_Pw _ (hsw.2 2 0)
        have hlk := t3_spec_k33_plane_lock hs spec
          (fun t => a (m013 t)) (fun c => b (m013 c))
          (hmap3_inj a ha_inj) (hmap3_inj b hb_inj)
          (fun t c => R (m013 t) (m013 c))
          (fun t c => hRu _ _) (fun t c => hRw _ _)
        rcases hlk.1 2 2 with h | h | h | h
        · exact h ▸ Or.inl rfl
        · exact h ▸ Or.inr (Or.inl rfl)
        · exact h ▸ h03P
        · exact h ▸ inPlane_xor (Or.inr (Or.inl rfl)) h03P
  have hw_all : ∀ i j : Fin 4, InPlane v1 v2 (spec.w_lo (R 0 j) ^^^ spec.w_lo (R i j)) := by
    intro i j
    by_cases hi3 : i.val < 3
    · by_cases hj3 : j.val < 3
      · exact hlock0.2 ⟨i.val, hi3⟩ ⟨j.val, hj3⟩
      · have hj_eq : j = 3 := Fin.ext (by omega); subst hj_eq
        have hsw := t3_spec_k33_plane_lock hs spec.swap
          (fun t => b (m013 t)) (fun r => a ⟨r.val, by omega⟩)
          (hmap3_inj b hb_inj)
          (fun r1 r2 h => Fin.ext (by simpa using congrArg Fin.val (ha_inj _ _ h)))
          (fun t r => R ⟨r.val, by omega⟩ (m013 t))
          (fun t r => hRw _ _) (fun t r => hRu _ _)
        exact hP_of_Pw _ (hsw.1 2 ⟨i.val, hi3⟩)
    · have hi_eq : i = 3 := Fin.ext (by omega); subst hi_eq
      by_cases hj3 : j.val < 3
      · have hlk := t3_spec_k33_plane_lock hs spec
          (fun t => a (m013 t)) (fun c => b ⟨c.val, by omega⟩)
          (hmap3_inj a ha_inj)
          (fun c1 c2 h => Fin.ext (by simpa using congrArg Fin.val (hb_inj _ _ h)))
          (fun t c => R (m013 t) ⟨c.val, by omega⟩)
          (fun t c => hRu _ _) (fun t c => hRw _ _)
        exact hlk.2 2 ⟨j.val, hj3⟩
      · have hj_eq : j = 3 := Fin.ext (by omega); subst hj_eq
        have h03P : InPlane v1 v2 (spec.u_lo (R 0 0) ^^^ spec.u_lo (R 0 3)) := hu_all 0 3
        have hlk := t3_spec_k33_plane_lock hs spec
          (fun t => a (m013 t)) (fun c => b (m013 c))
          (hmap3_inj a ha_inj) (hmap3_inj b hb_inj)
          (fun t c => R (m013 t) (m013 c))
          (fun t c => hRu _ _) (fun t c => hRw _ _)
        rcases hlk.2 2 2 with h | h | h | h
        · exact h ▸ Or.inl rfl
        · exact h ▸ Or.inr (Or.inl rfl)
        · exact h ▸ h03P
        · exact h ▸ inPlane_xor (Or.inr (Or.inl rfl)) h03P
  let emb : BitVec 2 → BitVec s := fun p =>
    match p.toNat with | 0 => 0#s | 1 => v1 | 2 => v2 | _ => v1 ^^^ v2
  have hemb_xor : ∀ p q : BitVec 2, emb (p ^^^ q) = emb p ^^^ emb q := by
    intro p q
    rcases bv2_cases p with rfl | rfl | rfl | rfl <;> rcases bv2_cases q with rfl | rfl | rfl | rfl
    · simp [emb]
    · simp [emb, BitVec.zero_xor]
    · simp [emb, BitVec.zero_xor]
    · simp [emb, BitVec.zero_xor]
    · simp [emb, BitVec.xor_zero]
    · simp [emb, BitVec.xor_self]
    · simp [emb]
    · simp [emb, bv_xor_cancel_left]
    · simp [emb, BitVec.xor_zero]
    · simp [emb, BitVec.xor_comm]
    · simp [emb, BitVec.xor_self]
    · simp [emb]; rw [BitVec.xor_comm v1 v2, bv_xor_cancel_left]
    · simp [emb, BitVec.xor_zero]
    · simp [emb]; rw [BitVec.xor_comm v1 v2, bv_xor_cancel_right]
    · simp [emb, bv_xor_cancel_right]
    · simp [emb, BitVec.xor_self]
  have hemb_inj : ∀ p q : BitVec 2, emb p = emb q → p = q := by
    intro p q h
    rcases bv2_cases p with rfl | rfl | rfl | rfl <;> rcases bv2_cases q with rfl | rfl | rfl | rfl <;> simp [emb] at h ⊢
    · exact absurd h.symm hv1
    · exact absurd h.symm hv2
    · exact absurd (bv_eq_of_xor_eq_zero h.symm) hv12
    · exact absurd h hv1
    · exact absurd h hv12
    · have := congrArg (fun z => v1 ^^^ z) h; rw [BitVec.xor_self, bv_xor_cancel_left] at this; exact absurd this.symm hv2
    · exact absurd h hv2
    · exact absurd h.symm hv12
    · have := congrArg (fun z => z ^^^ v2) h; rw [BitVec.xor_self, bv_xor_cancel_right] at this; exact absurd this.symm hv1
    · exact absurd h hv12
    · have := congrArg (fun z => v1 ^^^ z) h; rw [bv_xor_cancel_left, BitVec.xor_self] at this; exact absurd this hv2
    · have := congrArg (fun z => z ^^^ v2) h; rw [bv_xor_cancel_right, BitVec.xor_self] at this; exact absurd this hv1
  have hproj : ∀ x : BitVec s, InPlane v1 v2 x → ∃ p : BitVec 2, emb p = x := by
    intro x hx; rcases hx with hx | hx | hx | hx <;> rw [hx]
    · exact ⟨0#2, rfl⟩
    · exact ⟨1#2, rfl⟩
    · exact ⟨2#2, rfl⟩
    · exact ⟨3#2, rfl⟩
  let u2 : Fin 4 → Fin 4 → BitVec 2 := fun i j => Classical.choose (hproj _ (hu_all i j))
  have hu2 : ∀ i j, emb (u2 i j) = spec.u_lo (R i 0) ^^^ spec.u_lo (R i j) :=
    fun i j => Classical.choose_spec (hproj _ (hu_all i j))
  let w2 : Fin 4 → Fin 4 → BitVec 2 := fun i j => Classical.choose (hproj _ (hw_all i j))
  have hw2 : ∀ i j, emb (w2 i j) = spec.w_lo (R 0 j) ^^^ spec.w_lo (R i j) :=
    fun i j => Classical.choose_spec (hproj _ (hw_all i j))
  obtain ⟨c0, hc0, hc1, hc2, hc3⟩ := exists_fresh_of_four hs
    (BitVec.allOnes s) (BitVec.allOnes s ^^^ v1) (BitVec.allOnes s ^^^ v2) (BitVec.allOnes s ^^^ (v1 ^^^ v2))
  let D : Fin 4 → BitVec 2 → Bool := fun i p =>
    xor (spec.A (a i) ((BitVec.allOnes s ^^^ emb p) ^^^ spec.u_lo (R i 0)))
        (spec.A (a i) ((c0 ^^^ emb p) ^^^ spec.u_lo (R i 0)))
  let E : Fin 4 → BitVec 2 → Bool := fun j p =>
    xor (spec.B (b j) ((BitVec.allOnes s ^^^ emb p) ^^^ spec.w_lo (R 0 j)))
        (spec.B (b j) ((c0 ^^^ emb p) ^^^ spec.w_lo (R 0 j)))
  apply bitvec2_k44_no_solution D E u2 w2
  · intro i j1 j2 h
    have h1 : spec.u_lo (R i 0) ^^^ spec.u_lo (R i j1) = spec.u_lo (R i 0) ^^^ spec.u_lo (R i j2) := by
      rw [← hu2 i j1, ← hu2 i j2, h]
    have hlo : spec.u_lo (R i j1) = spec.u_lo (R i j2) := by
      have := congrArg (fun z => spec.u_lo (R i 0) ^^^ z) h1; simpa [bv_xor_cancel_left] using this
    exact hb_inj j1 j2 (by rw [← hRw i j1, ← hRw i j2, spec.u_inj _ _ hlo ((hRu i j1).trans (hRu i j2).symm)])
  · intro j i1 i2 h
    have h1 : spec.w_lo (R 0 j) ^^^ spec.w_lo (R i1 j) = spec.w_lo (R 0 j) ^^^ spec.w_lo (R i2 j) := by
      rw [← hw2 i1 j, ← hw2 i2 j, h]
    have hlo : spec.w_lo (R i1 j) = spec.w_lo (R i2 j) := by
      have := congrArg (fun z => spec.w_lo (R 0 j) ^^^ z) h1; simpa [bv_xor_cancel_left] using this
    exact ha_inj i1 i2 (by rw [← hRu i1 j, ← hRu i2 j, spec.w_inj _ _ hlo ((hRw i1 j).trans (hRw i2 j).symm)])
  · intro i j p
    have hC1 := spec.readout (R i j) (BitVec.allOnes s ^^^ emb p)
    have hC2 := spec.readout (R i j) (c0 ^^^ emb p)
    rw [hRu i j, hRw i j] at hC1 hC2
    have h1_rhs : ((BitVec.allOnes s ^^^ emb p) == BitVec.allOnes s) = (p == 0#2) := by
      by_cases hp0 : p = 0#2
      · subst hp0; simp [emb, BitVec.xor_zero]
      · have hne : BitVec.allOnes s ^^^ emb p ≠ BitVec.allOnes s := by
          intro h
          have := congrArg (fun z => BitVec.allOnes s ^^^ z) h
          rw [bv_xor_cancel_left, BitVec.xor_self] at this
          exact hp0 (hemb_inj p 0#2 this)
        rw [beq_false_of_ne hne, beq_false_of_ne hp0]
    have h2_rhs : ((c0 ^^^ emb p) == BitVec.allOnes s) = false := by
      apply beq_false_of_ne; intro h
      have hc_eq : c0 = BitVec.allOnes s ^^^ emb p := by
        have := congrArg (fun z => z ^^^ emb p) h; simpa [bv_xor_cancel_right] using this
      rcases bv2_cases p with rfl | rfl | rfl | rfl
      · simp [emb, BitVec.xor_zero] at hc_eq; exact hc0 hc_eq
      · simp [emb] at hc_eq; exact hc1 hc_eq
      · simp [emb] at hc_eq; exact hc2 hc_eq
      · simp [emb] at hc_eq; exact hc3 hc_eq
    rw [h1_rhs] at hC1; rw [h2_rhs] at hC2
    have hA_arg : ∀ base : BitVec s, (base ^^^ emb (p ^^^ u2 i j)) ^^^ spec.u_lo (R i 0) =
        (base ^^^ emb p) ^^^ spec.u_lo (R i j) := by
      intro base
      rw [hemb_xor, hu2 i j, ← BitVec.xor_assoc base (emb p),
          BitVec.xor_comm (spec.u_lo (R i 0)) (spec.u_lo (R i j)), bv_xor_r_cancel]
    have hB_arg : ∀ base : BitVec s, (base ^^^ emb (p ^^^ w2 i j)) ^^^ spec.w_lo (R 0 j) =
        (base ^^^ emb p) ^^^ spec.w_lo (R i j) := by
      intro base
      rw [hemb_xor, hw2 i j, ← BitVec.xor_assoc base (emb p),
          BitVec.xor_comm (spec.w_lo (R 0 j)) (spec.w_lo (R i j)), bv_xor_r_cancel]
    dsimp only [D, E]
    rw [hA_arg (BitVec.allOnes s), hA_arg c0, hB_arg (BitVec.allOnes s), hB_arg c0]
    have hcomb : ∀ g a1 b1 a2 b2 t : Bool,
        xor g (xor a1 b1) = t → xor g (xor a2 b2) = false →
        xor (xor a1 a2) (xor b1 b2) = t := by decide
    exact hcomb _ _ _ _ _ _ hC1 hC2

def allBV (n : Nat) : List (BitVec n) :=
  (List.range (2 ^ n)).map (BitVec.ofNat n)

private theorem allBV_length (n : Nat) : (allBV n).length = 2 ^ n := by simp [allBV]

private theorem mem_allBV {n : Nat} (x : BitVec n) : x ∈ allBV n := by
  unfold allBV; rw [List.mem_map]
  exact ⟨x.toNat, List.mem_range.mpr x.isLt, BitVec.eq_of_toNat_eq (by simp)⟩

private theorem nodup_map_of_inj_on {α β : Type} {f : α → β} {l : List α}
    (hnd : l.Nodup) (hinj : ∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) : (l.map f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hcons.2 (fun x hx y hy h => hinj x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy) h)⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨b, hb, hfb⟩
    have heq := hinj b (List.mem_cons_of_mem a hb) a List.mem_cons_self hfb
    exact hcons.1 (heq ▸ hb)

private theorem nodup_getElem_inj {α : Type} {l : List α} (hnd : l.Nodup)
    {i j : Nat} (hi : i < l.length) (hj : j < l.length) (heq : l[i] = l[j]) : i = j := by
  induction l generalizing i j with
  | nil => cases hi
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    match i, j with
    | 0, 0 => rfl
    | 0, j + 1 =>
      simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
      exact absurd (heq ▸ List.getElem_mem (by simp at hj; omega)) hcons.1
    | i + 1, 0 =>
      simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
      exact absurd (heq.symm ▸ List.getElem_mem (by simp at hi; omega)) hcons.1
    | i + 1, j + 1 =>
      simp only [List.getElem_cons_succ] at heq
      exact congrArg Nat.succ (ih hcons.2 (by simp at hi; omega) (by simp at hj; omega) heq)

private theorem nodup_flatMap_of {α β : Type} {f : α → List β} {l : List α}
    (hnd : l.Nodup) (hf : ∀ a ∈ l, (f a).Nodup)
    (hdisj : ∀ a ∈ l, ∀ b ∈ l, a ≠ b → ∀ y ∈ f a, y ∉ f b) : (l.flatMap f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    rw [List.flatMap_cons, List.nodup_append]
    refine ⟨hf a List.mem_cons_self,
      ih hcons.2 (fun x hx => hf x (List.mem_cons_of_mem a hx))
        (fun x hx y hy hne => hdisj x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy) hne), ?_⟩
    intro y hy1 z hz heq
    subst heq
    rcases List.mem_flatMap.mp hz with ⟨b, hb, hy2⟩
    have hne : a ≠ b := fun h => hcons.1 (h ▸ hb)
    exact hdisj a List.mem_cons_self b (List.mem_cons_of_mem a hb) hne y hy1 hy2

private theorem nodup_allBV (n : Nat) : (allBV n).Nodup := by
  unfold allBV
  apply nodup_map_of_inj_on List.nodup_range
  intro a ha b hb heq
  have ha' := List.mem_range.mp ha
  have hb' := List.mem_range.mp hb
  have ht := congrArg BitVec.toNat heq
  simpa [Nat.mod_eq_of_lt ha', Nat.mod_eq_of_lt hb'] using ht

private theorem nodup_length_le_of_subset {α : Type} [DecidableEq α]
    {l1 l2 : List α} (hnd : l1.Nodup) (hsub : ∀ x ∈ l1, x ∈ l2) : l1.length ≤ l2.length := by
  induction l1 generalizing l2 with
  | nil => exact Nat.zero_le _
  | cons a xs ih =>
    have hcons := List.nodup_cons.mp hnd
    have ha : a ∈ l2 := hsub a List.mem_cons_self
    have hrec := ih hcons.2 (l2 := l2.erase a) (fun x hx => by
      have hne : x ≠ a := fun heq => hcons.1 (heq ▸ hx)
      exact (List.mem_erase_of_ne hne).mpr (hsub x (List.mem_cons_of_mem a hx)))
    have hlen_er : (l2.erase a).length + 1 = l2.length := by
      have h1 := List.length_erase_of_mem ha
      have hpos : 0 < l2.length := List.length_pos_of_mem ha
      omega
    simp only [List.length_cons]
    omega

theorem theorem7_s_eq_2k_impossible (k : Nat) (hk : 2 ≤ k) (spec : T3CatalyticSpec (2 * k) k) :
    False := by
  have hs3 : 3 ≤ 2 * k := by omega
  let pairs : List (BitVec k × BitVec k) :=
    (allBV k).flatMap (fun a => (allBV k).map (fun b => (a, b)))
  have hpairs_len : pairs.length = 2 ^ (2 * k) := by
    simp only [pairs, List.length_flatMap, List.length_map, allBV_length]
    have hsum_const : ∀ (l : List (BitVec k)) (c : Nat), (l.map (fun _ => c)).sum = l.length * c := by
      intro l c; induction l with | nil => simp | cons _ xs ih => simp [ih, Nat.succ_mul, Nat.add_comm]
    rw [hsum_const, allBV_length, ← Nat.pow_add, show k + k = 2 * k by omega]
  have hmem_pairs : ∀ p : BitVec k × BitVec k, p ∈ pairs := by
    intro ⟨a, b⟩; simp only [pairs, List.mem_flatMap, List.mem_map]
    exact ⟨a, mem_allBV a, b, mem_allBV b, rfl⟩
  let imgs : List (BitVec k × BitVec k) := (allBV (2 * k)).map (fun r => (spec.u_hi r, spec.w_hi r))
  have himgs_nd : imgs.Nodup := by
    unfold imgs
    apply nodup_map_of_inj_on (nodup_allBV (2 * k))
    intro r1 _ r2 _ h
    exact t3_no_parallel_edges (by omega) spec (Prod.mk.inj h).1 (Prod.mk.inj h).2
  have himgs_len : imgs.length = pairs.length := by rw [hpairs_len]; simp [imgs, allBV_length]
  have hsurj : ∀ (a b : BitVec k), ∃ r : BitVec (2 * k), spec.u_hi r = a ∧ spec.w_hi r = b := by
    intro a b
    have hmem : (a, b) ∈ imgs := by
      apply Classical.byContradiction; intro hnot
      have hsub : ∀ x ∈ imgs, x ∈ pairs.erase (a, b) := by
        intro x hx
        have hne : x ≠ (a, b) := fun heq => hnot (heq ▸ hx)
        exact (List.mem_erase_of_ne hne).mpr (hmem_pairs x)
      have hle := nodup_length_le_of_subset himgs_nd hsub
      have her := List.length_erase_of_mem (hmem_pairs (a, b))
      have hpos : 0 < pairs.length := List.length_pos_of_mem (hmem_pairs (a, b))
      omega
    rcases List.mem_map.mp hmem with ⟨r, _, hr⟩
    exact ⟨r, (Prod.mk.inj hr).1, (Prod.mk.inj hr).2⟩
  have hpow4 : 4 ≤ 2 ^ k := by
    calc 4 = 2 ^ 2 := by decide
      _ ≤ 2 ^ k := Nat.pow_le_pow_right (by omega) hk
  let a : Fin 4 → BitVec k := fun i => BitVec.ofNat k i.val
  let b : Fin 4 → BitVec k := fun j => BitVec.ofNat k j.val
  have hab_inj : ∀ i j : Fin 4, BitVec.ofNat k i.val = BitVec.ofNat k j.val → i = j := by
    intro i j h
    have ht := congrArg BitVec.toNat h
    simp [Nat.mod_eq_of_lt (by omega : i.val < 2^k), Nat.mod_eq_of_lt (by omega : j.val < 2^k)] at ht
    exact Fin.ext ht
  let R : Fin 4 → Fin 4 → BitVec (2 * k) := fun i j => Classical.choose (hsurj (a i) (b j))
  have hR : ∀ i j, spec.u_hi (R i j) = a i ∧ spec.w_hi (R i j) = b j :=
    fun i j => Classical.choose_spec (hsurj (a i) (b j))
  exact t3_no_k44 hs3 spec a b hab_inj hab_inj R (fun i j => (hR i j).1) (fun i j => (hR i j).2)

private theorem triple_convex_nat (M x : Nat) :
    M * (M - 1) * (M - 2) + 3 * (M - 1) * (M - 1) * x ≤
    x * (x - 1) * (x - 2) + 3 * (M - 1) * (M - 1) * M := by
  by_cases hM : M ≤ 1
  · have h1 : M - 1 = 0 := by omega
    simp [h1]
  · have hdiff_all : ∀ t : Nat, 2 ≤ t → (t + 1) * t * (t - 1) = t * (t - 1) * (t - 2) + 3 * t * (t - 1) := by
      intro t ht
      obtain ⟨u, rfl⟩ : ∃ u, t = u + 2 := ⟨t - 2, by omega⟩
      have h1 : u + 2 - 1 = u + 1 := by omega
      have h2 : u + 2 - 2 = u := by omega
      have h3 : u + 2 + 1 = u + 3 := by omega
      rw [h1, h2, h3]
      calc (u + 3) * (u + 2) * (u + 1)
          = (u + 3) * ((u + 2) * (u + 1)) := Nat.mul_assoc _ _ _
        _ = ((u + 2) * (u + 1)) * (u + 3) := Nat.mul_comm _ _
        _ = ((u + 2) * (u + 1)) * u + ((u + 2) * (u + 1)) * 3 := Nat.mul_add _ u 3
        _ = (u + 2) * (u + 1) * u + 3 * ((u + 2) * (u + 1)) := by rw [Nat.mul_comm ((u + 2) * (u + 1)) 3]
        _ = (u + 2) * (u + 1) * u + 3 * (u + 2) * (u + 1) := by rw [Nat.mul_assoc 3 (u + 2) (u + 1)]
    have hstep_up : ∀ t : Nat, M ≤ t →
        3 * (M - 1) * (M - 1) + t * (t - 1) * (t - 2) ≤ (t + 1) * t * (t - 1) := by
      intro t ht
      rw [hdiff_all t (by omega)]
      have hmono : (M - 1) * (M - 1) ≤ t * (t - 1) := Nat.mul_le_mul (by omega) (by omega)
      have h3 := Nat.mul_le_mul_left 3 hmono
      rw [← Nat.mul_assoc, ← Nat.mul_assoc] at h3
      omega
    have hstep_dn : ∀ t : Nat, t < M →
        (t + 1) * t * (t - 1) ≤ t * (t - 1) * (t - 2) + 3 * (M - 1) * (M - 1) := by
      intro t ht
      by_cases ht1 : t ≤ 1
      · have : (t + 1) * t * (t - 1) = 0 := by
          rcases (by omega : t = 0 ∨ t = 1) with rfl | rfl <;> rfl
        rw [this]; exact Nat.zero_le _
      · rw [hdiff_all t (by omega)]
        have hmono : t * (t - 1) ≤ (M - 1) * (M - 1) := Nat.mul_le_mul (by omega) (by omega)
        have h3 := Nat.mul_le_mul_left 3 hmono
        rw [← Nat.mul_assoc, ← Nat.mul_assoc] at h3
        omega
    by_cases hle : M ≤ x
    · obtain ⟨d, rfl⟩ : ∃ d, x = M + d := ⟨x - M, by omega⟩
      induction d with
      | zero => simp
      | succ d ih =>
        have hst := hstep_up (M + d) (by omega)
        have h1 : M + (d + 1) = M + d + 1 := by omega
        rw [h1]
        have hmul : 3 * (M - 1) * (M - 1) * (M + d + 1) =
            3 * (M - 1) * (M - 1) * (M + d) + 3 * (M - 1) * (M - 1) := by
          rw [Nat.mul_add, Nat.mul_one]
        rw [hmul]
        have hsub : M + d + 1 - 1 = M + d := by omega
        have hsub2 : M + d + 1 - 2 = M + d - 1 := by omega
        rw [hsub, hsub2]
        omega
    · have hdown : ∀ d x : Nat, x + d = M →
          M * (M - 1) * (M - 2) + 3 * (M - 1) * (M - 1) * x ≤
          x * (x - 1) * (x - 2) + 3 * (M - 1) * (M - 1) * M := by
        intro d
        induction d with
        | zero =>
          intro x hx
          have hxM : x = M := by omega
          rw [hxM]
          exact Nat.le_refl _
        | succ d ih =>
          intro x hx
          have hrec := ih (x + 1) (by omega)
          have hst := hstep_dn x (by omega)
          have hmul : 3 * (M - 1) * (M - 1) * (x + 1) =
              3 * (M - 1) * (M - 1) * x + 3 * (M - 1) * (M - 1) := by
            rw [Nat.mul_add, Nat.mul_one]
          rw [hmul] at hrec
          have hsub1 : x + 1 - 1 = x := by omega
          have hsub2 : x + 1 - 2 = x - 1 := by omega
          rw [hsub1, hsub2] at hrec
          omega
      exact hdown (M - x) x (by omega)

theorem theorem7_t3_k35_lower_bound {s k : Nat} (hs : 3 ≤ s) (hks : k ≤ s)
    (spec : T3CatalyticSpec s k) :
    let m := s - k
    2 ^ m * (2 ^ m - 1) * (2 ^ m - 2) ≤ 4 * (2 ^ k - 1) * (2 ^ k - 2) := by
  intro m
  let M := 2 ^ m
  let N := 2 ^ k
  have hNM : N * M = 2 ^ s := by
    simp only [N, M, m, ← Nat.pow_add, Nat.add_sub_of_le hks]
  let fiber (b : BitVec k) : List (BitVec s) := (allBV s).filter (fun r => spec.w_hi r == b)
  let degR (b : BitVec k) : Nat := (fiber b).length
  have hsum_deg : ((allBV k).map degR).sum = N * M := by
    rw [hNM, ← allBV_length s]
    have hpart : ∀ (rs : List (BitVec s)) (bs : List (BitVec k)),
        bs.Nodup → (∀ r ∈ rs, spec.w_hi r ∈ bs) →
        (bs.map (fun b => (rs.filter (fun r => spec.w_hi r == b)).length)).sum = rs.length := by
      intro rs bs hnd hall
      induction rs with
      | nil =>
        have h0 : ∀ l : List (BitVec k), (l.map (fun _ => 0)).sum = 0 := by
          intro l; induction l with | nil => rfl | cons _ ys ih => simp [ih]
        simpa [List.filter_nil] using h0 bs
      | cons r xs ih =>
        have hr_in : spec.w_hi r ∈ bs := hall r List.mem_cons_self
        have hxs := ih (fun y hy => hall y (List.mem_cons_of_mem r hy))
        have hinc : ∀ (l : List (BitVec k)), l.Nodup → spec.w_hi r ∈ l →
            (l.map (fun b => ((r :: xs).filter (fun y => spec.w_hi y == b)).length)).sum =
            (l.map (fun b => (xs.filter (fun y => spec.w_hi y == b)).length)).sum + 1 := by
          intro l hl hmem
          induction l with
          | nil => cases hmem
          | cons b ys ihy =>
            have hbc := List.nodup_cons.mp hl
            simp only [List.map_cons, List.sum_cons]
            by_cases hbr : spec.w_hi r = b
            · subst hbr
              rw [List.filter_cons]
              simp only [beq_self_eq_true, ↓reduceIte, List.length_cons]
              have hsame : (ys.map (fun b' => ((r :: xs).filter (fun y => spec.w_hi y == b')).length)).sum =
                  (ys.map (fun b' => (xs.filter (fun y => spec.w_hi y == b')).length)).sum := by
                congr 1; apply List.map_congr_left
                intro b' hb'
                have hne : spec.w_hi r ≠ b' := fun heq => hbc.1 (heq ▸ hb')
                rw [List.filter_cons]; simp [beq_false_of_ne hne]
              rw [hsame]; omega
            · rw [List.filter_cons]
              simp only [beq_false_of_ne hbr, Bool.false_eq_true, ↓reduceIte]
              have hmem' : spec.w_hi r ∈ ys := by
                rcases List.mem_cons.mp hmem with heq | hm
                · exact absurd heq hbr
                · exact hm
              rw [ihy hbc.2 hmem']; omega
        rw [hinc bs hnd hr_in, hxs, List.length_cons]
    exact hpart (allBV s) (allBV k) (nodup_allBV k) (fun r _ => mem_allBV (spec.w_hi r))
  have hjensen : N * (M * (M - 1) * (M - 2)) ≤
      ((allBV k).map (fun b => degR b * (degR b - 1) * (degR b - 2))).sum := by
    let K := 3 * (M - 1) * (M - 1)
    let C := M * (M - 1) * (M - 2)
    have hsum_ineq : ∀ (l : List Nat),
        l.length * C + K * l.sum ≤
        (l.map (fun x => x * (x - 1) * (x - 2))).sum + K * (l.length * M) := by
      intro l
      induction l with
      | nil => simp
      | cons x xs ih =>
        have ht : C + K * x ≤ x * (x - 1) * (x - 2) + K * M := triple_convex_nat M x
        have hlen : (x :: xs).length * C = xs.length * C + C := by
          rw [List.length_cons, Nat.add_mul, Nat.one_mul]
        have hsum : K * (x :: xs).sum = K * x + K * xs.sum := by
          rw [List.sum_cons, Nat.mul_add]
        have hrhs : K * ((x :: xs).length * M) = K * (xs.length * M) + K * M := by
          rw [List.length_cons, Nat.add_mul, Nat.one_mul, Nat.mul_add]
        rw [hlen, hsum, hrhs, List.map_cons, List.sum_cons]
        omega
    have hinst := hsum_ineq ((allBV k).map degR)
    rw [List.length_map, allBV_length, hsum_deg, List.map_map] at hinst
    change N * C + K * (N * M) ≤
      ((allBV k).map (fun b => degR b * (degR b - 1) * (degR b - 2))).sum + K * (N * M) at hinst
    exact Nat.le_of_add_le_add_right hinst
  let distTriples {α : Type} [DecidableEq α] (l : List α) : List (α × α × α) :=
    l.flatMap (fun x0 => (l.erase x0).flatMap (fun x1 => ((l.erase x0).erase x1).map (fun x2 => (x0, x1, x2))))
  have hdistTriples_len : ∀ {α : Type} [DecidableEq α] (l : List α), l.Nodup →
      (distTriples l).length = l.length * (l.length - 1) * (l.length - 2) := by
    intro α _ l hnd
    have hsum_const : ∀ {β : Type} (xs : List β) (c : Nat), (xs.map (fun _ => c)).sum = xs.length * c := by
      intro β xs c; induction xs with | nil => simp | cons _ ys ih => simp [ih, Nat.succ_mul, Nat.add_comm]
    unfold distTriples; rw [List.length_flatMap]
    have h1 : (l.map (fun x0 => ((l.erase x0).flatMap (fun x1 => ((l.erase x0).erase x1).map (fun x2 => (x0, x1, x2)))).length)) =
        l.map (fun _ => (l.length - 1) * (l.length - 2)) := by
      apply List.map_congr_left; intro x0 hx0
      rw [List.length_flatMap]
      have hlen1 : (l.erase x0).length = l.length - 1 := List.length_erase_of_mem hx0
      have h2 : ((l.erase x0).map (fun x1 => (((l.erase x0).erase x1).map (fun x2 => (x0, x1, x2))).length)) =
          (l.erase x0).map (fun _ => l.length - 2) := by
        apply List.map_congr_left; intro x1 hx1
        rw [List.length_map, List.length_erase_of_mem hx1, hlen1]; omega
      rw [h2, hsum_const, hlen1]
    rw [h1, hsum_const, Nat.mul_assoc]
  let allTriplesR : List (BitVec s × BitVec s × BitVec s) :=
    (allBV k).flatMap (fun b => distTriples (fiber b))
  have hallR_len : allTriplesR.length = ((allBV k).map (fun b => degR b * (degR b - 1) * (degR b - 2))).sum := by
    unfold allTriplesR; rw [List.length_flatMap]; congr 1; apply List.map_congr_left
    intro b _; exact hdistTriples_len (fiber b) ((nodup_allBV s).filter _)
  let hasEdge (a b : BitVec k) : Bool := (allBV s).any (fun r => (spec.u_hi r == a) && (spec.w_hi r == b))
  let commonB (a0 a1 a2 : BitVec k) : List (BitVec k) :=
    (allBV k).filter (fun b => hasEdge a0 b && hasEdge a1 b && hasEdge a2 b)
  have hcommonB_le4 : ∀ a0 a1 a2 : BitVec k, a0 ≠ a1 → a0 ≠ a2 → a1 ≠ a2 →
      (commonB a0 a1 a2).length ≤ 4 := by
    intro a0 a1 a2 h01 h02 h12
    apply Classical.byContradiction; intro hgt
    let bs := commonB a0 a1 a2
    have hgt' : ¬ bs.length ≤ 4 := hgt
    have hge5 : 5 ≤ bs.length := by omega
    have hbs_nd : bs.Nodup := (nodup_allBV k).filter _
    let aF : Fin 3 → BitVec k := fun i => match i with | 0 => a0 | 1 => a1 | 2 => a2
    let bF : Fin 5 → BitVec k := fun j => bs[j.val]'(by omega)
    have haF_inj : ∀ i j : Fin 3, aF i = aF j → i = j := by
      intro i j h
      match i, j with
      | ⟨0,_⟩, ⟨0,_⟩ => rfl | ⟨1,_⟩, ⟨1,_⟩ => rfl | ⟨2,_⟩, ⟨2,_⟩ => rfl
      | ⟨0,_⟩, ⟨1,_⟩ => exact absurd h h01 | ⟨0,_⟩, ⟨2,_⟩ => exact absurd h h02
      | ⟨1,_⟩, ⟨0,_⟩ => exact absurd h.symm h01 | ⟨1,_⟩, ⟨2,_⟩ => exact absurd h h12
      | ⟨2,_⟩, ⟨0,_⟩ => exact absurd h.symm h02 | ⟨2,_⟩, ⟨1,_⟩ => exact absurd h.symm h12
    have hbF_inj : ∀ i j : Fin 5, bF i = bF j → i = j := by
      intro i j h; exact Fin.ext (nodup_getElem_inj hbs_nd (by omega) (by omega) h)
    have hex : ∀ (i : Fin 3) (j : Fin 5), ∃ r : BitVec s, spec.u_hi r = aF i ∧ spec.w_hi r = bF j := by
      intro i j
      have hmem : bF j ∈ commonB a0 a1 a2 := List.getElem_mem (by omega)
      have hflt := (List.mem_filter.mp hmem).2
      have hedge : hasEdge (aF i) (bF j) = true := by
        simp only [Bool.and_eq_true] at hflt
        match i with
        | 0 => exact hflt.1.1
        | 1 => exact hflt.1.2
        | 2 => exact hflt.2
      rcases List.any_eq_true.mp hedge with ⟨r, _, hr⟩
      simp only [Bool.and_eq_true, beq_iff_eq] at hr
      exact ⟨r, hr.1, hr.2⟩
    let R : Fin 3 → Fin 5 → BitVec s := fun i j => Classical.choose (hex i j)
    have hR : ∀ i j, spec.u_hi (R i j) = aF i ∧ spec.w_hi (R i j) = bF j :=
      fun i j => Classical.choose_spec (hex i j)
    exact t3_no_k35 hs spec aF bF haF_inj hbF_inj R (fun i j => (hR i j).1) (fun i j => (hR i j).2)
  let allTriplesA : List ((BitVec k × BitVec k × BitVec k) × BitVec k) :=
    (distTriples (allBV k)).flatMap (fun t => (commonB t.1 t.2.1 t.2.2).map (fun b => (t, b)))
  have hallA_le : allTriplesA.length ≤ 4 * (N * (N - 1) * (N - 2)) := by
    unfold allTriplesA; rw [List.length_flatMap]
    have hle_sum : ∀ (l : List (BitVec k × BitVec k × BitVec k)),
        (∀ t ∈ l, t.1 ≠ t.2.1 ∧ t.1 ≠ t.2.2 ∧ t.2.1 ≠ t.2.2) →
        (l.map (fun t => ((commonB t.1 t.2.1 t.2.2).map (fun b => (t, b))).length)).sum ≤ 4 * l.length := by
      intro l hall
      induction l with
      | nil => simp
      | cons t xs ih =>
        have ht := hall t List.mem_cons_self
        have hcb := hcommonB_le4 t.1 t.2.1 t.2.2 ht.1 ht.2.1 ht.2.2
        have hrec := ih (fun y hy => hall y (List.mem_cons_of_mem t hy))
        rw [List.map_cons, List.sum_cons, List.length_map, List.length_cons, Nat.mul_add, Nat.mul_one]
        omega
    have hdist_ne : ∀ t ∈ distTriples (allBV k), t.1 ≠ t.2.1 ∧ t.1 ≠ t.2.2 ∧ t.2.1 ≠ t.2.2 := by
      intro t ht
      simp only [distTriples, List.mem_flatMap, List.mem_map] at ht
      rcases ht with ⟨a0, _, a1, ha1, a2, ha2, rfl⟩
      have hnd1 := (nodup_allBV k).erase a0
      have h01 : a0 ≠ a1 := fun h => by subst h; exact (List.Nodup.not_mem_erase (nodup_allBV k)) ha1
      have h12 : a1 ≠ a2 := fun h => by subst h; exact (List.Nodup.not_mem_erase hnd1) ha2
      have h02 : a0 ≠ a2 := fun h => by subst h; exact (List.Nodup.not_mem_erase (nodup_allBV k)) (List.mem_of_mem_erase ha2)
      exact ⟨h01, h02, h12⟩
    have hbound := hle_sum (distTriples (allBV k)) hdist_ne
    rw [hdistTriples_len (allBV k) (nodup_allBV k), allBV_length] at hbound
    exact hbound
  let phi : (BitVec s × BitVec s × BitVec s) → ((BitVec k × BitVec k × BitVec k) × BitVec k) :=
    fun t => ((spec.u_hi t.1, spec.u_hi t.2.1, spec.u_hi t.2.2), spec.w_hi t.1)
  have hallR_props : ∀ t ∈ allTriplesR,
      t.1 ≠ t.2.1 ∧ t.1 ≠ t.2.2 ∧ t.2.1 ≠ t.2.2 ∧
      spec.w_hi t.1 = spec.w_hi t.2.1 ∧ spec.w_hi t.1 = spec.w_hi t.2.2 := by
    intro t ht
    simp only [allTriplesR, distTriples, List.mem_flatMap, List.mem_map] at ht
    rcases ht with ⟨b, _, r0, hr0, r1, hr1, r2, hr2, rfl⟩
    have hnd_f : (fiber b).Nodup := (nodup_allBV s).filter _
    have h01 : r0 ≠ r1 := fun h => by subst h; exact (List.Nodup.not_mem_erase hnd_f) hr1
    have h12 : r1 ≠ r2 := fun h => by subst h; exact (List.Nodup.not_mem_erase (hnd_f.erase r0)) hr2
    have h02 : r0 ≠ r2 := fun h => by subst h; exact (List.Nodup.not_mem_erase hnd_f) (List.mem_of_mem_erase hr2)
    have hw0 : spec.w_hi r0 = b := beq_iff_eq.mp (List.mem_filter.mp hr0).2
    have hw1 : spec.w_hi r1 = b := beq_iff_eq.mp (List.mem_filter.mp (List.mem_of_mem_erase hr1)).2
    have hw2 : spec.w_hi r2 = b := beq_iff_eq.mp (List.mem_filter.mp (List.mem_of_mem_erase (List.mem_of_mem_erase hr2))).2
    exact ⟨h01, h02, h12, hw0.trans hw1.symm, hw0.trans hw2.symm⟩
  have hphi_nd : (allTriplesR.map phi).Nodup := by
    have hallR_nd : allTriplesR.Nodup := by
      have hdt_nd : ∀ {α : Type} [DecidableEq α] (l : List α), l.Nodup → (distTriples l).Nodup := by
        intro α _ l hnd
        unfold distTriples
        apply nodup_flatMap_of hnd
        · intro x0 _
          apply nodup_flatMap_of (hnd.erase x0)
          · intro x1 _
            apply nodup_map_of_inj_on ((hnd.erase x0).erase x1)
            intro a _ b _ h; exact (Prod.mk.inj (Prod.mk.inj h).2).2
          · intro x1 _ x1' _ hne t ht1 ht2
            rcases List.mem_map.mp ht1 with ⟨_, _, rfl⟩
            rcases List.mem_map.mp ht2 with ⟨_, _, heq⟩
            exact hne (Prod.mk.inj (Prod.mk.inj heq).2).1.symm
        · intro x0 _ x0' _ hne t ht1 ht2
          simp only [List.mem_flatMap, List.mem_map] at ht1 ht2
          rcases ht1 with ⟨_, _, _, _, rfl⟩
          rcases ht2 with ⟨_, _, _, _, heq⟩
          exact hne (Prod.mk.inj heq).1.symm
      unfold allTriplesR
      apply nodup_flatMap_of (nodup_allBV k)
      · intro b _; exact hdt_nd (fiber b) ((nodup_allBV s).filter _)
      · intro b1 _ b2 _ hne t ht1 ht2
        simp only [distTriples, List.mem_flatMap, List.mem_map] at ht1 ht2
        rcases ht1 with ⟨r0, hr0, _, _, _, _, rfl⟩
        rcases ht2 with ⟨r0', hr0', _, _, _, _, heq⟩
        have hr0eq := (Prod.mk.inj heq).1
        subst hr0eq
        have hb1 := beq_iff_eq.mp (List.mem_filter.mp hr0).2
        have hb2 := beq_iff_eq.mp (List.mem_filter.mp hr0').2
        exact hne (hb1.symm.trans hb2)
    apply nodup_map_of_inj_on hallR_nd
    intro t1 ht1 t2 ht2 hphi
    have hp1 := hallR_props t1 ht1
    have hp2 := hallR_props t2 ht2
    have hu0 := (Prod.mk.inj (Prod.mk.inj hphi).1).1
    have hu1 := (Prod.mk.inj (Prod.mk.inj (Prod.mk.inj hphi).1).2).1
    have hu2 := (Prod.mk.inj (Prod.mk.inj (Prod.mk.inj hphi).1).2).2
    have hw0 := (Prod.mk.inj hphi).2
    have hr0 := t3_no_parallel_edges (by omega) spec hu0 hw0
    have hr1 := t3_no_parallel_edges (by omega) spec hu1 (hp1.2.2.2.1.symm.trans (hw0.trans hp2.2.2.2.1))
    have hr2 := t3_no_parallel_edges (by omega) spec hu2 (hp1.2.2.2.2.symm.trans (hw0.trans hp2.2.2.2.2))
    exact Prod.ext hr0 (Prod.ext hr1 hr2)
  have hphi_sub : ∀ y ∈ allTriplesR.map phi, y ∈ allTriplesA := by
    intro y hy
    rcases List.mem_map.mp hy with ⟨t, ht, rfl⟩
    have hp := hallR_props t ht
    have ha01 : spec.u_hi t.1 ≠ spec.u_hi t.2.1 := fun h => hp.1 (t3_no_parallel_edges (by omega) spec h hp.2.2.2.1)
    have ha02 : spec.u_hi t.1 ≠ spec.u_hi t.2.2 := fun h => hp.2.1 (t3_no_parallel_edges (by omega) spec h hp.2.2.2.2)
    have ha12 : spec.u_hi t.2.1 ≠ spec.u_hi t.2.2 := fun h => hp.2.2.1 (t3_no_parallel_edges (by omega) spec h (hp.2.2.2.1.symm.trans hp.2.2.2.2))
    simp only [allTriplesA, List.mem_flatMap, List.mem_map]
    refine ⟨(spec.u_hi t.1, spec.u_hi t.2.1, spec.u_hi t.2.2), ?_, spec.w_hi t.1, ?_, rfl⟩
    · simp only [distTriples, List.mem_flatMap, List.mem_map]
      refine ⟨spec.u_hi t.1, mem_allBV _, spec.u_hi t.2.1,
        (List.mem_erase_of_ne ha01.symm).mpr (mem_allBV _),
        spec.u_hi t.2.2,
        (List.mem_erase_of_ne ha12.symm).mpr ((List.mem_erase_of_ne ha02.symm).mpr (mem_allBV _)),
        rfl⟩
    · simp only [commonB, List.mem_filter, Bool.and_eq_true]
      refine ⟨mem_allBV _, ⟨⟨?_, ?_⟩, ?_⟩⟩
      · exact List.any_eq_true.mpr ⟨t.1, mem_allBV _, by simp⟩
      · exact List.any_eq_true.mpr ⟨t.2.1, mem_allBV _, by simp [hp.2.2.2.1]⟩
      · exact List.any_eq_true.mpr ⟨t.2.2, mem_allBV _, by simp [hp.2.2.2.2]⟩
  have hlen_le : allTriplesR.length ≤ allTriplesA.length := by
    simpa [List.length_map] using nodup_length_le_of_subset hphi_nd hphi_sub
  have hcomb : N * (M * (M - 1) * (M - 2)) ≤ N * (4 * (N - 1) * (N - 2)) := by
    calc N * (M * (M - 1) * (M - 2))
        ≤ allTriplesR.length := hallR_len ▸ hjensen
      _ ≤ allTriplesA.length := hlen_le
      _ ≤ 4 * (N * (N - 1) * (N - 2)) := hallA_le
      _ = N * (4 * (N - 1) * (N - 2)) := by
          calc 4 * (N * (N - 1) * (N - 2))
              = (4 * (N * (N - 1))) * (N - 2) := (Nat.mul_assoc 4 (N * (N - 1)) (N - 2)).symm
            _ = ((4 * N) * (N - 1)) * (N - 2) := by rw [Nat.mul_assoc 4 N (N - 1)]
            _ = ((N * 4) * (N - 1)) * (N - 2) := by rw [Nat.mul_comm 4 N]
            _ = (N * (4 * (N - 1))) * (N - 2) := by rw [Nat.mul_assoc N 4 (N - 1)]
            _ = N * (4 * (N - 1) * (N - 2)) := Nat.mul_assoc N (4 * (N - 1)) (N - 2)
  have hNpos : 0 < N := Nat.pow_pos (by omega)
  exact Nat.le_of_mul_le_mul_left hcomb hNpos

theorem theorem7_4d2c_t3_impossible : ¬ Nonempty (T3CatalyticSpec 4 2) :=
  fun ⟨spec⟩ => theorem7_s_eq_2k_impossible 2 (by omega) spec

theorem theorem7_6d3c_t3_impossible : ¬ Nonempty (T3CatalyticSpec 6 3) :=
  fun ⟨spec⟩ => by
    have h := theorem7_t3_k35_lower_bound (s := 6) (k := 3) (by omega) (by omega) spec
    simp at h

theorem theorem7_8d4c_t3_impossible : ¬ Nonempty (T3CatalyticSpec 8 4) :=
  fun ⟨spec⟩ => by
    have h := theorem7_t3_k35_lower_bound (s := 8) (k := 4) (by omega) (by omega) spec
    simp at h

theorem theorem7_11d6c_t3_impossible : ¬ Nonempty (T3CatalyticSpec 11 6) :=
  fun ⟨spec⟩ => by
    have h := theorem7_t3_k35_lower_bound (s := 11) (k := 6) (by omega) (by omega) spec
    simp at h

end Thm7_T3_LowerBound
end Wall3.Theorem6_7
