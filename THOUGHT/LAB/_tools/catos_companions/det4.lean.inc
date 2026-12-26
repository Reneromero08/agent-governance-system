-- Shared proof fragment for the pinned CatOS v426 and v427 sources.
-- Insert after their own det4 definition. Bit i of each Nat represents input i.
-- The lower and upper halves of a bit plane repeat for every lower bit.
-- The new high bit is false in the lower half and true in the upper half.
def onesMask (n : Nat) := (1 <<< (2^n)) - 1
theorem onesMask_spec (n i : Nat) : (onesMask n).testBit i = decide (i < 2^n) := by
  rw [onesMask, Nat.one_shiftLeft, Nat.testBit_two_pow_sub_one]

def bitPlane : Nat -> Nat -> Nat
  | 0, _ => 0
  | n+1, k =>
    if k = n then onesMask n <<< (2^n)
    else (bitPlane n k &&& onesMask n) ||| (bitPlane n k <<< (2^n))

theorem bitPlane_ok (n k i : Nat) (hk : k < n) (hi : i < 2^n) :
    (bitPlane n k).testBit i = i.testBit k := by
  induction n generalizing i with
  | zero => omega
  | succ n ih =>
    rw [Nat.pow_succ] at hi
    rw [bitPlane]
    by_cases h : i < 2^n
    · have hn : ¬ i ≥ 2^n := by omega
      by_cases p : k = n
      · subst k
        simp [hn, Nat.testBit_lt_two_pow h]
      · simp [p, hn, onesMask_spec, h, ih i (by omega) h]
    · have hi' : i - 2^n < 2^n := by omega
      have hg : i ≥ 2^n := by omega
      have eq : i = 2^n + (i - 2^n) := by omega
      by_cases p : k = n
      · subst k
        have ht : i.testBit n = true := by
          rw [eq, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow hi']
          rfl
        simp [hg, ht, onesMask_spec, hi']
      · have klt : k < n := by omega
        have ht : i.testBit k = (i - 2^n).testBit k := by
          conv => lhs; rw [eq, Nat.testBit_two_pow_add_gt klt]
        simp [p, onesMask_spec, h, hg, ih _ klt hi', ht]

theorem mask4_diff (x y : BitVec 4) :
  ((x.getLsbD 0 ^^ y.getLsbD 0) || (x.getLsbD 1 ^^ y.getLsbD 1) ||
   (x.getLsbD 2 ^^ y.getLsbD 2) || (x.getLsbD 3 ^^ y.getLsbD 3)) = (x != y) := by
  have hx (a b : Bool) : (a ^^ b) = true ↔ a ≠ b := by cases a <;> cases b <;> decide
  apply Bool.eq_iff_iff.mpr
  simp only [Bool.or_eq_true, hx, bne_iff_ne]
  constructor
  · intro h e
    subst y
    simp at h
  · intro ne
    apply Classical.byContradiction
    intro neg
    apply ne
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [not_or, ne_eq, Classical.not_not] at neg
    have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
    rcases this with h | h | h | h <;> subst i
    · exact neg.1.1.1
    · exact neg.1.1.2
    · exact neg.1.2
    · exact neg.2

-- A row consists of four planes. RowOK connects them to the four bits
-- read by the original det4 at an arbitrary input b.
abbrev RowM := Nat -> Nat
def rowAt (c : BitVec 16) (start j : Nat) : Nat :=
  bitPlane 16 (start+j) ^^^ (if c.getLsbD (start+j) then onesMask 16 else 0)
def zeroM : RowM := fun _ => 0
def plusM (x y : RowM) : RowM := fun i => x i ^^^ y i
def diffM (x y : RowM) : Nat :=
  (x 0 ^^^ y 0) ||| (x 1 ^^^ y 1) ||| (x 2 ^^^ y 2) ||| (x 3 ^^^ y 3)
def RowOK (b : BitVec 16) (x : RowM) (a : BitVec 4) : Prop :=
  ∀ j, j < 4 -> (x j).testBit b.toNat = a.getLsbD j
theorem onesMask_ok (b : BitVec 16) : (onesMask 16).testBit b.toNat = true := by
  rw [onesMask_spec]
  exact decide_eq_true b.isLt
theorem row_ok (b c : BitVec 16) (s : Nat) (hs : s ≤ 12) :
    RowOK b (rowAt c s) ((b ^^^ c).extractLsb' s 4) := by
  intro j hj
  rw [rowAt, Nat.testBit_xor, bitPlane_ok 16 _ _ (by omega) b.isLt, BitVec.testBit_toNat,
      BitVec.getLsbD_extractLsb', BitVec.getLsbD_xor]
  cases c.getLsbD (s+j) <;> simp [hj, onesMask_ok]
theorem zero_ok (b : BitVec 16) : RowOK b zeroM 0#4 := by
  intro j _
  simp [zeroM]
theorem plus_ok {b : BitVec 16} {x y : RowM} {a c : BitVec 4}
    (hx : RowOK b x a) (hy : RowOK b y c) : RowOK b (plusM x y) (a ^^^ c) := by
  intro j h
  rw [plusM, Nat.testBit_xor, hx j h, hy j h, BitVec.getLsbD_xor]
theorem diff_ok {b : BitVec 16} {x y : RowM} {a c : BitVec 4}
    (hx : RowOK b x a) (hy : RowOK b y c) :
    (diffM x y).testBit b.toNat = (a != c) := by
  simp only [diffM, Nat.testBit_or, Nat.testBit_xor,
    hx 0 (by decide), hx 1 (by decide), hx 2 (by decide), hx 3 (by decide),
    hy 0 (by decide), hy 1 (by decide), hy 2 (by decide), hy 3 (by decide)]
  exact mask4_diff a c

-- Test each row against every linear combination of preceding rows,
-- using the same fifteen comparisons as det4. No witness table is trusted.
def tableDet (c : BitVec 16) : Nat :=
  let t0 := rowAt c 0
  let t1 := rowAt c 4
  let t2 := rowAt c 8
  let t3 := rowAt c 12
  diffM t0 zeroM &&&
  diffM t1 zeroM &&&
  diffM t1 t0 &&&
  diffM t2 zeroM &&&
  diffM t2 t0 &&&
  diffM t2 t1 &&&
  diffM t2 (plusM t0 t1) &&&
  diffM t3 zeroM &&&
  diffM t3 t0 &&&
  diffM t3 t1 &&&
  diffM t3 (plusM t0 t1) &&&
  diffM t3 t2 &&&
  diffM t3 (plusM t0 t2) &&&
  diffM t3 (plusM t1 t2) &&&
  diffM t3 (plusM (plusM t0 t1) t2)

-- Project a kernel-checked table equality back to a statement about b.
theorem tableDet_ok (b c : BitVec 16) :
    (tableDet c).testBit b.toNat = det4 (b ^^^ c) := by
  have h0 := row_ok b c 0 (by decide)
  have h1 := row_ok b c 4 (by decide)
  have h2 := row_ok b c 8 (by decide)
  have h3 := row_ok b c 12 (by decide)
  simp only [tableDet, Nat.testBit_and,
    diff_ok h0 (zero_ok b),
    diff_ok h1 (zero_ok b),
    diff_ok h1 h0,
    diff_ok h2 (zero_ok b),
    diff_ok h2 h0,
    diff_ok h2 h1,
    diff_ok h2 (plus_ok h0 h1),
    diff_ok h3 (zero_ok b),
    diff_ok h3 h0,
    diff_ok h3 h1,
    diff_ok h3 (plus_ok h0 h1),
    diff_ok h3 h2,
    diff_ok h3 (plus_ok h0 h2),
    diff_ok h3 (plus_ok h1 h2),
    diff_ok h3 (plus_ok (plus_ok h0 h1) h2)]
  rfl
