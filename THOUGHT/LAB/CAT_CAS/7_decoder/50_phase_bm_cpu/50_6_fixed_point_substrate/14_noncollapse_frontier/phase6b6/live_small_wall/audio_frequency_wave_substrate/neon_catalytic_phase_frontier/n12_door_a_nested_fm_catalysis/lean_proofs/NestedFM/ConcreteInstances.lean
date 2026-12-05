import NestedFM.TC0Collapse

namespace NestedFM

/-! Concrete non-vacuous instantiations of our general theorems over:
    1. Z_6 -> F_7 -> F_29 (g = 3, h = 7)
    2. Z_2 -> F_3 -> F_7   (b = 1 AND_{1,1} / TC^0)
    3. Z_2 -> F_5 -> F_11  (b = 2 AND_{2,2} / TC^0)
    4. Z_2 -> F_7 -> F_29  (b = 3 AND_{3,3} / TC^0)
    5. Z_2 -> F_11 -> F_23 (b = 4 AND_{4,4} / TC^0)
    All domain and order hypotheses are kernel-verified via `decide`/`rfl` (zero `native_decide`, zero `sorry`). -/

/-- Helper: decide-friendly integral domain check for concrete prime Q. -/
theorem zmod_dom_of_check {Q : Nat} (hQ : Q > 0)
    (hchk : ∀ a b : Fin Q, (a.val * b.val) % Q = 0 → a.val = 0 ∨ b.val = 0) :
    ∀ a b : ZMod Q hQ, rmul a b = rzero → a = rzero ∨ b = rzero := by
  intro a b hab
  have hval : (a.val * b.val) % Q = 0 := congrArg ZMod.val hab
  rcases hchk ⟨a.val, a.isLt⟩ ⟨b.val, b.isLt⟩ hval with ha | hb
  · left; apply ZMod.ext; exact ha
  · right; apply ZMod.ext; exact hb

/-- Helper: decide-friendly primitive order check for concrete h in ZMod Q. -/
theorem zmod_prim_of_check {p Q : Nat} (hQ : Q > 0) (h : ZMod Q hQ)
    (hchk : ∀ u : Fin p, 0 < u.val → (h.val ^ u.val) % Q ≠ 1 % Q) :
    ∀ u : Nat, 0 < u → u < p → rpow h u ≠ rone := by
  intro u hpos hlt heq
  have hval := congrArg ZMod.val heq
  rw [ZMod.val_rpow] at hval
  exact hchk ⟨u, hlt⟩ hpos hval

-- Concrete positive modulus proofs
theorem h3pos : 3 > 0 := by omega
theorem h5pos : 5 > 0 := by omega
theorem h7pos : 7 > 0 := by omega
theorem h11pos : 11 > 0 := by omega
theorem h23pos : 23 > 0 := by omega
theorem h29pos : 29 > 0 := by omega

-- Concrete integral domain proofs (kernel-checked by `decide`)
theorem f7_dom : ∀ a b : ZMod 7 h7pos, rmul a b = rzero → a = rzero ∨ b = rzero :=
  zmod_dom_of_check h7pos (by decide)

theorem f11_dom : ∀ a b : ZMod 11 h11pos, rmul a b = rzero → a = rzero ∨ b = rzero :=
  zmod_dom_of_check h11pos (by decide)

theorem f23_dom : ∀ a b : ZMod 23 h23pos, rmul a b = rzero → a = rzero ∨ b = rzero :=
  zmod_dom_of_check h23pos (by decide)

theorem f29_dom : ∀ a b : ZMod 29 h29pos, rmul a b = rzero → a = rzero ∨ b = rzero :=
  zmod_dom_of_check h29pos (by decide)

-- Concrete generators and inverses
def g3_F7 : ZMod 7 h7pos := ⟨3, by omega⟩
def g3Inv_F7 : ZMod 7 h7pos := ⟨5, by omega⟩
def h7_F29 : ZMod 29 h29pos := ⟨7, by omega⟩
def h7Inv_F29 : ZMod 29 h29pos := ⟨25, by omega⟩
def p7Inv_F29 : ZMod 29 h29pos := ⟨25, by omega⟩

def h4_F7 : ZMod 7 h7pos := ⟨4, by omega⟩
def h4Inv_F7 : ZMod 7 h7pos := ⟨2, by omega⟩
def p3Inv_F7 : ZMod 7 h7pos := ⟨5, by omega⟩

def h4_F11 : ZMod 11 h11pos := ⟨4, by omega⟩
def h4Inv_F11 : ZMod 11 h11pos := ⟨3, by omega⟩
def p5Inv_F11 : ZMod 11 h11pos := ⟨9, by omega⟩

def h4_F23 : ZMod 23 h23pos := ⟨4, by omega⟩
def h4Inv_F23 : ZMod 23 h23pos := ⟨6, by omega⟩
def p11Inv_F23 : ZMod 23 h23pos := ⟨21, by omega⟩

-- 1. Concrete instantiation: 2-Layer Nested FM over Z_6 -> F_7 -> F_29 (g = 3, h = 7)
theorem concrete_fm2_Z6_F7_F29
    (c1 : ZMod 7 h7pos) (c2 : ZMod 29 h29pos) (x : Nat)
    (st : FM2State (ZMod 29 h29pos)) (hr1 : st.r1 < 6) (hr2 : st.r2 < 7) (o0 : ZMod 29 h29pos) :
    fm2Passive h7pos 6 g3_F7 g3Inv_F7 h7_F29 h7Inv_F29 c1 c2 x st o0 =
      (st, radd o0 (rmul c2 (rpow h7Inv_F29 (rmul c1 (rpow g3Inv_F7 x)).val)), 8) :=
  fm2_passive_clean h7pos
    (by decide) (by decide) (by decide) (by decide) c1 c2 x st hr1 hr2 o0

-- 2. Concrete instantiation: b = 1 AND_{1,1} over Z_2 -> F_3 -> F_7 (h = 4, pInv = 5)
theorem concrete_and11_Z2_F3_F7
    (y z : Fin 1 → Bool) (r1 : Fin 1 → Bool) (r2 : Fin 1 → ZMod 3 h3pos)
    (r3 : Fin 2 → ZMod 7 h7pos) (o0 : ZMod 7 h7pos) :
    let ones : Fin 1 → ZMod 3 h3pos := fun _ => rone
    fm2TC0Passive h3pos h4_F7 h4Inv_F7 ones ones p3Inv_F7
      (indicatorWeights (p := 3) h4_F7 p3Inv_F7 ((3 - (2 * 1) % 3) % 3)) y z r1 r2 r3 o0 =
      (r1, r2, r3,
       radd o0 (if (∀ i : Fin 1, y i = true) ∧ (∀ i : Fin 1, z i = true) then rone else rzero),
       8, 8) :=
  fm2_and_bb_collapse (b := 1) (p := 3) (by omega) (by omega) f7_dom
    (by decide) (by decide) (zmod_prim_of_check h7pos h4_F7 (by decide)) (by decide)
    y z r1 r2 r3 o0

-- 3. Concrete instantiation: b = 2 AND_{2,2} over Z_2 -> F_5 -> F_11 (h = 4, pInv = 9)
theorem concrete_and22_Z2_F5_F11
    (y z : Fin 2 → Bool) (r1 : Fin 2 → Bool) (r2 : Fin 2 → ZMod 5 h5pos)
    (r3 : Fin 4 → ZMod 11 h11pos) (o0 : ZMod 11 h11pos) :
    let ones : Fin 2 → ZMod 5 h5pos := fun _ => rone
    fm2TC0Passive h5pos h4_F11 h4Inv_F11 ones ones p5Inv_F11
      (indicatorWeights (p := 5) h4_F11 p5Inv_F11 ((5 - (2 * 2) % 5) % 5)) y z r1 r2 r3 o0 =
      (r1, r2, r3,
       radd o0 (if (∀ i : Fin 2, y i = true) ∧ (∀ i : Fin 2, z i = true) then rone else rzero),
       8, 8) :=
  fm2_and_bb_collapse (b := 2) (p := 5) (by omega) (by omega) f11_dom
    (by decide) (by decide) (zmod_prim_of_check h11pos h4_F11 (by decide)) (by decide)
    y z r1 r2 r3 o0

-- 4. Concrete instantiation: b = 3 AND_{3,3} over Z_2 -> F_7 -> F_29 (h = 7, pInv = 25)
theorem concrete_and33_Z2_F7_F29
    (y z : Fin 3 → Bool) (r1 : Fin 3 → Bool) (r2 : Fin 3 → ZMod 7 h7pos)
    (r3 : Fin 6 → ZMod 29 h29pos) (o0 : ZMod 29 h29pos) :
    let ones : Fin 3 → ZMod 7 h7pos := fun _ => rone
    fm2TC0Passive h7pos h7_F29 h7Inv_F29 ones ones p7Inv_F29
      (indicatorWeights (p := 7) h7_F29 p7Inv_F29 ((7 - (2 * 3) % 7) % 7)) y z r1 r2 r3 o0 =
      (r1, r2, r3,
       radd o0 (if (∀ i : Fin 3, y i = true) ∧ (∀ i : Fin 3, z i = true) then rone else rzero),
       8, 8) :=
  fm2_and_bb_collapse (b := 3) (p := 7) (by omega) (by omega) f29_dom
    (by decide) (by decide) (zmod_prim_of_check h29pos h7_F29 (by decide)) (by decide)
    y z r1 r2 r3 o0

-- 5. Concrete instantiation: b = 4 AND_{4,4} over Z_2 -> F_11 -> F_23 (h = 4, pInv = 21)
theorem concrete_and44_Z2_F11_F23
    (y z : Fin 4 → Bool) (r1 : Fin 4 → Bool) (r2 : Fin 4 → ZMod 11 h11pos)
    (r3 : Fin 10 → ZMod 23 h23pos) (o0 : ZMod 23 h23pos) :
    let ones : Fin 4 → ZMod 11 h11pos := fun _ => rone
    fm2TC0Passive h11pos h4_F23 h4Inv_F23 ones ones p11Inv_F23
      (indicatorWeights (p := 11) h4_F23 p11Inv_F23 ((11 - (2 * 4) % 11) % 11)) y z r1 r2 r3 o0 =
      (r1, r2, r3,
       radd o0 (if (∀ i : Fin 4, y i = true) ∧ (∀ i : Fin 4, z i = true) then rone else rzero),
       8, 8) :=
  fm2_and_bb_collapse (b := 4) (p := 11) (by omega) (by omega) f23_dom
    (by decide) (by decide) (zmod_prim_of_check h23pos h4_F23 (by decide)) (by decide)
    y z r1 r2 r3 o0

end NestedFM
