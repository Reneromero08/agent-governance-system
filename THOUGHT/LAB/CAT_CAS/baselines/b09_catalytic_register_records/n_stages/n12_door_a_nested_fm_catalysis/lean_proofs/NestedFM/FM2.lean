import NestedFM.FM1

namespace NestedFM

/-- State of a 2-layer Nested FM Tower over Z_{m0} x Z_{p1} x R2. -/
structure FM2State (R2 : Type) where
  r1 : Nat
  r2 : Nat
  r3 : R2
deriving DecidableEq

/-- 2-Layer Nested FM Commutator along m0 | (p1 - 1) and p1 | ord(h) in R2.
    Inner Layer 1 runs in ZMod p1 (with generator g, inverse gInv of order dividing m0).
    Outer Layer 2 runs in CRing R2 (with generator h, inverse hInv of order dividing p1).
    Calls inner Layer 1 with +c1 (2 accesses) and -c1 (2 accesses) = 4 accesses total! -/
def fm2Step {p1 : Nat} (hp1 : p1 > 0) {R2 : Type} [CRing R2]
    (m0 : Nat) (g gInv : ZMod p1 hp1) (h hInv : R2)
    (c1 : ZMod p1 hp1) (c2 : R2) (x : Nat) (st : FM2State R2) :
    FM2State R2 × Nat :=
  let r3_1 := rmul st.r3 (rpow hInv st.r2)
  let (in1, a1) := fm1Step m0 g gInv c1 x ⟨st.r1, ZMod.ofNat hp1 st.r2⟩
  let r2_mid := in1.r2.val
  let r3_3 := rmul r3_1 (rpow h r2_mid)
  let r3_4 := radd r3_3 c2
  let r3_5 := rmul r3_4 (rpow hInv r2_mid)
  let (in2, a2) := fm1Step m0 g gInv (rneg c1) x in1
  let r2_end := in2.r2.val
  let r3_7 := rmul r3_5 (rpow h r2_end)
  (⟨in2.r1, r2_end, r3_7⟩, a1 + a2)

/-- Theorem 4 (2-Layer Nested FM Tower Exact Cleanliness):
    For ALL dirty (r1, r2, r3) with r1 < m0 and r2 < p1, ALL x, ALL c1, c2:
    fm2Step restores BOTH r1 and r2 identically and updates r3 cleanly to
      r3 + c2 * hInv ^ ((c1 * gInv^x).val)
    in ONLY 4 additive accesses to x! -/
theorem fm2_exact_clean {p1 : Nat} (hp1 : p1 > 0) {R2 : Type} [CRing R2]
    {m0 : Nat} {g gInv : ZMod p1 hp1} {h hInv : R2}
    (hg_inv : rmul g gInv = rone) (hg_ord : rpow g m0 = rone)
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p1 = rone)
    (c1 : ZMod p1 hp1) (c2 : R2) (x : Nat)
    (st : FM2State R2) (hr1 : st.r1 < m0) (hr2 : st.r2 < p1) :
    fm2Step hp1 m0 g gInv h hInv c1 c2 x st =
      (⟨st.r1, st.r2, radd st.r3 (rmul c2 (rpow hInv (rmul c1 (rpow gInv x)).val))⟩, 4) := by
  unfold fm2Step
  have hr2_of : (ZMod.ofNat hp1 st.r2).val = st.r2 := Nat.mod_eq_of_lt hr2
  have h_in1 := fm1_exact_clean hg_inv hg_ord c1 x ⟨st.r1, ZMod.ofNat hp1 st.r2⟩ hr1
  rw [h_in1]
  dsimp only
  have h_in2 := fm1_exact_clean hg_inv hg_ord (rneg c1) x
    ⟨st.r1, radd (ZMod.ofNat hp1 st.r2) (rmul c1 (rpow gInv x))⟩ hr1
  rw [h_in2]
  dsimp only
  have h_r2_rest :
      (radd (radd (ZMod.ofNat hp1 st.r2) (rmul c1 (rpow gInv x)))
            (rmul (rneg c1) (rpow gInv x))).val = st.r2 := by
    rw [neg_mul, radd_assoc, add_right_neg, add_zero, hr2_of]
  let delta1 : Nat := (rmul c1 (rpow gInv x)).val
  have h_r2_mid :
      (radd (ZMod.ofNat hp1 st.r2) (rmul c1 (rpow gInv x))).val = (st.r2 + delta1) % p1 := by
    change ((ZMod.ofNat hp1 st.r2).val + delta1) % p1 = (st.r2 + delta1) % p1
    rw [hr2_of]
  have hh_ordInv : rpow hInv p1 = rone := rpow_inv_order hh_inv hh_ord
  have hstep3 :
      rmul (rmul st.r3 (rpow hInv st.r2)) (rpow h ((st.r2 + delta1) % p1)) =
        rmul st.r3 (rpow h delta1) := by
    rw [rpow_mod hh_ord, rpow_add, rmul_assoc,
        ← rmul_assoc (rpow hInv st.r2) (rpow h st.r2) (rpow h delta1),
        rpow_inv_mul' hh_inv, rone_mul]
  have hstep7 :
      rmul (rmul (radd (rmul st.r3 (rpow h delta1)) c2) (rpow hInv ((st.r2 + delta1) % p1)))
           (rpow h st.r2) =
        radd st.r3 (rmul c2 (rpow hInv delta1)) := by
    rw [rpow_mod hh_ordInv, rpow_add, rmul_assoc,
        rmul_assoc (rpow hInv st.r2) (rpow hInv delta1) (rpow h st.r2),
        rmul_comm (rpow hInv delta1) (rpow h st.r2),
        ← rmul_assoc (rpow hInv st.r2) (rpow h st.r2) (rpow hInv delta1),
        rpow_inv_mul' hh_inv, rone_mul]
    rw [right_distrib, rmul_assoc, rpow_inv_mul hh_inv, mul_one]
  simp only [h_r2_mid, h_r2_rest, hstep3, hstep7]
  rfl

/-- Passive 2-Layer Nested FM program: O -= R3; FM2(+c2); O += R3; FM2(-c2) (8 accesses total). -/
def fm2Passive {p1 : Nat} (hp1 : p1 > 0) {R2 : Type} [CRing R2]
    (m0 : Nat) (g gInv : ZMod p1 hp1) (h hInv : R2)
    (c1 : ZMod p1 hp1) (c2 : R2) (x : Nat) (st : FM2State R2) (o0 : R2) :
    FM2State R2 × R2 × Nat :=
  let o1 := rsub o0 st.r3
  let (st1, a1) := fm2Step hp1 m0 g gInv h hInv c1 c2 x st
  let o2 := radd o1 st1.r3
  let (st2, a2) := fm2Step hp1 m0 g gInv h hInv c1 (rneg c2) x st1
  (st2, o2, a1 + a2)

/-- Theorem 5 (2-Layer Nested FM Passive Cleanliness):
    Restores ALL THREE registers (r1, r2, r3) identically and computes
    O_final = O_init + c2 * hInv ^ ((c1 * gInv^x).val) in 8 accesses. -/
theorem fm2_passive_clean {p1 : Nat} (hp1 : p1 > 0) {R2 : Type} [CRing R2]
    {m0 : Nat} {g gInv : ZMod p1 hp1} {h hInv : R2}
    (hg_inv : rmul g gInv = rone) (hg_ord : rpow g m0 = rone)
    (hh_inv : rmul h hInv = rone) (hh_ord : rpow h p1 = rone)
    (c1 : ZMod p1 hp1) (c2 : R2) (x : Nat)
    (st : FM2State R2) (hr1 : st.r1 < m0) (hr2 : st.r2 < p1) (o0 : R2) :
    fm2Passive hp1 m0 g gInv h hInv c1 c2 x st o0 =
      (st, radd o0 (rmul c2 (rpow hInv (rmul c1 (rpow gInv x)).val)), 8) := by
  unfold fm2Passive
  rw [fm2_exact_clean hp1 hg_inv hg_ord hh_inv hh_ord c1 c2 x st hr1 hr2]
  dsimp only
  have hr1' : (⟨st.r1, st.r2, radd st.r3 (rmul c2 (rpow hInv (rmul c1 (rpow gInv x)).val))⟩ : FM2State R2).r1 < m0 := hr1
  have hr2' : (⟨st.r1, st.r2, radd st.r3 (rmul c2 (rpow hInv (rmul c1 (rpow gInv x)).val))⟩ : FM2State R2).r2 < p1 := hr2
  rw [fm2_exact_clean hp1 hg_inv hg_ord hh_inv hh_ord c1 (rneg c2) x _ hr1' hr2']
  dsimp only
  have hst :
      (⟨st.r1, st.r2,
        radd (radd st.r3 (rmul c2 (rpow hInv (rmul c1 (rpow gInv x)).val)))
             (rmul (rneg c2) (rpow hInv (rmul c1 (rpow gInv x)).val))⟩ : FM2State R2) = st := by
    cases st with
    | mk r1 r2 r3 =>
      simp only [FM2State.mk.injEq, true_and]
      rw [neg_mul, radd_assoc, add_right_neg, add_zero]
  have ho :
      radd (rsub o0 st.r3) (radd st.r3 (rmul c2 (rpow hInv (rmul c1 (rpow gInv x)).val))) =
        radd o0 (rmul c2 (rpow hInv (rmul c1 (rpow gInv x)).val)) := by
    rw [← radd_assoc, sub_add_cancel]
  simp only [hst, ho]

end NestedFM
