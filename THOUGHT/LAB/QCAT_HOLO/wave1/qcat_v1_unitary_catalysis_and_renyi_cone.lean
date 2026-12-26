/-
  QCAT_HOLO Wave 1 (qcat_v1) - Zero-Mathlib Lean 4.37.1 Formalization

  10 Kernel-Verified Theorems Bridging:
    Type 1 (QCSPACE):
      1. pauli_symplectic_commutator_single_qubit_exact
      2. quantum_r3_c0_pauli_symplectic_catalytic_ip2d_exact
      3. classical_r3_c0_d1_ip2_impossible
      4. superdense_r1_and_r2_catalytic_bell_phase_kickback_exact
      5. dirty_ancilla_c3z_exact_phase_and_entanglement_restore
      6. dirty_ancilla_arbitrary_ckz_exact_recursive
    Type 2 (Entanglement Catalysis & Renyi Entropy Cone):
      7. jonathan_plenio_flat_majorization_fails
      8. jonathan_plenio_catalyst_unlocks_majorization_exact
      9. jonathan_plenio_renyi_cone_power_sums_exact
    Type 3 (Holographic Bulk-Boundary Catalysis):
     10. five_qubit_perfect_code_stabilizers_and_all_10_boundary_syndrome_bijections

  Pure 7-bit ASCII, zero Mathlib, zero sorryAx, zero warnings.
-/

namespace QCatHoloV1

-- ============================================================================
-- Section 0: Pure Integer Sign, Hadamard, and Bit-Vector Primitives
-- ============================================================================

def signBool (b : Bool) : Int :=
  if b then -1 else 1

theorem signBool_false : signBool false = 1 := rfl
theorem signBool_true : signBool true = -1 := rfl

theorem signBool_xor (a b : Bool) :
    signBool (xor a b) = signBool a * signBool b := by
  cases a <;> cases b <;> rfl

theorem signBool_mul_self (a : Bool) :
    signBool a * signBool a = 1 := by
  cases a <;> rfl

-- Integer-scaled Hadamard H_2 = [[1, 1], [1, -1]] (satisfies H_2^2 = 2 * I)
def applyH2 {Rest : Type} (psi : Bool -> Rest -> Int) : Bool -> Rest -> Int :=
  fun b r => psi false r + signBool b * psi true r

theorem applyH2_phase_kickback_readout {Rest : Type}
    (target : Bool) (bg : Rest -> Int) :
    let psi0 : Bool -> Rest -> Int := fun b r => if b then 0 else bg r
    let psi1 := applyH2 psi0
    let psi2 : Bool -> Rest -> Int :=
      fun b r => if b then signBool target * psi1 b r else psi1 b r
    let psi3 := applyH2 psi2
    forall c r, psi3 c r = if c == target then 2 * bg r else 0 := by
  intro psi0 psi1 psi2 psi3 c r
  cases target <;> cases c <;>
    simp [psi3, psi2, psi1, psi0, applyH2, signBool] <;>
    omega

-- Inductive fixed-length bit vector for arbitrary d-qubit dirty registers
inductive BVec : Nat -> Type where
  | nil : BVec 0
  | cons : Bool -> BVec d -> BVec (d + 1)

def symplecticIP : {d : Nat} -> BVec d -> BVec d -> BVec d -> BVec d -> Bool
  | 0, .nil, .nil, .nil, .nil => false
  | _ + 1, .cons x1 xs1, .cons x2 xs2, .cons y1 ys1, .cons y2 ys2 =>
      xor (xor (x1 && y2) (x2 && y1)) (symplecticIP xs1 xs2 ys1 ys2)

def allTrue : {k : Nat} -> BVec k -> Bool
  | 0, .nil => true
  | _ + 1, .cons b bs => b && allTrue bs

-- ============================================================================
-- Section 1: Type 1 QCSPACE - Pauli Symplectic Commutator & Exact Separation
-- ============================================================================

-- Single-qubit Pauli X^a and Z^b acting on an arbitrary reference-entangled state
def applyX1 {Ref : Type} (a : Bool) (psi : Bool -> Ref -> Int) : Bool -> Ref -> Int :=
  fun t r => psi (xor t a) r

def applyZ1 {Ref : Type} (b : Bool) (psi : Bool -> Ref -> Int) : Bool -> Ref -> Int :=
  fun t r => signBool (b && t) * psi t r

-- P(a, b) = X^a Z^b and its exact adjoint P(a, b)^dagger = Z^b X^a
def applyPauli1 {Ref : Type} (a b : Bool) (psi : Bool -> Ref -> Int) : Bool -> Ref -> Int :=
  applyX1 a (applyZ1 b psi)

def applyPauli1Adj {Ref : Type} (a b : Bool) (psi : Bool -> Ref -> Int) : Bool -> Ref -> Int :=
  applyZ1 b (applyX1 a psi)

theorem applyPauli1_adj_cancel {Ref : Type} (a b : Bool) (psi : Bool -> Ref -> Int) :
    forall t r, applyPauli1Adj a b (applyPauli1 a b psi) t r = psi t r := by
  intro t r
  cases a <;> cases b <;> cases t <;>
    simp [applyPauli1Adj, applyPauli1, applyX1, applyZ1, signBool]

-- Theorem 1: Single-qubit Pauli symplectic commutator on arbitrary entangled Ref
theorem pauli_symplectic_commutator_single_qubit_exact {Ref : Type}
    (x1 x2 y1 y2 : Bool) (psi : Bool -> Ref -> Int) :
    forall t r,
      applyPauli1Adj y1 y2
        (applyPauli1Adj x1 x2
          (applyPauli1 y1 y2
            (applyPauli1 x1 x2 psi))) t r
      = signBool (xor (x1 && y2) (x2 && y1)) * psi t r := by
  intro t r
  cases x1 <;> cases x2 <;> cases y1 <;> cases y2 <;> cases t <;>
    simp [applyPauli1Adj, applyPauli1, applyX1, applyZ1, signBool] <;>
    omega

-- Multi-qubit Pauli P_vec(a, b) and P_vec(a, b)^dagger on arbitrary d dirty qubits
def applyPauliVec {Ref : Type} :
    {d : Nat} -> BVec d -> BVec d -> (BVec d -> Ref -> Int) -> (BVec d -> Ref -> Int)
  | 0, .nil, .nil, psi => psi
  | _ + 1, .cons a as, .cons b bs, psi =>
      fun t r =>
        match t with
        | .cons th tt =>
            signBool (b && xor th a) *
              applyPauliVec as bs (fun tt' r' => psi (.cons (xor th a) tt') r') tt r

def applyPauliVecAdj {Ref : Type} :
    {d : Nat} -> BVec d -> BVec d -> (BVec d -> Ref -> Int) -> (BVec d -> Ref -> Int)
  | 0, .nil, .nil, psi => psi
  | _ + 1, .cons a as, .cons b bs, psi =>
      fun t r =>
        match t with
        | .cons th tt =>
            signBool (b && th) *
              applyPauliVecAdj as bs (fun tt' r' => psi (.cons (xor th a) tt') r') tt r

theorem applyPauliVec_scale {Ref : Type} :
    {d : Nat} -> (a b : BVec d) -> (s : Int) -> (psi : BVec d -> Ref -> Int) ->
    forall t r,
      applyPauliVec a b (fun u r' => s * psi u r') t r = s * applyPauliVec a b psi t r
  | 0, .nil, .nil, _s, _psi, .nil, _r => rfl
  | _ + 1, .cons a as, .cons b bs, s, psi, .cons th tt, r => by
      simp only [applyPauliVec]
      rw [applyPauliVec_scale as bs s (fun tt' r' => psi (.cons (xor th a) tt') r') tt r]
      rw [Int.mul_left_comm]

theorem applyPauliVecAdj_scale {Ref : Type} :
    {d : Nat} -> (a b : BVec d) -> (s : Int) -> (psi : BVec d -> Ref -> Int) ->
    forall t r,
      applyPauliVecAdj a b (fun u r' => s * psi u r') t r = s * applyPauliVecAdj a b psi t r
  | 0, .nil, .nil, _s, _psi, .nil, _r => rfl
  | _ + 1, .cons a as, .cons b bs, s, psi, .cons th tt, r => by
      simp only [applyPauliVecAdj]
      rw [applyPauliVecAdj_scale as bs s (fun tt' r' => psi (.cons (xor th a) tt') r') tt r]
      rw [Int.mul_left_comm]

theorem applyPauliVec_scale_fn {Ref : Type} {d : Nat}
    (a b : BVec d) (s : Int) (psi : BVec d -> Ref -> Int) :
    applyPauliVec a b (fun u r' => s * psi u r') = fun u r' => s * applyPauliVec a b psi u r' := by
  funext u r'
  exact applyPauliVec_scale a b s psi u r'

theorem applyPauliVecAdj_scale_fn {Ref : Type} {d : Nat}
    (a b : BVec d) (s : Int) (psi : BVec d -> Ref -> Int) :
    applyPauliVecAdj a b (fun u r' => s * psi u r') = fun u r' => s * applyPauliVecAdj a b psi u r' := by
  funext u r'
  exact applyPauliVecAdj_scale a b s psi u r'

theorem applyPauliVec_adj_cancel {Ref : Type} :
    {d : Nat} -> (a b : BVec d) -> (psi : BVec d -> Ref -> Int) ->
    forall t r, applyPauliVecAdj a b (applyPauliVec a b psi) t r = psi t r
  | 0, .nil, .nil, _psi, .nil, _r => rfl
  | _ + 1, .cons a as, .cons b bs, psi, .cons th tt, r => by
      simp only [applyPauliVecAdj, applyPauliVec]
      have hxx : xor (xor th a) a = th := by cases th <;> cases a <;> rfl
      rw [hxx]
      rw [applyPauliVecAdj_scale as bs (signBool (b && th))
            (fun tt' r' => applyPauliVec as bs (fun tt'' r'' => psi (.cons th tt'') r'') tt' r') tt r]
      rw [applyPauliVec_adj_cancel as bs (fun tt'' r'' => psi (.cons th tt'') r'') tt r]
      rw [<- Int.mul_assoc, signBool_mul_self, Int.one_mul]

theorem pauliVec_commutator_exact {Ref : Type} :
    {d : Nat} -> (x1 x2 y1 y2 : BVec d) -> (psi : BVec d -> Ref -> Int) ->
    forall t r,
      applyPauliVecAdj y1 y2
        (applyPauliVecAdj x1 x2
          (applyPauliVec y1 y2
            (applyPauliVec x1 x2 psi))) t r
      = signBool (symplecticIP x1 x2 y1 y2) * psi t r
  | 0, .nil, .nil, .nil, .nil, _psi, .nil, _r => by
      simp [applyPauliVecAdj, applyPauliVec, symplecticIP, signBool]
  | _ + 1, .cons x1 xs1, .cons x2 xs2, .cons y1 ys1, .cons y2 ys2, psi, .cons th tt, r => by
      simp only [applyPauliVecAdj, applyPauliVec, symplecticIP]
      have h1 : xor (xor (xor th y1) x1) y1 = xor th x1 := by
        cases th <;> cases x1 <;> cases y1 <;> rfl
      have h2 : xor (xor th x1) x1 = th := by
        cases th <;> cases x1 <;> rfl
      rw [h1, h2]
      rw [applyPauliVec_scale_fn ys1 ys2 (signBool (x2 && th))]
      rw [applyPauliVecAdj_scale_fn xs1 xs2 (signBool (y2 && xor th x1))]
      rw [applyPauliVecAdj_scale_fn xs1 xs2 (signBool (x2 && th))]
      rw [applyPauliVecAdj_scale ys1 ys2 (signBool (x2 && xor th y1))]
      rw [applyPauliVecAdj_scale ys1 ys2 (signBool (y2 && xor th x1))]
      rw [applyPauliVecAdj_scale ys1 ys2 (signBool (x2 && th))]
      rw [pauliVec_commutator_exact xs1 xs2 ys1 ys2 (fun tt' r' => psi (.cons th tt') r') tt r]
      have hhead :
          signBool (y2 && th) *
            (signBool (x2 && xor th y1) *
              (signBool (y2 && xor th x1) * signBool (x2 && th)))
          = signBool (xor (x1 && y2) (x2 && y1)) := by
        cases x1 <;> cases x2 <;> cases y1 <;> cases y2 <;> cases th <;> rfl
      rw [signBool_xor]
      have hassoc :
          signBool (y2 && th) *
            (signBool (x2 && xor th y1) *
              (signBool (y2 && xor th x1) *
                (signBool (x2 && th) *
                  (signBool (symplecticIP xs1 xs2 ys1 ys2) * psi (.cons th tt) r))))
          = (signBool (y2 && th) *
              (signBool (x2 && xor th y1) *
                (signBool (y2 && xor th x1) * signBool (x2 && th)))) *
            (signBool (symplecticIP xs1 xs2 ys1 ys2) * psi (.cons th tt) r) := by
        simp only [Int.mul_assoc]
      rw [hassoc, hhead, Int.mul_assoc]

-- Full r=3, c_cross=0 Quantum Pauli Symplectic Catalytic Protocol
-- Bob holds 1 local clean qubit C; ONLY the d arbitrary dirty qubits cross 3 times:
--   Alice local: P_A
--   Crossing 1 (A->B): Bob applies controlled-P_B (on C=1)
--   Crossing 2 (B->A): Alice applies P_A^dagger
--   Crossing 3 (A->B): Bob applies controlled-P_B^dagger (on C=1), then H_2(C)
def quantumR3C0Protocol {d : Nat} {Ref : Type}
    (x1 x2 y1 y2 : BVec d) (psiDirty : BVec d -> Ref -> Int) :
    Bool -> Prod (BVec d) Ref -> Int :=
  let init : Bool -> Prod (BVec d) Ref -> Int :=
    fun c p => if c then 0 else psiDirty p.1 p.2
  let afterH1 := applyH2 init
  let afterPA : Bool -> Prod (BVec d) Ref -> Int :=
    fun c p => applyPauliVec x1 x2 (fun t r => afterH1 c (t, r)) p.1 p.2
  let afterCtrlPB : Bool -> Prod (BVec d) Ref -> Int :=
    fun c p =>
      if c then applyPauliVec y1 y2 (fun t r => afterPA true (t, r)) p.1 p.2
      else afterPA false p
  let afterPAdag : Bool -> Prod (BVec d) Ref -> Int :=
    fun c p => applyPauliVecAdj x1 x2 (fun t r => afterCtrlPB c (t, r)) p.1 p.2
  let afterCtrlPBdag : Bool -> Prod (BVec d) Ref -> Int :=
    fun c p =>
      if c then applyPauliVecAdj y1 y2 (fun t r => afterPAdag true (t, r)) p.1 p.2
      else afterPAdag false p
  applyH2 afterCtrlPBdag

-- Theorem 2: For ALL d >= 0, r=3, c_cross=0 Quantum Pauli Symplectic protocol
-- computes exact 2*d-bit IP_{2d} AND restores arbitrary dirty state + Ref exact
theorem quantum_r3_c0_pauli_symplectic_catalytic_ip2d_exact {d : Nat} {Ref : Type}
    (x1 x2 y1 y2 : BVec d) (psiDirty : BVec d -> Ref -> Int) :
    forall c t r,
      quantumR3C0Protocol x1 x2 y1 y2 psiDirty c (t, r) =
        if c == symplecticIP x1 x2 y1 y2 then 2 * psiDirty t r else 0 := by
  intro c t r
  unfold quantumR3C0Protocol
  simp only [applyH2, Bool.false_eq_true, ite_false, ite_true, signBool_false, signBool_true]
  have h1 : (fun t r => psiDirty t r + 1 * 0) = psiDirty := by
    funext u r'; omega
  have h2 : (fun t r => psiDirty t r + -1 * 0) = psiDirty := by
    funext u r'; omega
  rw [h1, h2]
  have hFalse :
      applyPauliVecAdj x1 x2 (fun t r => applyPauliVec x1 x2 psiDirty t r) t r
      = psiDirty t r :=
    applyPauliVec_adj_cancel x1 x2 psiDirty t r
  have hTrue :
      applyPauliVecAdj y1 y2
        (fun t r => applyPauliVecAdj x1 x2
          (fun t r => applyPauliVec y1 y2
            (fun t r => applyPauliVec x1 x2 psiDirty t r) t r) t r) t r
      = signBool (symplecticIP x1 x2 y1 y2) * psiDirty t r :=
    pauliVec_commutator_exact x1 x2 y1 y2 psiDirty t r
  rw [hFalse, hTrue]
  cases h_ip : symplecticIP x1 x2 y1 y2 <;> cases c <;>
    simp [signBool] <;>
    omega

-- ============================================================================
-- Section 2: Classical r=3, c_cross=0, d=1 Impossibility for IP_2
-- ============================================================================

private def ip2 (x1 x2 y1 y2 : Bool) : Bool :=
  xor (x1 && y1) (x2 && y2)

private def boolPairIdx (p : Prod Bool Bool) : Nat :=
  (if p.1 then 2 else 0) + (if p.2 then 1 else 0)

private theorem boolPairIdx_lt (p : Prod Bool Bool) : boolPairIdx p < 4 := by
  cases p with | mk p1 p2 => cases p1 <;> cases p2 <;> decide

private theorem boolPairIdx_ne (p q : Prod Bool Bool) (h : Not (p = q)) :
    Not (boolPairIdx p = boolPairIdx q) := by
  intro heq
  apply h
  cases p with | mk p1 p2 =>
  cases q with | mk q1 q2 =>
  cases p1 <;> cases p2 <;> cases q1 <;> cases q2 <;>
    simp [boolPairIdx] at heq <;> rfl

private theorem no_three_m1_ip_at_y
    (f1 : Bool -> Bool -> Bool -> Bool)
    (f2 : Bool -> Bool -> Bool -> Bool)
    (f3 : Bool -> Bool -> Bool -> Bool -> Bool)
    (out : Bool -> Bool -> Bool -> Bool -> Bool)
    (rest : Bool -> Bool -> Bool -> Bool -> Bool)
    (h_out : forall x1 x2 y1 y2 d0,
      out y1 y2 (f1 x1 x2 d0) (f3 x1 x2 d0 (f2 y1 y2 (f1 x1 x2 d0))) = ip2 x1 x2 y1 y2)
    (h_rest : forall x1 x2 y1 y2 d0,
      rest y1 y2 (f1 x1 x2 d0) (f3 x1 x2 d0 (f2 y1 y2 (f1 x1 x2 d0))) = d0)
    (y1 y2 : Bool)
    (a1 a2 b1 b2 c1 c2 u1 u2 v1 v2 : Bool)
    (hab : Not ((f1 a1 a2 false, ip2 a1 a2 y1 y2) = (f1 b1 b2 false, ip2 b1 b2 y1 y2)))
    (hac : Not ((f1 a1 a2 false, ip2 a1 a2 y1 y2) = (f1 c1 c2 false, ip2 c1 c2 y1 y2)))
    (hbc : Not ((f1 b1 b2 false, ip2 b1 b2 y1 y2) = (f1 c1 c2 false, ip2 c1 c2 y1 y2)))
    (huv : Not (ip2 u1 u2 y1 y2 = ip2 v1 v2 y1 y2)) :
    False := by
  let ma1 := f1 a1 a2 false
  let ma3 := f3 a1 a2 false (f2 y1 y2 ma1)
  let mb1 := f1 b1 b2 false
  let mb3 := f3 b1 b2 false (f2 y1 y2 mb1)
  let mc1 := f1 c1 c2 false
  let mc3 := f3 c1 c2 false (f2 y1 y2 mc1)
  let mu1 := f1 u1 u2 true
  let mu3 := f3 u1 u2 true (f2 y1 y2 mu1)
  let mv1 := f1 v1 v2 true
  let mv3 := f3 v1 v2 true (f2 y1 y2 mv1)
  have hoa : out y1 y2 ma1 ma3 = ip2 a1 a2 y1 y2 := h_out a1 a2 y1 y2 false
  have hob : out y1 y2 mb1 mb3 = ip2 b1 b2 y1 y2 := h_out b1 b2 y1 y2 false
  have hoc : out y1 y2 mc1 mc3 = ip2 c1 c2 y1 y2 := h_out c1 c2 y1 y2 false
  have hou : out y1 y2 mu1 mu3 = ip2 u1 u2 y1 y2 := h_out u1 u2 y1 y2 true
  have hov : out y1 y2 mv1 mv3 = ip2 v1 v2 y1 y2 := h_out v1 v2 y1 y2 true
  have hra : rest y1 y2 ma1 ma3 = false := h_rest a1 a2 y1 y2 false
  have hrb : rest y1 y2 mb1 mb3 = false := h_rest b1 b2 y1 y2 false
  have hrc : rest y1 y2 mc1 mc3 = false := h_rest c1 c2 y1 y2 false
  have hru : rest y1 y2 mu1 mu3 = true := h_rest u1 u2 y1 y2 true
  have hrv : rest y1 y2 mv1 mv3 = true := h_rest v1 v2 y1 y2 true
  have hne_ab : Not ((ma1, ma3) = (mb1, mb3)) := by
    intro heq
    have h1 : ma1 = mb1 := congrArg Prod.fst heq
    have h3 : ma3 = mb3 := congrArg Prod.snd heq
    have hip : ip2 a1 a2 y1 y2 = ip2 b1 b2 y1 y2 := by
      rw [<- hoa, <- hob, h1, h3]
    apply hab
    change (ma1, ip2 a1 a2 y1 y2) = (mb1, ip2 b1 b2 y1 y2)
    rw [h1, hip]
  have hne_ac : Not ((ma1, ma3) = (mc1, mc3)) := by
    intro heq
    have h1 : ma1 = mc1 := congrArg Prod.fst heq
    have h3 : ma3 = mc3 := congrArg Prod.snd heq
    have hip : ip2 a1 a2 y1 y2 = ip2 c1 c2 y1 y2 := by
      rw [<- hoa, <- hoc, h1, h3]
    apply hac
    change (ma1, ip2 a1 a2 y1 y2) = (mc1, ip2 c1 c2 y1 y2)
    rw [h1, hip]
  have hne_bc : Not ((mb1, mb3) = (mc1, mc3)) := by
    intro heq
    have h1 : mb1 = mc1 := congrArg Prod.fst heq
    have h3 : mb3 = mc3 := congrArg Prod.snd heq
    have hip : ip2 b1 b2 y1 y2 = ip2 c1 c2 y1 y2 := by
      rw [<- hob, <- hoc, h1, h3]
    apply hbc
    change (mb1, ip2 b1 b2 y1 y2) = (mc1, ip2 c1 c2 y1 y2)
    rw [h1, hip]
  have hne_uv : Not ((mu1, mu3) = (mv1, mv3)) := by
    intro heq
    have h1 : mu1 = mv1 := congrArg Prod.fst heq
    have h3 : mu3 = mv3 := congrArg Prod.snd heq
    have hip : ip2 u1 u2 y1 y2 = ip2 v1 v2 y1 y2 := by
      rw [<- hou, <- hov, h1, h3]
    exact huv hip
  have hdisj : forall p1 p3 q1 q3,
      rest y1 y2 p1 p3 = false -> rest y1 y2 q1 q3 = true -> Not ((p1, p3) = (q1, q3)) := by
    intro p1 p3 q1 q3 hp hq heq
    have h1 : p1 = q1 := congrArg Prod.fst heq
    have h3 : p3 = q3 := congrArg Prod.snd heq
    rw [h1, h3] at hp
    rw [hp] at hq
    cases hq
  have hne_au := hdisj ma1 ma3 mu1 mu3 hra hru
  have hne_av := hdisj ma1 ma3 mv1 mv3 hra hrv
  have hne_bu := hdisj mb1 mb3 mu1 mu3 hrb hru
  have hne_bv := hdisj mb1 mb3 mv1 mv3 hrb hrv
  have hne_cu := hdisj mc1 mc3 mu1 mu3 hrc hru
  have hne_cv := hdisj mc1 mc3 mv1 mv3 hrc hrv
  have ia := boolPairIdx_lt (ma1, ma3)
  have ib := boolPairIdx_lt (mb1, mb3)
  have ic := boolPairIdx_lt (mc1, mc3)
  have iu := boolPairIdx_lt (mu1, mu3)
  have iv := boolPairIdx_lt (mv1, mv3)
  have dab := boolPairIdx_ne _ _ hne_ab
  have dac := boolPairIdx_ne _ _ hne_ac
  have dbc := boolPairIdx_ne _ _ hne_bc
  have dau := boolPairIdx_ne _ _ hne_au
  have dav := boolPairIdx_ne _ _ hne_av
  have dbu := boolPairIdx_ne _ _ hne_bu
  have dbv := boolPairIdx_ne _ _ hne_bv
  have dcu := boolPairIdx_ne _ _ hne_cu
  have dcv := boolPairIdx_ne _ _ hne_cv
  have duv := boolPairIdx_ne _ _ hne_uv
  omega

-- Theorem 3: Universal impossibility for classical r=3, c_cross=0, d=1 computing IP_2
theorem classical_r3_c0_d1_ip2_impossible
    (f1 : Bool -> Bool -> Bool -> Bool)
    (f2 : Bool -> Bool -> Bool -> Bool)
    (f3 : Bool -> Bool -> Bool -> Bool -> Bool)
    (out : Bool -> Bool -> Bool -> Bool -> Bool)
    (rest : Bool -> Bool -> Bool -> Bool -> Bool)
    (h_out : forall x1 x2 y1 y2 d0,
      let m1 := f1 x1 x2 d0
      let m2 := f2 y1 y2 m1
      let m3 := f3 x1 x2 d0 m2
      out y1 y2 m1 m3 = xor (x1 && y1) (x2 && y2))
    (h_rest : forall x1 x2 y1 y2 d0,
      let m1 := f1 x1 x2 d0
      let m2 := f2 y1 y2 m1
      let m3 := f3 x1 x2 d0 m2
      rest y1 y2 m1 m3 = d0) :
    False := by
  have h_out' : forall x1 x2 y1 y2 d0,
      out y1 y2 (f1 x1 x2 d0) (f3 x1 x2 d0 (f2 y1 y2 (f1 x1 x2 d0))) = ip2 x1 x2 y1 y2 := h_out
  have h_rest' : forall x1 x2 y1 y2 d0,
      rest y1 y2 (f1 x1 x2 d0) (f3 x1 x2 d0 (f2 y1 y2 (f1 x1 x2 d0))) = d0 := h_rest
  -- First prove f1(x1, x2, false) must be constant over all 4 inputs (x1, x2)
  have hconst : f1 false false false = f1 false true false /\
      f1 false false false = f1 true false false /\
      f1 false false false = f1 true true false := by
    cases h00 : f1 false false false <;>
      cases h01 : f1 false true false <;>
      cases h10 : f1 true false false <;>
      cases h11 : f1 true true false
    -- 0000: constant
    . exact And.intro rfl (And.intro rfl rfl)
    -- 0001: y=(1,0) gives (0,0), (0,1), (1,1) at (00),(10),(11)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false true false true true false false true false
        (by simp [h00, h10, ip2]) (by simp [h00, h11, ip2]) (by simp [h10, h11, ip2])
        (by simp [ip2]))
    -- 0010: y=(1,0) gives (0,0), (1,1), (0,1) at (00),(10),(11)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false true false true true false false true false
        (by simp [h00, h10, ip2]) (by simp [h00, h11, ip2]) (by simp [h10, h11, ip2])
        (by simp [ip2]))
    -- 0011 (= x1): y=(0,1) gives (0,0), (0,1), (1,0) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        false true false false false true true false false false false true
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 0100: y=(1,0) gives (0,0), (1,0), (0,1) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false false true true false false false true false
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 0101 (= x2): y=(1,0) gives (0,0), (1,0), (0,1) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false false true true false false false true false
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 0110 (= xor x1 x2): y=(1,0) gives (0,0), (1,0), (1,1) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false false true true false false false true false
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 0111: y=(1,0) gives (0,0), (1,0), (1,1) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false false true true false false false true false
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 1000: y=(1,0) gives (1,0), (0,0), (0,1) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false false true true false false false true false
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 1001 (= !(xor x1 x2)): y=(1,0) gives (1,0), (0,0), (0,1) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false false true true false false false true false
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 1010 (= !x2): y=(1,0) gives (1,0), (0,0), (1,1) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false false true true false false false true false
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 1011: y=(1,0) gives (1,0), (0,0), (1,1) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false false true true false false false true false
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 1100 (= !x1): y=(0,1) gives (1,0), (1,1), (0,0) at (00),(01),(10)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        false true false false false true true false false false false true
        (by simp [h00, h01, ip2]) (by simp [h00, h10, ip2]) (by simp [h01, h10, ip2])
        (by simp [ip2]))
    -- 1101: y=(1,0) gives (1,0), (0,1), (1,1) at (00),(10),(11)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false true false true true false false true false
        (by simp [h00, h10, ip2]) (by simp [h00, h11, ip2]) (by simp [h10, h11, ip2])
        (by simp [ip2]))
    -- 1110: y=(1,0) gives (1,0), (1,1), (0,1) at (00),(10),(11)
    . exact False.elim (no_three_m1_ip_at_y f1 f2 f3 out rest h_out' h_rest'
        true false false false true false true true false false true false
        (by simp [h00, h10, ip2]) (by simp [h00, h11, ip2]) (by simp [h10, h11, ip2])
        (by simp [ip2]))
    -- 1111: constant
    . exact And.intro rfl (And.intro rfl rfl)
  -- Now f1(x1, x2, false) = c0 for all x1, x2
  let c0 := f1 false false false
  have hf01 : f1 false true false = c0 := hconst.1.symm
  have hf10 : f1 true false false = c0 := hconst.2.1.symm
  have hf11 : f1 true true false = c0 := hconst.2.2.symm
  -- Helper: if two distinct nonzero y-pairs produce the same m2 = b, contradiction
  have hcollide : forall ya1 ya2 yb1 yb2 b,
      (forall p1 p2 q1 q2, f3 p1 p2 false b = f3 q1 q2 false b ->
        ip2 p1 p2 ya1 ya2 = ip2 q1 q2 ya1 ya2 /\
        ip2 p1 p2 yb1 yb2 = ip2 q1 q2 yb1 yb2) ->
      Not ((ip2 false false ya1 ya2, ip2 false false yb1 yb2) =
           (ip2 false true ya1 ya2, ip2 false true yb1 yb2)) ->
      Not ((ip2 false false ya1 ya2, ip2 false false yb1 yb2) =
           (ip2 true false ya1 ya2, ip2 true false yb1 yb2)) ->
      Not ((ip2 false true ya1 ya2, ip2 false true yb1 yb2) =
           (ip2 true false ya1 ya2, ip2 true false yb1 yb2)) ->
      False := by
    intro ya1 ya2 yb1 yb2 b hdet h01 h02 h12
    cases hm00 : f3 false false false b <;>
      cases hm01 : f3 false true false b <;>
      cases hm10 : f3 true false false b
    . have heq := hdet false false false true (by rw [hm00, hm01])
      apply h01; rw [heq.1, heq.2]
    . have heq := hdet false false false true (by rw [hm00, hm01])
      apply h01; rw [heq.1, heq.2]
    . have heq := hdet false false true false (by rw [hm00, hm10])
      apply h02; rw [heq.1, heq.2]
    . have heq := hdet false true true false (by rw [hm01, hm10])
      apply h12; rw [heq.1, heq.2]
    . have heq := hdet false true true false (by rw [hm01, hm10])
      apply h12; rw [heq.1, heq.2]
    . have heq := hdet false false true false (by rw [hm00, hm10])
      apply h02; rw [heq.1, heq.2]
    . have heq := hdet false false false true (by rw [hm00, hm01])
      apply h01; rw [heq.1, heq.2]
    . have heq := hdet false false false true (by rw [hm00, hm01])
      apply h01; rw [heq.1, heq.2]
  have hdet_of_eq : forall ya1 ya2 yb1 yb2 b,
      f2 ya1 ya2 c0 = b -> f2 yb1 yb2 c0 = b ->
      forall p1 p2 q1 q2, f3 p1 p2 false b = f3 q1 q2 false b ->
        ip2 p1 p2 ya1 ya2 = ip2 q1 q2 ya1 ya2 /\
        ip2 p1 p2 yb1 yb2 = ip2 q1 q2 yb1 yb2 := by
    intro ya1 ya2 yb1 yb2 b hya hyb p1 p2 q1 q2 hf3
    have hfp : f1 p1 p2 false = c0 := by
      cases p1 <;> cases p2
      . rfl
      . exact hf01
      . exact hf10
      . exact hf11
    have hfq : f1 q1 q2 false = c0 := by
      cases q1 <;> cases q2
      . rfl
      . exact hf01
      . exact hf10
      . exact hf11
    have ha_p := h_out' p1 p2 ya1 ya2 false
    have ha_q := h_out' q1 q2 ya1 ya2 false
    have hb_p := h_out' p1 p2 yb1 yb2 false
    have hb_q := h_out' q1 q2 yb1 yb2 false
    rw [hfp, hya] at ha_p
    rw [hfq, hya] at ha_q
    rw [hfp, hyb] at hb_p
    rw [hfq, hyb] at hb_q
    rw [hf3] at ha_p hb_p
    exact And.intro (ha_p.symm.trans ha_q) (hb_p.symm.trans hb_q)
  -- Pigeonhole on f2(0,1,c0), f2(1,0,c0), f2(1,1,c0) in Bool
  cases hm01 : f2 false true c0 <;>
    cases hm10 : f2 true false c0 <;>
    cases hm11 : f2 true true c0
  . exact hcollide false true true false false (hdet_of_eq false true true false false hm01 hm10)
      (by simp [ip2]) (by simp [ip2]) (by simp [ip2])
  . exact hcollide false true true false false (hdet_of_eq false true true false false hm01 hm10)
      (by simp [ip2]) (by simp [ip2]) (by simp [ip2])
  . exact hcollide false true true true false (hdet_of_eq false true true true false hm01 hm11)
      (by simp [ip2]) (by simp [ip2]) (by simp [ip2])
  . exact hcollide true false true true true (hdet_of_eq true false true true true hm10 hm11)
      (by simp [ip2]) (by simp [ip2]) (by simp [ip2])
  . exact hcollide true false true true false (hdet_of_eq true false true true false hm10 hm11)
      (by simp [ip2]) (by simp [ip2]) (by simp [ip2])
  . exact hcollide false true true true true (hdet_of_eq false true true true true hm01 hm11)
      (by simp [ip2]) (by simp [ip2]) (by simp [ip2])
  . exact hcollide false true true false true (hdet_of_eq false true true false true hm01 hm10)
      (by simp [ip2]) (by simp [ip2]) (by simp [ip2])
  . exact hcollide false true true false true (hdet_of_eq false true true false true hm01 hm10)
      (by simp [ip2]) (by simp [ip2]) (by simp [ip2])

-- ============================================================================
-- Section 3: Superdense r=1 (2x Classical) & r=2 Catalytic Bell Phase-Kickback
-- ============================================================================

-- Unnormalized Bell state |Phi+> = |00> + |11>
def bellPhiPlus (a b : Bool) : Int :=
  if a == b then 1 else 0

-- Bell decoder: H_2(A) o CNOT(A -> B)
def bellDecode (psi : Bool -> Bool -> Int) (a b : Bool) : Int :=
  psi false b + signBool a * psi true (not b)

-- Bell encoder: CNOT(A -> B) o H_2(A) (exact inverse up to scale 2)
def bellEncode (psi : Bool -> Bool -> Int) (a b : Bool) : Int :=
  psi false (xor a b) + signBool a * psi true (xor a b)

-- Alice encodes (x0, x1) via Z^{x0} X^{x1} on qubit A
def superdenseEncode (x0 x1 : Bool) (psi : Bool -> Bool -> Int) (a b : Bool) : Int :=
  signBool (x0 && a) * psi (xor a x1) b

-- Alice's inverse X^{x1} Z^{x0} on qubit A
def superdenseEncodeAdj (x0 x1 : Bool) (psi : Bool -> Bool -> Int) (a b : Bool) : Int :=
  signBool (x0 && xor a x1) * psi (xor a x1) b

-- Theorem 4: Exact r=1 superdense coding (2 bits via 1 qubit + 1 ebit) AND
-- exact r=2 catalytic Bell phase-kickback (IP_2 computed, |Phi+> restored exact!)
theorem superdense_r1_and_r2_catalytic_bell_phase_kickback_exact
    (x0 x1 y0 y1 : Bool) :
    -- (a) r=1 superdense delivers exact (x0, x1) (2 bits > classical 1 bit)
    (forall a b,
      bellDecode (superdenseEncode x0 x1 bellPhiPlus) a b =
        if a == x0 && b == x1 then 2 else 0) /\
    -- (b) r=2 catalytic Bell phase-kickback computes IP_2(x, y) AND restores |Phi+>
    (forall c a b,
      let branch0 := bellEncode (fun u v => signBool (ip2 u v y0 y1) * bellDecode bellPhiPlus u v) a b
      let branch1 :=
        superdenseEncodeAdj x0 x1
          (bellEncode (fun u v => signBool (ip2 u v y0 y1) *
            bellDecode (superdenseEncode x0 x1 bellPhiPlus) u v)) a b
      let out := branch0 + signBool c * branch1
      out = if c == ip2 x0 x1 y0 y1 then 4 * bellPhiPlus a b else 0) := by
  constructor
  . intro a b
    cases x0 <;> cases x1 <;> cases a <;> cases b <;> rfl
  . intro c a b
    cases x0 <;> cases x1 <;> cases y0 <;> cases y1 <;> cases c <;> cases a <;> cases b <;> rfl

-- ============================================================================
-- Section 4: Type 1 Dirty-Ancilla C^k Z Phase Kickback (Zero Clean Ancillas!)
-- ============================================================================

-- Theorem 5: Exact C^3 Z using 1 arbitrary dirty qubit (entangled with Ref) and 0 clean ancillas
theorem dirty_ancilla_c3z_exact_phase_and_entanglement_restore {Ref : Type}
    (psi : Bool -> Bool -> Bool -> Bool -> Bool -> Ref -> Int) :
    let step1 a b c d t r := psi a b c d (xor t (a && b)) r
    let step2 a b c d t r := signBool (c && d && t) * step1 a b c d t r
    let step3 a b c d t r := step2 a b c d (xor t (a && b)) r
    let step4 a b c d t r := signBool (c && d && t) * step3 a b c d t r
    forall a b c d t r,
      step4 a b c d t r = signBool (a && b && c && d) * psi a b c d t r := by
  intro step1 step2 step3 step4 a b c d t r
  cases a <;> cases b <;> cases c <;> cases d <;> cases t <;>
    simp [step4, step3, step2, step1, signBool] <;>
    omega

-- Recursive dirty-ancilla C^(k+3) Z using k dirty qubits and 0 clean ancillas (only 3-qubit gates)
def applyDirtyCkZ {Ref : Type} :
    {k : Nat} ->
    (BVec (k + 3) -> BVec k -> Ref -> Int) ->
    (BVec (k + 3) -> BVec k -> Ref -> Int)
  | 0, psi =>
      fun ctrls dirty r =>
        match ctrls, dirty with
        | .cons c0 (.cons c1 (.cons c2 .nil)), .nil =>
            signBool (c0 && c1 && c2) * psi (.cons c0 (.cons c1 (.cons c2 .nil))) .nil r
  | k + 1, psi =>
      -- Controls: c0, c1, rest (k+2 controls). Dirty: tHead, tTail (k dirty qubits).
      -- Uses CCX(c0, c1 -> tHead), recursive C^(k+3)Z on (tHead, rest; tTail),
      -- CCX(c0, c1 -> tHead), recursive C^(k+3)Z on (tHead, rest; tTail).
      let ccx (f : BVec (k + 4) -> BVec (k + 1) -> Ref -> Int) :
          BVec (k + 4) -> BVec (k + 1) -> Ref -> Int :=
        fun ctrls dirty r =>
          match ctrls, dirty with
          | .cons c0 (.cons c1 rest), .cons th tt =>
              f (.cons c0 (.cons c1 rest)) (.cons (xor th (c0 && c1)) tt) r
      let subCkZ (f : BVec (k + 4) -> BVec (k + 1) -> Ref -> Int) :
          BVec (k + 4) -> BVec (k + 1) -> Ref -> Int :=
        fun ctrls dirty r =>
          match ctrls, dirty with
          | .cons c0 (.cons c1 rest), .cons th tt =>
              applyDirtyCkZ (k := k)
                (fun subCtrls tt' r' =>
                  match subCtrls with
                  | .cons th' rest' => f (.cons c0 (.cons c1 rest')) (.cons th' tt') r')
                (.cons th rest) tt r
      subCkZ (ccx (subCkZ (ccx psi)))

-- Theorem 6: For ALL k : Nat, C^(k+3) Z executes with k arbitrary dirty qubits
-- (entangled with arbitrary Ref) and ZERO clean ancillas, restoring all dirty qubits exact
theorem dirty_ancilla_arbitrary_ckz_exact_recursive {Ref : Type} :
    {k : Nat} -> (psi : BVec (k + 3) -> BVec k -> Ref -> Int) ->
    forall ctrls dirty r,
      applyDirtyCkZ psi ctrls dirty r = signBool (allTrue ctrls) * psi ctrls dirty r
  | 0, psi, .cons c0 (.cons c1 (.cons c2 .nil)), .nil, r => by
      simp [applyDirtyCkZ, allTrue, Bool.and_true, Bool.and_assoc]
  | k + 1, psi, .cons c0 (.cons c1 rest), .cons th tt, r => by
      simp only [applyDirtyCkZ]
      rw [dirty_ancilla_arbitrary_ckz_exact_recursive (k := k)]
      simp only
      rw [dirty_ancilla_arbitrary_ckz_exact_recursive (k := k)]
      simp only
      have hxx : xor (xor th (c0 && c1)) (c0 && c1) = th := by
        cases th <;> cases c0 <;> cases c1 <;> rfl
      rw [hxx]
      simp only [allTrue]
      rw [<- Int.mul_assoc, <- signBool_xor]
      have hphase :
          xor (th && allTrue rest) (xor th (c0 && c1) && allTrue rest)
          = (c0 && (c1 && allTrue rest)) := by
        cases th <;> cases c0 <;> cases c1 <;> cases allTrue rest <;> rfl
      rw [hphase]

-- ============================================================================
-- Section 5: Type 2 - Jonathan-Plenio Entanglement Catalysis & Renyi Cone
-- ============================================================================

def prefixSum (xs : List Nat) (k : Nat) : Nat :=
  (xs.take k).foldl (fun a b => a + b) 0

def totalSum (xs : List Nat) : Nat :=
  xs.foldl (fun a b => a + b) 0

def isSortedDesc : List Nat -> Bool
  | [] => true
  | [_] => true
  | a :: b :: rest => decide (a >= b) && isSortedDesc (b :: rest)

def majorizesB (p q : List Nat) : Bool :=
  decide (p.length == q.length) &&
  decide (totalSum p == totalSum q) &&
  (List.range (p.length + 1)).all (fun k => decide (prefixSum p k <= prefixSum q k))

-- Scaled by 100: p = (0.40, 0.40, 0.10, 0.10), q = (0.50, 0.25, 0.25, 0.00)
def jpP : List Nat := [40, 40, 10, 10]
def jpQ : List Nat := [50, 25, 25, 0]
-- Catalyst c = (0.6, 0.4) scaled by 10 -> tensor products scaled by 1000
def jpC : List Nat := [6, 4]

def tensorRaw (xs ys : List Nat) : List Nat :=
  xs.flatMap (fun x => ys.map (fun y => x * y))

def jpPC_sorted : List Nat := [240, 240, 160, 160, 60, 60, 40, 40]
def jpQC_sorted : List Nat := [300, 200, 150, 150, 100, 100, 0, 0]

def countOcc (v : Nat) (xs : List Nat) : Nat :=
  (xs.filter (fun x => x == v)).length

def isPermOf (xs ys : List Nat) : Bool :=
  decide (xs.length == ys.length) &&
  xs.all (fun v => decide (countOcc v xs == countOcc v ys)) &&
  ys.all (fun v => decide (countOcc v xs == countOcc v ys))

-- Theorem 7: Flat majorization FAILS in both directions on Jonathan-Plenio (p, q)
theorem jonathan_plenio_flat_majorization_fails :
    isSortedDesc jpP = true /\
    isSortedDesc jpQ = true /\
    totalSum jpP = 100 /\
    totalSum jpQ = 100 /\
    prefixSum jpP 1 < prefixSum jpQ 1 /\
    prefixSum jpP 2 > prefixSum jpQ 2 /\
    majorizesB jpP jpQ = false /\
    majorizesB jpQ jpP = false := by
  decide

-- Theorem 8: Tensoring with catalyst c = (0.6, 0.4) strictly unlocks majorization!
theorem jonathan_plenio_catalyst_unlocks_majorization_exact :
    isSortedDesc jpPC_sorted = true /\
    isSortedDesc jpQC_sorted = true /\
    isPermOf jpPC_sorted (tensorRaw jpP jpC) = true /\
    isPermOf jpQC_sorted (tensorRaw jpQ jpC) = true /\
    majorizesB jpPC_sorted jpQC_sorted = true /\
    prefixSum jpPC_sorted 4 = prefixSum jpQC_sorted 4 := by
  decide

def powerSum (alpha : Nat) (xs : List Nat) : Nat :=
  xs.foldl (fun acc x => acc + x ^ alpha) 0

def supportSize (xs : List Nat) : Nat :=
  (xs.filter (fun x => x > 0)).length

-- Theorem 9: Exact Renyi power-sum cone inequalities (S_alpha(p) > S_alpha(q))
-- For alpha > 1, S_alpha(p) > S_alpha(q) <-> Tr(p^alpha) < Tr(q^alpha).
-- For alpha = 0, S_0(p) > S_0(q) <-> supportSize(p) > supportSize(q).
-- For alpha = inf, S_inf(p) > S_inf(q) <-> max(p) < max(q).
theorem jonathan_plenio_renyi_cone_power_sums_exact :
    supportSize jpP > supportSize jpQ /\
    powerSum 2 jpP < powerSum 2 jpQ /\
    powerSum 3 jpP < powerSum 3 jpQ /\
    powerSum 4 jpP < powerSum 4 jpQ /\
    prefixSum jpP 1 < prefixSum jpQ 1 := by
  decide

-- ============================================================================
-- Section 6: Type 3 - [[5,1,3]] HaPPY Holographic Perfect Code & 10-Cut Catalyst
-- ============================================================================

-- 5-qubit Pauli represented in symplectic Z_2^10 as (x : Fin 5 -> Bool, z : Fin 5 -> Bool)
structure Pauli5 where
  x : Fin 5 -> Bool
  z : Fin 5 -> Bool

def symp5 (a b : Pauli5) : Bool :=
  (List.finRange 5).foldl
    (fun acc i => xor acc (xor (a.x i && b.z i) (a.z i && b.x i)))
    false

def weight5 (p : Pauli5) : Nat :=
  ((List.finRange 5).filter (fun i => p.x i || p.z i)).length

-- Four stabilizer generators of [[5,1,3]]: XZZXI, IXZZX, XIXZZ, ZXIXZ
def mkPauli5 (x0 x1 x2 x3 x4 z0 z1 z2 z3 z4 : Bool) : Pauli5 :=
  { x := fun i =>
      match i.val with
      | 0 => x0 | 1 => x1 | 2 => x2 | 3 => x3 | _ => x4
    z := fun i =>
      match i.val with
      | 0 => z0 | 1 => z1 | 2 => z2 | 3 => z3 | _ => z4 }

def stabGen5 (k : Fin 4) : Pauli5 :=
  match k.val with
  | 0 => mkPauli5 true false false true false false true true false false   -- XZZXI
  | 1 => mkPauli5 false true false false true false false true true false   -- IXZZX
  | 2 => mkPauli5 true false true false false false false false true true   -- XIXZZ
  | _ => mkPauli5 false true false true false true false false false true   -- ZXIXZ

def logicalX5 : Pauli5 :=
  mkPauli5 true true true true true false false false false false

def logicalZ5 : Pauli5 :=
  mkPauli5 false false false false false true true true true true

def syndrome5 (p : Pauli5) : Fin 16 :=
  let b0 := if symp5 p (stabGen5 (Fin.mk 0 (by decide))) then 1 else 0
  let b1 := if symp5 p (stabGen5 (Fin.mk 1 (by decide))) then 2 else 0
  let b2 := if symp5 p (stabGen5 (Fin.mk 2 (by decide))) then 4 else 0
  let b3 := if symp5 p (stabGen5 (Fin.mk 3 (by decide))) then 8 else 0
  Fin.mk (b0 + b1 + b2 + b3) (by
    have h0 : b0 <= 1 := by simp [b0]; split <;> decide
    have h1 : b1 <= 2 := by simp [b1]; split <;> decide
    have h2 : b2 <= 4 := by simp [b2]; split <;> decide
    have h3 : b3 <= 8 := by simp [b3]; split <;> decide
    omega)

-- Embed a 4-bit boundary Pauli (x0, z0, x1, z1) onto any 2-qubit boundary cut (i, j)
def embedBoundary2 (i j : Fin 5) (code : Fin 16) : Pauli5 :=
  let n := code.val
  let x0 := (n % 2 == 1)
  let z0 := ((n / 2) % 2 == 1)
  let x1 := ((n / 4) % 2 == 1)
  let z1 := ((n / 8) % 2 == 1)
  { x := fun q => if q == i then x0 else if q == j then x1 else false
    z := fun q => if q == i then z0 else if q == j then z1 else false }

def all10CutsAreBijections : Bool :=
  (List.finRange 5).all fun i =>
    (List.finRange 5).all fun j =>
      if i.val < j.val then
        -- Injectivity across all 16 boundary Paulis (hence bijectivity Fin 16 -> Fin 16)
        (List.finRange 16).all fun a =>
          (List.finRange 16).all fun b =>
            if a == b then true
            else syndrome5 (embedBoundary2 i j a) != syndrome5 (embedBoundary2 i j b)
      else true

def allWeight1And2HaveNonzeroSyndrome : Bool :=
  (List.finRange 5).all fun i =>
    (List.finRange 5).all fun j =>
      if i.val < j.val then
        (List.finRange 16).all fun code =>
          if code.val == 0 then true
          else (syndrome5 (embedBoundary2 i j code)).val != 0
      else true

def stabilizersCommuteAll : Bool :=
  (List.finRange 4).all fun a =>
    (List.finRange 4).all fun b =>
      !(symp5 (stabGen5 a) (stabGen5 b))

def logicalOpsValid : Bool :=
  (syndrome5 logicalX5).val == 0 &&
  (syndrome5 logicalZ5).val == 0 &&
  symp5 logicalX5 logicalZ5

-- Theorem 10: [[5,1,3]] HaPPY holographic perfect code satisfies:
--   (1) all 4 stabilizers commute pairwise,
--   (2) logical X_L, Z_L commute with all stabilizers and anticommute with each other,
--   (3) every weight-1 and weight-2 Pauli has nonzero syndrome (distance d=3 ->
--       all 10 two-qubit boundary cuts are maximally mixed I_4/4, flat Renyi S_alpha=2),
--   (4) on ALL C(5,2)=10 two-qubit boundary cuts, the 16 boundary Paulis map
--       bijectively onto the 16 orthogonal 4-bit syndromes (turning [[5,1,3]] into a
--       4-bit logical-invariant holographic catalyst!).
theorem five_qubit_perfect_code_stabilizers_and_all_10_boundary_syndrome_bijections :
    stabilizersCommuteAll = true /\
    logicalOpsValid = true /\
    allWeight1And2HaveNonzeroSyndrome = true /\
    all10CutsAreBijections = true := by
  decide

end QCatHoloV1

#print axioms QCatHoloV1.pauli_symplectic_commutator_single_qubit_exact
#print axioms QCatHoloV1.quantum_r3_c0_pauli_symplectic_catalytic_ip2d_exact
#print axioms QCatHoloV1.classical_r3_c0_d1_ip2_impossible
#print axioms QCatHoloV1.superdense_r1_and_r2_catalytic_bell_phase_kickback_exact
#print axioms QCatHoloV1.dirty_ancilla_c3z_exact_phase_and_entanglement_restore
#print axioms QCatHoloV1.dirty_ancilla_arbitrary_ckz_exact_recursive
#print axioms QCatHoloV1.jonathan_plenio_flat_majorization_fails
#print axioms QCatHoloV1.jonathan_plenio_catalyst_unlocks_majorization_exact
#print axioms QCatHoloV1.jonathan_plenio_renyi_cone_power_sums_exact
#print axioms QCatHoloV1.five_qubit_perfect_code_stabilizers_and_all_10_boundary_syndrome_bijections
