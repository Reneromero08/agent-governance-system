/-!
  Wall2Phase/CatalyticPhaseBounds.lean

  Zero-Mathlib Lean 4.35.0 formalization of Mechanisms A1/A2/A3 & Angle D bounds:
    1. Exact {00, 11} 1-bit transcript rank-1 decoupling identity + rank-1 impossibility.
    2. General Char2Ring algebra with sequential (2*kappa)-register Lemma 4 homogeneous
       extraction and bit-exact dirty restoration (Mechanism A1 core), plus concrete
       non-vacuous GF(4) witness instance with explicit Lagrange weights.
    3. Exact rational/integer phase-transition inequalities:
         2 / (5 - 2*a) < 1/2 <-> a < 1/2   (Mechanisms A1 & A2)
         2 * (1 + g) / 5 < 1/2 <-> g < 1/4 (Mechanism A3 asymmetric)
    4. Exact AM-GM inequalities:
         - Regime II uniform collapse: (L_eff*B1 + T_eff/(B2*sqrt(L_eff)))^2 >= 4*T_eff*sqrt(L_eff)*B1/B2
         - Regime II heterogeneous collapse (Audit Catch 3)
         - 3-term AM-GM Regime I small-L collapse (Audit Catch 4)
         - Benes balanced separator 4-case pigeonhole lemma (Angle B Tier 3).
-/

namespace Wall2Phase

-- ---------------------------------------------------------------------------
-- 1. Mechanism A2: Exact {00, 11} 1-Bit Transcript Rank-1 Decoupling
-- ---------------------------------------------------------------------------

/-- Exact {00, 11} 1-bit witness decoupling: A1 == A2 iff exists z in Bool with A1 == z /\ A2 == z. -/
theorem eq_bool_iff_exists_witness (a1 a2 : Bool) :
    (a1 == a2) = true <-> exists z : Bool, (a1 == z) = true /\ (a2 == z) = true := by
  cases a1 <;> cases a2 <;> decide

/-- Exact F_2 XOR-sum of two rank-1 factors for {00, 11}. -/
theorem eq_bool_xor_decomp (a1 a2 : Bool) :
    (a1 == a2) = xor ((a1 == false) && (a2 == false)) ((a1 == true) && (a2 == true)) := by
  cases a1 <;> cases a2 <;> decide

/-- Negative control: without the 1-bit witness z, {00, 11} has NO rank-1 factorization over F_2. -/
theorem not_rank1_00_11 :
    Not (exists (u v : Bool -> Bool), forall a1 a2 : Bool, (u a1 && v a2) = (a1 == a2)) := by
  rintro ⟨u, v, h⟩
  have h00 := h false false
  have h01 := h false true
  have h10 := h true false
  have h11 := h true true
  cases hu0 : u false <;> cases hu1 : u true <;> cases hv0 : v false <;> cases hv1 : v true <;>
    simp [hu0, hu1, hv0, hv1] at h00 h01 h10 h11

-- ---------------------------------------------------------------------------
-- 2. Mechanism A1 Core: Char-2 Ring, Sequential 2*kappa-Register Loading/Restore,
--    and Lemma 4 Top-Coefficient Extraction
-- ---------------------------------------------------------------------------

/-- Minimal characteristic-2 commutative ring structure (zero Mathlib). -/
structure Char2Ring (R : Type) where
  zero : R
  one : R
  add : R -> R -> R
  mul : R -> R -> R
  add_assoc : forall a b c : R, add (add a b) c = add a (add b c)
  add_comm : forall a b : R, add a b = add b a
  zero_add : forall a : R, add zero a = a
  add_self : forall a : R, add a a = zero
  mul_assoc : forall a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_comm : forall a b : R, mul a b = mul b a
  one_mul : forall a : R, mul one a = a
  zero_mul : forall a : R, mul zero a = zero
  left_distrib : forall a b c : R, mul a (add b c) = add (mul a b) (mul a c)

namespace Char2Ring

variable {R : Type} (cr : Char2Ring R)

theorem add_zero (a : R) : cr.add a cr.zero = a := by
  rw [cr.add_comm, cr.zero_add]

theorem mul_one (a : R) : cr.mul a cr.one = a := by
  rw [cr.mul_comm, cr.one_mul]

theorem mul_zero (a : R) : cr.mul a cr.zero = cr.zero := by
  rw [cr.mul_comm, cr.zero_mul]

theorem right_distrib (a b c : R) :
    cr.mul (cr.add a b) c = cr.add (cr.mul a c) (cr.mul b c) := by
  rw [cr.mul_comm, cr.left_distrib, cr.mul_comm c a, cr.mul_comm c b]

/-- Characteristic-2 involution: (tau + delta) + delta = tau. -/
theorem add_cancel_right (tau delta : R) :
    cr.add (cr.add tau delta) delta = tau := by
  rw [cr.add_assoc, cr.add_self, cr.add_zero]

/-- Ring power s^j. -/
def rpow (s : R) : Nat -> R
  | 0 => cr.one
  | j + 1 => cr.mul (rpow s j) s

/-- Sum of a list of ring elements. -/
def sumList : List R -> R
  | [] => cr.zero
  | x :: xs => cr.add x (sumList xs)

/-- Sum over j = 0 .. n - 1 of f j. -/
def sumFin (f : Nat -> R) : Nat -> R
  | 0 => cr.zero
  | n + 1 => cr.add (sumFin f n) (f n)

theorem sumList_add (xs ys : List R) (hlen : xs.length = ys.length) :
    cr.sumList (List.zipWith cr.add xs ys) = cr.add (cr.sumList xs) (cr.sumList ys) := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => simp [sumList, cr.zero_add]
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases ys with
    | nil => simp at hlen
    | cons y ys =>
      simp only [List.length_cons] at hlen
      simp only [List.zipWith, sumList]
      rw [ih ys (by omega)]
      -- (x + y) + (sx + sy) = (x + sx) + (y + sy)
      rw [cr.add_assoc, ← cr.add_assoc y, cr.add_comm y (cr.sumList xs),
          cr.add_assoc (cr.sumList xs) y, ← cr.add_assoc]

theorem sumList_mul_left (c : R) (xs : List R) :
    cr.sumList (xs.map (cr.mul c)) = cr.mul c (cr.sumList xs) := by
  induction xs with
  | nil => simp [sumList, cr.mul_zero]
  | cons x xs ih =>
    simp only [List.map, sumList]
    rw [ih, cr.left_distrib]

theorem sumFin_zero (n : Nat) :
    cr.sumFin (fun _ => cr.zero) n = cr.zero := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin, ih, cr.zero_add]

theorem sumFin_add (f g : Nat -> R) (n : Nat) :
    cr.sumFin (fun j => cr.add (f j) (g j)) n = cr.add (cr.sumFin f n) (cr.sumFin g n) := by
  induction n with
  | zero => simp [sumFin, cr.zero_add]
  | succ n ih =>
    simp only [sumFin, ih]
    rw [cr.add_assoc, ← cr.add_assoc (cr.sumFin g n), cr.add_comm (cr.sumFin g n) (f n),
        cr.add_assoc (f n), ← cr.add_assoc]

theorem sumFin_mul_left (c : R) (f : Nat -> R) (n : Nat) :
    cr.sumFin (fun j => cr.mul c (f j)) n = cr.mul c (cr.sumFin f n) := by
  induction n with
  | zero => simp [sumFin, cr.mul_zero]
  | succ n ih =>
    simp only [sumFin, ih, cr.left_distrib]

/-- Interchange of outer list sum (over evaluation points) and inner degree sum (0..D). -/
theorem sumList_sumFin_comm (pts_w : List (R × R)) (f : R -> R -> Nat -> R) (n : Nat) :
    cr.sumList (pts_w.map (fun sw => cr.sumFin (f sw.1 sw.2) n)) =
    cr.sumFin (fun j => cr.sumList (pts_w.map (fun sw => f sw.1 sw.2 j))) n := by
  induction n with
  | zero =>
    simp only [sumFin]
    induction pts_w with
    | nil => rfl
    | cons _ tl iht => simp only [List.map, sumList, iht, cr.zero_add]
  | succ n ih =>
    simp only [sumFin]
    rw [← ih]
    -- Show sumList (map (fun sw => A sw + B sw) L) = sumList (map A L) + sumList (map B L)
    clear ih
    induction pts_w with
    | nil => simp [sumList, cr.zero_add]
    | cons sw tl iht =>
      simp only [List.map, sumList, iht]
      rw [cr.add_assoc, ← cr.add_assoc (f sw.1 sw.2 n),
          cr.add_comm (f sw.1 sw.2 n) (cr.sumList (tl.map (fun sw => cr.sumFin (f sw.1 sw.2) n))),
          cr.add_assoc, ← cr.add_assoc]

-- ---------------------------------------------------------------------------
-- Sequential k-Register Pool Loading and Restoration (Mechanism A1, k = 2*kappa)
-- ---------------------------------------------------------------------------

/-- Update a single register slot u in a k-register pool: pool[u] <- pool[u] + s * v[u]. -/
def xorSlot {k : Nat} (u : Fin k) (s : R) (v : Fin k -> R) (pool : Fin k -> R) : Fin k -> R :=
  fun i => if i = u then cr.add (pool i) (cr.mul s (v i)) else pool i

/-- Sequentially update slots 0, 1, ..., m - 1 one by one (m <= k). -/
def seqStep {k : Nat} (s : R) (v : Fin k -> R) :
    (m : Nat) -> m <= k -> (Fin k -> R) -> (Fin k -> R)
  | 0, _, pool => pool
  | m + 1, hm, pool =>
      cr.xorSlot ⟨m, hm⟩ s v (seqStep s v m (Nat.le_of_succ_le hm) pool)

/-- Exact characterization of sequential loading after m steps:
    slots i < m hold pool[i] + s * v[i], while slots i >= m are untouched. -/
theorem seqStep_eval {k : Nat} (s : R) (v : Fin k -> R) (m : Nat) (hm : m <= k)
    (pool : Fin k -> R) (i : Fin k) :
    cr.seqStep s v m hm pool i =
      if i.val < m then cr.add (pool i) (cr.mul s (v i)) else pool i := by
  induction m with
  | zero =>
    simp [seqStep]
  | succ m ih =>
    simp only [seqStep, xorSlot]
    by_cases him : i.val = m
    · have hfeq : i = ⟨m, hm⟩ := Fin.ext him
      have hnotlt : Not (i.val < m) := by omega
      simp only [hfeq, ↓reduceIte]
      rw [← hfeq, ih (Nat.le_of_succ_le hm)]
      simp only [hnotlt, ↓reduceIte]
      have hmlt : m < m + 1 := Nat.lt_succ_self m
      simp only [hmlt, ↓reduceIte]
    · have hne : i ≠ ⟨m, hm⟩ := by
        intro h; apply him; exact congrArg Fin.val h
      simp only [hne, ↓reduceIte]
      rw [ih (Nat.le_of_succ_le hm)]
      by_cases hlt : i.val < m
      · have hlt1 : i.val < m + 1 := by omega
        simp only [hlt, hlt1, ↓reduceIte]
      · have hlt1 : Not (i.val < m + 1) := by omega
        simp only [hlt, hlt1, ↓reduceIte]

/-- Sequential loading of all k = 2*kappa registers one by one. -/
def seqLoad {k : Nat} (s : R) (v : Fin k -> R) (pool : Fin k -> R) : Fin k -> R :=
  cr.seqStep s v k (Nat.le_refl k) pool

/-- Sequential restoration of all k = 2*kappa registers one by one (char-2 involution). -/
def seqRestore {k : Nat} (s : R) (v : Fin k -> R) (pool : Fin k -> R) : Fin k -> R :=
  cr.seqStep s v k (Nat.le_refl k) pool

/-- After sequential loading, every slot i holds tau[i] + s * v[i]. -/
theorem seqLoad_value {k : Nat} (s : R) (v tau : Fin k -> R) (i : Fin k) :
    cr.seqLoad s v tau i = cr.add (tau i) (cr.mul s (v i)) := by
  unfold seqLoad
  rw [cr.seqStep_eval s v k (Nat.le_refl k) tau i]
  simp [i.isLt]

/-- Mechanism A1 Bit-Exact Dirty Restoration Theorem:
    for ANY k = 2*kappa, ANY scalar s, ANY block vector v, and ANY dirty pool tau,
    sequential loading followed by sequential restoration returns EVERY register bit-exact. -/
theorem seqRestore_seqLoad_exact {k : Nat} (s : R) (v tau : Fin k -> R) :
    cr.seqRestore s v (cr.seqLoad s v tau) = tau := by
  funext i
  unfold seqRestore
  rw [cr.seqStep_eval s v k (Nat.le_refl k) (cr.seqLoad s v tau) i]
  simp only [i.isLt, ↓reduceIte]
  rw [cr.seqLoad_value s v tau i]
  exact cr.add_cancel_right (tau i) (cr.mul s (v i))

-- ---------------------------------------------------------------------------
-- Lemma 4 Top-Coefficient Extraction Theorem over Arbitrary Char2Ring
-- ---------------------------------------------------------------------------

/-- Evaluate univariate polynomial sum_{j=0}^{D} c_j * s^j at s. -/
def evalPoly (D : Nat) (c : Nat -> R) (s : R) : R :=
  cr.sumFin (fun j => cr.mul (c j) (cr.rpow s j)) (D + 1)

/-- Lagrange top-coefficient moment condition on a list of (point, weight) pairs:
    sum_i w_i * s_i^j = 0 for all j < D, and sum_i w_i * s_i^D = 1. -/
def IsTopCoeffRule (D : Nat) (pts_w : List (R × R)) : Prop :=
  (forall j : Nat, j < D -> cr.sumList (pts_w.map (fun sw => cr.mul sw.2 (cr.rpow sw.1 j))) = cr.zero) /\
  (cr.sumList (pts_w.map (fun sw => cr.mul sw.2 (cr.rpow sw.1 D))) = cr.one)

/-- Lemma 4 Top-Coefficient Extraction Theorem:
    For any degree-D polynomial P(s) = sum_{j=0}^D c_j s^j and any Lagrange top-coefficient
    rule pts_w of degree D, sum_i w_i * P(s_i) = c_D identically. -/
theorem lemma4_top_coeff_extraction
    (D : Nat) (c : Nat -> R) (pts_w : List (R × R))
    (hrule : cr.IsTopCoeffRule D pts_w) :
    cr.sumList (pts_w.map (fun sw => cr.mul sw.2 (cr.evalPoly D c sw.1))) = c D := by
  unfold evalPoly
  have hdist :
      pts_w.map (fun sw => cr.mul sw.2 (cr.sumFin (fun j => cr.mul (c j) (cr.rpow sw.1 j)) (D + 1))) =
      pts_w.map (fun sw => cr.sumFin (fun j => cr.mul (c j) (cr.mul sw.2 (cr.rpow sw.1 j))) (D + 1)) := by
    apply List.map_congr_left
    intro sw _
    rw [← cr.sumFin_mul_left]
    congr 1
    funext j
    rw [← cr.mul_assoc, cr.mul_comm sw.2 (c j), cr.mul_assoc]
  rw [hdist]
  rw [cr.sumList_sumFin_comm pts_w (fun s w j => cr.mul (c j) (cr.mul w (cr.rpow s j))) (D + 1)]
  simp only [sumFin]
  -- Lower terms j < D vanish
  have hlow : cr.sumFin (fun j => cr.sumList (pts_w.map (fun sw => cr.mul (c j) (cr.mul sw.2 (cr.rpow sw.1 j))))) D = cr.zero := by
    have hzero : forall n : Nat, n <= D ->
        cr.sumFin (fun j => cr.sumList (pts_w.map (fun sw => cr.mul (c j) (cr.mul sw.2 (cr.rpow sw.1 j))))) n = cr.zero := by
      intro n hn
      induction n with
      | zero => rfl
      | succ n ihn =>
        simp only [sumFin, ihn (Nat.le_of_succ_le hn), cr.zero_add]
        have hmap : pts_w.map (fun sw => cr.mul (c n) (cr.mul sw.2 (cr.rpow sw.1 n))) =
            (pts_w.map (fun sw => cr.mul sw.2 (cr.rpow sw.1 n))).map (cr.mul (c n)) := by
          rw [List.map_map]; rfl
        rw [hmap, cr.sumList_mul_left, hrule.1 n (by omega), cr.mul_zero]
    exact hzero D (Nat.le_refl D)
  rw [hlow, cr.zero_add]
  have hmapD : pts_w.map (fun sw => cr.mul (c D) (cr.mul sw.2 (cr.rpow sw.1 D))) =
      (pts_w.map (fun sw => cr.mul sw.2 (cr.rpow sw.1 D))).map (cr.mul (c D)) := by
    rw [List.map_map]; rfl
  rw [hmapD, cr.sumList_mul_left, hrule.2, cr.mul_one]

/-- Combined Mechanism A1 Sequential Catalytic Loop State: (R_out, dirty_pool). -/
def runCatalyticLoop {k : Nat} (evalAtPool : (Fin k -> R) -> R) (v : Fin k -> R)
    (pts_w : List (R × R)) (initOut : R) (initPool : Fin k -> R) : R × (Fin k -> R) :=
  pts_w.foldl
    (fun st sw =>
      let loaded := cr.seqLoad sw.1 v st.2
      let pval := evalAtPool loaded
      let nextOut := cr.add st.1 (cr.mul sw.2 pval)
      let restored := cr.seqRestore sw.1 v loaded
      (nextOut, restored))
    (initOut, initPool)

theorem runCatalyticLoop_exact {k : Nat} (evalAtPool : (Fin k -> R) -> R) (v : Fin k -> R)
    (pts_w : List (R × R)) (initOut : R) (initPool : Fin k -> R) :
    cr.runCatalyticLoop evalAtPool v pts_w initOut initPool =
      (cr.add initOut (cr.sumList (pts_w.map (fun sw => cr.mul sw.2 (evalAtPool (cr.seqLoad sw.1 v initPool))))),
       initPool) := by
  unfold runCatalyticLoop
  induction pts_w generalizing initOut with
  | nil =>
    simp [sumList, cr.add_zero]
  | cons sw tl ih =>
    simp only [List.foldl, List.map, sumList]
    rw [cr.seqRestore_seqLoad_exact sw.1 v initPool]
    rw [ih (cr.add initOut (cr.mul sw.2 (evalAtPool (cr.seqLoad sw.1 v initPool))))]
    rw [cr.add_assoc]

/-- Mechanism A1 End-to-End Catalytic Theorem:
    Executing the sequential (2*kappa)-register Lemma 4 loop on arbitrary dirty registers
    (initOut, initPool) yields:
      (1) final R_out = initOut + c_D  (exact homogeneous top-coefficient extraction)
      (2) final pool  = initPool       (bit-exact restoration of all k = 2*kappa registers). -/
theorem mechanism_a1_catalytic_exact
    {k : Nat} (D : Nat) (c : Nat -> R) (evalAtPool : (Fin k -> R) -> R)
    (v initPool : Fin k -> R) (initOut : R) (pts_w : List (R × R))
    (hpoly : forall s : R, evalAtPool (cr.seqLoad s v initPool) = cr.evalPoly D c s)
    (hrule : cr.IsTopCoeffRule D pts_w) :
    cr.runCatalyticLoop evalAtPool v pts_w initOut initPool = (cr.add initOut (c D), initPool) := by
  rw [cr.runCatalyticLoop_exact]
  have hmap : pts_w.map (fun sw => cr.mul sw.2 (evalAtPool (cr.seqLoad sw.1 v initPool))) =
      pts_w.map (fun sw => cr.mul sw.2 (cr.evalPoly D c sw.1)) := by
    apply List.map_congr_left
    intro sw _
    rw [hpoly sw.1]
  rw [hmap, cr.lemma4_top_coeff_extraction D c pts_w hrule]

end Char2Ring

-- ---------------------------------------------------------------------------
-- Concrete Non-Vacuous Witness: GF(4) = F_2[a] / (a^2 + a + 1)
-- ---------------------------------------------------------------------------

inductive GF4 where
  | e0 | e1 | ea | eb
  deriving DecidableEq, Repr

def gf4Add : GF4 -> GF4 -> GF4
  | .e0, x => x
  | x, .e0 => x
  | .e1, .e1 => .e0
  | .ea, .ea => .e0
  | .eb, .eb => .e0
  | .e1, .ea => .eb
  | .ea, .e1 => .eb
  | .e1, .eb => .ea
  | .eb, .e1 => .ea
  | .ea, .eb => .e1
  | .eb, .ea => .e1

def gf4Mul : GF4 -> GF4 -> GF4
  | .e0, _ => .e0
  | _, .e0 => .e0
  | .e1, x => x
  | x, .e1 => x
  | .ea, .ea => .eb
  | .ea, .eb => .e1
  | .eb, .ea => .e1
  | .eb, .eb => .ea

def gf4Ring : Char2Ring GF4 where
  zero := .e0
  one := .e1
  add := gf4Add
  mul := gf4Mul
  add_assoc := by intro a b c; cases a <;> cases b <;> cases c <;> decide
  add_comm := by intro a b; cases a <;> cases b <;> decide
  zero_add := by intro a; cases a <;> decide
  add_self := by intro a; cases a <;> decide
  mul_assoc := by intro a b c; cases a <;> cases b <;> cases c <;> decide
  mul_comm := by intro a b; cases a <;> cases b <;> decide
  one_mul := by intro a; cases a <;> decide
  zero_mul := by intro a; cases a <;> decide
  left_distrib := by intro a b c; cases a <;> cases b <;> cases c <;> decide

/-- Explicit degree-2 Lagrange top-coefficient rule over GF(4) on S_2 = {0, 1, a}:
    omega(0) = 1/(1 * a) = b, omega(1) = 1/(1 * b) = a, omega(a) = 1/(a * b) = 1. -/
def gf4Deg2Rule : List (GF4 × GF4) :=
  [(.e0, .eb), (.e1, .ea), (.ea, .e1)]

theorem gf4_deg2_rule_valid : gf4Ring.IsTopCoeffRule 2 gf4Deg2Rule := by
  constructor
  · intro j hj
    have hcases : j = 0 \/ j = 1 := by omega
    rcases hcases with rfl | rfl <;> decide
  · decide

-- ---------------------------------------------------------------------------
-- 3. Exact Rational/Integer Phase-Transition Inequalities
-- ---------------------------------------------------------------------------

/-- Mechanisms A1 & A2 sharp phase transition (a = p / q, q > 0, 2*p < 5*q):
    2 / (5 - 2*(p/q)) < 1/2  <->  p/q < 1/2  (cleared of positive denominators). -/
theorem phase_transition_a1_a2 (p q : Nat) (_hq : 0 < q) (hdom : 2 * p < 5 * q) :
    4 * q < 5 * q - 2 * p <-> 2 * p < q := by
  omega

/-- Mechanism A3 asymmetric sharp phase transition (g = p / q, q > 0):
    2 * (1 + p/q) / 5 < 1/2  <->  p/q < 1/4  (cleared of positive denominators). -/
theorem phase_transition_a3_asym (p q : Nat) (_hq : 0 < q) :
    4 * (q + p) < 5 * q <-> 4 * p < q := by
  omega

-- ---------------------------------------------------------------------------
-- 4. Exact AM-GM Regime II Collapse, Regime I Small-L Collapse, & Benes Separator
-- ---------------------------------------------------------------------------

/-- Helper for 2-term AM-GM when b = a + d. -/
theorem am_gm_nat_shift (a d : Nat) :
    4 * a * (a + d) <= (a + (a + d)) * (a + (a + d)) := by
  have h1 : a + (a + d) = 2 * a + d := by omega
  rw [h1]
  have hL : (2 * a + d) * (2 * a + d) = 4 * (a * a) + 4 * (a * d) + d * d := by
    simp only [Nat.add_mul, Nat.mul_add]
    have e1 : 2 * a * (2 * a) = 4 * (a * a) := by
      have : 2 * 2 = 4 := rfl
      calc 2 * a * (2 * a) = (2 * 2) * (a * a) := by ac_rfl
        _ = 4 * (a * a) := by rw [this]
    have e2 : 2 * a * d + d * (2 * a) = 4 * (a * d) := by
      have c1 : d * (2 * a) = 2 * (a * d) := by ac_rfl
      have c2 : 2 * a * d = 2 * (a * d) := by ac_rfl
      omega
    omega
  have hR : 4 * a * (a + d) = 4 * (a * a) + 4 * (a * d) := by
    rw [Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]
  rw [hL, hR]
  omega

/-- Exact integer 2-term AM-GM: 4 * a * b <= (a + b)^2. -/
theorem am_gm_nat (a b : Nat) : 4 * a * b <= (a + b) * (a + b) := by
  by_cases h : a <= b
  · have hb : b = a + (b - a) := by omega
    rw [hb]
    exact am_gm_nat_shift a (b - a)
  · have ha : a = b + (a - b) := by omega
    rw [ha]
    have h1 := am_gm_nat_shift b (a - b)
    have hmul : 4 * (b + (a - b)) * b = 4 * b * (b + (a - b)) := by ac_rfl
    have hadd : (b + (a - b) + b) = (b + (b + (a - b))) := by omega
    rw [hmul, hadd]
    exact h1

/-- Angle D Regime II Uniform-Pool AM-GM Collapse (exact cleared-denominator form):
    Setting a = L_eff * B1 * B2 * sL and b = T_eff (with sL = sqrt(L_eff)),
      (L_eff * B1 * B2 * sL + T_eff)^2 >= 4 * T_eff * (L_eff * sL) * B1 * B2.
    Dividing by (B2 * sL)^2 gives:
      (L_eff * B1 + T_eff / (B2 * sqrt(L_eff)))^2 >= 4 * T_eff * sqrt(L_eff) * (B1 / B2). -/
theorem regime2_uniform_collapse (L_eff B1 B2 sL T_eff : Nat) :
    4 * T_eff * (L_eff * sL) * B1 * B2 <=
      (L_eff * B1 * (B2 * sL) + T_eff) * (L_eff * B1 * (B2 * sL) + T_eff) := by
  have h := am_gm_nat (L_eff * B1 * (B2 * sL)) T_eff
  have heq : 4 * (L_eff * B1 * (B2 * sL)) * T_eff = 4 * T_eff * (L_eff * sL) * B1 * B2 := by
    ac_rfl
  rw [← heq]
  exact h

/-- Audit Catch 3: Angle D Regime II Heterogeneous-Pool AM-GM Collapse (exact cleared-denominator):
    Even when a simulator uses heterogeneous register pool width B1 + L_eff * B2
    instead of L_eff * B1, multiplying the two AM-GM bounds (with sL * sL = L_eff) yields:
      ((B1 + L_eff * B2) * B2 * sL + T_eff)^4 >= 16 * T_eff^2 * (B1 * B2^3 * L_eff^2),
    i.e., (B1 + L_eff * B2 + T_eff / (B2 * sqrt(L_eff)))^4 >= 16 * T_eff^2 * (B1 / B2). -/
theorem regime2_heterogeneous_collapse (L_eff B1 B2 sL T_eff : Nat) (hsL : sL * sL = L_eff) :
    16 * (T_eff * T_eff) * B1 * (B2 * B2 * B2) * (L_eff * L_eff) <=
      let S := (B1 + L_eff * B2) * (B2 * sL) + T_eff
      (S * S) * (S * S) := by
  have h1 : 4 * (B1 * (B2 * sL)) * T_eff <=
      (B1 * (B2 * sL) + T_eff) * (B1 * (B2 * sL) + T_eff) :=
    am_gm_nat (B1 * (B2 * sL)) T_eff
  have h2 : 4 * (L_eff * B2 * (B2 * sL)) * T_eff <=
      (L_eff * B2 * (B2 * sL) + T_eff) * (L_eff * B2 * (B2 * sL) + T_eff) :=
    am_gm_nat (L_eff * B2 * (B2 * sL)) T_eff
  let S := (B1 + L_eff * B2) * (B2 * sL) + T_eff
  have hle1 : B1 * (B2 * sL) + T_eff <= S := by
    dsimp [S]; rw [Nat.add_mul]; omega
  have hle2 : L_eff * B2 * (B2 * sL) + T_eff <= S := by
    dsimp [S]; rw [Nat.add_mul]; omega
  have hS1 : 4 * (B1 * (B2 * sL)) * T_eff <= S * S :=
    Nat.le_trans h1 (Nat.mul_le_mul hle1 hle1)
  have hS2 : 4 * (L_eff * B2 * (B2 * sL)) * T_eff <= S * S :=
    Nat.le_trans h2 (Nat.mul_le_mul hle2 hle2)
  have hprod := Nat.mul_le_mul hS1 hS2
  have heq :
      (4 * (B1 * (B2 * sL)) * T_eff) * (4 * (L_eff * B2 * (B2 * sL)) * T_eff) =
      16 * (T_eff * T_eff) * B1 * (B2 * B2 * B2) * (L_eff * L_eff) := by
    have h44 : 4 * 4 = 16 := rfl
    calc
      (4 * (B1 * (B2 * sL)) * T_eff) * (4 * (L_eff * B2 * (B2 * sL)) * T_eff)
          = (4 * 4) * (T_eff * T_eff) * B1 * (B2 * B2 * B2) * (L_eff * (sL * sL)) := by ac_rfl
      _ = 16 * (T_eff * T_eff) * B1 * (B2 * B2 * B2) * (L_eff * L_eff) := by rw [h44, hsL]
  rw [← heq]
  exact hprod

/-- Exact integer 3-term AM-GM: 27 * a * b * c <= (a + b + c)^3. -/
theorem am_gm_3_nat (a b c : Nat) :
    27 * a * b * c <= (a + b + c) * (a + b + c) * (a + b + c) := by
  suffices hsorted : forall x y z : Nat, x <= y -> y <= z ->
      27 * x * y * z <= (x + y + z) * (x + y + z) * (x + y + z) by
    by_cases hab : a <= b
    · by_cases hbc : b <= c
      · exact hsorted a b c hab hbc
      · by_cases hac : a <= c
        · have h := hsorted a c b hac (by omega)
          have h1 : 27 * a * c * b = 27 * a * b * c := by ac_rfl
          have h2 : a + c + b = a + b + c := by omega
          rw [h1, h2] at h; exact h
        · have h := hsorted c a b (by omega) hab
          have h1 : 27 * c * a * b = 27 * a * b * c := by ac_rfl
          have h2 : c + a + b = a + b + c := by omega
          rw [h1, h2] at h; exact h
    · by_cases hac : a <= c
      · have h := hsorted b a c (by omega) hac
        have h1 : 27 * b * a * c = 27 * a * b * c := by ac_rfl
        have h2 : b + a + c = a + b + c := by omega
        rw [h1, h2] at h; exact h
      · by_cases hbc : b <= c
        · have h := hsorted b c a hbc (by omega)
          have h1 : 27 * b * c * a = 27 * a * b * c := by ac_rfl
          have h2 : b + c + a = a + b + c := by omega
          rw [h1, h2] at h; exact h
        · have h := hsorted c b a (by omega) (by omega)
          have h1 : 27 * c * b * a = 27 * a * b * c := by ac_rfl
          have h2 : c + b + a = a + b + c := by omega
          rw [h1, h2] at h; exact h
  intro x y z hxy hyz
  let u := y - x
  let v := z - y
  have hy : y = x + u := by omega
  have hz : z = x + u + v := by omega
  rw [hy, hz]
  have hsum : x + (x + u) + (x + u + v) = 3 * x + (2 * u + v) := by omega
  rw [hsum]
  let w := 2 * u + v
  have hcube : (3 * x + w) * (3 * x + w) * (3 * x + w) =
      27 * (x * x * x) + 27 * (x * x * w) + 9 * (x * (w * w)) + w * w * w := by
    simp only [Nat.add_mul, Nat.mul_add]
    have h27 : 3 * 3 * 3 = 27 := rfl
    have h9 : 3 * 3 = 9 := rfl
    have h1 : 3 * x * (3 * x) * (3 * x) = 27 * (x * x * x) := by
      calc 3 * x * (3 * x) * (3 * x) = (3 * 3 * 3) * (x * x * x) := by ac_rfl
        _ = 27 * (x * x * x) := by rw [h27]
    have h2 : 3 * x * (3 * x) * w = 9 * (x * x * w) := by
      calc 3 * x * (3 * x) * w = (3 * 3) * (x * x * w) := by ac_rfl
        _ = 9 * (x * x * w) := by rw [h9]
    have h3 : 3 * x * w * (3 * x) = 9 * (x * x * w) := by
      calc 3 * x * w * (3 * x) = (3 * 3) * (x * x * w) := by ac_rfl
        _ = 9 * (x * x * w) := by rw [h9]
    have h4 : w * (3 * x) * (3 * x) = 9 * (x * x * w) := by
      calc w * (3 * x) * (3 * x) = (3 * 3) * (x * x * w) := by ac_rfl
        _ = 9 * (x * x * w) := by rw [h9]
    have h5 : 3 * x * w * w = 3 * (x * (w * w)) := by ac_rfl
    have h6 : w * (3 * x) * w = 3 * (x * (w * w)) := by ac_rfl
    have h7 : w * w * (3 * x) = 3 * (x * (w * w)) := by ac_rfl
    omega
  have hrhs : 27 * x * (x + u) * (x + u + v) =
      27 * (x * x * x) + 27 * (x * x * w) + 27 * (x * (u * (u + v))) := by
    simp only [w, Nat.add_mul, Nat.mul_add]
    have c1 : 27 * x * x * x = 27 * (x * x * x) := by ac_rfl
    have c2 : 27 * x * x * u = 27 * (x * x * u) := by ac_rfl
    have c3 : 27 * x * u * x = 27 * (x * x * u) := by ac_rfl
    have c4 : 27 * x * x * v = 27 * (x * x * v) := by ac_rfl
    have c5 : 27 * x * u * u = 27 * (x * (u * u)) := by ac_rfl
    have c6 : 27 * x * u * v = 27 * (x * (u * v)) := by ac_rfl
    have c7 : 27 * (x * x * (2 * u)) = 27 * (x * x * u) + 27 * (x * x * u) := by
      have : x * x * (2 * u) = x * x * u + x * x * u := by
        rw [Nat.two_mul, Nat.mul_add]
      rw [this, Nat.mul_add]
    have c8 : 27 * (x * (u * u)) + 27 * (x * (u * v)) = 27 * (x * (u * (u + v))) := by
      rw [← Nat.mul_add, ← Nat.mul_add, ← Nat.mul_add]
    omega
  have hw2 : 3 * (u * (u + v)) <= w * w := by
    dsimp [w]
    simp only [Nat.add_mul, Nat.mul_add]
    have h4 : 2 * 2 = 4 := rfl
    have p1 : 2 * u * (2 * u) = 4 * (u * u) := by
      calc 2 * u * (2 * u) = (2 * 2) * (u * u) := by ac_rfl
        _ = 4 * (u * u) := by rw [h4]
    have p2 : 2 * u * v = 2 * (u * v) := by ac_rfl
    have p3 : v * (2 * u) = 2 * (u * v) := by ac_rfl
    omega
  have hmid : 27 * (x * (u * (u + v))) <= 9 * (x * (w * w)) := by
    have hmul := Nat.mul_le_mul_left (9 * x) hw2
    have h27 : 9 * 3 = 27 := rfl
    have hleft : 9 * x * (3 * (u * (u + v))) = 27 * (x * (u * (u + v))) := by
      calc 9 * x * (3 * (u * (u + v))) = (9 * 3) * (x * (u * (u + v))) := by ac_rfl
        _ = 27 * (x * (u * (u + v))) := by rw [h27]
    have hright : 9 * x * (w * w) = 9 * (x * (w * w)) := by ac_rfl
    rw [hleft, hright] at hmul
    exact hmul
  rw [hcube, hrhs]
  omega

/-- Audit Catch 4: Angle D Regime I Small-L (1 <= L < B2, q = 1) Collapse:
    Even when q = sqrt(L/B2) < 1 is clamped to q = 1, 3-term AM-GM guarantees:
      (L * B2 + T_eff / B2 + T_eff / L)^3 >= 27 * T_eff^2
    (stated cleanly in cleared-denominator form). -/
theorem regime1_small_L_collapse (L B2 T_eff : Nat) :
    27 * (T_eff * T_eff) * ((B2 * L) * (B2 * L) * (B2 * L)) <=
      let S := L * B2 * (B2 * L) + T_eff * L + T_eff * B2
      S * S * S := by
  have h := am_gm_3_nat (L * B2 * (B2 * L)) (T_eff * L) (T_eff * B2)
  have heq : 27 * (L * B2 * (B2 * L)) * (T_eff * L) * (T_eff * B2) =
      27 * (T_eff * T_eff) * ((B2 * L) * (B2 * L) * (B2 * L)) := by
    ac_rfl
  rw [← heq]
  exact h

/-- Angle B Tier 3: Benes Balanced Separator 4-Case Pigeonhole Lemma.
    Given |S| <= K/6 so a1 + a2 >= 5K/6, b1 + b2 >= 5K/6, a1 + b1 >= K/2, a2 + b2 >= K/2,
    proves min(a1, b2) + min(a2, b1) >= K/2 and max(min(a1, b2), min(a2, b1)) >= K/4. -/
theorem benes_separator_pigeonhole (K a1 a2 b1 b2 : Nat)
    (ha : 5 * K <= 6 * (a1 + a2))
    (hb : 5 * K <= 6 * (b1 + b2))
    (h1 : K <= 2 * (a1 + b1))
    (h2 : K <= 2 * (a2 + b2)) :
    K <= 2 * (min a1 b2 + min a2 b1) /\ K <= 4 * max (min a1 b2) (min a2 b1) := by
  have hsum : K <= 2 * (min a1 b2 + min a2 b1) := by
    by_cases c1 : a1 <= b2 <;> by_cases c2 : a2 <= b1
    · rw [Nat.min_eq_left c1, Nat.min_eq_left c2]; omega
    · rw [Nat.min_eq_left c1, Nat.min_eq_right (by omega)]; omega
    · rw [Nat.min_eq_right (by omega), Nat.min_eq_left c2]; omega
    · rw [Nat.min_eq_right (by omega), Nat.min_eq_right (by omega)]; omega
  refine ⟨hsum, ?_⟩
  by_cases hm : min a1 b2 <= min a2 b1
  · rw [Nat.max_eq_right hm]; omega
  · rw [Nat.max_eq_left (by omega)]; omega

end Wall2Phase
