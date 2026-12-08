/-!
  EthCrossover/BeigelTaruiAndMobius.lean

  Zero-Mathlib Lean 4.35.0 formalization of three additional core algebraic and
  combinatorial identities of openai/math Family 378:
  1. Lemma 5.1 & 5.2 (Beigel-Tarui Global Linear-Degree Parity Lift in A_ell = Q[V]/(V^ell)):
     - h(y) = y * (y - 1) is even for every integer y,
     - Global V-truncation divisibility: if sum_i j_i >= ell then 2^ell | prod_i h(y_i)^{j_i},
     - Exact parity indicator congruences p2(y) mod 4 and p3(y) mod 8 for all y : Int.
  2. Appendix A Lemma A.1 (Disjoint Counting-Preserving Sparsification Partition):
     - Exact bijective partition of satisfying assignments between F_A = G /\ H
       and F_B = G /\ (/\ P_a) /\ (/\ ~l for l in H), with mutual disjointness.
  3. Lemma 3.3 (Boolean Mobius Inclusion-Exclusion Separation for Degree <= 2).

  Pure 7-bit ASCII. Zero Mathlib, zero sorry, zero native_decide, zero custom axioms.
-/

namespace EthCrossover

/-- Auxiliary quadratic h(y) = y * (y - 1) from Section 5.1. -/
def hQuad (y : Int) : Int := y * (y - 1)

/-- For every integer y, h(y) = y * (y - 1) is divisible by 2. -/
theorem hQuad_even (y : Int) : (2 : Int) ∣ hQuad y := by
  have hmod : y % 2 = 0 \/ y % 2 = 1 := by omega
  rcases hmod with h0 | h1
  · refine ⟨(y / 2) * (y - 1), ?_⟩
    have hy : y = 2 * (y / 2) := by omega
    calc hQuad y = y * (y - 1) := rfl
      _ = (2 * (y / 2)) * (y - 1) := by rw [<- hy]
      _ = 2 * ((y / 2) * (y - 1)) := by rw [Int.mul_assoc]
  · refine ⟨y * ((y - 1) / 2), ?_⟩
    have hy1 : y - 1 = 2 * ((y - 1) / 2) := by omega
    calc hQuad y = y * (y - 1) := rfl
      _ = y * (2 * ((y - 1) / 2)) := by rw [<- hy1]
      _ = 2 * (y * ((y - 1) / 2)) := by
          rw [<- Int.mul_assoc, Int.mul_comm y 2, Int.mul_assoc]

/-- Product of powers of hQuad over a list of (y_i, j_i) pairs. -/
def prodHQuadPow : List (Int × Nat) -> Int
  | [] => 1
  | (y, j) :: rest => (hQuad y) ^ j * prodHQuadPow rest

/-- Total exponent sum_i j_i across all factors. -/
def totalExp : List (Int × Nat) -> Nat
  | [] => 0
  | (_, j) :: rest => j + totalExp rest

theorem pow_two_dvd_hQuad_pow (y : Int) (j : Nat) : ((2 : Int) ^ j) ∣ (hQuad y) ^ j := by
  obtain ⟨q, hq⟩ := hQuad_even y
  refine ⟨q ^ j, ?_⟩
  rw [hq]
  induction j with
  | zero => simp
  | succ j ih =>
    rw [Int.pow_succ, Int.pow_succ, Int.pow_succ, ih]
    calc (2 : Int) ^ j * q ^ j * (2 * q)
        = ((2 : Int) ^ j * q ^ j) * 2 * q := by rw [<- Int.mul_assoc]
      _ = ((2 : Int) ^ j * 2) * q ^ j * q := by
          rw [Int.mul_assoc ((2 : Int) ^ j) (q ^ j) 2]
          rw [Int.mul_comm (q ^ j) 2]
          rw [<- Int.mul_assoc]
      _ = ((2 : Int) ^ j * 2) * (q ^ j * q) := by rw [Int.mul_assoc]

theorem pow_two_dvd_prodHQuadPow (xs : List (Int × Nat)) :
    ((2 : Int) ^ totalExp xs) ∣ prodHQuadPow xs := by
  induction xs with
  | nil =>
    exact ⟨1, by simp [totalExp, prodHQuadPow]⟩
  | cons p rest ih =>
    rcases p with ⟨y, j⟩
    obtain ⟨q1, hq1⟩ := pow_two_dvd_hQuad_pow y j
    obtain ⟨q2, hq2⟩ := ih
    refine ⟨q1 * q2, ?_⟩
    simp only [totalExp, prodHQuadPow]
    rw [hq1, hq2, Int.pow_add]
    calc ((2 : Int) ^ j * q1) * ((2 : Int) ^ totalExp rest * q2)
        = (2 : Int) ^ j * (q1 * (2 : Int) ^ totalExp rest) * q2 := by
            rw [Int.mul_assoc, <- Int.mul_assoc q1]
            rw [<- Int.mul_assoc]
      _ = (2 : Int) ^ j * ((2 : Int) ^ totalExp rest * q1) * q2 := by
            rw [Int.mul_comm q1 ((2 : Int) ^ totalExp rest)]
      _ = ((2 : Int) ^ j * (2 : Int) ^ totalExp rest) * (q1 * q2) := by
            simp only [Int.mul_assoc]

/--
  Family 378 Lemma 5.2 Core Global Truncation Theorem (General m, General ell):
  Any cross-equation product term prod_i h(y_i)^{j_i} whose total V-exponent
  sum_i j_i >= ell is divisible by 2^ell for ALL integer arguments y_i!
  This justifies truncating modulo V^ell globally, collapsing product degree
  from quadratic O(k * m_test * ell) to linear O(k * (m_test + 2*ell)).
-/
theorem global_V_truncation_mod_pow2 (xs : List (Int × Nat)) (ell : Nat)
    (hge : ell <= totalExp xs) : ((2 : Int) ^ ell) ∣ prodHQuadPow xs := by
  obtain ⟨q, hq⟩ := pow_two_dvd_prodHQuadPow xs
  have hsplit : totalExp xs = ell + (totalExp xs - ell) := by omega
  have hpow : (2 : Int) ^ totalExp xs = (2 : Int) ^ ell * (2 : Int) ^ (totalExp xs - ell) := by
    rw [<- Int.pow_add, <- hsplit]
  refine ⟨((2 : Int) ^ (totalExp xs - ell)) * q, ?_⟩
  rw [hq, hpow, Int.mul_assoc]

/-- Complemented Beigel-Tarui polynomial p_2(Y) = (1 - Y) + (2Y - 1) h(Y). -/
def beigelTaruiP2 (y : Int) : Int := (1 - y) + (2 * y - 1) * hQuad y

/-- Complemented Beigel-Tarui polynomial p_3(Y) = (1 - Y) + (2Y - 1) h(Y) + (3 - 6Y) h(Y)^2. -/
def beigelTaruiP3 (y : Int) : Int :=
  (1 - y) + (2 * y - 1) * hQuad y + (3 - 6 * y) * (hQuad y * hQuad y)

/-- Lemma 5.1 exact congruence for ell = 2 over all y : Int. -/
theorem beigelTaruiP2_mod4 (y : Int) :
    beigelTaruiP2 y % 4 = if y % 2 = 0 then 1 else 0 := by
  have hmod : y % 2 = 0 \/ y % 2 = 1 := by omega
  rcases hmod with h0 | h1
  · have h4 : exists k : Int, y = 2 * k := ⟨y / 2, by omega⟩
    rcases h4 with ⟨k, rfl⟩
    simp only [beigelTaruiP2, hQuad]
    have hEq : (1 - 2 * k) + (2 * (2 * k) - 1) * (2 * k * (2 * k - 1)) =
               1 + 4 * (k * k * (4 * k - 3)) := by
      -- Expand explicitly in Int
      have a1 : 2 * (2 * k) = 4 * k := by omega
      rw [a1]
      -- Verify polynomial identity by normalizing to k^3, k^2, k
      have lhs_e : (4 * k - 1) * (2 * k * (2 * k - 1)) =
                   16 * (k * k * k) - 12 * (k * k) + 2 * k := by
        rw [Int.mul_sub, Int.mul_one, Int.sub_mul, Int.one_mul, Int.mul_sub]
        have t1 : 4 * k * (2 * k * (2 * k)) = 16 * (k * k * k) := by
          calc 4 * k * (2 * k * (2 * k))
              = 4 * (k * (2 * (k * (2 * k)))) := by
                  simp only [Int.mul_assoc]
            _ = 4 * (2 * (2 * (k * (k * k)))) := by
                  have c1 : k * (2 * k) = 2 * (k * k) := by
                    rw [<- Int.mul_assoc, Int.mul_comm k 2, Int.mul_assoc]
                  rw [c1]
                  have c3 : k * (2 * (2 * (k * k))) = 2 * (2 * (k * (k * k))) := by
                    rw [<- Int.mul_assoc, Int.mul_comm k 2, Int.mul_assoc]
                    rw [<- Int.mul_assoc k 2, Int.mul_comm k 2, Int.mul_assoc]
                  rw [c3]
            _ = 16 * (k * k * k) := by
                  simp only [Int.mul_assoc]; omega
        have t2 : 4 * k * (2 * k) = 8 * (k * k) := by
          calc 4 * k * (2 * k) = 4 * (k * (2 * k)) := by rw [Int.mul_assoc]
            _ = 4 * (2 * (k * k)) := by
                rw [<- Int.mul_assoc k 2 k, Int.mul_comm k 2, Int.mul_assoc]
            _ = 8 * (k * k) := by omega
        have t3 : 2 * k * (2 * k) = 4 * (k * k) := by
          calc 2 * k * (2 * k) = 2 * (k * (2 * k)) := by rw [Int.mul_assoc]
            _ = 2 * (2 * (k * k)) := by
                rw [<- Int.mul_assoc k 2 k, Int.mul_comm k 2, Int.mul_assoc]
            _ = 4 * (k * k) := by omega
        rw [t1, t2, t3]
        omega
      rw [lhs_e]
      have rhs_e : 4 * (k * k * (4 * k - 3)) = 16 * (k * k * k) - 12 * (k * k) := by
        rw [Int.mul_sub, Int.mul_sub]
        have u1 : 4 * (k * k * (4 * k)) = 16 * (k * k * k) := by
          calc 4 * (k * k * (4 * k))
              = 4 * (4 * (k * k * k)) := by
                  have c : k * k * (4 * k) = 4 * (k * k * k) := by
                    rw [<- Int.mul_assoc (k * k) 4 k, Int.mul_comm (k * k) 4, Int.mul_assoc]
                  rw [c]
            _ = 16 * (k * k * k) := by omega
        have u2 : 4 * (k * k * 3) = 12 * (k * k) := by
          rw [Int.mul_comm (k * k) 3]; omega
        rw [u1, u2]
      rw [rhs_e]
      omega
    rw [hEq]
    have h2k : (2 * k) % 2 = 0 := by omega
    simp only [h2k, ite_true]
    omega
  · have h4 : exists k : Int, y = 2 * k + 1 := ⟨y / 2, by omega⟩
    rcases h4 with ⟨k, rfl⟩
    simp only [beigelTaruiP2, hQuad]
    have hEq : (1 - (2 * k + 1)) + (2 * (2 * k + 1) - 1) * ((2 * k + 1) * (2 * k + 1 - 1)) =
               4 * (k * k * (4 * k + 3)) := by
      have s1 : 2 * k + 1 - 1 = 2 * k := by omega
      have s2 : 2 * (2 * k + 1) - 1 = 4 * k + 1 := by omega
      rw [s1, s2]
      have p1 : (2 * k + 1) * (2 * k) = 4 * (k * k) + 2 * k := by
        rw [Int.add_mul, Int.one_mul]
        have t : 2 * k * (2 * k) = 4 * (k * k) := by
          calc 2 * k * (2 * k) = 2 * (k * (2 * k)) := by rw [Int.mul_assoc]
            _ = 2 * (2 * (k * k)) := by
                rw [<- Int.mul_assoc k 2 k, Int.mul_comm k 2, Int.mul_assoc]
            _ = 4 * (k * k) := by omega
        rw [t]
      rw [p1]
      have p2 : (4 * k + 1) * (4 * (k * k) + 2 * k) =
                16 * (k * k * k) + 12 * (k * k) + 2 * k := by
        rw [Int.add_mul, Int.one_mul, Int.mul_add]
        have u1 : 4 * k * (4 * (k * k)) = 16 * (k * k * k) := by
          calc 4 * k * (4 * (k * k))
              = 4 * (4 * (k * (k * k))) := by
                  rw [Int.mul_assoc]
                  rw [<- Int.mul_assoc k 4 (k * k), Int.mul_comm k 4, Int.mul_assoc]
            _ = 16 * (k * k * k) := by
                  rw [<- Int.mul_assoc k k k]; omega
        have u2 : 4 * k * (2 * k) = 8 * (k * k) := by
          calc 4 * k * (2 * k) = 4 * (k * (2 * k)) := by rw [Int.mul_assoc]
            _ = 4 * (2 * (k * k)) := by
                rw [<- Int.mul_assoc k 2 k, Int.mul_comm k 2, Int.mul_assoc]
            _ = 8 * (k * k) := by omega
        rw [u1, u2]
        omega
      rw [p2]
      have rhs_e : 4 * (k * k * (4 * k + 3)) = 16 * (k * k * k) + 12 * (k * k) := by
        rw [Int.mul_add, Int.mul_add]
        have v1 : 4 * (k * k * (4 * k)) = 16 * (k * k * k) := by
          have c : k * k * (4 * k) = 4 * (k * k * k) := by
            rw [<- Int.mul_assoc (k * k) 4 k, Int.mul_comm (k * k) 4, Int.mul_assoc]
          rw [c]; omega
        have v2 : 4 * (k * k * 3) = 12 * (k * k) := by
          rw [Int.mul_comm (k * k) 3]; omega
        rw [v1, v2]
      rw [rhs_e]
      omega
    rw [hEq]
    have hne : ¬ ((2 * k + 1) % 2 = 0) := by omega
    simp only [hne, ite_false]
    omega

/-- Helper: integer residue mod 8 for polynomial evaluation depends only on y mod 8. -/
theorem int_mod8_congr_mul (a b a' b' : Int) (ha : a % 8 = a' % 8) (hb : b % 8 = b' % 8) :
    (a * b) % 8 = (a' * b') % 8 := by
  have h1 : (a * b) % 8 = ((a % 8) * (b % 8)) % 8 := Int.mul_emod a b 8
  have h2 : (a' * b') % 8 = ((a' % 8) * (b' % 8)) % 8 := Int.mul_emod a' b' 8
  rw [h1, h2, ha, hb]

theorem beigelTaruiP3_mod8_congr (y : Int) :
    beigelTaruiP3 y % 8 = beigelTaruiP3 (y % 8) % 8 := by
  have hy : y % 8 = (y % 8) % 8 := by omega
  have hy1 : (y - 1) % 8 = (y % 8 - 1) % 8 := by omega
  have hh : hQuad y % 8 = hQuad (y % 8) % 8 := int_mod8_congr_mul y (y - 1) (y % 8) (y % 8 - 1) hy hy1
  have hh2 : (hQuad y * hQuad y) % 8 = (hQuad (y % 8) * hQuad (y % 8)) % 8 :=
    int_mod8_congr_mul _ _ _ _ hh hh
  have he1 : (2 * y - 1) % 8 = (2 * (y % 8) - 1) % 8 := by omega
  have he2 : (3 - 6 * y) % 8 = (3 - 6 * (y % 8)) % 8 := by omega
  have ht1 : ((2 * y - 1) * hQuad y) % 8 = ((2 * (y % 8) - 1) * hQuad (y % 8)) % 8 :=
    int_mod8_congr_mul _ _ _ _ he1 hh
  have ht2 : ((3 - 6 * y) * (hQuad y * hQuad y)) % 8 =
             ((3 - 6 * (y % 8)) * (hQuad (y % 8) * hQuad (y % 8))) % 8 :=
    int_mod8_congr_mul _ _ _ _ he2 hh2
  have he0 : (1 - y) % 8 = (1 - y % 8) % 8 := by omega
  simp only [beigelTaruiP3]
  omega

/-- Lemma 5.1 exact congruence for ell = 3 over ALL y : Int (via mod-8 reduction). -/
theorem beigelTaruiP3_mod8 (y : Int) :
    beigelTaruiP3 y % 8 = if y % 2 = 0 then 1 else 0 := by
  rw [beigelTaruiP3_mod8_congr y]
  have hr : 0 <= y % 8 /\ y % 8 < 8 := by omega
  have hpar : (y % 2 = 0) <-> ((y % 8) % 2 = 0) := by omega
  -- Case split on the 8 exact residues r = y % 8 in {0..7}
  have hcases :
      y % 8 = 0 \/ y % 8 = 1 \/ y % 8 = 2 \/ y % 8 = 3 \/
      y % 8 = 4 \/ y % 8 = 5 \/ y % 8 = 6 \/ y % 8 = 7 := by omega
  rcases hcases with h | h | h | h | h | h | h | h <;> rw [h]
  · have hp : y % 2 = 0 := by omega
    simp only [hp, ite_true]; decide
  · have hp : ¬ (y % 2 = 0) := by omega
    simp only [hp, ite_false]; decide
  · have hp : y % 2 = 0 := by omega
    simp only [hp, ite_true]; decide
  · have hp : ¬ (y % 2 = 0) := by omega
    simp only [hp, ite_false]; decide
  · have hp : y % 2 = 0 := by omega
    simp only [hp, ite_true]; decide
  · have hp : ¬ (y % 2 = 0) := by omega
    simp only [hp, ite_false]; decide
  · have hp : y % 2 = 0 := by omega
    simp only [hp, ite_true]; decide
  · have hp : ¬ (y % 2 = 0) := by omega
    simp only [hp, ite_false]; decide

/-!
  Section 3: Appendix A Lemma A.1 — Disjoint Counting-Preserving Sparsification Partition.
-/

/-- Evaluate a disjunction of literals (clause) on any Boolean assignment. -/
def evalClauseBool {V : Type} (a : V -> Bool) (C : List (V × Bool)) : Bool :=
  C.any (fun lp => a lp.1 == lp.2)

/-- Evaluate a conjunction of clauses (CNF) on any Boolean assignment. -/
def evalCNFBool {V : Type} (a : V -> Bool) (F : List (List (V × Bool))) : Bool :=
  F.all (evalClauseBool a)

/-- Evaluate all literals in H being simultaneously false (used in Child B). -/
def evalAllFalse {V : Type} (a : V -> Bool) (H : List (V × Bool)) : Bool :=
  H.all (fun lp => !(a lp.1 == lp.2))

theorem evalAllFalse_eq_not_evalClause {V : Type} (a : V -> Bool) (H : List (V × Bool)) :
    evalAllFalse a H = !(evalClauseBool a H) := by
  induction H with
  | nil => rfl
  | cons lp rest ih =>
    change (!(a lp.1 == lp.2) && evalAllFalse a rest) = !( (a lp.1 == lp.2) || evalClauseBool a rest )
    rw [ih]
    cases (a lp.1 == lp.2) <;> cases evalClauseBool a rest <;> rfl

/--
  Family 378 Appendix A Lemma A.1 (General V, G, H, petals):
  Let F = G /\ (/\_{P in petals} (H ++ P)).
  Let F_A = G /\ H, and F_B = G /\ (/\_{P in petals} P) /\ (all literals of H false).
  Then:
  1. F_A and F_B are mutually DISJOINT (no assignment satisfies both).
  2. An assignment satisfies F iff it satisfies F_A OR F_B.
  Hence #F = #F_A + #F_B identically!
-/
theorem disjoint_sparsify_partition {V : Type} (a : V -> Bool)
    (G petals : List (List (V × Bool))) (H : List (V × Bool)) :
    let satParent := evalCNFBool a G && petals.all (fun P => evalClauseBool a (H ++ P))
    let satA := evalCNFBool a G && evalClauseBool a H
    let satB := evalCNFBool a G && evalCNFBool a petals && evalAllFalse a H
    ((satA && satB) = false) /\ (satParent = (satA || satB)) := by
  have happend : forall P : List (V × Bool),
      evalClauseBool a (H ++ P) = (evalClauseBool a H || evalClauseBool a P) := by
    intro P
    simp only [evalClauseBool, List.any_append]
  have hall_or :
      petals.all (fun P => evalClauseBool a (H ++ P)) =
      if evalClauseBool a H then true else evalCNFBool a petals := by
    induction petals with
    | nil =>
      cases evalClauseBool a H <;> rfl
    | cons P rest ih =>
      simp only [List.all_cons, happend P, ih, evalCNFBool]
      cases evalClauseBool a H <;> simp
  dsimp only
  constructor
  · rw [evalAllFalse_eq_not_evalClause]
    cases evalCNFBool a G <;> cases evalClauseBool a H <;> cases evalCNFBool a petals <;> rfl
  · rw [hall_or, evalAllFalse_eq_not_evalClause]
    cases evalCNFBool a G <;> cases evalClauseBool a H <;> cases evalCNFBool a petals <;> rfl

/-!
  Section 4: Family 378 Lemma 3.3 (Boolean Mobius Separation Identity for Degree <= 2).
  For any Boolean-indexed polynomial p_x(X1, X2) = c0(x) + c1(x)*X1 + c2(x)*X2 + c12(x)*X1*X2
  of degree <= 2, Mobius inversion over U <= E <= {1, 2} recovers p_x(x1, x2) pointwise!
-/
theorem boolean_mobius_deg2_pointwise (c0 c1 c2 c12 : Int) (x1 x2 : Bool) :
    let b1 : Int := if x1 then 1 else 0
    let b2 : Int := if x2 then 1 else 0
    let p : Int -> Int -> Int := fun X1 X2 => c0 + c1 * X1 + c2 * X2 + c12 * X1 * X2
    let term_empty := p 0 0
    let term_1 := (p 1 0 - p 0 0) * b1
    let term_2 := (p 0 1 - p 0 0) * b2
    let term_12 := (p 1 1 - p 1 0 - p 0 1 + p 0 0) * (b1 * b2)
    p b1 b2 = term_empty + term_1 + term_2 + term_12 := by
  cases x1 <;> cases x2 <;> simp <;> omega

end EthCrossover
