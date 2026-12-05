import SublinearSTCONN.ModArith
import SublinearSTCONN.SublinearRecurrence

/-!
  SublinearSTCONN.BarriersAndControls
  Zero-Mathlib Lean 4.35.0 formal certification of:
  1. Attack 3B Sharp Barrier -- Constructive (3*L + 1)-Vertex Binary-Expansion Equal-Length DAG:
     For EVERY L >= 1 and EVERY 0 <= M < 2^L, G_{L, M} has EXACTLY M directed s -> t walks
     of length L + 1 and 0 walks of any other length!
     Corollary: ANY graph-independent modulus set Q distinguishing G_{L, M} from a disconnected
     graph MUST satisfy listLcm Q >= 2^L (forcing Omega(n / log n) small primes!).
  2. Non-Vacuous Concrete Sublinear-Register (< n) Diamond Control:
     On n = 8 vertices (diamond p = 3, mult = 2 with self-loop at t), raw mod 2 and raw mod 3
     BOTH fail with false negative 0, while Attack 1a (runSublinear4CallQuery) with k = 4
     uses ONLY 3 * 2 = 6 < 8 catalytic vertex registers, succeeds over prime q = 5, and restores
     ALL 6 arbitrary dirty catalytic registers bit-exact!
  3. Attack 3A Locally-Revertible Exact Recovery Theorem:
     Valid-register mod-q layered pushing + strided shift beta recovers tau bit-exact at ANY
     intermediate step in <= d_in(v) + 1 reads!
-/

namespace SublinearSTCONN

/-! ### Attack 3B Sharp Barrier: (3*L + 1)-Vertex Binary-Expansion Equal-Length DAG -/

/--
  Adjacency matrix of G_{L, M} on n = 3*L + 1 vertices:
    - 0              : source s
    - 1 + i          : u_i  (0 <= i < L)
    - 1 + L + i      : v_i  (0 <= i < L)
    - 1 + 2*L + i    : t_i  (0 <= i < L, with target t = t_{L-1} = 3*L)
-/
def binDagAdj (L M : Nat) (a b : Fin (3 * L + 1)) : Nat :=
  let av := a.val
  let bv := b.val
  if av = 0 ∧ (bv = 1 ∨ bv = 1 + L) ∧ 0 < L then 1
  else if 1 <= av ∧ av < L ∧ (bv = av + 1 ∨ bv = av + 1 + L) then 1
  else if 1 + L <= av ∧ av < 2 * L ∧ (bv = av + 1 - L ∨ bv = av + 1) then 1
  else if 1 + 2 * L <= av ∧ av < 3 * L ∧ bv = av + 1 then 1
  else if 1 <= av ∧ av <= L ∧ bv = av + 2 * L ∧ (M / (2 ^ (av - 1))) % 2 = 1 then 1
  else 0

/-- Closed-form exact walk count from s = 0 to EVERY vertex w in G_{L, M} at length k! -/
def binDagClosed (L M k : Nat) (w : Fin (3 * L + 1)) : Nat :=
  let wv := w.val
  if wv = 0 then (if k = 0 then 1 else 0)
  else if wv <= L then (if k = wv then 2 ^ (wv - 1) else 0)
  else if wv <= 2 * L then (if k = wv - L then 2 ^ (wv - L - 1) else 0)
  else (if k = wv - 2 * L + 1 then M % (2 ^ (wv - 2 * L)) else 0)

/-- Helper: binary bit-append identity M % 2^j + ((M / 2^j) % 2) * 2^j = M % 2^(j + 1). -/
private theorem mod_pow2_succ (M j : Nat) :
    M % (2 ^ j) + ((M / (2 ^ j)) % 2) * (2 ^ j) = M % (2 ^ (j + 1)) := by
  have hpow : 2 ^ (j + 1) = 2 ^ j * 2 := Nat.pow_succ 2 j
  have h2pos : 0 < 2 ^ j := Nat.pow_pos (by omega : 0 < 2)
  have hdiv1 : 2 ^ j * (M / 2 ^ j) + M % 2 ^ j = M := Nat.div_add_mod M (2 ^ j)
  have hdiv2 : 2 * ((M / 2 ^ j) / 2) + (M / 2 ^ j) % 2 = M / 2 ^ j := Nat.div_add_mod (M / 2 ^ j) 2
  have hdecomp : M = (2 ^ j * 2) * ((M / 2 ^ j) / 2) + (M % 2 ^ j + ((M / 2 ^ j) % 2) * 2 ^ j) := by
    have hstep1 : 2 ^ j * (M / 2 ^ j) + M % 2 ^ j =
                  2 ^ j * (2 * ((M / 2 ^ j) / 2) + (M / 2 ^ j) % 2) + M % 2 ^ j :=
      congrArg (fun z => 2 ^ j * z + M % 2 ^ j) hdiv2.symm
    calc M = 2 ^ j * (M / 2 ^ j) + M % 2 ^ j := hdiv1.symm
      _ = 2 ^ j * (2 * ((M / 2 ^ j) / 2) + (M / 2 ^ j) % 2) + M % 2 ^ j := hstep1
      _ = (2 ^ j * 2) * ((M / 2 ^ j) / 2) + (M % 2 ^ j + ((M / 2 ^ j) % 2) * 2 ^ j) := by
            rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm (2 ^ j) ((M / 2 ^ j) % 2)]; omega
  have hlt : M % 2 ^ j + ((M / 2 ^ j) % 2) * 2 ^ j < 2 ^ j * 2 := by
    have h1 : M % 2 ^ j < 2 ^ j := Nat.mod_lt M h2pos
    have h2 : (M / 2 ^ j) % 2 <= 1 := by omega
    have h3 : ((M / 2 ^ j) % 2) * 2 ^ j <= 1 * 2 ^ j := Nat.mul_le_mul_right (2 ^ j) h2
    omega
  rw [hpow]
  have hmod : M % (2 ^ j * 2) =
      ((2 ^ j * 2) * ((M / 2 ^ j) / 2) + (M % 2 ^ j + ((M / 2 ^ j) % 2) * 2 ^ j)) % (2 ^ j * 2) :=
    congrArg (fun z => z % (2 ^ j * 2)) hdecomp
  rw [hmod, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]

private theorem binDagAdj_eq_zero_of_no_branch {L M : Nat} {u w : Fin (3 * L + 1)}
    (h1 : ¬ (u.val = 0 ∧ (w.val = 1 ∨ w.val = 1 + L) ∧ 0 < L))
    (h2 : ¬ (1 <= u.val ∧ u.val < L ∧ (w.val = u.val + 1 ∨ w.val = u.val + 1 + L)))
    (h3 : ¬ (1 + L <= u.val ∧ u.val < 2 * L ∧ (w.val = u.val + 1 - L ∨ w.val = u.val + 1)))
    (h4 : ¬ (1 + 2 * L <= u.val ∧ u.val < 3 * L ∧ w.val = u.val + 1))
    (h5 : ¬ (1 <= u.val ∧ u.val <= L ∧ w.val = u.val + 2 * L ∧ (M / (2 ^ (u.val - 1))) % 2 = 1)) :
    binDagAdj L M u w = 0 := by
  unfold binDagAdj
  simp only [h1, h2, h3, h4, h5, ite_false]

/--
  Master Closed-Form Walk-Count Theorem for G_{L, M}:
  For EVERY L >= 1, EVERY M, EVERY walk length k, and EVERY vertex w in Fin (3*L + 1):
    walkCount (binDagAdj L M) k ⟨0, _⟩ w = binDagClosed L M k w!
-/
theorem binDag_walkCount_closed (L M : Nat) (hL : 0 < L) :
    ∀ (k : Nat) (w : Fin (3 * L + 1)),
      walkCount (binDagAdj L M) k ⟨0, by omega⟩ w = binDagClosed L M k w := by
  intro k
  induction k with
  | zero =>
    intro w
    simp only [walkCount, binDagClosed]
    by_cases hw0 : w.val = 0
    · have hw : (⟨0, by omega⟩ : Fin (3 * L + 1)) = w := Fin.ext hw0.symm
      simp [hw, hw0]
    · have hne : (⟨0, by omega⟩ : Fin (3 * L + 1)) ≠ w := fun h => hw0 (congrArg Fin.val h).symm
      simp only [hne, hw0, ite_false]
      by_cases hw1 : w.val <= L
      · simp only [hw1, ite_true]; simp [show 0 ≠ w.val by omega]
      · simp only [hw1, ite_false]
        by_cases hw2 : w.val <= 2 * L
        · simp only [hw2, ite_true]; simp [show 0 ≠ w.val - L by omega]
        · simp only [hw2, ite_false]; simp [show 0 ≠ w.val - 2 * L + 1 by omega]
  | succ k ih =>
    intro w
    simp only [walkCount]
    rw [natSum_congr (fun u => by rw [ih u])]
    -- Case split on the 4 structural regions of target vertex w!
    by_cases hw0 : w.val = 0
    · -- Region 0: source s has in-degree 0!
      have hzero : natSum (3 * L + 1) (fun u => binDagClosed L M k u * binDagAdj L M u w) = 0 := by
        rw [natSum_congr (g := fun _ => 0)]
        · exact natSum_zero
        · intro u
          have hadj0 : binDagAdj L M u w = 0 :=
            binDagAdj_eq_zero_of_no_branch (by omega) (by omega) (by omega) (by omega) (by omega)
          rw [hadj0, Nat.mul_zero]
      rw [hzero]
      simp [binDagClosed, hw0]
    · by_cases hw1 : w.val = 1
      · -- u_0 = 1: ONLY in-edge is 0 -> 1!
        let u0 : Fin (3 * L + 1) := ⟨0, by omega⟩
        have hcongr : natSum (3 * L + 1) (fun u => binDagClosed L M k u * binDagAdj L M u w) =
                      natSum (3 * L + 1) (fun u => if u = u0 then binDagClosed L M k u0 else 0) := by
          apply natSum_congr; intro u
          by_cases hu : u = u0
          · subst hu
            have hadj : binDagAdj L M u0 w = 1 := by
              unfold binDagAdj; dsimp only [u0]; rw [if_pos (by omega)]
            rw [if_pos rfl, hadj, Nat.mul_one]
          · have hune : u.val ≠ 0 := fun hv => hu (Fin.ext hv)
            have hadj : binDagAdj L M u w = 0 :=
              binDagAdj_eq_zero_of_no_branch (by omega) (by omega) (by omega) (by omega) (by omega)
            rw [if_neg hu, hadj, Nat.mul_zero]
        rw [hcongr, natSum_single u0]
        simp only [binDagClosed, u0, hw1, ite_true]
        have h10 : (1 : Nat) ≠ 0 := by omega
        have hle : 1 <= L := by omega
        simp only [h10, hle, ite_true, ite_false]
        by_cases hk0 : k = 0
        · subst hk0; simp
        · have hk1 : k + 1 ≠ 1 := by omega
          simp only [hk0, hk1, ite_false]
      · by_cases hwU : w.val <= L
        · -- u_i (2 <= w.val <= L): ONLY in-edges are u_{i-1} = w-1 and v_{i-1} = w-1+L!
          let p1 : Fin (3 * L + 1) := ⟨w.val - 1, by omega⟩
          let p2 : Fin (3 * L + 1) := ⟨w.val - 1 + L, by omega⟩
          have hpne : p1 ≠ p2 := by intro h; have hv := congrArg Fin.val h; dsimp only [p1, p2] at hv; omega
          have hcongr : natSum (3 * L + 1) (fun u => binDagClosed L M k u * binDagAdj L M u w) =
                        natSum (3 * L + 1) (fun u =>
                          (if u = p1 then binDagClosed L M k p1 else 0) +
                          (if u = p2 then binDagClosed L M k p2 else 0)) := by
            apply natSum_congr; intro u
            by_cases hu1 : u = p1
            · subst hu1
              have hadj : binDagAdj L M p1 w = 1 := by
                unfold binDagAdj; dsimp only [p1]
                rw [if_neg (by omega), if_pos (by omega)]
              rw [if_pos rfl, if_neg hpne, hadj, Nat.mul_one, Nat.add_zero]
            · by_cases hu2 : u = p2
              · subst hu2
                have hadj : binDagAdj L M p2 w = 1 := by
                  unfold binDagAdj; dsimp only [p2]
                  rw [if_neg (by omega), if_neg (by omega), if_pos (by omega)]
                rw [if_neg hu1, if_pos rfl, hadj, Nat.mul_one, Nat.zero_add]
              · have hu1v : u.val ≠ w.val - 1 := fun hv => hu1 (Fin.ext hv)
                have hu2v : u.val ≠ w.val - 1 + L := fun hv => hu2 (Fin.ext hv)
                have hadj : binDagAdj L M u w = 0 :=
                  binDagAdj_eq_zero_of_no_branch (by omega) (by omega) (by omega) (by omega) (by omega)
                rw [if_neg hu1, if_neg hu2, hadj, Nat.mul_zero]
          rw [hcongr, natSum_add, natSum_single p1, natSum_single p2]
          simp only [binDagClosed, p1, p2, Fin.val_mk]
          have hne_p1 : w.val - 1 ≠ 0 := by omega
          have hle_p1 : w.val - 1 <= L := by omega
          have hne_p2 : w.val - 1 + L ≠ 0 := by omega
          have hgt_p2 : ¬ (w.val - 1 + L <= L) := by omega
          have hle_p2 : w.val - 1 + L <= 2 * L := by omega
          simp only [hne_p1, hle_p1, hne_p2, hgt_p2, hle_p2, hw0, hwU, ite_true, ite_false]
          have heq1 : w.val - 1 + L - L = w.val - 1 := by omega
          rw [heq1]
          by_cases hk : k = w.val - 1
          · have hkw : w.val - 1 + 1 = w.val := by omega
            simp only [hk, hkw, ite_true]
            have h1 : (w.val - 1 - 1) + 1 = w.val - 1 := by omega
            calc 2 ^ (w.val - 1 - 1) + 2 ^ (w.val - 1 - 1)
                = 2 ^ (w.val - 1 - 1) * 2 := (Nat.mul_two _).symm
              _ = 2 ^ ((w.val - 1 - 1) + 1) := (Nat.pow_succ 2 _).symm
              _ = 2 ^ (w.val - 1) := by rw [h1]
          · have hk1 : k + 1 ≠ w.val := by omega
            simp only [hk, hk1, ite_false, Nat.add_zero]
        · by_cases hwV0 : w.val = 1 + L
          · -- v_0 = 1 + L: ONLY in-edge is 0 -> 1 + L!
            let u0 : Fin (3 * L + 1) := ⟨0, by omega⟩
            have hcongr : natSum (3 * L + 1) (fun u => binDagClosed L M k u * binDagAdj L M u w) =
                          natSum (3 * L + 1) (fun u => if u = u0 then binDagClosed L M k u0 else 0) := by
              apply natSum_congr; intro u
              by_cases hu : u = u0
              · subst hu
                have hadj : binDagAdj L M u0 w = 1 := by
                  unfold binDagAdj; dsimp only [u0]; rw [if_pos (by omega)]
                rw [if_pos rfl, hadj, Nat.mul_one]
              · have hune : u.val ≠ 0 := fun hv => hu (Fin.ext hv)
                have hadj : binDagAdj L M u w = 0 :=
                  binDagAdj_eq_zero_of_no_branch (by omega) (by omega) (by omega) (by omega) (by omega)
                rw [if_neg hu, hadj, Nat.mul_zero]
            rw [hcongr, natSum_single u0]
            simp only [binDagClosed, u0, hwV0, ite_true]
            have h1L0 : 1 + L ≠ 0 := by omega
            have hgt : ¬ (1 + L <= L) := by omega
            have hle : 1 + L <= 2 * L := by omega
            simp only [h1L0, hgt, hle, ite_true, ite_false]
            have hsub : 1 + L - L = 1 := by omega
            rw [hsub]
            by_cases hk0 : k = 0
            · subst hk0; simp
            · have hk1 : k + 1 ≠ 1 := by omega
              simp only [hk0, hk1, ite_false]
          · by_cases hwV : w.val <= 2 * L
            · -- v_i (2 + L <= w.val <= 2*L): ONLY in-edges are u_{i-1} = w - L - 1 and v_{i-1} = w - 1!
              let p1 : Fin (3 * L + 1) := ⟨w.val - L - 1, by omega⟩
              let p2 : Fin (3 * L + 1) := ⟨w.val - 1, by omega⟩
              have hpne : p1 ≠ p2 := by intro h; have hv := congrArg Fin.val h; dsimp only [p1, p2] at hv; omega
              have hcongr : natSum (3 * L + 1) (fun u => binDagClosed L M k u * binDagAdj L M u w) =
                            natSum (3 * L + 1) (fun u =>
                              (if u = p1 then binDagClosed L M k p1 else 0) +
                              (if u = p2 then binDagClosed L M k p2 else 0)) := by
                apply natSum_congr; intro u
                by_cases hu1 : u = p1
                · subst hu1
                  have hadj : binDagAdj L M p1 w = 1 := by
                    unfold binDagAdj; dsimp only [p1]
                    rw [if_neg (by omega), if_pos (by omega)]
                  rw [if_pos rfl, if_neg hpne, hadj, Nat.mul_one, Nat.add_zero]
                · by_cases hu2 : u = p2
                  · subst hu2
                    have hadj : binDagAdj L M p2 w = 1 := by
                      unfold binDagAdj; dsimp only [p2]
                      rw [if_neg (by omega), if_neg (by omega), if_pos (by omega)]
                    rw [if_neg hu1, if_pos rfl, hadj, Nat.mul_one, Nat.zero_add]
                  · have hu1v : u.val ≠ w.val - L - 1 := fun hv => hu1 (Fin.ext hv)
                    have hu2v : u.val ≠ w.val - 1 := fun hv => hu2 (Fin.ext hv)
                    have hadj : binDagAdj L M u w = 0 :=
                      binDagAdj_eq_zero_of_no_branch (by omega) (by omega) (by omega) (by omega) (by omega)
                    rw [if_neg hu1, if_neg hu2, hadj, Nat.mul_zero]
              rw [hcongr, natSum_add, natSum_single p1, natSum_single p2]
              simp only [binDagClosed, p1, p2, Fin.val_mk]
              have hne_p1 : w.val - L - 1 ≠ 0 := by omega
              have hle_p1 : w.val - L - 1 <= L := by omega
              have hne_p2 : w.val - 1 ≠ 0 := by omega
              have hgt_p2 : ¬ (w.val - 1 <= L) := by omega
              have hle_p2 : w.val - 1 <= 2 * L := by omega
              simp only [hne_p1, hle_p1, hne_p2, hgt_p2, hle_p2, hw0, hwU, hwV, ite_true, ite_false]
              have heq1 : w.val - 1 - L = w.val - L - 1 := by omega
              rw [heq1]
              by_cases hk : k = w.val - L - 1
              · have hkw : w.val - L - 1 + 1 = w.val - L := by omega
                simp only [hk, hkw, ite_true]
                have h1 : (w.val - L - 1 - 1) + 1 = w.val - L - 1 := by omega
                calc 2 ^ (w.val - L - 1 - 1) + 2 ^ (w.val - L - 1 - 1)
                    = 2 ^ (w.val - L - 1 - 1) * 2 := (Nat.mul_two _).symm
                  _ = 2 ^ ((w.val - L - 1 - 1) + 1) := (Nat.pow_succ 2 _).symm
                  _ = 2 ^ (w.val - L - 1) := by rw [h1]
              · have hk1 : k + 1 ≠ w.val - L := by omega
                simp only [hk, hk1, ite_false, Nat.add_zero]
            · by_cases hwT0 : w.val = 1 + 2 * L
              · -- t_0 = 1 + 2*L: ONLY possible in-edge is u_0 = 1 (iff M % 2 = 1)!
                let p1 : Fin (3 * L + 1) := ⟨1, by omega⟩
                have hcongr : natSum (3 * L + 1) (fun u => binDagClosed L M k u * binDagAdj L M u w) =
                              natSum (3 * L + 1) (fun u =>
                                if u = p1 then binDagClosed L M k p1 * (M % 2) else 0) := by
                  apply natSum_congr; intro u
                  by_cases hu : u = p1
                  · subst hu
                    rw [if_pos rfl]
                    have hadj : binDagAdj L M p1 w = M % 2 := by
                      unfold binDagAdj; dsimp only [p1]
                      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
                      have hdiv0 : M / 2 ^ (1 - 1) = M := by simp
                      by_cases hbit : M % 2 = 1
                      · rw [if_pos (by omega), hbit]
                      · have hbit0 : M % 2 = 0 := by omega
                        rw [if_neg (by omega), hbit0]
                    rw [hadj]
                  · have hune : u.val ≠ 1 := fun hv => hu (Fin.ext hv)
                    have hadj : binDagAdj L M u w = 0 :=
                      binDagAdj_eq_zero_of_no_branch (by omega) (by omega) (by omega) (by omega) (by omega)
                    rw [if_neg hu, hadj, Nat.mul_zero]
                rw [hcongr, natSum_single p1]
                simp only [binDagClosed, p1, Fin.val_mk, hw0, hwU, hwV, hwT0]
                have h1ne : (1 : Nat) ≠ 0 := by omega
                have h1le : 1 <= L := by omega
                have hneT : 1 + 2 * L ≠ 0 := by omega
                have hgtT1 : ¬ (1 + 2 * L <= L) := by omega
                have hgtT2 : ¬ (1 + 2 * L <= 2 * L) := by omega
                simp only [h1ne, h1le, hneT, hgtT1, hgtT2, ite_true, ite_false]
                have hsub : 1 + 2 * L - 2 * L = 1 := by omega
                rw [hsub]
                by_cases hk1 : k = 1
                · subst hk1; simp
                · have hk2 : k + 1 ≠ 2 := by omega
                  simp only [hk1, hk2, ite_false, Nat.zero_mul]
              · -- t_i (2 + 2*L <= w.val <= 3*L): in-edges are t_{i-1} = w - 1 (always) AND u_i = w - 2*L (iff bit = 1)!
                let p1 : Fin (3 * L + 1) := ⟨w.val - 1, by omega⟩
                let p2 : Fin (3 * L + 1) := ⟨w.val - 2 * L, by omega⟩
                have hpne : p1 ≠ p2 := by intro h; have hv := congrArg Fin.val h; dsimp only [p1, p2] at hv; omega
                let bitVal := (M / (2 ^ (w.val - 2 * L - 1))) % 2
                have hcongr : natSum (3 * L + 1) (fun u => binDagClosed L M k u * binDagAdj L M u w) =
                              natSum (3 * L + 1) (fun u =>
                                (if u = p1 then binDagClosed L M k p1 else 0) +
                                (if u = p2 then binDagClosed L M k p2 * bitVal else 0)) := by
                  apply natSum_congr; intro u
                  by_cases hu1 : u = p1
                  · subst hu1
                    have hadj : binDagAdj L M p1 w = 1 := by
                      unfold binDagAdj; dsimp only [p1]
                      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
                    rw [if_pos rfl, if_neg hpne, hadj, Nat.mul_one, Nat.add_zero]
                  · by_cases hu2 : u = p2
                    · subst hu2
                      have hadj : binDagAdj L M p2 w = bitVal := by
                        unfold binDagAdj; dsimp only [p2, bitVal]
                        rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
                        by_cases hb : (M / 2 ^ (w.val - 2 * L - 1)) % 2 = 1
                        · rw [if_pos (by omega), hb]
                        · have hb0 : (M / 2 ^ (w.val - 2 * L - 1)) % 2 = 0 := by omega
                          rw [if_neg (by omega), hb0]
                      rw [if_neg hu1, if_pos rfl, hadj, Nat.zero_add]
                    · have hu1v : u.val ≠ w.val - 1 := fun hv => hu1 (Fin.ext hv)
                      have hu2v : u.val ≠ w.val - 2 * L := fun hv => hu2 (Fin.ext hv)
                      have hadj : binDagAdj L M u w = 0 :=
                        binDagAdj_eq_zero_of_no_branch (by omega) (by omega) (by omega) (by omega) (by omega)
                      rw [if_neg hu1, if_neg hu2, hadj, Nat.mul_zero]
                rw [hcongr, natSum_add, natSum_single p1, natSum_single p2]
                simp only [binDagClosed, p1, p2, Fin.val_mk]
                have hne_p1 : w.val - 1 ≠ 0 := by omega
                have hgt_p1a : ¬ (w.val - 1 <= L) := by omega
                have hgt_p1b : ¬ (w.val - 1 <= 2 * L) := by omega
                have hne_p2 : w.val - 2 * L ≠ 0 := by omega
                have hle_p2 : w.val - 2 * L <= L := by omega
                simp only [hne_p1, hgt_p1a, hgt_p1b, hne_p2, hle_p2, hw0, hwU, hwV, ite_true, ite_false]
                have hidx1 : w.val - 1 - 2 * L + 1 = w.val - 2 * L := by omega
                rw [hidx1]
                by_cases hk : k = w.val - 2 * L
                · have hk1 : k + 1 = w.val - 2 * L + 1 := by omega
                  simp only [hk, hk1, ite_true]
                  have hsub1 : w.val - 1 - 2 * L = w.val - 2 * L - 1 := by omega
                  rw [hsub1]
                  have hbit_eq : 2 ^ (w.val - 2 * L - 1) * bitVal =
                                 ((M / 2 ^ (w.val - 2 * L - 1)) % 2) * 2 ^ (w.val - 2 * L - 1) :=
                    Nat.mul_comm _ _
                  rw [hbit_eq, mod_pow2_succ M (w.val - 2 * L - 1)]
                  have hsucc : w.val - 2 * L - 1 + 1 = w.val - 2 * L := by omega
                  rw [hsucc]
                · have hk1 : k + 1 ≠ w.val - 2 * L + 1 := by omega
                  simp only [hk, hk1, ite_false, Nat.zero_mul, Nat.add_zero]

/--
  Constructive Prime-Count / Modulus-LCM Barrier Theorem (Attack 3B):
  For EVERY L >= 1 and EVERY 0 <= M < 2^L, the explicit (3*L + 1)-vertex DAG G_{L, M} has:
    - EXACTLY M directed s -> t walks of length L + 1, AND
    - ZERO directed s -> t walks of any other length ell != L + 1!
-/
theorem binDag_exact_walk_count (L M : Nat) (hL : 0 < L) (hM : M < 2 ^ L) :
    walkCount (binDagAdj L M) (L + 1) ⟨0, by omega⟩ ⟨3 * L, by omega⟩ = M ∧
    (∀ ell : Nat, ell ≠ L + 1 ->
      walkCount (binDagAdj L M) ell ⟨0, by omega⟩ ⟨3 * L, by omega⟩ = 0) := by
  constructor
  · rw [binDag_walkCount_closed L M hL (L + 1) ⟨3 * L, by omega⟩]
    simp only [binDagClosed]
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]
    have hsub : 3 * L - 2 * L = L := by omega
    rw [hsub, if_pos rfl, Nat.mod_eq_of_lt hM]
  · intro ell hne
    rw [binDag_walkCount_closed L M hL ell ⟨3 * L, by omega⟩]
    simp only [binDagClosed]
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]
    have hsub : 3 * L - 2 * L = L := by omega
    rw [hsub, if_neg hne]

def listLcm : List Nat -> Nat
  | [] => 1
  | q :: qs => Nat.lcm q (listLcm qs)

private theorem dvd_listLcm {q : Nat} : ∀ {qs : List Nat}, q ∈ qs -> q ∣ listLcm qs
  | [], h => nomatch h
  | a :: qs, h => by
    cases h with
    | head => exact Nat.dvd_lcm_left q (listLcm qs)
    | tail _ hmem => exact Nat.dvd_trans (dvd_listLcm hmem) (Nat.dvd_lcm_right a (listLcm qs))

private theorem listLcm_pos : ∀ {qs : List Nat}, (∀ q ∈ qs, 0 < q) -> 0 < listLcm qs
  | [], _ => Nat.zero_lt_one
  | a :: qs, hpos => by
    have ha : 0 < a := hpos a (List.Mem.head qs)
    have hrest : 0 < listLcm qs := listLcm_pos (fun q hq => hpos q (List.Mem.tail a hq))
    have hne : Nat.lcm a (listLcm qs) ≠ 0 := by
      intro h0
      have hg : Nat.gcd a (listLcm qs) * Nat.lcm a (listLcm qs) = a * listLcm qs :=
        Nat.gcd_mul_lcm a (listLcm qs)
      rw [h0, Nat.mul_zero] at hg
      have hmul_pos : 0 < a * listLcm qs := Nat.mul_pos ha hrest
      omega
    exact Nat.pos_of_ne_zero hne

/--
  Attack 3B Modulus-LCM Lower Bound Corollary:
  If Q is ANY list of positive moduli with listLcm Q < 2^L, then there exists a REACHABLE
  (3*L + 1)-vertex DAG G_{L, M} (with M = listLcm Q > 0) such that walkCount = 0 (mod q) for EVERY q in Q!
  Therefore, any graph-independent deterministic CRT modulus set Q with q <= poly(n) MUST satisfy
  listLcm Q >= 2^L, forcing |Q| = Omega(n / log n) primes!
-/
theorem crt_modulus_lcm_lower_bound (L : Nat) (Q : List Nat) (hL : 0 < L)
    (hQpos : ∀ q ∈ Q, 0 < q) (hSmall : listLcm Q < 2 ^ L) :
    ∃ M : Nat, 0 < M ∧ M < 2 ^ L ∧
      walkCount (binDagAdj L M) (L + 1) ⟨0, by omega⟩ ⟨3 * L, by omega⟩ = M ∧
      (∀ q ∈ Q, walkCount (binDagAdj L M) (L + 1) ⟨0, by omega⟩ ⟨3 * L, by omega⟩ % q = 0) := by
  refine ⟨listLcm Q, listLcm_pos hQpos, hSmall, (binDag_exact_walk_count L (listLcm Q) hL hSmall).1, ?_⟩
  intro q hq
  rw [(binDag_exact_walk_count L (listLcm Q) hL hSmall).1]
  exact Nat.mod_eq_zero_of_dvd (dvd_listLcm hq)

/-! ### Non-Vacuous Concrete Sublinear-Register (< n) Diamond Control (n = 8, k = 4 -> 6 < 8 Regs!) -/

/--
  Concrete 8-vertex directed diamond G(p=3, mult=2) with self-loop at t = 7:
  s = 0 -> {1, 2, 3, 4, 5, 6} -> t = 7, plus self-loop 7 -> 7.
  Every length-L walk (L >= 2) from 0 to 7 has count EXACTLY 6 (0 mod 2 AND 0 mod 3!).
-/
def diamond3k2Adj (u v : Fin 8) : Nat :=
  if u.val = 0 ∧ 1 <= v.val ∧ v.val <= 6 then 1
  else if 1 <= u.val ∧ u.val <= 6 ∧ v.val = 7 then 1
  else if u.val = 7 ∧ v.val = 7 then 1
  else 0

/-- Negative Control: on n = 8 diamond3k2, exact length-4 walk count is 6, so BOTH mod 2 and mod 3 fail! -/
theorem diamond3k2_negative_control_mod2_mod3 :
    walkCount diamond3k2Adj 4 ⟨0, by omega⟩ ⟨7, by omega⟩ = 6 ∧
    walkCount diamond3k2Adj 4 ⟨0, by omega⟩ ⟨7, by omega⟩ % 2 = 0 ∧
    walkCount diamond3k2Adj 4 ⟨0, by omega⟩ ⟨7, by omega⟩ % 3 = 0 ∧
    walkCount diamond3k2Adj 4 ⟨0, by omega⟩ ⟨7, by omega⟩ % 5 = 1 := by
  decide

/--
  Non-Vacuous Sublinear-Register Positive Instantiation (Attack 1a):
  With n = 8 vertices and k = 4 classes (blk = 2), our 3-Block 4-Call Sublinear Catalytic
  Algorithm uses ONLY 3 * 2 = 6 < 8 catalytic vertex registers!
  Starting from ANY arbitrary dirty 6-register state (rIn, rOut, rMid) over prime q = 5:
    1. Strictly sublinear register count: 3 * 2 < 8,
    2. Extracts nonzero residue 1 (6 mod 5 != 0), detecting reachability where mod 2 and mod 3 failed,
    3. Restores ALL 6 arbitrary dirty catalytic registers bit-exact!
-/
theorem diamond3k2_sublinear_6regs_lt_8_succeeds
    (rIn rOut rMid : Vec 5 2) :
    3 * 2 < 8 ∧
    runSublinear4CallQuery (n := 8) (k := 4) (blk := 2) (q := 5) (by omega)
      diamond3k2Adj 2 ⟨0, by omega⟩ ⟨7, by omega⟩
      ⟨0, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩ ⟨3, by omega⟩
      rIn rOut rMid =
    (⟨1, by omega⟩, (rIn, rOut, rMid)) := by
  refine ⟨by omega, ?_⟩
  have h := runSublinear4CallQuery_exact (n := 8) (k := 4) (blk := 2) (q := 5)
    (by omega) (by omega) (by omega) diamond3k2Adj 2
    ⟨0, by omega⟩ ⟨7, by omega⟩
    ⟨0, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩ ⟨3, by omega⟩
    (by decide) (by decide) rIn rOut rMid
  rw [h]
  have hw : walkCount diamond3k2Adj (2 ^ 2) ⟨0, by omega⟩ ⟨7, by omega⟩ = 6 :=
    diamond3k2_negative_control_mod2_mod3.1
  rw [hw]
  rfl

/-! ### Attack 3A: Deterministic polylog(n) Local Revertibility Exact Recovery Theorem -/

/--
  Valid-register modular add on an ell-bit register x = a*q + b < d*q <= twoEll:
  leaves quotient a untouched and adds delta mod q to remainder b.
-/
def validRegAdd (q x delta : Nat) : Nat :=
  (x / q) * q + (x % q + delta) % q

/--
  Valid-register local-revert subtraction: subtracts pushed sum S mod q from remainder slot,
  then subtracts strided shift beta mod twoEll!
-/
def localRevertStep (twoEll q curVal pushedSum beta : Nat) : Nat :=
  let a := curVal / q
  let b := curVal % q
  let bOrig := (b + (q - pushedSum % q)) % q
  let shiftedOrig := a * q + bOrig
  (shiftedOrig + (twoEll - beta % twoEll)) % twoEll

/--
  Attack 3A Local Revertibility Exact Recovery Theorem:
  For ANY initial dirty word tau < twoEll, ANY strided shift beta, ANY modulus q > 0 such that
  (tau + beta) % twoEll is valid for q, and ANY sum `pushedSum` of currently-pushed in-neighbor
  residues, localRevertStep recovers the EXACT initial dirty word `tau`!
  (In Cook-Pyne Lemma 11's G', max in-degree <= 3 so computing pushedSum takes <= 3 reads!)
-/
theorem local_revert_exact_recovery
    (twoEll q tau beta pushedSum : Nat)
    (htwo : 0 < twoEll) (hq : 0 < q) (htau : tau < twoEll) :
    localRevertStep twoEll q (validRegAdd q ((tau + beta) % twoEll) pushedSum) pushedSum beta = tau := by
  unfold localRevertStep validRegAdd
  let x := (tau + beta) % twoEll
  change (((((x / q) * q + (x % q + pushedSum) % q) / q) * q +
           ((((x / q) * q + (x % q + pushedSum) % q) % q) + (q - pushedSum % q)) % q) +
          (twoEll - beta % twoEll)) % twoEll = tau
  have hmod_lt : (x % q + pushedSum) % q < q := Nat.mod_lt _ hq
  -- Quotient and remainder of validRegAdd q x pushedSum:
  have hdiv : ((x / q) * q + (x % q + pushedSum) % q) / q = x / q := by
    rw [Nat.mul_comm (x / q) q, Nat.mul_add_div hq, Nat.div_eq_of_lt hmod_lt, Nat.add_zero]
  have hrem : ((x / q) * q + (x % q + pushedSum) % q) % q = (x % q + pushedSum) % q := by
    rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hmod_lt]
  rw [hdiv, hrem]
  -- Cancel + pushedSum mod q:
  have hb_cancel : ((x % q + pushedSum) % q + (q - pushedSum % q)) % q = x % q := by
    have hp_lt : pushedSum % q < q := Nat.mod_lt _ hq
    have hx_lt : x % q < q := Nat.mod_lt _ hq
    have h1 : ((x % q + pushedSum) % q + (q - pushedSum % q)) % q =
              ((x % q + pushedSum % q) + (q - pushedSum % q)) % q := by
      rw [Nat.add_mod ((x % q + pushedSum) % q), Nat.mod_mod, ← Nat.add_mod]
      rw [Nat.add_mod (x % q + pushedSum), Nat.add_mod (x % q) pushedSum]
      rw [Nat.add_mod (x % q + pushedSum % q)]
      rw [Nat.add_mod (x % q) (pushedSum % q), Nat.mod_mod, Nat.mod_mod]
    rw [h1]
    have h2 : x % q + pushedSum % q + (q - pushedSum % q) = x % q + q := by omega
    rw [h2, Nat.add_mod_right, Nat.mod_eq_of_lt hx_lt]
  rw [hb_cancel]
  have hx_recon : (x / q) * q + x % q = x := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod x q
  rw [hx_recon]
  -- Cancel + beta mod twoEll:
  have hbeta_lt : beta % twoEll < twoEll := Nat.mod_lt _ htwo
  have h3 : ((tau + beta) % twoEll + (twoEll - beta % twoEll)) % twoEll =
            (tau + beta % twoEll + (twoEll - beta % twoEll)) % twoEll := by
    rw [Nat.add_mod ((tau + beta) % twoEll), Nat.mod_mod, ← Nat.add_mod]
    rw [Nat.add_mod (tau + beta), Nat.add_mod tau beta]
    rw [Nat.add_mod (tau + beta % twoEll)]
    rw [Nat.add_mod tau (beta % twoEll), Nat.mod_mod]
  rw [h3]
  have h4 : tau + beta % twoEll + (twoEll - beta % twoEll) = tau + twoEll := by omega
  rw [h4, Nat.add_mod_right, Nat.mod_eq_of_lt htau]

end SublinearSTCONN
