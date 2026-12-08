/-
  CatalyticZ6/CRTMarginal.lean
  Zero-Mathlib Lean 4.35.0 formalization of Theorem 3 (CRT-Marginal Collapse):
    For ANY h : Nat and ANY t : Nat, if a passive additive catalytic program over
    Z_6^h = Z_2^h x Z_3^h has CRT-splitting work transitions (which holds for ALL
    Z_6-polynomial shears R_i <- R_i + p(R_{!=i}) mod 6 of ARBITRARY degree!) and
    ARBITRARY cross-CRT passive output F_k : Z_2^h x Z_3^h -> F_2 (or F_3, or Z_6):
      (a) Into F_2: the entire Z_3^h component collapses identically (since 3^h = 1 mod 2),
          yielding an EXACT pure F_2^h passive program with the same h, t, and phi2!
      (b) Into F_3: the entire Z_2^h component collapses identically (since 2^h in {1, 2} mod 3),
          yielding an EXACT pure F_3^h passive program with the same h, t, and phi3!
      (c) Into Z_6: projecting mod 2 and mod 3 splits the program into independent F_2^h and F_3^h programs!
-/

import CatalyticZ6.GroupObs

namespace CatalyticZ6

theorem three_pow_mod_2 (h : Nat) : 3 ^ h % 2 = 1 := by
  induction h with
  | zero => decide
  | succ n ih =>
    rw [Nat.pow_succ, Nat.mul_mod, ih]

theorem two_pow_mod_3 (h : Nat) : 2 ^ h % 3 = 1 \/ 2 ^ h % 3 = 2 := by
  induction h with
  | zero => left; decide
  | succ n ih =>
    rw [Nat.pow_succ, Nat.mul_mod]
    rcases ih with h1 | h2
    · right; rw [h1]
    · left; rw [h2]

/-- Theorem 3a (CRT-Marginal Collapse Z_6^h -> F_2):
    Summing over all r3 : Fin (3^h) annihilates the Z_3^h factor identically! -/
theorem crt_marginal_collapse_z6_to_f2
    {X : Type} (h t : Nat)
    (F : Fin t -> Fin (2 ^ h) -> Fin (3 ^ h) -> Nat)
    (phi2 : Fin t -> X -> Fin (2 ^ h) -> Fin (2 ^ h))
    (phi3 : Fin t -> X -> Bij (Fin (3 ^ h)))
    (P : X -> Nat)
    (hprog : forall (x : X) (r2 : Fin (2 ^ h)) (r3 : Fin (3 ^ h)),
      finSum t (fun k => F k (phi2 k x r2) ((phi3 k x).toFun r3)) % 2 = P x % 2) :
    let G : Fin t -> Fin (2 ^ h) -> Nat :=
      fun k r2 => finSum (3 ^ h) (fun r3 => F k r2 r3)
    forall (x : X) (r2 : Fin (2 ^ h)),
      finSum t (fun k => G k (phi2 k x r2)) % 2 = P x % 2 := by
  intro G x r2
  have h1 : finSum (3 ^ h) (fun _ => P x % 2) % 2 = P x % 2 := by
    rw [finSum_const, Nat.mul_mod, three_pow_mod_2 h, Nat.one_mul, Nat.mod_mod, Nat.mod_mod]
  have h2 : finSum (3 ^ h) (fun _ => P x % 2) =
      finSum (3 ^ h) (fun r3 => finSum t (fun k => F k (phi2 k x r2) ((phi3 k x).toFun r3)) % 2) := by
    apply finSum_congr
    intro r3
    exact (hprog x r2 r3).symm
  have h3 : finSum (3 ^ h) (fun r3 => finSum t (fun k => F k (phi2 k x r2) ((phi3 k x).toFun r3))) =
      finSum t (fun k => G k (phi2 k x r2)) := by
    rw [finSum_swap]
    apply finSum_congr
    intro k
    exact finSum_bij (3 ^ h) (phi3 k x) (fun r3 => F k (phi2 k x r2) r3)
  rw [← h1, h2, finSum_mod, h3]

/-- Helper: scalar multiplication distributes over finSum. -/
theorem finSum_mul_left (M c : Nat) (f : Fin M -> Nat) :
    finSum M (fun i => c * f i) = c * finSum M f := by
  induction M with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih, Nat.mul_add]

/-- Theorem 3b (CRT-Marginal Collapse Z_6^h -> F_3):
    Summing over all r2 : Fin (2^h) and multiplying by (2^h % 3) (which is self-inverse mod 3!)
    annihilates the Z_2^h factor identically! -/
theorem crt_marginal_collapse_z6_to_f3
    {X : Type} (h t : Nat)
    (F : Fin t -> Fin (2 ^ h) -> Fin (3 ^ h) -> Nat)
    (phi2 : Fin t -> X -> Bij (Fin (2 ^ h)))
    (phi3 : Fin t -> X -> Fin (3 ^ h) -> Fin (3 ^ h))
    (P : X -> Nat)
    (hprog : forall (x : X) (r2 : Fin (2 ^ h)) (r3 : Fin (3 ^ h)),
      finSum t (fun k => F k ((phi2 k x).toFun r2) (phi3 k x r3)) % 3 = P x % 3) :
    let inv2h : Nat := 2 ^ h % 3
    let H : Fin t -> Fin (3 ^ h) -> Nat :=
      fun k r3 => inv2h * finSum (2 ^ h) (fun r2 => F k r2 r3)
    forall (x : X) (r3 : Fin (3 ^ h)),
      finSum t (fun k => H k (phi3 k x r3)) % 3 = P x % 3 := by
  intro inv2h H x r3
  have hsq : (inv2h * (2 ^ h % 3)) % 3 = 1 := by
    dsimp [inv2h]
    rcases two_pow_mod_3 h with h1 | h2
    · rw [h1]
    · rw [h2]
  have h1 : (inv2h * finSum (2 ^ h) (fun _ => P x % 3)) % 3 = P x % 3 := by
    rw [finSum_const]
    calc
      (inv2h * (2 ^ h * (P x % 3))) % 3
          = ((inv2h * 2 ^ h) * (P x % 3)) % 3 := by rw [Nat.mul_assoc]
      _ = (((inv2h * 2 ^ h) % 3) * (P x % 3 % 3)) % 3 := by rw [Nat.mul_mod]
      _ = (((inv2h % 3 * (2 ^ h % 3)) % 3) * (P x % 3)) % 3 := by
            rw [Nat.mul_mod inv2h (2 ^ h), Nat.mod_mod (P x) 3]
      _ = ((inv2h * (2 ^ h % 3) % 3) * (P x % 3)) % 3 := by
            have : inv2h % 3 = inv2h := by dsimp [inv2h]; rw [Nat.mod_mod]
            rw [this]
      _ = (1 * (P x % 3)) % 3 := by rw [hsq]
      _ = P x % 3 := by rw [Nat.one_mul, Nat.mod_mod]
  have h2 : finSum (2 ^ h) (fun _ => P x % 3) =
      finSum (2 ^ h) (fun r2 => finSum t (fun k => F k ((phi2 k x).toFun r2) (phi3 k x r3)) % 3) := by
    apply finSum_congr
    intro r2
    exact (hprog x r2 r3).symm
  have h3 : finSum (2 ^ h) (fun r2 => finSum t (fun k => F k ((phi2 k x).toFun r2) (phi3 k x r3))) =
      finSum t (fun k => finSum (2 ^ h) (fun r2 => F k r2 (phi3 k x r3))) := by
    rw [finSum_swap]
    apply finSum_congr
    intro k
    exact finSum_bij (2 ^ h) (phi2 k x) (fun r2 => F k r2 (phi3 k x r3))
  have h4 : finSum t (fun k => H k (phi3 k x r3)) =
      inv2h * finSum t (fun k => finSum (2 ^ h) (fun r2 => F k r2 (phi3 k x r3))) := by
    dsimp [H]
    exact finSum_mul_left t inv2h (fun k => finSum (2 ^ h) (fun r2 => F k r2 (phi3 k x r3)))
  rw [h4, ← h3, ← h1, h2]
  rw [Nat.mul_mod, Nat.mul_mod inv2h, finSum_mod]

/-- Theorem 3c (CRT-Marginal Collapse Z_6^h -> Z_6):
    Any CRT-splitting passive program with output in Z_6 simultaneously collapses mod 2 to F_2^h
    and mod 3 to F_3^h. -/
theorem crt_marginal_collapse_z6_to_z6
    {X : Type} (h t : Nat)
    (F : Fin t -> Fin (2 ^ h) -> Fin (3 ^ h) -> Nat)
    (phi2 : Fin t -> X -> Bij (Fin (2 ^ h)))
    (phi3 : Fin t -> X -> Bij (Fin (3 ^ h)))
    (P : X -> Nat)
    (hprog : forall (x : X) (r2 : Fin (2 ^ h)) (r3 : Fin (3 ^ h)),
      finSum t (fun k => F k ((phi2 k x).toFun r2) ((phi3 k x).toFun r3)) % 6 = P x % 6) :
    (forall (x : X) (r2 : Fin (2 ^ h)),
      finSum t (fun k => finSum (3 ^ h) (fun r3 => F k ((phi2 k x).toFun r2) r3)) % 2 = P x % 2) /\
    (forall (x : X) (r3 : Fin (3 ^ h)),
      finSum t (fun k => (2 ^ h % 3) * finSum (2 ^ h) (fun r2 => F k r2 ((phi3 k x).toFun r3))) % 3 = P x % 3) := by
  have hmod2 : forall x r2 r3,
      finSum t (fun k => F k ((phi2 k x).toFun r2) ((phi3 k x).toFun r3)) % 2 = P x % 2 := by
    intro x r2 r3
    have h6 := hprog x r2 r3
    omega
  have hmod3 : forall x r2 r3,
      finSum t (fun k => F k ((phi2 k x).toFun r2) ((phi3 k x).toFun r3)) % 3 = P x % 3 := by
    intro x r2 r3
    have h6 := hprog x r2 r3
    omega
  constructor
  · exact crt_marginal_collapse_z6_to_f2 h t F (fun k x => (phi2 k x).toFun) phi3 P hmod2
  · exact crt_marginal_collapse_z6_to_f3 h t F phi2 (fun k x => (phi3 k x).toFun) P hmod3

end CatalyticZ6
