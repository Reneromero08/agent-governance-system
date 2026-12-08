-- SPDX-License-Identifier: Apache-2.0
import CatalyticNC.Barrier
import CatalyticNC.FiniteDiff

/-!
# Non-Vacuity & Genuine Non-Commutativity Witnesses (`CatalyticNC.NonVacuity`)

Proves that our algebraic model is genuinely non-commutative and non-vacuous:
  1. `mat2_noncommutative`: explicit `A, B : Mat Int 2` with `A * B ≠ B * A`
     (confirming `NRing` / `KAlg` truly admit non-commuting matrix rings with NO `mul_comm`!).
  2. `nonvac_fd_t4_mat2`: concrete instantiation of `FiniteDiff.fdProg Int 3` (4 accesses,
     1 work register) on the genuinely non-commutative algebra `Mat Int 2`, cleanly computing
     `6 • X^3`.
  3. `nonvac_barrier_t4_int`: concrete instantiation of `Barrier.passive_nc_barrier` at `t = 4, N = 4`
     and `Barrier.nonpassive_nc_pure_power_barrier` at `t = 4, N = 4` over `K = Int`, confirming
     zero vacuous hypotheses.
-/

namespace CatalyticNC
namespace NonVacuity

/-- Explicit non-commuting 2x2 integer matrices `E_{0,1}` and `E_{1,0}` in `Mat Int 2`. -/
def matA : Mat Int 2 := fun i j => if i.val = 0 ∧ j.val = 1 then 1 else 0
def matB : Mat Int 2 := fun i j => if i.val = 1 ∧ j.val = 0 then 1 else 0

theorem mat2_noncommutative : matA * matB ≠ matB * matA := by
  intro h
  have h00 := congrFun (congrFun h ⟨0, by omega⟩) ⟨0, by omega⟩
  have h1 : (matA * matB) ⟨0, by omega⟩ ⟨0, by omega⟩ = 1 := by decide
  have h2 : (matB * matA) ⟨0, by omega⟩ ⟨0, by omega⟩ = 0 := by decide
  rw [h1, h2] at h00
  omega

/-- Concrete non-vacuous witness: 4-access NC finite-difference program computing `6 • X^3`
    cleanly on the genuinely non-commutative matrix ring `Mat Int 2`. -/
theorem nonvac_fd_t4_mat2 (X : Mat Int 2) (R0 : Fin 1 → Mat Int 2) (O0 : Mat Int 2) :
    passAccessCount (FiniteDiff.fdProg Int 3) = 4 ∧
    (execPassProg (FiniteDiff.fdProg Int 3) X R0 O0).1 = R0 ∧
    (execPassProg (FiniteDiff.fdProg Int 3) X R0 O0).2 =
      O0 + KAlg.act (6 : Int) (NRing.npow X 3) := by
  refine ⟨FiniteDiff.fdProg_accessCount Int 3, ?_⟩
  have h := FiniteDiff.fdProg_correct (K := Int) (A := Mat Int 2) 3 X R0 O0
  exact h

/-- Concrete non-vacuous passive barrier instantiation: NO clean passive NC program over `Int`
    with `≤ 4` accesses can compute `c • X^4` with `c ≠ 0` (in particular, `X^4` is impossible). -/
theorem nonvac_passive_t4_no_x4 {m : Nat} (prog : List (PassInstr Int m))
    (ht : passAccessCount prog ≤ 4)
    (hclean : ∀ (A : Type) [KAlg Int A] (X : A) (R0 : Fin m → A) (O0 : A),
      (execPassProg prog X R0 O0).1 = R0 ∧
      (execPassProg prog X R0 O0).2 = O0 + KAlg.evalUnivar ([0, 0, 0, 0, 1] : List Int) X) :
    False := by
  have h0 : KAlg.coeff ([0, 0, 0, 0, 1] : List Int) 4 = 0 :=
    Barrier.passive_nc_barrier_universal prog [0, 0, 0, 0, 1] (by omega) ht hclean
  have h1 : KAlg.coeff ([0, 0, 0, 0, 1] : List Int) 4 = 1 := rfl
  rw [h1] at h0
  omega

/-- Concrete non-vacuous NON-PASSIVE barrier instantiation: EVEN dropping passivity,
    NO clean NC program over `Int` with `≤ 4` accesses can compute pure `X^4`. -/
theorem nonvac_nonpassive_t4_no_x4 {m : Nat} (prog : List (GenInstr Int m))
    (outIdx : Fin m) (ht : genAccessCount prog ≤ 4)
    (hclean : ∀ (A : Type) [KAlg Int A] (X : A) (R0 : Fin m → A),
      (∀ r, r ≠ outIdx → execGenProg prog X R0 r = R0 r) ∧
      execGenProg prog X R0 outIdx = R0 outIdx + KAlg.act (0 : Int) 1 + KAlg.act (1 : Int) (NRing.npow X 4)) :
    False := by
  have h0 : (1 : Int) = 0 :=
    Barrier.nonpassive_nc_pure_power_barrier_universal prog outIdx 0 1 (by omega) ht hclean
  omega

end NonVacuity
end CatalyticNC
