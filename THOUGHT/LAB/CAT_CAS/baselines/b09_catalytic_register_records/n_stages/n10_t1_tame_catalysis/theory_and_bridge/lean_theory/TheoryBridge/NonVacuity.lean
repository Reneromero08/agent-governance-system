-- SPDX-License-Identifier: Apache-2.0
import TheoryBridge.CommRing
import TheoryBridge.ModelAudit
import TheoryBridge.SteelBounds
import TheoryBridge.ComplexityBridge

/-!
# Concrete Non-Vacuity Witnesses (`TheoryBridge.NonVacuity`)

Instantiates all polymorphic `CRing` / `CharZeroCRing` theorems on concrete `0 ≠ 1`
rings (`Int`, `ModP 5`) to rule out vacuous hypotheses.
-/

namespace TheoryBridge.NonVacuity

abbrev f5 : Type := ModP 5
instance : CRing (ModP 5) := instCRingModP 5 (by decide)

theorem f5_zero_ne_one : (0 : f5) ≠ (1 : f5) := by
  intro h; have := congrArg ModP.val h; exact absurd this (by decide)

theorem f5_two_ne_zero : ((1 : f5) + 1) ≠ 0 := by
  intro h; have := congrArg ModP.val h; exact absurd this (by decide)

/-- Non-vacuous `diag(2, 3)` in `ModP 5` (`2 * 3 = 1 mod 5`) via 4 elementary shears. -/
theorem nonvac_diag_scale_mod5 (a b : f5) :
    let c2 : f5 := ⟨2, by decide⟩
    let c3 : f5 := ⟨3, by decide⟩
    execShears2 (diagScaleProg c2 c3) (a, b) = (c2 * a, c3 * b) := by
  let c2 : f5 := ⟨2, by decide⟩
  let c3 : f5 := ⟨3, by decide⟩
  have hinv : c2 * c3 = (1 : f5) := ModP.ext (by decide)
  exact diag_scale_four_shears c2 c3 a b hinv

/-- Non-vacuous bare swap impossibility in `ModP 5`. -/
theorem nonvac_bare_swap_impossible_mod5 (prog : List (ElemShear2 f5)) :
    progMat2 prog ≠ Mat2.bareSwap :=
  bare_swap_impossible_char_ne_two f5_two_ne_zero prog

/-- Non-vacuous `affine_passive_degree_bound` instantiated over `Int` (`CharZeroCRing Int`)
    at `m = 3` (`r = 4` registers). -/
theorem nonvac_affine_bound_int_r4
    (terms : List ((Fin 3 → Int) × FPS.MPolyExpr 3 Int)) (f : Nat → Int)
    (hclean : FPS.sumShifted terms = FPS.pureX f) :
    ∀ d : Nat, terms.length ≤ d → f d = 0 :=
  affine_passive_degree_bound terms f hclean

end TheoryBridge.NonVacuity
