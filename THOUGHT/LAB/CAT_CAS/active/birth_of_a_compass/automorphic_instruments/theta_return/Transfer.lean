/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
-/
import Std
set_option autoImplicit false
namespace Transfer

variable {K U V I : Type} [Zero U] [Add U] [SMul K U]

inductive Generated (K : Type) {U I : Type} [Zero U] [Add U] [SMul K U]
    (sample : I → U) : U → Prop where
  | atom (i : I) : Generated K sample (sample i)
  | origin : Generated K sample 0
  | plus {x y} : Generated K sample x → Generated K sample y → Generated K sample (x + y)
  | scale (a : K) {x} : Generated K sample x → Generated K sample (a • x)

theorem transfer [Zero V] [Add V] [SMul K V] (sample : I → U) (f g : U → V)
    (f0 : f 0 = 0) (g0 : g 0 = 0)
    (fa : ∀ x y, f (x+y) = f x + f y) (ga : ∀ x y, g (x+y) = g x + g y)
    (fs : ∀ (a : K) x, f (a • x) = a • f x) (gs : ∀ (a : K) x, g (a • x) = a • g x)
    (calibrate : ∀ i, f (sample i) = g (sample i))
    (x : U) (hx : Generated K sample x) : f x = g x := by
-- BEGIN_PROOF:transfer
  induction hx with
  | atom i => exact calibrate i
  | origin => rw [f0, g0]
  | plus _ _ h k => rw [fa, ga, h, k]
  | scale _ _ h => rw [fs, gs, h]
-- END_PROOF:transfer

theorem separate {X A B Y : Type} (observe : X → A) (ask : X → B)
    (read : A → B → Y) (truth : X → Y) (correct : ∀ x, read (observe x) (ask x) = truth x)
    (x y : X) (tie : observe x = observe y) (diff : truth x ≠ truth y) : ask x ≠ ask y := by
-- BEGIN_PROOF:separate
  intro h
  apply diff
  rw [← correct x, ← correct y, tie, h]
-- END_PROOF:separate

theorem kernel {X A Y : Type} (observe : X → A) (truth : X → Y)
    (h : ∀ x y, observe x = observe y → truth x = truth y)
    (pick : A → X) (sectionLaw : ∀ x, observe (pick (observe x)) = observe x)
    (x : X) : truth (pick (observe x)) = truth x := by
-- BEGIN_PROOF:kernel
  exact h _ _ (sectionLaw x)
-- END_PROOF:kernel
end Transfer
#print axioms Transfer.transfer
#print axioms Transfer.separate
#print axioms Transfer.kernel
