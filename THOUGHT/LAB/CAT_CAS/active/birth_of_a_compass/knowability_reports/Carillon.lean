/-
FRAME: readout
OFF-FRAME: rational vector measurements through calibrated mixtures
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error carillon_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn an inferred measurement code into successive new inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software readout on archive-derived matrices
-/
import Std
set_option autoImplicit false

namespace Carillon

-- Z w means the weighted inputs sum to zero after quotienting old commands.
-- If this relation survives multiplication by r, it survives reweighting
-- by any t constant on the equal-ratio classes.
theorem transfer {I : Type} (Z : (I → Rat) → Prop) (r : I → Rat)
    (linear : ∀ f g, Z f → Z g → ∀ c : Rat, Z (fun i => f i + c * g i))
    (base : Z (fun _ => 0))
    (stable : ∀ f, Z f → Z (fun i => r i * f i))
    (l : List I) (w t : I → Rat) (zero : Z w)
    (support : ∀ i, i ∉ l → w i = 0)
    (consistent : ∀ i j, r i = r j → t i = t j) :
    Z (fun i => t i * w i) := by
-- BEGIN_PROOF:transfer
  induction l generalizing w t with
  | nil =>
    have empty : (fun i => t i * w i) = (fun _ => 0) := by
      funext i
      rw [support i (by simp), Rat.mul_zero]
    rw [empty]
    exact base
  | cons a tail ih =>
    let u := fun i => r i * w i + (-r a) * w i
    let s := fun i => (t i - t a) / (r i - r a)
    have uz : Z u := linear _ _ (stable w zero) zero (-r a)
    have us : ∀ i, i ∉ tail → u i = 0 := by
      intro i hi
      dsimp [u]
      by_cases e : i = a
      · subst i
        grind
      · rw [support i (by simp [e, hi])]
        grind
    have sc : ∀ i j, r i = r j → s i = s j := by
      intro i j h
      simp only [s, h, consistent i j h]
    have step := linear _ _ (ih u s uz us sc) zero (t a)
    have form : (fun i => t i * w i) = (fun i => s i * u i + t a * w i) := by
      funext i
      have factor : u i = (r i - r a) * w i := by
        dsimp [u]
        grind
      rw [factor, ← Rat.mul_assoc]
      by_cases eq : r i = r a
      · rw [eq, consistent i a eq]
        grind
      · have hn : r i - r a ≠ 0 := by grind
        dsimp [s]
        rw [Rat.div_mul_cancel hn]
        grind
    rw [form]
    exact step
-- END_PROOF:transfer

-- L and S are leakage and command ranks at a release. The extra unit
-- is needed whenever the new segment recovers a fresh target direction.
theorem accumulated (S L : Nat → Nat) (h : Nat)
    (initial : S 0 ≤ L 0)
    (rise : ∀ i, i < h → L (i+1) + S i ≥ S (i+1) + L i + 1) :
    L h ≥ S h + h := by
-- BEGIN_PROOF:accumulated
  induction h with
  | zero => omega
  | succ n ih =>
    have prev := ih (fun i hi => rise i (by omega))
    have next := rise n (by omega)
    omega
-- END_PROOF:accumulated

theorem price (S L : Nat → Nat) (h d q finalS finalL : Nat)
    (initial : S 0 ≤ L 0)
    (rise : ∀ i, i < h → L (i+1) + S i ≥ S (i+1) + L i + 1)
    (tail : finalL + S h ≥ L h + finalS)
    (fresh : finalS ≥ d*h)
    (charged : q ≥ finalL + d*h) :
    q ≥ (2*d+1)*h := by
-- BEGIN_PROOF:price
  have surplus := accumulated S L h initial rise
  rw [Nat.add_mul, Nat.mul_assoc, Nat.one_mul]
  omega
-- END_PROOF:price
end Carillon
#print axioms Carillon.transfer
#print axioms Carillon.accumulated
#print axioms Carillon.price
