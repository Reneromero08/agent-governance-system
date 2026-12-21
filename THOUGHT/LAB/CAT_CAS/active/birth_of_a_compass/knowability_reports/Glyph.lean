/-
FRAME: readout
OFF-FRAME: prediction on an opaque strict text decoding service
CARRIER: catalytic_tape
REPRO: python3 -B glyph_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating reusable tests from paid corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Glyph
variable {X S M K W : Type}

def walk (step : S → X → S) (s : S) : List X → S
  | [] => s
  | x :: xs => walk step (step s x) xs

theorem pull (step : S → X → S) (label : S → Bool) (a b : S) (x : X) (e : List X)
    (h : label (walk step (step a x) e) ≠ label (walk step (step b x) e)) :
    label (walk step a (x :: e)) ≠ label (walk step b (x :: e)) := by
-- BEGIN_PROOF:pull
  simpa only [walk] using h
-- END_PROOF:pull

-- There can be at most one state outside the representative set.
-- If any successor escapes it, that one successor completes the cover.
theorem cover (rep : S → Prop) (step : S → X → S)
    (one : ∀ a b, ¬ rep a → ¬ rep b → a = b)
    (s : S) (hs : rep s) (w : List X) :
    rep (walk step s w) ∨ ∃ t x, rep t ∧ step t x = walk step s w := by
-- BEGIN_PROOF:cover
  induction w generalizing s with
  | nil => exact Or.inl hs
  | cons x xs ih =>
    by_cases next : rep (step s x)
    · exact ih (step s x) next
    · by_cases final : rep (walk step s (x :: xs))
      · exact Or.inl final
      · exact Or.inr ⟨s,x,hs,one _ _ next final⟩
-- END_PROOF:cover

theorem certify (step : S → X → S) (model : M → X → M)
    (color : S → M) (rep : S → Prop)
    (one : ∀ a b, ¬ rep a → ¬ rep b → a = b)
    (localCheck : ∀ t, (rep t ∨ ∃ r x, rep r ∧ step r x = t) →
      ∀ x, color (step t x) = model (color t) x)
    (s : S) (hs : rep s) (w : List X) :
    color (walk step s w) = walk model (color s) w := by
-- BEGIN_PROOF:certify
  have extend : ∀ (t : S) (rest : List X), (∃ u, walk step s u = t) →
      color (walk step t rest) = walk model (color t) rest := by
    intro t rest
    induction rest generalizing t with
    | nil => intro _; rfl
    | cons x xs ih =>
      rintro ⟨u,rfl⟩
      simp only [walk]
      rw [← localCheck _ (cover rep step one s hs u) x]
      apply ih
      refine ⟨u ++ [x], ?_⟩
      suffices ∀ p : S, walk step p (u ++ [x]) = step (walk step p u) x from this s
      clear ih
      induction u with
      | nil => intro _; rfl
      | cons c cs hu => intro p; exact hu (step p c)
  exact extend s w ⟨[],rfl⟩
-- END_PROOF:certify

-- Apply to the queries a deterministic policy makes on its base transcript.
theorem blind (base : W → Bool) (alt : K → W → Bool) (key : W → Option K)
    (exclusive : ∀ k w, alt k w ≠ base w → key w = some k)
    (qs : List W) (k : K) (missing : some k ∉ qs.map key) :
    ∀ w ∈ qs, alt k w = base w := by
-- BEGIN_PROOF:blind
  intro w hw
  exact Classical.byContradiction fun h =>
    missing (List.mem_map.mpr ⟨w,hw,exclusive k w h⟩)
-- END_PROOF:blind

theorem price [DecidableEq K] (ks : List K) (qs : List W) (key : W → Option K)
    (distinct : ks.Nodup) (paid : ∀ k ∈ ks, some k ∈ qs.map key) :
    ks.length ≤ qs.length := by
-- BEGIN_PROOF:price
  suffices ∀ receipts : List (Option K), (∀ k ∈ ks, some k ∈ receipts) →
      ks.length ≤ receipts.length by
    simpa using this (qs.map key) paid
  clear paid
  induction ks with
  | nil => intro _ _; simp
  | cons k ks ih =>
    intro receipts got
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp distinct
    have hk := got k (by simp)
    have lower := ih tail (receipts.erase (some k)) (by
      intro a ha
      have ne : some a ≠ some k := by
        intro h
        exact fresh (Option.some.inj h ▸ ha)
      exact (List.mem_erase_of_ne ne).mpr (got a (by simp [ha])))
    rw [List.length_erase_of_mem hk] at lower
    have positive := List.length_pos_of_mem hk
    simp only [List.length_cons]
    omega
-- END_PROOF:price

end Glyph
#print axioms Glyph.pull
#print axioms Glyph.cover
#print axioms Glyph.certify
#print axioms Glyph.blind
#print axioms Glyph.price
