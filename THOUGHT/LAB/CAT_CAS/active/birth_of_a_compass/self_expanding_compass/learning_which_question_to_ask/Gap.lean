/-
FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B gap77.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
-/
import Std
set_option autoImplicit false
namespace Gap77
variable {G A : Type}

def copies (m : G → G → G) (e x : G) : Nat → G
  | 0 => e
  | n+1 => m (copies m e x n) x

theorem cancel (m : G → G → G) (inv : G → G) (e : G)
    (assoc : ∀ a b c, m (m a b) c = m a (m b c))
    (le : ∀ a, m e a = a) (re : ∀ a, m a e = a)
    (li : ∀ a, m (inv a) a = e) (ri : ∀ a, m a (inv a) = e) :
    (∀ a, Function.Injective (m a)) ∧ (∀ b, Function.Injective (fun a => m a b)) := by
-- BEGIN_PROOF:cancel
  constructor
  · intro a b c h
    have k := congrArg (m (inv a)) h
    rwa [← assoc, li, le, ← assoc, li, le] at k
  · intro a b c h
    change m b a = m c a at h
    have k := congrArg (fun z => m z (inv a)) h
    change m (m b a) (inv a) = m (m c a) (inv a) at k
    rwa [assoc, ri, re, assoc, ri, re] at k
-- END_PROOF:cancel

-- Replacing both predictions by right translates preserves their ratio.
theorem gauge (m : G → G → G) (inv : G → G) (e : G)
    (assoc : ∀ a b c, m (m a b) c = m a (m b c))
    (le : ∀ a, m e a = a) (re : ∀ a, m a e = a)
    (li : ∀ a, m (inv a) a = e) (ri : ∀ a, m a (inv a) = e)
    (p q h : G) : m (m p h) (inv (m q h)) = m p (inv q) := by
-- BEGIN_PROOF:gauge
  apply (cancel m inv e assoc le re li ri).2 (m q h)
  change m (m (m p h) (inv (m q h))) (m q h) = m (m p (inv q)) (m q h)
  rw [assoc, li, re, ← assoc (m p (inv q)), assoc p (inv q), li, re]
-- END_PROOF:gauge

-- The exponent, its ordering, the source and the names of the
-- readings may all be hidden. No commutativity is needed.
theorem adjacent (m : G → G → G) (inv : G → G) (e : G)
    (assoc : ∀ a b c, m (m a b) c = m a (m b c))
    (le : ∀ a, m e a = a) (re : ∀ a, m a e = a)
    (li : ∀ a, m (inv a) a = e) (ri : ∀ a, m a (inv a) = e)
    (label : G → A) (ok : Function.Injective label)
    (p q : G) (a b : Nat) (one : a+1 = b ∨ b+1 = a) :
    label (copies m e (m p (inv q)) a) = label (copies m e (m p (inv q)) b) ↔ p = q := by
-- BEGIN_PROOF:adjacent
  obtain ⟨cl,cr⟩ := cancel m inv e assoc le re li ri
  have next (n : Nat) :
      label (copies m e (m p (inv q)) n) =
      label (copies m e (m p (inv q)) (n+1)) ↔ p = q := by
    simp only [copies]
    constructor
    · intro h
      have g := ok h
      have t : m p (inv q) = e :=
        cl _ (g.symm.trans (re _).symm)
      exact cr (inv q) (t.trans (ri q).symm)
    · rintro rfl
      rw [ri, re]
  rcases one with rfl | rfl
  · exact next a
  · exact eq_comm.trans (next b)
-- END_PROOF:adjacent

#print axioms cancel
#print axioms gauge
#print axioms adjacent
end Gap77
