/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector
-/
import Std
set_option autoImplicit false
namespace Mixture
open Lean.Grind
variable {K I P : Type} [Field K]

def chi (a : I → P → K) (i : I) : List P → K
  | [] => 1
  | p :: ps => a i p * chi a i ps

def readout (a : I → P → K) (w : I → K) (ps : List P) : List I → K
  | [] => 0
  | j :: js => w j * chi a j ps + readout a w ps js

theorem filter (a : I → P → K) (w : I → K) (ps : List P) (p : P)
    (c : K) (xs : List I) :
    readout a (fun i => w i * (a i p - c)) ps xs =
    readout a w (p :: ps) xs - c * readout a w ps xs := by
-- BEGIN_PROOF:filter
  induction xs with
  | nil => simp only [readout]; grind
  | cons i is ih =>
    simp only [readout, chi, ih]
    grind
-- END_PROOF:filter

theorem separate (a : I → P → K) (i : I) (xs : List I) (w : I → K) (ban : List P)
    (apart : ∀ j ∈ xs, ∀ blocked : List P, ∃ p, p ∉ blocked ∧ a i p ≠ a j p)
    (zero : ∀ ps : List P, ps.Nodup → (∀ p ∈ ps, p ∉ ban) →
      ps.length ≤ xs.length → readout a w ps (i :: xs) = 0) :
    w i = 0 := by
-- BEGIN_PROOF:separate
  induction xs generalizing w ban with
  | nil =>
    have z := zero [] (by simp) (by simp) (by simp)
    simp only [readout, chi] at z
    grind
  | cons j js ih =>
    obtain ⟨p,hp,diff⟩ := apart j (by simp) ban
    let v := fun k => w k * (a k p - a j p)
    have small : v i = 0 := by
      apply ih v (p :: ban) (fun k hk => apart k (by simp [hk]))
      intro ps nd good len
      have fresh : p ∉ ps := fun e => good p e (by simp)
      have ok : ∀ q ∈ ps, q ∉ ban := by
        intro q h t
        exact good q h (by simp [t])
      have ok' : ∀ q ∈ p :: ps, q ∉ ban := by
        intro q h
        rcases List.mem_cons.mp h with rfl | t
        · exact hp
        · exact ok q t
      have z := zero ps nd ok (by simp; omega)
      have z' := zero (p :: ps) (List.nodup_cons.mpr ⟨fresh,nd⟩) ok' (by simpa)
      have h := filter a w ps p (a j p) (i :: j :: js)
      rw [z', z] at h
      change readout a v ps (i :: j :: js) = _ at h
      have drop : v j = 0 := by dsimp [v]; grind
      simp only [readout, drop] at h ⊢
      grind
    dsimp [v] at small
    grind
-- END_PROOF:separate

theorem tag (a b x y : K) :
    (a+b)*(a*x*x+b*y*y) - (a*x+b*y)*(a*x+b*y) = a*b*(x-y)*(x-y) := by
-- BEGIN_PROOF:tag
  grind
-- END_PROOF:tag
end Mixture
#print axioms Mixture.filter
#print axioms Mixture.separate
#print axioms Mixture.tag
