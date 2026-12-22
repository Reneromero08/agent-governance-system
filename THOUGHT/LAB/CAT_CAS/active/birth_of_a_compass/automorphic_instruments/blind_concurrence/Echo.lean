/-
FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family
-/
import Std
set_option autoImplicit false
namespace Echo
open Lean.Grind
variable {K : Type} [Field K]

def factor : List K → K → K
  | [], _ => 1
  | a :: rest, x => (x-a)*factor rest x

theorem kernel (nodes : List K) (x : K) : factor nodes x = 0 ↔ x ∈ nodes := by
-- BEGIN_PROOF:kernel
  induction nodes with
  | nil => simp only [factor, List.not_mem_nil]; grind
  | cons a rest ih =>
    simp only [factor, List.mem_cons]
    grind
-- END_PROOF:kernel

def newton : List (K × K) → K → K
  | [], _ => 0
  | (a,c) :: tail, x => c+(x-a)*newton tail x

theorem uniqueness (terms : List (K × K))
    (h : (terms.map Prod.fst).Nodup)
    (zero : ∀ x ∈ terms.map Prod.fst, newton terms x = 0) :
    ∀ x, newton terms x = 0 := by
-- BEGIN_PROOF:uniqueness
  induction terms with
  | nil => intro x; rfl
  | cons head rest ih =>
    obtain ⟨a,c⟩ := head
    simp only [List.map_cons, List.nodup_cons] at h
    simp only [List.map_cons, List.mem_cons, newton] at zero
    have hc : c = 0 := by
      have z := zero a (Or.inl rfl)
      grind
    have vanish : ∀ y ∈ rest.map Prod.fst, newton rest y = 0 := by
      intro y hy
      have ne : y ≠ a := by intro he; exact h.1 (he ▸ hy)
      have z := zero y (Or.inr hy)
      grind
    intro x
    have z := ih h.2 vanish x
    simp only [newton]
    grind
-- END_PROOF:uniqueness

variable {Q : Type}

def walk (choose : List K → Q) (readout : Q → K) : Nat → List K
  | 0 => []
  | n+1 =>
    let prev := walk choose readout n
    readout (choose prev) :: prev

theorem adaptive (choose : List K → Q) (A B weight node : Q → K)
    (nodes : List K) (n : Nat)
    (model : ∀ q, B q = A q + weight q * factor nodes (node q))
    (covered : ∀ j < n, let q := choose (walk choose A j)
      weight q = 0 ∨ node q ∈ nodes) :
    walk choose B n = walk choose A n := by
-- BEGIN_PROOF:adaptive
  induction n with
  | zero => rfl
  | succ m ih =>
    have same := ih (fun j h => covered j (by omega))
    simp only [walk, same]
    have h := covered m (by omega)
    let q := choose (walk choose A m)
    change weight q = 0 ∨ node q ∈ nodes at h
    have z := model q
    have e := kernel nodes (node q)
    have eq : B q = A q := by grind
    rw [show B (choose (walk choose A m)) = A (choose (walk choose A m)) from eq]
-- END_PROOF:adaptive
end Echo
#print axioms Echo.kernel
#print axioms Echo.uniqueness
#print axioms Echo.adaptive
