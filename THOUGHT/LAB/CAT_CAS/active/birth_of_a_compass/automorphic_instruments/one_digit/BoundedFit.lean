/- When one linear combination certifies the exact best error of a bounded fit.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh normal220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rational certificate for a finite affine model
OFF-FRAME: estimates individual prime weights using reflection tests
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace BoundedFit
set_option maxHeartbeats 2000000

abbrev V := Nat → Rat
def mag (x : Rat) := if x ≥ 0 then x else -x
def dot (w y : V) : Nat → Rat
  | 0 => 0
  | n+1 => dot w y n + w n * y n
def mass (w : V) : Nat → Rat
  | 0 => 0
  | n+1 => mass w n + mag (w n)
def support (n : Nat) (w : V) : List V → Rat
  | [] => 0
  | c::cs => 2 * mag (dot w c n) + support n w cs

-- One coefficient per column, shared across all observations.
def fits (n : Nat) (r : Rat) : List V → V → Prop
  | [], y => ∀ i, i < n → -r ≤ y i ∧ y i ≤ r
  | c::cs, y => ∃ t : Rat, (-2 ≤ t ∧ t ≤ 2) ∧ fits n r cs (fun i => y i + c i * t)

theorem term (x z r : Rat) (h : -r ≤ z ∧ z ≤ r) :
    -(r*mag x) ≤ x*z ∧ x*z ≤ r*mag x := by
-- BEGIN_PROOF:term
  unfold mag
  by_cases p : x ≥ 0
  · have a := Rat.mul_le_mul_of_nonneg_left h.1 p
    have b := Rat.mul_le_mul_of_nonneg_left h.2 p
    rw [ite_eq_left p, Rat.mul_comm r x]
    rw [Rat.mul_neg] at a
    grind
  · have q : 0 ≤ -x := by grind
    have a := Rat.mul_le_mul_of_nonneg_left h.1 q
    have b := Rat.mul_le_mul_of_nonneg_left h.2 q
    rw [ite_eq_right p, Rat.mul_comm r (-x)]
    rw [Rat.mul_neg, Rat.neg_mul x z] at a
    rw [Rat.neg_mul x z] at b
    grind
-- END_PROOF:term

theorem linear (w y c : V) (t : Rat) (n : Nat) :
    dot w (fun i => y i + c i * t) n = dot w y n + dot w c n * t := by
-- BEGIN_PROOF:linear
  induction n with
  | zero => simp [dot] <;> grind
  | succ n ih =>
    simp only [dot]
    grind
-- END_PROOF:linear

theorem noise (w y : V) (r : Rat) (n : Nat)
    (h : ∀ i, i < n → -r ≤ y i ∧ y i ≤ r) :
    dot w y n ≤ r * mass w n := by
-- BEGIN_PROOF:noise
  induction n with
  | zero => simp [dot,mass] <;> grind
  | succ n ih =>
    have a := ih (fun i hi => h i (by omega))
    have b := (term (w n) (y n) r (h n (by omega))).2
    simp only [dot,mass]
    grind
-- END_PROOF:noise

theorem bound (n : Nat) (w y : V) (cs : List V) (r : Rat) (h : fits n r cs y) :
    dot w y n ≤ support n w cs + r * mass w n := by
-- BEGIN_PROOF:bound
  induction cs generalizing y with
  | nil =>
    simp only [fits] at h
    have a := noise w y r n h
    simp only [support]
    grind
  | cons c cs ih =>
    obtain ⟨t,hz,hf⟩ := h
    have a := ih _ hf
    rw [linear] at a
    have b := (term (dot w c n) t 2 hz).1
    simp only [support]
    grind
-- END_PROOF:bound

theorem optimal (n : Nat) (w y : V) (cs : List V) (r : Rat)
    (upper : fits n r cs y) (pos : 0 < mass w n)
    (tight : dot w y n = support n w cs + r * mass w n) :
    fits n r cs y ∧ ∀ d, fits n d cs y → r ≤ d := by
-- BEGIN_PROOF:optimal
  refine ⟨upper, ?_⟩
  intro d hd
  have h := bound n w y cs d hd
  exact Rat.le_of_mul_le_mul_right (by grind) pos
-- END_PROOF:optimal

end BoundedFit
#print axioms BoundedFit.term
#print axioms BoundedFit.linear
#print axioms BoundedFit.noise
#print axioms BoundedFit.bound
#print axioms BoundedFit.optimal
