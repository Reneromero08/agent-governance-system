/- Classification of simultaneous invariants away from zero area.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassTransfer273
open Std Lean.Grind

variable {R : Type} [Field R]

def Conserved (f : R → R → R → R → R) : Prop :=
  ∀ x a b c d, f b (x*b-a) d (x*d-c) = f a b c d

theorem vertical {f : R → R → R → R → R} (h : Conserved f) (t a b c d : R) :
    f a (b+t*a) c (d+t*c) = f a b c d := by
  have s := (h t (-b) a (-d) c).trans (h 0 (-b) a (-d) c).symm
  rw [show t*a - -b = b+t*a by grind, show t*c - -d = d+t*c by grind,
      show 0*a - -b = b by grind, show 0*c - -d = d by grind] at s
  exact s

theorem horizontal {f : R → R → R → R → R} (h : Conserved f) (t a b c d : R) :
    f (a+t*b) b (c+t*d) d = f a b c d := by
  have s := h t (a+t*b) b (c+t*d) d
  rw [show t*b-(a+t*b) = 0*b-a by grind,
      show t*d-(c+t*d) = 0*d-c by grind] at s
  exact s.symm.trans (h 0 a b c d)

theorem area : Conserved (fun a b c d : R => a*d-b*c) := by
  intro x a b c d
  grind

-- Elementary row operations reduce any nonsingular pair to diag(1,det).
theorem pivot {f : R → R → R → R → R} (h : Conserved f)
    (a b c d : R) (hb : b ≠ 0) (hn : a*d-b*c ≠ 0) :
    f a b c d = f 1 0 0 (a*d-b*c) := by
  let t := (1-a)*b⁻¹
  have one : a+t*b = 1 := by
    have := Field.mul_inv_cancel hb
    unfold t
    grind
  let z := c+t*d
  have sub : d+(-b)*z = a*d-b*c := by
    unfold z
    grind
  let m := a*d-b*c
  have zero : z+(-z*m⁻¹)*m = 0 := by
    have mul : m*m⁻¹ = 1 := Field.mul_inv_cancel hn
    grind
  calc
    f a b c d = f 1 b z d := by
      have e := horizontal h t a b c d
      rw [one] at e
      exact e.symm
    _ = f 1 0 z m := by
      have e := vertical h (-b) 1 b z d
      rw [show b+ -b*1 = 0 by grind, sub] at e
      exact e.symm
    _ = f 1 0 0 m := by
      have e := horizontal h (-z*m⁻¹) 1 0 z m
      rw [show 1+(-z*m⁻¹)*0 = 1 by grind, zero] at e
      exact e.symm

theorem classify {f : R → R → R → R → R} (h : Conserved f)
    (a b c d : R) (hn : a*d-b*c ≠ 0) :
    f a b c d = f 1 0 0 (a*d-b*c) := by
  by_cases hb : b = 0
  · have ha : b+1*a ≠ 0 := by grind
    have same : a*(d+1*c)-(b+1*a)*c = a*d-b*c := by grind
    have p := pivot h a (b+1*a) c (d+1*c) ha (by rw [same]; exact hn)
    rw [same, vertical h] at p
    exact p
  · exact pivot h a b c d hb hn

-- Relative coordinates with respect to two columns of nonzero area.
theorem spanning (a b c d u v w z : R) :
    (a*d-b*c)*(u*z-v*w) =
      (a*v-b*u)*(c*z-d*w)-(a*z-b*w)*(c*v-d*u) := by grind

-- At zero area a proportional pair retains its ratio.
theorem singular (x a b k : R) :
    x*(k*b)-k*a = k*(x*b-a) := by grind

-- A single fixed parameter has a further invariant. It varies with x.
theorem fixedTrace (x a b : R) :
    b^2-x*b*(x*b-a)+(x*b-a)^2 = a^2-x*a*b+b^2 := by grind

-- Abstract commuting operators with two odd-line returns. No assumption
-- about the dimension of the even eigenspace.
omit [Field R] in
theorem rank {V : Type} (P Q : V → V) (s : R → V → V) (v : V) (a b : R)
    (pp : P (P v) = s a v) (qp : Q (P v) = s b v)
    (comm : Q (P (P v)) = P (Q (P v)))
    (linQ : Q (s a v) = s a (Q v)) (linP : P (s b v) = s b (P v)) :
    s a (Q v) = s b (P v) := by
  rw [pp, qp, linQ, linP] at comm
  exact comm

theorem atPoint (a b p q u v : R) (ha : a ≠ 0)
    (mode : a*q = b*p) (site : a*v = b*u) : p*v = q*u := by
  have := Field.mul_inv_cancel ha
  grind

theorem mixture (a b c d x y u v : R) :
    (u*a+v*c)*(u*b*x+v*d*y)-(u*b+v*d)*(u*a*x+v*c*y) =
      u*v*(y-x)*(a*d-b*c) := by grind

theorem rawBound (raw fee : Nat) (eq : fee = 14 * raw)
    (x y : Nat) (first : x <= 6*raw) (second : y <= 8*raw) :
    x+y <= fee := by
-- BEGIN_PROOF:rawBound
  omega
-- END_PROOF:rawBound

theorem strictBound (fee guard : Nat) (eq : guard = fee + 1) (margin : Nat) :
    fee < margin ↔ guard <= margin := by
-- BEGIN_PROOF:strictBound
  omega
-- END_PROOF:strictBound

end CompassTransfer273
#print axioms CompassTransfer273.vertical
#print axioms CompassTransfer273.horizontal
#print axioms CompassTransfer273.area
#print axioms CompassTransfer273.pivot
#print axioms CompassTransfer273.classify
#print axioms CompassTransfer273.spanning
#print axioms CompassTransfer273.singular
#print axioms CompassTransfer273.fixedTrace
#print axioms CompassTransfer273.rank
#print axioms CompassTransfer273.atPoint
#print axioms CompassTransfer273.mixture
#print axioms CompassTransfer273.rawBound
#print axioms CompassTransfer273.strictBound
