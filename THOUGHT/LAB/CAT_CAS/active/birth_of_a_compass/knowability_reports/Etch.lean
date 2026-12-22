/-
FRAME: readout
OFF-FRAME: terminal complex projection on isolated CPU instances of NativeEigenCore
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error etch_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce the equations for a reusable edit from observed consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software interventions on fresh initializations, no pretrained model or semantic claim
-/
import Std
set_option autoImplicit false

namespace Etch

def power (x y : Rat) : Rat := x*x+y*y

-- U=x+iy and V=p+iq. These are the first two learned rows.
theorem cancel (x y p q a b : Rat) (pos : 0 < power p q)
    (realRow : power x y + power p q - power (x-p) (y-q) + 2*a*power p q = 0)
    (imagRow : power x y + power p q - power (x+q) (y-p) + 2*b*power p q = 0) :
    x + a*p - b*q = 0 ∧ y + a*q + b*p = 0 := by
-- BEGIN_PROOF:cancel
  unfold power at *
  have ha : 2*(x*p+y*q+a*(p*p+q*q)) = 0 := by grind
  have hb : 2*(y*p-x*q+b*(p*p+q*q)) = 0 := by grind
  have h1 := congrArg (fun t => t*p) ha
  have h2 := congrArg (fun t => t*q) hb
  have h3 := congrArg (fun t => t*q) ha
  have h4 := congrArg (fun t => t*p) hb
  have hx : (x+a*p-b*q)*(p*p+q*q) = 0 := by grind
  have hy : (y+a*q+b*p)*(p*p+q*q) = 0 := by grind
  have ne : p*p+q*q ≠ 0 := by grind
  exact ⟨(Rat.mul_eq_zero.mp hx).resolve_right ne, (Rat.mul_eq_zero.mp hy).resolve_right ne⟩
-- END_PROOF:cancel

-- If two edits are invisible on an old row, so is their complex combination.
theorem staysDark (x y p q a b : Rat)
    (u : x = 0 ∧ y = 0) (v : p = 0 ∧ q = 0) :
    x+a*p-b*q = 0 ∧ y+a*q+b*p = 0 := by
-- BEGIN_PROOF:staysDark
  grind
-- END_PROOF:staysDark

-- Two unknown response coordinates give equal third readings at
-- opposite unit phases when the cross term vanishes.
theorem ambiguous (a b c d r s : Rat)
    (orth : a*(c*r-d*s)+b*(c*s+d*r) = 0) :
    power (a+(c*r-d*s)) (b+(c*s+d*r)) =
      power (a-(c*r-d*s)) (b-(c*s+d*r)) := by
-- BEGIN_PROOF:ambiguous
  unfold power
  grind
-- END_PROOF:ambiguous

end Etch
#print axioms Etch.cancel
#print axioms Etch.staysDark
#print axioms Etch.ambiguous
