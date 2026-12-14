/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
-/
import Std
set_option autoImplicit false
namespace Guard
variable {F S D : Type}

def fixes (fromSensor toSensor : F → S) : Prop :=
  ∀ x y, fromSensor x = fromSensor y → toSensor x = toSensor y

def sufficient (w : F → D) (a b : F → S) : Prop :=
  ∀ x y, a x = a y → b x = b y → w x = w y

-- The four reports are a = L_i, b = R_i, c = L_j, d = R_j.
-- The generator may certify one implication without its converse.
theorem swapYes (w : F → D) (a b c d : F → S)
    (ij : sufficient w a d) (ba : fixes b a) (cd : fixes c d) :
    sufficient w c b := by
-- BEGIN_PROOF:swapYes
  exact fun x y hc hb => ij x y (ba x y hb) (cd x y hc)
-- END_PROOF:swapYes

theorem swapNo (w : F → D) (a b c d : F → S)
    (ij : ¬ sufficient w a d) (ab : fixes a b) (dc : fixes d c) :
    ¬ sufficient w c b := by
-- BEGIN_PROOF:swapNo
  exact fun ji => ij (swapYes w c d a b ji dc ab)
-- END_PROOF:swapNo

theorem firstYes (w : F → D) (a b d : F → S)
    (ii : sufficient w a b) (ab : fixes a b) :
    sufficient w a d := by
-- BEGIN_PROOF:firstYes
  exact fun x y ha _ => ii x y ha (ab x y ha)
-- END_PROOF:firstYes

theorem secondYes (w : F → D) (a b c : F → S)
    (ii : sufficient w a b) (ba : fixes b a) :
    sufficient w c b := by
-- BEGIN_PROOF:secondYes
  exact fun x y _ hb => ii x y (ba x y hb) hb
-- END_PROOF:secondYes

theorem firstNo (w : F → D) (a b d : F → S)
    (ij : ¬ sufficient w a d) (ab : fixes a b) :
    ¬ sufficient w a b := by
-- BEGIN_PROOF:firstNo
  exact fun ii => ij (firstYes w a b d ii ab)
-- END_PROOF:firstNo

theorem secondNo (w : F → D) (a c d : F → S)
    (ij : ¬ sufficient w a d) (dc : fixes d c) :
    ¬ sufficient w c d := by
-- BEGIN_PROOF:secondNo
  exact fun jj => ij (secondYes w c d a jj dc)
-- END_PROOF:secondNo

#print axioms swapYes
#print axioms swapNo
#print axioms firstYes
#print axioms secondYes
#print axioms firstNo
#print axioms secondNo
end Guard
