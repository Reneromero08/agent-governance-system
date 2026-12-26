/-
One independent validation and the coverage of a private audit.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Strategy.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std

set_option autoImplicit false
namespace Strategy

-- Each error term is in common squared-denominator units.
def err (a y : Int) := (a-y)*(a-y)

theorem single_site (a b y : Int) :
    err a y - err b y = (a-b)*(a+b-2*y) := by
  unfold err
  grind

def total (sites : List Nat) (loss : Nat -> Int) := (sites.map loss).sum

-- Conditional on the next public view, compare two predictions fixed
-- before the validation site is drawn. The uniform numerator is exact.
theorem uniform_gain (sites : List Nat) (old new : Nat -> Int) :
    total sites (fun j => old j - new j) = total sites old - total sites new := by
-- BEGIN_PROOF:uniform_gain
  unfold total
  induction sites with
  | nil => simp
  | cons j js ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega
-- END_PROOF:uniform_gain

-- Pair validation over the full face, including every possible
-- site exactly once. Divide both sides by 16 and the common scale.
theorem gain_mean (old new truth : Nat -> Int) :
    total (List.range 16) (fun j => err (old j) (truth j) - err (new j) (truth j)) =
      total (List.range 16) (fun j => err (old j) (truth j)) -
      total (List.range 16) (fun j => err (new j) (truth j)) := by
  exact uniform_gain _ (fun j => err (old j) (truth j)) (fun j => err (new j) (truth j))

theorem threshold (a d t : Nat) (h : 0 < d) :
    t <= 100*a/d <-> t*d <= 100*a := by
  exact Nat.le_div_iff_mul_le h

-- For each of 65536 private action draws, count changed sites hit
-- across the 16 equally likely private locations. The targeted site
-- may itself depend on the earlier history.
def hits (audits changed : Nat) (exposed : Bool) :=
  audits*changed + (65536-audits)*(if exposed then 16 else 0)

theorem audit_count (audits changed : Nat) (exposed : Bool) :
    audits*changed <= hits audits changed exposed := by
-- BEGIN_PROOF:audit_count
  unfold hits
  exact Nat.le_add_right _ _
-- END_PROOF:audit_count

theorem known_blind (audits changed : Nat) :
    hits audits changed false = audits*changed := by
  simp [hits]

theorem weak_swap (audits : Nat) :
    hits audits 8 false = 4*hits audits 2 false := by
  rw [known_blind, known_blind]
  omega

theorem probe_total (sensors : Nat) :
    sensors*48*256 + sensors*256 = sensors*12544 := by
  omega

end Strategy

#print axioms Strategy.single_site
#print axioms Strategy.uniform_gain
#print axioms Strategy.gain_mean
#print axioms Strategy.threshold
#print axioms Strategy.audit_count
#print axioms Strategy.known_blind
#print axioms Strategy.weak_swap
#print axioms Strategy.probe_total
