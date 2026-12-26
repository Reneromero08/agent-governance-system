/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes
The finite input table is checked against Python in proof_calibration.py.
Rows aggregate equal corner, edge, prior error count and both possible replies.
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 800000
namespace Calibration

variable {D E Y : Type}

-- The newest observation is at the front. A dictionary can use its
-- one exception now exactly when it was previously clean.
def misses (fit : D → E → Bool) (d : D) : List E → Nat
  | [] => 0
  | e :: es => misses fit d es + if fit d e then 0 else 1

def keep (fit : D → E → Bool) (d : D) : List E → Prop × Prop
  | [] => (True, True)
  | e :: es =>
    let s := keep fit d es
    (s.1 ∧ fit d e = true, (s.2 ∧ fit d e = true) ∨ s.1)

theorem invariant (fit : D → E → Bool) (d : D) (es : List E) :
    ((keep fit d es).1 ↔ misses fit d es = 0) ∧
    ((keep fit d es).2 ↔ misses fit d es ≤ 1) := by
  induction es with
  | nil => simp [keep, misses]
  | cons e es ih =>
    cases h : fit d e <;> simp [keep, misses, h, ih.1, ih.2] <;> omega

def Agrees (fit : D → E → Bool) (es : List E) (read : D → Y) (y : Y) : Prop :=
  ∀ d, (keep fit d es).2 → read d = y

theorem sound (fit : D → E → Bool) (es : List E) (read : D → Y) (d : D) (y : Y)
    (budget : misses fit d es ≤ 1) (release : Agrees fit es read y) : read d = y :=
  release d ((invariant fit d es).2.mpr budget)

theorem refuse (fit : D → E → Bool) (es : List E) (read : D → Y) (a b : D)
    (ha : misses fit a es ≤ 1) (hb : misses fit b es ≤ 1) (h : read a ≠ read b) :
    ¬ ∃ y, Agrees fit es read y := by
  rintro ⟨y, cert⟩
  exact h ((sound fit es read a y ha cert).trans (sound fit es read b y hb cert).symm)

theorem passive (weight : D → E → Nat) (positive : ∀ d e, 0 < weight d e)
    (d : D) (es : List E) : 0 < (es.map (weight d)).prod := by
  induction es with
  | nil => simp
  | cons e es ih =>
    rw [List.map_cons, List.prod_cons]
    exact Nat.mul_pos (positive d e) ih

theorem repeated (fit : D → E → Bool) (d : D) (e : E) :
    (keep fit d [e,e]).2 ↔ fit d e = true := by
  rw [(invariant fit d [e,e]).2]
  cases h : fit d e <;> simp [misses, h]

theorem twoBad (fit : D → E → Bool) (d : D) (e : E) (h : fit d e = false) :
    misses fit d [e,e] = 2 ∧ ¬ (keep fit d [e,e]).2 := by
  simp [misses, repeated, h]

-- A draw with conditional multiplicity k has k^n explanations for
-- n repetitions. The first two moments determine all these powers.
theorem cardLaw (k n : Nat) (bound : k ≤ 2) :
    k^(n+3) + 2 * k^(n+1) = 3 * k^(n+2) := by
  have : k = 0 ∨ k = 1 ∨ k = 2 := by omega
  rcases this with e | e | e <;>
    rw [e, Nat.pow_succ _ (n+2), Nat.pow_succ _ (n+1), Nat.pow_succ _ n] <;> omega

-- The table contains every surviving chart after ten probes,
-- grouped by information used by the two branches.
structure Row where
  c : Nat
  e : Nat
  faults : Nat
  fits3 : Bool
  fits11 : Bool
  count : Nat

def data : List Row := [
  ⟨0, 0, 0, true, true, 4⟩,
  ⟨0, 0, 1, false, false, 12⟩,
  ⟨0, 0, 1, false, true, 4⟩,
  ⟨0, 0, 1, true, false, 4⟩,
  ⟨1, 0, 1, false, true, 8⟩,
  ⟨1, 3, 1, false, false, 4⟩,
  ⟨3, 3, 1, false, false, 8⟩,
  ⟨3, 3, 1, true, false, 8⟩]

def after (reply : Row → Bool) (test : Row → Bool) : Nat :=
  (data.map fun r =>
    if (r.faults + (if reply r then 0 else 1) ≤ 1) ∧ test r then r.count else 0).sum

def group (a b : Nat) (r : Row) := r.c == a && r.e == b

theorem census :
    (data.map Row.count).sum = 52 ∧
    after Row.fits3 (fun _ => true) = 16 ∧ after Row.fits11 (fun _ => true) = 16 ∧
    after Row.fits3 (fun r => r.faults == 0 && r.fits3) = 4 ∧
    after Row.fits11 (fun r => r.faults == 0 && r.fits11) = 4 := by decide

theorem fork :
    after Row.fits3 (group 0 0) = 8 ∧ after Row.fits3 (group 3 3) = 8 ∧
    after Row.fits11 (group 0 0) = 8 ∧ after Row.fits11 (group 1 0) = 8 := by decide

theorem strict :
    199103318844 < 442159578688 ∧ 506868309847 > 472101102316 ∧
    626389951782 < 930489694892 := by decide

theorem different :
    130 < 214 ∧ 170 < 366 ∧ 12 * 138 = 1656 ∧ 144 * 138 = 19872 := by decide

end Calibration

#print axioms Calibration.invariant
#print axioms Calibration.sound
#print axioms Calibration.refuse
#print axioms Calibration.passive
#print axioms Calibration.repeated
#print axioms Calibration.twoBad
#print axioms Calibration.cardLaw
#print axioms Calibration.census
#print axioms Calibration.fork
#print axioms Calibration.strict
#print axioms Calibration.different
