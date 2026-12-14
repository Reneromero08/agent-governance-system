/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
-/
import Std
set_option autoImplicit false

namespace Promotion

-- Each leaf carries its reply to a candidate observation and the
-- number of times this possibility occurs in a population.
inductive Tree where
  | leaf (reply : Bool) (count : Nat)
  | fork (left right : Tree)

def volume : Tree → Nat
  | .leaf _ n => n
  | .fork l r => volume l + volume r

def exposed (b : Bool) : Tree → Nat
  | .leaf v n => if v = b then n else 0
  | .fork l r => exposed b l + exposed b r

def cost : Tree → Nat
  | .leaf _ _ => 0
  | .fork l r => volume l + volume r + cost l + cost r

def retained (b : Bool) : Tree → Nat
  | .leaf _ _ => 0
  | .fork l r =>
    (if exposed b l = 0 ∨ exposed b r = 0 then 0 else exposed b l + exposed b r) +
      retained b l + retained b r

def skipped (b : Bool) : Tree → Nat
  | .leaf _ _ => 0
  | .fork l r =>
    (if exposed b l = 0 ∨ exposed b r = 0 then exposed b l + exposed b r else 0) +
      skipped b l + skipped b r

theorem split (t : Tree) : exposed false t + exposed true t = volume t := by
-- BEGIN_PROOF:split
  induction t with
  | leaf v n => cases v <;> simp [exposed, volume]
  | fork l r hl hr =>
    simp only [exposed, volume]
    omega
-- END_PROOF:split

theorem conserve (t : Tree) :
    retained false t + retained true t + skipped false t + skipped true t = cost t := by
-- BEGIN_PROOF:conserve
  induction t with
  | leaf v n => rfl
  | fork l r hl hr =>
    have lmass := split l
    have rmass := split r
    simp only [retained, skipped, cost]
    by_cases hf : exposed false l = 0 ∨ exposed false r = 0 <;>
      by_cases ht : exposed true l = 0 ∨ exposed true r = 0 <;>
      simp only [hf, ht, ↓reduceIte] <;> omega
-- END_PROOF:conserve

def after (t : Tree) := volume t + retained false t + retained true t
def savings (t : Tree) := skipped false t + skipped true t

theorem promote (t : Tree) : after t + savings t = cost t + volume t := by
-- BEGIN_PROOF:promote
  have h := conserve t
  unfold after savings
  omega
-- END_PROOF:promote

theorem pays (t : Tree) : after t < cost t ↔ volume t < savings t := by
-- BEGIN_PROOF:pays
  have h := promote t
  omega
-- END_PROOF:pays

#print axioms split
#print axioms conserve
#print axioms promote
#print axioms pays
end Promotion
