/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution
-/
import Std
set_option autoImplicit false
namespace Pressure65

def sum4 (f : Fin 4 → Nat) : Nat := f 0 + f 1 + f 2 + f 3

def demand (a r x z : Nat) : Nat := x * (1 + 3*r) + (a-x) + z

theorem price (a r x z : Nat) (hx : x ≤ a) :
    demand a r x z = a + x*(3*r) + z := by
-- BEGIN_PROOF:price
  unfold demand
  rw [Nat.mul_add, Nat.mul_one]
  omega
-- END_PROOF:price

theorem conservation (a b r : Nat) (x z : Fin 4 → Nat)
    (ha : sum4 x = a) (hb : sum4 z = b) (hx : ∀ i, x i ≤ a) :
    sum4 (fun i => demand a r (x i) (z i)) = a*(1+3*(r+1)) + b := by
-- BEGIN_PROOF:conservation
  have h : (fun i => demand a r (x i) (z i)) =
      (fun i => a + x i*(3*r) + z i) := by
    funext i
    exact price a r (x i) (z i) (hx i)
  rw [h, ← ha, ← hb]
  have id : 1+3*(r+1) = 4+3*r := by omega
  rw [id, Nat.mul_add]
  simp only [sum4, Nat.add_mul]
  omega
-- END_PROOF:conservation

theorem freeSplit (a bound : Nat) (x : Fin 4 → Nat)
    (ha : sum4 x = a) (h : ∀ i, x i ≤ bound) : (a+3)/4 ≤ bound := by
-- BEGIN_PROOF:freeSplit
  have h0 := h 0
  have h1 := h 1
  have h2 := h 2
  have h3 := h 3
  unfold sum4 at ha
  omega
-- END_PROOF:freeSplit

theorem shortAtlas :
    4^7 < 768*(1+3*7) ∧ 4^7 < 768*(4+3*7) ∧
    768*(4+3*8) ≤ 4^8 ∧ 4^8 < 768*4*(1+3*8) := by
-- BEGIN_PROOF:shortAtlas
  decide
-- END_PROOF:shortAtlas

theorem sparsePrefix (sites d unseen once many : Nat)
    (split : unseen+once+many = sites) (touch : once+2*many ≤ 3*d) :
    4*sites ≤ 6*d + 2*once + 8*unseen := by
-- BEGIN_PROOF:sparsePrefix
  omega
-- END_PROOF:sparsePrefix

theorem shortLinks (unseen once many : Nat)
    (split : unseen+once+many = 15) (touch : once+2*many ≤ 3*9) :
    4 < 2*once + 8*unseen := by
-- BEGIN_PROOF:shortLinks
  have h := sparsePrefix 15 9 unseen once many split touch
  omega
-- END_PROOF:shortLinks

#print axioms price
#print axioms conservation
#print axioms freeSplit
#print axioms shortAtlas
#print axioms sparsePrefix
#print axioms shortLinks
end Pressure65
