/- Certify joint prices and corrections for the known pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassMixed
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem pair (p q : R) : (p+q)^2 - (p-q)^2 = 4*p*q := by
-- BEGIN_PROOF:pair
  grind
-- END_PROOF:pair

theorem mixed (m d u w : R) :
    (m+d)*(u+w) - (m-d)*(u-w) = 2*(m*w+d*u) := by
-- BEGIN_PROOF:mixed
  grind
-- END_PROOF:mixed

theorem oddTwo (q : R) : q^3 - (-q)^3 = 2*q^3 ∧ q^4 - (-q)^4 = 0 := by
-- BEGIN_PROOF:oddTwo
  grind
-- END_PROOF:oddTwo

theorem gain (h a b x y : R) (ha : a+b=0) :
    a*(x+h) + b*(y+h) = a*x + b*y := by
-- BEGIN_PROOF:gain
  have hz : (a+b)*h = 0 := by rw [ha]; grind
  grind
-- END_PROOF:gain

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem secant (b x s r u : R) (s1 : -1 ≤ s) (s2 : s ≤ 1)
    (l : -r ≤ x) (h : x ≤ r) (hi : b-s*r ≤ u) (lo : -(b-s*r) ≤ u) :
    b+x ≤ r+u+s*x ∧ -(b+x) ≤ r+u+s*x := by
-- BEGIN_PROOF:secant
  have a : 0 ≤ (1-s)*(r-x) := OrderedRing.mul_nonneg (by grind) (by grind)
  have z : 0 ≤ (1+s)*(r+x) := OrderedRing.mul_nonneg (by grind) (by grind)
  grind
-- END_PROOF:secant

theorem credit (m d p floor top : R) (h : m+d ≤ 1) (pos : 0 ≤ p)
    (hm : 0 ≤ m) (lo : floor ≤ p) (hi : p ≤ top) :
    p*d + floor*m ≤ top := by
-- BEGIN_PROOF:credit
  have a := OrderedRing.mul_le_mul_of_nonneg_right h pos
  have b := OrderedRing.mul_le_mul_of_nonneg_right lo hm
  grind
-- END_PROOF:credit

theorem slope (m s c b : R) (hm : 0 ≤ m) (hx : m ≤ 1) (hb : 0 ≤ b)
    (h : s-c ≤ b) : s*m-c*m ≤ b := by
-- BEGIN_PROOF:slope
  have a := OrderedRing.mul_le_mul_of_nonneg_right h hm
  have g := OrderedRing.mul_le_mul_of_nonneg_right hx hb
  grind
-- END_PROOF:slope

theorem addTerm (x y t a e : R) (old : x ≤ a*t) (safe : y ≤ a*e) :
    x+y ≤ a*(t+e) := by
-- BEGIN_PROOF:addTerm
  grind
-- END_PROOF:addTerm

theorem spare (x y t a e : R) (excess : x-a*t ≤ a*e-y) :
    x+y ≤ a*(t+e) := by
-- BEGIN_PROOF:spare
  grind
-- END_PROOF:spare

theorem repair (x y t b e n : R) (budget : b*t+n+1 < x)
    (debit : b*e-y ≤ 1) : b*(t+e)+n < x+y := by
-- BEGIN_PROOF:repair
  grind
-- END_PROOF:repair
end order

theorem combine (x first rest d : Nat) (bound : x ≤ first+rest)
    (price : first+rest=d) : x ≤ d := by
-- BEGIN_PROOF:combine
  omega
-- END_PROOF:combine

theorem deliver (x d actual : Nat) (v : x ≤ d) (r : actual ≤ x+2) :
    actual ≤ d+2 := by
-- BEGIN_PROOF:deliver
  omega
-- END_PROOF:deliver

variable {I J : Type}

def total (s : List I) (pay : I → Int) : Int :=
  s.foldr (fun i v => pay i + v) 0

theorem remaining (s : List I) (start k : Int) (debit : I → Int)
    (cap : ∀ i, debit i ≤ k) (surplus : k*(s.length : Int) < start) :
    0 < start - total s debit := by
-- BEGIN_PROOF:remaining
  have cost : total s debit ≤ k * (s.length : Int) := by
    clear surplus
    induction s with
    | nil => simp [total]
    | cons i t ih =>
      change debit i + total t debit ≤ k * ((t.length+1 : Nat) : Int)
      have h := cap i
      simp only [Int.natCast_add, Int.natCast_one, Int.mul_add, Int.mul_one]
      omega
  omega
-- END_PROOF:remaining

theorem paid (s : List I) (start : Int) (delta : I → Int)
    (safe : ∀ i, 0 ≤ delta i)
    (covers : 0 ≤ start ∨ ∃ i ∈ s, 0 ≤ start + delta i) :
    0 ≤ start + total s delta := by
-- BEGIN_PROOF:paid
  induction s generalizing start with
  | nil =>
    simp only [List.not_mem_nil, false_and, exists_false, or_false] at covers
    simpa [total] using covers
  | cons i t ih =>
    change 0 ≤ start + (delta i + total t delta)
    rw [← Int.add_assoc]
    apply ih
    have h := safe i
    rcases covers with h0 | ⟨j,hj,h0⟩
    · exact .inl (by omega)
    · rcases List.mem_cons.mp hj with hj | hj
      · subst j
        exact .inl h0
      · exact .inr ⟨j,hj,by omega⟩
-- END_PROOF:paid

theorem arbitrary (s : List I) (start k : Int) (debit : I → Int)
    (gap : J → Int) (delta : J → I → Int) (request : J → I → Prop)
    (cap : ∀ i, debit i ≤ k) (surplus : k*(s.length : Int) < start)
    (safe : ∀ j i, 0 ≤ delta j i)
    (cover : ∀ j i, request j i → 0 ≤ gap j + delta j i) :
    0 < start - total s debit ∧
    ∀ j, (0 ≤ gap j ∨ ∃ i ∈ s, request j i) → 0 ≤ gap j + total s (delta j) := by
-- BEGIN_PROOF:arbitrary
  refine ⟨remaining s start k debit cap surplus, ?_⟩
  intro j q
  apply paid s (gap j) (delta j) (safe j)
  rcases q with h | ⟨i,hi,h⟩
  · exact .inl h
  · exact .inr ⟨i,hi,cover j i h⟩
-- END_PROOF:arbitrary

end CompassMixed
#print axioms CompassMixed.pair
#print axioms CompassMixed.mixed
#print axioms CompassMixed.oddTwo
#print axioms CompassMixed.gain
#print axioms CompassMixed.secant
#print axioms CompassMixed.credit
#print axioms CompassMixed.slope
#print axioms CompassMixed.addTerm
#print axioms CompassMixed.spare
#print axioms CompassMixed.repair
#print axioms CompassMixed.combine
#print axioms CompassMixed.deliver
#print axioms CompassMixed.remaining
#print axioms CompassMixed.paid
#print axioms CompassMixed.arbitrary
