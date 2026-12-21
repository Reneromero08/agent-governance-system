/-
FRAME: readout
OFF-FRAME: inferring a reachable interference space and constructing a complete correction
CARRIER: catalytic_tape
REPRO: python3 -B audit_weir.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from the geometry of failed controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact linear software bench, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Weir

-- A fixed batch of nested-or-disjoint tests can encode each nonempty
-- answer by one positive test implying all the others.
theorem code {X I : Type} (yes : X → I → Prop) (x y : X) (i : I)
    (hx : yes x i) (hy : yes y i)
    (ax : ∀ j, yes x j → ∀ z, yes z i → yes z j)
    (ay : ∀ j, yes y j → ∀ z, yes z i → yes z j) :
    ∀ j, yes x j ↔ yes y j := by
-- BEGIN_PROOF:code
  intro j
  exact ⟨fun p => ax j p y hy, fun p => ay j p x hx⟩
-- END_PROOF:code

def mid (a b : Nat) := (a+b+1)/2

theorem pair (a b : Nat) : a*b ≤ mid a b * mid a b := by
-- BEGIN_PROOF:pair
  have step (x y m : Nat) (h : x ≤ m) (s : x+y ≤ m+m) : x*y ≤ m*m := by
    obtain ⟨k,hk⟩ := Nat.exists_eq_add_of_le h
    subst m
    have t : y ≤ x+(k+k) := by omega
    apply Nat.le_trans (Nat.mul_le_mul_left x t)
    simp only [Nat.add_mul, Nat.mul_add, Nat.mul_comm k x]
    omega
  unfold mid
  by_cases h : a ≤ b
  · apply step <;> omega
  · rw [Nat.mul_comm a b]
    apply step <;> omega
-- END_PROOF:pair

def quad (a b c d : Nat) := mid (mid a b) (mid c d)

theorem four (a b c d : Nat) :
    (a*b)*(c*d) ≤ quad a b c d ^ 4 := by
-- BEGIN_PROOF:four
  let u := mid a b
  let v := mid c d
  have p := pair u v
  calc
    _ ≤ (u*u)*(v*v) := Nat.mul_le_mul (pair a b) (pair c d)
    _ = (u*v)*(u*v) := by ac_rfl
    _ ≤ (mid u v * mid u v)*(mid u v * mid u v) := Nat.mul_le_mul p p
    _ = _ := by simp only [quad, u, v, Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
-- END_PROOF:four

-- The seven (batch size + 1) factors sum to at most 10,007.
-- Add one dummy factor so we can pair off the product three times.
theorem seven (a b c d e f g : Nat)
    (cap : a+b+c+d+e+f+g ≤ 10007) :
    ((a*b)*(c*d))*((e*f)*g) < 4*3^47 := by
-- BEGIN_PROOF:seven
  let u := quad a b c d
  let v := quad e f g 1430
  have t : mid u v ≤ 1433 := by
    simp only [u,v,quad,mid]
    omega
  have h := Nat.le_trans (pair u v) (Nat.mul_le_mul t t)
  have bound : ((a*b)*(c*d))*((e*f)*g)*1430 ≤ (1433*1433)^4 := by
    calc
      _ = ((a*b)*(c*d))*((e*f)*(g*1430)) := by ac_rfl
      _ ≤ u^4 * v^4 := Nat.mul_le_mul (four a b c d) (four e f g 1430)
      _ = (u*v)^4 := by simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
      _ ≤ _ := Nat.pow_le_pow_left h 4
  omega
-- END_PROOF:seven

theorem eight : 4*3^5 + 7*3^6 = (6075 : Nat) ∧ (6075 : Nat) ≤ 10000 := by
-- BEGIN_PROOF:eight
  decide
-- END_PROOF:eight

end Weir
#print axioms Weir.code
#print axioms Weir.pair
#print axioms Weir.four
#print axioms Weir.seven
#print axioms Weir.eight
