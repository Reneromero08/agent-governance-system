/-
Finite identities for diagnosing a missing interaction and validating a frozen rule.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Repair.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 diagnosing and repairing a failed coordinate from fresh comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 5000000
set_option synthInstance.maxSize 4096
set_option exponentiation.threshold 10000

namespace Repair

def square (a b c d : Bool) := a ^^ b ^^ c ^^ d

-- a is an intercept. u and v are changes along two independent directions.
theorem affine_square : forall a u v : Bool,
    square a (a ^^ u) (a ^^ v) (a ^^ u ^^ v) = false := by
-- BEGIN_PROOF:affine_square
  decide +kernel
-- END_PROOF:affine_square

theorem witness : forall a u v x : Bool,
    square a (a ^^ u) (a ^^ v) x = true -> x != (a ^^ u ^^ v) := by
  decide +kernel

theorem one_product : forall a b u v s t : Bool,
    square (a && b) ((a ^^ u) && (b ^^ s)) ((a ^^ v) && (b ^^ t))
      ((a ^^ u ^^ v) && (b ^^ s ^^ t)) = ((u && t) ^^ (v && s)) := by
  decide +kernel

theorem add_square : forall a b c d e f g h : Bool,
    square (a ^^ e) (b ^^ f) (c ^^ g) (d ^^ h) =
      (square a b c d ^^ square e f g h) := by
  decide +kernel

-- A product can add at most four distinct masks to a derivative.
abbrev Terms := List (Prod Nat Nat)

def possible : Terms -> List Nat
  | [] => [0]
  | (u,v) :: ps =>
    let xs := possible ps
    xs ++ xs.map (fun x => x ^^^ u) ++ xs.map (fun x => x ^^^ v) ++
      xs.map (fun x => x ^^^ u ^^^ v)

def derivative (eval : Nat -> Bool) : Terms -> Nat
  | [] => 0
  | (u,v) :: ps =>
    (derivative eval ps ^^^ (if eval v then u else 0)) ^^^ (if eval u then v else 0)

theorem covered (eval : Nat -> Bool) (ps : Terms) :
    Membership.mem (possible ps) (derivative eval ps) := by
  induction ps with
  | nil => simp [derivative, possible]
  | cons p ps ih =>
    cases p
    rename_i u v
    cases hu : eval u <;> cases hv : eval v <;>
      simp [derivative, possible, hu, hv, ih] <;>
      grind

theorem capacity (ps : Terms) : (possible ps).length = 4^ps.length := by
-- BEGIN_PROOF:capacity
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    cases p
    rename_i u v
    simp only [possible, List.length_append, List.length_map, List.length_cons, ih, Nat.pow_succ]
    omega
-- END_PROOF:capacity

theorem four_need_one (ps : Terms) (h : 4 <= (possible ps).length) : 1 <= ps.length := by
  rw [capacity] at h
  cases e : ps.length with
  | zero => rw [e] at h; contradiction
  | succ n => omega

theorem sixteen_need_two (ps : Terms) (h : 16 <= (possible ps).length) : 2 <= ps.length := by
  rw [capacity] at h
  by_cases b : ps.length <= 1
  . have t := Nat.le_trans h (Nat.pow_le_pow_right (by decide : 0 < 4) b)
    omega
  . omega

-- Opposite truths with identical training evidence cannot both be correct.
theorem twin : forall guess truth : Bool,
    (guess == truth) = !(guess == (!truth)) := by
  decide +kernel

-- At one wrong point the match probability is bounded by 3/10.
theorem noise_bound :
    5 * 7 * 23^8 >= 2 * 8 * 25^8 := by
  decide +kernel

-- At a 3/10 null the likelihood multipliers 5/3 and 5/7 average to one.
theorem wrong_mass : 3*5*7 + 7*5*3 = 10*3*7 := by
  decide +kernel

theorem wrong_cut : forall r : Fin 129, 72 <= r.val ->
    2^25 * 3^r.val * 7^(128-r.val) <= 5^128 := by
  decide +kernel

-- The minimum number of disagreements is checked by the separate census.
theorem combined_cut (d : Nat) (h : 5 <= d) : 2^125 <= (2^25)^d := by
  have first : 2^125 <= (2^25)^5 := by decide +kernel
  exact Nat.le_trans first (Nat.pow_le_pow_right (by decide : 0 < 2^25) h)

theorem sealed_cut (r : Nat) (h : 2*5376 <= 3*r) :
    2^400 * 3^5376 <= 2^(5376+r) := by
  have low : 2^400 * 3^5376 <= 2^(5376+3584) := by decide +kernel
  exact Nat.le_trans low (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega))

end Repair

#print axioms Repair.affine_square
#print axioms Repair.witness
#print axioms Repair.one_product
#print axioms Repair.add_square
#print axioms Repair.covered
#print axioms Repair.capacity
#print axioms Repair.four_need_one
#print axioms Repair.sixteen_need_two
#print axioms Repair.twin
#print axioms Repair.noise_bound
#print axioms Repair.wrong_mass
#print axioms Repair.wrong_cut
#print axioms Repair.combined_cut
#print axioms Repair.sealed_cut
