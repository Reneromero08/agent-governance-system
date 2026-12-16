/-
FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
-/
import Std
set_option autoImplicit false
namespace Lines72

theorem bezout_nat (a b : Nat) :
    ∃ u v : Int, (Nat.gcd a b : Int) = (a:Int)*u + (b:Int)*v := by
-- BEGIN_PROOF:bezout_nat
  induction a using Nat.strongRecOn generalizing b with
  | ind a ih =>
    by_cases hz : a=0
    · exact ⟨0, 1, by simp [hz]⟩
    obtain ⟨u,v,h⟩ := ih (b%a) (Nat.mod_lt b (by omega)) a
    refine ⟨v - (↑(b/a) : Int)*u, u, ?_⟩
    have hd := congrArg Int.ofNat (Nat.mod_add_div b a)
    change (↑(b%a+a*(b/a)) : Int) = b at hd
    rw [Int.natCast_add, Int.natCast_mul] at hd
    rw [Nat.gcd_rec, h]
    grind
-- END_PROOF:bezout_nat

theorem bezout (a b : Int) :
    ∃ u v : Int, (Int.gcd a b : Int) = a*u + b*v := by
-- BEGIN_PROOF:bezout
  obtain ⟨u,v,h⟩ := bezout_nat a.natAbs b.natAbs
  unfold Int.gcd
  rcases Int.natAbs_eq a with ha | ha <;> rcases Int.natAbs_eq b with hb | hb
  · exact ⟨u,v,by grind⟩
  · exact ⟨u,-v,by grind⟩
  · exact ⟨-u,v,by grind⟩
  · exact ⟨-u,-v,by grind⟩
-- END_PROOF:bezout

-- Exactly when two physical responses agree for some shared reading.
theorem crossing (q g h z w : Int) :
    (∃ r : Int, (z+g*r)%q=(w+h*r)%q) ↔ (Int.gcd (g-h) q : Int) ∣ (w-z) := by
-- BEGIN_PROOF:crossing
  constructor
  · rintro ⟨r,hr⟩
    rw [Int.emod_eq_emod_iff_emod_sub_eq_zero, ← Int.dvd_iff_emod_eq_zero] at hr
    obtain ⟨k,hk⟩ := hr
    obtain ⟨a,ha⟩ := Int.gcd_dvd_left (g-h) q
    obtain ⟨b,hb⟩ := Int.gcd_dvd_right (g-h) q
    exact ⟨a*r-b*k, by grind⟩
  · rintro ⟨m,hm⟩
    obtain ⟨u,v,hb⟩ := bezout (g-h) q
    refine ⟨u*m, ?_⟩
    rw [Int.emod_eq_emod_iff_emod_sub_eq_zero, ← Int.dvd_iff_emod_eq_zero]
    exact ⟨-v*m, by grind⟩
-- END_PROOF:crossing

-- To rule out crossing it suffices to find a shared slope modulus
-- dividing the clock at which the intercepts disagree.
theorem preserve (q g h z w b : Int)
    (clock : b ∣ q) (same : b ∣ g-h) (split : ¬ b ∣ w-z) :
    ∀ r : Int, (z+g*r)%q ≠ (w+h*r)%q := by
-- BEGIN_PROOF:preserve
  intro r hr
  apply split
  rw [Int.emod_eq_emod_iff_emod_sub_eq_zero, ← Int.dvd_iff_emod_eq_zero] at hr
  have d := Int.dvd_sub (Int.dvd_mul_of_dvd_left (c := r) same) (Int.dvd_trans clock hr)
  have h1 : (g-h)*r-(z+g*r-(w+h*r))=w-z := by grind
  rwa [h1] at d
-- END_PROOF:preserve

-- Changing the common phase never changes this residue, even after
-- each measured output has been reduced to a physical clock symbol.
theorem fixed_gap (q b g h z w r : Int)
    (clock : b ∣ q) (same : b ∣ g-h) :
    ((z+g*r)%q - (w+h*r)%q)%b=(z-w)%b := by
-- BEGIN_PROOF:fixed_gap
  have u := Int.emod_add_mul_ediv (z+g*r) q
  have v := Int.emod_add_mul_ediv (w+h*r) q
  rw [Int.emod_eq_emod_iff_emod_sub_eq_zero, ← Int.dvd_iff_emod_eq_zero]
  obtain ⟨a,ha⟩ := clock
  obtain ⟨d,hd⟩ := same
  exact ⟨d*r+a*((w+h*r)/q-(z+g*r)/q),by grind⟩
-- END_PROOF:fixed_gap

theorem calibration_twin (u g x delta : Int) :
    (u-delta*x)+(g+delta)*x=u+g*x ∧
    (u-delta*x)+(g+delta)*(x+1)=u+g*(x+1)+delta := by
-- BEGIN_PROOF:calibration_twin
  constructor <;> grind
-- END_PROOF:calibration_twin

#print axioms bezout_nat
#print axioms bezout
#print axioms crossing
#print axioms preserve
#print axioms fixed_gap
#print axioms calibration_twin
end Lines72
