/-
When can a sequence of self-comparisons certify a learned rule?
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_sweep.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
-/
import Blind
namespace Sweep
open Blind Measurement

variable {m n u v t N d : Nat}

-- The first agreement with the starting bit is unchanged by a fixed flip.
theorem agreesZero (m d : Nat) (flip : Bool) :
    (decide (m ∣ d) ^^ flip = decide (m ∣ 0) ^^ flip) ↔ m ∣ d := by
  rw [flipped]
  simp

theorem stop (panel : Nat → Prop) (positive : ∀ m, panel m → 0 < m) :
    (∀ m, panel m → ∃ d, 0 < d ∧ d ≤ N ∧ m ∣ d) ↔
    (∀ m, panel m → m ≤ N) := by
  constructor
  · intro seen m member
    obtain ⟨d,hd,le,hit⟩ := seen m member
    exact Nat.le_trans (Nat.le_of_dvd hd hit) le
  intro bound m member
  exact ⟨m,positive _ member,bound _ member,Nat.dvd_refl _⟩

-- Four rows suffice to cover every feasible joint answer. They need
-- not be four different patterns, for example if one width divides the other.
theorem pairCoverage (hu : 1 < u) (hv : 1 < v) (lu : u ≤ N) (lv : v ≤ N)
    (d : Nat) : ∃ r, r ≤ N ∧ (u ∣ r ↔ u ∣ d) ∧ (v ∣ r ↔ v ∣ d) := by
  by_cases a : u ∣ d
  · by_cases b : v ∣ d
    · exact ⟨0,Nat.zero_le _,iff_of_true (Nat.dvd_zero _) a,iff_of_true (Nat.dvd_zero _) b⟩
    exact ⟨u,lu,iff_of_true (Nat.dvd_refl _) a,
      iff_of_false (fun h => b (Nat.dvd_trans h a)) b⟩
  by_cases b : v ∣ d
  · exact ⟨v,lv,iff_of_false (fun h => a (Nat.dvd_trans h b)) a,
      iff_of_true (Nat.dvd_refl _) b⟩
  exact ⟨1,by omega,iff_of_false (fun h => by have := Nat.dvd_one.mp h; omega) a,
    iff_of_false (fun h => by have := Nat.dvd_one.mp h; omega) b⟩

-- Arbitrary fixed polarity changes can be folded into the predicate.
def Fits (u v m N : Nat) (f : Prop → Prop → Prop) : Prop :=
  ∀ d, d ≤ N → (m ∣ d ↔ f (u ∣ d) (v ∣ d))

-- If u missed at m, the row m would agree on both inputs with either
-- row v or row 1. The required output distinguishes those rows.
theorem inputDivides (hu : 1 < u) (hv : 1 < v) (hm : 1 < m)
    (lm : m ≤ N) (other : v ≠ m) {f : Prop → Prop → Prop}
    (fit : Fits u v m N f) : u ∣ m := by
  have self := (fit m lm).mp (Nat.dvd_refl m)
  apply Classical.byContradiction
  intro missed
  by_cases hit : v ∣ m
  · have atV : ¬ u ∣ v := fun h => missed (Nat.dvd_trans h hit)
    have small := Nat.le_of_dvd (by omega : 0 < m) hit
    have rev : m ∣ v := by
      apply (fit v (by omega)).mpr
      rw [propext (iff_of_false atV missed),
          propext (iff_of_true (Nat.dvd_refl v) hit)]
      exact self
    exact other (Nat.dvd_antisymm hit rev)
  have au : ¬ u ∣ 1 := fun h => by have := Nat.dvd_one.mp h; omega
  have av : ¬ v ∣ 1 := fun h => by have := Nat.dvd_one.mp h; omega
  have one : m ∣ 1 := by
    apply (fit 1 (by omega)).mpr
    rw [propext (iff_of_false au missed),propext (iff_of_false av hit)]
    exact self
  have := Nat.dvd_one.mp one
  omega

-- A fitted, distinct, two-input gate must implement the LCM.
theorem gateLCM (hu : 1 < u) (hv : 1 < v) (hm : 1 < m) (lm : m ≤ N)
    (a : u ≠ m) (b : v ≠ m) {f : Prop → Prop → Prop}
    (fit : Fits u v m N f) : m = Nat.lcm u v := by
  have x := inputDivides hu hv hm lm b fit
  have rev : Fits v u m N (fun i j => f j i) := fit
  have y := inputDivides hv hu hm lm a rev
  have h := Nat.lcm_dvd x y
  have sm := Nat.le_of_dvd (by omega : 0 < m) h
  apply Nat.dvd_antisymm _ h
  apply (fit _ (by omega : Nat.lcm u v ≤ N)).mpr
  rw [propext (iff_of_true (Nat.dvd_lcm_left u v) x),
      propext (iff_of_true (Nat.dvd_lcm_right u v) y)]
  exact (fit m lm).mp (Nat.dvd_refl _)

theorem gateExact (hu : 1 < u) (hv : 1 < v) (hm : 1 < m)
    (lu : u ≤ N) (lv : v ≤ N) (lm : m ≤ N)
    (a : u ≠ m) (b : v ≠ m) {f : Prop → Prop → Prop}
    (fit : Fits u v m N f) (d : Nat) : m ∣ d ↔ f (u ∣ d) (v ∣ d) := by
  have eq := gateLCM hu hv hm lm a b fit
  obtain ⟨r,le,x,y⟩ := pairCoverage hu hv lu lv d
  rw [← propext x, ← propext y, ← fit r le, eq]
  have rule (z : Nat) : Nat.lcm u v ∣ z ↔ u ∣ z ∧ v ∣ z :=
    ⟨fun h => ⟨Nat.dvd_trans (Nat.dvd_lcm_left _ _) h,
                Nat.dvd_trans (Nat.dvd_lcm_right _ _) h⟩,
      fun h => Nat.lcm_dvd h.1 h.2⟩
  rw [rule,rule,x,y]

-- Eligibility is stated using attainable pairs. By pairCoverage all of
-- them occur within the sweep. On distinct columns the only possible
-- fitted rule is AND before polarity flips.
def Explained (panel : Nat → Prop) (N m : Nat) : Prop :=
  ∃ u v, panel u ∧ panel v ∧ 1 < u ∧ 1 < v ∧ u ≤ N ∧ v ≤ N ∧
    u ≠ m ∧ v ≠ m ∧ AllFour u v ∧ ∃ f, Fits u v m N f

theorem recoveredBasis (panel : Nat → Prop) (hm : 1 < m) (lm : m ≤ N)
    (complete : ∀ r, 1 < r → r ∣ m → panel r) :
    ¬ Explained panel N m ↔ Power m := by
  constructor
  · intro missing
    apply Classical.byContradiction
    intro mixed
    obtain ⟨u,v,hu,x,hv,y,h⟩ := mixedGate hm mixed
    have inputs := (h m).mp (Nat.dvd_refl _)
    have incomparable : AllFour u v := by
      apply (fourCells hu hv).mpr
      constructor
      · intro bad
        have hit := (h v).mpr ⟨bad,Nat.dvd_refl _⟩
        have := Nat.le_of_dvd (by omega : 0 < v) hit
        omega
      intro bad
      have hit := (h u).mpr ⟨Nat.dvd_refl _,bad⟩
      have := Nat.le_of_dvd (by omega : 0 < u) hit
      omega
    exact missing ⟨u,v,complete u hu inputs.1,complete v hv inputs.2,
      hu,hv,by omega,by omega,by omega,by omega,incomparable,And,fun d _ => h d⟩
  rintro ⟨p,k,hp,eq⟩ ⟨u,v,_,_,hu,hv,lu,lv,a,b,_,f,h⟩
  subst m
  have rule := gateExact hu hv hm lu lv lm a b h
  apply witnessSplit hp (k := k)
  apply (rule _).mpr
  rw [propext (witnessPair hp a), propext (witnessPair hp b)]
  exact (rule _).mp (Nat.dvd_refl _)

-- One observation short, the last button can appear to be a conjunction.
-- This is the erroneous dependency on device 922000 after undoing flips.
theorem early :
    Fits 69 24 97 96 And ∧ ¬ Fits 69 24 97 97 And := by
  constructor
  · intro d le
    constructor
    · rintro ⟨a,rfl⟩
      have : a = 0 := by omega
      simp [this]
    rintro ⟨⟨a,ha⟩,⟨b,hb⟩⟩
    have : d = 0 := by omega
    simp [this]
  intro h
  have := (h 97 (by decide)).mp (Nat.dvd_refl _)
  exact (by decide : ¬ 69 ∣ 97) this.1

#print axioms agreesZero
#print axioms stop
#print axioms pairCoverage
#print axioms inputDivides
#print axioms gateLCM
#print axioms gateExact
#print axioms recoveredBasis
#print axioms early

end Sweep
