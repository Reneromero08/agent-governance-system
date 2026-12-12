/-
Minimal fixed sets and observational equivalence for anonymous buttons.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
The verifier includes the previous Measurement development in the same
kernel run so no cached proof objects are needed.
-/
import Measurement
namespace Blind
open Measurement

variable {p k m n x y N : Nat}

def Power (m : Nat) : Prop := ∃ p k : Nat, Prime p ∧ m = p^(k+1)

def Agrees (buttons : Nat → Prop) (x y : Nat) : Prop :=
  ∀ m, buttons m → (m ∣ x ↔ m ∣ y)

def Adequate (N : Nat) (buttons : Nat → Prop) : Prop :=
  ∀ x y, Agrees buttons x y → ∀ m, 1 < m → m ≤ N → (m ∣ x ↔ m ∣ y)

-- If the pair can be separated, the least divisor giving a distinction
-- must be a prime power. This reuses the previous search theorem.
theorem powersSuffice (hm : 1 < m)
    (agree : ∀ u, u ≤ m → Power u → (u ∣ x ↔ u ∣ y)) :
    m ∣ x ↔ m ∣ y := by
  induction m using Nat.strongRecOn with
  | ind m ih =>
    have transfer (d : Nat) (h : d ∣ m) (lt : d < m) : d ∣ x ↔ d ∣ y := by
      have pos := Nat.pos_of_dvd_of_pos h (by omega : 0 < m)
      by_cases one : d = 1
      · simp [one]
      exact ih d lt (by omega) (fun u hu => agree u (by omega))
    constructor
    · intro yes
      apply Classical.byContradiction
      intro no
      have power := firstPower hm no (fun d h lt =>
        (transfer d h lt).mp (Nat.dvd_trans h yes))
      exact no ((agree m (Nat.le_refl m) power).mp yes)
    intro yes
    apply Classical.byContradiction
    intro no
    have power := firstPower hm no (fun d h lt =>
      (transfer d h lt).mpr (Nat.dvd_trans h yes))
    exact no ((agree m (Nat.le_refl m) power).mpr yes)

-- Every proper divisor of p^(k+1) already divides p^k.
theorem witnessPair (hp : Prime p) (ne : m ≠ p^(k+1)) :
    m ∣ p^k ↔ m ∣ p^(k+1) := by
  constructor
  · intro h
    rw [Nat.pow_succ]
    exact Nat.dvd_trans h (Nat.dvd_mul_right _ _)
  rintro ⟨q,hq⟩
  have high := hp.1
  have pq : p ∣ q := by
    apply Classical.byContradiction
    intro bad
    have co := (primeUnit hp bad).pow_left (k+1)
    have hit : q ∣ p^(k+1) := by rw [hq]; exact Nat.dvd_mul_left _ _
    have eq := Nat.dvd_one.mp (show q ∣ 1 by
      rw [← co.gcd_eq_one]
      exact Nat.dvd_gcd hit (Nat.dvd_refl _))
    apply ne
    rw [hq,eq,Nat.mul_one]
  obtain ⟨z,hz⟩ := pq
  refine ⟨z,?_⟩
  apply Nat.mul_right_cancel (show 0 < p by omega)
  rw [← Nat.pow_succ, hq, hz, Nat.mul_comm p z, Nat.mul_assoc]

theorem witnessSplit (hp : Prime p) : ¬ p^(k+1) ∣ p^k := by
  intro h
  have high := hp.1
  have pos : 0 < p^k := Nat.pow_pos (by omega)
  have gt := Nat.mul_lt_mul_of_pos_left high pos
  have le := Nat.le_of_dvd pos h
  rw [Nat.mul_one] at gt
  rw [Nat.pow_succ] at le
  omega

-- Arbitrary extra measurements outside the panel cannot replace a missing power.
theorem fixedBasis (buttons : Nat → Prop) :
    Adequate N buttons ↔ ∀ m, m ≤ N → Power m → buttons m := by
  constructor
  · rintro complete m bound ⟨p,k,hp,eq⟩
    subst m
    apply Classical.byContradiction
    intro missing
    have same : Agrees buttons (p^k) (p^(k+1)) :=
      fun d hd => witnessPair hp (fun e => missing (e ▸ hd))
    have high := hp.1
    have big : 1 < p^(k+1) := by
      rw [Nat.pow_succ]
      exact Nat.lt_of_lt_of_le high (Nat.le_mul_of_pos_left p (Nat.pow_pos (by omega)))
    exact witnessSplit hp ((complete _ _ same _ big bound).mpr (Nat.dvd_refl _))
  intro all x y same m hm limit
  exact powersSuffice hm (fun d le hd => same d (all d (by omega) hd))

-- A mixed width has a two-button Boolean explanation inside the panel.
def Reducible (m : Nat) : Prop :=
  ∃ u v : Nat, 1 < u ∧ u < m ∧ 1 < v ∧ v < m ∧
    ∀ d, m ∣ d ↔ u ∣ d ∧ v ∣ d

theorem mixedGate (hm : 1 < m) (mixed : ¬ Power m) : Reducible m := by
  obtain ⟨p,hp,hit⟩ := primeFactor m hm
  obtain ⟨i,r,eq,hr,bad⟩ := peel hp.1 m (by omega)
  cases i with
  | zero =>
    simp at eq
    exact False.elim (bad (eq ▸ hit))
  | succ k =>
    have high := hp.1
    have pp : 1 < p^(k+1) := by
      rw [Nat.pow_succ]
      exact Nat.lt_of_lt_of_le high (Nat.le_mul_of_pos_left p (Nat.pow_pos (by omega)))
    have big : 1 < r := by
      by_cases one : r = 1
      · exact False.elim (mixed ⟨p,k,hp,by simpa [one] using eq⟩)
      omega
    have first := Nat.mul_lt_mul_of_pos_left big (by omega : 0 < p^(k+1))
    have second := Nat.mul_lt_mul_of_pos_right pp hr
    rw [Nat.mul_one] at first
    rw [Nat.one_mul] at second
    rw [eq]
    refine ⟨p^(k+1),r,pp,first,big,second,fun d => ?_⟩
    have co := (primeUnit hp bad).pow_left (k+1)
    exact ⟨fun h => ⟨Nat.dvd_trans (Nat.dvd_mul_right _ _) h,
                    Nat.dvd_trans (Nat.dvd_mul_left _ _) h⟩,
           fun h => co.mul_dvd_of_dvd_of_dvd h.1 h.2⟩

-- With unrestricted shifts two buttons can show all four joint answers
-- exactly when neither width divides the other.
def AllFour (m n : Nat) : Prop :=
  (∃ x, m ∣ x ∧ n ∣ x) ∧ (∃ x, ¬ m ∣ x ∧ ¬ n ∣ x) ∧
  (∃ x, m ∣ x ∧ ¬ n ∣ x) ∧ (∃ x, ¬ m ∣ x ∧ n ∣ x)

theorem fourCells (hm : 1 < m) (hn : 1 < n) :
    AllFour m n ↔ ¬ m ∣ n ∧ ¬ n ∣ m := by
  constructor
  · rintro ⟨_,_,⟨x,ax,bx⟩,⟨y,ay,by'⟩⟩
    exact ⟨fun h => ay (Nat.dvd_trans h by'),fun h => bx (Nat.dvd_trans h ax)⟩
  rintro ⟨u,v⟩
  exact ⟨⟨0,Nat.dvd_zero _,Nat.dvd_zero _⟩,
         ⟨1,fun h => by have := Nat.dvd_one.mp h; omega,
            fun h => by have := Nat.dvd_one.mp h; omega⟩,
         ⟨m,Nat.dvd_refl _,v⟩,⟨n,u,Nat.dvd_refl _⟩⟩

-- Neither row reordering nor a fixed independent flip of each sensor
-- changes equality of two response patterns.
theorem flipped (u v polarity : Bool) :
    (u ^^ polarity = v ^^ polarity) ↔ u = v := by
  cases u <;> cases v <;> cases polarity <;> decide

-- Sample selection alone can create a spurious missing combination.
theorem censoredPair (valid : Nat → Prop)
    (omitted : ∀ d, valid d → ¬ (17 ∣ d ∧ 19 ∣ d)) :
    (∀ d, valid d → 17 ∣ d → ¬ 19 ∣ d) ∧
    (17 ∣ 323 ∧ 19 ∣ 323) ∧ AllFour 17 19 := by
  refine ⟨fun d h a b => omitted d h ⟨a,b⟩, by decide, ?_⟩
  exact (fourCells (by decide) (by decide)).mpr (by decide)

-- The least common multiple of the positive buttons realizes every
-- feasible local pattern, even when the original shift was zero.
theorem auditWitness (yes no : List Nat) :
    (∃ d, (∀ m ∈ yes, m ∣ d) ∧ (∀ n ∈ no, ¬ n ∣ d)) ↔
    (∀ n ∈ no, ¬ n ∣ period yes) := by
  constructor
  · rintro ⟨d,hits,misses⟩ n hn h
    exact misses n hn (Nat.dvd_trans h ((allMatch yes d).mp hits))
  intro misses
  exact ⟨period yes, (allMatch yes _).mpr (Nat.dvd_refl _), misses⟩

#print axioms powersSuffice
#print axioms witnessPair
#print axioms witnessSplit
#print axioms fixedBasis
#print axioms mixedGate
#print axioms fourCells
#print axioms flipped
#print axioms censoredPair
#print axioms auditWitness

end Blind
