/-
Construct a new divisibility test when present measurements still allow a shift.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize a measurement for a surviving alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1500000

namespace Measurement

variable {m n a b x y d k L H p : Nat}

-- Only an exact division lets the rest of a pipeline see the quotient.
def passes : List Nat → Nat → Prop
  | [], _ => True
  | m :: ms, x => m ∣ x ∧ passes ms (x / m)

def width : List Nat → Nat
  | [] => 1
  | m :: ms => m * width ms

theorem pipeline (ms : List Nat) (x : Nat) : passes ms x ↔ width ms ∣ x := by
  induction ms generalizing x with
  | nil => simp [passes,width]
  | cons m ms ih =>
    simp only [passes,width,ih]
    constructor
    · rintro ⟨gate,tail⟩
      exact (Nat.dvd_div_iff_mul_dvd gate).mp tail
    intro h
    have gate := Nat.dvd_trans (Nat.dvd_mul_right m _) h
    exact ⟨gate,(Nat.dvd_div_iff_mul_dvd gate).mpr h⟩

-- Testing a common calibrated coefficient compares the two hidden preparations.
theorem compareRoot (co : m.Coprime a) (hit : m ∣ b+x*a) :
    m ∣ b+d*a+x*a ↔ m ∣ d := by
  rw [Nat.add_right_comm, Nat.dvd_add_right hit]
  exact ⟨co.dvd_of_dvd_mul_right, fun h => Nat.dvd_trans h (Nat.dvd_mul_right _ _)⟩

theorem invisible (h : m ∣ d) : m ∣ b+d*a+x*a ↔ m ∣ b+x*a := by
  rw [Nat.add_right_comm]
  exact Nat.dvd_add_left (Nat.dvd_trans h (Nat.dvd_mul_right _ _))

theorem dark (primitive : a.Coprime b) (bad : ¬ m.Coprime a) :
    ¬ m ∣ b+x*a := by
  intro hit
  have ga := Nat.gcd_dvd_right m a
  have gb := (Nat.dvd_add_left (Nat.dvd_trans ga (Nat.dvd_mul_left a x))).mp
    (Nat.dvd_trans (Nat.gcd_dvd_left m a) hit)
  have common := Nat.dvd_gcd ga gb
  rw [primitive.gcd_eq_one] at common
  exact bad (Nat.dvd_one.mp common)

def period : List Nat → Nat
  | [] => 1
  | m :: ms => Nat.lcm m (period ms)

theorem allMatch (ms : List Nat) (d : Nat) :
    (∀ m ∈ ms, m ∣ d) ↔ period ms ∣ d := by
  induction ms with
  | nil => simp [period]
  | cons m ms ih =>
    simp only [period,List.forall_mem_cons,ih]
    exact ⟨fun t => Nat.lcm_dvd t.1 t.2,
           fun h => ⟨Nat.dvd_trans (Nat.dvd_lcm_left _ _) h,
                      Nat.dvd_trans (Nat.dvd_lcm_right _ _) h⟩⟩

theorem periodPositive (ms : List Nat) (pos : ∀ m ∈ ms, 0 < m) :
    0 < period ms := by
  induction ms with
  | nil => exact Nat.zero_lt_one
  | cons m ms ih =>
    simp only [List.forall_mem_cons] at pos
    exact Nat.lcm_pos pos.1 (ih pos.2)

-- A tight criterion, including equality at the boundary.
theorem liveAlternative (ms : List Nat) (pos : ∀ m ∈ ms, 0 < m) :
    (∃ d, 0 < d ∧ d ≤ H ∧ ∀ m ∈ ms, m ∣ d) ↔ period ms ≤ H := by
  constructor
  · rintro ⟨d,hd,le,agrees⟩
    exact Nat.le_trans (Nat.le_of_dvd hd ((allMatch ms d).mp agrees)) le
  intro h
  exact ⟨period ms, periodPositive ms pos,h,(allMatch ms _).mpr (Nat.dvd_refl _)⟩

theorem stopAtZero (masks : L ∣ d) (bound : d ≤ H) (closed : H < L) : d = 0 := by
  by_cases h : d = 0
  · exact h
  have := Nat.le_of_dvd (by omega : 0 < d) masks
  omega

-- Every program separating an actual survivor must also separate 0 from L.
theorem necessaryTest (ms : List Nat) (survives : L ∣ d) (separates : ¬ passes ms d) :
    passes ms 0 ∧ ¬ passes ms L := by
  simp only [pipeline] at *
  exact ⟨Nat.dvd_zero _,fun h => separates (Nat.dvd_trans h survives)⟩

theorem strictProgress (hL : 0 < L) (hm : 0 < m) (new : ¬ m ∣ L) :
    L < Nat.lcm L m := by
  have lower := Nat.le_of_dvd (Nat.lcm_pos hL hm) (Nat.dvd_lcm_left L m)
  have higher := Nat.dvd_lcm_right L m
  have ne : Nat.lcm L m ≠ L := fun e => new (e ▸ higher)
  omega

def Prime (p : Nat) : Prop := 1 < p ∧ ∀ d, d ∣ p → d = 1 ∨ d = p

-- The same elementary descent as Resolution.primeDivisor.
theorem primeFactor (n : Nat) (hn : 1 < n) : ∃ p, Prime p ∧ p ∣ n := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases prime : Prime n
    · exact ⟨n,prime,Nat.dvd_refl _⟩
    apply Classical.byContradiction
    intro none
    apply prime
    refine ⟨hn,?_⟩
    intro d dv
    by_cases one : d = 1
    · exact .inl one
    by_cases eq : d = n
    · exact .inr eq
    have := Nat.pos_of_dvd_of_pos dv (show 0 < n by omega)
    have := Nat.le_of_dvd (show 0 < n by omega) dv
    obtain ⟨q,pr,hit⟩ := ih d (by omega) (by omega)
    exact False.elim (none ⟨q,pr,Nat.dvd_trans hit dv⟩)

theorem peel (hp : 1 < p) (n : Nat) (hn : 0 < n) :
    ∃ i r : Nat, n = p^i*r ∧ 0 < r ∧ ¬ p ∣ r := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : p ∣ n
    · obtain ⟨i,r,eq,hr,unit⟩ :=
        ih (n/p) (Nat.div_lt_self hn hp) (Nat.div_pos (Nat.le_of_dvd hn h) (by omega))
      refine ⟨i+1,r,?_,hr,unit⟩
      rw [Nat.pow_succ,Nat.mul_comm (p^i),Nat.mul_assoc,← eq,Nat.mul_div_cancel' h]
    exact ⟨0,n,by simp, hn,h⟩

theorem primeUnit (hp : Prime p) (h : ¬ p ∣ n) : p.Coprime n := by
  rcases hp.2 _ (Nat.gcd_dvd_left p n) with e|e
  · exact e
  have hit := Nat.gcd_dvd_right p n
  rw [e] at hit
  exact False.elim (h hit)

-- A composite with two different prime factors cannot first break agreement.
theorem firstPower (hm : 1 < m) (fresh : ¬ m ∣ L)
    (earlier : ∀ d, d ∣ m → d < m → d ∣ L) :
    ∃ p i : Nat, Prime p ∧ m = p^(i+1) := by
  obtain ⟨p,hp,div⟩ := primeFactor m hm
  obtain ⟨i,r,eq,hr,unit⟩ := peel hp.1 m (by omega)
  cases i with
  | zero =>
    simp at eq
    exact False.elim (unit (eq ▸ div))
  | succ i =>
    by_cases small : r = 1
    · exact ⟨p,i,hp,by simpa [small] using eq⟩
    have pp : 1 < p^(i+1) := by
      have high := hp.1
      rw [Nat.pow_succ]
      exact Nat.lt_of_lt_of_le high (Nat.le_mul_of_pos_left p (Nat.pow_pos (by omega)))
    have la : p^(i+1) < m := by
      have := Nat.mul_lt_mul_of_pos_left (show 1 < r by omega)
        (show 0 < p^(i+1) by omega)
      rw [Nat.mul_one] at this
      rw [eq]
      exact this
    have lb : r < m := by
      have h := Nat.mul_lt_mul_of_pos_right pp hr
      rw [Nat.one_mul] at h
      exact eq.symm ▸ h
    have da := earlier _ (show p^(i+1) ∣ m by rw [eq]; exact Nat.dvd_mul_right _ _) la
    have db := earlier _ (show r ∣ m by rw [eq]; exact Nat.dvd_mul_left _ _) lb
    have co := (primeUnit hp unit).pow_left (i+1)
    exact False.elim (fresh (eq.symm ▸ co.mul_dvd_of_dvd_of_dvd da db))

-- A matching measurement at the least new width multiplies the period
-- by exactly the underlying prime, including at higher prime powers.
theorem oneLevel (hp : Prime p) (old : p^k ∣ L) (fresh : ¬ p^(k+1) ∣ L) :
    Nat.lcm L (p^(k+1)) = L*p := by
  obtain ⟨z,ez⟩ := old
  rw [Nat.pow_succ] at *
  have high := hp.1
  have pos : 0 < p^k := Nat.pow_pos (by omega)
  have co : p.Coprime z := by
    apply primeUnit hp
    intro hz
    apply fresh
    rw [ez]
    exact (Nat.mul_dvd_mul_iff_left pos).mpr hz
  apply Nat.dvd_antisymm
  · apply Nat.lcm_dvd (Nat.dvd_mul_right _ _)
    rw [ez,Nat.mul_assoc]
    exact (Nat.mul_dvd_mul_iff_left pos).mpr (Nat.dvd_mul_left _ _)
  obtain ⟨t,ht⟩ := Nat.dvd_lcm_left L (p^k*p)
  have hit := Nat.dvd_lcm_right L (p^k*p)
  rw [ht,ez,Nat.mul_assoc] at hit
  have dt := co.dvd_of_dvd_mul_left ((Nat.mul_dvd_mul_iff_left pos).mp hit)
  rw [ht]
  exact Nat.mul_dvd_mul_left L dt

-- Any search space closed under taking nontrivial divisors works.
theorem leastNew (allowed : Nat → Prop) (hm : 1 < m) (fresh : ¬ m ∣ L)
    (closed : ∀ d, 1 < d → d ∣ m → allowed d)
    (minimum : ∀ d, allowed d → d < m → d ∣ L) :
    ∃ p k : Nat, Prime p ∧ m = p^(k+1) ∧ Nat.lcm L m = L*p := by
  have earlier (d : Nat) (dv : d ∣ m) (lt : d < m) : d ∣ L := by
    have := Nat.pos_of_dvd_of_pos dv (show 0 < m by omega)
    by_cases h : d = 1
    · simp [h]
    exact minimum d (closed d (by omega) dv) lt
  obtain ⟨p,k,hp,eq⟩ := firstPower hm fresh earlier
  refine ⟨p,k,hp,eq,?_⟩
  subst m
  apply oneLevel hp _ fresh
  apply earlier
  · rw [Nat.pow_succ]
    exact Nat.dvd_mul_right _ _
  have high := hp.1
  have lt := Nat.mul_lt_mul_of_pos_left high (Nat.pow_pos (n := k) (by omega : 0 < p))
  rw [Nat.mul_one] at lt
  rw [Nat.pow_succ]
  exact lt

#print axioms pipeline
#print axioms compareRoot
#print axioms invisible
#print axioms dark
#print axioms allMatch
#print axioms periodPositive
#print axioms liveAlternative
#print axioms stopAtZero
#print axioms necessaryTest
#print axioms strictProgress
#print axioms firstPower
#print axioms oneLevel
#print axioms leastNew

end Measurement
