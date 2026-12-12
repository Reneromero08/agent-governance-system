/-
Two calibrated observers. The decisions are about measured effects.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test mutual influence between calibrated observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1000000

namespace SharedWorld

variable {a b p x y t d : Nat}

-- A receiver uses t while the sender adds x multiples of the first term.
def Hit (p a b t x : Nat) : Prop := p ∣ b + (t+x)*a

theorem hitOrder (co : p.Coprime a) (hx : Hit p a b t x) (hy : Hit p a b t y)
    (bound : x < p) : x ≤ y := by
  have h := Nat.dvd_sub hx hy
  rw [Nat.add_sub_add_left, ← Nat.mul_sub_right_distrib, Nat.add_sub_add_left] at h
  have dv := co.dvd_of_dvd_mul_right h
  apply Classical.byContradiction
  intro ng
  have := Nat.le_of_dvd (by omega : 0 < x-y) dv
  omega

theorem uniqueHit (co : p.Coprime a) (hx : Hit p a b t x) (hy : Hit p a b t y)
    (bx : x < p) (by' : y < p) : x = y :=
  Nat.le_antisymm (hitOrder co hx hy bx) (hitOrder co hy hx by')

def decode (guess hit : Bool) : Bool := if hit then guess else !guess

-- Calibration guarantees a hit if the selected member of the alphabet
-- equals the receiver's guess. Distinct delivered coefficients suffice.
theorem decodeExact (co : p.Coprime a) (alphabet : Bool → Nat)
    (small : ∀ i, alphabet i < p) (distinct : alphabet false ≠ alphabet true)
    (secret guess : Bool) (cal : Hit p a b t (alphabet guess)) :
    decode guess (decide (p ∣ b + (t + alphabet secret)*a)) = secret := by
  by_cases eq : secret = guess
  · subst secret
    unfold Hit at cal
    simp [decode, cal]
  have miss : ¬ Hit p a b t (alphabet secret) := by
    intro e
    have same := uniqueHit co e cal (small _) (small _)
    cases secret <;> cases guess <;> simp_all
  unfold Hit at miss
  simp [decode, miss]
  cases secret <;> cases guess <;> simp_all

-- Fix receiver randomness and any external inputs independent of the next
-- bit. Even if earlier secrets are revealed, perfect guesses pick one word.
def perfect (g : List Bool → Bool) : List Bool → List Bool → Prop
  | _, [] => True
  | past, bit::rest => g past = bit ∧ perfect g (bit::past) rest

theorem isolatedUnique (g : List Bool → Bool) (past s t : List Bool)
    (size : s.length = t.length) (hs : perfect g past s) (ht : perfect g past t) : s = t := by
  induction s generalizing past t with
  | nil => cases t <;> simp_all
  | cons x xs ih =>
    cases t with
    | nil => simp at size
    | cons y ys =>
      simp only [perfect] at hs ht
      have eq := hs.1.symm.trans ht.1
      subst y
      rw [ih (x::past) ys (by simpa using size) hs.2 ht.2]

theorem isolatedExists (g : List Bool → Bool) (past : List Bool) (n : Nat) :
    ∃ s, s.length = n ∧ perfect g past s := by
  induction n generalizing past with
  | zero => exact ⟨[],rfl,by simp [perfect]⟩
  | succ n ih =>
    obtain ⟨s,hs,ok⟩ := ih (g past::past)
    exact ⟨g past::s, by simp [hs], by simp [perfect,ok]⟩

-- A nonzero displacement d = copies*a is invisible at every p dividing
-- copies, and at no other modulus with invertible first term and a hit.
theorem shiftedHit {copies : Nat} (co : p.Coprime a) (ok : Hit p a b t x) :
    Hit p a (b+copies*a) t x ↔ p ∣ copies := by
  unfold Hit at *
  rw [Nat.add_right_comm, Nat.dvd_add_right ok]
  exact ⟨co.dvd_of_dvd_mul_right, fun h => Nat.dvd_trans h (Nat.dvd_mul_right _ _)⟩

-- An adaptive finite program may branch on every reading. A period of zero
-- admits all positive moduli. Labels can be scrambled separately by side.
inductive Plan (period : Nat) where
  | finish (answer : Bool)
  | restart (tail : Plan period)
  | pulse (side : Bool) (label : Nat) (tail : Plan period)
  | read (side total : Bool) (modulus : Nat) (positive : 0 < modulus) (legal : modulus ∣ period)
      (next : Bool → Plan period)

variable {period : Nat}

def bit (a state : Nat) (total : Bool) (p : Nat) : Bool :=
  decide (p ∣ state + (if total then a else 0))

theorem invisible (a state : Nat) (total : Bool) (hd : p ∣ d) :
    bit a (state+d) total p = bit a state total p := by
  unfold bit
  simp only [Nat.add_right_comm state d, Nat.dvd_add_left hd]

-- The returned list includes every readout and the final answer.
def single (law : Bool → Nat → Nat) (a b : Nat) : Plan period → Nat → List Bool
  | .finish ans, _ => [ans]
  | .restart next, _ => single law a b next b
  | .pulse side m next, state => single law a b next (state+law side m*a)
  | .read _ total p _ _ next, state =>
    let h := bit a state total p
    h :: single law a b (next h) state

def pair (law : Bool → Nat → Nat) (a b c : Nat) : Plan period → Nat → Nat → List Bool
  | .finish ans, _, _ => [ans]
  | .restart next, _, _ => pair law a b c next b c
  | .pulse side m next, left, right =>
    let delta := law side m*a
    pair law a b c next (left+delta) (right+delta)
  | .read side total p _ _ next, left, right =>
    let h := bit a (if side then right else left) total p
    h :: pair law a b c (next h) left right


-- Coverage includes both possible continuations, not just the measured path.
def covered (d : Nat) : Plan period → Prop
  | .finish _ => True
  | .restart next => covered d next
  | .pulse _ _ next => covered d next
  | .read _ _ p _ _ next => p ∣ d ∧ ∀ h, covered d (next h)

theorem panelCovered (plan : Plan period) (hd : period ∣ d) : covered d plan := by
  induction plan with
  | finish _ => exact True.intro
  | restart next ih | pulse _ _ next ih => exact ih
  | read _ _ _ _ legal next ih => exact ⟨Nat.dvd_trans legal hd,ih⟩

-- Every finite adaptive plan has a common multiple, even without a
-- predetermined panel. Any multiple of it works for the entire tree.
theorem commonMultiple (plan : Plan period) :
    ∃ n : Nat, 0 < n ∧ ∀ d, n ∣ d → covered d plan := by
  induction plan with
  | finish _ => exact ⟨1,by decide,fun _ _ => True.intro⟩
  | restart next ih | pulse _ _ next ih => exact ih
  | read _ _ p hp _ next ih =>
    obtain ⟨l,hl,left⟩ := ih false
    obtain ⟨r,hr,right⟩ := ih true
    refine ⟨p*(l*r),Nat.mul_pos hp (Nat.mul_pos hl hr),?_⟩
    intro d hd
    have both := Nat.dvd_trans (Nat.dvd_mul_left (l*r) p) hd
    refine ⟨Nat.dvd_trans (Nat.dvd_mul_right _ _) hd,?_⟩
    intro h
    cases h
    · exact left d (Nat.dvd_trans (Nat.dvd_mul_right _ _) both)
    · exact right d (Nat.dvd_trans (Nat.dvd_mul_left _ _) both)

theorem adaptiveRelay (law : Bool → Nat → Nat) (a b : Nat)
    (plan : Plan period) (hd : covered d plan) (state : Nat) :
    pair law a b (b+d) plan state (state+d) = single law a b plan state := by
  induction plan generalizing state with
  | finish ans => rfl
  | restart next ih => exact ih hd b
  | pulse side m next ih =>
    simp only [pair, single, Nat.add_right_comm state d]
    exact ih hd _
  | read side total p _ _ next ih =>
    have same := invisible a state total hd.1
    cases side <;> simp only [pair, single, Bool.false_eq_true, ite_false, ite_true, same]
    all_goals rw [ih _ (hd.2 _) _]

theorem exactRelay (law : Bool → Nat → Nat) (a b : Nat) (plan : Plan 0) :
    pair law a b b plan b b = single law a b plan b :=
  adaptiveRelay law a b plan (panelCovered plan (Nat.dvd_refl 0)) b

theorem panelRelay (law : Bool → Nat → Nat) (a b : Nat) (plan : Plan period) :
    pair law a b (b+period*a) plan b (b+period*a) = single law a b plan b :=
  adaptiveRelay law a b plan (panelCovered plan (Nat.dvd_mul_right _ _)) b

-- For each finite plan there are arbitrarily distant unequal sums whose
-- synchronized readouts are identical, uniformly over all command tables.
theorem finiteAlias (plan : Plan 0) (H : Nat) :
    ∃ k : Nat, H < k ∧ ∀ (law : Bool → Nat → Nat) (a b : Nat), 0 < a →
      b < b+k*a ∧ pair law a b (b+k*a) plan b (b+k*a) = single law a b plan b := by
  obtain ⟨n,hn,ok⟩ := commonMultiple plan
  let k := n*(H+1)
  have large : H < k := Nat.lt_of_lt_of_le (Nat.lt_succ_self H)
    (Nat.le_mul_of_pos_left _ hn)
  refine ⟨k,large,?_⟩
  intro law a b ha
  have positive := Nat.mul_pos (show 0 < k by omega) ha
  have dv : n ∣ k*a := Nat.dvd_trans (Nat.dvd_mul_right n (H+1)) (Nat.dvd_mul_right k a)
  exact ⟨by omega,adaptiveRelay law a b plan (ok _ dv) b⟩

#print axioms uniqueHit
#print axioms decodeExact
#print axioms isolatedUnique
#print axioms isolatedExists
#print axioms shiftedHit
#print axioms invisible
#print axioms panelCovered
#print axioms commonMultiple
#print axioms adaptiveRelay
#print axioms exactRelay
#print axioms panelRelay
#print axioms finiteAlias

end SharedWorld
