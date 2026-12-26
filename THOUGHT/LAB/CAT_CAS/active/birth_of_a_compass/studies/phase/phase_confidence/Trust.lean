/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
Use a common scale for probabilities and probability-weighted capital.
Finite trees may split a many-way question into binary additions.
-/
import Std
set_option autoImplicit false
namespace Trust

def weight (high adjacent : Bool) : Nat :=
  if high then (if adjacent then 15 else 1) else (if adjacent then 1 else 9)

theorem flat (b : Bool) : 4 * weight true b + 7 * weight false b = 67 := by
  cases b <;> decide

def tickets (xs : List Bool) : Nat :=
  (xs.map fun b => 4 * weight true b + 7 * weight false b).prod

theorem erase (xs : List Bool) : tickets xs = 67 ^ xs.length := by
  induction xs with
  | nil => simp [tickets]
  | cons a xs ih =>
    change (4 * weight true a + 7 * weight false a) * tickets xs = _
    rw [flat, ih, List.length_cons, Nat.pow_succ, Nat.mul_comm]

theorem lawValue (p b : Bool) : weight p b = 15 ↔ p = true ∧ b = true := by
  cases p <;> cases b <;> decide

-- For any tag labeling with some high tag, knowing the exact
-- conditional law recovers the incidence relation.
theorem discover {Z X : Type} (p q : Z → Bool) (a b : X → Bool)
    (hp : ∃ z, p z = true) (hq : ∃ z, q z = true)
    (same : ∀ z x, weight (p z) (a x) = weight (q z) (b x)) :
    ∀ x, a x = b x := by
  obtain ⟨i, hi⟩ := hp
  obtain ⟨j, hj⟩ := hq
  intro x
  have ab (h : a x = true) : b x = true := by
    have v := (lawValue (p i) (a x)).mpr ⟨hi, h⟩
    rw [same] at v
    exact ((lawValue _ _).mp v).2
  have ba (h : b x = true) : a x = true := by
    have v := (lawValue (q j) (b x)).mpr ⟨hj, h⟩
    rw [← same] at v
    exact ((lawValue _ _).mp v).2
  cases ha : a x <;> cases hb : b x <;> simp_all

-- Each pair is (forecast weight, child capital multiplied by path
-- probability). B is the share of the parent capital for this group.
def total (xs : List (Nat × Nat)) := (xs.map Prod.fst).sum
def spent (xs : List (Nat × Nat)) := (xs.map Prod.snd).sum

theorem conservation (xs : List (Nat × Nat)) (Q B : Nat)
    (pay : ∀ x ∈ xs, x.2 * Q ≤ B * x.1) :
    spent xs * Q ≤ B * total xs := by
  induction xs with
  | nil => simp [spent, total]
  | cons a xs ih =>
    have h := pay a (by simp)
    have rest := ih (fun x hx => pay x (by simp [hx]))
    change (a.2 + spent xs) * Q ≤ B * (a.1 + total xs)
    rw [Nat.add_mul, Nat.mul_add]
    exact Nat.add_le_add h rest

theorem groups (xs : List (Nat × Nat)) (B : Nat)
    (pos : 0 < total xs)
    (pay : ∀ x ∈ xs, x.2 * total xs ≤ B * x.1) : spent xs ≤ B := by
  exact Nat.le_of_mul_le_mul_right (conservation xs (total xs) B pay) pos

theorem average (a b : List (Nat × Nat)) (A B : Nat)
    (ha : 0 < total a) (hb : 0 < total b)
    (pa : ∀ x ∈ a, x.2 * total a ≤ A * x.1)
    (pb : ∀ x ∈ b, x.2 * total b ≤ B * x.1) :
    spent a + spent b ≤ A + B :=
  Nat.add_le_add (groups a A ha pa) (groups b B hb pb)

-- At each node p is the scaled probability of reaching the node.
-- w is p times the current capital against the true map.
inductive Tree where
  | last : Nat → Nat → Tree
  | fork : Nat → Nat → Tree → Tree → Tree

def bank : Tree → Nat
  | .last _ w => w
  | .fork _ w _ _ => w

def legal : Tree → Prop
  | .last _ _ => True
  | .fork _ w l r => bank l + bank r ≤ w ∧ legal l ∧ legal r

-- Stop charging a path at its first threshold event.
def hit (k : Nat) : Tree → Nat
  | .last p w => if k * p ≤ w then p else 0
  | .fork p w l r => if k * p ≤ w then p else hit k l + hit k r

theorem bound (t : Tree) (k : Nat) (h : legal t) : k * hit k t ≤ bank t := by
  induction t with
  | last p w =>
    simp only [hit, bank]
    split <;> omega
  | fork p w l r hl hr =>
    simp only [hit, bank]
    split
    · assumption
    · rw [Nat.mul_add]
      exact Nat.le_trans (Nat.add_le_add (hl h.2.1) (hr h.2.2)) h.1

theorem risk (t : Tree) (p errors : Nat) (h : legal t) (start : bank t ≤ p)
    (included : errors ≤ hit 100 t) : 100 * errors ≤ p :=
  Nat.le_trans (Nat.mul_le_mul_left _ included) (Nat.le_trans (bound t 100 h) start)

-- Each account is represented at unit initial capital. It actually
-- receives one fifth. The first-hit events need not be independent.
theorem five (a b c d e : Tree) (p errors : Nat)
    (ha : legal a) (hb : legal b) (hc : legal c) (hd : legal d) (he : legal e)
    (start : bank a + bank b + bank c + bank d + bank e ≤ 5*p)
    (included : errors ≤ hit 500 a + hit 500 b + hit 500 c + hit 500 d + hit 500 e) :
    100 * errors ≤ p := by
  have h1 := bound a 500 ha
  have h2 := bound b 500 hb
  have h3 := bound c 500 hc
  have h4 := bound d 500 hd
  have h5 := bound e 500 he
  omega

theorem firstFailure {D Y : Type} (d : D) (read : D → Y) (y : Y) (kept : D → Prop)
    (unanimous : ∀ i, kept i → read i = y) (wrong : read d ≠ y) : ¬ kept d :=
  fun h => wrong (unanimous d h)

theorem common (a b now K : Int) :
    K ≤ now - min a b ↔ K ≤ now - a ∨ K ≤ now - b := by
  rcases Int.le_total a b with h|h
  · rw [Int.min_eq_left h]
    exact ⟨Or.inl, Or.rec id (fun v => Int.le_trans v (Int.sub_le_sub_left h now))⟩
  · rw [Int.min_eq_right h]
    exact ⟨Or.inr, Or.rec (fun v => Int.le_trans v (Int.sub_le_sub_left h now)) id⟩

theorem coherent {D Y X : Type} (a b : D) (record : D → X) (choice : D → Y)
    (same : record a = record b) (opposite : choice a ≠ choice b) (f : X → Y) :
    ¬ (f (record a) = choice a ∧ f (record b) = choice b) := by
  rintro ⟨h, g⟩
  exact opposite (h.symm.trans ((congrArg f same).trans g))

end Trust
#print axioms Trust.flat
#print axioms Trust.erase
#print axioms Trust.lawValue
#print axioms Trust.discover
#print axioms Trust.conservation
#print axioms Trust.groups
#print axioms Trust.average
#print axioms Trust.bound
#print axioms Trust.risk
#print axioms Trust.five
#print axioms Trust.firstFailure
#print axioms Trust.common
#print axioms Trust.coherent
