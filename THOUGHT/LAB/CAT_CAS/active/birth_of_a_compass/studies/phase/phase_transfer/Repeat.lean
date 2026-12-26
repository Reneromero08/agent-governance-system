/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
Finite unnormalized sums. Each population contributes weight zero
or two to the power of its accumulated number of phase changes.
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1200000
namespace Repeat

variable {X E : Type}

def mass (xs : List X) (f : X → Nat) := (xs.map f).sum

theorem congr (xs : List X) (f g : X → Nat) (h : ∀ i ∈ xs, f i = g i) :
    mass xs f = mass xs g := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    have ha := h a (by simp)
    have ht := ih (fun i hi => h i (by simp [hi]))
    simp only [mass, List.map_cons, List.sum_cons] at *
    rw [ha, ht]

theorem plus (xs : List X) (f g : X → Nat) :
    mass xs (fun x => f x + g x) = mass xs f + mass xs g := by
  induction xs with
  | nil => simp [mass]
  | cons a xs ih =>
    simp only [mass, List.map_cons, List.sum_cons] at *
    omega

theorem scale (xs : List X) (f : X → Nat) (c : Nat) :
    mass xs (fun x => f x * c) = mass xs f * c := by
  induction xs with
  | nil => simp [mass]
  | cons a xs ih =>
    simp only [mass, List.map_cons, List.sum_cons] at *
    rw [ih, Nat.add_mul]

theorem vanish (xs : List X) (f : X → Nat) :
    mass xs f = 0 ↔ ∀ i ∈ xs, f i = 0 := by
  induction xs with
  | nil => simp [mass]
  | cons a xs ih =>
    change f a + mass xs f = 0 ↔ _
    simp [ih]

def dot (xs : List X) (p f : X → Nat) := mass xs (fun x => p x * f x)

def Same (xs : List X) (p q f : X → Nat) :=
  dot xs p f * mass xs q = dot xs q f * mass xs p

theorem linear (xs : List X) (p f g : X → Nat) :
    dot xs p (fun i => f i + g i) = dot xs p f + dot xs p g := by
  simp only [dot, Nat.mul_add]
  exact plus _ _ _

theorem constant (xs : List X) (p q : X → Nat) (c : Nat) :
    Same xs p q (fun _ => c) := by
  unfold Same dot
  rw [scale, scale]
  ac_rfl

theorem addition {xs : List X} {p q f g : X → Nat} (a : Same xs p q f) (b : Same xs p q g) :
    Same xs p q (fun i => f i + g i) := by
  unfold Same at *
  rw [linear, linear, Nat.add_mul, Nat.add_mul, a, b]

theorem cancel {xs : List X} {p q f g : X → Nat}
    (a : Same xs p q (fun i => f i + g i)) (b : Same xs p q g) : Same xs p q f := by
  unfold Same at *
  rw [linear, linear, Nat.add_mul, Nat.add_mul, b] at a
  exact Nat.add_right_cancel a

theorem replace {xs : List X} {p q f g : X → Nat}
    (a : Same xs p q f) (eq : ∀ i ∈ xs, f i = g i) : Same xs p q g := by
  unfold Same dot at *
  rw [congr xs (fun i => p i * g i) (fun i => p i * f i) (by
        intro i hi
        rw [eq i hi]),
      congr xs (fun i => q i * g i) (fun i => q i * f i) (by
        intro i hi
        rw [eq i hi])]
  exact a

-- An arity k in {0,1,2} contributes k to the first forecast, and
-- k squared to the chance of the same edge on the next two draws.
def miss (k : Nat) := if k = 0 then 2 else 0

theorem polynomial (k : Nat) (h : k ≤ 2) :
    2 + k*k = miss k + (k+k+k) := by
  have : k = 0 ∨ k = 1 ∨ k = 2 := by omega
  rcases this with e | e | e <;> rw [e] <;> decide

theorem missingMass {xs : List X} {p q k : X → Nat}
    (bound : ∀ i ∈ xs, k i ≤ 2)
    (one : Same xs p q k) (two : Same xs p q (fun i => k i * k i)) :
    Same xs p q (fun i => miss (k i)) := by
  apply cancel _ (addition (addition one one) one)
  exact replace (addition (constant xs p q 2) two) (fun i hi => polynomial _ (bound i hi))

theorem forced {xs : List X} {p q k : X → Nat}
    (positive : mass xs p > 0) (bound : ∀ i ∈ xs, k i ≤ 2)
    (one : Same xs p q k) (two : Same xs p q (fun i => k i * k i))
    (required : ∀ i ∈ xs, p i > 0 → k i > 0) :
    ∀ i ∈ xs, q i > 0 → k i > 0 := by
  have a := missingMass bound one two
  have b : dot xs p (fun i => miss (k i)) = 0 := by
    apply (vanish _ _).mpr
    intro i hi
    by_cases h : p i = 0
    · simp [h]
    · have hpos := required i hi (by omega)
      simp [miss, Nat.ne_of_gt hpos]
  unfold Same at a
  rw [b, Nat.zero_mul] at a
  have eq := (Nat.mul_eq_zero.mp a.symm).resolve_right (Nat.ne_of_gt positive)
  intro i hi hq
  have hz := (vanish xs (fun x => q x * miss (k x))).mp eq i hi
  by_cases hk : k i = 0
  · simp [miss, hk] at hz
    omega
  · omega

-- On a common support each earlier edge contributes k minus one
-- to its history exponent. Thus its mean is fixed by the forecasts.
def ticks (k : E → X → Nat) (h : List E) (i : X) :=
  mass h (fun e => k e i - 1)

theorem tickMean {xs : List X} {p q : X → Nat} (k : E → X → Nat) (h : List E)
    (common : ∀ e ∈ h, ∀ i ∈ xs, k e i > 0)
    (one : ∀ e, Same xs p q (k e)) :
    Same xs p q (ticks k h) := by
  induction h with
  | nil => exact constant xs p q 0
  | cons e h ih =>
    have he : Same xs p q (fun i => k e i - 1) := by
      apply cancel _ (constant xs p q 1)
      apply replace (one e)
      intro i hi
      have := common e (by simp) i hi
      omega
    exact addition he (ih (fun a ha => common a (by simp [ha])))

def w (f : X → Nat) (i : X) := 2 ^ f i

def pair (u v : Nat) := 2^u*u + 2^v*v
def swap (u v : Nat) := 2^u*v + 2^v*u

theorem strict {u v : Nat} (h : u < v) : swap u v < pair u v := by
  have a : 2^u < 2^v := Nat.pow_lt_pow_right (by decide) h
  have b := Nat.mul_lt_mul_of_pos_right a (Nat.sub_pos_of_lt h)
  have q : v = u + (v-u) := (Nat.add_sub_of_le (Nat.le_of_lt h)).symm
  unfold swap pair
  rw [show 2^u*v = 2^u*u+2^u*(v-u) by rw [← Nat.mul_add, ← q],
      show 2^v*v = 2^v*u+2^v*(v-u) by rw [← Nat.mul_add, ← q]]
  omega

def loss (u v : Nat) := pair u v - swap u v

theorem ordered (u v : Nat) :
    pair u v = loss u v + swap u v ∧ (loss u v = 0 ↔ u = v) := by
  unfold loss
  rcases Nat.lt_trichotomy u v with lt | eq | gt
  · have := strict lt
    omega
  · subst v
    simp [pair, swap]
  · have := strict gt
    unfold pair swap at *
    omega

def tile (xs : List X) (f g a b : X → Nat) :=
  mass xs (fun i => mass xs (fun j => 2^(f i+g j) * (a i+b j)))

theorem expand (xs : List X) (f g a b : X → Nat) :
    tile xs f g a b =
    dot xs (w f) a * mass xs (w g) + dot xs (w g) b * mass xs (w f) := by
  have row (i : X) :
      mass xs (fun j => 2^(f i+g j) * (a i+b j)) =
      w f i*a i * mass xs (w g) + w f i * dot xs (w g) b := by
    rw [Nat.mul_comm (w f i*a i), Nat.mul_comm (w f i) (dot xs (w g) b)]
    unfold dot
    rw [← scale, ← scale, ← plus]
    apply congr
    intro j _
    unfold w
    rw [Nat.pow_add, Nat.mul_add]
    ac_rfl
  unfold tile
  rw [congr _ _ _ (fun i _ => row i), plus, scale, scale, Nat.mul_comm (mass xs (w f))]
  rfl

theorem balance (xs : List X) (f g : X → Nat)
    (hf : Same xs (w f) (w g) f) (hg : Same xs (w f) (w g) g) :
    tile xs f g f g = tile xs f g g f := by
  unfold Same at *
  rw [expand, expand, hf, hg, Nat.add_comm]

-- Equality of the two normalized expectations makes the sum of
-- nonnegative pairwise gaps vanish. An anchor removes a common offset.
theorem identify (xs : List X) (f g : X → Nat)
    (hf : Same xs (w f) (w g) f) (hg : Same xs (w f) (w g) g)
    (ref : X) (mem : ref ∈ xs) (anchor : f ref = g ref) :
    ∀ i ∈ xs, f i = g i := by
  let u (i j : X) := f i + g j
  let v (i j : X) := g i + f j
  let gap (i j : X) := loss (u i j) (v i j)
  have a : tile xs f g f g + tile xs g f g f =
      mass xs (fun i => mass xs (gap i)) + (tile xs f g g f + tile xs g f f g) := by
    unfold tile
    rw [← plus, ← plus, ← plus]
    apply congr
    intro i _
    rw [← plus, ← plus, ← plus]
    apply congr
    intro j _
    exact (ordered (u i j) (v i j)).1
  have hf' : Same xs (w g) (w f) f := Eq.symm hf
  have hg' : Same xs (w g) (w f) g := Eq.symm hg
  rw [balance xs f g hf hg, balance xs g f hg' hf'] at a
  have z : mass xs (fun i => mass xs (gap i)) = 0 := by omega
  intro i hi
  have r := (vanish xs _).mp z i hi
  have zero := (vanish xs (gap i)).mp r ref mem
  have eq := (ordered (u i ref) (v i ref)).2.mp zero
  unfold u v at eq
  omega

theorem recover (xs : List X) (k : E → X → Nat) (h r : List E)
    (kh : ∀ e ∈ h, ∀ i ∈ xs, k e i > 0)
    (kr : ∀ e ∈ r, ∀ i ∈ xs, k e i > 0)
    (one : ∀ e, Same xs (w (ticks k h)) (w (ticks k r)) (k e))
    (ref : X) (mem : ref ∈ xs) (anchor : ticks k h ref = ticks k r ref) :
    ∀ i ∈ xs, ticks k h i = ticks k r i :=
  identify xs _ _ (tickMean k h kh one) (tickMean k r kr one) ref mem anchor

end Repeat
#print axioms Repeat.polynomial
#print axioms Repeat.missingMass
#print axioms Repeat.forced
#print axioms Repeat.tickMean
#print axioms Repeat.ordered
#print axioms Repeat.identify
#print axioms Repeat.recover
