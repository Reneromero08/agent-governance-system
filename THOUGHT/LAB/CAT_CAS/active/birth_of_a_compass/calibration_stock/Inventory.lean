/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

proof.py prepends the registered Action.lean and Switching.lean.
-/
set_option autoImplicit false
namespace Inventory
open Action Wiring

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {v : Lives W I} {t : Plan I} {c : Stock I}
variable {p : I} {test : Nat → Bool} {next : Bool → Plan I} {base : W} {f : Nat}

-- A common reference world suffices to follow one adversarial branch.
def Uniform (s : Sensor W I) (base : W) (t : Plan I) (v : Lives W I) :=
  ∀ i x noise, errors noise < v base i x → ∀ w,
    play t (fun _ => s base i x) noise = play t (fun _ => s w i x) noise

def Linked (s : Sensor W I) (D : I → Prop) :=
  ∀ p, ∃ m, D m ∧ m ≠ p ∧
    ∀ i, D i → i ≠ p → ∃ a b, s a i false p = s b m false p

omit [DecidableEq I] in
theorem alive (k l r : Nat) (h : k < l + r) : 0 < l ∨ 0 < r := by omega

omit [DecidableEq I] in
theorem debit (w : W) (i : I) (x b : Bool) (noise : List Bool)
    (ok : errors noise < update s v p test b w i x) :
    errors (xor (test (s w i x p)) b :: noise) < v w i x := by
  unfold update at ok
  cases h : test (s w i x p) <;> cases b <;> simp [errors, h] at ok ⊢ <;> omega

omit [DecidableEq I] in
theorem follow (row : I → Nat) (b : Bool) (noise : List Bool) :
    play (.ask p test next) (fun _ => row) (xor (test (row p)) b :: noise) =
    let r := play (next b) (fun _ => row) noise
    (b :: r.1, r.2) := by
  have e : xor (test (row p)) (xor (test (row p)) b) = b := by
    cases test (row p) <;> cases b <;> rfl
  simp [play, e]

omit [DecidableEq I] in
theorem fixedStep (ok : Fixed s (.ask p test next) v) (b : Bool) :
    Fixed s (next b) (update s v p test b) := by
  intro w i x noise hv
  have h := ok w i x _ (debit w i x b noise hv)
  rw [follow] at h
  exact h

omit [DecidableEq I] in
theorem firstBit (same : Uniform s base (.ask p test next) v)
    (i : I) (x : Bool) (live : 0 < v base i x) (w : W) :
    test (s base i x p) = test (s w i x p) := by
  have h := same i x [] live w
  simpa [play] using (List.cons.inj (congrArg Prod.fst h)).1

omit [DecidableEq I] in
theorem uniformStep (same : Uniform s base (.ask p test next) v) (b : Bool) :
    Uniform s base (next b) (update s v p test b) := by
  intro i x noise hv w
  have h := same i x _ (debit base i x b noise hv) w
  have live : 0 < v base i x := Nat.zero_lt_of_lt (debit base i x b noise hv)
  have e := firstBit same i x live w
  rw [follow, e, follow] at h
  obtain ⟨he, hr⟩ := Prod.mk.inj h
  exact Prod.ext (List.cons.inj he).2 hr

omit [DecidableEq I] in
theorem exterior (hide : Private s) (same : Uniform s base (.ask p test next) v)
    (i : I) (ne : i ≠ p) (short : c i < v base i false + v base i true) (w : W) :
    test (s base i false p) = test (s w i false p) := by
  rcases alive _ _ _ short with a | b
  · exact firstBit same i false a w
  · rw [hide base i p ne, hide w i p ne]
    exact firstBit same i true b w

theorem obstruction (D : I → Prop) (coupled : Linked s D) (hide : Private s)
    (i j : I) (hi : D i) (hj : D j) (ne : i ≠ j)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v)
    (short : ∀ k, D k → c k < v base k false + v base k true) : False := by
  induction t generalizing c v with
  | done u z =>
    have one (k : I) (hk : D k) : u = k := by
      rcases alive _ _ _ (short k hk) with a | b
      · exact congrArg Prod.fst (ok base k false [] a)
      · exact congrArg Prod.fst (ok base k true [] b)
    exact ne ((one i hi).symm.trans (one j hj))
  | ask p test next ih =>
    obtain ⟨used, fits⟩ := bank
    obtain ⟨m, hm, diff, center⟩ := coupled p
    let bit := test (s base m false p)
    apply ih bit (fits bit) (fixedStep ok bit) (uniformStep same bit)
    intro k hk
    have both := fun b => realizable _ (fits b) (fixedStep ok b)
    apply preserve hide used both base k (short k hk) bit
    intro kn
    obtain ⟨a, b, e⟩ := center k hk kn
    exact (exterior hide same k kn (short k hk) a).trans
      ((congrArg test e).trans (exterior hide same m diff (short m hm) b).symm)

theorem linkedCost (base : W) (hide : Private s) (D : I → Prop) (coupled : Linked s D)
    (i j : I) (hi : D i) (hj : D j) (ne : i ≠ j)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    ∃ k, D k ∧ 2*f+1 < c k := by
  classical
  have u : Uniform s base t (fun _ _ _ => f+1) :=
    fun a x noise h w => same a x noise (Nat.le_of_lt_succ h) base w
  apply Classical.byContradiction
  intro absent
  apply obstruction D coupled hide i j hi hj ne bank ok u
  intro k hk
  have low : ¬ 2*f+1 < c k := fun lt => absent ⟨k,hk,lt⟩
  change c k < f+1 + (f+1)
  omega

def Thin (c : Stock I) (f : Nat) (i : I) := decide (c i = 2*f+1)
def count (c : Stock I) (f : Nat) (xs : List I) := (xs.filter (Thin c f)).length
def billOf (c : Stock I) (xs : List I) := (xs.map c).sum
def Conflict (s : Sensor W I) (i j : I) :=
  i ≠ j ∧ ∀ p, i ≠ p → j ≠ p → ∃ a b, s a i false p = s b j false p

def Covers (s : Sensor W I) (c : Stock I) (f : Nat) :=
  ∀ i j, Conflict s i j → Thin c f i = true → Thin c f j = true → False

theorem cover (base : W) (hide : Private s) (bank : Fits t c)
    (good : Robust s t f) : Covers s c f := by
  intro i j e a b
  have hit := outside base hide bank good i j e.1 e.2
  simp [Thin] at a b
  omega

theorem accounting (base : W) (hide : Private s) (bank : Fits t c)
    (good : Robust s t f) (xs : List I) :
    xs.length * (2*f+2) ≤ billOf c xs + count c f xs := by
  have price (i : I) : 2*f+1 ≤ c i := by
    have priv : Private (stitched s) := fun a x q ne => hide (a q) x q ne
    have need := demand priv (embed bank good) (fun _ => base) i (by exact Nat.zero_lt_succ _)
      (by exact Nat.zero_lt_succ _)
    change f+1 + (f+1) ≤ c i + 1 at need
    omega
  induction xs with
  | nil => simp [billOf, count]
  | cons i xs ih =>
    have lower := price i
    rw [List.length_cons, Nat.succ_mul]
    unfold billOf count at ih ⊢
    by_cases eq : c i = 2*f+1
    · simp only [List.map_cons, List.sum_cons, List.filter_cons, Thin, eq, decide_true,
                 ite_true, List.length_cons]
      omega
    · simp only [List.map_cons, List.sum_cons, List.filter_cons, Thin, decide_eq_true_eq, ite_eq_right eq]
      omega

omit [DecidableEq I] in
theorem combine (valid : Covers s c f) {a b : List I}
    (far : ∀ i ∈ a, ∀ j ∈ b, Conflict s i j)
    {k : Nat} (left : count c f a ≤ k) (right : count c f b ≤ k) :
    count c f (a++b) ≤ k := by
  unfold count at *
  rw [List.filter_append, List.length_append]
  by_cases l : 0 < (a.filter (Thin c f)).length
  · by_cases r : 0 < (b.filter (Thin c f)).length
    · obtain ⟨i, hi, ai⟩ := List.length_filter_pos_iff.mp l
      obtain ⟨j, hj, bj⟩ := List.length_filter_pos_iff.mp r
      exact False.elim (valid i j (far i hi j hj) ai bj)
    · omega
  · omega

omit [DecidableEq I] in
theorem isolates (valid : Covers s c f) (r : List I) (unique : r.Nodup)
    (allPairs : ∀ i ∈ r, ∀ j ∈ r, i ≠ j → Conflict s i j) :
    count c f r ≤ 1 := by
  induction r with
  | nil => simp [count]
  | cons i r ih =>
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp unique
    change count c f ([i]++r) ≤ 1
    apply combine valid
    · intro u hu j hj
      have eq : u = i := by simpa using hu
      subst u
      exact allPairs i (by simp) j (by simp [hj]) (by intro e; exact fresh (e.symm ▸ hj))
    · exact List.length_filter_le _ [i]
    · exact ih rest (fun u hu v hv => allPairs u (by simp [hu]) v (by simp [hv]))

structure Block (s : Sensor W I) (a b r : List I) : Prop where
  sizes : a.length = 3 ∧ b.length = 3 ∧ r.length = 10
  unique : r.Nodup
  sides : ∀ i ∈ a, ∀ j ∈ b, Conflict s i j
  cross : ∀ i ∈ a++b, ∀ j ∈ r, Conflict s i j
  isolated : ∀ i ∈ r, ∀ j ∈ r, i ≠ j → Conflict s i j

def Triangle (s : Sensor W I) (a : List I) :=
  Linked s (fun i => i ∈ a) ∧ ∃ i ∈ a, ∃ j ∈ a, i ≠ j

theorem triangleCost (base : W) (hide : Private s) (bank : Fits t c)
    (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f)
    (a : List I) (size : a.length = 3) (tr : Triangle s a) :
    count c f a ≤ 2 := by
  obtain ⟨linked, i, hi, j, hj, ne⟩ := tr
  obtain ⟨k, hk, expensive⟩ := linkedCost base hide _ linked i j hi hj ne bank ok same
  have short : (a.filter (Thin c f)).length ≠ a.length := by
    intro eq
    have cheap := List.length_filter_eq_length_iff.mp eq k hk
    simp [Thin] at cheap
    omega
  have bound := List.length_filter_le (Thin c f) a
  unfold count
  omega

variable {a b r : List I}

theorem blockCost (base : W) (hide : Private s) (bank : Fits t c)
    (good : Robust s t f) (part : Block s a b r) {k : Nat} (one : 1 ≤ k)
    (left : count c f a ≤ k) (right : count c f b ≤ k) :
    32*f+32 ≤ billOf c (a++b++r) + k := by
  have valid := cover base hide bank good
  have rem := isolates valid r part.unique part.isolated
  have upper := combine valid part.cross (combine valid part.sides left right) (Nat.le_trans rem one)
  have cost := accounting base hide bank good (a++b++r)
  rw [List.length_append, List.length_append, part.sizes.1, part.sizes.2.1, part.sizes.2.2] at cost
  omega

theorem changingBill (base : W) (hide : Private s) (bank : Fits t c)
    (good : Robust s t f) (part : Block s a b r) : 32*f+29 ≤ billOf c (a++b++r) := by
  have cost := blockCost base hide bank good part (k := 3) (by decide)
    (Nat.le_trans (List.length_filter_le _ a) (by simp [part.sizes.1]))
    (Nat.le_trans (List.length_filter_le _ b) (by simp [part.sizes.2.1]))
  omega

theorem hiddenBill (base : W) (hide : Private s) (bank : Fits t c)
    (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f)
    (part : Block s a b r) (one : Triangle s a) (two : Triangle s b) :
    32*f+30 ≤ billOf c (a++b++r) := by
  have cost := blockCost base hide bank (stable base ok same) part (k := 2) (by decide)
    (triangleCost base hide bank ok same a part.sizes.1 one)
    (triangleCost base hide bank ok same b part.sizes.2.1 two)
  omega

omit [DecidableEq I] in
theorem stack (groups : List (List I)) (k : Nat) (localCost : ∀ xs ∈ groups, k ≤ billOf c xs) :
    groups.length*k ≤ billOf c groups.flatten := by
  induction groups with
  | nil => simp [billOf]
  | cons xs groups ih =>
    have here := localCost xs (by simp)
    have more := ih (fun ys hy => localCost ys (by simp [hy]))
    simp only [billOf, List.length_cons, Nat.succ_mul, List.flatten_cons, List.map_append,
               List.sum_append] at here more ⊢
    omega

#print axioms alive
#print axioms debit
#print axioms follow
#print axioms fixedStep
#print axioms firstBit
#print axioms uniformStep
#print axioms exterior
#print axioms obstruction
#print axioms linkedCost
#print axioms cover
#print axioms accounting
#print axioms combine
#print axioms isolates
#print axioms triangleCost
#print axioms blockCost
#print axioms changingBill
#print axioms hiddenBill
#print axioms stack
end Inventory
