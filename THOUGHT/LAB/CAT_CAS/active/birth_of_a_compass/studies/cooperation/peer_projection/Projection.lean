/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer adaptive measurements when signals have no shared reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous synthetic panels with calibrated supports and private markers
OFF-FRAME: resolves the addressed private setting

Prepend Action, Wiring, Inventory, Capacity, Packing, Grid and Shared.
-/
set_option autoImplicit false
namespace Projection
open Action Wiring Inventory

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {v : Lives W I} {base : W}
variable {q p : I} {c : Stock I} {t : Plan I} {f : Nat}

-- Informative settings keep their fault lives. An ordinary peer only
-- needs a place on its one honest path. Off that path the question
-- tree can stop tracking it. No geometric assumptions enter this game.
inductive View (s : Sensor W I) (base : W) (axis : I → Prop) :
    Lives W I → Stock I → (I → Prop) → Prop
  | stop {u : Lives W I} {d : Stock I} {keep : I → Prop} (i : I) (x : Bool)
      (label : ∀ j, axis j → ∀ y, 0 < u base j y → (i,x) = (j,y))
      (others : ∀ j, keep j → i = j) : View s base axis u d keep
  | ask {u : Lives W I} {d : Stock I} {keep : I → Prop} (p : I) (test : Nat → Bool) (use : axis p) (haveStock : 0 < d p)
      (constant : ∀ j, axis j → ∀ x, 0 < u base j x → ∀ w,
        test (s base j x p) = test (s w j x p))
      (next : ∀ b, View s base axis (update s u p test b) (spend d p)
        (fun j => keep j ∧ test (s base j false p) = b)) : View s base axis u d keep

def Flat (s : Sensor W I) (base : W) (axis : I → Prop) :=
  ∀ p, ¬ axis p → ∃ z, ∀ i, i ≠ p → s base i false p = z

-- Project an arbitrary interleaved tree by taking the exterior
-- answer on all ordinary questions, even those at a charged peer.
theorem reduce (hide : Private s) (axis : I → Prop) (flat : Flat s base axis)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v)
    (u : Lives W I) (d : Stock I) (keep : I → Prop)
    (lives : ∀ i, axis i → ∀ x, u base i x = v base i x)
    (stock : ∀ i, axis i → d i = c i)
    (peer : ∀ j, keep j → ¬ axis j ∧ c j < v base j false + v base j true) :
    View s base axis u d keep := by
  induction t generalizing c v u d keep with
  | done i x =>
    refine View.stop i x ?_ ?_
    · intro j aj y live
      rw [lives j aj y] at live
      exact ok base j y [] live
    · intro j kj
      rcases alive _ _ _ (peer j kj).2 with h | h
      · exact congrArg Prod.fst (ok base j false [] h)
      · exact congrArg Prod.fst (ok base j true [] h)
  | ask p test next ih =>
    have child := fun b => ih b (bank.2 b) (fixedStep ok b) (uniformStep same b)
    have valid := fun b => realizable _ (bank.2 b) (fixedStep ok b)
    by_cases use : axis p
    · refine View.ask p test use (by rw [stock p use]; exact bank.1) ?_ ?_
      · intro j aj x live w
        rw [lives j aj x] at live
        exact firstBit same j x live w
      · intro b
        apply child b
        · intro i ai x
          simp only [update,lives i ai x]
        · intro i ai
          simp only [spend,stock i ai]
        · intro j h
          have k := peer j h.1
          exact ⟨k.1, preserve hide bank.1 valid base j k.2 b (fun _ => h.2)⟩
    obtain ⟨z,common⟩ := flat p use
    apply child (test z)
    · intro i ai x
      have ne : i ≠ p := fun e => use (e ▸ ai)
      have h : s base i x p = z := by
        cases x
        · exact common i ne
        · rw [← hide base i p ne,common i ne]
      simp [update,h,lives i ai x]
    · intro i ai
      have ne : i ≠ p := fun e => use (e ▸ ai)
      simp [spend,ne,stock i ai]
    · intro j h
      have k := peer j h
      exact ⟨k.1, preserve hide bank.1 valid base j k.2 _ (fun ne =>
        congrArg test (common j ne))⟩

theorem necessary (base : W) (hide : Private s) (axis : I → Prop)
    (flat : Flat s base axis) (bank : Fits t c)
    (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    View s base axis (fun _ _ _ => f+1) c (fun i => ¬ axis i ∧ c i = 2*f+1) := by
  have u : Uniform s base t (fun _ _ _ => f+1) :=
    fun i x noise h w => same i x noise (Nat.le_of_lt_succ h) base w
  apply reduce hide axis flat bank ok u
  · intros; rfl
  · intros; rfl
  · intro j h
    exact ⟨h.1, by omega⟩

-- Choose a large column at one sensor and a large row at the other.
-- The baseline used here is their intersection, present or missing.
def Big (s : Sensor W I) (p q : I) (xs : List I) (f : Nat) :=
  ∃ z : I → Nat, ∃ line : I → List I,
    Shared.Tied s (fun i => i = p ∨ i = q) line ∧
    ∀ i, (i = p ∨ i = q) → Shared.Line s z i (line i) ∧
      (line i).Nodup ∧ i ∉ line i ∧ (∀ j ∈ line i, j ∈ xs) ∧
      2^(f+1) < (line i).length

theorem overflow (w : W) (hide : Private s) (ne : p ≠ q)
    (xs : List I) (big : Big s p q xs f)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f)
    (low : ∀ j ∈ xs, Thin c f j = true)
    (cp : c p = 2*f+2) (cq : c q = 2*f+2) : False := by
  obtain ⟨z,line,links,valid⟩ := big
  have two (i : I) : ∃ j, (j = p ∨ j = q) ∧ j ≠ i := by
    by_cases h : p = i
    · exact ⟨q,.inr rfl,fun e => ne (h.trans e.symm)⟩
    exact ⟨p,.inl rfl,h⟩
  obtain ⟨i,one,bound⟩ := Shared.first (z := z) w hide _ line
    (fun j h => ⟨(valid j h).1,(valid j h).2.1,(valid j h).2.2.1⟩)
    two links bank ok same
  obtain ⟨_,_,_,sub,full⟩ := valid i one
  have width : c i - (f+1) = f+1 := by
    rcases one with rfl | rfl <;> omega
  have size : count c f (line i) = (line i).length :=
    List.length_filter_eq_length_iff.mpr (fun j hj => low j (sub j hj))
  unfold Shared.Limit at bound
  rw [width,size] at bound
  omega

-- A certificate for the two prices. No assumed purchase, order of
-- questions, or charging scheme for an overstocked peer.
theorem price (w : W) (hide : Private s) (ne : p ≠ q)
    (xs : List I) (many : 3 ≤ xs.length)
    (meet : ∀ j ∈ xs, Conflict s p j ∧ Conflict s q j)
    (levy : Nat) (one : levy ≤ 1) (hard : levy = 1 → Big s p q xs f)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    xs.length * (2*f+1) + 2*(2*f+2) + levy ≤ billOf c xs + c p + c q := by
  have good := stable w ok same
  have cost := accounting w hide bank good xs
  rw [show 2*f+2 = (2*f+1)+1 from rfl, Nat.mul_succ] at cost
  have limit : count c f xs ≤ xs.length := List.length_filter_le _ _
  have need (i : I) : 2*f+1 ≤ c i := by
    have h := demand hide (realizable _ bank ok) w i (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
    change f+1+(f+1) ≤ c i+1 at h
    omega
  have pa := need p
  have qa := need q
  by_cases any : 0 < count c f xs
  · obtain ⟨j,hj,small⟩ := List.length_filter_pos_iff.mp any
    have forbid := cover w hide bank good
    have hp : c p ≠ 2*f+1 := fun e =>
      forbid p j (meet j hj).1 (by simp [Thin,e]) small
    have hq : c q ≠ 2*f+1 := fun e =>
      forbid q j (meet j hj).2 (by simp [Thin,e]) small
    apply Classical.byContradiction
    intro cheap
    have full : count c f xs = xs.length := by omega
    exact overflow w hide ne xs (hard (by omega)) bank ok same
      (List.length_filter_eq_length_iff.mp full) (by omega) (by omega)
  · omega

-- After an owner survives the projected tree, restrict to that
-- label and the two settings of one peer. Every other ordinary
-- question has a common answer. This is the local decision problem.
def debit (x : Nat) (a b : Bool) : Nat := if a = b then x else x-1

def multiple (x y z : Nat) : Prop :=
  (0 < x ∧ 0 < y) ∨ (0 < y ∧ 0 < z) ∨ (0 < z ∧ 0 < x)

inductive Trio : Nat → Nat → Nat → Nat → Prop
  | stop {n x y z} (one : ¬ multiple x y z) : Trio n x y z
  | ask {n x y z} (a b d : Bool)
      (both : ∀ u, Trio n (debit x a u) (debit y b u) (debit z d u)) :
      Trio (n+1) x y z

-- If at least two labels survive, either only two lives remain
-- or some reply kills at most one life and still leaves two labels.
theorem adversary (x y z : Nat) (many : multiple x y z) (large : 2 < x+y+z)
    (a b d : Bool) : ∃ u, multiple (debit x a u) (debit y b u) (debit z d u) ∧
      x+y+z ≤ debit x a u + debit y b u + debit z d u + 1 := by
  apply Classical.byContradiction
  intro absent
  have left := fun h => absent ⟨false,h⟩
  have right := fun h => absent ⟨true,h⟩
  unfold multiple at many
  cases a <;> cases b <;> cases d <;> simp [multiple,debit] at left right <;> omega

theorem lower {x y z n : Nat} (ok : Trio n x y z) (many : multiple x y z) :
    x+y+z ≤ n+1 := by
  induction ok with
  | stop one => exact False.elim (one many)
  | @ask n x y z a b d both ih =>
    by_cases large : 2 < x+y+z
    · obtain ⟨u,alive,step⟩ := adversary x y z many large a b d
      specialize ih u alive
      omega
    · omega

theorem split (x y z : Nat) (many : multiple x y z) :
    ∃ a b d, ∀ u, debit x a u + debit y b u + debit z d u < x+y+z := by
  rcases many with h | h | h
  · exact ⟨true,false,false,by intro u; cases u <;> simp [debit] <;> omega⟩
  · exact ⟨false,true,false,by intro u; cases u <;> simp [debit] <;> omega⟩
  · exact ⟨false,false,true,by intro u; cases u <;> simp [debit] <;> omega⟩

theorem upper (n x y z : Nat) (room : x+y+z ≤ n+1) : Trio n x y z := by
  induction n generalizing x y z with
  | zero =>
    apply Trio.stop
    unfold multiple
    omega
  | succ n ih =>
    by_cases many : multiple x y z
    · obtain ⟨a,b,d,h⟩ := split x y z many
      apply Trio.ask a b d
      intro u
      specialize h u
      apply ih
      omega
    exact Trio.stop many

theorem margin (f spent delta : Nat) (live : spent ≤ f) :
    Trio (2*f+1) (delta+1) (f-spent+1) (f-spent+1) ↔ delta < 2*spent := by
  constructor
  · intro ok
    have h := lower ok (Or.inl ⟨by omega, by omega⟩)
    omega
  · intro enough
    apply upper
    omega

-- Marker counts for many peers. Positive surplus is unique, and a
-- tie leaves the corresponding setting with no errors.
theorem tallies (e total hits : Nat) (localHits : hits ≤ e) (included : hits ≤ total) :
    (Capacity.mismatch e total hits ≤ e ↔ total ≤ 2*hits) ∧
    e - Capacity.mismatch e total hits = 2*hits - total := by
  unfold Capacity.mismatch
  omega

theorem unique (total hits other : Nat) (sum : hits + other ≤ total)
    (positive : total < 2*hits) : 2*other < total := by omega

theorem affordable (f d delta total hits : Nat) (demand : d ≤ f)
    (room : delta < 2*d) (included : hits ≤ total) :
    2*(f-d)+(delta-total)+2 ≤ 2*f+1 ∧
    (total ≤ delta → 2*(f-d)+(delta-total)+(2*hits-total)+1 ≤ 2*f+1) := by omega

theorem decideBit (a b yes : Nat) :
    (a+b+1-yes ≤ a → b < yes) ∧ (yes ≤ b → ¬ b < yes) := by omega

#print axioms reduce
#print axioms necessary
#print axioms overflow
#print axioms price
#print axioms adversary
#print axioms lower
#print axioms split
#print axioms upper
#print axioms margin
#print axioms tallies
#print axioms unique
#print axioms affordable
#print axioms decideBit
end Projection
