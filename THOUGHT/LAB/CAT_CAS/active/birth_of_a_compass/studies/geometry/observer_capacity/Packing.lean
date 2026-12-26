/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B packing_proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting

Prepend Action, Wiring, Inventory and Capacity. At ordinary receivers
any two exterior supports intersect.
-/
set_option autoImplicit false
namespace Packing
open Action Wiring Inventory Capacity

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {v : Lives W I} {base : W}
variable {q p : I} {c : Stock I} {t : Plan I} {f : Nat}
variable {test : Nat → Bool} {next : Bool → Plan I}

def Blur (s : Sensor W I) (q : I) :=
  ∀ p, p ≠ q → ∀ i, i ≠ p → ∀ j, j ≠ p → ∃ w u, s w i false p = s u j false p

-- An ordinary test must have the same bit for all live external settings,
-- even when no letter is common to them all.
omit [DecidableEq I] in
theorem agree (hide : Private s) (common : Blur s q) (ne : p ≠ q)
    (same : Uniform s base (.ask p test next) v) :
    ∃ b, ∀ i, i ≠ p → ∀ x, 0 < v base i x → test (s base i x p) = b := by
  have keep (i : I) (ip : i ≠ p) (x : Bool) (h : 0 < v base i x) (w : W) :
      test (s base i x p) = test (s w i false p) := by
    rw [firstBit same i x h w]
    cases x
    · rfl
    · rw [hide w i p ip]
  by_cases live : ∃ j, j ≠ p ∧ ∃ y, 0 < v base j y
  · obtain ⟨j,jp,y,hj⟩ := live
    refine ⟨test (s base j y p),?_⟩
    intro i ip x hi
    obtain ⟨w,u,eq⟩ := common p ne i ip j jp
    exact (keep i ip x hi w).trans ((congrArg test eq).trans (keep j jp y hj u).symm)
  · exact ⟨false,fun i ip x hi => False.elim (live ⟨i,ip,x,hi⟩)⟩


-- At an ordinary observer one reply preserves both private volumes
-- and every peer whose lives still exceed its personal stock.
theorem ordinary (hide : Private s) (common : Blur s q)
    (ne : p ≠ q) (xs : List I) (bank : Fits (.ask p test next) c)
    (ok : Fixed s (.ask p test next) v) (same : Uniform s base (.ask p test next) v) :
    ∃ b, mass q c base v xs ≤ mass q (spend c p) base (update s v p test b) xs := by
  obtain ⟨b,hit⟩ := agree hide common ne same
  refine ⟨b,?_⟩
  have own (x : Bool) : update s v p test b base q x = v base q x := by
    by_cases live : 0 < v base q x
    · simp [update,hit q (Ne.symm ne) x live]
    · simp [update,Nat.eq_zero_of_not_pos live]
  have one (i : I) :
      unit c base v i ≤ unit (spend c p) base (update s v p test b) i := by
    by_cases h : c i < v base i false + v base i true
    · have keep := preserve hide bank.1
        (fun bit => realizable _ (bank.2 bit) (fixedStep ok bit)) base i h b (by
          intro ip
          rcases alive _ _ _ h with a | a
          · exact hit i ip false a
          · rw [hide base i p ip]
            exact hit i ip true a)
      simp [unit,h,keep]
    · simp [unit,h]
  have sum : rest c base v xs ≤ rest (spend c p) base (update s v p test b) xs := by
    unfold rest
    induction xs with
    | nil => exact Nat.le_refl 0
    | cons i other ih =>
      simp only [List.map_cons,List.sum_cons]
      exact Nat.add_le_add (one i) ih
  have paid : spend c p q = c q := by simp [spend,Ne.symm ne]
  unfold mass
  rw [paid,own,own]
  exact Nat.add_le_add_left sum _


theorem bound (hide : Private s) (common : Blur s q)
    (xs : List I) (nd : xs.Nodup) (out : q ∉ xs)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v) :
    mass q c base v xs ≤ 2^(c q) := by
  induction t generalizing c v with
  | done u b => exact stop u b xs nd out ok
  | ask p test next ih =>
    have child := fun b => ih b (bank.2 b) (fixedStep ok b) (uniformStep same b)
    by_cases eq : p = q
    · subst p
      apply Nat.le_trans (cut hide xs out bank ok)
      have summed := Nat.add_le_add (child false) (child true)
      have hi := bank.1
      have he : c q = (c q-1)+1 := by omega
      simp only [spend,ite_true] at summed
      conv => rhs; rw [he,Nat.pow_succ]
      omega
    obtain ⟨b,keep⟩ := ordinary hide common eq xs bank ok same
    apply Nat.le_trans keep
    have ev : spend c p q = c q := by simp [spend,Ne.symm eq]
    simpa only [ev] using child b

theorem reserve (w : W) (hide : Private s) (common : Blur s q)
    (xs : List I) (nd : xs.Nodup) (out : q ∉ xs)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    2*ball (c q) (f+1) + count c f xs ≤ 2^(c q) := by
  have u : Uniform s w t (fun _ _ _ => f+1) :=
    fun i x noise e v => same i x noise (Nat.le_of_lt_succ e) w v
  have h := bound hide common xs nd out bank ok u
  have all (a : List I) : count c f a ≤ rest c w (fun _ _ _ => f+1) a := by
    induction a with
    | nil => exact Nat.le_refl 0
    | cons i a ih =>
      unfold count rest at ih ⊢
      by_cases e : c i = 2*f+1
      · have small : c i < f+1+(f+1) := by omega
        simp only [List.filter_cons,Thin,decide_eq_true e,ite_true,List.length_cons,
          List.map_cons,List.sum_cons,unit,ite_eq_left small]
        omega
      · simp only [List.filter_cons,Thin,decide_eq_true_eq,ite_eq_right e,List.map_cons,
          List.sum_cons]
        omega
  simp only [mass] at h
  specialize all xs
  omega

-- a bounds the size of any set of peers with pairwise disjoint supports at q.
def Limit (s : Sensor W I) (q : I) (xs : List I) (a : Nat) :=
  ∀ ys : List I, ys.Nodup → (∀ i ∈ ys, i ∈ xs) →
    (∀ i ∈ ys, ∀ j ∈ ys, i ≠ j → ∀ w u, s w i false q ≠ s u j false q) →
    ys.length ≤ a

omit [DecidableEq I] in
theorem packing (common : Blur s q) (xs : List I) (nd : xs.Nodup)
    (a : Nat) (limit : Limit s q xs a) (covered : Covers s c f) :
    count c f xs ≤ a := by
  refine limit (xs.filter (Thin c f)) (nd.filter _) ?_ ?_
  · exact fun _ h => (List.mem_filter.mp h).1
  intro i hi j hj ne w u eq
  refine covered i j ⟨ne,?_⟩ (List.mem_filter.mp hi).2 (List.mem_filter.mp hj).2
  intro p ip jp
  by_cases e : p = q
  · subst p
    exact ⟨w,u,eq⟩
  exact common p e i ip j jp

-- Any correctly decoding, transcript-invariant adaptive decision tree
-- must pay at least this amount. No assumption on its query order.
theorem lower (w : W) (hide : Private s) (common : Blur s q)
    (xs : List I) (nd : xs.Nodup) (out : q ∉ xs)
    (a : Nat) (limit : Limit s q xs a)
    (b : Nat) (floor : ∀ j, 2*f+1 ≤ j → j < b →
      2^j < 2*ball j (f+1) + a)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    xs.length * (2*f+2) + b ≤ billOf c xs + c q + a := by
  have good := stable w ok same
  have room := reserve w hide common xs nd out bank ok same
  have cap := packing common xs nd a limit (cover w hide bank good)
  have price := accounting w hide bank good xs
  have need := demand hide (realizable _ bank ok) w q (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
  change f+1+(f+1) ≤ c q + 1 at need
  have pay := Capacity.compare (c q) b _ _ f (by omega) floor room cap
  omega

-- On a positive membership reply, the owner has paid r inversions
-- if it is the target, everyone else has paid one.
theorem positive (f r : Nat) (early : r ≤ f) :
    (r+1)+2*(f-r)+1 ≤ 2*f+2 ∧ (0 < f → 2*(f-1)+2 ≤ 2*f+1) := by omega

-- On disjoint marker blocks of length equal to the remaining allowance,
-- any viable setting either takes a strict majority or has no errors left.
theorem majority (e total hits : Nat) (h : hits ≤ e) (a : hits ≤ total)
    (live : mismatch e total hits ≤ e) :
    (total < 2*hits ↔ mismatch e total hits < e) ∧
    (2*hits ≤ total → mismatch e total hits = e) := by
  unfold mismatch at *
  omega

#print axioms agree
#print axioms ordinary
#print axioms bound
#print axioms reserve
#print axioms packing
#print axioms lower
#print axioms positive
#print axioms majority
end Packing
