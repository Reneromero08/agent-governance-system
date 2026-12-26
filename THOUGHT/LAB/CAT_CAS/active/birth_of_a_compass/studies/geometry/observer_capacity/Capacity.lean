/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting

Prepend Action, Wiring and Inventory. Each observer other than q has
one possible external letter common to every peer. Different peers
may realize that letter in different worlds.
-/
set_option autoImplicit false
namespace Capacity
open Action Wiring Inventory

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {v : Lives W I} {base : W}
variable {q p : I} {c : Stock I} {t : Plan I} {f : Nat}
variable {test : Nat → Bool} {next : Bool → Plan I}

def Common (s : Sensor W I) (q : I) :=
  ∀ p, p ≠ q → ∃ z, ∀ i, i ≠ p → ∃ w, s w i false p = z

-- v is one plus the remaining error allowance, or zero if dead.
def ball : Nat → Nat → Nat
  | 0, v => if v = 0 then 0 else 1
  | k+1, v => ball k v + ball k (v-1)

theorem empty (k : Nat) : ball k 0 = 0 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [ball,ih]

theorem ceiling (k v : Nat) : ball k v ≤ 2^k := by
  induction k generalizing v with
  | zero => simp [ball]; split <;> omega
  | succ k ih =>
    rw [ball,Nat.pow_succ]
    have a := ih v
    have b := ih (v-1)
    omega

def unit (c : Stock I) (base : W) (v : Lives W I) (i : I) : Nat :=
  if c i < v base i false + v base i true then 1 else 0

def rest (c : Stock I) (base : W) (v : Lives W I) (xs : List I) :=
  (xs.map (unit c base v)).sum

def mass (q : I) (c : Stock I) (base : W) (v : Lives W I) (xs : List I) :=
  ball (c q) (v base q false) + ball (c q) (v base q true) + rest c base v xs

theorem leaves (u : I) (xs : List I) (nd : xs.Nodup)
    (only : ∀ i, 0 < unit c base v i → u = i) :
    rest c base v xs ≤ if u ∈ xs then 1 else 0 := by
  classical
  induction xs with
  | nil => simp [rest]
  | cons i xs ih =>
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp nd
    specialize ih tail
    change unit c base v i + rest c base v xs ≤ _
    by_cases eq : u = i
    · subst i
      simp [fresh] at ih
      simp [unit,ih]
      split <;> omega
    · have no : unit c base v i = 0 :=
        Nat.eq_zero_of_not_pos (fun h => eq (only i h))
      simpa [no,eq] using ih

theorem stop (u : I) (b : Bool) (xs : List I) (nd : xs.Nodup) (out : q ∉ xs)
    (ok : Fixed s (.done u b) v) :
    mass q c base v xs ≤ 2^(c q) := by
  have live (i : I) (x : Bool) (h : 0 < v base i x) : (u,b) = (i,x) :=
    ok base i x [] h
  have only (i : I) (h : 0 < unit c base v i) : u = i := by
    unfold unit at h
    split at h
    · rename_i pos
      rcases alive _ _ _ pos with a | a
      · exact (Prod.mk.inj (live i false a)).1
      · exact (Prod.mk.inj (live i true a)).1
    · omega
  have bound := leaves u xs nd only
  unfold mass
  by_cases eq : u = q
  · subst u
    simp [out] at bound
    by_cases h : 0 < v base q false
    · have dead : v base q true = 0 := by
        apply Nat.eq_zero_of_not_pos
        intro e
        have bad := (Prod.mk.inj ((live q false h).symm.trans (live q true e))).2
        cases bad
      simpa [dead,empty,bound] using ceiling (c q) (v base q false)
    · simpa [Nat.eq_zero_of_not_pos h,empty,bound] using ceiling (c q) (v base q true)
  · have dead (x : Bool) : v base q x = 0 :=
      Nat.eq_zero_of_not_pos (fun h => eq (Prod.mk.inj (live q x h)).1)
    have pos : 0 < 2^(c q) := Nat.two_pow_pos _
    simp only [dead,empty]
    split at bound <;> omega

-- At an ordinary observer one reply preserves both private volumes
-- and every peer whose lives still exceed its personal stock.
theorem ordinary (hide : Private s) (common : Common s q)
    (ne : p ≠ q) (xs : List I) (bank : Fits (.ask p test next) c)
    (ok : Fixed s (.ask p test next) v) (same : Uniform s base (.ask p test next) v) :
    ∃ b, mass q c base v xs ≤ mass q (spend c p) base (update s v p test b) xs := by
  obtain ⟨z,shared⟩ := common p ne
  let b := test z
  refine ⟨b,?_⟩
  have own (x : Bool) : update s v p test b base q x = v base q x := by
    by_cases live : 0 < v base q x
    · obtain ⟨a,eq⟩ := shared q (Ne.symm ne)
      have e := firstBit same q x live a
      cases x
      · simp [update,e,eq,b]
      · rw [← hide a q p (Ne.symm ne)] at e
        simp [update,e,eq,b]
    · simp [update,Nat.eq_zero_of_not_pos live]
  have one (i : I) :
      unit c base v i ≤ unit (spend c p) base (update s v p test b) i := by
    by_cases h : c i < v base i false + v base i true
    · have keep := preserve hide bank.1
        (fun bit => realizable _ (bank.2 bit) (fixedStep ok bit)) base i h b (by
          intro ip
          obtain ⟨a,eq⟩ := shared i ip
          exact (exterior hide same i ip h a).trans (congrArg test eq))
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

-- At q the private volume splits exactly. A peer needs only one
-- honest branch for its single unit to persist.
theorem cut (hide : Private s) (xs : List I) (out : q ∉ xs)
    (bank : Fits (.ask q test next) c) (ok : Fixed s (.ask q test next) v) :
    mass q c base v xs ≤
      mass q (spend c q) base (update s v q test false) xs +
      mass q (spend c q) base (update s v q test true) xs := by
  have hi := bank.1
  have splitBall (x : Bool) :
      ball (c q) (v base q x) =
        ball (spend c q q) (update s v q test false base q x) +
        ball (spend c q q) (update s v q test true base q x) := by
    have he : c q = (c q-1)+1 := by omega
    conv => lhs; rw [he,ball]
    cases h : test (s base q x q) <;> simp [spend,update,h,Nat.add_comm]
  have one (i : I) (_ne : i ≠ q) :
      unit c base v i ≤ unit (spend c q) base (update s v q test false) i +
        unit (spend c q) base (update s v q test true) i := by
    by_cases h : c i < v base i false + v base i true
    · have keep := preserve hide bank.1
        (fun bit => realizable _ (bank.2 bit) (fixedStep ok bit)) base i h
        (test (s base i false q)) (fun _ => rfl)
      cases bit : test (s base i false q) <;> rw [bit] at keep <;>
        simp only [unit,ite_eq_left h,ite_eq_left keep] <;> omega
    · simp [unit,h]
  have sum : rest c base v xs ≤ rest (spend c q) base (update s v q test false) xs +
      rest (spend c q) base (update s v q test true) xs := by
    unfold rest
    induction xs with
    | nil => exact Nat.le_refl 0
    | cons i other ih =>
      simp at out
      have k := one i (Ne.symm out.1)
      specialize ih out.2
      simp only [List.map_cons,List.sum_cons]
      omega
  unfold mass
  rw [splitBall,splitBall]
  omega

theorem bound (hide : Private s) (common : Common s q)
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

theorem reserve (w : W) (hide : Private s) (common : Common s q)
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

theorem strict (n j : Nat) (small : j ≤ n) : ball n j < ball n (j+1) := by
  induction n generalizing j with
  | zero =>
    have : j = 0 := by omega
    subst j
    decide
  | succ n ih =>
    cases j with
    | zero =>
      have more := ih 0 (by omega)
      simp only [ball, Nat.sub_self, Nat.zero_sub] at *
      omega
    | succ j =>
      have more := ih j (by omega)
      have weak : ball n (j+1) ≤ ball n (j+1+1) := by
        by_cases enough : j+1 ≤ n
        · exact Nat.le_of_lt (ih _ enough)
        · have full (k : Nat) : ∀ v, k < v → ball k v = 2^k := by
            intro v high
            induction k generalizing v with
            | zero => simp [ball,Nat.ne_of_gt high]
            | succ k rec =>
              rw [ball,rec _ (by omega),rec _ (by omega),Nat.pow_succ]
              omega
          rw [full n (j+1+1) (by omega)]
          exact ceiling _ _
      simp only [ball, Nat.add_sub_cancel]
      omega

-- Incrementing the first price by one frees at least one more slot
-- until every external class can have a member at minimum stock.
theorem increment (a d f : Nat) (wide : 2*f+1 ≤ a)
    (paid : 2*ball a (f+1) + d ≤ 2^a) :
    2*ball (a+1) (f+1) + (d+1) ≤ 2^(a+1) := by
  have more := strict a f (by omega)
  rw [ball,Nat.add_sub_cancel,Nat.pow_succ]
  omega

theorem compare (a b d k f : Nat) (wide : 2*f+1 ≤ a)
    (floor : ∀ j, 2*f+1 ≤ j → j < b → 2^j < 2*ball j (f+1) + k)
    (paid : 2*ball a (f+1) + d ≤ 2^a) (cap : d ≤ k) :
    b+d ≤ a+k := by
  by_cases lt : a < b
  · have step (i : Nat) : a+i ≤ b →
        2*ball (a+i) (f+1) + (d+i) ≤ 2^(a+i) ∧ d+i ≤ k := by
      intro limit
      induction i with
      | zero => exact ⟨paid,cap⟩
      | succ i rec =>
        obtain ⟨h,_⟩ := rec (by omega)
        exact ⟨increment (a+i) (d+i) f (by omega) h, by
          have u := floor (a+i) (by omega) (by omega)
          omega⟩
    have result := (step (b-a) (by omega)).2
    omega
  · omega

def Groups (s : Sensor W I) (q : I) (parts : List (List I)) :=
  ∀ g ∈ parts, ∀ i ∈ g, ∀ j ∈ g, i ≠ j → ∃ w u, s w i false q = s u j false q

theorem classLimit (common : Common s q) (parts : List (List I)) (groups : Groups s q parts)
    (nd : parts.flatten.Nodup) (covering : Covers s c f) :
    count c f parts.flatten ≤ parts.length := by
  induction parts with
  | nil => exact Nat.le_refl 0
  | cons g parts ih =>
    rw [List.flatten_cons] at nd
    obtain ⟨left,right,_⟩ := List.nodup_append.mp nd
    have one : count c f g ≤ 1 := by
      apply isolates covering g left
      intro i hi j hj ne
      refine ⟨ne,?_⟩
      intro p ip jp
      by_cases e : p = q
      · subst p
        exact groups g (by simp) i hi j hj ne
      obtain ⟨z,shared⟩ := common p e
      obtain ⟨w,hw⟩ := shared i ip
      obtain ⟨u,hu⟩ := shared j jp
      exact ⟨w,u,hw.trans hu.symm⟩
    have tail := ih (fun a ha => groups a (by simp [ha])) right
    rw [List.flatten_cons,List.length_cons]
    unfold count at one tail ⊢
    rw [List.filter_append,List.length_append]
    omega

-- b is a proposed pivot width. No smaller legal width has k free words.
theorem lower (w : W) (hide : Private s) (common : Common s q)
    (parts : List (List I)) (groups : Groups s q parts)
    (nd : parts.flatten.Nodup) (out : q ∉ parts.flatten)
    (b : Nat) (floor : ∀ j, 2*f+1 ≤ j → j < b →
      2^j < 2*ball j (f+1) + parts.length)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    parts.flatten.length * (2*f+2) + b ≤ billOf c parts.flatten + c q + parts.length := by
  have good := stable w ok same
  have bound := reserve w hide common parts.flatten nd out bank ok same
  have cap := classLimit common parts groups nd (cover w hide bank good)
  have price := accounting w hide bank good parts.flatten
  have need := demand hide (realizable _ bank ok) w q (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
  change f+1+(f+1) ≤ c q + 1 at need
  have pay := compare (c q) b _ _ f (by omega) floor bound cap
  omega

-- Arithmetic behind the attaining policy. d and h count disagreements
-- in the first word for a peer and the possible private choice at q.
theorem spare (d h f : Nat) (peer : d ≤ f) (own : h ≤ f) (apart : f < d+h) :
    2*((f-d)+(f-h))+2 ≤ 2*f+1 := by omega

theorem honestClass (c d f : Nat) (atLeast : 2*f+1 ≤ c) (lost : 0 < d) (peer : d ≤ f) :
    2*(f-d)+2 ≤ c := by omega

-- Suppose the truth has an unspent error after the marker tests.
-- After its expected block of u ones, a different target expects
-- v ones in a disjoint block. Cost is Hamming distance from received.
def mismatch (u total hits : Nat) := (u-hits)+(total-hits)

theorem tie (u v a b total hits other : Nat)
    (paid : a+b ≤ u+v) (both : hits+other ≤ total)
    (first : mismatch u total hits ≤ a) (second : mismatch v total other ≤ b) :
    mismatch u total hits = a ∧ mismatch v total other = b := by
  unfold mismatch at *
  omega

-- The widths for the registered three-group panel.
theorem threeClean : 2*ball 3 1 + 3 ≤ 2^3 ∧
    ∀ j : Nat, 1 ≤ j → j < 3 → 2^j < 2*ball j 1 + 3 := by
  constructor
  · decide
  intro j lo hi
  have cases : j = 1 ∨ j = 2 := by omega
  rcases cases with rfl | rfl <;> decide

theorem threeFault : 2*ball 4 2 + 3 ≤ 2^4 ∧
    ∀ j : Nat, 3 ≤ j → j < 4 → 2^j < 2*ball j 2 + 3 := by
  constructor
  · decide
  intro j lo hi
  have eq : j = 3 := by omega
  subst j
  decide

#print axioms empty
#print axioms ceiling
#print axioms leaves
#print axioms stop
#print axioms ordinary
#print axioms cut
#print axioms bound
#print axioms reserve
#print axioms strict
#print axioms increment
#print axioms compare
#print axioms classLimit
#print axioms lower
#print axioms spare
#print axioms honestClass
#print axioms tie
#print axioms threeClean
#print axioms threeFault
end Capacity
