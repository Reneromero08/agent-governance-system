/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price complementary measurements under partial overlap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting

Prepend Action, Wiring, Inventory, Capacity, Packing and Grid.
-/
set_option autoImplicit false
namespace Shared
open Action Wiring Inventory Capacity

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {v : Lives W I} {base : W}
variable {q p : I} {c : Stock I} {t : Plan I} {f : Nat}
variable {test : Nat → Bool} {next : Bool → Plan I} {z : I → Nat}

-- The same baseline row is used for every candidate subset. It need
-- not be a realizable row. Only its terminal family name matters.
def trace (z : I → Nat) : Plan I → I
  | .done u _ => u
  | .ask p test next => trace z (next (test (z p)))

def extra (z : I → Nat) (t : Plan I) (q : I) (xs : List I) :=
  if trace z t ∈ q :: xs then 0 else 1

def Line (s : Sensor W I) (z : I → Nat) (q : I) (xs : List I) :=
  ∀ p, p ≠ q → ∀ i, (i = q ∨ i ∈ xs) → i ≠ p → ∃ w, s w i false p = z p

theorem terminal (u : I) (b : Bool) (xs : List I) (nd : xs.Nodup) (out : q ∉ xs)
    (ok : Fixed s (.done u b) v) :
    mass q c base v xs + extra z (.done u b) q xs ≤ 2^(c q) := by
  by_cases inside : u ∈ q :: xs
  · simpa [extra,trace,inside] using
      (stop (c := c) (base := base) u b xs nd out ok)
  have dead (i : I) (hi : i ∈ q :: xs) (x : Bool) : v base i x = 0 := by
    apply Nat.eq_zero_of_not_pos
    intro live
    have e : u = i := congrArg Prod.fst (ok base i x [] live)
    exact inside (e.symm ▸ hi)
  have silent : rest c base v xs = 0 := by
    have vanishes (ys : List I) (sub : ∀ i ∈ ys, i ∈ q :: xs) :
        rest c base v ys = 0 := by
      unfold rest
      induction ys with
      | nil => rfl
      | cons i ys ih =>
        have e := dead i (sub i (by simp))
        specialize ih fun j hj => sub j (by simp [hj])
        simp [unit,e,ih]
    exact vanishes xs fun i hi => by simp [hi]
  have pos : 0 < 2^(c q) := Nat.two_pow_pos _
  have own := dead q (by simp)
  have e : extra z (.done u b) q xs ≤ 1 := by
    unfold extra
    split <;> omega
  simp only [mass,own,empty,silent]
  omega

-- At an ordinary observer one reply preserves both private volumes
-- and every peer whose lives still exceed its personal stock.
theorem ordinary (hide : Private s) (xs : List I) (common : Line s z q xs)
    (ne : p ≠ q) (bank : Fits (.ask p test next) c)
    (ok : Fixed s (.ask p test next) v) (same : Uniform s base (.ask p test next) v) :
    mass q c base v xs ≤ mass q (spend c p) base (update s v p test (test (z p))) xs := by
  have shared := common p ne
  let b := test (z p)
  have own (x : Bool) : update s v p test b base q x = v base q x := by
    by_cases live : 0 < v base q x
    · obtain ⟨a,eq⟩ := shared q (.inl rfl) (Ne.symm ne)
      have e := firstBit same q x live a
      cases x
      · simp [update,e,eq,b]
      · rw [← hide a q p (Ne.symm ne)] at e
        simp [update,e,eq,b]
    · simp [update,Nat.eq_zero_of_not_pos live]
  have sum : rest c base v xs ≤ rest (spend c p) base (update s v p test b) xs := by
    apply Grid.keep hide xs bank ok
    intro i hi h ip
    obtain ⟨a,eq⟩ := shared i (.inr hi) ip
    exact (exterior hide same i ip h a).trans (congrArg test eq)
  have paid : spend c p q = c q := by simp [spend,Ne.symm ne]
  unfold mass
  rw [paid,own,own]
  exact Nat.add_le_add_left sum _

theorem bound (hide : Private s) (xs : List I) (common : Line s z q xs)
    (nd : xs.Nodup) (out : q ∉ xs)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v) :
    mass q c base v xs + extra z t q xs ≤ 2^(c q) := by
  induction t generalizing c v with
  | done u b => exact terminal u b xs nd out ok
  | ask p test next ih =>
    have child := fun b => ih b (bank.2 b) (fixedStep ok b) (uniformStep same b)
    by_cases eq : p = q
    · subst p
      have split := cut (base := base) hide xs out bank ok
      have summed := Nat.add_le_add (child false) (child true)
      have hi := bank.1
      have he : c q = (c q-1)+1 := by omega
      simp only [spend,ite_true] at summed split
      conv => rhs; rw [he,Nat.pow_succ]
      have step : extra z (.ask q test next) q xs = extra z (next (test (z q))) q xs := rfl
      rw [step]
      cases test (z q) <;> omega
    have kept := ordinary hide xs common eq bank ok same
    have h := child (test (z p))
    have ev : spend c p q = c q := by simp [spend,Ne.symm eq]
    rw [ev] at h
    exact Nat.le_trans (Nat.add_le_add_right kept _) h

theorem reserve (w : W) (hide : Private s) (xs : List I) (common : Line s z q xs)
    (nd : xs.Nodup) (out : q ∉ xs)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    2*ball (c q) (f+1) + count c f xs + extra z t q xs ≤ 2^(c q) := by
  have u : Uniform s w t (fun _ _ _ => f+1) :=
    fun i x noise e v => same i x noise (Nat.le_of_lt_succ e) w v
  have h := bound hide xs common nd out bank ok u
  have k := Grid.initial c w f xs
  simp only [mass] at h
  omega

-- At a receiver q, each tied witness can use a *different* member m.
-- That member can also emit the baseline at q. This covers unions.
def Tied (s : Sensor W I) (D : I → Prop) (line : I → List I) :=
  ∀ q, D q → ∀ i ∈ line q, ∃ m, D m ∧ m ≠ q ∧ Grid.Meet s q i m

def Limit (orig : Stock I) (z : I → Nat) (t : Plan I) (f : Nat) (q : I) (xs : List I) :=
  count orig f xs + extra z t q xs ≤ 2^(orig q-(f+1))

theorem released (hide : Private s) (xs : List I) (common : Line s z q xs)
    (nd : xs.Nodup) (out : q ∉ xs) (orig : Stock I)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v)
    (paid : c q + (f+1) ≤ orig q + v base q false)
    (held : count orig f xs ≤ rest c base v xs)
    (dead : v base q false = 0) : Limit orig z t f q xs := by
  have a := bound hide xs common nd out bank ok same
  unfold Limit
  apply Nat.le_trans _ (Nat.pow_le_pow_right (n := 2) (by decide)
    (show c q ≤ orig q - (f+1) by omega))
  unfold mass at a
  omega

theorem chase (hide : Private s) (D : I → Prop) (line : I → List I)
    (axes : ∀ q, D q → Line s z q (line q) ∧ (line q).Nodup ∧ q ∉ line q)
    (two : ∀ i, ∃ q, D q ∧ q ≠ i) (links : Tied s D line) (orig : Stock I)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v)
    (paid : ∀ q, D q → c q + (f+1) ≤ orig q + v base q false)
    (held : ∀ q, D q → count orig f (line q) ≤ rest c base v (line q)) :
    ∃ q, D q ∧ Limit orig z t f q (line q) := by
  induction t generalizing c v with
  | done name x =>
    obtain ⟨q,dq,ne⟩ := two name
    obtain ⟨ax,nd,out⟩ := axes q dq
    refine ⟨q,dq,released hide _ ax nd out orig bank ok same (paid q dq) (held q dq) ?_⟩
    apply Nat.eq_zero_of_not_pos
    intro live
    exact ne (congrArg Prod.fst (ok base q false [] live)).symm
  | ask p test next ih =>
    by_cases dead : ∃ q, D q ∧ v base q false = 0
    · obtain ⟨q,dq,h⟩ := dead
      obtain ⟨ax,nd,out⟩ := axes q dq
      exact ⟨q,dq,released hide _ ax nd out orig bank ok same (paid q dq) (held q dq) h⟩
    have live (q : I) (dq : D q) : 0 < v base q false :=
      Nat.pos_of_ne_zero fun h => dead ⟨q,dq,h⟩
    let bit := test (z p)
    have own (q : I) (dq : D q) (ne : q ≠ p) : test (s base q false p) = bit := by
      obtain ⟨w,e⟩ := (axes q dq).1 p (Ne.symm ne) q (.inl rfl) ne
      exact (firstBit same q false (live q dq) w).trans (congrArg test e)
    have step := ih bit (bank.2 bit) (fixedStep ok bit) (uniformStep same bit)
    refine step ?_ ?_
    · intro q dq
      have zq := paid q dq
      by_cases eq : q = p
      · subst q
        have use := bank.1
        simp only [spend,ite_true,update]
        split <;> omega
      simpa [spend,eq,update,own q dq eq] using zq
    · intro q dq
      apply Nat.le_trans (held q dq)
      apply Grid.keep hide _ bank ok
      intro i hi short ip
      by_cases eq : p = q
      · subst p
        obtain ⟨m,dm,mp,a,b,h⟩ := links q dq i hi
        have e := (firstBit same m false (live m dm) b).symm.trans (own m dm mp)
        exact (exterior hide same i ip short a).trans ((congrArg test h).trans e)
      obtain ⟨a,e⟩ := (axes q dq).1 p eq i (.inr hi) ip
      exact (exterior hide same i ip short a).trans (congrArg test e)

theorem first (w : W) (hide : Private s) (D : I → Prop) (line : I → List I)
    (axes : ∀ q, D q → Line s z q (line q) ∧ (line q).Nodup ∧ q ∉ line q)
    (two : ∀ i, ∃ q, D q ∧ q ≠ i) (links : Tied s D line)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    ∃ q, D q ∧ Limit c z t f q (line q) := by
  have u : Uniform s w t (fun _ _ _ => f+1) :=
    fun i x noise a v => same i x noise (Nat.le_of_lt_succ a) w v
  exact chase hide D line axes two links c bank ok u (fun _ _ => Nat.le_refl _)
    (fun q _ => Grid.initial c w f (line q))

-- Baseline and all its single-coordinate variants coincide outside
-- their own receiver. A low all-baseline peer consumes the exception.
theorem follows (hide : Private s) (i : I)
    (ext : ∀ p, i ≠ p → ∃ w, s w i false p = z p)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v)
    (charged : c i < v base i false + v base i true) :
    trace z t = i := by
  induction t generalizing c v with
  | done name x =>
    rcases alive _ _ _ charged with h | h
    · exact congrArg Prod.fst (ok base i false [] h)
    · exact congrArg Prod.fst (ok base i true [] h)
  | ask p test next ih =>
    let b := test (z p)
    apply ih b (bank.2 b) (fixedStep ok b) (uniformStep same b)
    apply preserve hide bank.1 (fun r => realizable _ (bank.2 r) (fixedStep ok r))
      base i charged
    intro ip
    obtain ⟨w,e⟩ := ext p ip
    exact (exterior hide same i ip charged w).trans (congrArg test e)

theorem origin (w : W) (hide : Private s) (i : I)
    (ext : ∀ p, i ≠ p → ∃ u, s u i false p = z p)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f)
    (miss : trace z t ≠ i) : 2*f+2 ≤ c i := by
  have u : Uniform s w t (fun _ _ _ => f+1) :=
    fun j x noise a v => same j x noise (Nat.le_of_lt_succ a) w v
  apply Classical.byContradiction
  intro small
  apply miss
  apply follows hide i ext bank ok u
  change c i < f+1+(f+1)
  omega

theorem separate {m : I} {xs ys : List I}
    (disjoint : ∀ i ∈ q :: xs, i ∉ m :: ys) :
    extra z t q xs = 1 ∨ extra z t m ys = 1 := by
  unfold extra
  split
  · rename_i h
    right
    have miss := disjoint _ h
    split <;> simp_all
  · exact .inl rfl

theorem less (xs ys : List I) (sub : xs.Sublist ys) :
    extra z t q ys ≤ extra z t q xs := by
  unfold extra
  split
  · omega
  · rename_i h
    split
    · rename_i e
      exact False.elim (h ((sub.cons_cons q).subset e))
    · omega

omit [DecidableEq I] in
theorem omitted (c : Stock I) (f : Nat) {xs ys : List I} (sub : xs.Sublist ys) :
    xs.length - count c f xs ≤ ys.length - count c f ys := by
  have le (a : List I) := List.length_filter_le (Thin c f) a
  induction sub with
  | slnil => exact Nat.le_refl _
  | cons i _ ih =>
    unfold count at *
    simp only [List.length_cons, List.filter_cons]
    split <;> try simp only [List.length_cons]
    all_goals omega
  | @cons_cons l r i sub ih =>
    unfold count at *
    have lhs := le l
    have rhs := le r
    simp only [List.length_cons, List.filter_cons]
    split <;> try simp only [List.length_cons]
    all_goals omega

-- At the private minimum the two balls exactly fill the binary cube.
theorem partition (k : Nat) : ∀ a b, a + b = k + 1 →
    ball k a + ball k b = 2^k := by
  induction k with
  | zero =>
    intro a b h
    have e : (a = 0 ∧ b = 1) ∨ (a = 1 ∧ b = 0) := by omega
    rcases e with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide
  | succ k ih =>
    intro a b h
    have full (n : Nat) : ∀ v, n < v → ball n v = 2^n := by
      induction n with
      | zero => intro v hv; simp [ball, Nat.ne_of_gt hv]
      | succ n rec =>
        intro v hv
        rw [ball,rec _ (by omega),rec _ (by omega),Nat.pow_succ]
        omega
    by_cases ea : a = 0
    · rw [ea,empty,full _ _ (by omega),Nat.zero_add]
    by_cases eb : b = 0
    · rw [eb,empty,full _ _ (by omega),Nat.add_zero]
    have left := ih (a-1) b (by omega)
    have right := ih a (b-1) (by omega)
    simp only [ball, Nat.pow_succ]
    omega

-- Transfer any extra copies at line witnesses back to their receiver.
-- Both capacities gain at least one slot per extra copy.
def funds (c : Stock I) (f : Nat) (q : I) (xs : List I) :=
  c q + (xs.length - count c f xs)

theorem grow (c d f : Nat) (wide : 2*f+1 ≤ c)
    (paid : 2*ball c (f+1) + d ≤ 2^c) (n : Nat) :
    2*ball (c+n) (f+1) + (d+n) ≤ 2^(c+n) := by
  induction n with
  | zero => exact paid
  | succ n ih => exact increment (c+n) (d+n) f (by omega) ih

theorem growLater (c d f : Nat) (wide : 2*f+1 ≤ c)
    (paid : d ≤ 2^(c-(f+1))) (n : Nat) :
    d+n ≤ 2^(c+n-(f+1)) := by
  induction n with
  | zero => exact paid
  | succ n ih =>
    have pos : 0 < 2^(c+n-(f+1)) := Nat.two_pow_pos _
    rw [show c+n.succ-(f+1) = c+n-(f+1)+1 by omega,Nat.pow_succ]
    omega

theorem budget (w : W) (hide : Private s) (xs : List I) (common : Line s z q xs)
    (nd : xs.Nodup) (out : q ∉ xs) (existsPeer : 0 < xs.length)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    2*f+2 ≤ funds c f q xs ∧
    2*ball (funds c f q xs) (f+1) + (xs.length + extra z t q xs) ≤ 2^(funds c f q xs) ∧
    xs.length * (2*f+1) + funds c f q xs ≤ billOf c xs + c q := by
  have h := reserve w hide xs common nd out bank ok same
  have price := accounting w hide bank (stable w ok same) xs
  rw [show 2*f+2 = 2*f+1+1 from rfl, Nat.mul_succ] at price
  have need := demand hide (realizable _ bank ok) w q (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
  change f+1+(f+1) ≤ c q + 1 at need
  have cap : count c f xs ≤ xs.length := List.length_filter_le _ _
  have paid := grow (c q) (count c f xs + extra z t q xs) f (by omega) (by omega)
    (xs.length - count c f xs)
  unfold funds
  refine ⟨?_,by omega,by omega⟩
  by_cases min : c q = 2*f+1
  · have cover := partition (2*f+1) (f+1) (f+1) (by omega)
    rw [min] at h
    omega
  · omega

theorem unionWidth (xs ys : List I) (sub : xs.Sublist ys)
    (high : 2*f+1 ≤ c q) (limited : Limit c z t f q xs) :
    xs.length + extra z t q ys ≤ 2^(funds c f q ys - (f+1)) := by
  have add := growLater (c q) _ f high limited (ys.length - count c f ys)
  have omittedHere := omitted c f sub
  have miss := less (z := z) (t := t) (q := q) xs ys sub
  unfold funds
  omega

-- tag q = 1 reserves the baseline. At most one receiver gets zero.
def Tags (nodes : List I) (tag : Stock I) :=
  (∀ q ∈ nodes, tag q ≤ 1) ∧
  ∀ q ∈ nodes, ∀ p ∈ nodes, q ≠ p → tag q = 1 ∨ tag p = 1

def Admits (f : Nat) (nodes : List I) (full : I → List I)
    (tied : (I → Prop) → I → List I) (tag width : Stock I) :=
  (∀ q ∈ nodes, 2*f+2 ≤ width q ∧
    2*ball (width q) (f+1) + ((full q).length + tag q) ≤ 2^(width q)) ∧
  ∀ D : I → Prop, (∀ q, D q → q ∈ nodes) → (∀ i, ∃ q, D q ∧ q ≠ i) →
    ∃ q, D q ∧ (tied D q).length + tag q ≤ 2^(width q-(f+1))

def Panel (s : Sensor W I) (z : I → Nat) (nodes : List I)
    (full : I → List I) (tied : (I → Prop) → I → List I) :=
  (∀ q ∈ nodes, Line s z q (full q) ∧ (full q).Nodup ∧ q ∉ full q ∧ 0 < (full q).length) ∧
  (∀ q ∈ nodes, ∀ p ∈ nodes, q ≠ p → ∀ i ∈ q :: full q, i ∉ p :: full p) ∧
  ∀ D : I → Prop, (∀ q, D q → q ∈ nodes) → (∀ i, ∃ q, D q ∧ q ≠ i) →
    Tied s D (tied D) ∧ ∀ q, D q → (tied D q).Sublist (full q)

omit [DecidableEq I] in
theorem sumBudget (nodes : List I) (full : I → List I) (width : Stock I)
    (each : ∀ q ∈ nodes, (full q).length * (2*f+1) + width q ≤ billOf c (full q) + c q) :
    (nodes.map full).flatten.length * (2*f+1) + billOf width nodes ≤
      Grid.portions c full nodes := by
  induction nodes with
  | nil => simp [Grid.portions,billOf]
  | cons q nodes ih =>
    have one := each q (by simp)
    specialize ih fun i hi => each i (by simp [hi])
    unfold Grid.portions billOf at *
    simp only [List.map_cons,List.flatten_cons,List.length_append,Nat.add_mul,List.sum_cons]
    omega

variable {nodes : List I} {full : I → List I} {tied : (I → Prop) → I → List I}

theorem certificate (w : W) (hide : Private s) (panel : Panel s z nodes full tied)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    let tag := fun q => extra z t q (full q)
    let width := fun q => funds c f q (full q)
    Tags nodes tag ∧ Admits f nodes full tied tag width ∧
    (nodes.map full).flatten.length * (2*f+1) + billOf width nodes ≤
      Grid.portions c full nodes := by
  intro tag width
  have ax q h := panel.1 q h
  have payment q h := budget w hide (full q) (ax q h).1 (ax q h).2.1 (ax q h).2.2.1
    (ax q h).2.2.2 bank ok same
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩,sumBudget _ _ _ (fun q h => (payment q h).2.2)⟩
  · intro q _
    unfold tag extra
    split <;> omega
  · exact fun q h p k ne => separate (panel.2.1 q h p k ne)
  · exact fun q h => ⟨(payment q h).1,(payment q h).2.1⟩
  · intro D sub two
    obtain ⟨links,part⟩ := panel.2.2 D sub two
    have small (q : I) (d : D q) :
        Line s z q (tied D q) ∧ (tied D q).Nodup ∧ q ∉ tied D q := by
      obtain ⟨common,nd,out,_⟩ := ax q (sub q d)
      have h := part q d
      refine ⟨?_,nd.sublist h,fun e => out (h.subset e)⟩
      intro p ne i inside
      exact common p ne i (inside.imp_right (fun member => h.subset member))
    obtain ⟨q,d,h⟩ := first w hide D _ small two links bank ok same
    have need := demand hide (realizable _ bank ok) w q (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
    change f+1+(f+1) ≤ c q + 1 at need
    exact ⟨q,d,unionWidth _ _ (part q d) (by omega) h⟩

theorem sparse (w : W) (hide : Private s) (panel : Panel s z nodes full tied)
    (price : Nat) (best : ∀ tag width, Tags nodes tag →
      Admits f nodes full tied tag width → price ≤ billOf width nodes)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    (nodes.map full).flatten.length * (2*f+1) + price ≤ Grid.portions c full nodes := by
  obtain ⟨tags,admits,money⟩ := certificate w hide panel bank ok same
  exact Nat.le_trans (Nat.add_le_add_left (best _ _ tags admits) _) money

def raiseWidth (tag width : Stock I) (i : I) := width i + (1-tag i)

omit [DecidableEq I] in
theorem sameBill (nodes : List I) (tag width : Stock I) (one : ∀ q ∈ nodes, tag q = 1) :
    billOf (raiseWidth tag width) nodes = billOf width nodes := by
  induction nodes with
  | nil => rfl
  | cons p nodes ih =>
    specialize ih fun q h => one q (by simp [h])
    change raiseWidth tag width p + billOf (raiseWidth tag width) nodes =
      width p + billOf width nodes
    rw [ih]
    simp [raiseWidth,one p (by simp)]

omit [DecidableEq I] in
theorem plusOne (nodes : List I) (tag width : Stock I) (nd : nodes.Nodup)
    (tags : Tags nodes tag) :
    billOf (raiseWidth tag width) nodes ≤ billOf width nodes + 1 := by
  induction nodes with
  | nil => exact Nat.zero_le _
  | cons p nodes ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp nd
    have h : Tags nodes tag :=
      ⟨fun q h => tags.1 q (by simp [h]),
       fun q h i k => tags.2 q (by simp [h]) i (by simp [k])⟩
    change raiseWidth tag width p + billOf (raiseWidth tag width) nodes ≤
      width p + billOf width nodes + 1
    by_cases one : tag p = 1
    · specialize ih tail h
      unfold raiseWidth at *
      omega
    · have others (i : I) (hi : i ∈ nodes) : tag i = 1 :=
        (tags.2 p (by simp) i (by simp [hi]) (fun e => absent (e.symm ▸ hi))).resolve_left one
      rw [sameBill nodes tag width others]
      simp only [raiseWidth]
      omega

omit [DecidableEq I] in
theorem raiseAll (tag width : Stock I) (tags : Tags nodes tag)
    (admits : Admits f nodes full tied tag width) :
    Admits f nodes full tied (fun _ => 1) (raiseWidth tag width) := by
  constructor
  · intro q h
    obtain ⟨lo,room⟩ := admits.1 q h
    have small := tags.1 q h
    have more := grow _ _ _ (by omega) room (1-tag q)
    simp only [raiseWidth]
    exact ⟨by omega,by omega⟩
  · intro D sub two
    obtain ⟨q,d,limit⟩ := admits.2 D sub two
    have lo := (admits.1 q (sub q d)).1
    have small := tags.1 q (sub q d)
    have more := growLater (width q) _ f (by omega) limit (1-tag q)
    refine ⟨q,d,?_⟩
    simp only [raiseWidth]
    omega

theorem anchored (w : W) (hide : Private s) (panel : Panel s z nodes full tied)
    (nd : nodes.Nodup) (o : I) (ext : ∀ p, o ≠ p → ∃ u, s u o false p = z p)
    (apart : ∀ q ∈ nodes, o ∉ q :: full q) (others : List I)
    (price : Nat) (best : ∀ width,
      Admits f nodes full tied (fun _ => 1) width → price ≤ billOf width nodes)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    ((nodes.map full).flatten.length + 1 + others.length) * (2*f+1) + price ≤
      Grid.portions c full nodes + c o + billOf c others := by
  let tag := fun q => extra z t q (full q)
  let width := fun q => funds c f q (full q)
  obtain ⟨tags,admits,money⟩ := certificate w hide panel bank ok same
  have opt := best _ (raiseAll tag width tags admits)
  have pay : price + (2*f+1) ≤ billOf width nodes + c o := by
    by_cases eq : trace z t = o
    · have one (q : I) (hq : q ∈ nodes) : tag q = 1 := by
        have e := apart q hq
        unfold tag extra
        split
        · rename_i hit
          exact False.elim (e (eq ▸ hit))
        · rfl
      rw [sameBill _ _ _ one] at opt
      have need := demand hide (realizable _ bank ok) w o (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
      change f+1+(f+1) ≤ c o + 1 at need
      omega
    · have extraPay := origin w hide o ext bank ok same eq
      have newBill := plusOne nodes tag width nd tags
      omega
  have more := accounting w hide bank (stable w ok same) others
  rw [show 2*f+2 = 2*f+1+1 from rfl,Nat.mul_succ] at more
  have cap : count c f others ≤ others.length := List.length_filter_le _ _
  change _ + billOf width nodes ≤ _ at money
  rw [Nat.add_mul,Nat.add_mul,Nat.one_mul]
  omega

-- Count the available honest suffixes after the first yes.
def free (d g : Nat) := 2^d - 2*ball d (g+1)

def splitWords (c : Nat) : Nat → Nat
  | 0 => free (c-1) 0
  | g+1 => free (c-1) (g+1) + splitWords (c-1) g

theorem mono (c a b : Nat) (le : a ≤ b) (fin : b ≤ c+1) :
    ball c a ≤ ball c b := by
  induction b with
  | zero => simp [show a = 0 by omega]
  | succ b ih =>
    by_cases same : a = b+1
    · simp [same]
    · exact Nat.le_trans (ih (by omega) (by omega)) (Nat.le_of_lt (strict c b (by omega)))

theorem countWords (d g : Nat) (width : 2*g+1 ≤ d) :
    free d g + 2*ball d (g+1) = 2^d := by
  have volume := partition d (g+1) (d-g) (by omega)
  have more := mono d (g+1) (d-g) (by omega) (by omega)
  unfold free
  omega

theorem branches (c f : Nat) (width : 2*f+2 ≤ c) :
    splitWords c f + 2^(c-(f+1)) = free c f := by
  have whole := countWords c f (by omega)
  induction f generalizing c with
  | zero =>
    have first := countWords (c-1) 0 (by omega)
    have e : ball c 1 = ball (c-1) 1 := by
      conv => lhs; rw [show c = c-1+1 by omega,ball]
      simp [empty]
    have p : 2^c = 2^(c-1)*2 := by
      conv => lhs; rw [show c = c-1+1 by omega,Nat.pow_succ]
    rw [splitWords]
    simp only [Nat.zero_add] at whole first ⊢
    omega
  | succ f ih =>
    have sub := countWords (c-1) f (by omega)
    specialize ih (c-1) (by omega) sub
    have first := countWords (c-1) (f+1) (by omega)
    have e : ball c (f+1+1) = ball (c-1) (f+1+1) + ball (c-1) (f+1) := by
      conv => lhs; rw [show c = c-1+1 by omega,ball]
      rfl
    have p : 2^c = 2^(c-1)*2 := by
      conv => lhs; rw [show c = c-1+1 by omega,Nat.pow_succ]
    rw [splitWords]
    rw [show c-(f.succ+1) = c-1-(f+1) by omega]
    omega

#print axioms terminal
#print axioms ordinary
#print axioms bound
#print axioms reserve
#print axioms released
#print axioms chase
#print axioms first
#print axioms follows
#print axioms origin
#print axioms separate
#print axioms less
#print axioms omitted
#print axioms partition
#print axioms grow
#print axioms growLater
#print axioms budget
#print axioms unionWidth
#print axioms sumBudget
#print axioms certificate
#print axioms sparse
#print axioms sameBill
#print axioms plusOne
#print axioms raiseAll
#print axioms anchored
#print axioms mono
#print axioms countWords
#print axioms branches
end Shared
