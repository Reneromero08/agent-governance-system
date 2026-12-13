/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 measure the cost of hiding the wiring when ambiguous comparisons form cycles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

proof.py prepends Action, Switching and Inventory. A graph is on the
family names of one side. The second side uses the transpose graph.
-/
set_option autoImplicit false
namespace Cycles
open Action Wiring Inventory

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {c : Stock I} {t : Plan I} {f : Nat}
variable {a b r : List I} {q : I → I} {g : I → I → Prop}
variable {h : Bool} {D T : I → Prop}

def Plural (T : I → Prop) := ∃ i, T i ∧ ∃ j, T j ∧ i ≠ j

-- Every nonsingleton subset contains a missing arrow. When h is
-- true, require its tail to have no outgoing arrow in that subset.
def Pass (g : I → I → Prop) (h : Bool) (D : I → Prop) :=
  ∀ T : I → Prop, (∀ i, T i → D i) → Plural T →
    ∃ i, T i ∧ (∃ j, T j ∧ i ≠ j ∧ ¬ g i j) ∧
      (h = true → ∀ j, T j → ¬ g i j)

def Meet (s : Sensor W I) (p i j : I) :=
  ∃ u v, s u i false p = s v j false p

structure Side (a : List I) (q : I → I) (g : I → I → Prop) : Prop where
  different : ∀ i ∈ a, ∀ j ∈ a, q i ≠ j
  separate : ∀ i ∈ a, ∀ j ∈ a, q i = q j → i = j
  irreflexive : ∀ i ∈ a, ¬ g i i

structure Witness (s : Sensor W I) (a : List I) (q : I → I) (g : I → I → Prop)
    : Prop extends Side a q g where
  arrow : ∀ i ∈ a, ∀ j ∈ a, g i j → Meet s (q i) i j
  other : ∀ p i, i ∈ a → i ≠ p → q i ≠ p → ∀ j, j ∈ a → j ≠ p → q j ≠ p → Meet s p i j

omit [DecidableEq I] in
theorem rev {p i j : I} (e : Meet s p i j) : Meet s p j i := by
  obtain ⟨u,v,hv⟩ := e
  exact ⟨v,u,hv.symm⟩

omit [DecidableEq I] in
theorem reciprocal (w : Witness s a q g) {i j : I} (hi : i ∈ a) (hj : j ∈ a)
    (ne : i ≠ j) (ij : g i j) (ji : g j i) : Conflict s i j := by
  refine ⟨ne, ?_⟩
  intro p ip jp
  by_cases x : q i = p
  · exact x ▸ w.arrow i hi j hj ij
  by_cases y : q j = p
  · subst p
    exact rev (w.arrow j hj i hi ji)
  exact w.other p i hi ip x j hj jp y

omit [DecidableEq I] in
theorem noSink (w : Witness s a q g) (inSide : ∀ i, T i → i ∈ a)
    (many : Plural T) (outgoing : ∀ i, T i → ∃ j, T j ∧ g i j) :
    Linked s T := by
  classical
  intro p
  by_cases found : ∃ i, T i ∧ q i = p
  · obtain ⟨i, hi, rfl⟩ := found
    obtain ⟨j,hj,ij⟩ := outgoing i hi
    have im := inSide i hi
    have jm := inSide j hj
    have jn := Ne.symm (w.different i im j jm)
    refine ⟨j,hj,jn,?_⟩
    intro k hk kn
    by_cases same : k = i
    · subst k
      exact w.arrow i im j jm ij
    have km := inSide k hk
    apply w.other (q i) k km kn (fun e => same (w.separate k km i im e)) j jm jn
    intro e
    have eq := w.separate j jm i im e
    subst j
    exact w.irreflexive i im ij
  · have away (k : I) (hk : T k) : q k ≠ p := fun e => found ⟨k,hk,e⟩
    obtain ⟨i,hi,j,hj,ne⟩ := many
    have center : ∃ k, T k ∧ k ≠ p := by
      by_cases eq : i = p
      · subst p
        exact ⟨j,hj,Ne.symm ne⟩
      · exact ⟨i,hi,eq⟩
    obtain ⟨m,hm,mn⟩ := center
    exact ⟨m,hm,mn,fun k hk kn =>
      w.other p k (inSide k hk) kn (away k hk) m (inSide m hm) mn (away m hm)⟩

def Goal (s : Sensor W I) (t : Plan I) (f : Nat) (h : Bool) :=
  Robust s t f ∧ (h = true → Equal s t f)

theorem necessary (base : W) (priv : Private s) (w : Witness s a q g)
    (fits : Fits t c) (ok : Goal s t f h) :
    Pass g h (fun i => i ∈ a.filter (Thin c f)) := by
  classical
  intro T sub many
  have inside (i : I) (hi : T i) := (List.mem_filter.mp (sub i hi)).1
  have cheap (i : I) (hi : T i) := (List.mem_filter.mp (sub i hi)).2
  by_cases quiet : h = true
  · have sink : ∃ i, T i ∧ ∀ j, T j → ¬ g i j := by
      apply Classical.byContradiction
      intro absent
      have outgoing (i : I) (hi : T i) : ∃ j, T j ∧ g i j := by
        apply Classical.byContradiction
        intro no
        exact absent ⟨i,hi,fun j hj arrow => no ⟨j,hj,arrow⟩⟩
      have core := noSink w inside many outgoing
      obtain ⟨i,hi,j,hj,ne⟩ := many
      have fixed : Fixed s t (fun _ _ _ => f+1) :=
        fun z k x noise hn => ok.1 (fun _ _ => z) k x noise (Nat.le_of_lt_succ hn)
      obtain ⟨k,hk,lt⟩ := linkedCost base priv T core i j hi hj ne fits fixed (ok.2 quiet)
      have small := cheap k hk
      simp [Thin] at small
      omega
    obtain ⟨v,hv,no⟩ := sink
    obtain ⟨i,hi,j,hj,ne⟩ := many
    refine ⟨v,hv,?_,fun _ => no⟩
    by_cases eq : v = i
    · subst v
      exact ⟨j,hj,ne,no j hj⟩
    · exact ⟨i,hi,eq,no i hi⟩
  · obtain ⟨i,hi,j,hj,ne⟩ := many
    by_cases ij : g i j
    · refine ⟨j,hj,⟨i,hi,Ne.symm ne,?_⟩,fun e => False.elim (quiet e)⟩
      intro ji
      have bad := reciprocal w (inside i hi) (inside j hj) ne ij ji
      exact cover base priv fits ok.1 i j bad (cheap i hi) (cheap j hj)
    · exact ⟨i,hi,⟨j,hj,ne,ij⟩,fun e => False.elim (quiet e)⟩

structure Outside (s : Sensor W I) (a b r : List I) : Prop where
  unique : r.Nodup
  sides : ∀ i ∈ a, ∀ j ∈ b, Conflict s i j
  cross : ∀ i ∈ a++b, ∀ j ∈ r, Conflict s i j
  isolated : ∀ i ∈ r, ∀ j ∈ r, i ≠ j → Conflict s i j

def Limit (a : List I) (g : I → I → Prop) (h : Bool) (k : Nat) :=
  ∀ xs : List I, xs.Sublist a → Pass g h (fun i => i ∈ xs) → xs.length ≤ k

theorem bill {u : I → I} {e : I → I → Prop} {k : Nat}
    (base : W) (priv : Private s) (outside : Outside s a b r)
    (first : Witness s a q g) (second : Witness s b u e)
    (one : 1 ≤ k) (left : Limit a g h k) (right : Limit b e h k)
    (fits : Fits t c) (ok : Goal s t f h) :
    (a++b++r).length * (2*f+2) ≤ billOf c (a++b++r) + k := by
  have ca : count c f a ≤ k := left _ List.filter_sublist (necessary base priv first fits ok)
  have cb : count c f b ≤ k := right _ List.filter_sublist (necessary base priv second fits ok)
  have valid := cover base priv fits ok.1
  have cr := isolates valid r outside.unique outside.isolated
  have upper := combine valid outside.cross (combine valid outside.sides ca cb) (Nat.le_trans cr one)
  exact Nat.le_trans (accounting base priv fits ok.1 _) (Nat.add_le_add_left upper _)

-- Synthesis. Chart facts constrain only the definite yes and no
-- entries. On omitted entries the answer can vary completely freely.
structure Local (s : Sensor W I) : Prop where
  member : ∀ w i x p, (decide (s w i x p < 2)) = decide (i = p)
  secret : ∀ w i x, (s w i x i == 1) = x

def Y (v : Nat) := v == 2 || v == 4

structure Tests (s : Sensor W I) (a : List I) (q : I → I) (g : I → I → Prop)
    : Prop extends Side a q g where
  diagonal : ∀ i ∈ a, ∀ w x, Y (s w i x (q i)) = true
  negative : ∀ i ∈ a, ∀ j ∈ a, i ≠ j → ¬ g i j → ∀ w x, Y (s w j x (q i)) = false

omit [DecidableEq I] in
theorem clean (plan : Plan I) (row : Nat → I → Nat) (noise : List Bool)
    (budget : errors noise ≤ 0) : play plan row noise = play plan row [] := by
  induction plan generalizing row noise with
  | done i x => rfl
  | ask p test next ih =>
    cases noise with
    | nil => rfl
    | cons b rest =>
      cases b
      · change 0 + errors rest ≤ 0 at budget
        rw [Nat.zero_add] at budget
        simp only [play, List.headD_cons, List.tail_cons, List.headD_nil, List.tail_nil]
        exact congrArg (fun r : List Bool × (I × Bool) =>
          ((xor (test (row 0 p)) false) :: r.1, r.2)) (ih _ _ _ budget)
      · simp [errors] at budget

def Honest (s : Sensor W I) (h : Bool) (D : I → Prop) (t : Plan I) :=
  (∀ i, D i → ∀ x (a : Nat → I → W), (play t (fun n p => s (a n p) i x p) []).2 = (i,x)) ∧
  (h = true → ∀ i, D i → ∀ x v w, play t (fun _ => s v i x) [] = play t (fun _ => s w i x) [])

def Solves (s : Sensor W I) (h : Bool) (D : I → Prop) (c : Stock I) :=
  ∃ t, Fits t c ∧ Honest s h D t

omit [DecidableEq I] in
theorem exactZero (ok : Honest s h (fun _ => True) t) : Goal s t 0 h := by
  constructor
  · intro schedule i x noise budget
    rw [clean _ _ _ budget]
    exact ok.1 i trivial x schedule
  · intro hide i x noise budget v w
    rw [clean _ _ _ budget, clean _ _ _ budget]
    exact ok.2 hide i trivial x v w

theorem branch (p : I) (test : Nat → Bool) (kids : Bool → I → Prop)
    (paid : 0 < c p)
    (route : ∀ i, D i → ∀ x w, kids (test (s w i x p)) i)
    (quiet : h = true → ∀ i, D i → ∀ x v w, test (s v i x p) = test (s w i x p))
    (sub : ∀ b, Solves s h (kids b) (spend c p)) :
    Solves s h D c := by
  classical
  let next := fun b => Classical.choose (sub b)
  have spec (b : Bool) : Fits (next b) (spend c p) ∧ Honest s h (kids b) (next b) :=
    Classical.choose_spec (sub b)
  refine ⟨.ask p test next, ⟨paid,fun b => (spec b).1⟩,?_,?_⟩
  · intro i hi x schedule
    simp [play]
    exact (spec _).2.1 i (route i hi x (schedule 0 p)) x (fun n => schedule (n+1))
  · intro hide i hi x v w
    simp [play, quiet hide i hi x v w]
    have eq := (spec _).2.2 hide i (route i hi x w) x v w
    rw [eq]
    simp

theorem single (localFacts : Local s) (i : I) (unique : ∀ k, D k → k = i)
    (paid : 0 < c i) : Solves s h D c := by
  refine ⟨.ask i (fun v => v == 1) (fun x => .done i x), ⟨paid,fun _ => trivial⟩,?_,?_⟩
  · intro k hk x schedule
    rw [unique k hk]
    simp [play, localFacts.secret]
  · intro _ k hk x v w
    rw [unique k hk]
    simp [play, localFacts.secret]

def Child (g : I → I → Prop) (T : I → Prop) (i : I) (b : Bool) (k : I) :=
  T k ∧ (if b then k = i ∨ g i k else k ≠ i)

theorem reduceGroup (facts : Local s) (test : Tests s a q g)
    (pass : Pass g h D) (domain : ∀ i, D i → i ∈ a)
    (fuel : Nat) (roster : List I) (bound : roster.length ≤ fuel)
    (live : ∃ i, T i) (within : ∀ i, T i → i ∈ roster)
    (sub : ∀ i, T i → D i) (own : ∀ i, T i → 0 < c i)
    (free : ∀ i, T i → ∀ j, T j → i ≠ j → ¬ g i j → 0 < c (q i)) :
    Solves s h T c := by
  classical
  induction fuel generalizing T roster c with
  | zero =>
    obtain ⟨i,hi⟩ := live
    have pos := List.length_pos_of_mem (within i hi)
    omega
  | succ fuel ih =>
    by_cases many : Plural T
    · obtain ⟨i, hi, ⟨j,hj,ne,no⟩, sink⟩ := pass T sub many
      have mem (k : I) (hk : T k) := domain k (sub k hk)
      have im := mem i hi
      apply branch (q i) Y (Child g T i) (free i hi j hj ne no)
      · intro k hk x w
        refine ⟨hk,?_⟩
        by_cases eq : i = k
        · subst k
          simp [test.diagonal i im]
        by_cases arc : g i k
        · split
          · exact Or.inr arc
          · exact Ne.symm eq
        · simp [test.negative i im k (mem k hk) eq arc, Ne.symm eq]
      · intro hide k hk x v w
        by_cases eq : i = k
        · subst k
          simp [test.diagonal i im]
        · simp [test.negative i im k (mem k hk) eq (sink hide k hk)]
      · intro bit
        let lost := if bit then j else i
        have present : lost ∈ roster := by
          cases bit
          · exact within i hi
          · exact within j hj
        have smaller : (roster.erase lost).length ≤ fuel := by
          rw [List.length_erase_of_mem present]
          omega
        apply ih (roster.erase lost) smaller
        · cases bit
          · exact ⟨j,hj,Ne.symm ne⟩
          · exact ⟨i,hi,Or.inl rfl⟩
        · intro k hk
          have diff : k ≠ lost := by
            intro e
            subst k
            cases bit <;> simp [Child, lost, no, Ne.symm ne] at hk
          exact (List.mem_erase_of_ne diff).mpr (within k hk.1)
        · exact fun k hk => sub k hk.1
        · intro k hk
          have diff := Ne.symm (test.different i im k (mem k hk.1))
          simpa [spend, diff] using own k hk.1
        · intro k hk l hl diff absent
          have unused : q k ≠ q i := by
            intro e
            have eq := test.separate k (mem k hk.1) i im e
            subst k
            cases bit
            · exact hk.2 rfl
            · exact Or.elim hl.2 (Ne.symm diff) absent
          simpa [spend, unused] using free k hk.1 l hl.1 diff absent
    · obtain ⟨i,hi⟩ := live
      apply single facts i _ (own i hi)
      intro k hk
      exact Classical.byContradiction fun ne => many ⟨k,hk,i,hi,ne⟩

theorem screen (facts : Local s) (extras : List I) (distinct : extras.Nodup)
    (apart : ∀ i ∈ extras, ¬ D i) (paid : ∀ i, 0 < c i)
    (spares : ∀ i ∈ extras, 1 < c i)
    (fallback : ∀ d : Stock I, (∀ i, 0 < d i) → Solves s h D d) :
    Solves s h (fun i => D i ∨ i ∈ extras) c := by
  induction extras generalizing c with
  | nil =>
    simpa using fallback c paid
  | cons p xs ih =>
    obtain ⟨fresh, unique⟩ := List.nodup_cons.mp distinct
    have high := spares p (by simp)
    have remains (i : I) : 0 < spend c p i := by
      by_cases e : i = p
      · subst i
        simp [spend]
        omega
      · simpa [spend,e] using paid i
    apply branch p (fun v => decide (v < 2))
      (fun b i => if b then i = p else D i ∨ i ∈ xs) (paid p)
    · intro i hi x w
      rw [facts.member]
      by_cases eq : i = p
      · simp [eq]
      · simpa [eq] using hi
    · intro _ i _ x v w
      rw [facts.member, facts.member]
    · intro b
      cases b
      · apply ih unique (fun i m => apart i (List.mem_cons_of_mem p m)) remains
        intro i m
        have ne : i ≠ p := by intro eq; subst i; exact fresh m
        simpa [spend,ne] using spares i (List.mem_cons_of_mem p m)
      · exact single facts p (fun _ eq => eq) (remains p)

theorem sufficient (facts : Local s) (test : Tests s a q g) (pass : Pass g h D)
    (domain : ∀ i, D i → i ∈ a) (live : ∃ i, D i)
    (extras : List I) (distinct : extras.Nodup) (rest : ∀ i, i ∈ extras ↔ ¬ D i)
    (paid : ∀ i, 0 < c i) (spares : ∀ i ∈ extras, 1 < c i) :
    ∃ t, Fits t c ∧ Goal s t 0 h := by
  classical
  have fallback (d : Stock I) (positive : ∀ i, 0 < d i) : Solves s h D d :=
    reduceGroup facts test pass domain a.length a (Nat.le_refl _)
      live domain (fun _ hi => hi) (fun i _ => positive i) (fun i _ _ _ _ _ => positive (q i))
  obtain ⟨t,fits,ok⟩ := screen facts extras distinct (fun i => (rest i).mp) paid spares fallback
  refine ⟨t,fits,exactZero ?_⟩
  have all (i : I) : D i ∨ i ∈ extras := by
    rw [rest]
    exact Classical.em (D i)
  exact ⟨fun i _ => ok.1 i (all i), fun quiet i _ => ok.2 quiet i (all i)⟩

-- Each positive marker reply gives its label one point and costs
-- every other label one. Two different scores never sum to a positive.
abbrev Label (I : Type) := I × Bool
abbrev Score (I : Type) := Label I → Int

def Apart (score : Score I) := ∀ a b, a ≠ b → score a + score b ≤ 0

def mark (score : Score I) (m : Label I) (b : Bool) : Score I :=
  fun a => score a + if b then (if m = a then 1 else -1) else 0

theorem maintain {score : Score I} (ok : Apart score) (m : Label I) (b : Bool) :
    Apart (mark score m b) := by
  intro i j ne
  have old := ok i j ne
  unfold mark
  by_cases eq : m = i
  · subst m
    cases b <;> simp [ne] <;> omega
  · cases b <;> by_cases e : m = j <;> simp [eq,e,Ne.symm ne] <;> omega

def marker (x : Bool) (v : Nat) := decide (v < 2) && ((v == 1) == x)

theorem signal (facts : Local s) (w : W) (i : I) (x : Bool) (m : Label I) :
    marker m.2 (s w i x m.1) = decide (m = (i,x)) := by
  obtain ⟨j,y⟩ := m
  by_cases e : i = j
  · subst j
    cases x <;> cases y <;> simp [marker, facts.member, facts.secret]
  · simp [marker, facts.member, e, Ne.symm e]

def Budget (score : Score I) (ms : List (Label I)) (a : Label I) : Int :=
  score a + ↑(ms.count a)

theorem nextBudget (score : Score I) (m : Label I) (ms : List (Label I))
    (a : Label I) (noise : List Bool)
    (ok : (errors noise : Int) ≤ Budget score (m::ms) a) :
    (errors noise.tail : Int) ≤
      Budget (mark score m (xor (decide (m = a)) (noise.headD false))) ms a := by
  cases noise with
  | nil => by_cases e : m = a <;> simp [Budget, mark, e, errors] at * <;> omega
  | cons b bs =>
    cases b <;> by_cases e : m = a <;>
      simp [Budget, mark, e, errors] at * <;> omega

def Correct (s : Sensor W I) (t : Plan I) (h : Bool) (budget : Score I) :=
  ∀ i x noise, (errors noise : Int) ≤ budget (i,x) →
    (∀ a : Nat → I → W, (play t (fun n p => s (a n p) i x p) noise).2 = (i,x)) ∧
    (h = true → ∀ v w, play t (fun _ => s v i x) noise = play t (fun _ => s w i x) noise)

def addStock (c : Stock I) (ms : List (Label I)) : Stock I :=
  fun i => c i + (ms.map Prod.fst).count i

theorem prepend (facts : Local s) (fits : Fits t c) (ok : Goal s t 0 h)
    (ms : List (Label I)) (score : Score I) (safe : Apart score) :
    ∃ u, Fits u (addStock c ms) ∧ Correct s u h (Budget score ms) := by
  classical
  induction ms generalizing score with
  | nil =>
    have eq : addStock c [] = c := by funext i; simp [addStock]
    rw [eq]
    by_cases win : ∃ a, 0 < score a
    · obtain ⟨a,pos⟩ := win
      refine ⟨.done a.1 a.2, trivial, ?_⟩
      intro i x noise hn
      have same : a = (i,x) := by
        apply Classical.byContradiction
        intro ne
        have bound := safe a (i,x) ne
        simp [Budget] at hn
        omega
      subst a
      exact ⟨fun _ => rfl,fun _ _ _ => rfl⟩
    · refine ⟨t,fits,?_⟩
      intro i x noise hn
      have small : ¬ 0 < score (i,x) := fun pos => win ⟨_,pos⟩
      simp [Budget] at hn
      have zero : errors noise ≤ 0 := by omega
      exact ⟨fun z => ok.1 z i x noise zero,fun same => ok.2 same i x noise zero⟩
  | cons m ms ih =>
    let next := fun b => Classical.choose (ih _ (maintain safe m b))
    have spec (b : Bool) :
        Fits (next b) (addStock c ms) ∧ Correct s (next b) h (Budget (mark score m b) ms) :=
      Classical.choose_spec (ih _ (maintain safe m b))
    have eq : spend (addStock c (m::ms)) m.1 = addStock c ms := by
      funext i
      by_cases hm : m.1 = i
      · subst i
        simp [spend, addStock]
      · simp [spend, addStock, hm, Ne.symm hm]
    refine ⟨.ask m.1 (marker m.2) next, ⟨?_,?_⟩,?_⟩
    · simp [addStock]
      omega
    · rw [eq]
      exact fun b => (spec b).1
    · intro i x noise hn
      have more := (spec _).2 i x _ (nextBudget score m ms (i,x) noise hn)
      constructor
      · intro schedule
        simp only [play, signal facts]
        exact more.1 (fun n => schedule (n+1))
      · intro hide v w
        simp only [play, signal facts]
        rw [more.2 hide v w]

def layer : List I → List (Label I)
  | [] => []
  | i :: xs => (i,false) :: (i,true) :: layer xs

def markers (a : List I) : Nat → List (Label I)
  | 0 => []
  | k+1 => layer a ++ markers a k

theorem perLayer (xs : List I) (i : I) (x : Bool) :
    (layer xs).count (i,x) = xs.count i ∧
    ((layer xs).map Prod.fst).count i = 2 * xs.count i := by
  induction xs with
  | nil => simp [layer]
  | cons j xs ih =>
    by_cases e : j = i
    · subst j
      cases x <;> simp [layer, ih.1, ih.2] <;> omega
    · cases x <;> simp [layer, e, ih.1, ih.2]

theorem quotas (unique : a.Nodup) (full : ∀ i, i ∈ a) (k : Nat) (i : I) (x : Bool) :
    (markers a k).count (i,x) = k ∧
    ((markers a k).map Prod.fst).count i = 2*k := by
  have once : a.count i = 1 := by rw [unique.count]; simp [full i]
  obtain ⟨singleHit, twice⟩ := perLayer a i x
  induction k with
  | zero => simp [markers]
  | succ k ih =>
    simp only [markers, List.map_append, List.count_append, singleHit, twice, once, ih.1, ih.2]
    omega

theorem protect (facts : Local s) (unique : a.Nodup) (full : ∀ i, i ∈ a)
    (fits : Fits t c) (ok : Goal s t 0 h) (k : Nat) :
    ∃ u, Fits u (fun i => c i + 2*k) ∧ Goal s u k h := by
  have init : Apart (I := I) (fun _ => 0) := fun _ _ _ => by simp
  obtain ⟨u,bank,right⟩ := prepend facts fits ok (markers a k) _ init
  have cost : addStock c (markers a k) = fun i => c i + 2*k := by
    funext i
    exact congrArg (c i + ·) (quotas unique full k i false).2
  rw [cost] at bank
  have valid (i : I) (x : Bool) (noise : List Bool) (ok : errors noise ≤ k) :
      (errors noise : Int) ≤ Budget (fun _ => 0) (markers a k) (i,x) := by
    simpa [Budget, (quotas unique full k i x).1] using ok
  exact ⟨u,bank,fun z i x noise e => (right i x noise (valid i x noise e)).1 z,
    fun quiet i x noise e => (right i x noise (valid i x noise e)).2 quiet⟩

def price (low : List I) : Stock I := fun i => if i ∈ low then 1 else 2

theorem criterion (base : W) (priv : Private s) (facts : Local s)
    (w : Witness s a q g) (test : Tests s a q g)
    (unique : r.Nodup) (full : ∀ i, i ∈ r) (low : List I) (live : ∃ i, i ∈ low)
    (domain : ∀ i, i ∈ low → i ∈ a) (k : Nat) (quiet : Bool) :
    (∃ plan, Fits plan (fun i => price low i + 2*k) ∧ Goal s plan k quiet) ↔
      Pass g quiet (fun i => i ∈ low) := by
  constructor
  · rintro ⟨plan,fits,ok⟩
    have keep := necessary base priv w fits ok
    intro T sub many
    apply keep T _ many
    intro i hi
    have small := sub i hi
    refine List.mem_filter.mpr ⟨domain i small,?_⟩
    simp [Thin,price,small,Nat.add_comm]
  · intro pass
    let extras := r.filter (fun i => decide (i ∉ low))
    have distinct : extras.Nodup := List.filter_sublist.nodup unique
    have rest (i : I) : i ∈ extras ↔ i ∉ low := by simp [extras, full i]
    have paid (i : I) : 0 < price low i := by unfold price; split <;> decide
    have spare (i : I) (hi : i ∈ extras) : 1 < price low i := by
      simp [price,(rest i).mp hi]
    obtain ⟨t,fits,ok⟩ := sufficient facts test pass domain live extras distinct rest paid spare
    exact protect facts unique full fits ok k

def NoDigon (g : I → I → Prop) (D : I → Prop) :=
  ∀ i, D i → ∀ j, D j → i ≠ j → g i j → ¬ g j i

def Acyclic (g : I → I → Prop) (D : I → Prop) :=
  ∀ T : I → Prop, (∀ i, T i → D i) → (∃ i, T i) →
    ∃ i, T i ∧ ∀ j, T j → ¬ g i j

omit [DecidableEq I] in
theorem reliable : Pass g false D ↔ NoDigon g D := by
  classical
  constructor
  · intro ok i hi j hj ne ij ji
    obtain ⟨x,hx,⟨y,hy,diff,missing⟩,_⟩ :=
      ok (fun k => k = i ∨ k = j)
        (by intro k hk; rcases hk with rfl | rfl <;> assumption)
        ⟨i,Or.inl rfl,j,Or.inr rfl,ne⟩
    rcases hx with e | e <;> rcases hy with w | w <;>
      subst x <;> subst y
    · exact diff rfl
    · exact missing ij
    · exact missing ji
    · exact diff rfl
  · rintro ok T sub ⟨i,hi,j,hj,ne⟩
    by_cases ij : g i j
    · exact ⟨j,hj,⟨i,hi,Ne.symm ne,ok i (sub i hi) j (sub j hj) ne ij⟩,by simp⟩
    · exact ⟨i,hi,⟨j,hj,ne,ij⟩,by simp⟩

omit [DecidableEq I] in
theorem hidden (irreflexive : ∀ i, D i → ¬ g i i) : Pass g true D ↔ Acyclic g D := by
  classical
  constructor
  · rintro ok T sub ⟨i,hi⟩
    by_cases many : Plural T
    · obtain ⟨x,hx,_,sink⟩ := ok T sub many
      exact ⟨x,hx,sink rfl⟩
    · refine ⟨i,hi,?_⟩
      intro j hj
      by_cases eq : i = j
      · subst j
        exact irreflexive i (sub i hi)
      · exact False.elim (many ⟨i,hi,j,hj,eq⟩)
  · rintro ok T sub ⟨i,hi,j,hj,ne⟩
    obtain ⟨x,hx,sink⟩ := ok T sub ⟨i,hi⟩
    refine ⟨x,hx,?_,fun _ => sink⟩
    by_cases eq : x = i
    · subst x
      exact ⟨j,hj,ne,sink j hj⟩
    · exact ⟨i,hi,eq,sink i hi⟩

#print axioms rev
#print axioms reciprocal
#print axioms noSink
#print axioms necessary
#print axioms bill
#print axioms clean
#print axioms exactZero
#print axioms branch
#print axioms single
#print axioms reduceGroup
#print axioms screen
#print axioms sufficient
#print axioms maintain
#print axioms signal
#print axioms nextBudget
#print axioms prepend
#print axioms perLayer
#print axioms quotas
#print axioms protect
#print axioms criterion
#print axioms reliable
#print axioms hidden
end Cycles
