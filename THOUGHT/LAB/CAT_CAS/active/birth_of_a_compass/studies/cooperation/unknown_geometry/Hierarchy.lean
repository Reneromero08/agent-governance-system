/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
One hidden bit per family. Every question at a chosen family can
assign any bit to each sibling subtree along its path.
-/
set_option autoImplicit false
namespace Hierarchy

inductive Tree
  | tip
  | fork (left right : Tree)

inductive Site : Tree → Type
  | only : Site .tip
  | l {a b : Tree} (p : Site a) : Site (.fork a b)
  | r {a b : Tree} (p : Site b) : Site (.fork a b)

inductive Neighbors : {t : Tree} → Site t → Site t → Prop
  | pair : Neighbors (.l .only) (.r .only)
  | l {a b : Tree} {p q : Site a} (edge : Neighbors p q) :
      Neighbors (.l (b:=b) p) (.l q)
  | r {a b : Tree} {p q : Site b} (edge : Neighbors p q) :
      Neighbors (.r (a:=a) p) (.r q)

abbrev X (t : Tree) := Site t × Bool

def left {a b : Tree} (f : X a → Bool) (tag : Bool) : X (.fork a b) → Bool
  | (.l i, v) => f (i,v)
  | (.r _, _) => tag

def right {a b : Tree} (f : X b → Bool) (tag : Bool) : X (.fork a b) → Bool
  | (.r i, v) => f (i,v)
  | (.l _, _) => tag

inductive Legal : {t : Tree} → Site t → (X t → Bool) → Prop
  | localBit (f : X .tip → Bool) : Legal .only f
  | l {a b : Tree} {p : Site a} {f : X a → Bool} (ok : Legal p f) (tag : Bool) :
      Legal (.l (b:=b) p) (left f tag)
  | r {a b : Tree} {p : Site b} {f : X b → Bool} (ok : Legal p f) (tag : Bool) :
      Legal (.r (a:=a) p) (right f tag)

structure Query (t : Tree) where
  pivot : Site t
  read : X t → Bool
  legal : Legal pivot read

variable {t a b : Tree}

theorem privateBit {p : Site t} {f : X t → Bool} (ok : Legal p f) (i : Site t)
    (ne : i ≠ p) : f (i,false) = f (i,true) := by
  induction ok with
  | localBit => cases i; contradiction
  | l _ _ ih =>
    cases i with
    | l i => exact ih i (by intro h; subst i; contradiction)
    | r => rfl
  | r _ _ ih =>
    cases i with
    | l => rfl
    | r i => exact ih i (by intro h; subst i; contradiction)

theorem exterior {p : Site t} {f : X t → Bool} (ok : Legal p f) (i j : Site t)
    (edge : Neighbors i j) (hi : i ≠ p) (hj : j ≠ p) :
    f (i,false) = f (j,false) := by
  induction ok with
  | localBit => cases edge
  | @l a b p _ _ _ ih =>
    cases edge with
    | pair => cases p; contradiction
    | l e => exact ih _ _ e (fun h => hi (congrArg Site.l h)) (fun h => hj (congrArg Site.l h))
    | r => rfl
  | @r a b p _ _ _ ih =>
    cases edge with
    | pair => cases p; contradiction
    | l => rfl
    | r e => exact ih _ _ e (fun h => hi (congrArg Site.r h)) (fun h => hj (congrArg Site.r h))

theorem distinct {i j : Site t} (e : Neighbors i j) : i ≠ j := by
  induction e with
  | pair => intro h; cases h
  | l _ ih => exact fun h => ih (Site.l.inj h)
  | r _ ih => exact fun h => ih (Site.r.inj h)

abbrev Stock (t : Tree) := Site t → Nat
abbrev Lives (t : Tree) := X t → Nat

def update (v : Lives t) (q : Query t) (bit : Bool) : Lives t :=
  fun x => if q.read x = bit then v x else v x - 1

open scoped Classical in
noncomputable def debit (c : Stock t) (p : Site t) : Stock t :=
  fun i => if i = p then c i - 1 else c i

inductive Can : Lives t → Stock t → Prop
  | done {v c} (unique : ∀ x y, 0 < v x → 0 < v y → x = y) : Can v c
  | ask {v c} (q : Query t) (used : 0 < c q.pivot)
      (both : ∀ bit, Can (update v q bit) (debit c q.pivot)) : Can v c

theorem demand {v : Lives t} {c : Stock t} (win : Can v c) (i : Site t)
    (ha : 0 < v (i,false)) (hb : 0 < v (i,true)) :
    v (i,false) + v (i,true) ≤ c i + 1 := by
  induction win with
  | done unique => have h := unique _ _ ha hb; cases h
  | @ask v c q used _ ih =>
    by_cases agree : q.read (i,false) = q.read (i,true)
    · specialize ih (q.read (i,true))
      simp [update,agree,debit] at ih
      split at ih <;> specialize ih ha hb <;> omega
    · have key : i = q.pivot := Classical.byContradiction
        (fun diff => agree (privateBit q.legal i diff))
      subst i
      by_cases large : 1 < v (q.pivot,false)
      · specialize ih (q.read (q.pivot,true))
        simp [update,agree,debit] at ih
        omega
      · by_cases other : 1 < v (q.pivot,true)
        · specialize ih (q.read (q.pivot,false))
          simp [update,Ne.symm agree,debit] at ih
          omega
        · omega

theorem survive {v : Lives t} {c : Stock t} {q : Query t}
    (used : 0 < c q.pivot) (both : ∀ z, Can (update v q z) (debit c q.pivot))
    (i : Site t) (small : c i < v (i,false) + v (i,true))
    (bit : Bool) (agree : i ≠ q.pivot → q.read (i,false) = bit) :
    debit c q.pivot i < update v q bit (i,false) + update v q bit (i,true) := by
  by_cases hit : i = q.pivot
  · subst i
    by_cases equal : q.read (q.pivot,false) = q.read (q.pivot,true)
    · have absent : v (q.pivot,false) = 0 ∨ v (q.pivot,true) = 0 := by
        have need := demand (both (q.read (q.pivot,true))) q.pivot
        simp [update,equal,debit] at need
        omega
      simp [debit,update,equal]
      split <;> omega
    · simp [debit,update]
      cases bit <;> cases ha : q.read (q.pivot,false) <;> cases hb : q.read (q.pivot,true) <;>
        simp [ha,hb] at equal ⊢ <;> omega
  · have h := agree hit
    have k := (privateBit q.legal i hit).symm.trans h
    simpa [debit,hit,update,h,k] using small

theorem nearby {v : Lives t} {c : Stock t} (win : Can v c) (i j : Site t)
    (edge : Neighbors i j) (small : c i < v (i,false) + v (i,true))
    (low : c j < v (j,false) + v (j,true)) : False := by
  classical
  induction win with
  | @done v c unique =>
    have hi : ∃ z, 0 < v (i,z) := by
      by_cases h : 0 < v (i,false)
      · exact ⟨false,h⟩
      exact ⟨true,by omega⟩
    have hj : ∃ z, 0 < v (j,z) := by
      by_cases h : 0 < v (j,false)
      · exact ⟨false,h⟩
      exact ⟨true,by omega⟩
    obtain ⟨x,hx⟩ := hi
    obtain ⟨y,hy⟩ := hj
    exact distinct edge (congrArg Prod.fst (unique _ _ hx hy))
  | @ask v c q used both ih =>
    let bit := if i = q.pivot then q.read (j,false) else q.read (i,false)
    apply ih bit
    · exact survive used both i small bit (fun ne => by simp [bit,ne])
    · apply survive used both j low bit
      intro ne
      unfold bit
      split
      · rfl
      · rename_i diff
        exact (exterior q.legal i j edge diff ne).symm

def size : Tree → Nat
  | .tip => 1
  | .fork l r => size l + size r

def pair : Tree → Tree → Nat
  | .tip, .tip => 1
  | _, _ => 0

def twins : Tree → Nat
  | .tip => 0
  | .fork l r => twins l + twins r + pair l r

def price (t : Tree) (f : Nat) := size t * (2*f+1) + twins t

def bill : (t : Tree) → Stock t → Nat
  | .tip, c => c .only
  | .fork l r, c => bill l (fun i => c (.l i)) + bill r (fun j => c (.r j))

theorem countLower (t : Tree) (c : Stock t) (k : Nat) (each : ∀ p, k ≤ c p)
    (extra : ∀ i j, Neighbors i j → k < c i ∨ k < c j) :
    size t*k + twins t ≤ bill t c := by
  induction t with
  | tip => simpa [size,twins,bill] using each .only
  | fork l r il ir =>
    have a1 := il (fun i => c (.l i)) (fun i => each _) (fun i j e => extra _ _ (.l e))
    have a2 := ir (fun i => c (.r i)) (fun i => each _) (fun i j e => extra _ _ (.r e))
    rw [bill,size,twins,Nat.add_mul]
    by_cases same : l = .tip ∧ r = .tip
    · obtain ⟨rfl,rfl⟩ := same
      have step := extra _ _ .pair
      simp [size,twins,pair,bill] at a1 a2 ⊢
      omega
    · have no : pair l r = 0 := by cases l <;> cases r <;> simp_all [pair]
      omega

theorem lower (f : Nat) (c : Stock t) (win : Can (fun _ => f+1) c) :
    price t f ≤ bill t c := by
  apply countLower
  · intro p
    have bound := demand win p (by simp) (by simp)
    omega
  · intro i j e
    have clash := nearby win i j e
    apply Classical.byContradiction
    intro h
    exact clash (by omega) (by omega)

-- Build a list of legal reports that separates all settings without faults.
-- Each nontrivial subtree has two spare response words for later use.
structure Tests (t : Tree) where
  I : Type
  entries : List I
  cover : ∀ i, i ∈ entries
  ask : I → Query t

def word (s : Tests t) (x : X t) : s.I → Bool := fun i => (s.ask i).read x
def Separates (s : Tests t) := ∀ x y, word s x = word s y → x = y
def Spare (s : Tests t) (w : s.I → Bool) := ∀ x, word s x ≠ w
def Rich (s : Tests t) := ∃ u v, u ≠ v ∧ Spare s u ∧ Spare s v

def glue (l : Tests a) (r : Tests b) (u : l.I → Bool) (v : r.I → Bool) :
    Tests (.fork a b) where
  I := l.I ⊕ r.I
  entries := l.entries.map Sum.inl ++ r.entries.map Sum.inr
  cover := by
    intro i
    cases i with
    | inl i => exact List.mem_append_left _ (List.mem_map.mpr ⟨i,l.cover i,rfl⟩)
    | inr i => exact List.mem_append_right _ (List.mem_map.mpr ⟨i,r.cover i,rfl⟩)
  ask := fun
    | .inl i => ⟨.l (l.ask i).pivot, left (l.ask i).read (u i), .l (l.ask i).legal (u i)⟩
    | .inr i => ⟨.r (r.ask i).pivot, right (r.ask i).read (v i), .r (r.ask i).legal (v i)⟩

def line : Tests .tip where
  I := Unit
  entries := [()]
  cover := by simp
  ask := fun _ => ⟨.only, Prod.snd, .localBit _⟩

def doubleLine : Tests .tip where
  I := Bool
  entries := [false,true]
  cover := by intro i; cases i <;> simp
  ask := fun i => ⟨.only, fun x => x.2 != i, .localBit _⟩

def first : (t : Tree) → Site t
  | .tip => .only
  | .fork l _ => .l (first l)

theorem twoWords (s : Tests t) (ok : Separates s) : ∃ u v : s.I → Bool, u ≠ v := by
  refine ⟨word s (first t,false),word s (first t,true),fun eq => ?_⟩
  have diff := ok _ _ eq
  cases diff

def together {I J : Type} (u : I → Bool) (v : J → Bool) : I ⊕ J → Bool :=
  Sum.elim u v

theorem projL {I J : Type} {u w : I → Bool} {v z : J → Bool}
    (e : together u v = together w z) : u = w := funext fun i => congrFun e (.inl i)

theorem projR {I J : Type} {u w : I → Bool} {v z : J → Bool}
    (e : together u v = together w z) : v = z := funext fun j => congrFun e (.inr j)

theorem rowL (l : Tests a) (r : Tests b) (u : l.I → Bool) (v : r.I → Bool)
    (p : Site a) (x : Bool) :
    word (glue l r u v) (.l p,x) = together (word l (p,x)) v := by
  funext i
  change l.I ⊕ r.I at i
  cases i <;> rfl

theorem rowR (l : Tests a) (r : Tests b) (u : l.I → Bool) (v : r.I → Bool)
    (p : Site b) (x : Bool) :
    word (glue l r u v) (.r p,x) = together u (word r (p,x)) := by
  funext i
  change l.I ⊕ r.I at i
  cases i <;> rfl

theorem glueGood (l : Tests a) (r : Tests b) (hl : Separates l) (hr : Separates r)
    (u : l.I → Bool) (v : r.I → Bool) (h : Spare l u ∨ Spare r v) :
    Separates (glue l r u v) := by
  intro x y e
  obtain ⟨p,z⟩ := x
  obtain ⟨q,w⟩ := y
  cases p <;> cases q <;> simp only [rowL,rowR] at e
  · have same := hl _ _ (projL e)
    cases same
    rfl
  · rcases h with h | h
    · exact False.elim (h _ (projL e))
    · exact False.elim (h _ (projR e).symm)
  · rcases h with h | h
    · exact False.elim (h _ (projL e).symm)
    · exact False.elim (h _ (projR e))
  · have same := hr _ _ (projR e)
    cases same
    rfl

theorem grow (l : Tests a) (r : Tests b) (hl : Separates l) (hr : Separates r)
    (h : Rich l ∨ Rich r) :
    ∃ s : Tests (.fork a b), s.entries.length = l.entries.length + r.entries.length ∧
      Separates s ∧ Rich s := by
  rcases h with ⟨u,w,diff,hu,hw⟩ | ⟨v,z,diff,hv,hz⟩
  · obtain ⟨v,z,ne⟩ := twoWords r hr
    refine ⟨glue l r u v, by simp [glue],glueGood l r hl hr u v (.inl hu),?_⟩
    have free (y : r.I → Bool) : Spare (glue l r u v) (together w y) := by
      rintro ⟨p,k⟩ eq
      cases p <;> simp only [rowL,rowR] at eq
      · exact hw _ (projL eq)
      · exact diff (projL eq)
    exact ⟨_,_,fun e => ne (projR e),free v,free z⟩
  · obtain ⟨u,w,ne⟩ := twoWords l hl
    refine ⟨glue l r u v, by simp [glue],glueGood l r hl hr u v (.inr hv),?_⟩
    have free (y : l.I → Bool) : Spare (glue l r u v) (together y z) := by
      rintro ⟨p,k⟩ eq
      cases p <;> simp only [rowL,rowR] at eq
      · exact diff (projR eq)
      · exact hz _ (projR eq)
    exact ⟨_,_,fun e => ne (projL e),free u,free w⟩

theorem lineWorks : Separates line := by
  rintro ⟨p,x⟩ ⟨q,y⟩ e
  cases p; cases q
  have h : x = y := congrFun e ()
  rw [h]

theorem doubleWorks : Separates doubleLine ∧ Rich doubleLine := by
  constructor
  · rintro ⟨p,x⟩ ⟨q,y⟩ e
    cases p; cases q
    have h := congrFun e false
    change (x != false) = (y != false) at h
    simp at h
    rw [h]
  · have spare (b : Bool) : Spare doubleLine (fun _ => b) := by
      rintro ⟨p,x⟩ e
      have h := congrFun e false
      have k := congrFun e true
      change (x != false) = b at h
      change (x != true) = b at k
      cases x <;> cases b <;> simp_all
    exact ⟨_,_,fun e => Bool.false_ne_true (congrFun e true),spare false,spare true⟩

theorem base (t : Tree) :
    ∃ s : Tests t, s.entries.length = size t + twins t ∧
      Separates s ∧ (t ≠ .tip → Rich s) := by
  induction t with
  | tip => exact ⟨line,rfl,lineWorks,fun h => False.elim (h rfl)⟩
  | fork a b ia ib =>
    by_cases both : a = .tip ∧ b = .tip
    · obtain ⟨rfl,rfl⟩ := both
      obtain ⟨s,len,ok,rich⟩ := grow doubleLine line doubleWorks.1 lineWorks (.inl doubleWorks.2)
      exact ⟨s,len,ok,fun _ => rich⟩
    obtain ⟨l,x,hl,rl⟩ := ia
    obtain ⟨r,y,hr,rr⟩ := ib
    have h : Rich l ∨ Rich r := by
      by_cases tip : a = .tip
      · exact .inr (rr (fun hb => both ⟨tip,hb⟩))
      exact .inl (rl tip)
    obtain ⟨s,len,ok,rich⟩ := grow l r hl hr h
    refine ⟨s,?_,ok,fun _ => rich⟩
    have no : pair a b = 0 := by cases a <;> cases b <;> simp_all [pair]
    rw [size,twins,no]
    omega

theorem isolated (p : Site t) (k : Bool) :
    ∃ q : Query t, ∀ x, q.read x = true ↔ x = (p,k) := by
  induction p with
  | only =>
    refine ⟨⟨.only, fun x => x.2 == k, .localBit _⟩,?_⟩
    rintro ⟨i,v⟩
    cases i
    simp
  | l _ ih =>
    obtain ⟨q,spec⟩ := ih
    refine ⟨⟨.l q.pivot,left q.read false,.l q.legal false⟩,?_⟩
    rintro ⟨i,v⟩
    cases i <;> simp [left,spec]
  | r _ ih =>
    obtain ⟨q,spec⟩ := ih
    refine ⟨⟨.r q.pivot,right q.read false,.r q.legal false⟩,?_⟩
    rintro ⟨i,v⟩
    cases i <;> simp [right,spec]

theorem enumerate (t : Tree) :
    ∃ xs : List (X t), xs.length = size t * 2 ∧ ∀ x, x ∈ xs := by
  induction t with
  | tip =>
    refine ⟨[(.only,false),(.only,true)],rfl,?_⟩
    rintro ⟨i,v⟩
    cases i; cases v <;> simp
  | fork a b il ir =>
    obtain ⟨l,hl,ml⟩ := il
    obtain ⟨r,hr,mr⟩ := ir
    refine ⟨l.map (fun x => (.l x.1,x.2)) ++ r.map (fun x => (.r x.1,x.2)),?_,?_⟩
    · simp [hl,hr,size,Nat.add_mul]
    rintro ⟨i,v⟩
    cases i with
    | l j => exact List.mem_append_left _ (List.mem_map.mpr ⟨(j,v),ml _,rfl⟩)
    | r j => exact List.mem_append_right _ (List.mem_map.mpr ⟨(j,v),mr _,rfl⟩)

def distance (qs : List (Query t)) (x y : X t) :=
  (qs.filter (fun q => q.read x != q.read y)).length

theorem markers (t : Tree) : ∃ qs : List (Query t),
    qs.length = size t * 2 ∧ ∀ x y, x ≠ y → 2 ≤ distance qs x y := by
  obtain ⟨xs,len,all⟩ := enumerate t
  have point (x : X t) : ∃ q : Query t, ∀ z, q.read z = true ↔ z = x := by
    exact isolated x.1 x.2
  obtain ⟨q,spec⟩ := Classical.axiomOfChoice point
  refine ⟨xs.map q,by simpa using len,?_⟩
  intro x y ne
  have xx := (spec x x).mpr rfl
  have yy := (spec y y).mpr rfl
  have xy : (q x).read y = false := by
    cases h : (q x).read y
    · rfl
    exact False.elim (ne ((spec x y).mp h).symm)
  have yx : (q y).read x = false := by
    cases h : (q y).read x
    · rfl
    exact False.elim (ne ((spec y x).mp h))
  have two (vs : List (Query t)) (a : q x ∈ vs) (b : q y ∈ vs) : 2 ≤ vs.length := by
    cases vs with
    | nil => simp at a
    | cons e es =>
      cases es with
      | nil =>
        simp at a b
        rw [a,← b,yx] at xx
        contradiction
      | cons => simp
  apply two
  · exact List.mem_filter.mpr ⟨List.mem_map.mpr ⟨x,all x,rfl⟩,by simp [xx,xy]⟩
  · exact List.mem_filter.mpr ⟨List.mem_map.mpr ⟨y,all y,rfl⟩,by simp [yy,yx]⟩

theorem margin (t : Tree) (f : Nat) : ∃ qs : List (Query t),
    qs.length = price t f ∧ ∀ x y, x ≠ y → 2*f+1 ≤ distance qs x y := by
  induction f with
  | zero =>
    obtain ⟨s,len,sep,_⟩ := base t
    refine ⟨s.entries.map s.ask,by simp [price,len],?_⟩
    intro x y ne
    have diff : ∃ i, (s.ask i).read x ≠ (s.ask i).read y := by
      apply Classical.byContradiction
      intro no
      exact ne (sep x y (funext (fun i => Classical.byContradiction (fun h => no ⟨i,h⟩))))
    obtain ⟨i,h⟩ := diff
    have found : s.ask i ∈ (s.entries.map s.ask).filter (fun q => q.read x != q.read y) :=
      List.mem_filter.mpr ⟨List.mem_map.mpr ⟨i,s.cover i,rfl⟩,by simp [h]⟩
    exact List.length_pos_of_mem found
  | succ f ih =>
    obtain ⟨main,len,dist⟩ := ih
    obtain ⟨layer,more,add⟩ := markers t
    refine ⟨main++layer,?_,?_⟩
    · rw [List.length_append,len,more,price,price,show 2*(f+1)+1 = (2*f+1)+2 by omega,
          Nat.mul_add (size t) (2*f+1) 2]
      omega
    intro x y ne
    have h := dist x y ne
    have k := add x y ne
    have eq : distance (main++layer) x y = distance main x y + distance layer x y := by
      simp [distance]
    omega

open scoped Classical in
noncomputable def install (c : Stock t) (p : Site t) : Stock t :=
  fun i => if i = p then c i + 1 else c i

theorem installCost (c : Stock t) (p : Site t) :
    bill t (install c p) = bill t c + 1 := by
  induction p with
  | only => simp [bill,install]
  | @l a b i ih =>
    have h := ih (fun j => c (.l j))
    unfold install at h
    simp [bill,install,Nat.add_right_comm]
    rw [← h]
    congr 1
    funext j
    split <;> split <;> simp_all
  | @r a b i ih =>
    have h := ih (fun j => c (.r j))
    unfold install at h
    simp [bill,install,Nat.add_assoc]
    rw [← h]
    congr 1
    funext j
    split <;> split <;> simp_all

theorem zeroCost (t : Tree) : bill t (fun _ => 0) = 0 := by
  induction t with
  | tip => rfl
  | fork a b l r => simp [bill,l,r]

theorem implement (qs : List (Query t)) (v : Lives t)
    (room : ∀ x y, x ≠ y → 0 < v x → 0 < v y → v x + v y ≤ distance qs x y + 1) :
    ∃ c, bill t c = qs.length ∧ Can v c := by
  -- Build the entire inventory once, so the two branches share it.
  let stock : List (Query t) → Stock t :=
    fun xs => xs.foldr (fun q c => install c q.pivot) (fun _ => 0)
  have cost (xs : List (Query t)) : bill t (stock xs) = xs.length := by
    induction xs with
    | nil => exact zeroCost _
    | cons q tail ih => exact (installCost (stock tail) q.pivot).trans (congrArg Nat.succ ih)
  refine ⟨stock qs,cost qs,?_⟩
  induction qs generalizing v with
  | nil =>
    apply Can.done
    intro x y a b
    apply Classical.byContradiction
    intro ne
    have k := room x y ne a b
    simp [distance] at k
    omega
  | cons q tail ih =>
    change Can v (install (stock tail) q.pivot)
    apply Can.ask q (by simp [install])
    intro bit
    have restore : debit (install (stock tail) q.pivot) q.pivot = stock tail := by
      funext i
      unfold debit install
      split <;> simp
    rw [restore]
    apply ih
    intro x y ne hx hy
    have bound := room x y ne (by unfold update at hx; split at hx <;> omega)
                              (by unfold update at hy; split at hy <;> omega)
    have cut : distance (q::tail) x y =
        (if q.read x = q.read y then 0 else 1) + distance tail x y := by
      by_cases eq : q.read x = q.read y
      · simp [distance,eq]
      · simp [distance,eq,Nat.add_comm]
    rw [cut] at bound
    unfold update at hx hy ⊢
    cases bit <;> cases ha : q.read x <;> cases hb : q.read y <;>
      simp [ha,hb] at hx hy bound ⊢ <;> omega

theorem minimumStock (t : Tree) (f : Nat) :
    (∃ c : Stock t, Can (fun _ => f+1) c ∧ bill t c = size t * (2*f+1) + twins t) ∧
    (∀ c : Stock t, Can (fun _ => f+1) c → size t * (2*f+1) + twins t ≤ bill t c) := by
  obtain ⟨qs,cost,dist⟩ := margin t f
  obtain ⟨c,pay,win⟩ := implement qs (fun _ => f+1) (by
    intro x y diff _ _
    have h := dist x y diff
    omega)
  exact ⟨⟨c,win,pay.trans cost⟩,lower f⟩

#print axioms privateBit
#print axioms exterior
#print axioms distinct
#print axioms demand
#print axioms survive
#print axioms nearby
#print axioms countLower
#print axioms lower
#print axioms twoWords
#print axioms projL
#print axioms projR
#print axioms rowL
#print axioms rowR
#print axioms glueGood
#print axioms grow
#print axioms lineWorks
#print axioms doubleWorks
#print axioms base
#print axioms isolated
#print axioms enumerate
#print axioms markers
#print axioms margin
#print axioms installCost
#print axioms zeroCost
#print axioms implement
#print axioms minimumStock

end Hierarchy
