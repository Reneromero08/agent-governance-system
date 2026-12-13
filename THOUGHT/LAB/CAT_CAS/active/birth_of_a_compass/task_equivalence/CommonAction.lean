/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
The price of a common action on the registered bank.
-/
import Copies
set_option autoImplicit false

namespace CommonAction
open Resolution FaultDepth

abbrev GoalSet := Nat → Nat → Prop

-- The leaf must contain a command accepted at every live address.
inductive Solves (M : GoalSet) : Profile → Profile → Prop
  | done {v c : Profile} (a : Nat) (ok : ∀ x, 0 < v x → M x a) : Solves M v c
  | ask {v c : Profile} (p code : Nat) (range : p < 31) (available : 0 < c p)
    (both : ∀ b, Solves M (update v p code b) (debit c p)) : Solves M v c

theorem restrict {M : GoalSet} {v c : Profile} (win : Solves M v c)
    (u : Profile) (le : ∀ x, u x ≤ v x)
    (disjoint : ∀ x y a, 0 < u x → 0 < u y → M x a → M y a → x = y) : Can u c := by
  induction win generalizing u with
  | done a ok =>
    apply Can.done
    intro x y hx hy
    exact disjoint x y a hx hy (ok x (Nat.lt_of_lt_of_le hx (le x)))
      (ok y (Nat.lt_of_lt_of_le hy (le y)))
  | ask p code hp used _ ih =>
    apply Can.ask p code hp used
    intro b
    apply ih b
    · intro x
      have := le x
      unfold update
      split <;> omega
    · intro x y a hx hy
      apply disjoint x y a
      · unfold update at hx
        split at hx <;> omega
      · unfold update at hy
        split at hy <;> omega

def hard (M : GoalSet) (i : Nat) : Prop :=
  ∀ x y a, x < 64 → y < 64 → x%16 = i → y%16 = i → M x a → M y a → x = y

theorem extraNeeded {M : GoalSet} {c : Profile} {f : Nat} (win : Solves M (initial f) c)
    (i : Nat) (hi : i < 15) (h : hard M i) :
    2*f+1 < c i ∨ 2*f+1 < c (i+16) := by
  let u : Profile := fun x => if x < 64 ∧ x%16 = i then initial f x else 0
  have exactOn := restrict win u (by intro x; unfold u; split <;> omega) (by
    intro x y a hx hy
    unfold u at hx hy
    apply h x y a <;> split at hx <;> split at hy <;> omega)
  have both := neighbors exactOn i hi
  have live (x : Nat) (hx : x < 64) (g : x%16 = i) : u x = f+1 := by
    simp only [u,initial]
    split <;> try omega
    split <;> omega
  rw [live i (by omega) (by omega), live (i+32) (by omega) (by omega),
      live (i+16) (by omega) (by omega), live (i+16+32) (by omega) (by omega)] at both
  by_cases a : 2*f+1 < c i
  · exact Or.inl a
  right
  apply Classical.byContradiction
  intro b
  exact both (by omega) (by omega)

noncomputable def need (M : GoalSet) (i : Nat) : Nat := by
  classical
  exact if hard M i then 1 else 0

noncomputable def price (M : GoalSet) (f : Nat) :=
  31*(2*f+1) + ((List.range 15).map (need M)).sum

theorem lower {M : GoalSet} {c : Profile} {f : Nat} (win : Solves M (initial f) c)
    (stock : ∀ p, p < 31 → 2*f+1 ≤ c p) : price M f ≤ bill c := by
  have cost (i : Nat) (hi : i < 15) : 2*(2*f+1) + need M i ≤ c i + c (i+16) := by
    have x := stock i (by omega)
    have y := stock (i+16) (by omega)
    unfold need
    split
    · rename_i h
      have := extraNeeded win i hi h
      omega
    · omega
  have total (xs : List Nat) (range : ∀ i ∈ xs, i < 15) :
      xs.length*(2*(2*f+1)) + (xs.map (need M)).sum ≤
        (xs.map (fun i => c i + c (i+16))).sum := by
    induction xs with
    | nil => simp
    | cons i xs ih =>
      have prev := ih (fun j m => range j (by simp [m]))
      have now := cost i (range i (by simp))
      rw [List.length_cons,Nat.succ_mul,List.map_cons,List.map_cons,
          List.sum_cons,List.sum_cons]
      omega
  have sum := total (List.range 15) (fun _ m => List.mem_range.mp m)
  rw [List.length_range] at sum
  have odd := stock 15 (by decide)
  unfold price bill
  omega

-- Six possible pairs to identify. Mode 6 preserves all four addresses.
def left (k : Nat) : Nat := if k = 1 then 1 else if 4 ≤ k then 2 else 0
def right (k : Nat) : Nat := if k = 0 then 2 else if k = 2 ∨ k = 4 then 1 else 3

def atSlot (i r : Nat) := i+16*r

def shared (M : GoalSet) (i k a : Nat) :=
  M (atSlot i (left k)) a ∧ M (atSlot i (right k)) a

theorem sixPairs : ∀ r s : Fin 4, r ≠ s → ∃ k : Fin 6,
    (left k.val = r.val ∧ right k.val = s.val) ∨
    (left k.val = s.val ∧ right k.val = r.val) := by decide +kernel

theorem choosePair (M : GoalSet) (i : Nat) (hi : i < 15) :
    (∃ k a, k < 6 ∧ shared M i k a) ∨ hard M i := by
  by_cases existsPair : ∃ k a, k < 6 ∧ shared M i k a
  · exact Or.inl existsPair
  right
  intro x y a hx hy ax ay mx my
  apply Classical.byContradiction
  intro ne
  let r : Fin 4 := ⟨x/16,by omega⟩
  let s : Fin 4 := ⟨y/16,by omega⟩
  have ex : atSlot i r.val = x := by simp only [atSlot,r]; omega
  have ey : atSlot i s.val = y := by simp only [atSlot,s]; omega
  have diff : r ≠ s := by
    intro eq
    rw [eq] at ex
    exact ne (ex.symm.trans ey)
  obtain ⟨k,kk⟩ := sixPairs r s diff
  apply existsPair
  refine ⟨k.val,a,k.isLt,?_⟩
  unfold shared
  rcases kk with ⟨l,t⟩|⟨l,t⟩
  · rw [l,t,ex,ey]
    exact ⟨mx,my⟩
  · rw [l,t,ex,ey]
    exact ⟨my,mx⟩

structure Design (M : GoalSet) where
  mode : Nat → Nat
  action : Nat → Nat
  small (i : Nat) : mode i ≤ 6
  cost (i : Nat) (hi : i < 15) : (if mode i = 6 then 1 else 0) = need M i
  valid (x : Nat) (hx : x ∈ settings) : M x (action x)
  compatible (i : Nat) (hi : i < 15) (hk : mode i < 6) :
    action (atSlot i (left (mode i))) = action (atSlot i (right (mode i)))

theorem design (M : GoalSet) (possible : ∀ x ∈ settings, ∃ a, M x a) : Nonempty (Design M) := by
  classical
  have targets (x : Nat) : ∃ a, x ∈ settings → M x a := by
    by_cases hx : x ∈ settings
    · obtain ⟨a,h⟩ := possible x hx
      exact ⟨a,fun _ => h⟩
    exact ⟨0,fun h => False.elim (hx h)⟩
  obtain ⟨success,all⟩ := Classical.axiomOfChoice targets
  have select (i : Nat) : ∃ q : Nat × Nat, q.1 ≤ 6 ∧
      (q.1 < 6 → shared M i q.1 q.2) ∧
      (i < 15 → (if q.1 = 6 then 1 else 0) = need M i) := by
    by_cases hi : i < 15
    · by_cases h : hard M i
      · exact ⟨(6,0),by decide,by simp,by simp [need,h]⟩
      obtain ⟨k,a,le,ok⟩ := (choosePair M i hi).resolve_right h
      exact ⟨(k,a),Nat.le_of_lt le,fun _ => ok,by simp [need,h,Nat.ne_of_lt le]⟩
    exact ⟨(6,0),by decide,by simp,fun bad => False.elim (hi bad)⟩
  obtain ⟨choice,ok⟩ := Classical.axiomOfChoice select
  let m := fun i => (choice i).1
  let act := fun x =>
    let i := x%16
    if m i < 6 ∧ (x = atSlot i (left (m i)) ∨ x = atSlot i (right (m i))) then
      (choice i).2 else success x
  refine ⟨m,act,fun i => (ok i).1,fun i => (ok i).2.2,?_,?_⟩
  · intro x hx
    simp only [act]
    split
    · rename_i h
      have rule := (ok (x%16)).2.1 h.1
      rcases h.2 with e|e
      · exact (congrArg (fun z => M z (choice (x%16)).2) e.symm).mp rule.1
      · exact (congrArg (fun z => M z (choice (x%16)).2) e.symm).mp rule.2
    · exact all x hx
  · intro i hi hk
    have slot (j : Nat) : (atSlot i j)%16 = i := by unfold atSlot; omega
    simp only [act,slot]
    simp [hk]

def firstMask (k : Nat) := if k = 0 then 16 else if k = 2 ∨ k = 3 then 80 else 48
def secondMask (k : Nat) := if k = 1 then 16 else if k = 2 ∨ k = 4 then 80 else 48

def signal (i k x : Nat) : Bool × Bool × Bool :=
  (report x i (firstMask k), report x (i+16) (secondMask k),
   k == 6 && report x i 96)

def relation (k r s : Nat) : Prop :=
  r = s ∨ k < 6 ∧ ((left k = r ∧ right k = s) ∨ (left k = s ∧ right k = r))

instance (k r s : Nat) : Decidable (relation k r s) := by unfold relation; infer_instance

set_option maxHeartbeats 4000000 in
theorem onGroup : ∀ (i : Fin 15) (k : Fin 7) (r s : Fin 4),
    signal i k (atSlot i r) ≠ (false,false,false) ∧
    (signal i k (atSlot i r) = signal i k (atSlot i s) → relation k r s) := by
  decide +kernel

theorem elsewhere (i k x : Nat) (hi : i < 15) (other : x%16 ≠ i) :
    signal i k x = (false,false,false) := by
  have raw (p c : Nat) (hp : p < 31) (hp' : p%16 = i)
      (hc : c = 16 ∨ c = 48 ∨ c = 80 ∨ c = 96) : report x p c = false := by
    have miss : (x+64-p)%16 ≠ 0 := by omega
    unfold report divisor
    rw [ite_eq_left miss]
    split <;> (try split) <;> (try split) <;>
      rcases hc with rfl|rfl|rfl|rfl <;> decide
  have a : report x i (firstMask k) = false :=
    raw _ _ (by omega) (by omega) (by unfold firstMask; split <;> (try split) <;> omega)
  have b : report x (i+16) (secondMask k) = false :=
    raw _ _ (by omega) (by omega) (by unfold secondMask; split <;> (try split) <;> omega)
  have c : report x i 96 = false := raw _ _ (by omega) (by omega) (by omega)
  simp [signal,a,b,c]

def mask (m : Nat → Nat) (p : Nat) : Nat :=
  if p = 15 then 32 else if p < 15 then firstMask (m p) else secondMask (m (p-16))

def regular (m : Nat → Nat) : List Q :=
  (List.range 31).map (fun p => (p,mask m p))

def additions (m : Nat → Nat) : List Q :=
  ((List.range 15).filter (fun p => m p == 6)).map (fun p => (p,96))

def core (m : Nat → Nat) := regular m ++ additions m

theorem present (m : Nat → Nat) (p : Nat) (hp : p < 31) :
    (p,mask m p) ∈ core m := by
  apply List.mem_append_left
  exact List.mem_map.mpr ⟨p,List.mem_range.mpr hp,rfl⟩

theorem agreement (m : Nat → Nat) (x y : Nat)
    (eq : ∀ q ∈ core m, observed x q = observed y q) (i : Nat) (hi : i < 15) :
    signal i (m i) x = signal i (m i) y := by
  have a := eq _ (present m i (by omega))
  have b := eq _ (present m (i+16) (by omega))
  simp [observed,mask,hi,show i ≠ 15 by omega] at a
  simp [observed,mask,show i+16 ≠ 15 by omega,show ¬i+16 < 15 by omega] at b
  by_cases h : m i = 6
  · have extraBit : (i,96) ∈ core m := by
      apply List.mem_append_right
      exact List.mem_map.mpr ⟨i,List.mem_filter.mpr ⟨List.mem_range.mpr hi, by simp [h]⟩,rfl⟩
    have e := eq _ extraBit
    simp only [observed] at e
    unfold signal
    rw [a,b,e]
  · simp only [signal,a,b,show (m i == 6) = false by simp [h],Bool.false_and]

theorem inside {M : GoalSet} (d : Design M) (x y : Nat) (hx : x < 64) (hy : y < 64)
    (hi : x%16 < 15)
    (eq : ∀ q ∈ core d.mode, observed x q = observed y q) : d.action x = d.action y := by
  let i := x%16
  let r : Fin 4 := ⟨x/16, by omega⟩
  let s : Fin 4 := ⟨y/16, by omega⟩
  have ex : atSlot i r.val = x := by simp only [atSlot,r,i]; omega
  have small : d.mode i < 7 := Nat.lt_succ_of_le (d.small i)
  obtain ⟨nonzero, decode⟩ := onGroup (⟨i,hi⟩ : Fin 15) ⟨d.mode i,small⟩ r s
  have agree := agreement _ x y eq i hi
  have sameBlock : y%16 = i := by
    apply Classical.byContradiction
    intro diff
    apply nonzero
    change signal i (d.mode i) (atSlot i r.val) = _
    rw [ex,agree,elsewhere i _ y hi diff]
  have ey : atSlot i s.val = y := by simp only [atSlot,s]; omega
  have rel : relation (d.mode i) r.val s.val := by
    apply decode
    change signal i (d.mode i) (atSlot i r.val) = signal i (d.mode i) (atSlot i s.val)
    rw [ex,ey,agree]
  rcases rel with e | ⟨hk,⟨a,b⟩|⟨a,b⟩⟩
  · rw [e] at ex
    exact congrArg d.action (ex.symm.trans ey)
  · have glue := d.compatible i hi hk
    rw [a,b,ex,ey] at glue
    exact glue
  · have glue := d.compatible i hi hk
    rw [a,b,ey,ex] at glue
    exact glue.symm

theorem sharedAnswer {M : GoalSet} (d : Design M) (x y : Nat)
    (hx : x ∈ settings) (hy : y ∈ settings)
    (eq : ∀ q ∈ core d.mode, observed x q = observed y q) :
    d.action x = d.action y := by
  simp [settings] at hx hy
  by_cases i : x%16 < 15
  · exact inside d x y hx.1 hy.1 i eq
  by_cases j : y%16 < 15
  · exact (inside d y x hy.1 hx.1 j (fun q h => (eq q h).symm)).symm
  have bit : report x 15 32 = report y 15 32 := eq _ (present _ 15 (by decide))
  have a : x = 15 ∨ x = 47 := by omega
  have b : y = 15 ∨ y = 47 := by omega
  rcases a with rfl|rfl <;> rcases b with rfl|rfl
  · rfl
  · exact False.elim ((by decide : report 15 15 32 ≠ report 47 15 32) bit)
  · exact False.elim ((by decide : report 47 15 32 ≠ report 15 15 32) bit)
  · rfl

def plan (m : Nat → Nat) : Nat → List Q
  | 0 => core m
  | f+1 => extra ++ plan m f

theorem validFamily (m : Nat → Nat) (f : Nat) : ∀ q ∈ plan m f, q.1 < 31 := by
  induction f with
  | zero =>
    intro q h
    simp [plan,core,regular,additions] at h
    rcases h with ⟨p,hp,rfl⟩ | ⟨p,⟨hp,_⟩,rfl⟩
    · exact hp
    · exact Nat.lt_trans hp (by decide)
  | succ f ih =>
    intro q h
    rw [plan,List.mem_append] at h
    rcases h with a|a
    · have ok : ∀ q ∈ extra, q.1 < 31 := by decide +kernel
      exact ok q a
    exact ih q a

theorem stock (m : Nat → Nat) (f p : Nat) (hp : p < 31) :
    2*f+1 ≤ countFor (plan m f) p := by
  induction f with
  | zero =>
    apply List.count_pos_iff.mpr
    exact List.mem_map.mpr ⟨_,present m p hp,rfl⟩
  | succ f ih =>
    have all : (List.range 31).all (fun i => countFor extra i == 2) = true := by decide +kernel
    have k := List.all_eq_true.mp all p (List.mem_range.mpr hp)
    have eq : countFor extra p = 2 := beq_iff_eq.mp k
    have sum : countFor (plan m (f+1)) p = countFor extra p + countFor (plan m f) p := by
      simp [countFor,plan]
    omega

theorem billLength (qs : List Q) (ok : ∀ q ∈ qs, q.1 < 31) : bill (countFor qs) = qs.length := by
  induction qs with
  | nil => decide +kernel
  | cons q qs ih =>
    have all : (List.range 31).all (fun p => bill (countFor [(p,0)]) == 1) = true := by
      decide +kernel
    have eq : bill (countFor [q]) = 1 :=
      beq_iff_eq.mp (List.all_eq_true.mp all q.1 (List.mem_range.mpr (ok q (by simp))))
    rw [show q::qs = [q]++qs from rfl,addCost,eq,ih (fun x h => ok x (by simp [h]))]
    simp [Nat.add_comm]

theorem tight {M : GoalSet} (d : Design M) (f : Nat) :
    bill (countFor (plan d.mode f)) = price M f := by
  have cost (xs : List Nat) (hi : ∀ i ∈ xs, i < 15) :
      (xs.filter (fun p => d.mode p == 6)).length = (xs.map (need M)).sum := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have tail := ih (fun j hj => hi j (by simp [hj]))
      rw [List.filter_cons,List.map_cons,List.sum_cons,← d.cost x (hi x (by simp))]
      by_cases test : d.mode x = 6
      · simp [test,tail,Nat.add_comm]
      · simp [test,tail]
  induction f with
  | zero =>
    rw [billLength _ (validFamily _ _)]
    simp only [plan,core,additions,regular,price,List.length_append,List.length_map,
      List.length_range,cost (List.range 15) (fun _ h => List.mem_range.mp h)]
  | succ f ih =>
    have new : bill (countFor extra) = 62 := by decide +kernel
    rw [plan,addCost,ih,new]
    unfold price
    omega

theorem margin {M : GoalSet} (d : Design M) (f x y : Nat)
    (hx : x ∈ settings) (hy : y ∈ settings) (diff : d.action x ≠ d.action y) :
    2*f+1 ≤ differs (plan d.mode f) x y := by
  induction f with
  | zero =>
    have separating : ∃ q ∈ core d.mode, observed x q ≠ observed y q := by
      apply Classical.byContradiction
      intro no
      apply diff
      apply sharedAnswer d x y hx hy
      intro q m
      apply Classical.byContradiction
      exact fun ne => no ⟨q,m,ne⟩
    obtain ⟨q,mem,ne⟩ := separating
    have ok : q ∈ (core d.mode).filter (separates x y) :=
      List.mem_filter.mpr ⟨mem, by simp [separates,ne]⟩
    exact List.length_pos_of_mem ok
  | succ f ih =>
    have extraBound := (distances x y hx hy (fun e => diff (congrArg d.action e))).2
    have sum : differs (plan d.mode (f+1)) x y =
        differs extra x y + differs (plan d.mode f) x y := by simp [differs,plan]
    omega

theorem implement {M : GoalSet} (act : Nat → Nat) (qs : List Q) (v : Profile) (legal : ∀ q ∈ qs, q.1 < 31)
    (valid : ∀ x, 0 < v x → M x (act x))
    (room : ∀ x y, act x ≠ act y → 0 < v x → 0 < v y → v x + v y ≤ differs qs x y + 1) :
    Solves M v (countFor qs) := by
  induction qs generalizing v with
  | nil =>
    by_cases alive : ∃ y, 0 < v y
    · obtain ⟨y,hy⟩ := alive
      apply Solves.done (act y)
      intro x hx
      by_cases eq : act x = act y
      · rw [← eq]
        exact valid x hx
      have bound := room x y eq hx hy
      simp [differs] at bound
      omega
    · exact Solves.done 0 (fun x hx => False.elim (alive ⟨x,hx⟩))
  | cons q qs ih =>
    apply Solves.ask q.1 q.2 (legal q (by simp)) (by simp [countFor])
    intro b
    have eq : debit (countFor (q::qs)) q.1 = countFor qs := by
      funext i
      by_cases hi : i = q.1
      · simp [debit,countFor,hi]
      · simp [debit,countFor,hi,Ne.symm hi]
    rw [eq]
    apply ih _ (fun u hu => legal u (by simp [hu]))
    · intro x hx
      apply valid
      unfold update at hx
      split at hx <;> omega
    intro x y ne hx hy
    have bound := room x y ne (by unfold update at hx; split at hx <;> omega)
      (by unfold update at hy; split at hy <;> omega)
    have cut : differs (q::qs) x y =
        (if report x q.1 q.2 = report y q.1 q.2 then 0 else 1) + differs qs x y := by
      by_cases test : report x q.1 q.2 = report y q.1 q.2
      · simp [differs,separates,observed,test]
      · have yes : separates x y q = true := by simp [separates,observed,test]
        simp [differs,yes,test,Nat.add_comm]
    rw [cut] at bound
    unfold update at hx hy ⊢
    cases b <;> cases ha : report x q.1 q.2 <;> cases hb : report y q.1 q.2 <;>
      simp [ha,hb] at hx hy bound ⊢ <;> omega

theorem unambiguous {M : GoalSet} (d : Design M) (f : Nat) :
    Solves M (initial f) (countFor (plan d.mode f)) := by
  have member (x : Nat) (hx : 0 < initial f x) : x ∈ settings := by
    unfold initial at hx
    simp [settings]
    split at hx <;> omega
  apply implement d.action _ _ (validFamily _ _) (fun x h => d.valid x (member x h))
  intro x y diff hx hy
  have bound := margin d f x y (member x hx) (member y hy) diff
  unfold initial
  split <;> split <;> omega

theorem minimumStock (M : GoalSet) (f : Nat) (possible : ∀ x ∈ settings, ∃ a, M x a) :
    (∃ c, (∀ p, p < 31 → 2*f+1 ≤ c p) ∧ Solves M (initial f) c ∧ bill c = price M f) ∧
    (∀ c, (∀ p, p < 31 → 2*f+1 ≤ c p) → Solves M (initial f) c → price M f ≤ bill c) := by
  obtain ⟨d⟩ := design M possible
  exact ⟨⟨_,stock d.mode f,unambiguous d f,tight d f⟩,fun _ st win => lower win st⟩

-- The endpoints are sharp. Both endpoint menus are possible tasks
-- whenever each measured row already contains a success.
theorem monotone {L U : GoalSet} (more : ∀ x a, L x a → U x a) (f : Nat) :
    price U f ≤ price L f := by
  have one (i : Nat) : need U i ≤ need L i := by
    have order (hu : hard U i) : hard L i :=
      fun x y a hx hy ix iy ax ay => hu x y a hx hy ix iy (more x a ax) (more y a ay)
    unfold need
    split
    · rename_i h
      rw [ite_eq_left (order h)]
      exact Nat.le_refl _
    · exact Nat.zero_le _
  have all (xs : List Nat) : (xs.map (need U)).sum ≤ (xs.map (need L)).sum := by
    induction xs with
    | nil => exact Nat.le_refl _
    | cons i xs ih =>
      simp only [List.map_cons,List.sum_cons]
      exact Nat.add_le_add (one i) ih
  exact Nat.add_le_add_left (all (List.range 15)) _

theorem interval {L M U : GoalSet} (known : ∀ x a, L x a → M x a)
    (possible : ∀ x a, M x a → U x a) (f : Nat) :
    price U f ≤ price M f ∧ price M f ≤ price L f :=
  ⟨monotone possible f, monotone known f⟩

#print axioms restrict
#print axioms extraNeeded
#print axioms lower
#print axioms sixPairs
#print axioms choosePair
#print axioms design
#print axioms onGroup
#print axioms elsewhere
#print axioms present
#print axioms agreement
#print axioms inside
#print axioms sharedAnswer
#print axioms validFamily
#print axioms stock
#print axioms billLength
#print axioms tight
#print axioms margin
#print axioms implement
#print axioms unambiguous
#print axioms minimumStock
#print axioms monotone
#print axioms interval

end CommonAction
