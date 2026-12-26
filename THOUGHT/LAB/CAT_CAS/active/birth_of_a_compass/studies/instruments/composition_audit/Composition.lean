/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
Unknown addition, observable peer queries and the information bound.
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1400000

namespace Composition
variable {b c d j m r t u w x y z k : Nat}

theorem cancel (h : (x+t)%m = (y+t)%m) : x%m = y%m := by
  obtain ⟨i,n,e⟩ := Nat.mod_eq_mod_iff.mp h
  exact Nat.mod_eq_mod_iff.mpr ⟨i,n,by omega⟩

theorem add (hx : x%m = y%m) (ht : t%m = w%m) :
    (x+t)%m = (y+w)%m := by
  rw [Nat.add_mod, hx, ht, ← Nat.add_mod]

theorem sameHit (h : m ∣ c+t) : m ∣ x+t ↔ x%m = c%m := by
  constructor
  · intro a
    exact cancel ((Nat.dvd_iff_mod_eq_zero.mp a).trans (Nat.dvd_iff_mod_eq_zero.mp h).symm)
  intro e
  exact Nat.dvd_of_mod_eq_zero ((add e (rfl : t%m = t%m)).trans (Nat.dvd_iff_mod_eq_zero.mp h))

-- b is the base after normalizing by the invertible first term.
-- t transfers the left input onto the identity of the new operation.
theorem virtual (first : m ∣ b+d+j) (second : m ∣ b+(r+d+c)+j+t) :
    m ∣ b+r+t+w ↔ (b+w)%m = c%m := by
  have e : m ∣ c+(r+t) := by
    apply (Nat.dvd_add_right first).mp
    rw [show b+d+j+(c+(r+t)) = b+(r+d+c)+j+t from by omega]
    exact second
  rw [show b+r+t+w = b+w+(r+t) from by omega, sameHit e]

theorem doubled (first : m ∣ b+j) : m ∣ b+j+j ↔ m ∣ b := by
  rw [Nat.dvd_add_right first]
  exact ⟨fun h => (Nat.dvd_add_left h).mp first, fun h => (Nat.dvd_add_right h).mp first⟩

theorem peer (left : m ∣ b+r+x) (right : m ∣ b+d+y) :
    m ∣ b+(r+d+c)+x+y ↔ c%m = b%m := by
  have e : m ∣ b+(b+r+d+x+y) := by
    rw [show b+(b+r+d+x+y) = b+r+x+(b+d+y) from by omega]
    exact Nat.dvd_add left right
  rw [show b+(r+d+c)+x+y = c+(b+r+d+x+y) from by omega, sameHit e]

-- In the coordinates s_X = X-z the residual for composition is z+c.
-- Transport a whole expression, allowing command pulses at any depth.
inductive Term where
  | input : Nat → Term
  | pulse : Nat → Term → Term
  | combine : Term → Term → Term

def value (X E : Nat → Nat) (bias : Nat) : Term → Nat
  | .input i => X i
  | .pulse j a => E j + value X E bias a
  | .combine a v => value X E bias a + value X E bias v + bias

theorem transported (X Y E F : Nat → Nat) (v w' : Nat)
    (bases : ∀ i, Y i % m = (u*X i)%m) (labels : ∀ i, F i % m = (u*E i)%m)
    (laws : w'%m = (u*v)%m) (a : Term) :
    value Y F w' a % m = (u*value X E v a)%m := by
  induction a with
  | input i => exact bases i
  | pulse i a ih =>
    simp only [value,Nat.mul_add]
    exact add (labels i) ih
  | combine t v' ht hv =>
    simp only [value,Nat.mul_add]
    exact add (add ht hv) laws

theorem invisible (X Y E F : Nat → Nat) (v w' : Nat)
    (co : m.Coprime u) (bases : ∀ i, Y i % m = (u*X i)%m)
    (labels : ∀ i, F i % m = (u*E i)%m)
    (laws : w'%m = (u*v)%m) (a : Term) :
    m ∣ value Y F w' a ↔ m ∣ value X E v a := by
  rw [Nat.dvd_iff_mod_eq_zero, transported X Y E F v w' bases labels laws,
      ← Nat.dvd_iff_mod_eq_zero]
  exact ⟨co.dvd_of_dvd_mul_left, fun h => Nat.dvd_mul_left_of_dvd h _⟩

theorem oddOrigin (odd : z%2 = 1) :
    (33*(z+c))%64 = (z+c + (if c%2 = 0 then 32 else 0))%64 := by
  split <;> omega

-- When x = z + d a missing residue class allows an indistinguishable
-- alternative. The converse obstructs every odd scaling.
theorem hiddenHalf :
    (∃ a : Nat, a%2 = 1 ∧ (a*x)%64 = (x+32)%64) ↔ x%32 ≠ 0 := by
  constructor
  · rintro ⟨a,odd,e⟩ h
    obtain ⟨n,hx⟩ := Nat.dvd_of_mod_eq_zero h
    have ha : a = 2*(a/2)+1 := by omega
    have eq : a*x = x + 64*(a/2*n) := by
      calc
        a*x = (2*(a/2)+1)*x := congrArg (fun v => v*x) ha
        _ = 2*(a/2)*(32*n) + x := by rw [Nat.add_mul, Nat.one_mul, ← hx]
        _ = x + 64*(a/2*n) := by
          rw [Nat.mul_mul_mul_comm, Nat.add_comm]
    rw [eq, Nat.add_mul_mod_self_left] at e
    omega
  intro h
  by_cases a : x%2 = 1
  · exact ⟨33,by decide,by omega⟩
  by_cases f : x%4 = 2
  · exact ⟨17,by decide,by omega⟩
  by_cases g : x%8 = 4
  · exact ⟨9,by decide,by omega⟩
  by_cases l : x%16 = 8
  · exact ⟨5,by decide,by omega⟩
  exact ⟨3,by decide,by omega⟩

-- In residual coordinates the three current hits give a way to test
-- k times the bias with nonnegative command repetition counts.
theorem multiple (left : m ∣ r+x) (right : m ∣ d+y) (total : m ∣ r+d+c+j)
    (range : k ≤ m+1) :
    m ∣ r+d+c+k*(x+y)+(m+1-k)*j ↔ m ∣ k*c := by
  have sum : (m+1-k)*j+k*j = m*j+j := by
    rw [← Nat.add_mul, Nat.sub_add_cancel range, Nat.succ_mul]
  have eq : (r+d+c+k*(x+y)+(m+1-k)*j) + k*(r+d+c+j) =
      ((r+d+c+j+m*j)+k*((r+x)+(d+y)))+k*c := by
    simp only [Nat.mul_add]
    omega
  have h := Nat.dvd_add (Nat.dvd_add total (Nat.dvd_mul_right m j))
      (Nat.dvd_mul_left_of_dvd (Nat.dvd_add left right) k)
  rw [Nat.dvd_add_iff_left (Nat.dvd_mul_left_of_dvd total k), eq, Nat.dvd_add_right h]

-- A request at an internal node can depend on the entire path.
-- On the constructed pairs a peer can distinguish only its own index.
inductive Plan where
  | finish : Bool → Plan
  | request : Nat → (Nat → Bool → Bool) → Plan → Plan → Plan

def labels : Plan → List Nat
  | .finish _ => []
  | .request i _ l a => i :: (labels l ++ labels a)

def depth : Plan → Nat
  | .finish _ => 0
  | .request _ _ l a => max (depth l) (depth a) + 1

def restricted : Plan → Prop
  | .finish _ => True
  | .request i tell l a =>
    (∀ t', t' ≠ i → tell t' false = tell t' true) ∧ restricted l ∧ restricted a

def output (index : Nat) (truth : Bool) : Plan → Bool
  | .finish v => v
  | .request _ tell l a =>
      if tell index truth then output index truth l else output index truth a

theorem required (tree : Plan) (locality : restricted tree)
    (diff : output t false tree ≠ output t true tree) : t ∈ labels tree := by
  induction tree with
  | finish => simp [output] at diff
  | request i tell l a hl ha =>
    simp only [labels,List.mem_cons,List.mem_append]
    by_cases eq : t = i
    · exact .inl eq
    obtain ⟨rule,left,right⟩ := locality
    simp only [output,rule t eq] at diff
    cases h : tell t true
    · simp only [h,Bool.false_eq_true,ite_false] at diff
      exact .inr (.inr (ha right diff))
    · simp only [h,ite_true] at diff
      exact .inr (.inl (hl left diff))

theorem contacts (tree : Plan) : (labels tree).length + 1 ≤ 2^(depth tree) := by
  induction tree with
  | finish => simp [labels,depth]
  | request i tell l a hl ha =>
    simp only [labels,depth,List.length_cons,List.length_append,Nat.pow_succ]
    have p := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_max_left (depth l) (depth a))
    have q := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_max_right (depth l) (depth a))
    omega

theorem minimum (tree : Plan) (cases : List Nat) (unique : cases.Nodup)
    (locality : restricted tree)
    (ok : ∀ i ∈ cases, ∀ v, output i v tree = v) :
    cases.length + 1 ≤ 2^(depth tree) := by
  have sub : cases ⊆ labels tree := by
    intro i mem
    exact required tree locality (by rw [ok i mem, ok i mem]; decide)
  exact Nat.le_trans (Nat.succ_le_succ (unique.length_le_of_subset sub)) (contacts tree)

theorem fiveNeeded (tree : Plan) (locality : restricted tree)
    (ok : ∀ i ∈ List.range 31, ∀ v, output i v tree = v) :
    5 ≤ depth tree := by
  have h := minimum tree _ List.nodup_range locality ok
  rw [List.length_range] at h
  by_cases big : 5 ≤ depth tree
  · exact big
  have small := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : depth tree ≤ 4)
  omega

-- Shift the smallest candidate discrepancy to index 0. The actual
-- inputs to message are realized by divisibility on the local tray.
structure State where
  start : Nat
  step : Nat
  count : Nat
  carry : Bool

def message (s : State) (i : Nat) (truth : Bool) : Bool :=
  if i = s.start then truth
  else if i % (2*s.step) = s.start % (2*s.step) then !s.carry else s.carry

def advance (s : State) (v : Bool) : State :=
  if v = s.carry then ⟨s.start+s.step, 2*s.step, s.count/2, v⟩
  else ⟨s.start+2*s.step, 2*s.step, (s.count-1)/2, v⟩

def feasible (s : State) (i : Nat) (truth : Bool) : Prop :=
  (i < s.start ∧ s.carry = truth) ∨ ∃ j, j < s.count ∧ i = s.start+s.step*j

theorem halfStep {s : State} (bound : s.start < 2*s.step)
    (v : Bool) : (advance s v).start < 2*(advance s v).step ∧
      (advance s v).count ≤ s.count/2 := by
  unfold advance
  split <;> simp only <;> omega

theorem oddStep (pos : 0 < t) :
    (x+t*(2*k+1))%(2*t) ≠ x%(2*t) := by
  intro h
  have h' : (t*(2*k+1)+x)%(2*t) = (0+x)%(2*t) := by
    rw [Nat.add_comm _ x, Nat.zero_add]
    exact h
  have h'' := cancel h'
  rw [Nat.mul_comm 2 t, Nat.mul_mod_mul_left, show (2*k+1)%2 = 1 from by omega] at h''
  simp [Nat.ne_of_gt pos] at h''

theorem evenStep : (x+t*(2*k))%(2*t) = x%(2*t) := by
  rw [← Nat.mul_assoc, Nat.mul_comm t 2, Nat.add_mul_mod_self_left]

theorem preserve (s : State) (i : Nat) (truth : Bool) (bound : s.start < 2*s.step)
    (active : feasible s i truth) : feasible (advance s (message s i truth)) i truth := by
  have pos : 0 < s.step := by omega
  rcases active with ⟨lt,agrees⟩ | ⟨j,small,atIndex⟩
  · have v : message s i truth = s.carry := by
      unfold message
      rw [Nat.mod_eq_of_lt (Nat.lt_trans lt bound), Nat.mod_eq_of_lt bound]
      simp [Nat.ne_of_lt lt]
    rw [v]
    left
    simp [advance,agrees]
    omega
  by_cases first : j = 0
  · subst j
    simp only [Nat.mul_zero,Nat.add_zero] at atIndex
    subst i
    have v : message s s.start truth = truth := by simp [message]
    rw [v]
    left
    unfold advance
    split <;> exact ⟨by simp only; omega, rfl⟩
  have step : s.step*(2*(j/2)) = 2*s.step*(j/2) := by
    rw [← Nat.mul_assoc, Nat.mul_comm s.step 2]
  by_cases odd : j%2 = 1
  · have eq : i = s.start+s.step*(2*(j/2)+1) := by
      rw [show 2*(j/2)+1 = j from by omega, ← atIndex]
    have next : i = s.start+s.step+2*s.step*(j/2) := by
      rw [eq, Nat.mul_add, Nat.mul_one, step]
      omega
    have v : message s i truth = s.carry := by
      have ne : i ≠ s.start := by omega
      have diff : i%(2*s.step) ≠ s.start%(2*s.step) := by rw [eq]; exact oddStep pos
      simp [message,ne,diff]
    rw [v]
    right
    refine ⟨j/2, ?_, ?_⟩ <;> simp [advance] <;> omega
  have eq : i = s.start+s.step*(2*(j/2)) := by
    rw [show 2*(j/2) = j from by omega, ← atIndex]
  have fact : 2*s.step*(j/2) = 2*s.step*(j/2-1)+2*s.step := by
    conv => lhs; rhs; rw [← Nat.sub_add_cancel (by omega : 1 ≤ j/2)]
    rw [Nat.mul_succ]
  have v : message s i truth = !s.carry := by
    have ne : i ≠ s.start := by rw [step] at eq; omega
    have same : i%(2*s.step) = s.start%(2*s.step) := by rw [eq]; exact evenStep
    simp [message,ne,same]
  rw [v]
  right
  rw [step] at eq
  refine ⟨j/2-1, ?_, ?_⟩ <;> simp [advance] <;> omega

def walk (i : Nat) (truth : Bool) : Nat → State → Bool
  | 0, s => s.carry
  | fuel+1, s =>
    if s.count = 0 then s.carry
    else walk i truth fuel (advance s (message s i truth))

theorem recover (i : Nat) (truth : Bool) (fuel : Nat) (s : State)
    (bound : s.start < 2*s.step) (active : feasible s i truth) (cap : s.count < 2^fuel) :
    walk i truth fuel s = truth := by
  induction fuel generalizing s with
  | zero =>
    simp only [Nat.pow_zero] at cap
    rw [walk]
    rcases active with h | ⟨j,h,_⟩
    · exact h.2
    omega
  | succ fuel ih =>
    rw [walk]
    split
    · rcases active with h | ⟨j,h,_⟩
      · exact h.2
      omega
    obtain ⟨next,size⟩ := halfStep bound (message s i truth)
    rw [Nat.pow_succ] at cap
    exact ih _ next (preserve s i truth bound active) (by omega)

theorem sufficient (n i fuel : Nat) (truth : Bool)
    (possible : i < n) (cap : n < 2^fuel) :
    walk i truth fuel ⟨0,1,n,true⟩ = truth := by
  exact recover i truth fuel _ (by simp) (.inr ⟨i,possible,by simp⟩) cap

theorem fiveSuffice (i : Nat) (truth : Bool) (possible : i < 31) :
    walk i truth 5 ⟨0,1,31,true⟩ = truth :=
  sufficient 31 i 5 truth possible (by decide)

-- t is a pivot index, i the actual discrepancy index. The physical
-- operation bias w at this peer satisfies w+t = i+A modulo 64.
def raw (s : State) (w' : Nat) : Bool :=
  if w'%64 = 0 then true
  else if w' % (2*s.step) ≠ 0 then s.carry
  else if s.carry || decide (w'%32 = 0) then false else true

theorem physical (s : State) (i : Nat) (truth : Bool)
    (piv : s.start < 32) (idx : i < 32) (unit : 2*s.step ∣ 32)
    (report : (w+s.start)%64 = (i + (if truth then 0 else 32))%64) :
    raw s w = message s i truth := by
  have congr : (w+s.start)%32 = i%32 := by
    cases truth <;> simp only [Bool.false_eq_true,ite_false,ite_true] at report <;> omega
  have fine : (w+s.start)%(2*s.step) = i%(2*s.step) := by
    rw [← Nat.mod_mod_of_dvd _ unit, congr, Nat.mod_mod_of_dvd _ unit]
  have equiv : w%(2*s.step) = 0 ↔ i%(2*s.step) = s.start%(2*s.step) := by
    rw [← fine]
    constructor
    · intro h
      rw [Nat.add_mod, h, Nat.zero_add, Nat.mod_mod]
    intro h
    have e : (w+s.start)%(2*s.step) = (0+s.start)%(2*s.step) := by simpa using h
    simpa using cancel e
  by_cases eq : i = s.start
  · subst i
    have low : w%32 = 0 := by omega
    have enough : w%(2*s.step) = 0 := (Nat.dvd_iff_mod_eq_zero.mp
      (Nat.dvd_trans unit (Nat.dvd_of_mod_eq_zero low)))
    cases truth
    · have miss : w%64 ≠ 0 := by simp at report; omega
      simp [raw,message,miss,enough,low]
    have hit : w%64 = 0 := by simp at report; omega
    simp [raw,message,hit]
  have miss : w%32 ≠ 0 := by omega
  have absent : w%64 ≠ 0 := by omega
  cases s.carry <;> simp [raw,message,miss,absent,eq,←equiv] <;>
      split <;> simp_all

theorem radiusSixteen : (0 + 16)%64 = (32+48)%64 ∧ (0 : Nat) ≠ 32 := by decide

-- The pulse repetition factor n filters exactly the next binary place.
theorem filterLevel (n size : Nat) (pos : 0 < n) (scale : n*size = 64) :
    64 ∣ n*w ↔ w%size = 0 := by
  rw [← scale, Nat.mul_dvd_mul_iff_left pos, Nat.dvd_iff_mod_eq_zero]

def askTree (effect : Nat → Nat) : Nat → State → Bool
  | 0, s => s.carry
  | fuel+1, s =>
    if s.count = 0 then s.carry
    else askTree effect fuel (advance s (raw s (effect s.start)))

theorem realize (effect : Nat → Nat) (i : Nat) (truth : Bool)
    (idx : i < 32)
    (design : ∀ t' < 31, (effect t'+t')%64 = (i+(if truth then 0 else 32))%64)
    (fuel : Nat) (s : State)
    (bound : s.start+1 < 2*s.step) (scale : s.step*2^fuel = 32) :
    askTree effect fuel s = walk i truth fuel s := by
  induction fuel generalizing s with
  | zero => rfl
  | succ fuel ih =>
    have nextScale : 2*s.step * 2^fuel = 32 := by
      rw [Nat.pow_succ, ← Nat.mul_assoc] at scale
      rw [Nat.mul_assoc, Nat.mul_comm 2]
      exact scale
    have width : 2*s.step ∣ 32 := ⟨2^fuel, nextScale.symm⟩
    have range := Nat.le_of_dvd (by decide : 0 < 32) width
    have pivot : s.start < 31 := by omega
    have valid := physical s i truth (by omega) idx width (design _ pivot)
    rw [askTree,walk,valid]
    split
    · rfl
    apply ih
    · unfold advance
      split <;> simp only <;> omega
    unfold advance
    split <;> exact nextScale

theorem transfer (effect : Nat → Nat) (i : Nat) (truth : Bool) (idx : i < 31)
    (design : ∀ t' < 31, (effect t'+t')%64 = (i+(if truth then 0 else 32))%64) :
    askTree effect 5 ⟨0,1,31,true⟩ = truth := by
  rw [realize effect i truth (by omega) design 5 _ (by decide) (by decide)]
  exact fiveSuffice i truth idx

#print axioms cancel
#print axioms add
#print axioms sameHit
#print axioms virtual
#print axioms doubled
#print axioms peer
#print axioms transported
#print axioms invisible
#print axioms oddOrigin
#print axioms hiddenHalf
#print axioms multiple
#print axioms required
#print axioms contacts
#print axioms minimum
#print axioms fiveNeeded
#print axioms halfStep
#print axioms oddStep
#print axioms evenStep
#print axioms preserve
#print axioms recover
#print axioms sufficient
#print axioms fiveSuffice
#print axioms physical
#print axioms radiusSixteen
#print axioms filterLevel
#print axioms realize
#print axioms transfer

end Composition
