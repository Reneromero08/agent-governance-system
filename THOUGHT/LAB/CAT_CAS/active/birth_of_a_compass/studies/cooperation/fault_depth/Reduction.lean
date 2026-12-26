/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
Connect the two parity counts to the actual adaptive threshold trees.
-/
import Lower
import Upper
set_option autoImplicit false

namespace FaultDepth

abbrev Life := Option Bool
abbrev State := Life × Life
abbrev Bank := Nat → State

def count : State → Pairs
  | (some true, some true) => ⟨1,0,0⟩
  | (some false, some false) => ⟨0,0,1⟩
  | (some _, some _) => ⟨0,1,0⟩
  | _ => empty

def lose : Life → Life
  | some true => some false
  | _ => none

def moved (v : State) (a b : Bool) : State :=
  (if a then v.1 else lose v.1, if b then v.2 else lose v.2)

def zeroMove : Move := ⟨empty,empty,0,0,0,0⟩

def allocate (v : State) (a b : Bool) : Move :=
  if a == b then
    if a then {zeroMove with l := count v} else {zeroMove with r := count v}
  else
    match v with
    | (some true, some true) => {zeroMove with fresh := 1}
    | (some false, some false) => {zeroMove with spent := 1}
    | (some false, some true) | (some true, some false) =>
      if (v.1 == some false) == a then {zeroMove with ml := 1}
      else {zeroMove with mr := 1}
    | _ => zeroMove

def splits (x : Move) := x.fresh + x.ml + x.mr + x.spent

theorem point (v : State) (a b : Bool) :
    parent (allocate v a b) = count v ∧
    first (allocate v a b) = count (moved v a b) ∧
    second (allocate v a b) = count (moved v (!a) (!b)) ∧
    splits (allocate v a b) ≤ if a = b then 0 else 1 := by
  rcases v with ⟨_|(_|_),_|(_|_)⟩ <;> cases a <;> cases b <;>
    simp [allocate,zeroMove,moved,lose,count,splits,first,second,parent,empty]

def join (x y : Pairs) : Pairs := ⟨x.f+y.f,x.m+y.m,x.s+y.s⟩
def together (x y : Move) : Move :=
  ⟨join x.l y.l, join x.r y.r, x.fresh+y.fresh, x.ml+y.ml, x.mr+y.mr, x.spent+y.spent⟩

theorem linear (x y : Move) :
    parent (together x y) = join (parent x) (parent y) ∧
    first (together x y) = join (first x) (first y) ∧
    second (together x y) = join (second x) (second y) ∧
    splits (together x y) = splits x + splits y := by
  simp only [parent,together,join,first,second,splits,Pairs.mk.injEq]
  repeat' constructor
  all_goals omega

def parity (i : Nat) : Bool := i%2 == 0
def indices (e : Bool) := (List.range 31).filter (fun i => parity i == e)

def tally (v : Bank) : List Nat → Pairs
  | [] => empty
  | i::is => join (count (v i)) (tally v is)

def advance (v : Bank) (p c : Nat) (b : Bool) : Bank :=
  fun i => moved (v i) (report i p c == b) (report (i+32) p c == b)

def distribution (v : Bank) (p c : Nat) (b : Bool) : List Nat → Move
  | [] => zeroMove
  | i::is => together (allocate (v i) (report i p c == b) (report (i+32) p c == b))
      (distribution v p c b is)

theorem confined (i p c : Nat) (hi : i < 31) (hp : p < 31) (diff : i ≠ p) :
    report i p c = report (i+32) p c := by
  have dv : divisor (i+64-p) = divisor (i+32+64-p) := by
    unfold divisor
    have h32 : (i+64-p)%32 ≠ 0 := by omega
    have hh : (i+32+64-p)%32 ≠ 0 := by omega
    simp only [ite_eq_left h32,ite_eq_left hh]
    rw [show (i+64-p)%2 = (i+32+64-p)%2 from by omega,
      show (i+64-p)%4 = (i+32+64-p)%4 from by omega,
      show (i+64-p)%8 = (i+32+64-p)%8 from by omega,
      show (i+64-p)%16 = (i+32+64-p)%16 from by omega]
  simp [report,dv]

theorem other (i p c : Nat) (hp : p < 31) (opp : parity i ≠ parity p) :
    report i p c = (c%2 == 1) ∧ report (i+32) p c = (c%2 == 1) := by
  have different : i%2 ≠ p%2 := by
    intro e
    exact opp (by simp [parity,e])
  have a : (i+64-p)%2 ≠ 0 := by omega
  have b : (i+32+64-p)%2 ≠ 0 := by omega
  simp [report,divisor,a,b]

theorem bounds {e : Bool} {i : Nat} (mem : i ∈ indices e) :
    i < 31 ∧ parity i = e := by simpa [indices] using mem

theorem onePivot (p : Nat) (hp : p < 31) : (indices (parity p)).count p ≤ 1 := by
  have key : (List.range 31).all (fun q => (indices (parity q)).count q ≤ 1) = true := by
    decide +kernel
  simpa using List.all_eq_true.mp key p (List.mem_range.mpr hp)

theorem active (v : Bank) (p c : Nat) (hp : p < 31) (b : Bool) (xs : List Nat)
    (range : ∀ i ∈ xs, i < 31) :
    parent (distribution v p c b xs) = tally v xs ∧
    first (distribution v p c b xs) = tally (advance v p c b) xs ∧
    second (distribution v p c b xs) = tally (advance v p c (!b)) xs ∧
    splits (distribution v p c b xs) ≤ xs.count p := by
  induction xs with
  | nil => exact ⟨rfl,rfl,rfl,Nat.le_refl _⟩
  | cons i xs ih =>
    obtain ⟨aa,ab,ac,ad⟩ := ih (fun j hj => range j (by simp [hj]))
    let u := report i p c
    let w := report (i+32) p c
    obtain ⟨pa,pb,pc,pd⟩ := point (v i) (u == b) (w == b)
    have bit (r : Bool) : (!(r == b)) = (r == !b) := by cases r <;> cases b <;> rfl
    rw [bit, bit] at pc
    rw [distribution]
    obtain ⟨la,lb,lc,ld⟩ := linear (allocate (v i) (u == b) (w == b)) (distribution v p c b xs)
    rw [la,lb,lc,ld,pa,pb,pc,aa,ab,ac]
    refine ⟨rfl,rfl,rfl,?_⟩
    rw [List.count_cons]
    by_cases eq : i = p
    · rw [ite_eq_left (beq_iff_eq.mpr eq)]
      split at pd <;> omega
    · have same : u = w := confined i p c (range i (by simp)) hp eq
      rw [ite_eq_left (show (u == b) = (w == b) by rw [same])] at pd
      omega

theorem inactive (v : Bank) (p c : Nat) (hp : p < 31) (xs : List Nat)
    (opp : ∀ i ∈ xs, parity i ≠ parity p) :
    tally (advance v p c (c%2 == 1)) xs = tally v xs ∧
    tally (advance v p c (!(c%2 == 1))) xs = miss (tally v xs) := by
  induction xs with
  | nil => exact ⟨rfl,rfl⟩
  | cons i xs ih =>
    obtain ⟨aa,ab⟩ := ih (fun j hj => opp j (by simp [hj]))
    obtain ⟨u,w⟩ := other i p c hp (opp i (by simp))
    rw [tally, tally, tally, aa, ab]
    have pair : count (moved (v i) false false) = miss (count (v i)) := by
      rcases v i with ⟨_|(_|_),_|(_|_)⟩ <;> rfl
    have same : moved (v i) true true = v i := rfl
    simp only [advance,u,w,beq_self_eq_true, Bool.beq_not_self, same,pair]
    exact ⟨trivial,rfl⟩

def holds (x : Nat) (a : Bool) (t : Tree) : Life → Prop
  | none => True
  | some budget => good x a t budget = true

def wins (v : Bank) (t : Tree) : Prop :=
  ∀ i, i < 31 → holds i false t (v i).1 ∧ holds (i+32) true t (v i).2

theorem solved (v : Bank) (a : Bool) (win : wins v (.stop a))
    (xs : List Nat) (range : ∀ i ∈ xs, i < 31) : tally v xs = empty := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    have ok := win i (range _ (by simp))
    rw [tally,ih (fun j hj => range j (by simp [hj]))]
    cases e : v i with
    | mk left right =>
      rw [e] at ok
      cases left <;> cases right <;> cases a <;> simp [holds,good,count,join,empty] at ok ⊢

theorem step (p c x : Nat) (a b : Bool) (l r : Tree) (v : Life)
    (pass : holds x a (.ask p c l r) v) :
    holds x a (if b then r else l) (if (report x p c == b) then v else lose v) := by
  rcases v with _|(_|_) <;> cases b <;> cases rep : report x p c <;>
    simp [holds,good,lose,rep] at pass ⊢ <;> first | exact pass | exact pass.1 | exact pass.2

theorem descend (p c : Nat) (b : Bool) (l r : Tree) (v : Bank)
    (pass : wins v (.ask p c l r)) :
    wins (advance v p c b) (if b then r else l) := by
  intro i hi
  exact ⟨step p c i false b l r _ (pass i hi).1,
         step p c (i+32) true b l r _ (pass i hi).2⟩

-- The impossibility allows even constant predicates and unlimited copies.
def within : Tree → Nat → Prop
  | .stop _, _ => True
  | .ask p _ l r, h => p < 31 ∧ 0 < h ∧ within l (h-1) ∧ within r (h-1)

theorem bounded (t : Tree) (used : List Nat) (h : Nat) (ok : resources t used h = true) :
    within t h := by
  induction t generalizing used h with
  | stop => trivial
  | ask p c l r ihl ihr =>
    simp only [resources,Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨⟨⟨hp,_,_,_,hh⟩,hl⟩,hr⟩ := ok
    exact ⟨hp,hh,ihl _ _ hl,ihr _ _ hr⟩

theorem relax (t : Tree) (v : Bank) (h : Nat) (e : Bool)
    (ok : within t h) (win : wins v t) :
    Fits h (tally v (indices e)) (tally v (indices (!e))) := by
  induction t generalizing v h e with
  | stop a =>
    rw [solved v a win _ (fun _ m => (bounds m).1),
        solved v a win _ (fun _ m => (bounds m).1)]
    exact .stop
  | ask p c l r ihl ihr =>
    rw [within] at ok
    obtain ⟨hp,hh,hl,hr⟩ := ok
    cases h with
    | zero => omega
    | succ h =>
      let b := c%2 == 1
      let xe := parity p
      let xs := indices xe
      let ys := indices (!xe)
      let x := distribution v p c b xs
      obtain ⟨par,aa,ab,ac⟩ := active v p c hp b xs (fun _ m => (bounds m).1)
      obtain ⟨ba,bb⟩ := inactive v p c hp ys (fun i m => by
        have e' := (bounds m).2
        intro clash
        rw [clash] at e'
        change xe = !xe at e'
        exact (show ∀ a : Bool, a ≠ !a by decide) xe e')
      have kids (u : Bool) : Fits h (tally (advance v p c u) xs) (tally (advance v p c u) ys) := by
        have pass := descend p c u l r v win
        cases u with
        | false => exact ihl _ h xe hl pass
        | true => exact ihr _ h xe hr pass
      refine Fits.poll x (tally v ys) (Nat.le_trans ac (onePivot p hp)) ?_ ?_ ?_
      · rw [show parent x = tally v xs from par]
        unfold ys xs
        cases xe <;> cases e <;> simp
      · have yes := kids b
        rw [← aa, ba] at yes
        exact yes
      · have no := kids (!b)
        rw [← ab, bb] at no
        exact no

def prepend (b : Bool) (e : Nat → Bool) : Nat → Bool
  | 0 => b
  | n+1 => e n

theorem keep {e : Nat → Bool} {credit : Bool} (he : allowed e credit) :
    allowed (prepend false e) credit := by
  intro i event
  cases i with
  | zero => contradiction
  | succ i =>
    obtain ⟨c,rest⟩ := he i event
    refine ⟨c,?_⟩
    intro j later
    cases j with
    | zero => omega
    | succ j => exact rest j (by omega)

theorem spend {e : Nat → Bool} (he : allowed e false) : allowed (prepend true e) true := by
  intro i _
  refine ⟨rfl,?_⟩
  intro j later
  cases j with
  | zero => omega
  | succ j =>
    cases h : e j with
    | false => exact h
    | true => nomatch (he j h).1

theorem complete (t : Tree) (x : Nat) (truth credit : Bool)
    (always : ∀ e, allowed e credit → run x t e = truth) :
    good x truth t credit = true := by
  induction t generalizing credit with
  | stop b =>
    have hh := always (fun _ => false) (by simp [allowed])
    simpa [good,run] using hh
  | ask p c l r ihl ihr =>
    have honest (e : Nat → Bool) (ok : allowed e credit) :=
      always (prepend false e) (keep ok)
    have flipped (hc : credit = true) (e : Nat → Bool) (ok : allowed e false) :=
      always (prepend true e) (hc.symm ▸ spend ok)
    cases rep : report x p c <;> simp only [good,rep,Bool.false_eq_true,↓reduceIte,
      Bool.and_eq_true,Bool.or_eq_true,Bool.not_eq_true'] <;>
      simp [run,rep,prepend] at honest flipped
    · refine ⟨ihl _ honest, ?_⟩
      cases credit
      · exact Or.inl rfl
      · exact Or.inr (ihr _ (flipped rfl))
    · refine ⟨ihr _ honest, ?_⟩
      cases credit
      · exact Or.inl rfl
      · exact Or.inr (ihl _ (flipped rfl))

theorem nineNecessary (t : Tree) (budget : within t 8)
    (always : ∀ i, i < 31 → ∀ e, allowed e true →
      run i t e = false ∧ run (i+32) t e = true) : False := by
  let v : Bank := fun _ => (some true,some true)
  have win : wins v t := fun i hi =>
    ⟨complete t i false true (fun e h => (always i hi e h).1),
     complete t (i+32) true true (fun e h => (always i hi e h).2)⟩
  have start (xs : List Nat) : tally v xs = ⟨xs.length,0,0⟩ := by
    induction xs with
    | nil => rfl
    | cons i xs ih => simp [tally,ih,v,join,count,Nat.add_comm]
  have game := relax t v 8 true budget win
  rw [start,start,show (indices true).length = 16 from by decide +kernel,
      show (indices (!true)).length = 15 from by decide +kernel] at game
  exact eightImpossible game

#print axioms point
#print axioms linear
#print axioms confined
#print axioms other
#print axioms bounds
#print axioms onePivot
#print axioms active
#print axioms inactive
#print axioms solved
#print axioms step
#print axioms descend
#print axioms bounded
#print axioms relax
#print axioms keep
#print axioms spend
#print axioms complete
#print axioms nineNecessary

end FaultDepth
