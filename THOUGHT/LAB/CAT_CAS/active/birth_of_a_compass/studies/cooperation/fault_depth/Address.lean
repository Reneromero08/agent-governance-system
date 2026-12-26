/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adaptive.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
Communication needed to return the full address with one error.
-/
import Reduction
set_option autoImplicit false

namespace Address
open FaultDepth

inductive Plan
  | stop (y : Nat)
  | ask (p c : Nat) (l r : Plan)

def project (x : Nat) : Plan → Tree
  | .stop y => .stop (y == x)
  | .ask p c l r => .ask p c (project x l) (project x r)

def read (x : Nat) : Plan → (Nat → Bool) → Nat
  | .stop y, _ => y
  | .ask p c l r, e =>
    if report x p c == e 0 then read x l (fun i => e (i+1))
    else read x r (fun i => e (i+1))

theorem projectRead (x : Nat) (t : Plan) (e : Nat → Bool) :
    run x (project x t) e = (read x t e == x) := by
  induction t generalizing e with
  | stop => rfl
  | ask p c l r il ir =>
    simp only [project,run,read,il,ir]
    split <;> rfl

def points (h x : Nat) (t : Plan) :=
  if good x true (project x t) true then h+1
  else if good x true (project x t) false then 1 else 0

theorem sumBound (h x p c : Nat) (l r : Plan) :
    points (h+1) x (.ask p c l r) ≤ points h x l + points h x r := by
  -- A clean setting can send its honest bit and retain the error,
  -- or flip that bit and use up the error.
  cases rep : report x p c <;>
    cases a : good x true (project x l) true <;>
    cases b : good x true (project x r) true <;>
    cases d : good x true (project x l) false <;>
    cases e : good x true (project x r) false <;>
    simp [points,project,good,rep,a,b,d,e] <;> omega

def total (h : Nat) (t : Plan) (xs : List Nat) := (xs.map fun x => points h x t).sum

theorem merge (h p c : Nat) (l r : Plan) (xs : List Nat) :
    total (h+1) (.ask p c l r) xs ≤ total h l xs + total h r xs := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    have bound := sumBound h x p c l r
    simp only [total,List.map_cons,List.sum_cons] at ih ⊢
    omega

theorem single (h y : Nat) (xs : List Nat) (nodup : xs.Nodup) :
    total h (.stop y) xs ≤ if y ∈ xs then h+1 else 0 := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    obtain ⟨absent, tail⟩ := List.nodup_cons.mp nodup
    specialize ih tail
    by_cases eq : y = x
    · subst x
      simp [total,absent] at ih
      simp only [total,List.map_cons,List.sum_cons,ih]
      simp [points,project,good]
    · simpa [total,points,project,good,eq] using ih

def short : Plan → Nat → Prop
  | .stop _, _ => True
  | .ask _ _ l r, h => 0 < h ∧ short l (h-1) ∧ short r (h-1)

theorem volume (t : Plan) (h : Nat) (ok : short t h) (xs : List Nat) (nd : xs.Nodup) :
    total h t xs ≤ 2^h := by
  induction t generalizing h with
  | stop y =>
    have bound := single h y xs nd
    have powers (n : Nat) : n+1 ≤ 2^n := by
      induction n with
      | zero => decide
      | succ k ih =>
        rw [Nat.pow_succ]
        omega
    have room := powers h
    split at bound <;> omega
  | ask p c l r il ir =>
    rw [short] at ok
    cases h with
    | zero => omega
    | succ h =>
      have hl := il h ok.2.1
      have hr := ir h ok.2.2
      have bound := merge h p c l r xs
      rw [Nat.pow_succ]
      omega

def domain := (List.range 64).filter fun x => x%32 < 31

theorem tenNecessary (t : Plan) (budget : short t 9)
    (always : ∀ x ∈ domain, ∀ e, allowed e true → read x t e = x) : False := by
  have pl (x : Nat) (hx : x ∈ domain) : points 9 x t = 10 := by
    have pass : good x true (project x t) true = true := by
      apply complete
      intro e he
      rw [projectRead,always x hx e he]
      simp
    simp [points,pass]
  have count (xs : List Nat) (sub : ∀ i ∈ xs, i ∈ domain) :
      total 9 t xs = 10*xs.length := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      have rest := ih (fun i hi => sub i (by simp [hi]))
      simp only [total,List.map_cons,List.sum_cons,List.length_cons,
        pl x (sub x (by simp))] at rest ⊢
      omega
  have impossible := volume t 9 budget domain (by decide +kernel)
  rw [count domain (fun _ m => m), show domain.length = 62 from by decide +kernel] at impossible
  exact (by decide : ¬10*62 ≤ 2^9) impossible

def fits : Plan → List Nat → Nat → Bool
  | .stop _, _, _ => true
  | .ask p c l r, seen, h =>
    decide (p < 31 ∧ 0 < c ∧ c < 127 ∧ seen.count p < (if p < 15 then 4 else 3) ∧
      0 < h) && fits l (p::seen) (h-1) && fits r (p::seen) (h-1)

def verified (t : Plan) : Bool :=
  fits t [] 10 && domain.all fun x => good x true (project x t) true

theorem valid (t : Plan) (pass : verified t = true) (x : Nat) (hx : x ∈ domain)
    (e : Nat → Bool) (he : allowed e true) : fits t [] 10 = true ∧ read x t e = x := by
  simp only [verified,Bool.and_eq_true,List.all_eq_true] at pass
  have ok := sound (pass.2 x hx) he
  rw [projectRead] at ok
  exact ⟨pass.1,beq_iff_eq.mp ok⟩

#print axioms projectRead
#print axioms sumBound
#print axioms merge
#print axioms single
#print axioms volume
#print axioms tenNecessary
#print axioms valid

end Address
