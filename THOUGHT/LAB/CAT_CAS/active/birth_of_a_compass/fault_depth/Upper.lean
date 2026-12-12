/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
Check a generated witness with a Boolean kernel computation.
-/
import Std
set_option autoImplicit false

namespace FaultDepth

inductive Tree
  | stop (result : Bool)
  | ask (pivot code : Nat) (zero one : Tree)

-- Indices i=d+15 and p=t+15. x = i or i+32 according to the true bit.
def divisor (n : Nat) : Nat :=
  if n%2 ≠ 0 then 1 else if n%4 ≠ 0 then 2 else if n%8 ≠ 0 then 4 else
  if n%16 ≠ 0 then 8 else if n%32 ≠ 0 then 16 else if n%64 ≠ 0 then 32 else 64

def report (x p code : Nat) : Bool :=
  code / divisor (x+64-p) % 2 == 1

-- A pivot is served in order by its first, second and third copies.
def resources : Tree → List Nat → Nat → Bool
  | .stop _, _, _ => true
  | .ask p code l r, used, h =>
    decide (p < 31 ∧ 0 < code ∧ code < 127 ∧ used.count p < 3 ∧ 0 < h) &&
      resources l (p::used) (h-1) && resources r (p::used) (h-1)

def good (x : Nat) (truth : Bool) : Tree → Bool → Bool
  | .stop b, _ => b == truth
  | .ask p code l r, credit =>
    if report x p code then
      good x truth r credit && (!credit || good x truth l false)
    else
      good x truth l credit && (!credit || good x truth r false)

def run (x : Nat) : Tree → (Nat → Bool) → Bool
  | .stop b, _ => b
  | .ask p code l r, errors =>
    if report x p code == errors 0 then run x l (fun i => errors (i+1))
    else run x r (fun i => errors (i+1))

def allowed (errors : Nat → Bool) (credit : Bool) : Prop :=
  ∀ i, errors i = true → credit = true ∧ ∀ j, i < j → errors j = false

theorem tailBudget {errors : Nat → Bool} {credit : Bool} (h : allowed errors credit) :
    allowed (fun i => errors (i+1)) (credit && !errors 0) := by
  intro i bad
  have hh := h (i+1) bad
  have zero : errors 0 = false := by
    cases he : errors 0 with
    | false => rfl
    | true =>
      have e := (h 0 he).2 (i+1) (by omega)
      simp [bad] at e
  exact ⟨by simp [hh.1,zero], fun j hj => hh.2 (j+1) (by omega)⟩

theorem sound {x : Nat} {truth credit : Bool} {tree : Tree} {errors : Nat → Bool}
    (pass : good x truth tree credit = true) (budget : allowed errors credit) :
    run x tree errors = truth := by
  induction tree generalizing errors credit with
  | stop b => simpa [good,run] using pass
  | ask p code l r ihl ihr =>
    have tail := tailBudget budget
    cases err : errors 0 with
    | false =>
      simp only [err,Bool.not_false,Bool.and_true] at tail
      cases rep : report x p code <;> simp [run,good,rep,err] at pass ⊢
      · exact ihl pass.1 tail
      · exact ihr pass.1 tail
    | true =>
      have use := (budget 0 err).1
      simp only [err,Bool.not_true,Bool.and_false] at tail
      cases rep : report x p code <;> simp [run,good,rep,err,use] at pass ⊢
      · exact ihr pass.2 tail
      · exact ihl pass.2 tail

def check (tree : Tree) : Bool :=
  resources tree [] 9 && (List.range 31).all fun i =>
    good i false tree true && good (i+32) true tree true

theorem covers {t : Tree} (pass : check t = true) (i : Nat) (bound : i < 31)
    (errors : Nat → Bool) (one : allowed errors true) :
    resources t [] 9 = true ∧ run i t errors = false ∧ run (i+32) t errors = true := by
  simp only [check,Bool.and_eq_true,List.all_eq_true,List.mem_range] at pass
  have ok := pass.2 i bound
  exact ⟨pass.1, sound ok.1 one, sound ok.2 one⟩

#print axioms tailBudget
#print axioms sound
#print axioms covers

end FaultDepth
