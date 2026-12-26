/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
A lower bound for the paired hypotheses that survive a received prefix.
-/
import Std
set_option autoImplicit false

namespace FaultDepth

-- The two possible values of the primary bit can both still be alive.
-- f = both clean, m = one clean and one spent, s = both spent.
structure Pairs where
  f : Nat
  m : Nat
  s : Nat

def empty : Pairs := ⟨0,0,0⟩

-- Every pair in the other parity class has the same honest reply.
-- Give that reply to the first child. This is the other child's remainder.
def miss (a : Pairs) : Pairs := ⟨0,0,a.f⟩

-- In the active class freely divide pairs with matching honest replies
-- between L and R. Split at most one pair with different honest replies.
-- ml and mr specify which child keeps both spent alternatives.
structure Move where
  l : Pairs
  r : Pairs
  fresh : Nat
  ml : Nat
  mr : Nat
  spent : Nat

def legal (x : Move) := x.fresh + x.ml + x.mr + x.spent ≤ 1

def parent (x : Move) : Pairs :=
  ⟨x.l.f+x.r.f+x.fresh, x.l.m+x.r.m+x.ml+x.mr, x.l.s+x.r.s+x.spent⟩

def first (x : Move) : Pairs := ⟨x.l.f,x.l.m+x.fresh,x.l.s+x.r.f+x.ml⟩
def second (x : Move) : Pairs := ⟨x.r.f,x.r.m+x.fresh,x.r.s+x.l.f+x.mr⟩

-- A necessary condition for success. Singletons are discarded and we
-- relax all further restrictions inside a parity class, including reuse.
inductive Fits : Nat → Pairs → Pairs → Prop
  | stop {h} : Fits h empty empty
  | poll {h a b} (x : Move) (z : Pairs)
    (ok : legal x)
    (side : (a = parent x ∧ b = z) ∨ (b = parent x ∧ a = z))
    (yes : Fits h (first x) z)
    (no : Fits h (second x) (miss z)) : Fits (h+1) a b

def weight (h : Nat) (a : Pairs) := (h+2)*a.f + 2*a.m + a.s

def cap : Nat → Nat
  | 0 => 0
  | h+1 => 2*cap h + max 1 (h-1)

theorem cost (h : Nat) (x : Move) (z : Pairs) (ok : legal x) :
    weight (h+1) (parent x) + weight (h+1) z ≤
    weight h (first x) + weight h z + (weight h (second x) + weight h (miss z)) +
    max 1 (h-1) := by
  unfold legal at ok
  have casesF : x.fresh = 0 ∨ x.fresh = 1 := by omega
  rcases casesF with hf|hf <;>
    simp only [weight,parent,first,second,miss,Nat.mul_add,Nat.add_mul,hf,
      Nat.mul_one,Nat.one_mul,Nat.mul_zero] <;> omega

theorem capacity {h a b} (win : Fits h a b) : weight h a + weight h b ≤ cap h := by
  induction win with
  | stop => simp [empty,weight]
  | @poll h a b x z ok side _ _ hl hr =>
    have bound := cost h x z ok
    rw [cap]
    rcases side with ⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;> omega

theorem seven {a b} (win : Fits 7 a b) : weight 7 a + weight 7 b ≤ 153 := by
  exact capacity win

theorem six {a b} (win : Fits 6 a b) : weight 6 a + weight 6 b ≤ 74 := by
  exact capacity win

theorem trap : ¬ Fits 7 ⟨0,1,15⟩ ⟨15,0,0⟩ := by
  intro win
  cases win with
  | poll x z ok side yes no =>
    have hl := six yes
    have hr := six no
    simp only [weight,first,second,miss] at hl hr
    simp only [legal] at ok
    simp only [parent,Pairs.mk.injEq] at side
    rcases side with ⟨hp,rfl⟩|⟨hp,rfl⟩ <;> simp only at hl hr <;> omega

theorem eightImpossible : ¬ Fits 8 ⟨16,0,0⟩ ⟨15,0,0⟩ := by
  intro win
  cases win with
  | poll x z ok side yes no =>
    have hl := seven yes
    have hr := seven no
    simp only [weight,first,second,miss] at hl hr
    simp only [legal] at ok
    simp only [parent,Pairs.mk.injEq] at side
    rcases side with ⟨hp,rfl⟩|⟨hp,rfl⟩
    · simp only at hl hr
      have key : first x = ⟨0,1,15⟩ := by
        simp only [first,Pairs.mk.injEq]
        omega
      rw [key] at yes
      exact trap yes
    · simp only at hl hr
      omega

#print axioms cost
#print axioms capacity
#print axioms seven
#print axioms six
#print axioms trap
#print axioms eightImpossible

end FaultDepth
