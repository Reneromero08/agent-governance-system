/-
A vertex is a high/low score vector. A deletion histogram gives the
sum of the two integer counts on each edge parallel to the dropped
coordinate. Consider the case where every such sum is one.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
-/
import Std
set_option autoImplicit false
namespace Edges
abbrev Vertex := List Bool
abbrev Counts := Vertex → Nat

def fits (n : Nat) (f : Counts) : Prop :=
  ∀ u v : Vertex, u.length + v.length + 1 = n →
    f (u ++ false :: v) + f (u ++ true :: v) = 1

def parity : Vertex → Bool
  | [] => false
  | false :: xs => parity xs
  | true :: xs => !(parity xs)

def color (b : Bool) (x : Vertex) : Nat := if parity x = b then 1 else 0

def origin (n : Nat) : Vertex := List.replicate n false

theorem adjacent (u v : Vertex) :
    parity (u ++ true :: v) = !(parity (u ++ false :: v)) := by
  induction u with
  | nil => rfl
  | cons b u ih =>
    cases b <;> simp only [List.cons_append, parity, ih]

theorem feasible (n : Nat) (b : Bool) : fits n (color b) := by
  intro u v _
  unfold color
  rw [adjacent]
  cases parity (u ++ false :: v) <;> cases b <;> decide

theorem base (n : Nat) : parity (origin n) = false := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change parity (false :: origin n) = false
    exact ih

theorem slice {f : Counts} {n : Nat} (h : fits (n+1) f) :
    fits n (fun x => f (false :: x)) := by
  intro u v huv
  exact h (false :: u) v (by simp only [List.length_cons]; omega)

theorem unique {n : Nat} {f g : Counts}
    (hf : fits n f) (hg : fits n g) (h : f (origin n) = g (origin n)) :
    ∀ x : Vertex, x.length = n → f x = g x := by
  induction n generalizing f g with
  | zero =>
    intro x hx
    have hx' := List.length_eq_zero_iff.mp hx
    subst x
    exact h
  | succ n ih =>
    intro x hx
    cases x with
    | nil => simp at hx
    | cons bit y =>
      have len : y.length = n := Nat.succ.inj hx
      have start : f (false :: origin n) = g (false :: origin n) := h
      have eq : f (false :: y) = g (false :: y) :=
        ih (slice hf) (slice hg) start y len
      cases bit with
      | false => exact eq
      | true =>
        have a := hf [] y (by simp [len])
        have b := hg [] y (by simp [len])
        simp only [List.nil_append] at a b
        omega

theorem only_two {n : Nat} {f : Counts} (h : fits (n+1) f) :
    ∃ b : Bool, ∀ x : Vertex, x.length = n+1 → f x = color b x := by
  have eq := h [] (origin n) (by simp [origin])
  have root : f (origin (n+1)) + f (true :: origin n) = 1 := eq
  by_cases z : f (origin (n+1)) = 0
  · refine ⟨true, unique h (feasible _ _) ?_⟩
    simp [color, base, z]
  · refine ⟨false, unique h (feasible _ _) ?_⟩
    simp [color, base]
    omega

theorem distinct (n : Nat) :
    color false (origin n) = 1 ∧ color true (origin n) = 0 := by
  simp [color, base]

-- A single observation of the full profile must identify the population
-- even with the worst possible draw. Any exact binary encoder is parity
-- up to a fixed flip on the given dimension.
theorem one_bit {n : Nat} (send : Vertex → Bool) (decode : Bool → Bool)
    (works : ∀ x : Vertex, x.length = n+1 → decode (send x) = parity x) :
    (∀ x : Vertex, x.length = n+1 → send x = parity x) ∨
    (∀ x : Vertex, x.length = n+1 → send x = !(parity x)) := by
  have a := works (origin (n+1)) (by simp [origin])
  have b := works (true :: origin n) (by simp [origin])
  rw [base] at a
  rw [parity, base] at b
  have both : decode false ≠ decode true := by
    intro same
    cases ha : send (origin (n+1)) <;> cases hb : send (true :: origin n) <;>
      simp [ha, hb, same] at a b <;> simp [a] at b
  cases h0 : decode false <;> cases h1 : decode true
  · exact False.elim (both (h0.trans h1.symm))
  · left
    intro x hx
    rw [← works x hx]
    cases send x <;> simp [h0, h1]
  · right
    intro x hx
    rw [← works x hx]
    cases send x <;> simp [h0, h1]
  · exact False.elim (both (h0.trans h1.symm))

end Edges

#print axioms Edges.adjacent
#print axioms Edges.feasible
#print axioms Edges.base
#print axioms Edges.slice
#print axioms Edges.unique
#print axioms Edges.only_two
#print axioms Edges.distinct
#print axioms Edges.one_bit
