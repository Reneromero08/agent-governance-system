/-
Finite-horizon fair binary observations. States may include the full
paid history and all unresolved row demands. Widening the available
future columns can only increase the optimal count of winning answers.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
-/
import Std
set_option autoImplicit false
namespace Relax

variable {S A : Type}

def high (f : A → Nat) : List A → Nat
  | [] => 0
  | a :: tail => Nat.max (f a) (high f tail)

theorem member (f : A → Nat) (a : A) (menu : List A) (h : a ∈ menu) :
    f a ≤ high f menu := by
  induction menu with
  | nil => simp at h
  | cons b tail ih =>
    rcases List.mem_cons.mp h with h | h
    · rw [h, high]
      exact Nat.le_max_left _ _
    · rw [high]
      exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

theorem upper (f : A → Nat) (menu : List A) (v : Nat)
    (h : ∀ a ∈ menu, f a ≤ v) : high f menu ≤ v := by
  induction menu with
  | nil => exact Nat.zero_le _
  | cons b tail ih =>
    rw [high]
    exact Nat.max_le.mpr ⟨h b (by simp), ih fun a ha => h a (by simp [ha])⟩

variable (step : S → A → Bool → S) (goal : S → Bool)
abbrev Menu (S A : Type) := Nat → S → List A
abbrev Rule (S A : Type) := Nat → S → A

def value (menus : Menu S A) : Nat → S → Nat
  | 0, s => if goal s then 1 else 0
  | n+1, s => high (fun a =>
      value menus n (step s a false) + value menus n (step s a true)) (menus (n+1) s)

def play (q : Rule S A) : Nat → S → Nat
  | 0, s => if goal s then 1 else 0
  | n+1, s =>
    play q n (step s (q (n+1) s) false) + play q n (step s (q (n+1) s) true)

theorem policy_bound (m : Menu S A) (q : Rule S A)
    (legal : ∀ n s, q (n+1) s ∈ m (n+1) s) (n : Nat) (s : S) :
    play step goal q n s ≤ value step goal m n s := by
  induction n generalizing s with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    rw [play, value]
    exact Nat.le_trans (Nat.add_le_add (ih _) (ih _))
      (member (fun a => value step goal m n (step s a false) +
                         value step goal m n (step s a true)) _ _ (legal n s))

theorem relax (small large : Menu S A)
    (inc : ∀ n s a, a ∈ small (n+1) s → a ∈ large (n+1) s) (n : Nat) (s : S) :
    value step goal small n s ≤ value step goal large n s := by
  induction n generalizing s with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    rw [value, value]
    apply upper
    intro a ha
    exact Nat.le_trans (Nat.add_le_add (ih _) (ih _))
      (member (fun b => value step goal large n (step s b false) +
                         value step goal large n (step s b true)) _ _ (inc n s a ha))

theorem certificate (small large : Menu S A) (q : Rule S A)
    (legal : ∀ n s, q (n+1) s ∈ small (n+1) s)
    (inc : ∀ n s a, a ∈ small (n+1) s → a ∈ large (n+1) s) (n : Nat) (s : S)
    (tight : play step goal q n s = value step goal large n s) :
    play step goal q n s = value step goal small n s :=
  Nat.le_antisymm (policy_bound step goal small q legal n s)
    (Nat.le_trans (relax step goal small large inc n s) (Nat.le_of_eq tight.symm))

end Relax

#print axioms Relax.member
#print axioms Relax.upper
#print axioms Relax.policy_bound
#print axioms Relax.relax
#print axioms Relax.certificate
