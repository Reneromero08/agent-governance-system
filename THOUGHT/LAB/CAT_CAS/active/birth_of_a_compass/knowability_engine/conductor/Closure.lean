/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B closure.py --check
-/
import Std
set_option autoImplicit false
namespace Closure

variable {I : Type} [DecidableEq I]

abbrev Wave (I : Type) := List I → I → Int
abbrev Action (I : Type) := I → I → I → Int

def law (ix : List I) (T : Action I) (F : Wave I) : Prop :=
  ∀ i xs k, F (i :: xs) k =
    (ix.map fun j => T i k j * F xs j).sum -
    (if i ∈ xs then F (xs.erase i) k else 0)

def axis (w : I → Int) (F : Wave I) : Prop :=
  ∀ j b, F [j] b = if b = j then w j else 0

theorem scaled (ix : List I) (T : Action I) (F : Wave I) (w : I → Int)
    (h : law ix T F) (a : axis w F)
    (complete : ∀ j, j ∈ ix) (once : ix.Nodup) (i j k : I) :
    T i k j * w j = F [i,j] k + (if i = j then F [] k else 0) := by
-- BEGIN_PROOF:scaled
  have linear : ∀ ys : List I, ys.Nodup →
      (ys.map fun b => T i k b * F [j] b).sum =
      if j ∈ ys then T i k j * w j else 0 := by
    intro ys
    induction ys with
    | nil => simp
    | cons b ys ih =>
      intro hn
      have nd := List.nodup_cons.mp hn
      rw [List.map_cons, List.sum_cons, ih nd.2, a]
      by_cases hb : b = j
      · subst b
        simp [nd.1]
      · simp [hb, Ne.symm hb]
  have eq := h i [j] k
  rw [linear ix once, ite_eq_left (complete j)] at eq
  by_cases e : i = j
  · subst i
    simp at eq ⊢
    omega
  · simp [e] at eq ⊢
    exact eq.symm
-- END_PROOF:scaled

theorem allWords (ix : List I) (T U : Action I) (F G : Wave I) (w : I → Int)
    (complete : ∀ j, j ∈ ix) (once : ix.Nodup) (nz : ∀ j, w j ≠ 0)
    (hf : law ix T F) (hg : law ix U G) (af : axis w F) (ag : axis w G)
    (self : I) (sf : ∀ k, F [self,self] k = 3 * F [] k)
    (sg : ∀ k, G [self,self] k = 3 * G [] k)
    (pairs : ∀ i j, F [i,j] = G [i,j]) :
    ∀ xs, F xs = G xs := by
-- BEGIN_PROOF:allWords
  have unit : F [] = G [] := by
    funext k
    have h := congrFun (pairs self self) k
    rw [sf, sg] at h
    omega
  have same : T = U := by
    funext i k j
    apply Int.eq_of_mul_eq_mul_right (nz j)
    rw [scaled ix T F w hf af complete once, scaled ix U G w hg ag complete once,
        unit, pairs]
  subst U
  suffices ∀ n : Nat, ∀ ys : List I, ys.length ≤ n → F ys = G ys by
    exact fun xs => this xs.length xs (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro ys bound
    have e : ys = [] := List.eq_nil_of_length_eq_zero (by omega)
    rwa [e]
  | succ n ih =>
    intro ys bound
    cases ys with
    | nil => exact unit
    | cons i xs =>
      have le : xs.length ≤ n := Nat.le_of_succ_le_succ bound
      funext k
      rw [hf, hg, ih xs le, ih (xs.erase i) (Nat.le_trans List.length_erase_le le)]
-- END_PROOF:allWords

end Closure
