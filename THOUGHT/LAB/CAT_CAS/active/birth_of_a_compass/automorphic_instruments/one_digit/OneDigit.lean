/-
Optimal one-coordinate messages under independent bounded errors.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace OneDigit

theorem collision (n : Nat) (f : Fin (n+1) → Fin n) :
    ∃ i j, i.val < j.val ∧ f i = f j := by
-- BEGIN_PROOF:collision
  apply Classical.byContradiction
  intro bad
  have inj : ∀ a b, f a = f b → a = b := by
    intro a b h
    apply Fin.ext
    by_cases lt : a.val < b.val
    · exact False.elim (bad ⟨a,b,lt,h⟩)
    by_cases gt : b.val < a.val
    · exact False.elim (bad ⟨b,a,gt,h.symm⟩)
    omega
  have nd : ((List.finRange (n+1)).map f).Nodup := by
    unfold List.Nodup
    apply List.pairwise_map.mpr
    exact List.Pairwise.imp (R := fun a b : Fin (n+1) => a ≠ b)
      (fun {a b} h e => h (inj a b e)) (List.nodup_finRange _)
  have bound := nd.length_le_of_subset
    (show (List.finRange (n+1)).map f ⊆ List.finRange n from
      fun {x} _ => List.mem_finRange x)
  simp only [List.length_map, List.length_finRange] at bound
  omega
-- END_PROOF:collision

def Near (z estimate e : Rat) : Prop := -e ≤ z-estimate ∧ z-estimate ≤ e

def grid (n : Nat) (h : Rat) (i : Fin (n+1)) := 2 * i.val * h - n*h

theorem inBox (n : Nat) (h : Rat) (hh : 0 ≤ h) (i : Fin (n+1)) :
    -(n*h) ≤ grid n h i ∧ grid n h i ≤ n*h := by
-- BEGIN_PROOF:inBox
  have a := Rat.mul_nonneg (Rat.natCast_nonneg (a := i.val)) hh
  have b := Rat.mul_le_mul_of_nonneg_right
    (Rat.natCast_le_natCast.mpr (show i.val ≤ n by omega)) hh
  unfold grid
  grind
-- END_PROOF:inBox

theorem lower (n : Nat) (h b e : Rat) (hh : 0 ≤ h) (hb : 0 ≤ b)
    (ask : Rat → Fin n) (read : Fin n → Rat)
    (correct : ∀ x z : Rat, -(n*h) ≤ x → x ≤ n*h → -b ≤ z → z ≤ b →
      Near (x+z) (read (ask x)) e) : b+h ≤ e := by
-- BEGIN_PROOF:lower
  obtain ⟨i,j,lt,same⟩ := collision n (fun k => ask (grid n h k))
  have c := Rat.natCast_le_natCast.mpr (show i.val+1 ≤ j.val by omega)
  rw [Rat.natCast_add] at c
  have one : ((1 : Nat) : Rat) = 1 := by decide
  rw [one] at c
  have sep := Rat.mul_le_mul_of_nonneg_right c hh
  have gap : grid n h i + 2*h ≤ grid n h j := by
    unfold grid
    grind
  have lo := correct (grid n h i) (-b) (inBox n h hh i).1 (inBox n h hh i).2
    (by grind) (by grind)
  have hi := correct (grid n h j) b (inBox n h hh j).1 (inBox n h hh j).2
    (by grind) (by grind)
  change ask (grid n h i) = ask (grid n h j) at same
  rw [same] at lo
  unfold Near at *
  grind
-- END_PROOF:lower

theorem cover (n : Nat) (s h x : Rat) (_hh : 0 ≤ h) (hn : 0 < n)
    (lo : s ≤ x) (hi : x ≤ s+2*n*h) :
    ∃ i : Fin n, Near x (s+2*i.val*h+h) h := by
-- BEGIN_PROOF:cover
  induction n with
  | zero => omega
  | succ n ih =>
    rw [Rat.natCast_add, show ((1 : Nat) : Rat) = 1 by decide] at hi
    by_cases left : x ≤ s+2*n*h ∧ 0 < n
    · obtain ⟨i,ok⟩ := ih left.2 left.1
      exact ⟨i.castSucc, ok⟩
    · refine ⟨Fin.last n, ?_⟩
      have low : s+2*n*h ≤ x := by
        by_cases pos : 0 < n
        · grind
        · have z : (n : Rat) = 0 := by rw [show n = 0 by omega]; decide
          rw [z, Rat.mul_zero, Rat.zero_mul, Rat.add_zero]
          exact lo
      change Near x (s+2*n*h+h) h
      unfold Near
      grind
-- END_PROOF:cover

theorem upper (n : Nat) (h b : Rat) (hh : 0 ≤ h) (hn : 0 < n) :
    ∃ ask : Rat → Fin n, ∃ read : Fin n → Rat,
      ∀ x z : Rat, -(n*h) ≤ x → x ≤ n*h → -b ≤ z → z ≤ b →
        Near (x+z) (read (ask x)) (b+h) := by
-- BEGIN_PROOF:upper
  let read : Fin n → Rat := fun i => -(n*h)+2*i.val*h+h
  have good (x : Rat) : ∃ i : Fin n, -(n*h) ≤ x → x ≤ n*h → Near x (read i) h := by
    by_cases hit : -(n*h) ≤ x ∧ x ≤ n*h
    · obtain ⟨i,v⟩ := cover n (-(n*h)) h x hh hn hit.1 (by grind)
      exact ⟨i, fun _ _ => v⟩
    · exact ⟨⟨0,hn⟩, fun l r => False.elim (hit ⟨l,r⟩)⟩
  refine ⟨fun x => Classical.choose (good x), read, ?_⟩
  intro x z hl hr zl zr
  have close := Classical.choose_spec (good x) hl hr
  unfold Near at *
  grind
-- END_PROOF:upper

theorem choice (a d rest : Rat) :
    (rest+d+a/10 ≤ rest+a+d/10) ↔ d ≤ a := by
-- BEGIN_PROOF:choice
  grind
-- END_PROOF:choice

theorem cancellation (u v e : Rat) (_hu : 0 < u) (hv : u < v)
    (small : -u < v+e ∧ v+e < u) :
    (u+v/10 < v+u/10) ∧
    (v+e+u/10 < u+(v+e)/10) ∧ (-(v+e)+u/10 < u+(-(v+e))/10) := by
-- BEGIN_PROOF:cancellation
  grind
-- END_PROOF:cancellation
end OneDigit
#print axioms OneDigit.collision
#print axioms OneDigit.lower
#print axioms OneDigit.upper
#print axioms OneDigit.choice
#print axioms OneDigit.cancellation
