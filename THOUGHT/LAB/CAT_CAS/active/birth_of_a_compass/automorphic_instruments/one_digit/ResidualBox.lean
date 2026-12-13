/- A weighted test for imperfect left inverses over finite rational systems.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace ResidualBox

variable {I : Type}
def mass (a y : I → Rat) : List I → Rat
  | [] => 0
  | i :: xs => a i * y i + mass a y xs

theorem peak (xs : List I) (r : I → Rat) (i : I) (hi : i ∈ xs) :
    ∃ j ∈ xs, ∀ k ∈ xs, r k ≤ r j := by
-- BEGIN_PROOF:peak
  induction xs generalizing i with
  | nil => simp at hi
  | cons m xs ih =>
    by_cases h : ∃ t, t ∈ xs
    · obtain ⟨t,ht⟩ := h
      obtain ⟨j,hj,mx⟩ := ih t ht
      by_cases le : r m ≤ r j
      · refine ⟨j,List.mem_cons_of_mem m hj,?_⟩
        intro k hk
        rcases List.mem_cons.mp hk with eq | mem
        · exact eq.symm ▸ le
        · exact mx k mem
      · refine ⟨m,List.mem_cons_self,?_⟩
        intro k hk
        rcases List.mem_cons.mp hk with eq | mem
        · grind
        · have u := mx k mem
          grind
    · refine ⟨m,List.mem_cons_self,?_⟩
      intro k hk
      rcases List.mem_cons.mp hk with eq | mem
      · grind
      · exact (h ⟨k,mem⟩).elim
-- END_PROOF:peak

theorem scaled (xs : List I) (a y d : I → Rat) (t : Rat)
    (pos : ∀ i ∈ xs, 0 ≤ a i) (le : ∀ i ∈ xs, y i ≤ t*d i) :
    mass a y xs ≤ t * mass a d xs := by
-- BEGIN_PROOF:scaled
  induction xs with
  | nil => simp [mass]
  | cons i xs ih =>
    have tail := ih (fun j h => pos j (List.mem_cons_of_mem i h))
      (fun j h => le j (List.mem_cons_of_mem i h))
    have top := Rat.mul_le_mul_of_nonneg_left (le i List.mem_cons_self) (pos i List.mem_cons_self)
    simp only [mass]
    grind
-- END_PROOF:scaled

-- The signed identity is delta = B b + B error + (I - B J) delta.
-- Assume the componentwise triangle bound y <= d + E y on its magnitudes.
theorem close (xs : List I) (y d : I → Rat) (E : I → I → Rat) (r : Rat)
    (radius : ∀ i ∈ xs, 0 < d i)
    (magnitude : ∀ i ∈ xs, 0 ≤ y i)
    (pos : ∀ i ∈ xs, ∀ j ∈ xs, 0 ≤ E i j)
    (defect : ∀ i ∈ xs, mass (E i) d xs ≤ r*d i)
    (admitted : ∀ i ∈ xs, y i ≤ d i + mass (E i) y xs)
    (small : r < 1) (i : I) (hi : i ∈ xs) :
    (1-r)*y i ≤ d i := by
-- BEGIN_PROOF:close
  obtain ⟨j,hj,top⟩ := peak xs (fun k => y k / d k) i hi
  let t := y j / d j
  have eq (k : I) (hk : k ∈ xs) : y k / d k * d k = y k :=
    Rat.div_mul_cancel (by have := radius k hk; grind)
  have scaledAll (k : I) (hk : k ∈ xs) : y k ≤ t*d k := by
    calc
      y k = y k / d k * d k := (eq k hk).symm
      _ ≤ t * d k := Rat.mul_le_mul_of_nonneg_right (top k hk) (by have := radius k hk; grind)
  have atPeak : t * d j = y j := eq j hj
  have dj := radius j hj
  have tp : 0 ≤ t := by
    apply Classical.byContradiction
    intro neg
    have h := Rat.mul_pos (show 0 < -t by grind) dj
    have := magnitude j hj
    grind
  have row := scaled xs (E j) y d t (pos j hj) scaledAll
  have est := Rat.mul_le_mul_of_nonneg_left (defect j hj) tp
  have cap := admitted j hj
  have ok : (1-r)*t ≤ 1 := by
    apply Classical.byContradiction
    intro bad
    have h := Rat.mul_pos (show 0 < (1-r)*t-1 by grind) dj
    grind
  have a := Rat.mul_le_mul_of_nonneg_left (scaledAll i hi) (show 0 ≤ 1-r by grind)
  have b := Rat.mul_le_mul_of_nonneg_right ok (show 0 ≤ d i by have := radius i hi; grind)
  grind
-- END_PROOF:close

theorem accept (e d r cutoff : Rat) (small : r < 1)
    (bound : (1-r)*e ≤ d) (test : d ≤ (1-r)*cutoff) : e ≤ cutoff := by
-- BEGIN_PROOF:accept
  apply Classical.byContradiction
  intro bad
  have p := Rat.mul_pos (show 0 < 1-r by grind) (show 0 < e-cutoff by grind)
  grind
-- END_PROOF:accept

end ResidualBox
#print axioms ResidualBox.peak
#print axioms ResidualBox.scaled
#print axioms ResidualBox.close
#print axioms ResidualBox.accept
