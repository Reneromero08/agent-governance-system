/-
FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
-/
import Std
set_option autoImplicit false
namespace Phase74

theorem contact_gap (a b g h i j r c : Int) :
    a + g*(i+r+c) - (b + h*(j+r+c)) =
      (g-h)*r + (a-b + g*i-h*j + (g-h)*c) := by
-- BEGIN_PROOF:contact_gap
  grind
-- END_PROOF:contact_gap

theorem hardest (p t : Nat → Nat) (r : Nat) (xs : List Nat)
    (chain : ∀ i j, p i ∣ p j ∨ p j ∣ p i) :
    ∃ m : Nat, (m=1 ∨ ∃ i ∈ xs, m=p i ∧ r%p i=t i) ∧
                ∀ i ∈ xs, r%p i=t i → p i ∣ m := by
-- BEGIN_PROOF:hardest
  induction xs with
  | nil => exact ⟨1, Or.inl rfl, by simp⟩
  | cons a xs ih =>
    obtain ⟨m,src,all⟩ := ih
    have old : m=1 ∨ ∃ i ∈ a::xs, m=p i ∧ r%p i=t i := by
      rcases src with h|⟨i,mem,hi⟩
      · exact Or.inl h
      · exact Or.inr ⟨i,List.mem_cons_of_mem a mem,hi⟩
    by_cases ha : r%p a=t a
    · by_cases hm : p a ∣ m
      · refine ⟨m,old,?_⟩
        intro i mem h
        rcases List.mem_cons.mp mem with rfl|rest
        · exact hm
        · exact all i rest h
      · have dm : m ∣ p a := by
          rcases src with rfl|⟨i,_,rfl,_⟩
          · exact Nat.one_dvd _
          · exact (chain a i).resolve_left hm
        refine ⟨p a,Or.inr ⟨a,by simp,rfl,ha⟩,?_⟩
        intro i mem h
        rcases List.mem_cons.mp mem with rfl|rest
        · exact Nat.dvd_refl _
        · exact Nat.dvd_trans (all i rest h) dm
    · refine ⟨m,old,?_⟩
      intro i mem h
      rcases List.mem_cons.mp mem with rfl|rest
      · contradiction
      · exact all i rest h
-- END_PROOF:hardest

theorem representative (p t : Nat → Nat) (r : Nat) (xs : List Nat)
    (chain : ∀ i j, p i ∣ p j ∨ p j ∣ p i) :
    ∃ k : Nat, (k=0 ∨ ∃ i ∈ xs, k=t i) ∧
      ∀ i ∈ xs, r%p i=t i → k%p i=t i := by
-- BEGIN_PROOF:representative
  obtain ⟨m,src,all⟩ := hardest p t r xs chain
  refine ⟨r%m,?_,?_⟩
  · rcases src with rfl|⟨i,mem,rfl,h⟩
    · exact Or.inl (Nat.mod_one _)
    · exact Or.inr ⟨i,mem,h⟩
  · intro i mem h
    exact (Nat.mod_mod_of_dvd r (all i mem h)).trans h
-- END_PROOF:representative

theorem compatible_meeting (a b r s t : Nat)
    (ha : r%a=s) (hb : r%b=t) :
    (r%a.lcm b)%a=s ∧ (r%a.lcm b)%b=t := by
-- BEGIN_PROOF:compatible_meeting
  exact ⟨(Nat.mod_mod_of_dvd r (Nat.dvd_lcm_left a b)).trans ha,
         (Nat.mod_mod_of_dvd r (Nat.dvd_lcm_right a b)).trans hb⟩
-- END_PROOF:compatible_meeting

theorem fewer_hits (atRep atPhase : Nat → Bool) (w : List Nat) (quota : Nat)
    (incl : ∀ i ∈ w, atRep i = true → atPhase i = true)
    (lost : w.countP atPhase < quota) : w.countP atRep < quota := by
-- BEGIN_PROOF:fewer_hits
  exact Nat.lt_of_le_of_lt (List.countP_mono_left incl) lost
-- END_PROOF:fewer_hits

theorem transfer (valid allowed : Nat → Prop) :
    (∀ i, ¬ allowed i → ¬ valid i) ↔ (∀ i, valid i → allowed i) := by
-- BEGIN_PROOF:transfer
  classical
  constructor
  · intro h i v
    exact Classical.byContradiction (fun a => h i a v)
  · intro h i a v
    exact a (h i v)
-- END_PROOF:transfer

#print axioms contact_gap
#print axioms hardest
#print axioms representative
#print axioms compatible_meeting
#print axioms fewer_hits
#print axioms transfer
end Phase74
