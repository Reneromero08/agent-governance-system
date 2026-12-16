/-
FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B forced76.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
-/
import Std
set_option autoImplicit false
namespace Forced76

def PrimeClock (p : Nat) [NeZero p] : Prop :=
  (∀ a b : Fin p, a - b = 0 → a = b) ∧
  (∀ a b : Fin p, a ≠ 0 → ∃ k : Fin p, k*a = b)

theorem clocks : PrimeClock 2 ∧ PrimeClock 3 ∧ PrimeClock 5 ∧ PrimeClock 7 := by
-- BEGIN_PROOF:clocks
  unfold PrimeClock
  decide
-- END_PROOF:clocks

theorem list_set {A : Type} (l : List A) :
    ∃ s : List A, s.Nodup ∧ ∀ a, a ∈ l → a ∈ s := by
-- BEGIN_PROOF:list_set
  induction l with
  | nil => exact ⟨[],by simp,by simp⟩
  | cons x xs ih =>
    obtain ⟨s,hs,cover⟩ := ih
    by_cases h : x ∈ s
    · refine ⟨s,hs,?_⟩
      intro a ha
      rcases List.mem_cons.mp ha with rfl | tail
      · exact h
      · exact cover a tail
    · refine ⟨x::s,List.nodup_cons.mpr ⟨h,hs⟩,?_⟩
      intro a ha
      exact List.mem_cons.mpr ((List.mem_cons.mp ha).imp_right (cover a))
-- END_PROOF:list_set

theorem collision {p : Nat} (D : Fin p × Fin p → Fin p × Fin p)
    (miss : Fin p × Fin p) (omitted : ∀ x, D x ≠ miss) :
    ∃ x y, D x = D y ∧ x ≠ y := by
-- BEGIN_PROOF:collision
  let l := (List.finRange p).flatMap fun a => (List.finRange p).map fun b => (a,b)
  obtain ⟨s,hs,h⟩ := list_set l
  have allmem (x : Fin p × Fin p) : x ∈ s := by
    apply h
    exact List.mem_flatMap.mpr ⟨x.1, List.mem_finRange _,
      List.mem_map.mpr ⟨x.2,List.mem_finRange _,rfl⟩⟩
  apply Classical.byContradiction
  intro neg
  have mapped : (s.map D).Nodup := by
    apply List.pairwise_map.mpr
    exact List.Pairwise.imp (fun {a b} neq eq => neg ⟨a,b,eq,neq⟩) hs
  have ok : miss ∉ s.map D := by
    intro mem
    obtain ⟨x,_,he⟩ := List.mem_map.mp mem
    exact omitted x he
  have big := List.nodup_cons.mpr ⟨ok,mapped⟩
  have bad := big.length_le_of_subset (l₂:=s) (fun {a} _ => allmem a)
  simp at bad
  omega
-- END_PROOF:collision

-- D gives the two differences relative to the challenge. A decoder
-- using only equality factors through D. The image excludes any
-- difference pair that must instead identify the other instrument.
theorem diagonal {p : Nat} [NeZero p] (prime : PrimeClock p)
    (D : Fin p × Fin p → Fin p × Fin p)
    (sub : ∀ x y, D (x.1-y.1,x.2-y.2) = ((D x).1-(D y).1,(D x).2-(D y).2))
    (scale : ∀ (k : Fin p) x, D (k*x.1,k*x.2) = (k*(D x).1,k*(D x).2))
    (decode : Fin p × Fin p → Fin 3) (live rival : Fin 3)
    (distinct : live ≠ rival) (different : live ≠ 2) (other : rival ≠ 2)
    (good : ∀ x, decode (D x) = if x.1 = x.2 then 2 else live)
    (canTell : ∃ z, decode z = rival) :
    ∀ y : Fin p, D (y,y) = (0,0) := by
-- BEGIN_PROOF:diagonal
  obtain ⟨z,hz⟩ := canTell
  have skip (x) : D x ≠ z := by
    intro eq
    have h := good x
    rw [eq,hz] at h
    split at h
    · exact other h
    · exact distinct h.symm
  obtain ⟨u,v,eq,ne⟩ := collision D z skip
  have zero : D (0,0) = (0,0) := by
    simpa only [Fin.sub_self] using sub u u
  have null : D (u.1-v.1,u.2-v.2) = (0,0) := by
    rw [sub,eq,Fin.sub_self,Fin.sub_self]
  have same : u.1-v.1 = u.2-v.2 := by
    have h := good (u.1-v.1,u.2-v.2)
    rw [null,← zero,good] at h
    change (if (0 : Fin p) = 0 then (2 : Fin 3) else live) =
      (if u.1-v.1 = u.2-v.2 then 2 else live) at h
    rw [ite_eq_left rfl] at h
    split at h
    · assumption
    · exact False.elim (different h.symm)
  have nz : u.1-v.1 ≠ 0 := by
    intro h
    exact ne (Prod.ext (prime.1 _ _ h) (prime.1 _ _ (same.symm.trans h)))
  intro y
  obtain ⟨k,hk⟩ := prime.2 _ y nz
  have h := scale k (u.1-v.1,u.2-v.2)
  rw [null] at h
  simpa only [← same,hk,Fin.mul_zero] using h
-- END_PROOF:diagonal

theorem lift (z : Int) (lo : -30 ≤ z) (hi : z ≤ 30)
    (a : z % 2 = 1) (b : z % 3 = 1) (c : z % 5 = 1) (d : z % 7 = 1) :
    z = 1 := by
-- BEGIN_PROOF:lift
  omega
-- END_PROOF:lift

#print axioms clocks
#print axioms list_set
#print axioms collision
#print axioms diagonal
#print axioms lift
end Forced76
