/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B opening.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
A minimal installation cannot spend its first reply on an exterior split alone.
-/
import CommonAction
set_option autoImplicit false

namespace Placement
open CommonAction Resolution FaultDepth

def apart (M : GoalSet) := ∀ p a, p < 31 → M p a → M (p+32) a → False

theorem pairCost {M : GoalSet} {v c : Profile} (win : Solves M v c) (different : apart M)
    (p : Nat) (hp : p < 31) (a : 0 < v p) (b : 0 < v (p+32)) :
    v p + v (p+32) ≤ c p + 1 := by
  let u : Profile := fun x => if x = p ∨ x = p+32 then v x else 0
  have exactOn : Can u c := CommonAction.restrict win u (by intro x; unfold u; split <;> omega) (by
    intro x y cmd hx hy mx my
    have loc (z : Nat) (h : 0 < u z) : z = p ∨ z = p+32 := by
      unfold u at h
      split at h <;> omega
    rcases loc x hx with rfl|rfl <;> rcases loc y hy with rfl|rfl
    · rfl
    · exact False.elim (different _ _ hp mx my)
    · exact False.elim (different _ _ hp my mx)
    · rfl)
  simpa [u] using pairDemand exactOn p hp (by simpa [u] using a) (by simpa [u] using b)

-- One spare copy in each hard quartet and none elsewhere.
def fitted (M : GoalSet) (f : Nat) (c : Profile) :=
  ∀ p, p < 31 → c p ≤ 2*f+1 ∨
    (p%16 < 15 ∧ hard M (p%16) ∧ c (p%16) + c (p%16+16) ≤ 2*(2*f+1)+1)

theorem firstSplit {M : GoalSet} {c : Profile} {f p code : Nat}
    (different : apart M) (stock : fitted M f c) (hp : p < 31)
    (both : ∀ b, Solves M (update (initial f) p code b) (debit c p)) :
    ∃ x, x < 64 ∧ x%32 < 31 ∧ x%16 = p%16 ∧ report x p code ≠ report p p code := by
  apply Classical.byContradiction
  intro no
  let v := update (initial f) p code (report p p code)
  let d := debit c p
  have win : Solves M v d := both _
  have clean (x : Nat) (hx : x < 64) (ok : x%32 < 31) (same : x%16 = p%16) :
      v x = f+1 := by
    have eq : report x p code = report p p code := Classical.byContradiction
      (fun ne => no ⟨x,hx,ok,same,ne⟩)
    simp [v,update,initial,eq,hx,ok]
  have still (q : Nat) (hq : q < 31) (same : q%16 = p%16) : 2*f+1 ≤ d q := by
    have a := clean q (by omega) (by omega) same
    have b := clean (q+32) (by omega) (by omega) (by omega)
    have bound := pairCost win different q hq (by omega) (by omega)
    omega
  have cost := still p hp rfl
  have paid : d p = c p - 1 := by simp [d,debit]
  rcases stock p hp with small | ⟨hi, disjoint, cap⟩
  · omega
  let i := p%16
  let u : Profile := fun x => if x < 64 ∧ x%16 = i then v x else 0
  have exactOn : Can u d := CommonAction.restrict win u (by intro x; unfold u; split <;> omega) (by
    intro x y cmd hx hy mx my
    unfold u i at hx hy
    apply disjoint x y cmd <;> split at hx <;> split at hy <;> omega)
  have live (x : Nat) (hx : x < 64) (same : x%16 = i) : u x = f+1 := by
    rw [show u x = v x by simp [u,hx,same]]
    exact clean x hx (by unfold i at same; omega) same
  have a := live i (by unfold i; omega) (by unfold i; omega)
  have b := live (i+32) (by unfold i; omega) (by unfold i; omega)
  have e := live (i+16) (by unfold i; omega) (by unfold i; omega)
  have g := live (i+16+32) (by unfold i; omega) (by unfold i; omega)
  have dl := still i (by unfold i; omega) (by unfold i; omega)
  have dr := still (i+16) (by unfold i; omega) (by unfold i; omega)
  have low : d i + d (i+16) ≤ 2*(2*f+1) := by
    change c i + c (i+16) ≤ 2*(2*f+1)+1 at cap
    have cases : i = p ∨ i+16 = p := by unfold i; omega
    rcases cases with l|r
    · have other : d (i+16) = c (i+16) := by simp [d,debit,show i+16 ≠ p by omega]
      rw [← l] at paid cost
      omega
    · have other : d i = c i := by simp [d,debit,show i ≠ p by omega]
      rw [← r] at paid cost
      omega
  exact neighbors exactOn i hi (by omega) (by omega)

-- Two first answers can be witnessed by two different commands.
theorem distinctReps (action : Nat → Nat) (p code x : Nat)
    (different : action p ≠ action (p+32)) (split : report x p code ≠ report p p code) :
    ∃ y z, (y = p ∨ y = p+32) ∧ (z = p ∨ z = x) ∧
      action y ≠ action z ∧ report y p code ≠ report z p code := by
  by_cases h : action p = action x
  · by_cases equal : report (p+32) p code = report p p code
    · exact ⟨p+32,x,Or.inr rfl,Or.inr rfl,h ▸ Ne.symm different,equal.symm ▸ Ne.symm split⟩
    · exact ⟨p+32,p,Or.inr rfl,Or.inl rfl,Ne.symm different,equal⟩
  · exact ⟨p,x,Or.inl rfl,Or.inr rfl,h,Ne.symm split⟩

#print axioms pairCost
#print axioms firstSplit
#print axioms distinctReps

end Placement
