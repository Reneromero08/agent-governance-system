/- Prove the shared-support rule and compare it to fractional charging.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassMask
variable {I J : Type}

def Demand (good : List I → Prop) (U : I → Prop) (d : Nat) : Prop :=
  ∀ s, good s → ∃ t : List I, d ≤ t.length ∧ t.Nodup ∧ t ⊆ s ∧ ∀ i ∈ t, U i

theorem leaf (good : List I → Prop) (R : I → Prop)
    (hit : ∀ s, good s → ∃ i ∈ s, R i) : Demand good R 1 := by
-- BEGIN_PROOF:leaf
  intro s ok
  obtain ⟨i,hi,h⟩ := hit s ok
  exact ⟨[i],by simp,by simp,by simp [hi],by simp [h]⟩
-- END_PROOF:leaf

theorem branch (good : List I → Prop) (R V : I → Prop) (U : J → I → Prop) (d : Nat)
    (hit : ∀ s, good s → ∃ i ∈ s, R i)
    (root : ∀ i, R i → V i) (incl : ∀ j i, U j i → V i)
    (cover : ∀ i, R i → ∃ j, ¬ U j i)
    (sub : ∀ j, Demand good (U j) d) : Demand good V (d+1) := by
-- BEGIN_PROOF:branch
  intro s ok
  obtain ⟨i,hi,h⟩ := hit s ok
  obtain ⟨j,miss⟩ := cover i h
  obtain ⟨t,len,uniq,part,inside⟩ := sub j s ok
  refine ⟨i :: t, Nat.succ_le_succ len,
    List.nodup_cons.mpr ⟨fun a => miss (inside i a),uniq⟩, ?_, ?_⟩
  · intro x hx
    rcases List.mem_cons.mp hx with hx | hx
    · exact hx.symm ▸ hi
    · exact part hx
  · intro x hx
    rcases List.mem_cons.mp hx with hx | hx
    · exact hx.symm ▸ root i h
    · exact incl j x (inside x hx)
-- END_PROOF:branch

theorem necessary (good : List I → Prop) (U : I → Prop) (d : Nat)
    (h : Demand good U d) (s : List I) (ok : good s) : d ≤ s.length := by
-- BEGIN_PROOF:necessary
  obtain ⟨t,len,uniq,part,_⟩ := h s ok
  exact Nat.le_trans len (uniq.length_le_of_subset part)
-- END_PROOF:necessary

theorem charge (d : Nat) (s : List I) (h : d ≤ s.length) :
    63*d ≤ s.foldr (fun _ (v : Nat) => 63 + v) 0 := by
-- BEGIN_PROOF:charge
  have eq : s.foldr (fun _ (v : Nat) => 63 + v) 0 = 63*s.length := by
    clear h
    induction s with
    | nil => simp
    | cons _ rest ih => simp only [List.foldr, List.length_cons, ih]; omega
  rw [eq]
  omega
-- END_PROOF:charge

def mass (s : List I) (w : I → Nat) : Nat := s.foldr (fun i n => w i + n) 0

theorem flat (s : List I) (b : Nat) :
    mass s (fun _ => b) = b*s.length := by
-- BEGIN_PROOF:flat
  induction s with
  | nil => simp [mass]
  | cons i t ih =>
    change b + mass t (fun _ => b) = b*(t.length+1)
    rw [ih,Nat.mul_succ,Nat.add_comm]
-- END_PROOF:flat

theorem mono (s : List I) (u v : I → Nat) (h : ∀ i ∈ s, u i ≤ v i) :
    mass s u ≤ mass s v := by
-- BEGIN_PROOF:mono
  induction s with
  | nil => exact Nat.le_refl _
  | cons i t ih =>
    exact Nat.add_le_add (h i (by simp)) (ih (fun j hj => h j (List.mem_cons_of_mem i hj)))
-- END_PROOF:mono

theorem perSite (s : List I) (w : I → Nat) (i : I) (hi : i ∈ s) :
    w i ≤ mass s w := by
-- BEGIN_PROOF:perSite
  induction s with
  | nil => simp at hi
  | cons j t ih =>
    change w i ≤ w j + mass t w
    rcases List.mem_cons.mp hi with hi | hi
    · rw [hi]; omega
    · exact Nat.le_trans (ih hi) (Nat.le_add_left _ _)
-- END_PROOF:perSite

theorem combine (s : List I) (u v : I → Nat) :
    mass s (fun i => u i + v i) = mass s u + mass s v := by
-- BEGIN_PROOF:combine
  induction s with
  | nil => rfl
  | cons j t ih =>
    change u j + v j + mass t (fun i => u i + v i) = (u j + mass t u) + (v j + mass t v)
    rw [ih]
    omega
-- END_PROOF:combine

theorem exchange (s : List I) (r : List J) (A : I → J → Nat) :
    mass s (fun i => mass r (A i)) = mass r (fun j => mass s (fun i => A i j)) := by
-- BEGIN_PROOF:exchange
  induction s with
  | nil =>
    change 0 = mass r (fun _ => 0)
    simp [flat]
  | cons i t ih =>
    change mass r (A i) + mass t (fun k => mass r (A k)) =
      mass r (fun j => A i j + mass t (fun k => A k j))
    rw [combine,ih]
-- END_PROOF:exchange

theorem packing (s : List I) (r : List J) (A : I → J → Nat) (w : J → Nat) (b : Nat)
    (hit : ∀ j ∈ r, ∃ i ∈ s, w j ≤ A i j) (cap : ∀ i ∈ s, mass r (A i) ≤ b) :
    mass r w ≤ b * s.length := by
-- BEGIN_PROOF:packing
  rw [← flat]
  apply Nat.le_trans _ (mono s (fun i => mass r (A i)) _ cap)
  rw [exchange]
  apply mono
  intro j hj
  obtain ⟨i,hi,h⟩ := hit j hj
  exact Nat.le_trans h (perSite s (fun k => A k j) i hi)
-- END_PROOF:packing

theorem strict (b n d total : Nat) (h : total ≤ b*n) (over : b*d < total) :
    d+1 ≤ n := by
-- BEGIN_PROOF:strict
  apply Classical.byContradiction
  intro fail
  have bad := Nat.mul_le_mul_left b (show n ≤ d by omega)
  omega
-- END_PROOF:strict

end CompassMask
#print axioms CompassMask.leaf
#print axioms CompassMask.branch
#print axioms CompassMask.necessary
#print axioms CompassMask.charge
#print axioms CompassMask.flat
#print axioms CompassMask.mono
#print axioms CompassMask.perSite
#print axioms CompassMask.combine
#print axioms CompassMask.exchange
#print axioms CompassMask.packing
#print axioms CompassMask.strict
