/-
FRAME: readout
OFF-FRAME: reconstructing past populations after an irreversible handoff
CARRIER: catalytic_tape
REPRO: python3 -B estuary_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating and transferring relations between observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite populations of anonymous junctions, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Estuary

-- a,b positions exclusive to two consecutive masks and c shared.
theorem overlap (a b c u v : Int) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) :
    (∃ t : Int, 0 ≤ t ∧ t ≤ c ∧ 0 ≤ u-t ∧ u-t ≤ a ∧ 0 ≤ v-t ∧ v-t ≤ b) ↔
    0 ≤ u ∧ u ≤ c+a ∧ 0 ≤ v ∧ v ≤ c+b ∧ -b ≤ u-v ∧ u-v ≤ a := by
-- BEGIN_PROOF:overlap
  constructor
  · rintro ⟨t,h⟩
    omega
  · intro h
    exact ⟨max 0 (max (u-a) (v-b)),by omega⟩
-- END_PROOF:overlap

-- Eliminating the discarded bank, before redundant bounds are clipped.
theorem plus (s z l u a b r k : Int) (hl : l ≤ u) (ha : a ≤ b) (hr : r ≤ k) :
    (∃ t : Int, l ≤ t ∧ t ≤ u ∧ a ≤ s+t ∧ s+t ≤ b ∧ r ≤ t+z ∧ t+z ≤ k) ↔
    a-u ≤ s ∧ s ≤ b-l ∧ r-u ≤ z ∧ z ≤ k-l ∧ a-k ≤ s-z ∧ s-z ≤ b-r := by
-- BEGIN_PROOF:plus
  constructor
  · rintro ⟨t,h⟩
    omega
  · intro h
    exact ⟨max l (max (a-s) (r-z)),by omega⟩
-- END_PROOF:plus

theorem minus (s z l u a b r k : Int) (hl : l ≤ u) (ha : a ≤ b) (hr : r ≤ k) :
    (∃ t : Int, l ≤ t ∧ t ≤ u ∧ a ≤ s-t ∧ s-t ≤ b ∧ r ≤ t+z ∧ t+z ≤ k) ↔
    a+l ≤ s ∧ s ≤ b+u ∧ r-u ≤ z ∧ z ≤ k-l ∧ a+r ≤ s+z ∧ s+z ≤ b+k := by
-- BEGIN_PROOF:minus
  constructor
  · rintro ⟨t,h⟩
    omega
  · intro h
    exact ⟨max l (max (s-b) (r-z)),by omega⟩
-- END_PROOF:minus

-- A single running offset can undo each matched handoff.
theorem flip (x y z a b : Int) (before : x+y=a) (reply : y+z=b) :
    x-z=a-b := by
-- BEGIN_PROOF:flip
  omega
-- END_PROOF:flip

theorem flipBack (x y z a b : Int) (before : x-y=a) (reply : y+z=b) :
    x+z=a+b := by
-- BEGIN_PROOF:flipBack
  omega
-- END_PROOF:flipBack

-- A partial word with u ones among j fixed positions is extendible
-- to either of two adjacent sums on 2w positions, up to j=w-1.
theorem twins (w j u : Nat) (short : j < w) (ok : u ≤ j) :
    (∃ v, v ≤ 2*w-j ∧ u+v=w) ∧ (∃ v, v ≤ 2*w-j ∧ u+v=w-1) := by
-- BEGIN_PROOF:twins
  exact ⟨⟨w-u,by omega⟩,⟨w-1-u,by omega⟩⟩
-- END_PROOF:twins

end Estuary
#print axioms Estuary.overlap
#print axioms Estuary.plus
#print axioms Estuary.minus
#print axioms Estuary.flip
#print axioms Estuary.flipBack
#print axioms Estuary.twins
