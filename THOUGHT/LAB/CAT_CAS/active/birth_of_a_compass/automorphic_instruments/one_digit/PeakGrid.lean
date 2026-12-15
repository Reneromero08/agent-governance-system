/- Peak sampling and a four-channel impossibility from seven exact lists.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace PeakGrid
open Std Lean.Grind

def hits (keys : List Nat) (rows : List (List Nat)) : Prop :=
  ∀ row ∈ rows, ∃ a ∈ row, a ∈ keys

def test : Nat → List (List Nat) → Bool
  | _, [] => true
  | 0, _ :: _ => false
  | k+1, h :: t => h.any (fun a => test k (t.filter (fun r => !(r.contains a))))

theorem sound (k : Nat) (keys : List Nat) (rows : List (List Nat))
    (small : keys.length ≤ k) (h : hits keys rows) : test k rows = true := by
-- BEGIN_PROOF:sound
  induction k generalizing keys rows with
  | zero =>
    cases rows with
    | nil => rfl
    | cons head rest =>
      obtain ⟨a, _, ha⟩ := h head (by simp)
      have : keys = [] := by simpa using small
      simp [this] at ha
  | succ n ih =>
    cases rows with
    | nil => rfl
    | cons head rest =>
      obtain ⟨a, mem, ha⟩ := h head (by simp)
      simp only [test, List.any_eq_true]
      refine ⟨a, mem, ih (keys.erase a) _ ?_ ?_⟩
      · rw [List.length_erase_of_mem ha]
        omega
      · intro row hr
        obtain ⟨member, absent⟩ := List.mem_filter.mp hr
        obtain ⟨x, hx, key⟩ := h row (by simp [member])
        have ne : x ≠ a := by
          intro eq
          subst x
          simp [hx] at absent
        exact ⟨x, hx, (List.mem_erase_of_ne ne).mpr key⟩
-- END_PROOF:sound

-- Norms 317, 157, 313, 449, 877, 613, 101. The Python replay derives
-- each list from Gaussian integers and verifies agreement with this table.
def seven : List (List Nat) :=
  [[52],[44,88],[4,76,80,84],[28,56,84,112],[16,32,76,92,108,124],
   [4,8,12,100,104,108,112,116,120],[4,28,32,36,60,64,68,92,96,100,120,124,128]]

theorem channels (keys : List Nat) (h : hits keys seven) : 5 ≤ keys.length := by
-- BEGIN_PROOF:channels
  have impossible : test 4 seven = false := by decide
  by_cases small : keys.length ≤ 4
  · have := sound 4 keys seven small h
    rw [impossible] at this
    contradiction
  · omega
-- END_PROOF:channels

variable {R : Type} [CommRing R]

theorem odd (l p n : R) (h : l+n=1) : p*l+p*n=p := by
-- BEGIN_PROOF:odd
  grind
-- END_PROOF:odd

theorem notch (c q : R) (h : (1-c)*q=1) : 1-q+q*c=0 := by
-- BEGIN_PROOF:notch
  grind
-- END_PROOF:notch

theorem tensor (u v x y : R) (h : u*x+v*y=0) (w : R) :
    u*(x*w)+v*(y*w)=0 := by
-- BEGIN_PROOF:tensor
  grind
-- END_PROOF:tensor

theorem gain (x y z w : R) (h : z+w=0) :
    z*(x-y)+w*(0-y)=z*x := by
-- BEGIN_PROOF:gain
  grind
-- END_PROOF:gain

theorem peak (q x err : R) (h : q*q=1) :
    q*(q*x+err)=x+q*err := by
-- BEGIN_PROOF:peak
  grind
-- END_PROOF:peak

theorem scaled (x r e : R) : (x+e)*r-x*r=e*r := by
-- BEGIN_PROOF:scaled
  grind
-- END_PROOF:scaled

theorem pair (a b h d : R) :
    d*((a+h)+(b+h))-d*(a+b)=2*h*d := by
-- BEGIN_PROOF:pair
  grind
-- END_PROOF:pair

theorem cancel (x e : R) : (x+e)-e=(x-e)+e := by
-- BEGIN_PROOF:cancel
  grind
-- END_PROOF:cancel

theorem contrast (u v h : R) : (u+h)-(v+h)=u-v := by
-- BEGIN_PROOF:contrast
  grind
-- END_PROOF:contrast

theorem spread (m r : R) : (m+r)-(m-r)=2*r := by
-- BEGIN_PROOF:spread
  grind
-- END_PROOF:spread

section order
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem blind (m r y t : R) (h : t < r) : m+r-y > t ∨ y-(m-r) > t := by
-- BEGIN_PROOF:blind
  grind
-- END_PROOF:blind

theorem average (terms : List (R × R)) (e : R)
    (h : ∀ z ∈ terms, -(z.1*e) ≤ z.2 ∧ z.2 ≤ z.1*e) :
    -((terms.map Prod.fst).sum*e) ≤ (terms.map Prod.snd).sum ∧
      (terms.map Prod.snd).sum ≤ (terms.map Prod.fst).sum*e := by
-- BEGIN_PROOF:average
  induction terms with
  | nil => simp <;> grind
  | cons a xs ih =>
    have ha := h a (by simp)
    have rest := ih (fun z hz => h z (by simp [hz]))
    simp only [List.map_cons, List.sum_cons]
    grind
-- END_PROOF:average

end order
end PeakGrid
#print axioms PeakGrid.sound
#print axioms PeakGrid.channels
#print axioms PeakGrid.odd
#print axioms PeakGrid.notch
#print axioms PeakGrid.tensor
#print axioms PeakGrid.gain
#print axioms PeakGrid.peak
#print axioms PeakGrid.scaled
#print axioms PeakGrid.pair
#print axioms PeakGrid.cancel
#print axioms PeakGrid.contrast
#print axioms PeakGrid.spread
#print axioms PeakGrid.blind
#print axioms PeakGrid.average
