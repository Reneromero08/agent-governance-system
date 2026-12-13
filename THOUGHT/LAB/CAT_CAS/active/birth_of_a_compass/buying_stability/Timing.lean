/-
An observation of two coordinates specifies an edge. An extra
measurement reveals one endpoint. Histories need no panel IDs.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 12000000
set_option maxRecDepth 8192
namespace Timing

variable {X : Type}
abbrev Pred (X : Type) := X → Prop

def meets (W F : Pred X) := ∃ x, W x ∧ F x
def consistent (W : Pred X) (fs : List (Pred X)) := ∀ F ∈ fs, meets W F

theorem redundant (W K F : Pred X) (contains : ∀ x, K x → W x)
    (overlap : meets K F) : meets W F := by
  obtain ⟨x, hx, hf⟩ := overlap
  exact ⟨x, contains x hx, hf⟩

theorem oneSlot (K : Pred X) (x : X) (fs : List (Pred X)) :
    consistent (fun y => K y ∨ y = x) fs ↔
      ∀ F ∈ fs, ¬meets K F → F x := by
  constructor
  · intro h F mem disjoint
    obtain ⟨y, hy, hit⟩ := h F mem
    rcases hy with known | eq
    · exact False.elim (disjoint ⟨y, known, hit⟩)
    · exact eq ▸ hit
  · intro h F mem
    by_cases overlap : meets K F
    · exact redundant _ K F (fun _ hk => Or.inl hk) overlap
    · exact ⟨x, Or.inr rfl, h F mem overlap⟩

theorem twoRecords (K F G : Pred X) (x : X) (hf : ¬meets K F) (hg : ¬meets K G) :
    consistent (fun y => K y ∨ y = x) [F,G] ↔ (F x ∧ G x) := by
  rw [oneSlot]
  constructor
  · intro h
    exact ⟨h F (by simp) hf, h G (by simp) hg⟩
  · rintro ⟨a, b⟩ p hp _
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with eq | eq
    · exact eq.symm ▸ a
    · exact eq.symm ▸ b

-- For any graph, compare the sets of observable incident edges.
def accepts (W : Pred X) (x y : X) := W x ∨ W y

theorem neighbors (E : X → X → Prop) (symm : ∀ a b, E a b → E b a)
    (W U : Pred X) :
    (∀ a b, E a b → accepts W a b → accepts U a b) ↔
    (∀ a, W a → ¬U a → ∀ b, E a b → U b) := by
  constructor
  · intro h a ha hu b he
    exact Or.resolve_left (h a b he (Or.inl ha)) hu
  · intro h a b he hw
    by_cases ua : U a
    · exact Or.inl ua
    by_cases ub : U b
    · exact Or.inr ub
    rcases hw with ha | hb
    · exact Or.inr (h a ha ua b he)
    · exact Or.inl (h b hb ub a (symm a b he))

def even : List Nat := [0,3,5,6]
def odd : List Nat := [1,2,4,7]
def hard : List (List Nat) := [[1,2,3,7],[1,4,5,7],[2,4,6,7]]
def helps (W : List Nat) := [1,2,4].all W.contains
def endpoints (x i : Nat) := [x, x ^^^ (1 <<< i)]
def count (W : List Nat) (x i : Nat) :=
  ((endpoints x i).filter W.contains).length

theorem opposite : helps even = false ∧ helps odd = true ∧
    hard.all (fun w => !(helps w)) = true := by decide

theorem parity :
    ∀ x : Fin 8, ∀ i : Fin 3, count even x.val i.val = 1 ∧ count odd x.val i.val = 1 := by
  decide +kernel

-- Any odd endpoint leaves the positive odd population possible.
-- For each hard population at most half of the compatible endpoints
-- on every observed edge are outside that positive population.
def outside (W : List Nat) (x i : Nat) :=
  ((endpoints x i).filter fun y => W.contains y && !(odd.contains y)).length

theorem half :
    ∀ x : Fin 8, ∀ i : Fin 3,
      hard.all (fun w => 2 * outside w x.val i.val ≤ count w x.val i.val) = true := by
  decide +kernel

theorem mixture (xs : List (Nat × Nat))
    (h : ∀ p ∈ xs, 2 * p.1 ≤ p.2) :
    2 * (xs.map Prod.fst).sum ≤ (xs.map Prod.snd).sum := by
  induction xs with
  | nil => simp
  | cons p rest ih =>
    have a := h p (by simp)
    have b := ih (fun q hq => h q (by simp [hq]))
    simp only [List.map_cons, List.sum_cons]
    omega

-- An ordinary weak action loses two paths. With fresh origins a
-- scout failure and two protected failures are both possible.
def seen (u : Nat) : Bool := u < 2
def words := List.range 8
def independent :=
  (words.map fun u => (words.filter (fun v => seen u && !(seen v))).length).sum
def reused := (words.filter (fun v => seen v && !(seen v))).length
theorem originControl : independent = 12 ∧ reused = 0 := by decide +kernel

end Timing
#print axioms Timing.redundant
#print axioms Timing.oneSlot
#print axioms Timing.twoRecords
#print axioms Timing.neighbors
#print axioms Timing.opposite
#print axioms Timing.parity
#print axioms Timing.half
#print axioms Timing.mixture
#print axioms Timing.originControl
