/-
FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B tide_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing a paid departure from one-job optimality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Tide

abbrev SetOf (I : Type) := I → Prop
variable {I : Type}
def sub (x y : SetOf I) := ∀ i, x i → y i
def legal (f : SetOf I → SetOf I) :=
  (∀ x, sub x (f x)) ∧ ∀ x y, sub x y → sub (f x) (f y)
def hide (f : SetOf I → SetOf I) (a : SetOf I) (w : I) (x : SetOf I) :=
  fun i => f x i ∧ (sub x a → i ≠ w)

theorem valid (f : SetOf I → SetOf I) (a : SetOf I) (w : I)
    (h : legal f) (outside : ¬ a w) : legal (hide f a w) := by
-- BEGIN_PROOF:valid
  constructor
  · intro x i xi
    exact ⟨h.1 x i xi, fun xa p => outside (p ▸ xa i xi)⟩
  · intro x y xy i v
    exact ⟨h.2 x y xy i v.1, fun ya => v.2 (fun j m => ya j (xy j m))⟩
-- END_PROOF:valid

theorem support (f : SetOf I → SetOf I) (a x : SetOf I) (w : I) :
    hide f a w x ≠ f x ↔ sub x a ∧ f x w := by
-- BEGIN_PROOF:support
  constructor
  · intro ne
    apply Classical.byContradiction
    intro bad
    apply ne
    funext i
    apply propext
    refine ⟨fun m => m.1, fun m => ⟨m,?_⟩⟩
    intro xa eq
    exact bad ⟨xa,eq ▸ m⟩
  · intro both eq
    have lost : hide f a w x w := by rw [eq]; exact both.2
    exact lost.2 both.1 rfl
-- END_PROOF:support

theorem differentLayers (a b x : SetOf I) (i j : I)
    (later : ¬ a j) (first : sub x a ∧ x i) :
    ¬ (sub x b ∧ x j) := by
-- BEGIN_PROOF:differentLayers
  intro second
  exact later (first.1 j second.2)
-- END_PROOF:differentLayers

theorem singleGap (f : SetOf I → SetOf I) (v w : Nat → I)
    (collision : ∀ i j, i < j → ∀ x, x (v i) → x (v j) → f x (w (i+1)))
    (i j : Nat) (lt : i < j) (x : SetOf I)
    (gap : x (v i) ∧ ¬ f x (w (i+1))) :
    ¬ x (v j) := by
-- BEGIN_PROOF:singleGap
  intro h
  exact gap.2 (collision i j lt x gap.1 h)
-- END_PROOF:singleGap

-- Each indistinguishable alternative that would falsify the claim
-- must be hit on the actual transcript, even under adaptive probes.
theorem auditPrice {X Y : Type} (actual : X → Y) (rivals : List (X → Y))
    (paid : List X) (saves : (X → Y) → Nat) (k : Nat)
    (cheap : ∀ f ∈ rivals, saves f < k)
    (apart : rivals.Pairwise (fun a b => ∀ x, a x ≠ actual x → b x = actual x))
    (cert : ∀ f ∈ rivals, (∀ x ∈ paid, f x = actual x) → k ≤ saves f) :
    rivals.length ≤ paid.length := by
-- BEGIN_PROOF:auditPrice
  classical
  induction rivals generalizing paid with
  | nil => simp
  | cons a rest ih =>
    have hit : ¬ ∀ x ∈ paid, a x = actual x := by
      intro all
      exact Nat.not_le.mpr (cheap a (by simp)) (cert a (by simp) all)
    have witness : ∃ x ∈ paid, a x ≠ actual x := by
      apply Classical.byContradiction
      intro none
      apply hit
      intro x h
      exact Classical.byContradiction (fun ne => none ⟨x,h,ne⟩)
    obtain ⟨x,hx,ax⟩ := witness
    obtain ⟨left,right⟩ := List.pairwise_cons.mp apart
    have bound := ih (paid.erase x) (fun b hb => cheap b (by simp [hb])) right (by
      intro b hb all
      apply cert b (by simp [hb])
      intro y hy
      by_cases eq : y = x
      · subst y
        exact left b hb x ax
      · exact all y ((List.mem_erase_of_ne eq).mpr hy))
    rw [List.length_erase_of_mem hx] at bound
    have pos := List.length_pos_of_mem hx
    simp only [List.length_cons]
    omega
-- END_PROOF:auditPrice

end Tide
#print axioms Tide.valid
#print axioms Tide.support
#print axioms Tide.differentLayers
#print axioms Tide.singleGap
#print axioms Tide.auditPrice
