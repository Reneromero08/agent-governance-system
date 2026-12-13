/- Two overlapping pairs and a failed triple force three distinct messages.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh colors212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace ThreeReplies
variable {I J K M : Type}

-- The reader knows its packet and the reply, but not the hidden length.
def Works (e : I → J → K → Prop) (f : K → M) : Prop :=
  ∀ i m, ∃ j, ∀ k, f k = m → e i j k

def Clash (e : I → J → K → Prop) (i : I) (x y : K) : Prop :=
  ∀ j, ¬ (e i j x ∧ e i j y)

def Triple (e : I → J → K → Prop) (i : I) (x y z : K) : Prop :=
  ∀ j, ¬ (e i j x ∧ e i j y ∧ e i j z)

theorem separate {e : I → J → K → Prop} {f : K → M} (w : Works e f)
    {i : I} {x y : K} (h : Clash e i x y) : f x ≠ f y := by
-- BEGIN_PROOF:separate
  intro same
  obtain ⟨j,ok⟩ := w i (f y)
  exact h j ⟨ok x same,ok y rfl⟩
-- END_PROOF:separate

-- If x and y differ then their common neighbour supplies a third reply.
-- If x and y agree, the last triple forces y and z to differ instead.
theorem three {e : I → J → K → Prop} {f : K → M} (w : Works e f)
    {i h p q t : I} {x y z a b : K}
    (ax : Clash e i a x) (ay : Clash e h a y)
    (byy : Clash e p b y) (bz : Clash e q b z)
    (xyz : Triple e t x y z) :
    ∃ u v s, f u ≠ f v ∧ f u ≠ f s ∧ f v ≠ f s := by
-- BEGIN_PROOF:three
  by_cases same : f x = f y
  · refine ⟨b,y,z,separate w byy,separate w bz,?_⟩
    intro yz
    obtain ⟨j,ok⟩ := w t (f y)
    exact xyz j ⟨ok x same,ok y rfl,ok z yz.symm⟩
  · exact ⟨a,x,y,separate w ax,separate w ay,same⟩
-- END_PROOF:three

theorem noBit {e : I → J → K → Prop} (f : K → Bool)
    {i h p q t : I} {x y z a b : K}
    (ax : Clash e i a x) (ay : Clash e h a y)
    (byy : Clash e p b y) (bz : Clash e q b z)
    (xyz : Triple e t x y z) : ¬ Works e f := by
-- BEGIN_PROOF:noBit
  intro w
  obtain ⟨u,v,s,h₁,h₂,h₃⟩ := three w ax ay byy bz xyz
  cases hu : f u <;> cases hv : f v <;> cases hs : f s <;> simp_all
-- END_PROOF:noBit

-- A finite policy only pays for the site attached to the received reply.
theorem policy {e : I → J → K → Prop} (f : K → M) (select : I → M → J)
    (verified : ∀ i k, e i (select i (f k)) k) : Works e f := by
-- BEGIN_PROOF:policy
  intro i m
  refine ⟨select i m,?_⟩
  intro k same
  rw [← same]
  exact verified i k
-- END_PROOF:policy

end ThreeReplies
#print axioms ThreeReplies.separate
#print axioms ThreeReplies.three
#print axioms ThreeReplies.noBit
#print axioms ThreeReplies.policy
